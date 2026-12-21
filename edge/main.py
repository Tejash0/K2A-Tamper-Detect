"""Edge agent: camera -> 10 s segments -> signed rows in the logbook -> batches on-chain.

Usage:  uv run python -m edge.main --config edge.toml
On first run it creates the camera's ML-DSA key and prints the values an admin
needs for registerCamera (see scripts/register_camera.py).

Threads, each with one job and a guaranteed end:
  capture    - ffmpeg supervisor (main thread); restarts a live camera with capped backoff
  processor  - hashes each closed segment and appends its signed row
  detector   - watches the newest small frame and records hits
  outbox     - sends chain operations in order (only when a chain is configured)
  backup     - copies batches, flagged videos and alerts to the verification server
               (only when [server] is configured)
Shutdown (SIGINT/SIGTERM) stops ffmpeg, which ends the readers; the processor
finishes queued segments, open rows are sealed, and the outbox drains briefly.
"""

import argparse
import logging
import os
import queue
import shutil
import signal
import subprocess
import threading
import time
import tomllib
from dataclasses import dataclass, field

from k2a import record
from k2a.video import VideoError

from .capture import Capture, Closed, LatestFrame
from .detect import EventTimeline, Motion, Person
from .logbook import ClockError, Logbook
from .segments import HASH_TAG, describe

log = logging.getLogger("k2a.edge")
VERSION = "2.0.0.dev0"
START_ESTIMATE_SLACK_MS = 1000  # a run's first start is estimated; tolerate this much error
CLOCK_STEP_S = 2.0  # a wall-clock step larger than this while recording stops the device


@dataclass(frozen=True)
class RunDone:
    """Marker: every segment of the ffmpeg run in `path` has been queued."""

    path: str


def sw_version() -> bytes:
    """bytes32 software tag sealed with every batch; readable when decoded as ASCII."""
    tag = f"k2a-edge/{VERSION} {HASH_TAG}".encode()
    if len(tag) > 32:
        raise ValueError(f"software tag {tag!r} does not fit in bytes32")
    return tag.ljust(32, b"\0")


@dataclass
class Config:
    camera: str
    source: str
    data_dir: str
    fps: int = 15
    width: int = 1280
    height: int = 720
    seal_rows: int = 60  # 10 minutes at 10 s per row
    mirror: str = ""  # JSONL copy of the logbook on a second drive; "" = off
    retention_gb: float = 20.0
    detector: str = "motion"  # motion | person | none
    person_model: str = "models/yolov8n-320.onnx"  # ONNX model for detector = "person"
    require_ntp: bool = True
    duration_s: float = 0.0  # stop after this many seconds of input (tests); 0 = run forever
    chain: dict = field(default_factory=dict)  # rpc_url, contract, key_env
    server: dict = field(default_factory=dict)  # url of the verification server

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path, "rb") as f:
            return cls(**tomllib.load(f))


def ntp_synced() -> bool:
    try:
        out = subprocess.run(
            ["timedatectl", "show", "-p", "NTPSynchronized", "--value"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return out.stdout.strip() == "yes"


def load_or_create_key(path: str):
    if not os.path.exists(path):
        record.save_key(record.new_key(), path)
        log.warning("created a new camera key at %s", path)
    return record.load_key(path)


class Agent:
    def __init__(self, cfg: Config, chain=None, dep: record.Deployment | None = None):
        self.cfg, self.chain = cfg, chain
        os.makedirs(cfg.data_dir, exist_ok=True)
        self.segments_dir = os.path.join(cfg.data_dir, "segments")
        self.rejected_dir = os.path.join(cfg.data_dir, "rejected")
        os.makedirs(self.segments_dir, exist_ok=True)
        os.makedirs(self.rejected_dir, exist_ok=True)
        self.cam = record.camera_id(cfg.camera)
        self.key = load_or_create_key(os.path.join(cfg.data_dir, "camera.mldsa44"))
        self.dep = dep or record.Deployment(0, b"\0" * 20)  # unbound only when no chain is set
        self.logbook = Logbook(
            os.path.join(cfg.data_dir, "logbook.sqlite3"),
            self.cam,
            self.key,
            self.dep,
            cfg.seal_rows,
            cfg.mirror or None,
        )
        # Built here so a bad setting or a missing model stops the start, not the detector later.
        if cfg.detector == "motion":
            self.detector = Motion()
        elif cfg.detector == "person":
            self.detector = Person(cfg.person_model)
        elif cfg.detector == "none":
            self.detector = None
        else:
            raise ValueError(f"detector must be motion, person or none, not {cfg.detector!r}")
        self.timeline = EventTimeline()
        self.frames = LatestFrame()
        self.closed: queue.Queue[Closed | RunDone | None] = queue.Queue()
        self.wake = threading.Event()
        self.backup = None
        if cfg.server:
            if dep is None:
                raise ValueError("[server] needs [chain]: backups are signed for a deployment")
            from .backup import Backup

            self.backup = Backup(self.logbook, cfg.server["url"], self.cam, self.key, self.dep)
        self.fatal: BaseException | None = None
        self._clock_offset: float | None = None

    def registration(self) -> dict:
        pub = record.public_bytes(self.key)
        return {
            "cameraId": "0x" + self.cam.hex(),
            "pqKeyHash": "0x" + record.pq_key_hash(pub).hex(),
            "pqPublicKey": "0x" + pub.hex(),
        }

    # --- threads ------------------------------------------------------------------

    def _detect(self) -> None:
        det = self.detector
        try:
            while (item := self.frames.take()) is not None:
                t, frame = item
                hit = det.observe(frame) if det else False
                self.timeline.record(t, hit)
                if hit and self.backup:
                    self.backup.alert(t, det.name)
        finally:  # a crashed detector must not make every segment wait for it
            self.timeline.close()

    def _process(self, stop: threading.Event) -> None:
        while (item := self.closed.get()) is not None:
            if isinstance(item, RunDone):
                # Every closed segment of that run is handled; only half-written files remain.
                shutil.rmtree(item.path, ignore_errors=True)
                continue
            try:
                self._process_one(item)
            except Exception as e:  # ClockError, disk or database failure: stop, never guess
                log.critical("stopping: %s", e)
                self.fatal = e
                stop.set()
                return

    def _process_one(self, closed: Closed) -> None:
        try:
            d = describe(closed.path, closed.start_s, closed.end_s)
        except (VideoError, FileNotFoundError, ValueError) as e:  # unusable media: this one only
            self._reject(closed.path, e)
            return
        self._check_clock()
        start_ms, end_ms = d.start_ms, d.start_ms + d.duration_ms
        last = self.logbook.last_segment()
        if closed.start_s is None and last and start_ms <= last.end_ms:
            # A run's first start is estimated from its length; allow estimation error only.
            if last.end_ms - start_ms > START_ESTIMATE_SLACK_MS or end_ms <= last.end_ms + 1:
                raise ClockError(f"new run starts at {start_ms}, before the last end {last.end_ms}")
            start_ms = last.end_ms + 1  # it truly began after the last run ended: still a gap
        if last and start_ms < last.end_ms:  # checked before any file is touched
            raise ClockError(f"segment starts at {start_ms}, before the last end {last.end_ms}")
        flag = self.timeline.flag(start_ms / 1000, end_ms / 1000)
        final = os.path.join(self.segments_dir, f"{start_ms}.mp4")
        try:
            os.link(closed.path, final)  # never overwrites: committed evidence is untouchable
        except FileExistsError as e:
            raise ClockError(f"{final} exists: the clock repeated a time") from e
        try:
            row = self.logbook.append_segment(
                start_ms, end_ms - start_ms, flag, d.sha256, d.k2a, d.note, final
            )
        except BaseException:
            os.unlink(final)  # no row, no file: the source in incoming/ is still intact
            raise
        os.unlink(closed.path)  # only now, with the row committed
        self.wake.set()
        if self.backup:
            self.backup.wake.set()
        log.info("segment %d sealed locally (%s..%s, event=%d)", row.seq, start_ms, end_ms, flag)
        self._retain()

    def _check_clock(self) -> None:
        """Stop if the wall clock was stepped while recording (NTP slewing stays far below)."""
        offset = time.time() - time.monotonic()
        if self._clock_offset is not None and abs(offset - self._clock_offset) > CLOCK_STEP_S:
            raise ClockError(
                f"wall clock stepped {offset - self._clock_offset:+.2f}s while recording"
            )
        self._clock_offset = offset

    def _reject(self, path: str, why: Exception) -> None:
        log.error("segment %s rejected: %s", path, why)
        if os.path.exists(path):
            run = os.path.basename(os.path.dirname(path))
            os.replace(path, os.path.join(self.rejected_dir, f"{run}-{os.path.basename(path)}"))

    def _reconcile(self, cap: Capture) -> None:
        """At start: drop unprocessed leftovers, set aside video files the logbook never got."""
        cap.clear_incoming()
        for e in os.scandir(self.segments_dir):
            if e.is_file() and not self.logbook.has_file(e.path):
                log.warning("orphan %s (no logbook row) moved to rejected/", e.name)
                os.replace(e.path, os.path.join(self.rejected_dir, f"orphan-{e.name}"))

    def _retain(self) -> None:
        """Delete the oldest sealed, event-free video files while over the disk limit."""
        limit = self.cfg.retention_gb * 1e9
        used = sum(e.stat().st_size for e in os.scandir(self.segments_dir) if e.is_file())
        while used > limit:
            batch = self.logbook.prunable(100)
            if not batch:
                return  # everything left is flagged, unwatched or unsealed: keep it
            for seq, path in batch:
                if used <= limit:
                    return
                if os.path.exists(path):
                    used -= os.path.getsize(path)
                    os.remove(path)
                self.logbook.mark_pruned(seq)

    # --- main loop ----------------------------------------------------------------

    def run(self, stop: threading.Event) -> int:
        cfg = self.cfg
        cap = Capture(
            cfg.source,
            cfg.data_dir,
            fps=cfg.fps,
            size=(cfg.width, cfg.height),
            det_size=self.detector.size if self.detector else Motion.size,
            duration_s=cfg.duration_s or None,
        )
        self._reconcile(cap)
        self._clock_offset = time.time() - time.monotonic()  # baseline before the first frame
        workers = [
            threading.Thread(target=self._detect, name="detector"),
            threading.Thread(target=self._process, args=(stop,), name="processor"),
        ]
        if self.chain is not None:
            from .outbox import Outbox

            outbox = Outbox(self.logbook, self.chain, self.cam, sw_version(), self.wake)
            workers.append(threading.Thread(target=outbox.run, args=(stop,), name="outbox"))
        if self.backup:
            workers.append(threading.Thread(target=self.backup.run, args=(stop,), name="backup"))
        for t in workers:
            t.start()

        live = cfg.source.startswith("v4l2:")
        backoff = 1.0
        try:
            while not stop.is_set():
                code = cap.run(self.closed.put, self.frames.put, stop)
                self.closed.put(RunDone(cap.run_dir))
                if stop.is_set() or (code == 0 and not live):
                    break
                log.error(
                    "ffmpeg exited %s; restarting in %.0fs\n%s", code, backoff, cap.log_tail()
                )
                stop.wait(backoff)
                backoff = min(backoff * 2, 60.0)
        finally:  # whatever ended capture, the workers must be told so they can finish
            self._shutdown(workers, stop)
        return 1 if self.fatal else 0

    def _shutdown(self, workers: list[threading.Thread], stop: threading.Event) -> None:
        self.frames.close()
        self.closed.put(None)
        workers[1].join()  # processor: every closed segment is in the logbook now
        workers[0].join()
        try:
            self.logbook.flush()
        except Exception as e:  # rows are committed; only the last partial batch waits
            log.error("could not seal the open rows at shutdown: %s", e)
            self.fatal = self.fatal or e
        finally:
            stop.set()
            self.wake.set()
            if self.backup:
                self.backup.wake.set()
            for t in workers[2:]:
                t.join()
            self.logbook.close()


def build_chain(cfg: Config):
    """ChainClient and Deployment from [chain], or (None, None) when no chain is configured."""
    if not cfg.chain:
        return None, None
    from .chain import ChainClient

    key = os.environ.get(cfg.chain.get("key_env", "K2A_EDGE_ETH_KEY"), "")
    if not key:
        raise SystemExit(f"set {cfg.chain.get('key_env', 'K2A_EDGE_ETH_KEY')} to the submitter key")
    client = ChainClient(cfg.chain["rpc_url"], cfg.chain["contract"], key)
    return client, record.Deployment.of(client.w3.eth.chain_id, cfg.chain["contract"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument(
        "--show-registration",
        action="store_true",
        help="print the values registerCamera needs, then exit",
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = Config.load(args.config)
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH")
    if cfg.require_ntp and not ntp_synced():
        raise SystemExit("system clock is not NTP-synchronised; refusing to timestamp evidence")
    chain, dep = build_chain(cfg)
    agent = Agent(cfg, chain, dep)
    if args.show_registration:
        for k, v in agent.registration().items():
            print(f"{k}={v}")
        return 0
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    return agent.run(stop)


if __name__ == "__main__":
    raise SystemExit(main())

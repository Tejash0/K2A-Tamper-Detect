"""Backup sender: copies signed evidence and live alerts to the verification server.

One thread, jobs in priority order:
  1. register the camera's ML-DSA public key (retried until the server has indexed the camera);
  2. send live alerts (best-effort: a failed alert is dropped, never retried);
  3. upload each locally created batch: batch signature, rows and row signatures;
  4. upload the video of every segment the detector flagged.
Batches go up as soon as the logbook holds them, whether or not the chain has
confirmed them, so the server holds signed rows even while the chain is down.
Progress lives in the logbook (backed_up marks), so a restart loses nothing.
The backup only reads the logbook and never blocks recording.
"""

import json
import logging
import threading
import urllib.error
import urllib.request
import uuid
from collections import deque

from k2a import record

from .logbook import BackupBatch, Logbook

log = logging.getLogger("k2a.backup")
ALERT_EVERY_S = 5.0
ALERT_QUEUE = 100
IDLE_WAIT_S = 30.0  # bounds an idle wait; new work sets wake
TIMEOUT_S = 15.0
ALERT_TIMEOUT_S = 5.0


class ServerError(RuntimeError):
    """The server refused or failed a request; the job is retried later."""


class Backup:
    def __init__(
        self,
        logbook: Logbook,
        url: str,
        cam: bytes,
        key,
        dep: record.Deployment,
        max_backoff_s: float = 60.0,
    ):
        self.logbook, self.url, self.cam, self.key, self.dep = (
            logbook,
            url.rstrip("/"),
            cam,
            key,
            dep,
        )
        self.max_backoff_s = max_backoff_s
        self.wake = threading.Event()  # set on new batches, alerts and shutdown
        self._alerts: deque[tuple[int, str]] = deque(maxlen=ALERT_QUEUE)
        self._last_alert = float("-inf")

    def alert(self, t: float, kind: str) -> None:
        """Queue a detector hit at wall time t (seconds); called by the detector thread only."""
        if t - self._last_alert < ALERT_EVERY_S:
            return
        self._last_alert = t
        self._alerts.append((round(t * 1000), kind))  # full queue: the oldest alert goes
        self.wake.set()

    def run(self, stop: threading.Event) -> None:
        """Work until stop is set; whoever sets stop also sets wake."""
        registered = False
        backoff = 1.0
        while not stop.is_set():
            self.wake.clear()  # before looking for work, so a later set is never lost
            try:
                if not registered:
                    self._register()
                    registered = True
                if not self._send_alerts(stop):
                    registered = False  # e.g. 401: the server lost the camera key
                    continue  # re-register now; a server that is down backs off there
                busy = self._step()
                backoff = 1.0
            except Exception as e:  # server down, 409 not indexed yet, bad response: retry
                log.warning("backup paused: %s; retry in %.0fs", e, backoff)
                registered = False  # the server may have lost the key (rebuilt); re-send it
                stop.wait(backoff)
                backoff = min(backoff * 2, self.max_backoff_s)
                continue
            if not busy:
                self.wake.wait(IDLE_WAIT_S)

    def _register(self) -> None:
        pub = record.public_bytes(self.key)
        self._post_json(
            "/api/backup/camera", {"camera_id": self._cam_hex(), "pq_public": "0x" + pub.hex()}
        )

    def _step(self) -> bool:
        """Back up one batch or one video; False when there is nothing to do."""
        batch = self.logbook.unbacked_batch()
        if batch is not None:
            self._post_json("/api/backup/batch", self._batch_body(batch))
            self.logbook.mark_batch_backed_up(batch.batch_no)
            log.info("batch %d backed up", batch.batch_no)
            return True
        video = self.logbook.unbacked_video()
        if video is None:
            return False
        seq, path = video
        try:
            with open(path, "rb") as f:
                data = f.read()  # one segment file: a few MB at most
        except FileNotFoundError:
            log.error("video of segment %d is gone (%s); it cannot be backed up", seq, path)
            self.logbook.mark_video_backed_up(seq)
            return True
        self._post_multipart(
            "/api/backup/video", {"camera_id": self._cam_hex(), "seq": str(seq)}, data
        )
        self.logbook.mark_video_backed_up(seq)
        log.info("video of segment %d backed up", seq)
        return True

    def _send_alerts(self, stop: threading.Event) -> bool:
        """Send queued alerts once each; False if any was refused or could not be sent."""
        ok = True
        while self._alerts and not stop.is_set():
            t_ms, kind = self._alerts.popleft()
            sig = record.sign_alert(self.key, self.dep, self.cam, t_ms, kind)
            body = {
                "camera_id": self._cam_hex(),
                "t_ms": t_ms,
                "kind": kind,
                "sig": "0x" + sig.hex(),
            }
            try:
                self._post_json("/api/alert", body, ALERT_TIMEOUT_S)
            except Exception as e:  # best-effort by design: a late alert is worthless
                log.info("alert at %d dropped: %s", t_ms, e)
                ok = False
        return ok

    def _cam_hex(self) -> str:
        return "0x" + self.cam.hex()

    def _batch_body(self, b: BackupBatch) -> dict:
        return {
            "camera_id": self._cam_hex(),
            "batch_no": b.batch_no,
            "root": "0x" + b.root.hex(),
            "batch_sig": "0x" + b.batch_sig.hex(),
            "rows": [
                {
                    "seq": r.seq,
                    "start_ms": r.start_ms,
                    "duration_ms": r.duration_ms,
                    "event_flag": r.event_flag,
                    "sha256": r.sha256,
                    "k2a": r.k2a,
                }
                for r in b.rows
            ],
            "notes": ["0x" + n.hex() for n in b.notes],
            "row_sigs": ["0x" + s.hex() for s in b.row_sigs],
        }

    def _post_json(self, path: str, body: dict, timeout: float = TIMEOUT_S) -> None:
        self._post(path, json.dumps(body).encode(), "application/json", timeout)

    def _post_multipart(self, path: str, fields: dict[str, str], file: bytes) -> None:
        boundary = uuid.uuid4().hex
        parts = [
            f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
            for k, v in fields.items()
        ]
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="segment.mp4"'
            "\r\nContent-Type: video/mp4\r\n\r\n".encode()
            + file
            + f"\r\n--{boundary}--\r\n".encode()
        )
        self._post(path, b"".join(parts), f"multipart/form-data; boundary={boundary}", TIMEOUT_S)

    def _post(self, path: str, data: bytes, content_type: str, timeout: float) -> None:
        req = urllib.request.Request(
            self.url + path, data=data, headers={"Content-Type": content_type}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                resp.read()
        except urllib.error.HTTPError as e:
            detail = e.read(500).decode("utf-8", "replace")
            raise ServerError(f"{path}: HTTP {e.code} {detail}") from e

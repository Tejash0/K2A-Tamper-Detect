"""One ffmpeg process owns the camera and produces two outputs.

1. Back-to-back 10-second MP4 segments (keyframe forced every 10 s, so cuts are
   exact) written to incoming/. ffmpeg announces each finished file on a FIFO
   (-segment_list, csv: name,start,end in wall-clock seconds).
2. A small gray rawvideo stream (det_fps) on stdout for the detector.

Timestamps are wall-clock (-use_wallclock_as_timestamps with -copyts), so the
segment boundaries ffmpeg reports are epoch seconds. A file source is the
exception: wall-clock stamps would leave -re nothing to pace by (the whole file
is read at once), so it is paced on its own timestamps, shifted to start at 0
(no -copyts), and the arrival time of its first detector frame is added to what
ffmpeg reports, which keeps segments and detector frames on one clock.
ffmpeg reports the very first segment's start as 0; its real start is derived
from its decoded length.

Every thread here ends when ffmpeg exits: stdout reaches EOF, and the FIFO
reader gets an end marker written by run() after ffmpeg is reaped. The FIFO is
opened read-write so opening it can never block, even if ffmpeg dies first.
"""

import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

SEGMENT_S = 10
_END = "__end__"


@dataclass(frozen=True)
class Closed:
    path: str
    start_s: float | None  # None for the first segment of an ffmpeg run
    end_s: float


def input_args(source: str, fps: int, size: tuple[int, int]) -> list[str]:
    """ffmpeg input arguments for 'v4l2:/dev/videoN', 'file:<path>' or 'lavfi:<graph>'."""
    kind, _, target = source.partition(":")
    clock = ["-use_wallclock_as_timestamps", "1"]
    if kind == "v4l2":
        w, h = size
        return [
            *clock,
            "-f",
            "v4l2",
            "-framerate",
            str(fps),
            "-video_size",
            f"{w}x{h}",
            "-i",
            target,
        ]
    if kind == "file":
        return ["-re", "-i", target]  # paced on its own timestamps; Capture adds the start time
    if kind == "lavfi":
        return ["-re", *clock, "-f", "lavfi", "-i", target]
    raise ValueError(f"unknown source {source!r}; use v4l2:, file: or lavfi:")


class Capture:
    def __init__(
        self,
        source: str,
        workdir: str,
        *,
        fps: int = 15,
        size=(1280, 720),
        det_size=(160, 90),
        det_fps: int = 5,
        duration_s: float | None = None,
    ):
        self.source, self.fps, self.size = source, fps, size
        self.det_size, self.det_fps, self.duration_s = det_size, det_fps, duration_s
        self.incoming_root = os.path.join(workdir, "incoming")
        self.run_dir = ""  # incoming/run-NNNN of the current ffmpeg run
        self._runs = 0
        self.fifo = os.path.join(workdir, "segments.fifo")
        self.log = os.path.join(workdir, "ffmpeg.log")  # a file, not a pipe: it can never fill up
        self._file = source.startswith("file:")
        self._t0: float | None = 0.0  # added to ffmpeg's times; a file run's first-frame time
        self.proc: subprocess.Popen | None = None

    def command(self) -> list[str]:
        w, h = self.det_size
        limit = ["-t", str(self.duration_s)] if self.duration_s else []
        return [
            shutil.which("ffmpeg") or "ffmpeg",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            *limit,
            *input_args(self.source, self.fps, self.size),
            *([] if self._file else ["-copyts"]),  # a file's times are shifted to start at 0
            # recording output
            "-map",
            "0:v:0",  # the first video stream only: files and RTSP can carry thumbnails
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-force_key_frames",
            f"expr:gte(t,n_forced*{SEGMENT_S})",
            "-f",
            "segment",
            "-segment_time",
            str(SEGMENT_S),
            # The forced keyframe lands exactly on the boundary; rounding between time bases
            # can put it one tick early and ffmpeg skips the cut. Its docs prescribe a delta.
            "-segment_time_delta",
            "0.01",
            "-reset_timestamps",
            "1",
            "-segment_format",
            "mp4",
            "-segment_list",
            self.fifo,
            "-segment_list_type",
            "csv",
            os.path.join(self.run_dir, "seg_%08d.mp4"),
            # detector output
            "-map",
            "0:v:0",  # the first video stream only: files and RTSP can carry thumbnails
            "-vf",
            f"fps={self.det_fps},scale={w}:{h},format=gray",
            "-f",
            "rawvideo",
            "pipe:1",
        ]

    def clear_incoming(self) -> None:
        """At device start only: drop what a previous process left behind.

        Those files never got a row (their close was never processed), so they
        are not evidence; the time they covered becomes a declared gap.
        """
        shutil.rmtree(self.incoming_root, ignore_errors=True)
        os.makedirs(self.incoming_root)

    def _prepare_run(self) -> None:
        """Each ffmpeg run writes to its own folder, so a restart never touches queued files."""
        self._runs += 1
        self.run_dir = os.path.join(self.incoming_root, f"run-{self._runs:04d}")
        os.makedirs(self.run_dir)
        if os.path.exists(self.fifo):
            os.unlink(self.fifo)
        os.mkfifo(self.fifo)

    def run(
        self,
        on_segment: Callable[[Closed], None],
        on_frame: Callable[[float, np.ndarray], None],
        stop: threading.Event,
    ) -> int:
        """Run ffmpeg until it exits or stop is set; returns ffmpeg's exit code.

        Every segment of this run is announced through on_segment before run returns.
        """
        self._prepare_run()
        self._t0 = None if self._file else 0.0  # a file run: set by its first detector frame
        fifo_fd = os.open(self.fifo, os.O_RDWR)
        readers: list[threading.Thread] = []
        try:
            with open(self.log, "ab") as log:
                self.proc = subprocess.Popen(self.command(), stdout=subprocess.PIPE, stderr=log)
            readers = [
                threading.Thread(target=self._read_list, args=(fifo_fd, on_segment), daemon=True),
                threading.Thread(target=self._read_frames, args=(on_frame,), daemon=True),
            ]
            for t in readers:
                t.start()
            while self.proc.poll() is None:
                if stop.wait(0.5):
                    self.proc.terminate()
                    try:
                        self.proc.wait(10)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait()
            return self.proc.returncode
        finally:
            os.write(fifo_fd, f"{_END}\n".encode())  # ends the list reader in every case
            for t in readers:
                t.join(30)
            os.close(fifo_fd)
            if self.proc is not None and self.proc.stdout is not None:
                self.proc.stdout.close()

    def log_tail(self, nbytes: int = 2000) -> str:
        if not os.path.exists(self.log):
            return ""
        with open(self.log, "rb") as f:
            f.seek(max(0, os.path.getsize(self.log) - nbytes))
            return f.read().decode(errors="replace")

    def _read_list(self, fd: int, on_segment: Callable[[Closed], None]) -> None:
        first = True
        with os.fdopen(os.dup(fd), "r") as f:
            for line in f:
                line = line.strip()
                if line == _END:
                    return
                name, start, end = line.rsplit(",", 2)
                t0 = self._t0 if self._t0 is not None else time.time()  # no frame yet: now
                on_segment(
                    Closed(
                        os.path.join(self.run_dir, name),
                        None if first else float(start) + t0,
                        float(end) + t0,
                    )
                )
                first = False

    def _read_frames(self, on_frame: Callable[[float, np.ndarray], None]) -> None:
        w, h = self.det_size
        size = w * h
        assert self.proc is not None and self.proc.stdout is not None
        stream = self.proc.stdout
        while chunk := stream.read(size):
            if len(chunk) < size:
                return  # ffmpeg ended mid-frame
            t = time.time()
            if self._t0 is None:
                self._t0 = t  # a file's first frame has time 0
            on_frame(t, np.frombuffer(chunk, np.uint8).reshape(h, w))


class LatestFrame:
    """Single-slot hand-off: the reader never blocks, the detector sees the newest frame."""

    def __init__(self):
        self._cond = threading.Condition()
        self._item: tuple[float, np.ndarray] | None = None
        self._closed = False

    def put(self, t: float, frame: np.ndarray) -> None:
        with self._cond:
            self._item = (t, frame)
            self._cond.notify()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def take(self) -> tuple[float, np.ndarray] | None:
        """Block until a frame is available; None once closed and drained."""
        with self._cond:
            self._cond.wait_for(lambda: self._item is not None or self._closed)
            item, self._item = self._item, None
            return item

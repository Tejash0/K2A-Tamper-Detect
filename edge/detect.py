"""Live detectors: they tag segments and raise alerts, they never decide what is evidence.

A Detector sees small gray frames (about 5 per second) and says whether
something happened in that frame. EventTimeline turns those answers into the
per-segment event flag: 1 if anything was seen inside the segment, 0 if the
detector watched the whole segment and saw nothing, 2 if it could not watch.
"""

import bisect
import threading
from typing import Protocol

import cv2
import numpy as np

from k2a.record import EVENT_NONE, EVENT_SEEN, EVENT_UNKNOWN


class Detector(Protocol):
    name: str
    size: tuple[int, int]  # (width, height) of the gray frames it wants

    def observe(self, frame: np.ndarray) -> bool: ...


class Motion:
    """Fires when enough pixels changed since the previous frame.

    Counting changed pixels (not the mean difference) keeps sensor noise in dark
    or infrared footage from adding up to a false alarm.
    """

    name = "motion"
    size = (160, 90)

    def __init__(self, pixel_delta: int = 25, min_fraction: float = 0.01):
        self.pixel_delta, self.min_fraction = pixel_delta, min_fraction
        self._prev: np.ndarray | None = None

    def observe(self, frame: np.ndarray) -> bool:
        cur = frame.astype(np.int16)
        prev, self._prev = self._prev, cur
        if prev is None or prev.shape != cur.shape:
            return False
        return float((np.abs(cur - prev) > self.pixel_delta).mean()) >= self.min_fraction


class Person:
    """Fires when a YOLOv8 ONNX model (COCO class 0) sees a person with score >= min_score.

    The frame is gray, so it is copied to three channels; only a yes/no is
    needed, so the highest person score decides and no box filtering is done.
    """

    name = "person"
    size = (320, 180)

    def __init__(self, model_path: str, min_score: float = 0.5):
        import onnxruntime as ort  # only this detector needs it (the edge extra)

        self._sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        inp = self._sess.get_inputs()[0]
        self._input, (self._h, self._w) = inp.name, inp.shape[2:]
        self.min_score = min_score

    def observe(self, frame: np.ndarray) -> bool:
        h, w = frame.shape
        s = min(self._w / w, self._h / h)
        nw, nh = round(w * s), round(h * s)
        canvas = np.full((self._h, self._w), 114, np.uint8)  # YOLO's letterbox gray
        top, left = (self._h - nh) // 2, (self._w - nw) // 2
        canvas[top : top + nh, left : left + nw] = cv2.resize(frame, (nw, nh))
        x = np.repeat(canvas[None, None].astype(np.float32) / 255.0, 3, axis=1)
        out = self._sess.run(None, {self._input: x})[0]  # (1, 4 + classes, boxes)
        return float(out[0, 4].max()) >= self.min_score


FIRST_FRAME_SLACK_S = 0.5  # the first detector frame trails the first recorded frame slightly


class EventTimeline:
    """Thread-safe record of detector progress and hits, queried per segment."""

    def __init__(self, keep_s: float = 600.0):
        self._cond = threading.Condition()
        self._hits: list[float] = []
        self._progress = float("-inf")  # time of the latest frame the detector finished
        self._forgotten = float("-inf")  # hits before this were dropped to bound memory
        self._first = float("inf")  # the detector watched nothing before its first frame
        self._keep_s = keep_s
        self._closed = False

    def record(self, t: float, hit: bool) -> None:
        with self._cond:
            if hit:
                bisect.insort(self._hits, t)  # stays sorted even if the clock was nudged back
            self._progress = max(self._progress, t)
            self._first = min(self._first, t)
            # Bounded memory: drop hits older than keep_s, and remember that we did.
            self._forgotten = max(self._forgotten, self._progress - self._keep_s)
            del self._hits[: bisect.bisect_left(self._hits, self._forgotten)]
            self._cond.notify_all()

    def close(self) -> None:
        """The detector stopped; pending and future queries return EVENT_UNKNOWN if uncovered."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def flag(self, start: float, end: float, wait_s: float = 5.0) -> int:
        """Event flag for [start, end), waiting at most wait_s for the detector to catch up."""
        with self._cond:
            self._cond.wait_for(lambda: self._progress >= end or self._closed, timeout=wait_s)
            if self._any(start, min(end, self._progress)):
                return EVENT_SEEN
            # "Nothing seen" needs the whole span watched and still remembered;
            # anything less is unknown, so retention never deletes it.
            watched_from = max(self._forgotten, self._first - FIRST_FRAME_SLACK_S)
            if self._progress < end or start < watched_from:
                return EVENT_UNKNOWN
            return EVENT_NONE

    def _any(self, start: float, end: float) -> bool:
        i = bisect.bisect_left(self._hits, start)
        return i < len(self._hits) and self._hits[i] < end

import os
import threading

import cv2
import numpy as np
import pytest
from conftest import ROOT, clip_path

from edge.detect import EventTimeline, Motion, Person
from edge.main import Agent, Config
from k2a.record import EVENT_NONE, EVENT_SEEN, EVENT_UNKNOWN


def test_motion_ignores_sensor_noise_and_fires_on_change():
    rng = np.random.default_rng(1)
    m = Motion()
    base = rng.integers(10, 40, (90, 160), dtype=np.uint8)
    assert not m.observe(base)
    noisy = np.clip(base.astype(int) + rng.integers(-8, 9, base.shape), 0, 255).astype(np.uint8)
    assert not m.observe(noisy)
    moved = noisy.copy()
    moved[20:60, 40:100] = 200  # something bright enters
    assert m.observe(moved)


def test_timeline_flags():
    tl = EventTimeline()
    for t in range(0, 30):
        tl.record(float(t), hit=(t == 15))
    assert tl.flag(0, 10) == EVENT_NONE
    assert tl.flag(10, 20) == EVENT_SEEN
    assert tl.flag(25, 40, wait_s=0.05) == EVENT_UNKNOWN  # detector never got to 40 s


def test_timeline_waits_for_detector_to_catch_up():
    tl = EventTimeline()
    tl.record(0.0, hit=False)
    threading.Timer(0.1, lambda: tl.record(12.0, hit=False)).start()
    assert tl.flag(0, 10, wait_s=5) == EVENT_NONE


def test_closed_timeline_answers_unknown_immediately():
    tl = EventTimeline()
    tl.close()
    assert tl.flag(0, 10, wait_s=60) == EVENT_UNKNOWN


def test_forgotten_time_is_unknown_not_empty():
    tl = EventTimeline(keep_s=10)
    tl.record(5.0, hit=True)
    for t in range(6, 40):
        tl.record(float(t), hit=False)  # the hit at 5 s is now forgotten
    assert tl.flag(0, 10) == EVENT_UNKNOWN  # never NONE: that would make it deletable
    assert tl.flag(30, 39) == EVENT_NONE


def test_time_before_the_first_detector_frame_is_unknown():
    tl = EventTimeline()
    for t in range(20, 40):
        tl.record(float(t), hit=False)
    assert tl.flag(0, 30) == EVENT_UNKNOWN
    assert tl.flag(19.8, 30) == EVENT_NONE  # within the first-frame slack


def test_hits_stay_ordered_when_the_clock_is_nudged_back():
    tl = EventTimeline()
    tl.record(1000.0, hit=False)
    tl.record(1005.0, hit=True)
    tl.record(1004.0, hit=True)  # clock stepped back 1 s
    tl.record(1010.0, hit=False)
    assert tl.flag(1003.5, 1004.5) == EVENT_SEEN


MODEL = os.path.join(ROOT, "models", "yolov8n-320.onnx")


def _gray_frame(path: str, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    assert ok, f"cannot read frame {index} of {path}"
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), Person.size)


def test_person_detector_on_real_footage(require_clip):
    pytest.importorskip("onnxruntime")
    clip = require_clip(clip_path("Shoplifting", "Shoplifting003_x264.mp4"))
    p = Person(MODEL)
    # Scores measured 2026-12-12: frame 0 = 0.008 (empty aisle), frame 360 = 0.779.
    assert not p.observe(_gray_frame(clip, 0))
    assert p.observe(_gray_frame(clip, 360))
    assert not p.observe(np.full(Person.size[::-1], 30, np.uint8))  # dark, empty frame


def test_unknown_detector_name_stops_the_start(tmp_path):
    cfg = Config(camera="c", source="lavfi:x", data_dir=str(tmp_path), detector="persn")
    with pytest.raises(ValueError, match="detector must be"):
        Agent(cfg)

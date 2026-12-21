"""Agent failure paths without real-time capture: clock faults, bad media, reconciliation,
retention. Segment files are short real MP4s so the hashing path is exercised too."""

import os
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from edge.capture import Capture, Closed
from edge.logbook import ClockError
from edge.main import VERSION, Agent, Config, RunDone, sw_version

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    p = tmp_path_factory.mktemp("c") / "two_seconds.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "mandelbrot=size=160x120:rate=10",
            "-t",
            "2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(p),
        ],
        check=True,
    )
    return p


def agent(tmp_path, **kw):
    cfg = Config(
        camera="cam-a",
        source="lavfi:x",
        data_dir=str(tmp_path),
        require_ntp=False,
        detector="none",
        seal_rows=2,
        **kw,
    )
    a = Agent(cfg)
    a.timeline.close()  # no detector thread in these tests: flags come back "unknown"
    return a


def segment(clip, run_dir, name="seg_00000000.mp4"):
    os.makedirs(run_dir, exist_ok=True)
    dst = os.path.join(run_dir, name)
    shutil.copy(clip, dst)
    return dst


def test_segments_append_and_files_move(tmp_path, clip):
    a = agent(tmp_path)
    path = segment(clip, tmp_path / "incoming" / "run-0001")
    a._process_one(Closed(path, None, 1_000_000.0))
    a._process_one(
        Closed(
            segment(clip, tmp_path / "incoming" / "run-0001", "s1.mp4"), 1_000_000.0, 1_000_002.0
        )
    )
    last = a.logbook.last_segment()
    assert last.seq == 2 and last.start_ms == 1_000_000_000 and last.duration_ms == 2000
    assert sorted(os.listdir(tmp_path / "segments")) == ["999998000.mp4", "1000000000.mp4"][::-1]
    assert not os.path.exists(path)


def test_corrupt_segment_is_rejected_and_device_continues(tmp_path, clip):
    a = agent(tmp_path)
    bad = tmp_path / "incoming" / "run-0001" / "bad.mp4"
    os.makedirs(bad.parent)
    bad.write_bytes(b"\x00" * 100)
    a._process_one(Closed(str(bad), 0.0, 10.0))  # no exception
    assert a.logbook.last_segment() is None
    assert os.listdir(tmp_path / "rejected") == ["run-0001-bad.mp4"]


def test_backwards_clock_across_restart_stops(tmp_path, clip):
    a = agent(tmp_path)
    a._process_one(Closed(segment(clip, tmp_path / "in"), 1_000.0, 1_002.0))
    # new run whose estimated start (end - 2 s = 995 s) is 7 s before the last end
    with pytest.raises(ClockError):
        a._process_one(Closed(segment(clip, tmp_path / "in"), None, 997.0))


def test_small_estimation_error_becomes_a_gap_not_an_error(tmp_path, clip):
    a = agent(tmp_path)
    a._process_one(Closed(segment(clip, tmp_path / "in"), 1_000.0, 1_002.0))
    a._process_one(Closed(segment(clip, tmp_path / "in"), None, 1_003.8))  # est. start 1001.8
    last = a.logbook.last_segment()
    assert last.start_ms == 1_002_001  # just after the previous end: a declared gap follows


def test_wall_clock_step_while_recording_stops(tmp_path, clip, monkeypatch):
    a = agent(tmp_path)
    a._process_one(Closed(segment(clip, tmp_path / "in"), 1_000.0, 1_002.0))
    real = __import__("time").time
    monkeypatch.setattr("edge.main.time.time", lambda: real() + 30)
    with pytest.raises(ClockError):
        a._process_one(Closed(segment(clip, tmp_path / "in"), 1_002.0, 1_004.0))


def test_existing_evidence_file_is_never_overwritten(tmp_path, clip):
    a = agent(tmp_path)
    a._process_one(Closed(segment(clip, tmp_path / "in"), 1_000.0, 1_002.0))
    before = open(tmp_path / "segments" / "1000000.mp4", "rb").read()
    a2 = agent(tmp_path / "other")
    os.makedirs(tmp_path / "other" / "segments", exist_ok=True)
    shutil.copy(tmp_path / "segments" / "1000000.mp4", tmp_path / "other" / "segments")
    with pytest.raises(ClockError):
        a2._process_one(Closed(segment(clip, tmp_path / "in"), 1_000.0, 1_002.0))
    assert open(tmp_path / "segments" / "1000000.mp4", "rb").read() == before


def test_startup_reconciliation(tmp_path, clip):
    a = agent(tmp_path)
    a._process_one(Closed(segment(clip, tmp_path / "in"), 1_000.0, 1_002.0))
    shutil.copy(clip, tmp_path / "segments" / "stray.mp4")  # file without a row
    segment(clip, tmp_path / "incoming" / "run-0007")  # left by a crashed process
    a._reconcile(Capture("lavfi:x", str(tmp_path)))
    assert os.listdir(tmp_path / "segments") == ["1000000.mp4"]
    assert os.listdir(tmp_path / "rejected") == ["orphan-stray.mp4"]
    assert os.listdir(tmp_path / "incoming") == []


def test_run_done_removes_the_run_folder(tmp_path, clip):
    a = agent(tmp_path)
    run = tmp_path / "incoming" / "run-0001"
    segment(clip, run, "half_written.mp4")
    a.closed.put(RunDone(str(run)))
    a.closed.put(None)
    a._process(__import__("threading").Event())
    assert not run.exists()


def test_retention_deletes_oldest_sealed_event_free_only(tmp_path, clip):
    a = agent(tmp_path, retention_gb=0)
    for i in range(4):
        a._process_one(Closed(segment(clip, tmp_path / "in"), 1_000.0 + 2 * i, 1_002.0 + 2 * i))
    # flags are "unknown" here (no detector), so nothing may be deleted even though over limit
    assert len(os.listdir(tmp_path / "segments")) == 4
    db = a.logbook._db
    db.execute("DROP TRIGGER segments_append_only")  # test-only: pretend the detector saw nothing
    db.execute("UPDATE segments SET event_flag = 0 WHERE seq IN (1, 2)")
    while (op := a.logbook.next_op()) is not None:
        a.logbook.mark(op.op_no, "confirmed")
    a._retain()
    assert sorted(os.listdir(tmp_path / "segments")) == ["1004000.mp4", "1006000.mp4"]
    assert a.logbook.prunable() == []


def test_failed_append_keeps_the_source_and_leaves_no_file(tmp_path, clip, monkeypatch):
    a = agent(tmp_path)
    src = segment(clip, tmp_path / "in")

    def boom(*args, **kw):
        raise OSError("disk full")

    monkeypatch.setattr(a.logbook, "append_segment", boom)
    with pytest.raises(OSError):
        a._process_one(Closed(src, 1_000.0, 1_002.0))
    assert os.path.exists(src) and os.listdir(tmp_path / "segments") == []


def test_clock_step_during_the_first_segment_is_caught(tmp_path, clip, monkeypatch):
    import time

    a = agent(tmp_path)
    a._clock_offset = time.time() - time.monotonic()  # what run() records before capture
    real = time.time
    monkeypatch.setattr("edge.main.time.time", lambda: real() - 30)
    with pytest.raises(ClockError):
        a._process_one(Closed(segment(clip, tmp_path / "in"), 1_000.0, 1_002.0))


def test_alerts_carry_the_detector_name(tmp_path):
    a = agent(tmp_path)
    a.detector = SimpleNamespace(name="person", observe=lambda frame: True)
    sent = []
    a.backup = SimpleNamespace(alert=lambda t, kind: sent.append((t, kind)))
    a.frames.put(1.0, np.zeros((90, 160), np.uint8))
    a.frames.close()
    a._detect()
    assert sent == [(1.0, "person")]


def test_sw_version_names_the_hash_in_bytes32():
    tag = sw_version()
    assert len(tag) == 32 and tag.rstrip(b"\0") == f"k2a-edge/{VERSION} v3np+n1".encode()

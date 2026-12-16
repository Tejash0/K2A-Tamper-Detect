"""Real ffmpeg, real time: segments are contiguous, hashes match the files, restarts leave a gap."""

import os
import shutil
import subprocess
import threading
import time

import pytest

from edge.main import Agent, Config
from edge.segments import sha256_file
from k2a import hash_v3

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH"),
]


def run_agent(data_dir, seconds):
    cfg = Config(
        camera="cam-live",
        source="lavfi:mandelbrot=size=320x240:rate=15",
        data_dir=str(data_dir),
        fps=15,
        width=320,
        height=240,
        seal_rows=2,
        require_ntp=False,
        duration_s=seconds,
    )
    agent = Agent(cfg)
    assert agent.run(threading.Event()) == 0
    return agent


def segments(agent):
    db = agent.logbook._db  # closed after run; reopen read-only
    del db
    import sqlite3

    con = sqlite3.connect(os.path.join(agent.cfg.data_dir, "logbook.sqlite3"))
    return con.execute(
        "SELECT seq, start_ms, duration_ms, sha256, k2a, file FROM segments ORDER BY seq"
    ).fetchall(), con.execute(
        "SELECT kind, batch_no, first_seq, last_seq, gap_to_ms FROM chain_ops ORDER BY op_no"
    ).fetchall()


def test_capture_restart_and_gap(tmp_path):
    agent = run_agent(tmp_path, 23)
    rows, ops = segments(agent)
    assert [r[0] for r in rows] == [1, 2, 3]
    for (_, s1, d1, *_), (_, s2, *_rest) in zip(rows, rows[1:], strict=False):
        assert s2 == s1 + d1  # back to back, no gap inside a run
    assert all(abs(d - 10_000) <= 100 for _, _, d, *_ in rows[:2])
    for _, _, _, sha, k2a, path in rows:
        assert os.path.exists(path) and sha256_file(path) == sha
        assert hash_v3.segment_digest(path)[0] == k2a  # edge hash == verifier hash
    assert ops == [("batch", 1, 1, 2, None), ("batch", 2, 3, 3, None)]
    assert os.listdir(tmp_path / "incoming") == []

    agent = run_agent(tmp_path, 12)  # restart: time has moved on since the last segment
    rows2, ops2 = segments(agent)
    assert [r[0] for r in rows2] == [1, 2, 3, 4, 5]
    last_end = rows2[2][1] + rows2[2][2]
    assert rows2[3][1] > last_end
    assert ops2[2][0] == "gap" and ops2[2][4] == rows2[3][1]
    assert ops2[3][:3] == ("batch", 3, 4)


FF = ["ffmpeg", "-loglevel", "error", "-y"]


def ff(*args):
    subprocess.run([*FF, *args], check=True, timeout=60)


def record_file(tmp_path, clip):
    """Record 11 s of a file source; returns (wall time at start, segment rows)."""
    cfg = Config(
        camera="cam-file",
        source=f"file:{clip}",
        data_dir=str(tmp_path / "edge"),
        fps=15,
        width=320,
        height=240,
        require_ntp=False,
        duration_s=11,
    )
    agent = Agent(cfg)
    started = time.time()
    assert agent.run(threading.Event()) == 0
    assert time.time() - started > 10  # replayed in real time, not read all at once
    rows, _ = segments(agent)
    assert rows and rows[0][2] == pytest.approx(10_000, abs=200)  # one full 10 s segment
    return started, rows


def test_file_with_a_thumbnail_stream_records(tmp_path):
    # Like the UCF-Crime clips: a second video stream holding a PNG cover picture.
    plain, thumb, clip = tmp_path / "plain.mp4", tmp_path / "t.png", tmp_path / "clip.mp4"
    ff("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=15", "-t", "12", str(plain))
    ff("-f", "lavfi", "-i", "color=red:size=58x38", "-frames:v", "1", str(thumb))
    mux = ["-i", str(plain), "-i", str(thumb), "-map", "0", "-map", "1", "-c", "copy"]
    ff(*mux, "-disposition:v:1", "attached_pic", str(clip))
    started, rows = record_file(tmp_path, clip)
    assert rows[0][1] / 1000 == pytest.approx(started, abs=2)  # stamped with wall time


def test_file_starting_late_is_stamped_with_wall_time(tmp_path):
    clip = tmp_path / "late.ts"  # its first frame is at 30 s, as in a cut-out stream
    src = ["-f", "lavfi", "-i", "testsrc2=size=320x240:rate=15", "-t", "12"]
    ff(*src, "-output_ts_offset", "30", str(clip))
    started, rows = record_file(tmp_path, clip)
    assert rows[0][1] / 1000 == pytest.approx(started, abs=2)  # not 30 s in the future

"""Real ffmpeg, real time: segments are contiguous, hashes match the files, restarts leave a gap."""

import os
import shutil
import threading

import pytest

from edge.main import Agent, Config
from edge.segments import sha256_file
from k2a import hash_v2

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
        assert hash_v2.segment_digest(path)[0] == k2a  # edge hash == verifier hash
    assert ops == [("batch", 1, 1, 2, None), ("batch", 2, 3, 3, None)]
    assert os.listdir(tmp_path / "incoming") == []

    agent = run_agent(tmp_path, 12)  # restart: time has moved on since the last segment
    rows2, ops2 = segments(agent)
    assert [r[0] for r in rows2] == [1, 2, 3, 4, 5]
    last_end = rows2[2][1] + rows2[2][2]
    assert rows2[3][1] > last_end
    assert ops2[2][0] == "gap" and ops2[2][4] == rows2[3][1]
    assert ops2[3][:3] == ("batch", 3, 4)

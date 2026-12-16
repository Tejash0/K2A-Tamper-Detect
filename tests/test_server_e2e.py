"""Stage 5 end to end: a live edge seals on a local chain and backs up to the server;
the server indexes the chain and verifies files against it."""

import json
import os
import shutil
import socket
import sqlite3
import subprocess
import threading
import time
from contextlib import contextmanager

import httpx2
import pytest
import uvicorn
from chain_node import ADMIN_KEY, EDGE_KEY, Node, available
from register_camera import register
from websockets.sync.client import connect

from edge.backup import Backup
from edge.logbook import Logbook
from edge.main import Agent, Config, build_chain
from k2a import hash_v2, hash_v3, record
from server import verify
from server.api import Config as ServerConfig
from server.api import create_app

pytestmark = [
    pytest.mark.chain,
    pytest.mark.live,
    pytest.mark.skipif(
        not available() or shutil.which("ffmpeg") is None,
        reason="needs npx, a compiled contract and ffmpeg",
    ),
]
CAMERA = "cam-e2e"


@pytest.fixture
def chain(monkeypatch):
    with Node() as node:
        node.address = node.deploy()
        monkeypatch.setenv("K2A_EDGE_ETH_KEY", EDGE_KEY)
        yield node


@contextmanager
def serve(app):
    """uvicorn on an ephemeral port in a thread; always stopped on exit."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    t = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, name="uvicorn")
    t.start()
    try:
        deadline = time.monotonic() + 30
        while not server.started:
            assert t.is_alive() and time.monotonic() < deadline, "server did not start"
            time.sleep(0.1)
        yield f"127.0.0.1:{sock.getsockname()[1]}"
    finally:
        server.should_exit = True
        t.join(30)
        sock.close()
    assert not t.is_alive()


def wait_for(cond, seconds: float, what: str):
    deadline = time.monotonic() + seconds
    while not cond():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.25)


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True, timeout=120)


def test_edge_to_server_end_to_end(tmp_path, chain):
    srv_dir, edge_dir = tmp_path / "srv", tmp_path / "edge"
    scfg = ServerConfig(
        rpc_url=chain.url,
        contract=chain.address,
        chain_id=chain.w3.eth.chain_id,
        data_dir=str(srv_dir),
        confirmations=0,
        poll_s=0.5,
    )
    app = create_app(scfg)
    store = app.state.store
    cam_hex = "0x" + record.camera_id(CAMERA).hex()

    with serve(app) as host, httpx2.Client(base_url=f"http://{host}", timeout=120) as http:
        cfg = Config(
            camera=CAMERA,
            source="lavfi:mandelbrot=size=320x240:rate=15",
            data_dir=str(edge_dir),
            fps=15,
            width=320,
            height=240,
            seal_rows=2,
            require_ntp=False,
            duration_s=23,
            chain={"rpc_url": chain.url, "contract": chain.address},
            server={"url": f"http://{host}"},
        )
        client, dep = build_chain(cfg)
        agent = Agent(cfg, client, dep)
        reg = agent.registration()
        register(
            chain.w3,
            chain.address,
            ADMIN_KEY,
            CAMERA,
            bytes.fromhex(reg["pqKeyHash"][2:]),
            chain.w3.eth.account.from_key(EDGE_KEY).address,
        )
        wait_for(lambda: store.camera(cam_hex) is not None, 30, "the camera to be indexed")

        with connect(f"ws://{host}/api/live", open_timeout=10) as ws:
            assert agent.run(threading.Event()) == 0
            live = []
            try:
                while len(live) < 200:
                    live.append(json.loads(ws.recv(timeout=3)))
            except TimeoutError:
                pass
        kinds = {m["type"] for m in live}
        assert "alert" in kinds, live  # the edge's signed motion alerts reached the live feed
        assert "batch" in kinds, live  # and the indexer announced the sealed batches

        videos_dir = srv_dir / "videos" / cam_hex
        assert videos_dir.is_dir() and any(videos_dir.iterdir()), "no video backed up live"

        # A restarted backup sends only what the first one did not finish.
        lb = Logbook(str(edge_dir / "logbook.sqlite3"), agent.cam, agent.key, agent.dep, 2)
        b = Backup(lb, f"http://{host}", agent.cam, agent.key, agent.dep)
        b._register()
        for _ in range(50):
            if not b._step():
                break
        assert lb.unbacked_batch() is None and lb.unbacked_video() is None
        lb.close()

        db = sqlite3.connect(edge_dir / "logbook.sqlite3")
        ops = db.execute("SELECT batch_no, state FROM chain_ops WHERE kind = 'batch'").fetchall()
        segs = db.execute("SELECT seq, file, event_flag FROM segments ORDER BY seq").fetchall()
        db.close()
        assert ops and all(s == "confirmed" for _, s in ops)
        wait_for(
            lambda: len(store.batches(cam_hex, 100, 0)) == len(ops), 60, "the indexer to catch up"
        )
        flagged = [s for s, _, f in segs if f == 1]
        assert flagged, "mandelbrot moves: the motion detector should flag segments"
        assert sorted(int(p.stem) for p in videos_dir.iterdir()) == flagged

        def check(path, **form):
            with open(path, "rb") as f:
                r = http.post("/api/verify", files={"file": ("v.mp4", f, "video/mp4")}, data=form)
            assert r.status_code == 200, r.text
            return r.json()

        seq1, file1 = segs[0][0], segs[0][1]
        out = check(file1)
        assert out["verdict"] == "exact", out
        assert out["trust"] == "sealed" and out["pq_signature"] == "valid", out
        assert out["match"]["seq"] == seq1 and out["match"]["distance"] is None  # not decoded
        assert out["match"]["seal_delay_s"] >= 0

        # Other bytes, same frames (a lossless re-encode): within the threshold by construction,
        # a sealed content match. CRF-28 copies of this footage land on either side of the
        # threshold (0 to 7 bits over 22 live segments): beyond it, never affirmed.
        with sqlite3.connect(edge_dir / "logbook.sqlite3") as con:
            (k2a1,) = con.execute("SELECT k2a FROM segments WHERE seq = ?", (seq1,)).fetchone()
        reenc, lossy = tmp_path / "reencoded.mp4", tmp_path / "crf28.mp4"
        ffmpeg("-i", file1, "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", str(reenc))
        ffmpeg("-i", file1, "-c:v", "libx264", "-crf", "28", "-pix_fmt", "yuv420p", str(lossy))
        assert hash_v2.hamming(hash_v3.segment_digest(str(reenc))[0], k2a1) <= verify.MATCH_BITS
        out = check(reenc)
        assert out["verdict"] == "content_match", out
        assert out["match"]["seq"] == seq1 and out["match"]["distance"] <= verify.MATCH_BITS
        assert out["trust"] == "sealed" and out["pq_signature"] == "valid"
        out = check(lossy)
        assert out["verdict"] != "edited", out  # a benign copy is never called edited
        if hash_v2.hamming(hash_v3.segment_digest(str(lossy))[0], k2a1) > verify.MATCH_BITS:
            assert out["verdict"] != "content_match", out

        # Never a content match to a wrong segment: the same generator 40 s later, another pattern.
        later, pattern = tmp_path / "mandelbrot_40s.mp4", tmp_path / "testsrc2.mp4"
        ffmpeg(
            "-f",
            "lavfi",
            "-i",
            "mandelbrot=size=320x240:rate=15",
            "-ss",
            "40",
            "-t",
            "10",
            "-pix_fmt",
            "yuv420p",
            str(later),
        )
        ffmpeg(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=15",
            "-t",
            "10",
            "-pix_fmt",
            "yuv420p",
            str(pattern),
        )
        for path in (later, pattern):
            out = check(path)
            assert out["verdict"] in ("no_match", "ambiguous"), (path.name, out)

        t_ms = int(time.time() * 1000)
        forged = record.sign_alert(record.new_key(), agent.dep, agent.cam, t_ms, "motion")
        body = {"camera_id": cam_hex, "t_ms": t_ms, "kind": "motion", "sig": "0x" + forged.hex()}
        assert http.post("/api/alert", json=body).status_code == 401
        good = record.sign_alert(agent.key, agent.dep, agent.cam, t_ms, "person")
        with connect(f"ws://{host}/api/live", open_timeout=10) as ws:
            r = http.post("/api/alert", json={**body, "kind": "person", "sig": "0x" + good.hex()})
            assert r.status_code == 200
            msg = json.loads(ws.recv(timeout=10))
        assert msg == {"type": "alert", "camera_id": cam_hex, "t_ms": t_ms, "kind": "person"}

        health = http.get("/api/health").json()
        assert health["cursor"] == health["head"] and health["index_error"] is None
        status = http.get("/api/chain").json()["cameras"][0]
        assert status["camera_id"] == cam_hex and status["key_backed_up"] is True
        assert status["silent"] is False and status["late_seals"] == []
    assert not os.listdir(srv_dir / "tmp")  # every verify upload was deleted

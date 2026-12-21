"""HTTP API validation: every endpoint refuses bad input with a 4xx, never a 500."""

import asyncio
import hashlib
import random
import shutil
import sqlite3
import subprocess
import time
from dataclasses import replace

import pytest
from fastapi import HTTPException
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from server_helpers import (
    DEP,
    ENC,
    KEY,
    PUB,
    cam_hex,
    ffmpeg,
    flip,
    notes,
    rand_hex,
    record_like_edge,
    register,
    root_of,
    row_json,
    row_sigs,
    rows,
    seal,
    sign_batch,
)

from k2a import record
from server import verify
from server.api import MAX_UPLOADS, BodyLimit, Config, _camera_hint, create_app
from server.store import Store

CAM = cam_hex("cam-api")
NOW_MS = int(time.time() * 1000)


@pytest.fixture
def app(tmp_path):
    cfg = Config(
        rpc_url="http://127.0.0.1:1",  # nothing listens: the indexer just backs off
        contract="0x" + DEP.address.hex(),
        chain_id=DEP.chain_id,
        data_dir=str(tmp_path / "srv"),
        max_upload_mb=1,
    )
    return create_app(cfg)


@pytest.fixture
def client(app):
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture
def store(app):
    return app.state.store


def batch_body(cam, batch_no, rs, key=KEY):
    return {
        "camera_id": cam,
        "batch_no": batch_no,
        "root": "0x" + root_of(cam, rs).hex(),
        "batch_sig": "0x" + sign_batch(cam, batch_no, rs, key).hex(),
        "rows": [row_json(r) for r in rs],
        "notes": ["0x" + n.hex() for n in notes(rs)],
        "row_sigs": ["0x" + s.hex() for s in row_sigs(cam, rs, key)],
    }


def with_key(client, store):
    register(store, CAM)
    r = client.post("/api/backup/camera", json={"camera_id": CAM, "pq_public": "0x" + PUB.hex()})
    assert r.status_code == 200, r.text


def test_health_reports_rpc_down_without_failing(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["cursor"] is None and r.json()["head"] is None
    assert r.json()["index_error"]


def test_backup_camera(client, store):
    body = {"camera_id": CAM, "pq_public": "0x" + PUB.hex()}
    assert client.post("/api/backup/camera", json=body).status_code == 409  # not indexed yet
    register(store, CAM)
    for bad in (
        {**body, "camera_id": CAM.upper()},
        {**body, "camera_id": CAM[:-2]},
        {**body, "pq_public": "0x" + PUB.hex()[:-2]},
        {**body, "pq_public": 12},
        {**body, "extra": 1},
        {"camera_id": CAM},
    ):
        assert client.post("/api/backup/camera", json=bad).status_code == 422, bad
    wrong = {**body, "pq_public": "0x" + record.public_bytes(record.new_key()).hex()}
    assert client.post("/api/backup/camera", json=wrong).status_code == 400
    assert client.post("/api/backup/camera", json=body).status_code == 200
    assert client.post("/api/backup/camera", json=body).status_code == 200  # idempotent
    assert store.camera_key(CAM) == PUB


def test_backup_batch(client, store):
    rng = random.Random(1)
    rs = rows(3, NOW_MS - 60_000, rng)
    good = batch_body(CAM, 1, rs)
    assert client.post("/api/backup/batch", json=good).status_code == 409  # no key yet
    with_key(client, store)
    assert client.post("/api/backup/batch", json=good).status_code == 200
    assert client.post("/api/backup/batch", json=good).status_code == 200  # idempotent

    wrong_root = {**good, "root": rand_hex(rng)}
    assert client.post("/api/backup/batch", json=wrong_root).status_code == 400
    forged = batch_body(CAM, 1, rs, record.new_key())
    assert client.post("/api/backup/batch", json=forged).status_code == 401
    bad_row_sig = {**good, "row_sigs": [good["row_sigs"][1]] * 3}
    assert client.post("/api/backup/batch", json=bad_row_sig).status_code == 401
    short = {**good, "row_sigs": good["row_sigs"][:2]}
    assert client.post("/api/backup/batch", json=short).status_code == 400
    # the camera signed each row and the batch with its notes: another note is refused
    changed = "0x" + (notes(rs)[1][:-1] + b"\x00").hex()
    other_note = {**good, "notes": [good["notes"][0], changed, good["notes"][2]]}
    assert client.post("/api/backup/batch", json=other_note).status_code == 401
    assert (
        client.post("/api/backup/batch", json={**good, "notes": good["notes"][:2]}).status_code
        == 400
    )
    for bad in ("0x00", good["notes"][0][:-2]):
        body = {**good, "notes": [bad] * 3}
        assert client.post("/api/backup/batch", json=body).status_code == 422
    # a different, validly signed batch under the same number: the edge forked
    other = rows(3, NOW_MS - 60_000, rng)
    assert client.post("/api/backup/batch", json=batch_body(CAM, 1, other)).status_code == 409

    for bad_row in (
        {"duration_ms": 0},
        {"event_flag": 3},
        {"seq": "1"},
        {"seq": True},
        {"sha256": "0x" + "AB" * 32},
        {"seq": 2**64},
        {"seq": 2**63},  # beyond SQLite's signed INTEGER
    ):
        body = {**good, "rows": [{**good["rows"][0], **bad_row}] + good["rows"][1:]}
        assert client.post("/api/backup/batch", json=body).status_code == 422, bad_row
    zero_sha = {**good, "rows": [{**good["rows"][0], "sha256": "0x" + "00" * 32}]}
    zero_sha |= {"row_sigs": good["row_sigs"][:1], "notes": good["notes"][:1]}
    assert client.post("/api/backup/batch", json=zero_sha).status_code == 400
    too_many = {**good, "rows": good["rows"] * 200, "row_sigs": good["row_sigs"] * 200}
    too_many["notes"] = good["notes"] * 200
    assert client.post("/api/backup/batch", json=too_many).status_code in (413, 422)
    assert client.post("/api/backup/batch", content=b"{not json").status_code == 422
    gap = rows(3, NOW_MS - 30_000, rng, first_seq=10)
    gap[2] = replace(gap[2], seq=9)  # signed by the camera, but seqs are not consecutive
    assert client.post("/api/backup/batch", json=batch_body(CAM, 2, gap)).status_code == 400


def test_a_full_batch_fits(client, store):
    with_key(client, store)
    rs = rows(record.MAX_ROWS, NOW_MS - record.MAX_ROWS * 10_000 - 60_000, random.Random(2))
    assert client.post("/api/backup/batch", json=batch_body(CAM, 1, rs)).status_code == 200


def test_server_data_from_before_the_note_is_refused(tmp_path):
    path = str(tmp_path / "old.sqlite3")
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE backup_rows (camera_id TEXT, seq INTEGER, sha256 TEXT,"
                   " start_ms INTEGER)")  # fmt: skip
    with pytest.raises(RuntimeError, match="fresh data_dir"):
        Store(path)


def test_body_limits(client):
    big = b'{"x": "' + b"a" * (5 << 20) + b'"}'
    r = client.post("/api/backup/batch", content=big, headers={"content-type": "application/json"})
    assert r.status_code == 413
    chunked = client.post("/api/alert", content=iter([b"{}"]))
    assert chunked.status_code == 411


def test_backup_video(client, store, tmp_path):
    rng = random.Random(2)
    data = b"\x00\x00\x00\x18ftypmp42" + rng.randbytes(5000)
    sha = "0x" + hashlib.sha256(data).hexdigest()
    rs = rows(2, NOW_MS - 60_000, rng)
    rs[0] = replace(rs[0], sha256=sha)
    fields = {"camera_id": CAM, "seq": "1"}
    files = {"file": ("s.mp4", data, "video/mp4")}
    assert client.post("/api/backup/video", data=fields, files=files).status_code == 409
    with_key(client, store)
    assert client.post("/api/backup/batch", json=batch_body(CAM, 1, rs)).status_code == 200

    wrong = {"file": ("s.mp4", data + b"x", "video/mp4")}
    assert client.post("/api/backup/video", data=fields, files=wrong).status_code == 400
    assert not list(tmp_path.glob("srv/videos/*/*.part"))  # the refused upload left nothing
    for bad in ({"camera_id": CAM.upper(), "seq": "1"}, {"camera_id": CAM, "seq": "0"}):
        assert client.post("/api/backup/video", data=bad, files=files).status_code == 400
    for seq in ("x", "²", str(2**63)):  # "²".isdigit() is True; 2**63 overflows SQLite
        r = client.post("/api/backup/video", data={**fields, "seq": seq}, files=files)
        assert r.status_code == 400, seq
    assert client.post("/api/backup/video", data=fields).status_code == 400  # no file
    huge = {"file": ("s.mp4", b"\0" * (2 << 20), "video/mp4")}
    assert client.post("/api/backup/video", data=fields, files=huge).status_code == 413
    two = [("file", ("a.mp4", data, "video/mp4")), ("file", ("b.mp4", data, "video/mp4"))]
    assert client.post("/api/backup/video", data=fields, files=two).status_code == 400

    assert client.post("/api/backup/video", data=fields, files=files).status_code == 200
    assert client.post("/api/backup/video", data=fields, files=files).status_code == 200
    stored = client.app.state.store
    assert stored.segment_sha(CAM, 1) == sha


def alert_body(t_ms=None, kind="motion", key=KEY):
    t_ms = t_ms if t_ms is not None else int(time.time() * 1000)
    sig = record.sign_alert(key, DEP, bytes.fromhex(CAM[2:]), t_ms, kind)
    return {"camera_id": CAM, "t_ms": t_ms, "kind": kind, "sig": "0x" + sig.hex()}


def test_alert(client, store):
    assert client.post("/api/alert", json=alert_body()).status_code == 401  # no key
    with_key(client, store)
    assert client.post("/api/alert", json=alert_body(key=record.new_key())).status_code == 401
    tampered = {**alert_body(), "kind": "person"}
    assert client.post("/api/alert", json=tampered).status_code == 401
    stale = alert_body(int(time.time() * 1000) - 3_600_000)
    assert client.post("/api/alert", json=stale).status_code == 401
    assert client.post("/api/alert", json=alert_body(kind="Motion!")).status_code == 422
    assert client.post("/api/alert", json={**alert_body(), "t_ms": -1}).status_code == 422
    body = alert_body()
    with client.websocket_connect("/api/live") as ws:
        assert client.post("/api/alert", json=body).status_code == 200
        msg = ws.receive_json()
    assert msg["type"] == "alert" and msg["camera_id"] == CAM and msg["kind"] == "motion"
    assert client.post("/api/alert", json=body).status_code == 409  # replay
    assert client.post("/api/alert", json=alert_body(body["t_ms"] - 1)).status_code == 409
    assert client.post("/api/alert", json=alert_body(body["t_ms"] + 1)).status_code == 200
    # the chain is rebuilt and the camera registered with a new key: the old one stops working
    store.reset_index()
    register(store, CAM, pub=record.public_bytes(record.new_key()), block=5)
    assert client.post("/api/alert", json=alert_body(body["t_ms"] + 2)).status_code == 401
    rs = rows(1, NOW_MS - 30_000, random.Random(9))
    assert client.post("/api/backup/batch", json=batch_body(CAM, 1, rs)).status_code == 409


def test_verify_validation(client):
    assert client.post("/api/verify").status_code == 400  # no file
    assert client.post("/api/verify", data={"camera": "cam-1"}).status_code == 400
    f = {"file": ("x.mp4", b"not a video at all", "video/mp4")}
    assert client.post("/api/verify", files=f).status_code == 422
    assert (
        client.post("/api/verify", files={"file": ("x.mp4", b"", "video/mp4")}).status_code == 400
    )
    huge = {"file": ("x.mp4", b"\0" * (2 << 20), "video/mp4")}
    assert client.post("/api/verify", files=huge).status_code == 413
    for bad in (
        {"from_ms": "-5"},
        {"to_ms": "abc"},
        {"from_ms": "10", "to_ms": "5"},
        {"camera": "x" * 100},
        {"camera": "bad\nname"},
        {"from_ms": "²"},
        {"to_ms": str(2**63)},
    ):
        assert client.post("/api/verify", data=bad, files=f).status_code == 400, bad


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_verify_real_file_exact_and_content(client, store, tmp_path):
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10"]
        + ["-t", "3", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)],
        check=True,
        timeout=60,
    )
    info = verify.inspect(str(clip))
    assert info.frames == 30 and info.duration_s == pytest.approx(3.0)
    rng = random.Random(5)
    rs = rows(2, NOW_MS - 60_000, rng)
    rs[0] = replace(rs[0], sha256=info.sha256, k2a=info.digest)
    rs[1] = replace(rs[1], k2a=flip(info.digest, 40, rng))
    register(store, CAM)
    seal(store, CAM, 1, rs, sign_batch(CAM, 1, rs), block=2)

    files = {"file": ("clip.mp4", clip.read_bytes(), "video/mp4")}
    out = client.post("/api/verify", files=files).json()
    assert out["verdict"] == "exact" and out["match"]["seq"] == 1
    # anchored on-chain, but without the camera's signature it is not "sealed"
    assert out["trust"] == "unknown" and out["pq_signature"] == "missing"  # key not backed up
    with_key(client, store)
    out = client.post("/api/verify", files=files, data={"camera": "cam-api"}).json()
    assert (out["trust"], out["pq_signature"]) == ("unknown", "missing")  # no batch signature


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_verify_perceptual_match_over_http(client, store, tmp_path):
    """Different bytes, same footage: a CRF-28 copy of two recorded segments, over HTTP."""
    src = ["-f", "lavfi", "-i", "mandelbrot=size=160x120:rate=15", "-t", "20"]
    rec, cands = record_like_edge(src, tmp_path / "segs", CAM)
    rs = [record.Row(c.seq, c.start_ms, c.duration_ms, 0, c.sha256, c.k2a) for c in cands]
    with_key(client, store)
    sig = sign_batch(CAM, 1, rs)  # ML-DSA is randomised: the seal and the backup share one
    seal(store, CAM, 1, rs, sig, block=2)
    store.put_backup_batch(
        CAM, 1, "0x" + root_of(CAM, rs).hex(), sig, rs, notes(rs), row_sigs(CAM, rs)
    )
    copy = tmp_path / "copy.mp4"
    ffmpeg("-i", rec, *ENC, "-crf", "28", str(copy))
    files = {"file": ("copy.mp4", copy.read_bytes(), "video/mp4")}
    out = client.post("/api/verify", files=files).json()
    assert out["verdict"] == "content_match", out
    assert out["file"]["frames"] == 300 and out["match"]["seq"] in (1, 2)
    spans = [x for x in out["match"]["spans"] if x["seq"] is not None]
    assert [(x["type"], x["seq"]) for x in spans] == [("matched", 1), ("matched", 2)]
    assert out["basis"] == "perceptual" and out["notes"][0] == verify.PERCEPTUAL
    assert all((x["trust"], x["pq_signature"]) == ("sealed", "valid") for x in spans)
    assert (out["trust"], out["pq_signature"]) == ("sealed", "valid")


def test_chain_status(client, store):
    rng = random.Random(6)
    rs = rows(3, 1_700_000_000_000, rng)
    register(store, CAM)
    seal(store, CAM, 1, rs, sign_batch(CAM, 1, rs), block=2)
    late = rows(1, rs[-1].end_ms, rng, first_seq=4)
    store.apply(
        [
            {
                "kind": "batch",
                "camera_id": CAM,
                "batch_no": 2,
                "root": "0x" + root_of(CAM, late).hex(),
                "pq_sig_hash": rand_hex(rng),
                "sw_version": "t",
                "sealed_at": late[-1].end_ms // 1000 + 3600,
                "block_number": 3,
                "tx_hash": rand_hex(rng),
                "rows": late,
            },
            {
                "kind": "gap",
                "camera_id": CAM,
                "after_seq": 4,
                "from_ms": late[-1].end_ms,
                "to_ms": late[-1].end_ms + 5000,
                "reason": 1,
                "block_number": 3,
                "tx_hash": rand_hex(rng),
            },
        ],
        3,
        "0x" + "03" * 32,
    )
    body = client.get("/api/chain", params={"limit": 1}).json()
    (cam,) = body["cameras"]
    assert cam["camera_id"] == CAM and cam["active"] is True
    assert cam["silent"] is True  # last seal was in 2023
    assert cam["expected_interval_s"] == 1 * 10 + 60
    assert [b["batch_no"] for b in cam["batches"]] == [2]
    assert [x["batch_no"] for x in cam["late_seals"]] == [2]
    assert cam["gaps"][0]["to_ms"] == late[-1].end_ms + 5000
    page2 = client.get("/api/chain", params={"limit": 1, "offset": 1}).json()
    assert [b["batch_no"] for b in page2["cameras"][0]["batches"]] == [1]
    for bad in ({"limit": 0}, {"limit": 101}, {"offset": -1}, {"limit": "x"}):
        assert client.get("/api/chain", params=bad).status_code == 422


def test_cors_only_for_the_frontend(client):
    ok = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    other = client.get("/api/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in other.headers


def test_camera_hint_needs_real_hex():
    spaced = "0x" + "11 " * 21 + "1"  # 66 chars that bytes.fromhex would half-accept
    with pytest.raises(HTTPException) as e:  # not an id, and too long for a name
        _camera_hint(spaced)
    assert e.value.status_code == 400
    assert _camera_hint("0x" + "AB" * 32) == "0x" + "ab" * 32


def test_upload_slots_are_capped_and_given_back():
    async def app(scope, receive, send):
        await JSONResponse({"ok": True})(scope, receive, send)

    gate = BodyLimit(app, upload_bytes=1000)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/verify",
        "headers": [(b"content-length", b"10")],
    }

    def status() -> int:
        sent = []

        async def send(m):
            sent.append(m)

        async def receive():
            return {"type": "http.request", "body": b""}

        asyncio.run(gate(scope, receive, send))
        return sent[0]["status"]

    assert status() == 200 and gate.uploads == 0
    gate.uploads = MAX_UPLOADS
    assert status() == 503


def test_live_slot_given_back_when_the_handshake_fails(app):
    class Broken:
        async def accept(self):
            raise ConnectionResetError

    live = next(r.endpoint for r in app.routes if getattr(r, "path", "") == "/api/live")
    with pytest.raises(ConnectionResetError):
        asyncio.run(live(Broken()))
    assert not app.state.hub._clients


def test_leftover_partial_videos_are_swept_at_start(tmp_path):
    part = tmp_path / "srv" / "videos" / CAM / "tmpabc.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(b"half an upload")
    cfg = Config(
        rpc_url="http://127.0.0.1:1",
        contract="0x" + DEP.address.hex(),
        chain_id=DEP.chain_id,
        data_dir=str(tmp_path / "srv"),
    )
    create_app(cfg)
    assert not part.exists()

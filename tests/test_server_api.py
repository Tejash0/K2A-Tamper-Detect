"""HTTP API validation: every endpoint refuses bad input with a 4xx, never a 500."""

import hashlib
import random
import shutil
import subprocess
import time
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from server_helpers import (
    DEP,
    KEY,
    PUB,
    cam_hex,
    flip,
    rand_hex,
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
from server.api import Config, create_app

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
    ):
        body = {**good, "rows": [{**good["rows"][0], **bad_row}] + good["rows"][1:]}
        assert client.post("/api/backup/batch", json=body).status_code == 422, bad_row
    zero_sha = {**good, "rows": [{**good["rows"][0], "sha256": "0x" + "00" * 32}]}
    zero_sha["row_sigs"] = good["row_sigs"][:1]
    assert client.post("/api/backup/batch", json=zero_sha).status_code == 400
    too_many = {**good, "rows": good["rows"] * 200, "row_sigs": good["row_sigs"] * 200}
    assert client.post("/api/backup/batch", json=too_many).status_code in (413, 422)
    assert client.post("/api/backup/batch", content=b"{not json").status_code == 422


def test_body_limits(client):
    big = b'{"x": "' + b"a" * (5 << 20) + b'"}'
    r = client.post("/api/backup/batch", content=big, headers={"content-type": "application/json"})
    assert r.status_code == 413
    chunked = client.post("/api/alert", content=iter([b"{}"]))
    assert chunked.status_code == 411


def test_backup_video(client, store):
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
    for bad in ({"camera_id": CAM.upper(), "seq": "1"}, {"camera_id": CAM, "seq": "0"}):
        assert client.post("/api/backup/video", data=bad, files=files).status_code == 400
    assert (
        client.post("/api/backup/video", data={**fields, "seq": "x"}, files=files).status_code
        == 400
    )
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
    with client.websocket_connect("/api/live") as ws:
        assert client.post("/api/alert", json=alert_body()).status_code == 200
        msg = ws.receive_json()
    assert msg["type"] == "alert" and msg["camera_id"] == CAM and msg["kind"] == "motion"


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
    assert out["trust"] == "sealed" and out["pq_signature"] == "missing"  # key not backed up
    with_key(client, store)
    out = client.post("/api/verify", files=files, data={"camera": "cam-api"}).json()
    assert out["pq_signature"] == "missing"  # batch signature still not backed up

    # same picture, different bytes: content path
    rs2 = [replace(rs[0], sha256=rand_hex(rng))]
    other = cam_hex("cam-api-2")
    register(store, other, block=3)
    seal(store, other, 1, rs2, sign_batch(other, 1, rs2), block=4)
    assert client.post("/api/verify", files=files).json()["verdict"] == "exact"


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

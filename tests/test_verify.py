"""Verification logic on synthetic rows: verdicts, trust labels, hint filtering."""

import random
import shutil
import subprocess
from dataclasses import replace

import pytest
from server_helpers import (
    DEP,
    KEY,
    PUB,
    cam_hex,
    flip,
    rand_hex,
    register,
    root_of,
    row_sigs,
    rows,
    seal,
    sign_batch,
)

from k2a import record, video
from server import verify
from server.store import Store

CAM = cam_hex("cam-v")
OTHER = cam_hex("cam-w")


@pytest.fixture
def store(tmp_path):
    s = Store(str(tmp_path / "s.sqlite3"))
    yield s
    s.close()


def run(store, sha, digest, cam=None, from_ms=None, to_ms=None) -> dict:
    """server.api.verify_upload without the file: the same store calls and pure steps."""
    info = verify.FileInfo(sha, 150, 10.0, digest)
    exact = store.by_sha(sha)
    cands = None if exact else store.candidates(cam, from_ms, to_ms)
    d = verify.decide(info, exact, cands)
    ev = store.evidence(d.match[0]) if d.match else None
    return verify.report(info, d, ev, DEP)


def sealed_and_backed_up(store, cam=CAM, seed=1, start_ms=1_700_000_000_000):
    rng = random.Random(seed)
    rs = rows(4, start_ms, rng)
    sig = sign_batch(cam, 1, rs)
    register(store, cam)
    seal(store, cam, 1, rs, sig, block=2)
    store.put_camera_key(cam, PUB)
    store.put_backup_batch(cam, 1, "0x" + root_of(cam, rs).hex(), sig, rs, row_sigs(cam, rs))
    return rs, rng


def test_exact_match_is_sealed_with_valid_signature(store):
    rs, rng = sealed_and_backed_up(store)
    out = run(store, rs[2].sha256, rs[2].k2a)
    assert out["verdict"] == "exact"
    assert out["trust"] == "sealed" and out["pq_signature"] == "valid"
    m = out["match"]
    assert (m["seq"], m["source"], m["distance"], m["batch_no"]) == (3, "chain", 0, 1)
    assert m["seal_delay_s"] == pytest.approx(30 + (rs[-1].end_ms - rs[2].end_ms) / 1000, abs=1)
    assert m["event_flag"] == 1 and m["camera"] == CAM
    assert out["alternatives"] == []


def test_content_match_within_threshold(store):
    rs, rng = sealed_and_backed_up(store)
    out = run(store, rand_hex(rng), flip(rs[1].k2a, 5, rng))
    assert out["verdict"] == "content_match"
    assert out["match"]["seq"] == 2 and out["match"]["distance"] == 5
    assert out["trust"] == "sealed" and out["pq_signature"] == "valid"
    assert out["candidates_checked"] == 8  # 4 chain rows + the same 4 as backup rows


def test_no_match_beyond_threshold(store):
    rs, rng = sealed_and_backed_up(store)
    out = run(store, rand_hex(rng), flip(rs[1].k2a, verify.MATCH_BITS + 1, rng))
    assert out["verdict"] == "no_match" and out["match"] is None
    assert out["trust"] == "unknown"
    assert run(store, rand_hex(rng), rand_hex(rng))["verdict"] == "no_match"


def test_empty_store_is_no_match(store):
    rng = random.Random(9)
    out = run(store, rand_hex(rng), rand_hex(rng))
    assert out["verdict"] == "no_match" and out["candidates_checked"] == 0


def test_two_close_segments_are_ambiguous(store):
    rng = random.Random(3)
    base = rand_hex(rng)
    rs = rows(2, 1_700_000_000_000, rng)
    rs = [replace(rs[0], k2a=base), replace(rs[1], k2a=flip(base, 2, rng))]
    register(store, CAM)
    seal(store, CAM, 1, rs, sign_batch(CAM, 1, rs), block=2)
    out = run(store, rand_hex(rng), flip(base, 1, rng))
    assert out["verdict"] == "ambiguous" and out["match"] is None
    assert sorted(a["seq"] for a in out["alternatives"]) == [1, 2]


def test_same_segment_from_chain_and_backup_is_not_ambiguous(store):
    rs, rng = sealed_and_backed_up(store)
    out = run(store, rand_hex(rng), rs[0].k2a)
    assert out["verdict"] == "content_match" and out["match"]["source"] == "chain"


def test_hints_filter_candidates(store):
    rs, rng = sealed_and_backed_up(store, CAM, seed=4)
    twin = [replace(r, sha256=rand_hex(rng)) for r in rs]  # same picture on another camera
    register(store, OTHER, block=3)
    seal(store, OTHER, 1, twin, sign_batch(OTHER, 1, twin), block=4)
    probe = flip(rs[0].k2a, 3, rng)
    assert run(store, rand_hex(rng), probe)["verdict"] == "ambiguous"
    by_cam = run(store, rand_hex(rng), probe, cam=OTHER)
    assert by_cam["verdict"] == "content_match" and by_cam["match"]["camera"] == OTHER
    assert by_cam["candidates_checked"] == 4
    in_range = run(store, rand_hex(rng), probe, cam=CAM, from_ms=rs[0].start_ms, to_ms=rs[0].end_ms)
    assert in_range["candidates_checked"] == 2  # seq 1: chain row and backup row
    out_of_range = run(store, rand_hex(rng), probe, from_ms=rs[1].start_ms)
    assert out_of_range["verdict"] == "no_match"


# --- the trust-label matrix, on hand-built evidence ------------------------------------------


def evidence(**kw) -> verify.Evidence:
    rng = random.Random(7)
    rs = rows(3, 1_700_000_000_000, rng)
    cb = bytes.fromhex(CAM[2:])
    sig = record.sign_batch(KEY, DEP, cb, 1, record.merkle_root([record.leaf(cb, r) for r in rs]))
    base = dict(
        camera=CAM,
        row=rs[1],
        chain_row=rs[1],
        batch=verify.Batch(
            1,
            "0x" + record.merkle_root([record.leaf(cb, r) for r in rs]).hex(),
            "0x" + record.sig_hash(sig).hex(),
            rs[-1].end_ms // 1000 + 5,
            rs,
        ),
        pq_key_hash="0x" + record.pq_key_hash(PUB).hex(),
        pq_public=PUB,
        batch_sig=sig,
        backup_row=rs[1],
        row_sig=record.sign_row(KEY, DEP, cb, rs[1]),
    )
    return verify.Evidence(**{**base, **kw})


def test_trust_sealed_valid():
    assert verify.trust(evidence(), DEP)[:2] == ("sealed", "valid")


def test_seal_without_camera_signature_is_not_sealed():
    # The submitter's ECDSA seal alone is not quantum-safe and not the camera: fall back to the row.
    t, sig, notes = verify.trust(evidence(batch_sig=None), DEP)
    assert (t, sig) == ("signed", "valid") and "not proven" in notes[0]
    assert verify.trust(evidence(batch_sig=None, row_sig=None), DEP)[:2] == ("unknown", "missing")
    assert verify.trust(evidence(pq_public=None), DEP)[:2] == ("unknown", "missing")


def test_seal_with_invalid_camera_signature_warns():
    other = record.new_key()
    ev = evidence()
    forged = record.sign_batch(
        other, DEP, bytes.fromhex(CAM[2:]), 1, bytes.fromhex(ev.batch.root[2:])
    )
    t, sig, notes = verify.trust(evidence(batch_sig=forged), DEP)
    assert (t, sig) == ("unknown", "invalid") and "TAMPER" in notes[0]
    # wrong deployment: a valid signature, but for another contract
    t, sig, _ = verify.trust(evidence(), record.Deployment.of(31337, "0x" + "33" * 20))
    assert (t, sig) == ("unknown", "invalid")
    # a valid camera signature that is not the one the chain committed to (forged seal)
    bad = replace(ev.batch, pq_sig_hash="0x" + "cd" * 32)
    assert verify.trust(evidence(batch=bad), DEP)[:2] == ("unknown", "invalid")


def test_trust_merkle_failure_is_not_sealed():
    ev = evidence()
    bad = replace(ev.batch, root="0x" + "ab" * 32)
    assert verify.trust(evidence(batch=bad), DEP)[0] == "signed"
    assert verify.trust(evidence(batch=bad, row_sig=None), DEP)[0] == "unknown"


def test_trust_signed_only():
    t, sig, _ = verify.trust(evidence(chain_row=None, batch=None), DEP)
    assert (t, sig) == ("signed", "valid")


def test_trust_signed_row_with_bad_signature_warns():
    ev = evidence(chain_row=None, batch=None)
    t, sig, notes = verify.trust(replace(ev, row_sig=ev.batch_sig), DEP)
    assert (t, sig) == ("unknown", "invalid") and "TAMPER" in notes[0]


def test_trust_unknown():
    assert verify.trust(evidence(chain_row=None, batch=None, row_sig=None), DEP)[0] == "unknown"
    assert verify.trust(evidence(chain_row=None, batch=None, pq_public=None), DEP)[0] == "unknown"
    wrong_key = record.public_bytes(record.new_key())  # not the one the chain registered
    ev = evidence(chain_row=None, batch=None, pq_public=wrong_key)
    assert verify.trust(ev, DEP)[0] == "unknown"


def test_not_video_without_exact_match():
    info = verify.FileInfo("0x" + "aa" * 32, 0, 0.0, None)
    with pytest.raises(verify.NotVideo):
        verify.decide(info, [], None)


def _clip(tmp_path, seconds: int):
    p = tmp_path / f"c{seconds}.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10"]
        + ["-t", str(seconds), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(p)],
        check=True,
        timeout=60,
    )
    return str(p)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_inspect_is_bounded(tmp_path, monkeypatch):
    long = verify.inspect(_clip(tmp_path, 15))
    assert long.frames == 100 and long.duration_s == pytest.approx(10.0)  # first segment only
    short = _clip(tmp_path, 3)
    assert verify.inspect(short).digest is not None
    monkeypatch.setattr(verify, "MAX_FRAMES", 5)
    assert verify.inspect(short).digest is None  # too many frames: not camera footage
    monkeypatch.undo()
    monkeypatch.setattr(verify, "MAX_PTS_S", 1.0)
    assert verify.inspect(short).digest is None  # crafted timestamps: refused, not a crash
    monkeypatch.undo()
    monkeypatch.setattr(video, "MAX_PIXELS", 100)
    assert verify.inspect(short).digest is None  # oversized frames are never decoded

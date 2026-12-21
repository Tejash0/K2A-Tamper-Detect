"""Verification logic: verdicts, trust labels and hint filtering on synthetic rows, and the
trim-aware matcher on recordings cut like the edge cuts them."""

import os
import random
import re
import shutil
import subprocess
import time
from dataclasses import replace

import numpy as np
import pytest
from conftest import clip_path
from server_helpers import (
    DEP,
    ENC,
    KEY,
    PUB,
    assert_partition,
    cam_hex,
    ffmpeg,
    flip,
    kinds,
    notes,
    rand_hex,
    record_like_edge,
    register,
    root_of,
    row_sigs,
    rows,
    seal,
    sign_batch,
)

from k2a import hash_v2, hash_v3, record, video
from server import verify
from server.api import verify_upload
from server.store import Store

CAM = cam_hex("cam-v")
OTHER = cam_hex("cam-w")


@pytest.fixture
def store(tmp_path):
    s = Store(str(tmp_path / "s.sqlite3"))
    yield s
    s.close()


def run(store, sha, digest, cam=None, from_ms=None, to_ms=None) -> dict:
    """server.api.verify_upload without the file: the same store calls and pure steps.

    The upload's track is one frame per bucket whose bits are the digest's words.
    """
    pts, bits = [k * hash_v2.BUCKET_S for k in range(hash_v2.BUCKETS)], hash_v2.words_of(digest)
    info = verify.FileInfo(sha, 8, 10.0, digest, pts, bits)
    exact = store.by_sha(sha)
    cands = None if exact else store.candidates(cam, from_ms, to_ms)
    d = verify.decide(info, exact, cands)
    evidence = {s.cand: store.evidence(s.cand) for s in d.spans if s.cand is not None}
    return verify.report(info, d, evidence, DEP)


def sealed_and_backed_up(store, cam=CAM, seed=1, start_ms=1_700_000_000_000):
    rng = random.Random(seed)
    rs = rows(4, start_ms, rng)
    sig = sign_batch(cam, 1, rs)
    register(store, cam)
    seal(store, cam, 1, rs, sig, block=2)
    store.put_camera_key(cam, PUB)
    store.put_backup_batch(
        cam, 1, "0x" + root_of(cam, rs).hex(), sig, rs, notes(rs), row_sigs(cam, rs)
    )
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
    out = run(store, rand_hex(rng), flip(rs[1].k2a, verify.MATCH_BITS, rng))  # a tie matches
    assert out["verdict"] == "content_match"
    assert out["match"]["seq"] == 2 and out["match"]["distance"] == verify.MATCH_BITS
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
    (p,) = out["places"]  # two neighbouring segments: one stretch of time
    assert (p["camera"], p["from_seq"], p["to_seq"]) == (CAM, 1, 2)
    assert (p["from_ms"], p["to_ms"]) == (rs[0].start_ms, rs[1].end_ms)
    assert out["more_places"] is False and out["trust"] == "unknown"


def test_same_segment_from_chain_and_backup_is_not_ambiguous(store):
    rs, rng = sealed_and_backed_up(store)
    out = run(store, rand_hex(rng), rs[0].k2a)
    assert out["verdict"] == "content_match" and out["match"]["source"] == "chain"


def test_hints_filter_candidates(store):
    rs, rng = sealed_and_backed_up(store, CAM, seed=4)
    twin = [replace(r, sha256=rand_hex(rng)) for r in rs]  # same picture on another camera
    register(store, OTHER, block=3)
    seal(store, OTHER, 1, twin, sign_batch(OTHER, 1, twin), block=4)
    probe = flip(rs[0].k2a, verify.MATCH_BITS, rng)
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
    root = record.merkle_root([record.leaf(cb, r) for r in rs])
    sig = record.sign_batch(KEY, DEP, cb, 1, root, notes(rs))
    base = dict(
        camera=CAM,
        row=rs[1],
        chain_row=rs[1],
        batch=verify.Batch(
            1,
            "0x" + root.hex(),
            "0x" + record.sig_hash(sig).hex(),
            rs[-1].end_ms // 1000 + 5,
            rs,
            notes(rs),
        ),
        pq_key_hash="0x" + record.pq_key_hash(PUB).hex(),
        pq_public=PUB,
        batch_sig=sig,
        backup_row=rs[1],
        row_sig=record.sign_row(KEY, DEP, cb, rs[1], notes(rs)[1]),
        note=notes(rs)[1],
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
        other, DEP, bytes.fromhex(CAM[2:]), 1, bytes.fromhex(ev.batch.root[2:]), ev.batch.notes
    )
    t, sig, notes = verify.trust(evidence(batch_sig=forged), DEP)
    assert (t, sig) == ("unknown", "invalid") and "TAMPER" in notes[0]
    # wrong deployment: a valid signature, but for another contract
    t, sig, _ = verify.trust(evidence(), record.Deployment.of(31337, "0x" + "33" * 20))
    assert (t, sig) == ("unknown", "invalid")
    # a valid camera signature that is not the one the chain committed to (forged seal)
    bad = replace(ev.batch, pq_sig_hash="0x" + "cd" * 32)
    assert verify.trust(evidence(batch=bad), DEP)[:2] == ("unknown", "invalid")


def test_a_changed_or_missing_note_is_never_sealed_or_signed():
    ev = evidence()
    changed = bytes([ev.note[0] ^ 1]) + ev.note[1:]
    for n in (changed, None, b""):  # one row's note, in the batch and as the row's own
        batch = replace(ev.batch, notes=[ev.batch.notes[0], n, ev.batch.notes[2]])
        t, sig, said = verify.trust(evidence(batch=batch, note=n), DEP)
        assert (t, sig) == ("unknown", "invalid") and "TAMPER" in said[0], n
        t, sig, said = verify.trust(evidence(chain_row=None, batch=None, note=n), DEP)
        assert (t, sig) == (("unknown", "missing") if n is None else ("unknown", "invalid")), n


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


def test_report_names_an_unanchored_match_without_trust():
    """Review fix: an inconclusive result whose only run did not anchor names its closest row
    but no span does; evidence for that row must not crash report() or lend it trust."""
    ev = evidence()
    r = ev.row
    c = verify.Candidate(CAM, r.seq, r.k2a, "chain", r.start_ms, r.duration_ms, r.sha256, 1)
    d = verify.Decision("inconclusive", (c, 0), [], 1, [], [verify.Span("unresolved", 0.0, 10.0)])
    info = verify.FileInfo("0x" + "aa" * 32, 100, 10.0, r.k2a)
    out = verify.report(info, d, {c: ev}, DEP)
    assert out["verdict"] == "inconclusive" and out["match"]["seq"] == r.seq
    assert (out["trust"], out["pq_signature"]) == ("unknown", None)
    assert "batch_no" not in out["match"]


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
    path = _clip(tmp_path, 15)
    long = verify.inspect(path)
    assert long.frames == 150 and long.duration_s == pytest.approx(15.0)  # the whole upload
    assert len(long.pts) == 150 and not long.truncated
    assert long.digest == hash_v3.segment_digest(path)[0]  # digest: first 10 s, as recorded
    monkeypatch.setattr(verify, "MAX_TRACK_S", 10.0)
    capped = verify.inspect(path)
    assert capped.frames == 100 and capped.truncated  # longer uploads: only the start
    monkeypatch.undo()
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


# --- the matcher --------------------------------------------------------------------------


def test_track_buckets_equal_hash_v2():
    rng = np.random.default_rng(3)
    pts = sorted(rng.uniform(0, 30, 400).tolist())
    bits = rng.integers(0, 2**32, 400).tolist()
    tr = verify._Track(pts, bits)
    for t0 in (pts[0], pts[17], 3.7, 12.345):
        starts = round(t0 * 1e6) + verify.BUCKET_US * np.arange(8)
        words, counts = tr.words(starts)
        assert (words.tolist(), counts.tolist()) == hash_v2.buckets(pts, bits, t0)


def test_runs_split_only_where_content_differs():
    m, far, diff = verify.MATCH_BITS, verify.FAR_BITS, verify.DIFF_BITS
    spread = [1] * (m + 1) + [0] * (7 - m)  # one bit over the threshold, spread out
    assert verify._runs(spread) == []  # no match, no split
    assert verify._runs([1] * m + [0] * (8 - m)) == [(0, 7)]  # at the threshold
    assert verify._runs([0, 0, 0, far + 1, far + 1, 0, 0, 0]) == [(0, 2), (5, 7)]  # an edit inside
    assert verify._runs([0, 0, far, *[far + 1] * 5]) == [(0, 1)]  # far: straddles a cut
    assert verify._runs([0, 0, 0, 0, diff, diff, diff]) == [(0, 3)]  # similar footage after a cut
    assert verify._runs([0, 0]) == [(0, 1)] and verify._runs([0]) == []  # under 2 buckets


def test_too_short_is_no_match():
    d = verify.match([i / 30 for i in range(74)], [0] * 74, [])  # 2.47 s
    assert d.verdict == "no_match" and "2.5 s" in d.notes[0]


STEP = 1 / 30  # the test recordings are 30 fps
SHOP = clip_path("Shoplifting", "Shoplifting003_x264.mp4")


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    """60 s of a real CCTV clip recorded as 6 segments, and a factory for edited copies."""
    if shutil.which("ffmpeg") is None or not os.path.exists(SHOP):
        pytest.skip(f"needs ffmpeg and {SHOP}")
    tmp = tmp_path_factory.mktemp("shop")
    rec, rows = record_like_edge(["-i", SHOP, "-t", "60"], tmp / "segs", CAM)
    assert [r.duration_ms for r in rows] == [10_000] * 6

    def upload(name: str, *args: str) -> verify.Decision:
        path = str(tmp / f"{name}.mp4")
        ffmpeg(*[rec if a == "REC" else a for a in args], path)
        info = verify.inspect(path)
        d = verify.decide(info, [], rows)
        assert_partition(d, info.duration_s)  # every decision: one exact partition
        return d

    upload.dir, upload.rows = tmp, rows
    return upload


def content(d: verify.Decision) -> list[verify.Span]:
    return [s for s in d.spans if s.type in ("matched", "partial")]


def test_trimmed_copy_is_located_to_a_frame(shop):
    d = shop("trim", "-ss", "3.7", "-i", "REC", *ENC, "-crf", "23")
    assert d.verdict == "content_match", d
    spans = content(d)
    assert [s.seq for s in spans] == [1, 2, 3, 4, 5, 6] and len(kinds(d)) == 6
    assert spans[0].type == "partial" and spans[0].offset_s == pytest.approx(-3.7, abs=STEP)
    for s in spans:
        lo, hi = s.offset_range_s
        assert lo - STEP <= 10 * s.seq - 13.7 <= hi + STEP and hi - lo <= STEP  # a minute pins it
    assert all(s.type == "matched" for s in spans[1:])


def test_both_ends_trimmed(shop):
    d = shop("trim2", "-ss", "3.7", "-i", "REC", "-t", "45", *ENC, "-crf", "23")
    assert d.verdict == "content_match", d
    spans = content(d)
    assert [s.seq for s in spans] == [1, 2, 3, 4, 5]
    assert (spans[0].type, spans[-1].type) == ("partial", "partial")
    assert spans[0].offset_s == pytest.approx(-3.7, abs=STEP)
    assert spans[-1].record_to_s <= 8.75  # 45 s ends at 48.7 of the recording, inside seq 5


@pytest.mark.parametrize("cut", [(20, 30), (23, 31)])
def test_cut_is_edited_and_names_the_missing_segment(shop, cut):
    a, b = cut
    vf = f"select='lt(t,{a})+gte(t,{b})',setpts=N/FRAME_RATE/TB"  # drops [a, b) exactly
    d = shop(f"cut{a}", "-i", "REC", "-vf", vf, *ENC, "-crf", "23")
    assert d.verdict == "edited", d
    gone = [s for s in d.recording if s.type == "missing"]
    assert 3 in [s.seq for s in gone]
    (n,) = [n for n in d.notes if "skips" in n]
    lo, _, hi = re.search(r"skips ([0-9.]+)( to ([0-9.]+))? s", n).groups()
    assert float(lo) - 0.25 <= b - a <= float(hi or lo) + 0.25
    assert not [s for s in d.spans if s.type in ("foreign", "altered")]
    if cut == (20, 30):
        assert [(s.seq, s.record_from_s, s.record_to_s) for s in gone] == [(3, 0.0, 10.0)]
        assert kinds(d) == [("matched", q) for q in (1, 2, 4, 5, 6)]
    after = content(d)[-1]  # the recording continues at its own offset after the cut
    lo, hi = after.offset_range_s
    assert after.seq == 6 and lo - STEP <= 50 - (b - a) <= hi + STEP  # within the stated range


def test_splice_from_another_source_is_a_foreign_span(shop):
    graph = (
        "[0:v]trim=0:20,setpts=PTS-STARTPTS,setsar=1[a];"
        "[1:v]format=yuv420p,setsar=1,setpts=PTS-STARTPTS[b];"
        "[0:v]trim=20,setpts=PTS-STARTPTS,setsar=1[c];[a][b][c]concat=n=3:v=1[o]"
    )
    src = ["-f", "lavfi", "-t", "10", "-i", "mandelbrot=size=320x240:rate=30"]
    d = shop("splice2", "-i", "REC", *src, "-filter_complex", graph, "-map", "[o]", *ENC)
    assert d.verdict == "edited", d
    (alien,) = [s for s in d.spans if s.type == "foreign"]
    assert (alien.upload_from_s, alien.upload_to_s) == pytest.approx((20, 30), abs=STEP)
    assert any("10.0 s at upload" in n for n in d.notes)
    assert [s.seq for s in content(d)] == [1, 2, 3, 4, 5, 6]
    assert all(s.offset_s == pytest.approx(10 * s.seq, abs=STEP) for s in content(d)[2:])


def test_splice_from_the_same_camera_is_edited_never_matched(shop):
    """7 s of the same camera, recorded 200 s later (not in the recording), put in at 23 s.
    The anchors on both sides prove the extra 7 s; nothing over the insert is shown as recorded
    footage (it is foreign where it clearly differs from the recording, else unresolved)."""
    graph = (
        "[0:v]trim=0:23,setpts=PTS-STARTPTS[a];[1:v]trim=0:7,setpts=PTS-STARTPTS[b];"
        "[0:v]trim=23,setpts=PTS-STARTPTS[c];[a][b][c]concat=n=3:v=1[o]"
    )
    d = shop("splice", "-i", "REC", "-ss", "200", "-i", SHOP, "-filter_complex", graph,
             "-map", "[o]", *ENC, "-crf", "23")  # fmt: skip
    assert d.verdict == "edited", d
    assert not [s for s in d.recording if s.type == "missing"]
    (n,) = [n for n in d.notes if "not in the recording" in n]
    assert float(re.search(r"about ([0-9.]+) s", n).group(1)) == pytest.approx(7, abs=0.5)
    tol = hash_v2.BUCKET_S  # a span edge may sit a bucket from the cut
    inside = [s for s in d.spans if s.upload_to_s > 23 + tol and s.upload_from_s < 30 - tol]
    assert inside and all(s.type in ("foreign", "unresolved") for s in inside)
    late = [s for s in content(d) if s.upload_from_s > 25]
    assert [s.seq for s in late] == [3, 4, 5, 6]
    for s in late:  # the stated offset range holds the truth, to a frame, and is a few frames
        lo, hi = s.offset_range_s
        assert lo - STEP <= 10 * s.seq - 3 <= hi + STEP and lo <= s.offset_s <= hi
        assert hi - lo <= 4 * STEP, s.offset_range_s


def test_crf28_export_matches_every_segment(shop):
    d = shop("crf28", "-i", "REC", *ENC, "-crf", "28")
    assert d.verdict == "content_match", d
    assert kinds(d) == [("matched", q) for q in range(1, 7)]
    assert all(s.offset_s == pytest.approx(10 * (s.seq - 1), abs=STEP) for s in content(d))
    assert all(s.distance <= verify.MATCH_BITS for s in content(d))


def test_under_2_5_s_is_no_match(shop):
    d = shop("short", "-ss", "12.3", "-i", "REC", "-t", "2", *ENC, "-crf", "23")
    assert d.verdict == "no_match" and d.match is None


def test_static_scene_is_ambiguous(tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not on PATH")
    src = ["-f", "lavfi", "-i", "smptebars=size=320x240:rate=30", "-t", "30"]
    rec, rows = record_like_edge(src, tmp_path / "segs", CAM)
    path = str(tmp_path / "trim.mp4")
    ffmpeg("-ss", "3.7", "-i", rec, *ENC, "-crf", "23", path)
    d = verify.decide(verify.inspect(path), [], rows)
    assert d.verdict == "ambiguous" and d.match is None, d
    assert len(d.alternatives) == 2


def test_camera_day_decides_in_under_10_s(shop, store, tmp_path):
    """A 60 s CRF-28 export against one camera-day (8,640 rows) through the server's path.
    The archive is all 36 segments of the same camera (similar footage everywhere), described
    independently of the matcher, then random rows up to a camera-day."""
    rng = random.Random(11)
    _, real = record_like_edge(["-i", SHOP], tmp_path / "all", CAM)
    rs = [record.Row(c.seq, c.start_ms, c.duration_ms, 0, c.sha256, c.k2a) for c in real]
    register(store, CAM)
    sig = sign_batch(CAM, 1, rs)
    seal(store, CAM, 1, rs, sig, block=2)
    store.put_camera_key(CAM, PUB)
    store.put_backup_batch(
        CAM, 1, "0x" + root_of(CAM, rs).hex(), sig, rs, notes(rs), row_sigs(CAM, rs)
    )
    left, n = 8640 - len(rs), 0
    while left:
        more = rows(min(360, left), rs[-1].end_ms + 10_000 * (8640 - len(rs) - left), rng,
                    len(rs) + 1 + n * 360)  # fmt: skip
        seal(store, CAM, 2 + n, more, sign_batch(CAM, 2 + n, more), block=3 + n)
        left, n = left - len(more), n + 1
    shop("day", "-i", "REC", *ENC, "-crf", "28")
    t = time.monotonic()
    out = verify_upload(store, DEP, str(shop.dir / "day.mp4"), None, None, None)
    elapsed = time.monotonic() - t
    assert out["candidates_checked"] == 8640 + len(rs)  # the real rows are backed up too
    assert out["verdict"] == "content_match", out
    assert elapsed < 10, elapsed
    spans = [s for s in out["match"]["spans"] if s["type"] in ("matched", "partial")]
    assert [s["seq"] for s in spans] == [1, 2, 3, 4, 5, 6] and out["basis"] == "perceptual"
    assert all((s["trust"], s["pq_signature"]) == ("sealed", "valid") for s in spans)
    assert (out["trust"], out["pq_signature"]) == ("sealed", "valid")  # the reference rows'
    assert out["notes"][0] == verify.PERCEPTUAL

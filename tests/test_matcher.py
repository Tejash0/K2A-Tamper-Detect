"""One test per review finding on server.verify.match (Stage 1 rounds 1 and 2: C* and A*).

Synthetic tracks: each frame carries the word of the recorded 1.25 s bucket its source time
falls in, so the archive truth (the rows' k2a) is known without running the matcher. Their
bits change only at bucket edges, so the fit is flat for up to half a bucket (FLAT below).
Every decision is checked to be one exact partition of the upload.
"""

import os
import random
import re
import shutil
import time
from dataclasses import replace

import pytest
from conftest import clip_path
from server_helpers import (
    DEP,
    ENC,
    PUB,
    assert_partition,
    cam_hex,
    cand,
    ffmpeg,
    kinds,
    record_like_edge,
    register,
    root_of,
    row_sigs,
    seal,
    sign_batch,
)

from k2a import hash_v2, record
from server import verify
from server.api import verify_upload
from server.store import Store

A, B, C = cam_hex("cam-a"), cam_hex("cam-b"), cam_hex("cam-c")
T0 = 1_700_000_000_000  # ms
SHOP = clip_path("Shoplifting", "Shoplifting003_x264.mp4")
FLAT = hash_v2.BUCKET_S / 2 + 0.1  # synthetic offsets are known to about half a bucket


def words(rng: random.Random, n: int = 8) -> list[int]:
    return [rng.getrandbits(32) for _ in range(n)]


def track(*parts: tuple[list[int], float, float], fps: int = 10, speed: float = 1.0):
    """Frames at fps from parts (bucket words, source from_s, to_s), played back to back;
    speed < 1 plays them slower than recorded."""
    pts, bits, t = [], [], 0.0
    for ws, a, b in parts:
        n = round((b - a) / speed * fps)
        for i in range(n):
            pts.append(round(t + i / fps, 6))
            bits.append(ws[min(len(ws) - 1, int((a + i * speed / fps) // hash_v2.BUCKET_S))])
        t += n / fps
    return pts, bits


def run(pts, bits, rows, **kw) -> verify.Decision:
    d = verify.match(pts, bits, rows, **kw)
    if d.spans:
        assert_partition(d, len(pts) and pts[-1] + (pts[1] - pts[0]))
    return d


def events(d: verify.Decision) -> list[tuple[str, int | None]]:
    return [(e.type, e.seq) for e in d.recording]


def skipped(d: verify.Decision) -> tuple[float, float]:
    """The bounds of recorded footage a junction note says the upload skips."""
    (n,) = [n for n in d.notes if "skips" in n]
    lo, _, hi = re.search(r"skips ([0-9.]+)( to ([0-9.]+))? s", n).groups()
    return float(lo), float(hi or lo)


# --- C1: same-camera footage the archive does not hold is never an affirmative match --------


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    if shutil.which("ffmpeg") is None or not os.path.exists(SHOP):
        pytest.skip(f"needs ffmpeg and {SHOP}")
    tmp = tmp_path_factory.mktemp("negatives")
    _, rows = record_like_edge(["-i", SHOP, "-t", "60"], tmp / "segs", A)
    return tmp, rows


def window(shop, start: int, crf: int) -> verify.Decision:
    tmp, rows = shop
    path = str(tmp / f"w{start}_{crf}.mp4")
    ffmpeg("-ss", str(start), "-i", SHOP, "-t", "10", *ENC, "-crf", str(crf), path)
    return verify.decide(verify.inspect(path), [], rows)


@pytest.mark.parametrize("start", [72, 90, 100, 132, 138, 144])  # affirmative in round 1
def test_c1_same_camera_negatives_are_not_affirmative(shop, start):
    for crf in (23, 28):
        assert window(shop, start, crf).verdict not in ("content_match", "edited")


@pytest.mark.slow
def test_c1_same_camera_negatives_full_sweep(shop):
    """Every 10 s window from 60 s to 350 s (step 6 s), CRF 23 and 28: zero affirmative."""
    got = [window(shop, s, crf).verdict for s in range(60, 351, 6) for crf in (23, 28)]
    assert not [v for v in got if v in ("content_match", "edited")], got


# --- C2 / round 2 #5: evidence is bound to the whole committed row -------------------------


@pytest.mark.parametrize("field", ["sha256", "event_flag"])
def test_c2_replaced_row_gets_no_trust(tmp_path, monkeypatch, field):
    store = Store(str(tmp_path / "s.sqlite3"))
    path = tmp_path / "x.mp4"
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + random.Random(1).randbytes(4000))
    rs = [record.Row(1, T0, 10_000, 0, verify.sha256_file(str(path)), "0x" + "ab" * 32)]
    register(store, A)
    sig = sign_batch(A, 1, rs)
    seal(store, A, 1, rs, sig, block=2)
    store.put_camera_key(A, PUB)
    store.put_backup_batch(A, 1, "0x" + root_of(A, rs).hex(), sig, rs, row_sigs(A, rs))
    good = verify_upload(store, DEP, str(path), None, None, None)
    assert (good["verdict"], good["basis"], good["trust"]) == ("exact", "sha256", "sealed")
    real, calls = store.evidence, []

    def swapped(c):  # the index was refreshed: another committed row at this camera + seq
        calls.append(c)
        ev = real(c)
        other = replace(ev.row, **{field: "0x" + "cd" * 32 if field == "sha256" else 1})
        return replace(ev, row=other, chain_row=other, backup_row=other)

    monkeypatch.setattr(store, "evidence", swapped)
    out = verify_upload(store, DEP, str(path), None, None, None)
    assert out["verdict"] == "exact" and len(calls) == 2  # retried once
    assert (out["trust"], out["pq_signature"]) == ("unknown", None)
    assert out["match"]["spans"][0]["trust"] == "unknown" and "event_flag" not in out["match"]
    assert any("changed in the store" in n for n in out["notes"])
    store.close()


# --- C3 / round 2 #1 and #3: one partition of the whole upload -----------------------------


def test_c3_unknown_middle_is_unresolved_not_matched():
    rng = random.Random(3)
    w1, w2, w3 = words(rng), words(rng), words(rng)
    rows = [cand(A, 1, w1, T0), cand(A, 3, w3, T0 + 20_000)]  # seq 2 is not in the store
    d = run(*track((w1, 0, 10), (w2, 0, 10), (w3, 0, 10)), rows)
    assert d.verdict == "inconclusive"
    (u,) = [s for s in d.spans if s.type == "unresolved" and s.upload_to_s - s.upload_from_s > 2]
    assert (u.upload_from_s, u.upload_to_s) == pytest.approx((10, 20), abs=FLAT)


def test_c3_short_unknown_tail_is_shown_and_blocks_a_whole_file_match():
    rng = random.Random(4)
    w1 = words(rng)
    d = run(*track((w1, 0, 10), (words(rng), 0, 3)), [cand(A, 1, w1, T0)])
    assert d.verdict == "inconclusive" and kinds(d)[-1] == ("unresolved", None)
    sliver = run(*track((w1, 0, 10), (words(rng), 0, 0.7)), [cand(A, 1, w1, T0)])
    assert sliver.spans[-1].type == "unresolved" and sliver.spans[-1].upload_to_s == 10.7


def test_c3_tail_that_fits_two_places_is_unresolved_not_foreign():
    rng = random.Random(5)
    w1, tail = words(rng), words(rng, 4)
    rows = [cand(A, 1, w1, T0), cand(B, 7, tail + words(rng, 4), T0), cand(C, 9, tail, T0)]
    d = run(*track((w1, 0, 10), (tail, 0, 5)), rows)
    assert d.verdict == "inconclusive"
    assert kinds(d)[-1] == ("unresolved", None) and ("foreign", None) not in kinds(d)
    assert any("other recorded footage fits" in n for n in d.notes)


def test_c3_truncated_upload_is_carried_through_every_return(monkeypatch):
    rng = random.Random(6)
    w1, w2 = words(rng), words(rng)
    rows = [cand(A, 1, w1, T0), cand(A, 2, w2, T0 + 10_000)]
    pts, bits = track((w1, 0, 10), (w2, 0, 10))
    assert run(pts, bits, rows).verdict == "content_match"
    assert run(pts, bits, rows, truncated=True).verdict == "inconclusive"
    assert run(pts[:10], bits[:10], rows, truncated=True).verdict == "inconclusive"  # too short
    assert run(*track((words(rng), 0, 10)), rows, truncated=True).verdict == "inconclusive"
    monkeypatch.setattr(verify, "MAX_TRACK_S", 12.0)
    d = run(pts, bits, rows)
    assert d.verdict == "inconclusive" and kinds(d)[-1] == ("unresolved", None)
    assert any("only the first" in n for n in d.notes)


def test_round2_3_rows_with_short_durations_do_not_overlap():
    rng = random.Random(7)
    w1, w2 = words(rng), words(rng)
    rows = [cand(A, 1, w1, T0, duration_ms=9_970), cand(A, 2, w2, T0 + 9_970)]
    d = run(*track((w1, 0, 9.97), (w2, 0, 10)), rows)
    assert d.verdict in ("content_match", "inconclusive")
    (s1,) = [s for s in d.spans if s.seq == 1]
    assert s1.record_to_s <= 9.97 and s1.upload_to_s <= 10.0 + FLAT


def test_sub_millisecond_tail_is_not_a_zero_length_span():
    """Stage 2 cut_segment export: the last run ended 0.4 ms before the track did, and that
    tail was reported as unresolved 50.0-50.0 s. Spans are reported in ms; the partition stays
    exact without it."""
    rng = random.Random(40)
    w1, w2 = words(rng), words(rng)
    pts, bits = track((w1, 0, 10), (w2, 0, 10), fps=30)
    pts[-1] += 0.0003  # the last frame a little late: the track ends 0.3 ms after the last bucket
    d = run(pts, bits, [cand(A, 1, w1, T0), cand(A, 2, w2, T0 + 10_000)])
    assert d.verdict == "content_match"
    assert [(s.type, s.seq) for s in d.spans] == [("matched", 1), ("matched", 2)]
    assert d.spans[-1].upload_to_s == 20.0


def test_a5_sparse_frames_keep_an_ordered_partition():
    rng = random.Random(8)
    w = words(rng, 16)
    pts = [i * 1.25 for i in range(9)] + [15.0 + 5.0 * i for i in range(5)]
    bits = [w[min(15, int(t // 1.25))] for t in pts]
    d = run(pts, bits, [cand(A, 1, w[:8], T0), cand(B, 1, w[8:], T0)])
    assert d.verdict != "content_match" or not [s for s in d.spans if s.type == "partial"]


# --- C4 / A7 / round 2 #2: ambiguity is monotone and order-free ------------------------------


def test_c4_worse_candidate_never_hides_an_ambiguity():
    rng = random.Random(7)
    u = words(rng)
    rows = [cand(A, 1, u, T0), cand(B, 1, u[:6] + words(rng, 2), T0)]  # 10 s and 7.5 s, 0 bits
    pts, bits = track((u, 0, 10))
    assert run(pts, bits, rows).verdict == "ambiguous"
    worse = [w ^ (1 << rng.randrange(32)) for w in u[:7]] + u[7:]  # a 7-bit 10 s hit
    assert run(pts, bits, rows + [cand(C, 1, worse, T0)]).verdict == "ambiguous"


def test_c4_runner_up_just_over_threshold_still_ambiguous():
    rng = random.Random(8)
    u = words(rng)
    twelve = [w ^ (1 << 3) ^ ((1 << 9) if i < 4 else 0) for i, w in enumerate(u)]  # 12 bits
    thirteen = [w ^ (1 << 5) ^ ((1 << 11) if i < 5 else 0) for i, w in enumerate(u)]  # 13
    d = run(*track((u, 0, 10)), [cand(A, 1, twelve, T0), cand(B, 1, thirteen, T0)])
    assert d.verdict == "ambiguous" and {c.camera for c, _ in d.alternatives} == {A, B}


def test_round2_2_decoys_and_archive_order_never_pick_a_camera():
    rng = random.Random(21)
    u = words(rng)
    twins = [cand(A, 1, u, T0), cand(B, 1, u, T0)]
    decoys = [  # 63 rows per upload word, each sharing one bucket word with it
        cand(C, 100 + 8 * i + k, [u[k]] + words(rng, 7), T0 + 10_000 * (8 * i + k + 1))
        for i in range(63)
        for k in range(8)
    ]
    pts, bits = track((u, 0, 10))
    for rows in (twins + decoys, decoys + twins[::-1], twins[::-1] + decoys[::-1]):
        assert run(pts, bits, rows).verdict == "ambiguous"


def test_a7_rival_with_an_exact_prefix_is_found():
    rng = random.Random(22)
    w1 = words(rng)
    w2 = w1[:5] + [w ^ 0b1111 for w in w1[5:]]  # 5 of 8 buckets exact, 12 bits in all
    d = run(*track((w1, 0, 10)), [cand(A, 1, w1, T0), cand(B, 1, w2, T0)])
    assert d.verdict == "ambiguous"


def test_a7_ambiguous_stretch_in_foreign_footage_is_ambiguous_not_no_match():
    rng = random.Random(9)
    u = words(rng)
    d = run(*track((u, 0, 10), (words(rng, 16), 0, 20)), [cand(A, 1, u, T0), cand(B, 1, u, T0)])
    assert d.verdict == "ambiguous"


def test_a8_rival_is_scored_on_the_same_overlap():
    row = cand(A, 1, [0] * 8, T0)
    us = 1_250_000

    def bucket(k, dist, start):
        return verify._Bucket(row, k, start + k * us, start + (k + 1) * us, dist, 0, 0)

    mine = verify._Run(A, 0, [bucket(k, d, 0) for k, d in enumerate([2, 2, 1, 1, 2, 2, 1, 1])])
    tr, work = verify._Track([i / 10 for i in range(200)], [0] * 200), verify._Work()
    other = [bucket(k, d, 4 * us) for k, d in enumerate([6, 6, 0, 0])]  # [5, 10) s
    assert verify._rival(tr, mine, {(B, 0): [other]}, work) is None  # 12 bits vs 6 there
    close = [bucket(k, d, 4 * us) for k, d in enumerate([1, 1, 2, 1])]
    assert verify._rival(tr, mine, {(B, 0): [close]}, work) is not None


def test_a8_continuation_with_an_equal_other_camera_is_not_a_jump():
    rng = random.Random(18)
    w1, w2 = words(rng), words(rng)
    near2 = [w ^ (1 << 7) for w in w2[:5]] + w2[5:]  # seq 2 at 5 bits
    rows = [cand(A, 1, w1, T0), cand(A, 2, near2, T0 + 10_000), cand(B, 99, w2, T0)]
    d = run(*track((w1, 0, 10), (w2, 0, 10)), rows)
    assert d.verdict in ("content_match", "ambiguous", "inconclusive"), d
    assert not any("another camera" in n for n in d.notes)


# --- C5 / round 2 #6: junctions ------------------------------------------------------------


def test_c5_cut_inside_a_bucket_is_missing_footage():
    rng = random.Random(10)
    w1, w2 = words(rng), words(rng)
    rows = [cand(A, 1, w1, T0), cand(A, 2, w2, T0 + 10_000)]
    d = run(*track((w1, 0, 7), (w2, 0, 10)), rows)  # seq 1 cut at 7 s, mid-bucket
    assert d.verdict == "edited" and ("missing", 1) in events(d)
    lo, hi = skipped(d)
    assert lo - FLAT <= 3 <= hi + FLAT


def test_c5_short_replacement_is_missing_plus_unresolved():
    rng = random.Random(11)
    w1, w2, w3 = words(rng), words(rng), words(rng)
    rows = [cand(A, 1, w1, T0), cand(A, 2, w2, T0 + 10_000), cand(A, 3, w3, T0 + 20_000)]
    d = run(*track((w1, 0, 10), (words(rng, 2), 0, 2.5), (w3, 0, 10)), rows)
    assert d.verdict == "edited" and ("missing", 2) in events(d)
    assert ("unresolved", None) in kinds(d)
    (s3,) = [s for s in d.spans if s.seq == 3]
    assert s3.type == "matched" and s3.offset_s == pytest.approx(12.5, abs=FLAT)


def test_round2_6_intact_short_row_between_edits_is_not_altered():
    rng = random.Random(23)
    ws = [words(rng), words(rng), words(rng, 2), words(rng), words(rng)]
    durations, starts = [10_000, 10_000, 2_000, 10_000, 10_000], [0]
    for d_ms in durations[:-1]:
        starts.append(starts[-1] + d_ms)
    trio = zip(ws, starts, durations, strict=True)
    rows = [cand(A, i + 1, w, T0 + s, d) for i, (w, s, d) in enumerate(trio)]
    up = track(
        (ws[0], 0, 10), (words(rng), 0, 10), (ws[2], 0, 2), (words(rng), 0, 10), (ws[4], 0, 10)
    )
    d = run(*up, rows)
    assert d.verdict == "edited"
    altered = {s.seq for s in d.spans if s.type == "altered"}
    assert altered == {2, 4} and not [s for s in d.spans if s.type == "altered" and s.distance == 0]


def test_a7_altered_middle_keeps_both_sides():
    rng = random.Random(17)
    w1, w2 = words(rng), words(rng)
    rows = [cand(A, 1, w1, T0), cand(A, 2, w2, T0 + 10_000)]
    edit = w1[:3] + words(rng, 2) + w1[5:]
    d = run(*track((edit, 0, 10), (w2, 0, 10)), rows)
    assert d.verdict == "edited"
    assert kinds(d) == [("partial", 1), ("altered", 1), ("partial", 1), ("matched", 2)]


def test_a6_intact_short_segment_is_matched():
    rng = random.Random(16)
    w1, w2, w3 = words(rng), words(rng, 2), words(rng)
    rows = [
        cand(A, 1, w1, T0),
        cand(A, 2, w2, T0 + 10_000, duration_ms=2_000),  # one whole bucket
        cand(A, 3, w3, T0 + 12_000),
    ]
    d = run(*track((w1, 0, 10), (w2, 0, 2), (w3, 0, 10)), rows)
    assert d.verdict == "content_match", d
    assert [t for t, _ in kinds(d)] == ["matched", "matched", "matched"]


# --- C6: Hamming-near seeding --------------------------------------------------------------


def test_c6_one_bit_off_in_every_bucket_still_matches():
    rng = random.Random(12)
    u = words(rng)
    row = cand(A, 1, [w ^ (1 << (i * 3)) for i, w in enumerate(u)], T0)
    d = run(*track((u, 0, 10)), [row])
    assert d.verdict == "content_match" and [s.distance for s in d.spans if s.seq] == [8]


# --- C7 / round 2 #8: budgets end in an explicit incomplete note, bounded ------------------


def test_c7_exact_hit_is_not_decoded(tmp_path, monkeypatch):
    store = Store(str(tmp_path / "s.sqlite3"))
    path = tmp_path / "x.mp4"
    path.write_bytes(b"not decodable at all")
    rs = [record.Row(1, T0, 10_000, 0, verify.sha256_file(str(path)), "0x" + "ab" * 32)]
    register(store, A)
    seal(store, A, 1, rs, sign_batch(A, 1, rs), block=2)
    monkeypatch.setattr(verify, "inspect", lambda *a, **k: pytest.fail("decoded an exact hit"))
    out = verify_upload(store, DEP, str(path), None, None, None)
    assert out["verdict"] == "exact" and out["file"]["frames"] is None
    store.close()


@pytest.mark.parametrize("cap", ["MAX_ROWS", "MAX_SEEDS", "MAX_MAPPINGS", "MAX_HITS", "MAX_WALKS"])
def test_c7_every_cap_is_reported_and_abstains(monkeypatch, cap):
    rng = random.Random(13)
    u = words(rng)
    rows = [cand(A, 1, u, T0)] + [
        cand(A, 2 + i, words(rng), T0 + 10_000 * (i + 1)) for i in range(5)
    ]
    monkeypatch.setattr(verify, cap, 0)
    d = run(*track((u, 0, 10)), rows)
    assert d.verdict == "inconclusive" and any("search incomplete" in n for n in d.notes)


def test_round2_8_static_track_against_a_quiet_camera_day_is_bounded():
    """C's case: 600 s of one static picture (30 fps) against 8,640 quiet rows."""
    rng = random.Random(1)
    w = rng.getrandbits(32)
    rows = [
        cand(
            A,
            i + 1,
            [w ^ (1 << rng.randrange(32)) if rng.random() < 0.5 else w] * 8,
            T0 + 10_000 * i,
        )
        for i in range(8640)
    ]
    t = time.monotonic()
    d = verify.match([i / 30 for i in range(18_000)], [w] * 18_000, rows)
    assert time.monotonic() - t < 5
    assert d.verdict == "inconclusive" and any("search incomplete" in n for n in d.notes)


def test_c7_decode_budget_marks_the_upload_truncated(tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not on PATH")
    path = str(tmp_path / "c.mp4")
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10", "-t", "5", *ENC, path)
    assert not verify.inspect(path).truncated
    assert verify.inspect(path, budget_s=0).truncated


def test_round2_8_ntsc_frame_rate_over_ten_minutes():
    """29.97 fps: frame steps (1001/30000 s) never divide a bucket; all 10 min must match."""
    rng = random.Random(27)
    ws = words(rng, 480)
    pts = [i * 1001 / 30000 for i in range(17_982)]
    bits = [ws[int(t // hash_v2.BUCKET_S)] for t in pts]
    rows = [cand(A, k + 1, ws[8 * k : 8 * k + 8], T0 + 10_000 * k) for k in range(60)]
    d = run(pts, bits, rows)
    assert d.verdict == "content_match", d.notes
    assert [s.seq for s in d.spans if s.type == "matched"] == list(range(1, 61))


# --- C8 / round 2 #7: offsets carry their uncertainty; drift is not an edit ------------------


def test_c8_flat_score_reports_an_offset_range(tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not on PATH")
    src = ["-f", "lavfi", "-i", "mandelbrot=size=160x120:rate=30", "-t", "20"]
    rec, rows = record_like_edge(src, tmp_path / "segs", A)
    path = str(tmp_path / "trim32.mp4")  # another frame rate: frames no longer line up
    ffmpeg("-ss", "3.7", "-i", rec, "-vf", "fps=32", *ENC, "-crf", "23", path)
    info = verify.inspect(path)
    d = verify.decide(info, [], rows)
    assert_partition(d, info.duration_s)
    assert d.verdict == "content_match", d
    first = next(s for s in d.spans if s.seq)
    lo, hi = first.offset_range_s
    assert lo - 1 / 32 <= -3.7 <= hi + 1 / 32 and lo <= first.offset_s <= hi


def test_round2_7_slow_playback_is_not_a_repeat_or_a_cut():
    rng = random.Random(24)
    ws = [words(rng) for _ in range(3)]
    rows = [cand(A, i + 1, w, T0 + 10_000 * i) for i, w in enumerate(ws)]
    d = run(*track(*[(w, 0, 10) for w in ws], speed=0.95), rows)  # 5 % slower
    assert d.verdict != "edited", d.notes
    assert not any("repeats" in n or "skips" in n for n in d.notes)


# --- C9 / round 2 #4: outages only from consecutive seqs; index holes unresolved -------------


def test_c9_recording_gap_between_consecutive_seqs_is_not_an_edit():
    rng = random.Random(14)
    w1, w2 = words(rng), words(rng)
    rows = [cand(A, 1, w1, T0), cand(A, 2, w2, T0 + 610_000)]  # a 10 min outage between
    d = run(*track((w1, 0, 10), (w2, 0, 10)), rows)
    assert d.verdict == "content_match" and [t for t, _ in events(d)] == ["gap"]
    assert any("recording gap" in n for n in d.notes)


def test_round2_4_index_hole_is_unindexed_not_an_outage():
    rng = random.Random(25)
    w1, w3 = words(rng), words(rng)
    rows = [cand(A, 1, w1, T0), cand(A, 3, w3, T0 + 20_000)]  # seq 2 missing from the store
    d = run(*track((w1, 0, 10), (w3, 0, 10)), rows)
    assert d.verdict == "inconclusive" and [t for t, _ in events(d)] == ["unindexed"]
    assert not any("recording gap" in n for n in d.notes)


def test_round2_4_missing_footage_counts_known_rows_only():
    rng = random.Random(26)
    w1, w2, w3 = words(rng), words(rng, 3), words(rng)
    rows = [cand(A, 1, w1, T0), cand(A, 2, w2, T0 + 10_000, 3_750), cand(A, 3, w3, T0 + 600_000)]
    d = run(*track((w1, 0, 10), (w3, 0, 10)), rows)  # skips seq 2 (3.75 s) and an outage
    assert d.verdict == "edited" and ("missing", 2) in events(d) and ("gap", 3) in events(d)
    lo, hi = skipped(d)
    assert lo - FLAT <= 3.75 <= hi + FLAT
    rows = [cand(A, 1, w1, T0), cand(A, 2, words(rng), T0 + 10_000), cand(A, 3, w3, T0 + 20_000)]
    assert ("missing", 2) in events(run(*track((w1, 0, 10), (w3, 0, 10)), rows))


# --- C10 / A1 / A round 2 #9: the track is normalised once, whatever its timestamps --------


def test_c10_empty_one_frame_and_unordered_tracks():
    rng = random.Random(15)
    u = words(rng)
    rows = [cand(A, 1, u, T0)]
    assert verify.match([], [], rows).verdict == "no_match"
    assert verify.match([1.0], [5], rows).verdict == "no_match"
    pts, bits = track((u, 0, 10))
    order = list(range(len(pts)))
    random.Random(1).shuffle(order)
    shuffled = verify.match([pts[i] for i in order], [bits[i] for i in order], rows)
    assert shuffled == verify.match(pts, bits, rows)


def test_a1_extents_are_clamped_and_bad_times_dropped():
    tr = verify._Track([0.0, -4e9], [1, 2])  # would span 4e9 s
    assert tr.n == 1 and tr.end - tr.start == 0 and tr.cut
    tr = verify._Track([0.0, 599.0], [1, 2])  # the median step would end it at 1,198 s
    assert tr.end - tr.start == 600_000_000 and tr.cut
    tr = verify._Track([10.0, *range(10)], [0] * 11)
    assert (tr.start, tr.end) == (0, 11_000_000)  # from the earliest frame, not the first
    assert verify.match([0.0, 1e20, float("nan")], [0, 0, 0], []).verdict == "inconclusive"


def test_a9_rows_overlapping_a_window_are_all_found():
    rows = verify._Rows(*(lambda rs: (rs, [r.start_ms for r in rs], 10_000))(
        [cand(A, 1, [1] * 8, 0, 10_000), cand(A, 2, [2] * 8, 5_000, 1_000)]
    ))  # fmt: skip
    assert [r.seq for r in rows.near(8_000_000, 18_000_000)] == [1]


def test_a4c_seed_near_a_fitted_alignment_is_still_walked():
    """seq 2 with its first 0.4 s cut, right after seq 1: its alignment is 0.4 s from seq 1's,
    which round 2 skipped, labelling real footage foreign."""
    rng = random.Random(28)
    w1, w2 = words(rng), words(rng)
    rows = [cand(A, 1, w1, T0), cand(A, 2, w2, T0 + 10_000)]
    d = run(*track((w1, 0, 10), (w2, 0.4, 10)), rows)
    assert ("foreign", None) not in kinds(d) and d.verdict != "edited"
    assert 2 in [s.seq for s in d.spans if s.type in ("matched", "partial")]


def test_cut_off_upload_with_edit_evidence_is_inconclusive():
    # C round 3: a truncated upload must not get an affirmative "edited".
    rng = random.Random(31)
    w1, wx, w2 = words(rng), words(rng), words(rng)
    rows = [cand(A, 1, w1, T0), cand(A, 2, w2, T0 + 10_000)]
    pts, bits = track((w1, 0, 10), (wx, 0, 10), (w2, 0, 10))
    assert run(pts, bits, rows).verdict == "edited"  # the splice itself is found
    d = run(pts, bits, rows, truncated=True)
    assert d.verdict == "inconclusive"
    assert any(s.type == "foreign" for s in d.spans)  # the evidence is still shown


# --- Stage 2 export oracle: offsets at a flat range's edge; labels from the extent shown ----


def test_offset_at_the_edge_of_its_range_keeps_the_whole_row():
    """Stage 2 crf28: the fit put segment 1 one frame early (the low end of its flat range);
    its first bucket then began a frame before the upload and was dropped, so the whole segment
    showed as partial with 0-1.2 s unresolved."""
    rng = random.Random(41)
    u = words(rng)
    pts, bits = track((u, 0, 10), fps=30)  # the upload is all of the row, by construction
    row = cand(A, 1, u, T0)
    tr, work = verify._Track(pts, bits), verify._Work()
    rows = verify._Rows([row], [row.start_ms], row.duration_ms)
    early = row.start_ms * 1000 - (tr.start - round(tr.step))  # the row starts a frame early
    assert [x.k for x in verify._walk(tr, rows, early, work, 0.5)] == list(range(1, 8))
    walk = verify._walk(tr, rows, early, work)
    assert [x.k for x in walk] == list(range(8))
    run = verify._Run(A, early, walk, (0, round(tr.step)), lo=tr.start, hi=tr.end)
    ((_, _, span),) = verify._content(tr, run)
    assert (span.type, span.upload_from_s, span.upload_to_s) == ("matched", 0.0, 9.967)


def test_row_shown_only_in_part_is_partial_whatever_its_bucket_count():
    """Stage 2 cut_mid: segment 4's first 1.0 s was cut, but its straddling first bucket still
    matched, so all 8 buckets were compared and the row was labelled matched from 0.243 s."""
    rng = random.Random(42)
    row = cand(A, 4, words(rng), T0)
    us = verify.BUCKET_US
    tr = verify._Track([i / 30 for i in range(600)], [0] * 600)
    c = row.start_ms * 1000 - 9_000_000  # the row would start 9.0 s into the upload
    buckets = [verify._Bucket(row, k, 9_000_000 + k * us, 9_000_000 + (k + 1) * us, 1, 0, 0)
               for k in range(8)]  # fmt: skip
    clipped = verify._Run(
        A, c, buckets, (0, 0), lo=9_243_000, hi=19_000_000
    )  # a junction at 9.243 s
    ((_, _, span),) = verify._content(tr, clipped)
    assert (span.type, span.record_from_s) == ("partial", 0.243)
    whole = replace(clipped, lo=9_000_000)
    assert verify._content(tr, whole)[0][2].type == "matched"


def test_row_missing_its_first_half_second_is_partial():
    # review of the labelling fix: offset uncertainty must not make a cut row "matched".
    rng = random.Random(41)
    w1, w2 = words(rng), words(rng)
    rows = [cand(A, 1, w1, T0), cand(A, 2, w2, T0 + 10_000)]
    d = run(*track((w1, 0, 10), (w2, 0.5, 10), fps=30), rows)
    (s2,) = [s for s in d.spans if s.seq == 2]
    # Bucket-constant synthetic words hide a shift inside a bucket, so only the label is asserted.
    assert s2.type == "partial", s2

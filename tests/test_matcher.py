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

import numpy as np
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
    notes,
    record_like_edge,
    register,
    root_of,
    row_sigs,
    seal,
    sign_batch,
)

from k2a import hash_v2, note, record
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


@pytest.mark.parametrize("field", ["sha256", "event_flag", "note"])
def test_c2_replaced_row_gets_no_trust(tmp_path, monkeypatch, field):
    store = Store(str(tmp_path / "s.sqlite3"))
    path = tmp_path / "x.mp4"
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + random.Random(1).randbytes(4000))
    rs = [record.Row(1, T0, 10_000, 0, verify.sha256_file(str(path)), "0x" + "ab" * 32)]
    register(store, A)
    sig = sign_batch(A, 1, rs)
    seal(store, A, 1, rs, sig, block=2)
    store.put_camera_key(A, PUB)
    store.put_backup_batch(A, 1, "0x" + root_of(A, rs).hex(), sig, rs, notes(rs), row_sigs(A, rs))
    good = verify_upload(store, DEP, str(path), None, None, None)
    assert (good["verdict"], good["basis"], good["trust"]) == ("exact", "sha256", "sealed")
    real, calls = store.evidence, []

    def swapped(c):  # the index was refreshed: another committed row at this camera + seq
        calls.append(c)
        ev = real(c)
        if field == "note":
            return replace(ev, note=bytes(128))
        other = replace(ev.row, **{field: "0x" + "cd" * 32 if field == "sha256" else 1})
        return replace(ev, row=other, chain_row=other, backup_row=other)

    monkeypatch.setattr(store, "evidence", swapped)
    out = verify_upload(store, DEP, str(path), None, None, None)
    assert out["verdict"] == "exact" and len(calls) == 2  # retried once
    assert (out["trust"], out["pq_signature"]) == ("unknown", None)
    assert out["match"]["spans"][0]["trust"] == "unknown" and "event_flag" not in out["match"]
    assert any("changed in the store" in n for n in out["notes"])
    store.close()


def test_a_note_changed_on_the_server_raises_the_tamper_warning(tmp_path):
    """The notes come from the backup, the seal from the chain: one changed byte of one row's
    note breaks the camera's signature over the batch, whichever row was asked about."""
    store = Store(str(tmp_path / "s.sqlite3"))
    path = tmp_path / "x.mp4"
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + random.Random(1).randbytes(4000))
    sha = verify.sha256_file(str(path))
    rs = [
        record.Row(i + 1, T0 + 10_000 * i, 10_000, 0, h, "0x" + "ab" * 32)
        for i, h in enumerate((sha, "0x" + "12" * 32))
    ]
    register(store, A)
    sig = sign_batch(A, 1, rs)
    seal(store, A, 1, rs, sig, block=2)
    store.put_camera_key(A, PUB)
    store.put_backup_batch(A, 1, "0x" + root_of(A, rs).hex(), sig, rs, notes(rs), row_sigs(A, rs))
    assert verify_upload(store, DEP, str(path), None, None, None)["trust"] == "sealed"
    for seq in (2, 1):  # its neighbour's note, then its own too
        n = notes(rs)[seq - 1]
        store._db.execute(
            "UPDATE backup_rows SET note = ? WHERE seq = ?", (bytes([n[0] ^ 1]) + n[1:], seq)
        )
        out = verify_upload(store, DEP, str(path), None, None, None)
        assert (out["verdict"], out["trust"]) == ("exact", "unknown")
        assert any("TAMPER" in x for x in out["notes"]), out["notes"]
    store.close()


def test_the_store_hands_each_row_its_own_note(tmp_path):
    """A sealed row has the note backed up with it; a row known only from the chain has none and
    is matched by its hash alone."""
    want = [r._replace(k2a=hash_v2.digest(STILL)) for r in still_rows(12, speed=5)]
    rs = [record.Row(r.seq, r.start_ms, r.duration_ms, 0, r.sha256, r.k2a) for r in want]
    ns = [r.note for r in want]
    at = np.arange(200, 800) / 10
    for backed_up in (True, False):
        store = Store(str(tmp_path / f"{backed_up}.sqlite3"))
        register(store, A)
        sig = sign_batch(A, 1, rs, ns=ns)
        seal(store, A, 1, rs, sig, block=2)
        store.put_camera_key(A, PUB)
        root = "0x" + root_of(A, rs).hex()
        if backed_up:
            store.put_backup_batch(A, 1, root, sig, rs, ns, row_sigs(A, rs, ns=ns))
        got = list(store.candidates(None, None, None))
        chain = [r for r in got if r.source == "chain"]
        assert chain == (want if backed_up else [r._replace(note=None) for r in want])
        assert store.by_sha(want[3].sha256)[0] == chain[3]
        for r in got:
            ev = store.evidence(r)
            assert ev.note == r.note and verify.same_row(ev, r)
            assert verify.trust(ev, DEP)[0] == ("sealed" if backed_up else "unknown")
        assert still_run(at, got, speed=5).verdict == ("inconclusive" if backed_up else "ambiguous")
        if not backed_up:  # the backup arrives after the row was matched: same row, now sealed
            store.put_backup_batch(A, 1, root, sig, rs, ns, row_sigs(A, rs, ns=ns))
            ev = store.evidence(chain[3])
            assert verify.same_row(ev, chain[3]) and verify.trust(ev, DEP)[0] == "sealed"
        store.close()


def test_backup_copies_do_not_use_up_the_row_budget(monkeypatch):
    """Review fix: an archive in which every sealed row is also backed up reached the row budget
    at half its size, and rows not sealed yet, read last, were never compared."""
    monkeypatch.setattr(verify, "MAX_ROWS", 5)
    rng = random.Random(8)
    ws = [words(rng) for _ in range(5)]
    rows = [cand(A, i + 1, w, T0 + 10_000 * i) for i, w in enumerate(ws)]
    copies = [r._replace(source="backup") for r in rows]
    d = run(*track((ws[4], 0, 10)), rows[:4] + copies)  # row 5 is not sealed yet
    assert (d.verdict, d.checked) == ("content_match", 5)
    more = cand(A, 6, words(rng), T0 + 50_000)
    assert any("incomplete" in n for n in run(*track((ws[4], 0, 10)), [*rows, more]).notes)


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
    m = verify.MATCH_BITS
    worse = [w ^ (1 << rng.randrange(32)) for w in u[:m]] + u[m:]  # a 10 s hit at the threshold
    assert run(pts, bits, rows + [cand(C, 1, worse, T0)]).verdict == "ambiguous"


def test_c4_runner_up_just_over_threshold_still_ambiguous():
    rng = random.Random(8)
    u = words(rng)
    m = verify.MATCH_BITS
    at = [w ^ (1 << 3) if i < m else w for i, w in enumerate(u)]  # MATCH_BITS bits
    over = [w ^ (1 << 5) if i <= m else w for i, w in enumerate(u)]  # one more
    d = run(*track((u, 0, 10)), [cand(A, 1, at, T0), cand(B, 1, over, T0)])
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


def test_a_still_scene_names_every_time_it_could_be():
    rng = random.Random(81)
    still, other = words(rng, 1) * 8, words(rng)
    rows = [cand(A, i + 1, still, T0 + 10_000 * i) for i in range(3)]  # 0-30 s still
    rows += [cand(A, 4, other, T0 + 30_000), cand(A, 5, still, T0 + 40_000)]
    pts, bits = track((still, 0, 10))
    d = run(pts, bits, rows)
    assert d.verdict == "ambiguous" and not d.more_places
    ((f, t),) = {(p.upload_from_s, p.upload_to_s) for p in d.places}
    assert f == 0 and t > 9.9
    at = [(p.camera, p.from_seq, p.to_seq, p.from_ms - T0, p.to_ms - T0) for p in d.places]
    assert at == [(A, 1, 3, 0, 30_000), (A, 5, 5, 40_000, 50_000)]
    assert run(pts, bits, rows[::-1]).places == d.places  # archive order never matters
    two = run(pts, bits, [*rows, cand(B, 9, still, T0)])
    assert [p.camera for p in two.places].count(B) == 1 and len(two.places) == 3


def test_a_lone_quiet_match_names_its_time():
    w = words(random.Random(82), 1)[0]
    quiet = [w] * 4 + [w ^ 0b1111111] * 4  # one small change: too little to settle it
    d = run(*track((quiet, 0, 10)), [cand(A, 3, quiet, T0)])
    assert d.verdict == "inconclusive"
    assert [(p.from_seq, p.to_seq, p.from_ms, p.to_ms) for p in d.places] == [
        (3, 3, T0, T0 + 10_000)
    ]


def test_places_are_capped_and_say_so(monkeypatch):
    still = words(random.Random(83), 1) * 8
    rows = [cand(A, 2 * i + 1, still, T0 + 20_000 * i) for i in range(5)]  # 10 s gaps
    pts, bits = track((still, 0, 10))
    assert len(run(pts, bits, rows).places) == 5 and not run(pts, bits, rows).more_places
    monkeypatch.setattr(verify, "MAX_TIMES", 3)
    d = run(pts, bits, rows)
    assert len(d.places) == 3 and d.more_places
    monkeypatch.setattr(verify, "MAX_TIMES", 20)
    monkeypatch.setattr(verify, "MAX_WALKS", 60)  # the search itself is cut: others may exist
    d = run(pts, bits, rows)
    assert d.more_places


def test_places_are_those_of_the_longest_stretch():
    """Practice run: scraps of a few seconds each listed their own times and hid the real one."""
    rng = random.Random(85)
    s1, s2 = words(rng, 1) * 8, words(rng, 1) * 8
    rows = [cand(A, i + 1, w, T0 + 10_000 * i) for i, w in enumerate((s1, s1, s2, s2))]
    d = run(*track((s1, 0, 10), (s1, 0, 5), (words(rng), 0, 5), (s2, 0, 5)), rows)
    assert d.verdict == "ambiguous"
    assert [(p.from_seq, p.to_seq) for p in d.places] == [(1, 2)]


STILL = [0x5A5A5A5A] * 8


def light(t, speed=1.0):
    """Levels of a still scene whose 16 areas drift with the light, at recorded seconds t."""
    t, k = np.asarray(t, dtype=float)[:, None] * speed, np.arange(note.AREAS)
    return 100 + 3 * k + 2 * np.sin(t / (9 + k) + k) + 1.5 * np.sin(t / (23 + 2 * k) + 2 * k)


def drift(t, speed):
    """Levels that only ever move apart: half the areas brighten, half darken."""
    return 100 + speed * np.asarray(t, dtype=float)[:, None] * np.repeat([0.5, -0.5], 8)


def still_rows(n, speed=1.0, skip=(), level=light):
    """n still segments of 10 s, each with the note of its own light."""
    out = []
    for i in range(n):
        at = 10 * i + np.arange(100) / 10
        lv = level(at, speed)
        b = ((at - 10 * i) / hash_v2.BUCKET_S + 1e-9).astype(int)
        data = np.round([lv[b == k].mean(0) for k in range(8)]).astype(np.uint8).tobytes()
        if i + 1 not in skip:
            out.append(cand(A, i + 1, STILL, T0 + 10_000 * i)._replace(note=data))
    return out


def still_run(times, rows, speed=1.0):
    """An upload showing the still scene at these recorded seconds (10 fps)."""
    pts = [i / 10 for i in range(len(times))]
    bits = [STILL[0]] * len(times)
    d = verify.match(pts, bits, rows, levels=light(times, speed) + 4)  # a little brighter
    assert_partition(d, len(pts) / 10) if d.spans else None
    return d


def likely(d, at):
    """Whether the matcher names a likely time by the note, and names the right one: at holds the
    recorded second of every 0.1 s of the upload."""
    if not any("brightness" in n for n in d.notes):
        return None
    for s in (s for s in d.spans if s.seq):
        for f in (0.1, 0.5, 0.9):
            x = s.upload_from_s + f * (s.upload_to_s - s.upload_from_s)
            if abs(10 * (s.seq - 1) + x - s.offset_s - at[int(x * 10)]) > 1.3:
                return False
    return True


def test_the_note_names_the_likely_time_of_a_still_scene():
    rows = still_rows(12, speed=5)
    for a, b in ((20, 80), (33.4, 43.4), (61.2, 86.2)):
        at = np.arange(round(a * 10), round(b * 10)) / 10
        d = still_run(at, rows, speed=5)
        assert d.verdict == "inconclusive" and likely(d, at), (a, b, d)  # never a match
        assert min(p.from_ms for p in d.places) == pytest.approx(T0 + 1000 * a, abs=1300)
        assert max(p.to_ms for p in d.places) == pytest.approx(T0 + 1000 * b, abs=1300)
        # without notes it is what it was: some time of this camera
        bare = still_run(at, [r._replace(note=None) for r in rows], speed=5)
        assert bare.verdict == "ambiguous" and bare.places[0].from_seq == 1
    assert still_run(at, rows[::-1], speed=5) == d  # archive order never matters


def test_slow_light_only_shortens_the_list():
    """Moments a few seconds apart have the same light: not placed, but fewer times are listed."""
    at = np.arange(500, 1100) / 10
    d = still_run(at, still_rows(20))
    (p,) = d.places
    assert d.verdict == "ambiguous"
    assert p.from_ms <= T0 + 50_000 and T0 + 110_000 <= p.to_ms
    assert p.to_ms - p.from_ms < 100_000  # of 200 s


def test_the_note_never_places_a_frozen_picture():
    """Even where one recorded segment is just as bright all along: so may unrecorded ones be."""
    rows = still_rows(12, speed=5)
    flat = np.round(light([37.0], speed=5)).astype(np.uint8).tobytes() * hash_v2.BUCKETS
    rows[4] = rows[4]._replace(note=flat)
    d = still_run(np.full(100, 37.0), rows, speed=5)
    assert d.verdict == "ambiguous" and d.places


def test_the_note_never_places_what_was_not_recorded():
    rows, less = still_rows(12, speed=5), still_rows(12, speed=5, skip=(5, 6))
    for a in (40, 44.3, 50):  # wholly in the two missing segments
        at = np.arange(round(a * 10), round(a * 10) + 100) / 10
        assert likely(still_run(at, rows, speed=5), at)
        d = still_run(at, less, speed=5)
        assert d.verdict == "ambiguous" and likely(d, at) is None, (a, d)


def test_a_pause_in_the_video_does_not_move_the_moment():
    at = np.arange(337, 537) / 10
    keep = (at < 41.9) | (at > 44.1)
    pts = list(at[keep] - 33.7)
    d = verify.match(pts, [STILL[0]] * len(pts), still_rows(12, 5), levels=light(at[keep], 5))
    offsets = [s.offset_s + 33.7 - 10 * (s.seq - 1) for s in d.spans if s.seq]
    assert offsets == pytest.approx([0] * len(offsets), abs=0.2) and offsets


def test_the_note_keeps_what_the_hash_has_placed():
    """The still part is as bright as one second later; the moving part says where it is."""
    rows = still_rows(6, speed=0.8)
    moving = words(random.Random(91))
    rows[2] = cand(A, 3, moving, T0 + 20_000)._replace(note=rows[2].note)
    pts, bits = track((STILL, 0, 10), (STILL, 0, 10), (moving, 0, 10))
    t = np.array(pts)
    d = verify.match(pts, bits, rows, levels=light(t + (t < 20), 0.8))
    (s,) = [s for s in d.spans if s.seq == 3]
    assert s.type == "matched" and s.offset_s == pytest.approx(20, abs=0.1)


def test_brightness_alone_never_proves_a_switch_of_cameras():
    rows = still_rows(10, speed=5)
    q, moving = rows[2], words(random.Random(88))
    wobble = np.frombuffer(q.note, np.uint8) + np.tile([-1, 1], 64)
    rows[1] = cand(A, 2, moving, T0 + 10_000 - 10)._replace(note=rows[1].note)
    rows[2] = q._replace(note=wobble.astype(np.uint8).tobytes())
    pts, bits = track((moving, 0, 10), (STILL, 0, 10))
    lv = light(10 + np.array(pts), 5)
    d = verify.match(pts, bits, [*rows, q._replace(camera=B)], levels=lv)
    assert d.verdict != "edited", d


def test_a_moment_without_a_note_cannot_be_ruled_out():
    rows, at = still_rows(12, speed=5), np.arange(200, 500) / 10
    assert likely(still_run(at, rows, speed=5), at)
    rows[8] = rows[8]._replace(note=None)
    assert still_run(at, rows, speed=5).verdict == "ambiguous"


def test_levels_change_nothing_where_no_row_has_a_note(monkeypatch):
    rows = [r._replace(note=None) for r in still_rows(2)]
    pts, bits = [i / 10 for i in range(100)], [STILL[0]] * 100
    for walks in (*range(600, 800, 4), verify.MAX_WALKS):  # wherever the budget runs out
        monkeypatch.setattr(verify, "MAX_WALKS", walks)
        bare = verify.match(pts, bits, rows)
        assert verify.match(pts, bits, rows, levels=np.zeros((100, note.AREAS))) == bare


@pytest.mark.parametrize("speed", [8.0, 5.0, 3.0])
def test_the_note_never_names_one_time_across_a_cut_in_a_short_copy(speed):
    rows = still_rows(8, speed)
    for a, b, end in ((32.5, 35, 37.5), (25, 28, 35), (23, 30, 42), (38, 41, 43.5), (27, 47, 55)):
        at = np.r_[np.arange(200, round(a * 10)), np.arange(round(b * 10), round(end * 10))] / 10
        d = still_run(at, rows, speed)
        assert d.verdict != "content_match" and likely(d, at) is not False, (a, b, end, d)


def test_places_stay_inside_the_recording():
    rows, at = still_rows(6, 0.4, skip=(4,), level=drift), np.arange(100) / 10
    for a in (0, 20, 50):  # the first segment, and either side of the missing one
        d = verify.match(list(at), [STILL[0]] * 100, rows, levels=drift(a + at, 0.4))
        assert d.verdict == "ambiguous" and d.places
        for p in d.places:
            for ms in (p.from_ms, p.to_ms):
                assert any(r.start_ms <= ms <= r.start_ms + 10_000 for r in rows), (a, p)


@pytest.mark.parametrize("speed", [8.0, 5.0, 2.0, 1.0, 0.5, 0.1])
def test_a_cut_in_a_still_scene_is_never_a_whole_file_match(speed):
    rows = still_rows(12, speed)
    for a, b in ((30, 40), (27, 31), (20, 45)):  # recorded seconds the copy leaves out
        at = np.r_[np.arange(0, a * 10), np.arange(b * 10, 800)] / 10
        d = still_run(at, rows, speed)
        assert d.verdict != "content_match" and likely(d, at) is not False, (speed, a, b, d)


def test_a_placed_upload_lists_no_places():
    w = words(random.Random(84))
    d = run(*track((w, 0, 10)), [cand(A, 1, w, T0)])
    assert d.verdict == "content_match" and d.places == []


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

    # MATCH_BITS in all, none of it on [5, 10) s: a rival there is held to AMBIGUOUS_BITS per 8
    # buckets, not to this run's own rate plus AMBIGUOUS_BITS.
    m, amb = verify.MATCH_BITS, verify.AMBIGUOUS_BITS
    mine = verify._Run(A, 0, [bucket(k, d, 0) for k, d in enumerate([1] * m + [0] * (8 - m))])
    work = verify._Work()
    other = [bucket(k, d, 4 * us) for k, d in enumerate([amb // 2 + 1, 0, 0, 0])]  # [5, 10) s
    assert not list(verify._rivals(mine, {(B, 0): [other]}, work))
    close = [bucket(k, d, 4 * us) for k, d in enumerate([amb // 2, 0, 0, 0])]
    assert list(verify._rivals(mine, {(B, 0): [close]}, work)) == [close]


def test_a8_continuation_with_an_equal_other_camera_is_not_a_jump():
    rng = random.Random(18)
    w1, w2 = words(rng), words(rng)
    m = verify.MATCH_BITS
    near2 = [w ^ (1 << 7) for w in w2[:m]] + w2[m:]  # seq 2 at the threshold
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


def test_tail_just_over_the_threshold_is_unresolved_never_foreign():
    """A benign copy whose last segment misses the threshold (1 bit in 5 buckets, as a dev
    half-size copy did) is inconclusive, not edited; a tail that clearly differs from the
    recording along the anchor's alignment is foreign."""
    rng = random.Random(43)
    w1, w2 = words(rng), words(rng)
    rows = [cand(A, 1, w1, T0), cand(A, 2, w2, T0 + 10_000)]
    noisy = [w ^ (1 << 9) if k < 5 else w for k, w in enumerate(w2)]
    d = run(*track((w1, 0, 10), (noisy, 0, 10)), rows)
    assert d.verdict == "inconclusive" and kinds(d) == [("matched", 1), ("unresolved", None)]
    d = run(*track((w1, 0, 10), (words(rng), 0, 10)), rows)
    assert d.verdict == "edited" and kinds(d) == [("matched", 1), ("foreign", None)]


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


def test_c6_one_bit_off_in_every_bucket_still_seeds():
    """No bucket word is exact, so only seeding within one bit finds the alignment (8 bits is
    over MATCH_BITS, so only the seed is checked, not a match)."""
    rng = random.Random(12)
    u = words(rng)
    row = cand(A, 1, [w ^ (1 << (i * 3)) for i, w in enumerate(u)], T0)
    tr = verify._Track(*track((u, 0, 10)))
    _, chosen, _ = verify._seed(tr, [row], verify._Work())
    assert any(cam == A and abs(c - T0 * 1000) < verify.BUCKET_US // 2 for cam, c in chosen)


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


# --- review round 2 on the v3 switch -------------------------------------------


def _rows(*cands) -> verify._Rows:
    rs = sorted(cands, key=lambda c: c.start_ms)
    return verify._Rows(rs, [c.start_ms for c in rs], max(c.duration_ms for c in rs))


def test_pick_leads_with_the_core_fit_not_the_buckets_explained():
    """A5B / C1: of the offsets that fit about as well, the one explaining one more
    end bucket was 11 frames off a trim. One bucket's majority is a frame wide, so only offsets
    at or before the truth keep it: the core fit must win."""
    rng = random.Random(61)
    w1, w2 = words(rng), [w & ~1 for w in words(rng)]  # bit 0 clear around bucket 3
    pts, bits = track((w1, 0.5, 10), (w2, 0, 10), fps=20)
    pts, bits = pts[:-2], bits[:-2]  # the upload ends 2 frames before the recording does
    for i, t in enumerate(pts):  # bucket 3 of row 2: bit 0 in the first 13 of its 25 frames
        k, f = divmod(round((t - 9.5) * 20), 25)
        if k == 3:
            bits[i] = (bits[i] & ~1) | (f < 13)
    rows = [cand(A, 1, w1, T0), cand(A, 2, [w | (k == 3) for k, w in enumerate(w2)], T0 + 10_000)]
    d = run(pts, bits, rows)
    first = next(s for s in d.spans if s.seq == 1)
    assert first.offset_s == pytest.approx(-0.5, abs=0.05) and first.type == "partial", d


def test_altered_needs_the_difference_at_every_plausible_offset():
    """C1: a run's point offset can sit half a bucket from the truth inside its range; a
    row compared there alone looked altered (108 bits) although at the true offset it is a
    benign copy just over the threshold."""
    rng = random.Random(62)
    w1, w2, w3 = words(rng), words(rng), words(rng)
    rows = _rows(cand(A, 1, w1, T0), cand(A, 2, w2, T0 + 10_000), cand(A, 3, w3, T0 + 20_000))
    noisy = [w ^ (1 << 4) if k < 5 else w for k, w in enumerate(w2)]  # 5 bits at the truth
    tr = verify._Track(*track((w1, 0, 10), (noisy, 0, 10), (w3, 0, 10), fps=20))
    c = T0 * 1000 - 700_000  # 0.7 s late: every bucket of row 2 compares with its neighbour
    a = verify._Run(A, c, [], (-800_000, 0))  # plausible alignments c to c + 0.8 s: the truth too
    b = verify._Run(A, c, [], (-800_000, 0))
    labels = verify._between(tr, {A: rows}, a, b, 10_000_000, 20_000_000, [], True, verify._Work())
    assert [s.type for _, _, s in labels] == ["unresolved"], labels


def test_an_inserted_second_and_a_half_is_a_jump():
    """C2: 1.5 s inserted between rows; the fits' point offsets differed by only 1.14 s
    (each at the edge of its flat range), so it read as too small to tell. The offset ranges
    themselves do not overlap: footage the recording does not have."""
    rng = random.Random(52)
    w1, w2, w3 = words(rng), words(rng), words(rng)
    rows = [cand(A, 1, w1, T0), cand(A, 2, w2, T0 + 10_000), cand(A, 3, w3, T0 + 20_000)]
    ins = [w1[7] ^ 0x1FFFF, w2[0] ^ (0x1FFFF << 15)]
    d = run(*track((w1, 0, 10), (ins, 0, 1.5), (w2, 0, 10), (w3, 0, 10)), rows)
    assert d.verdict == "edited" and any("not in the recording" in n for n in d.notes), d


def test_a_short_unresolved_stretch_that_failed_blocks_a_whole_file_match():
    """C2 and A2: 9.5 s of another time sharing seven bucket words with the row, the
    first 3 (or 6) bits off: an offset that kept the first bucket out of the comparison left
    the disagreement in a short unresolved prefix and the upload was content_match. A compared
    bucket that failed is evidence against, however short the stretch shown over it."""
    rng = random.Random(53)
    w = words(rng)
    for flips in (0b111, 0b111111):
        d = run(*track(([w[0] ^ flips] + w[1:], 0, 9.5), fps=30), [cand(A, 1, w, T0)])
        assert d.verdict in ("inconclusive", "no_match"), d
    # A last bucket the fitted offset pushes out of the upload, though it fits at another one.
    other = track((w[:-1] + [w[-1] ^ 0xFFFFFFFF], 0, 10), fps=25)
    assert run(*other, [cand(A, 1, w, T0)]).verdict == "inconclusive"
    trim = run(*track((w, 0.5, 10)), [cand(A, 1, w, T0)])  # an ordinary trim sliver is fine
    assert trim.verdict == "content_match", trim


def test_a_last_bucket_one_frame_short_is_compared():
    """A round 2: 9.967 s of a 10 s row, its last bucket 15 bits off, was content_match."""
    w = words(random.Random(71))
    pts, bits = track((w[:-1] + [w[-1] ^ 0x7FFF], 0, 10), fps=30)
    assert run(pts[:-1], bits[:-1], [cand(A, 1, w, T0)]).verdict == "inconclusive"


def test_altered_tries_offsets_inside_the_plausible_range():
    """A round 2: the truth 0.25 s inside a +-0.4 s range; its ends and middle all miss it."""
    rng = random.Random(72)
    fine = [rng.getrandbits(32) for _ in range(300)]  # 10 fps, every frame new
    pts = [i / 10 for i in range(300)]
    rows = [
        cand(A, i + 1, hash_v2.buckets(pts[:100], fine[100 * i : 100 * i + 100], 0.0)[0],
             T0 + 10_000 * i)
        for i in range(3)
    ]  # fmt: skip
    tr = verify._Track(pts, fine)
    a = verify._Run(A, T0 * 1000 + 250_000, [], (-400_000, 400_000))
    labels = verify._between(tr, {A: _rows(*rows)}, a, a, 10_000_000, 20_000_000, [], True,
                             verify._Work())  # fmt: skip
    assert {s.type for _, _, s in labels} == {"unresolved"}, labels


def test_a_spike_does_not_lift_its_neighbours():
    """A round 2: [20, 4, 4] averaged over CHANGED_RATE and became 3.75 s of foreign."""
    row = cand(A, 1, words(random.Random(73)), T0)
    us = verify.BUCKET_US
    xs = [verify._Bucket(row, k, k * us, (k + 1) * us, d, 0, 0) for k, d in enumerate((20, 4, 4))]
    assert len(verify._support(xs)) <= verify.MIN_BUCKETS  # foreign needs one more


def test_alignments_that_do_not_meet_are_never_a_whole_file_match():
    """A round 2: a half-second cut between two flat fits was "missing" yet content_match."""
    rng = random.Random(74)
    rows = [cand(A, i + 1, words(rng), T0 + 10_000 * i) for i in range(2)]
    tr = verify._Track(*track((words(rng), 0, 10), (words(rng), 0, 9.5), fps=30))
    us = verify.BUCKET_US
    end = [verify._Bucket(rows[0], 7, 7 * us, 8 * us, 0, 0, 0)]
    start = [verify._Bucket(rows[1], 0, 8 * us, 9 * us, 0, 0, 0)]
    a = verify._Run(A, T0 * 1000, end, (-100_000, 600_000))
    b = verify._Run(A, T0 * 1000 + 500_000, start, (-600_000, 100_000))
    assert verify._junction(tr, {A: _rows(*rows)}, a, b)[2] == "open"


def test_one_outlier_bucket_does_not_label_a_whole_row():
    """C5: [over CHANGED_BITS, 1, 1, ...] labelled all 10 s foreign, or altered between
    anchors. Only the buckets that support a change are; foreign needs 3.75 s of them."""
    rng = random.Random(55)
    w1, w2, w3 = words(rng), words(rng), words(rng)
    rows = [cand(A, 1, w1, T0), cand(A, 2, w2, T0 + 10_000), cand(A, 3, w3, T0 + 20_000)]
    out = (1 << (verify.CHANGED_BITS + 1)) - 1
    tail = [w2[0] ^ out] + [w ^ (1 << 30) for w in w2[1:]]
    d = run(*track((w1, 0, 10), (tail, 0, 10)), rows)
    assert ("foreign", None) not in kinds(d) and d.verdict == "inconclusive", d
    tr = verify._Track(*track((w1, 0, 10), (tail, 0, 10), (w3, 0, 10)))
    a = verify._Run(A, T0 * 1000, [], (0, 0))  # between anchors pinned to the truth
    labels = verify._between(tr, {A: _rows(*rows)}, a, a, 10_000_000, 20_000_000, [], True,
                             verify._Work())  # fmt: skip
    spans = [s for _, _, s in labels]
    assert [(s.type, s.upload_from_s, s.upload_to_s) for s in spans] == [
        ("altered", 10.0, 11.25), ("unresolved", 11.25, 20.0)
    ]  # fmt: skip
    alt = spans[0]
    assert (alt.distance, alt.buckets, alt.record_from_s) == (verify.CHANGED_BITS + 1, 1, 0.0)


def test_altered_leaves_holes_unresolved_and_states_what_it_covers():
    """A7: a hole (a run without proof) inside a row that otherwise clearly differs kept its
    unresolved label only by luck of order, and the altered span kept the whole row's record
    times, distance and bucket count after it was clipped."""
    rng = random.Random(63)
    w1, w2, w3 = words(rng), words(rng), words(rng)
    rows = _rows(cand(A, 1, w1, T0), cand(A, 2, w2, T0 + 10_000), cand(A, 3, w3, T0 + 20_000))
    tr = verify._Track(*track((w1, 0, 10), (w2[:2] + words(rng, 6), 0, 10), (w3, 0, 10)))
    a = verify._Run(A, T0 * 1000, [], (0, 0))
    hole = (10_000_000, 12_500_000)  # row 2's first 2 buckets match, without proof
    labels = verify._between(tr, {A: rows}, a, a, 10_000_000, 20_000_000, [hole], True,
                             verify._Work())  # fmt: skip
    spans = [s for _, _, s in labels]
    assert [(s.type, s.upload_from_s, s.upload_to_s) for s in spans] == [
        ("unresolved", 10.0, 12.5), ("altered", 12.5, 20.0)
    ]  # fmt: skip
    alt = spans[1]
    assert (alt.record_from_s, alt.record_to_s, alt.buckets) == (2.5, 10.0, 6), alt


def test_a_gap_bounded_inside_buckets_keeps_its_straddling_evidence():
    """A4: gap bounds inside a bucket dropped the buckets straddling them, so a 4.8 s
    replacement kept too little evidence for foreign. A bucket mostly inside the gap counts,
    clipped to it."""
    rng = random.Random(64)
    w1, w2 = words(rng), words(rng)
    rows = _rows(cand(A, 1, w1, T0), cand(A, 2, w2, T0 + 10_000))
    tr = verify._Track(*track((w1, 0, 10), (words(rng, 8), 0, 10)))
    a = verify._Run(A, T0 * 1000, [], (0, 0))
    labels = verify._between(tr, {A: rows}, a, None, 10_200_000, 15_000_000, [], True,
                             verify._Work())  # fmt: skip
    assert [(s.type, s.upload_from_s, s.upload_to_s) for _, _, s in labels] == [
        ("foreign", 10.2, 15.0)
    ], labels


def test_every_budget_cut_says_why():
    """C6: with the comparison cap tripped during labelling, the upload came back
    inconclusive with no note. Whatever the cap, a result that differs from the uncapped one
    says the search was incomplete."""
    rng = random.Random(43)
    w1, w2, w3 = words(rng), words(rng), words(rng)
    rows = [cand(A, 1, w1, T0), cand(A, 2, w2, T0 + 10_000), cand(A, 3, w3, T0 + 20_000)]
    pts, bits = track((w1, 0, 10), (words(rng), 0, 10), (w3, 0, 10))  # row 2 replaced
    full = run(pts, bits, rows)
    assert full.verdict == "edited"
    for cap in range(400):
        verify.MAX_WALKS, old = cap, verify.MAX_WALKS
        try:
            d = run(pts, bits, rows)
        finally:
            verify.MAX_WALKS = old
        if (d.verdict, d.spans) != (full.verdict, full.spans):
            assert d.verdict == "inconclusive", (cap, d)
            assert any("search incomplete" in n for n in d.notes), (cap, d)


def test_a_lossless_trim_of_narrow_majorities_is_found():
    """C4: bucket majorities one frame wide (each bit set in exactly half of a bucket's
    frames). With the first frame cut, only an offset that puts the recorded frames on the
    upload's fits, and every seed sat a frame or two off: no_match."""
    rng = random.Random(72)
    fps, n = 30, 600
    pat = {(k, b): rng.randrange(4) for k in range(16) for b in range(32)}

    def word(i: int) -> int:
        k = int(i / fps // hash_v2.BUCKET_S)
        lo, hi = -(-k * 1.25 * fps // 1), -(-(k + 1) * 1.25 * fps // 1)
        j, half = i - lo, (hi - lo) / 2
        return sum(1 << b for b in range(32) if (p := pat[k, b]) == 1 or (p == 2 and j < half)
                   or (p == 3 and j >= half))  # fmt: skip

    bits = [word(i) for i in range(n)]
    rec = [hash_v2.buckets([i / fps for i in range(n)], bits, 10.0 * k)[0] for k in range(2)]
    rows = [cand(A, 1, rec[0], T0), cand(A, 2, rec[1], T0 + 10_000)]
    d = run([i / fps for i in range(n - 1)], bits[1:], rows)
    assert d.verdict == "content_match", d

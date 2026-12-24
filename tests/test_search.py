"""experiments/search.py against hash_v3, analyze.py and a loop version of SEARCH_PLAN.md."""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from fractions import Fraction
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from k2a import hash_v2, hash_v3

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "experiments"))
import analyze  # noqa: E402
import search as s  # noqa: E402
import search_prepare  # noqa: E402

TODAY, TODAY_DESIGN = s.TODAY


def vote(codes):
    return codes >> 4 & 1


def weight(codes):
    return codes & 15


def average(codes):
    return codes >> 5 & 1


def frames(kind: str, n: int, size: int, seed: int = 0) -> np.ndarray:
    """A still random scene plus noise, so that bits are neither constant nor coin flips."""
    rng = np.random.default_rng(seed)
    if kind == "flat":
        return np.full((n, size, size), 90, np.uint8)
    top = 12 if kind == "dark" else 256
    scene = rng.integers(0, top, (8, 8)).repeat(size // 8, 0).repeat(size // 8, 1)
    noise = rng.integers(-top // 4, top // 4 + 1, (n, size, size))
    return np.clip(scene + noise, 0, 255).astype(np.uint8)


# --- The plan's sections 4 to 6 as plain loops. --------------------------------------------------


def in_shape(shape: str, p: int, r: int, c: int) -> bool:
    if p == 16:
        return in_shape(shape, 8, r // 2, c // 2)
    centre = (3, 4) if p == 8 else (1, 2)
    diag, anti, plus = r == c, r + c == p - 1, r in centre or c in centre
    return {
        "diag": diag, "x": diag or anti, "plus": plus, "star": diag or anti or plus, "full": True,
    }[shape]  # fmt: skip


def loop_levels(gray: np.ndarray, b: s.Batch) -> list:
    """One frame -> rows of block levels."""
    g = gray.astype(float)
    low, high = np.percentile(g, b.stretch), np.percentile(g, 100 - b.stretch)
    g = np.zeros_like(g) if high - low < 1 else np.clip((g - low) * 255 / (high - low), 0, 255)
    p = b.img // b.grid
    at = range(0, b.img - p + 1, p // 2 if b.ovb else p)
    pixels = [(r, c) for r in range(p) for c in range(p) if in_shape(b.shape, p, r, c)]
    return [[math.fsum(g[y + r, x + c] for r, c in pixels) / len(pixels) for x in at] for y in at]


def checked_levels(g: np.ndarray, b: s.Batch) -> list:
    """block_levels as nested lists, once the loops agree. Equal levels made of different pixels
    differ by float noise, which decides their R and B bits here exactly as in hash_v3."""
    level = s.block_levels(g, b).reshape(-1, b.side, b.side)
    assert np.allclose(level, [loop_levels(x, b) for x in g], rtol=0, atol=1e-9)
    return level.tolist()


def loop_ask(level: list, earlier: list | None, b: s.Batch, d: s.Design) -> list[int]:
    """The bits of one set of block levels, block by block: bit 1, then the questions."""
    side, o = len(level), 2 if b.ovb else 1
    mean = float(np.array(level).ravel().mean())

    def above(x, y, tolerant):
        """x > y; tolerant where the plan averages, bare floats where hash_v3 does the same."""
        return x > y and not (tolerant and math.isclose(x, y, rel_tol=0, abs_tol=1e-10))

    average = d.join == "average"
    out = []
    for r in range(side):
        for c in range(side):
            me = level[r][c]
            out.append(int(not above(128, me, average) if d.ref == "128"
                           else above(me, mean, average)))  # fmt: skip
            for q in d.quest:
                if q == "R":
                    other = level[r][(c + o) % side]
                elif q == "L":
                    other = level[r][(c - o) % side]
                elif q == "B":
                    other = level[(r + o) % side][c]
                elif q == "T":
                    other = level[(r - o) % side][c]
                elif q == "N":
                    near = [
                        level[r + y][c + x]
                        for y in (-o, 0, o)
                        for x in (-o, 0, o)
                        if (y or x) and 0 <= r + y < side and 0 <= c + x < side
                    ]
                    other = math.fsum(near) / len(near)
                else:
                    other = math.inf if earlier is None else earlier[r][c]
                out.append(int(above(me, other + d.margin, average or q in "NM")))
    return out


SECONDS = {"1.25": 1.25, "0.625": 0.625, "0.333": 1 / 3}


def loop_parts(d: s.Design) -> list[tuple[int, int]]:
    length, out = SECONDS[d.part], []
    step = length / 2 if d.ovt else length
    while len(out) * step + length <= 10 + 1e-9:
        k = len(out)
        out.append((round(k * step * 1e6), round((k * step + length) * 1e6)))
    return out


def loop_bits(b: s.Batch, d: s.Design, t: list[int], levels: list) -> list:
    """Per part (bits, weights)."""
    lag = round(SECONDS[d.part] * 1e6)
    means, out = [], []
    for k, (start, end) in enumerate(loop_parts(d)):
        mine = [i for i, x in enumerate(t) if start <= x < end]
        blocks = range(b.side)
        mean = [
            [math.fsum(levels[i][r][c] for i in mine) / len(mine) for c in blocks] for r in blocks
        ] if mine else None  # fmt: skip
        means.append(mean)
        if not mine:
            n = b.side**2 * (1 + len(d.quest))
            out.append(([0] * n, [int(d.join != "weighted")] * n))
        elif d.join == "average":
            before = k - (2 if d.ovt else 1)
            bits = loop_ask(mean, means[before] if before >= 0 else None, b, d)
            out.append((bits, [1] * len(bits)))
        else:
            votes = []
            for i in mine:
                old = [j for j, x in enumerate(t) if x <= t[i] - lag]
                votes.append(loop_ask(levels[i], levels[old[-1]] if old else None, b, d))
            ones = [sum(v) for v in zip(*votes, strict=True)]
            weights = [round(15 * abs(2 * x - len(mine)) / len(mine)) for x in ones]
            bits = [int(2 * x >= len(mine)) for x in ones]
            out.append((bits, weights if d.join == "weighted" else [1] * len(bits)))
    return out


def loop_distances(ref: list, copy: list) -> list[int]:
    return [
        sum(w for x, y, w in zip(a, b, weights, strict=True) if x != y)
        for (a, _), (b, weights) in zip(ref, copy, strict=True)
    ]


# --- The design space. ---------------------------------------------------------------------------


def test_design_space():
    every = s.batches()
    assert every[0] == TODAY and TODAY_DESIGN in s.designs(TODAY)
    assert len({(b[:3], x) for b in every for x in s.layouts(b)}) == 38
    sizes = [len(s.designs(b)) for b in every]
    assert (len(sizes), sizes.count(1656), sizes.count(504), sum(sizes)) == (58, 20, 38, 52272)
    assert len({d.name(b) for b in every for d in s.designs(b)}) == 52272
    asked = {(d.quest, d.margin) for d in s.designs(TODAY)}
    assert ("T", 2) in asked and ("LN", 4) in asked and ("RL", 2) in asked
    assert not any(m == 0 and set("LT") & set(q) for q, m in asked)


@pytest.mark.parametrize("p", [4, 8, 16])
def test_shapes(p):
    sizes = {8: (8, 16, 28, 40, 64), 4: (4, 8, 12, 16, 16), 16: (32, 64, 112, 160, 256)}[p]
    for shape, size in zip(s.SHAPES, sizes, strict=True):
        got = s.shape_pixels(shape, p).tolist()
        assert got == [r * p + c for r in range(p) for c in range(p) if in_shape(shape, p, r, c)]
        assert len(got) == size


def test_parts():
    counts = {("1.25", 0): 8, ("1.25", 1): 15, ("0.625", 0): 16, ("0.625", 1): 31,
              ("0.333", 0): 30, ("0.333", 1): 59}  # fmt: skip
    for (part, ovt), n in counts.items():
        starts, ends = s.part_edges(part, ovt)
        assert len(starts) == n and starts[0] == 0 and ends[-1] == 10_000_000
        want = loop_parts(TODAY_DESIGN._replace(part=part, ovt=ovt))
        assert list(zip(starts.tolist(), ends.tolist(), strict=True)) == want


def test_neighbouring_parts_span_about_1_25_s():
    want = {("1.25", 0): 1, ("1.25", 1): 1, ("0.625", 0): 2, ("0.625", 1): 3,
            ("0.333", 0): 4, ("0.333", 1): 6}  # fmt: skip
    assert {k: s.neighbours(*k) for k in want} == want


# --- Bits. ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["random", "dark", "flat"])
def test_todays_design_is_hash_v3(kind):
    rng = np.random.default_rng(1)
    pts = 7.3 + np.sort(rng.uniform(0, 10, 290))
    g = frames(kind, 290, 32)
    g[100:140] = frames(kind, 40, 32, seed=5)
    words, _ = hash_v2.buckets(pts, hash_v3.track_bits(list(g), pts, ["norm.128.nb.plus"])
                               ["norm.128.nb.plus"], pts[0])  # fmt: skip
    (codes,) = s.codes_of(s.micros(pts), s.block_levels(g, TODAY), TODAY, [("1.25", 0)])
    first, second = vote(codes)[TODAY_DESIGN.streams]
    got = np.stack([first, second], 2).reshape(8, 32)
    assert [sum(int(x) << k for k, x in enumerate(row)) for row in got] == words


def sample_designs() -> list[tuple[s.Batch, s.Design]]:
    """Three random designs of every batch; together they take every value of every field."""
    rng = random.Random(3)
    picked = [(b, d) for b in s.batches() for d in rng.sample(s.designs(b), 3)]
    fields = [set() for _ in range(11)]
    for b, d in picked:
        for seen, value in zip(fields, (*b, *d), strict=True):
            seen.add(value)
    assert [len(x) for x in fields] == [2, 2, 2, 5, 2, 2, 21, 3, 3, 2, 3]
    return picked


@pytest.mark.parametrize("kind", ["random", "dark", "flat"])
def test_bits_and_distances_equal_the_loops(kind):
    """On uneven frame times with a gap, so that some parts are empty."""
    rng = np.random.default_rng(2)
    pts = np.sort(rng.uniform(0, 10, 50))
    pts = pts[(pts < 4) | (pts > 5.5)]
    tracks = {}
    for b, d in sample_designs():
        if b not in tracks:
            tracks[b] = []
            for seed in (0, 1):
                g = frames(kind, len(pts), b.img, seed)
                g[len(g) // 2 :] = frames(kind, len(g) - len(g) // 2, b.img, seed + 10)
                tracks[b].append((s.block_levels(g, b), checked_levels(g, b)))
        t = s.micros(pts)
        fast, slow = [], []
        for level, loops in tracks[b]:
            fast += s.codes_of(t, level, b, [(d.part, d.ovt)])
            slow.append(loop_bits(b, d, t.tolist(), loops))
            bits = (average if d.join == "average" else vote)(fast[-1])[d.streams]
            got = bits.transpose(1, 2, 0).reshape(bits.shape[1], -1)
            assert got.tolist() == [x for x, _ in slow[-1]], d.name(b)
        got = s.part_distances(*fast, d.join)[d.streams].sum(0)
        assert got.tolist() == loop_distances(*slow), d.name(b)
        keep = np.arange(len(got)) % 3 > 0  # a pair distance is the sum over the kept parts
        pair = [s.pair_distances(*(x[[q]] for x in fast), d.join, keep) for q in d.streams]
        assert np.sum(pair) == got[keep].sum()


def test_a_still_scene_ties_whatever_the_frame_count():
    """The mean of equal levels must not beat an equal level through float noise."""
    b = TODAY
    t = np.sort(np.random.default_rng(0).integers(0, 10_000_000, 200))
    level = np.tile(np.random.default_rng(1).uniform(0, 255, 16), (200, 1))
    even = np.full((200, 16), 255 / 7)
    for x, quests in ((level, "M"), (even, "RBLTNM")):
        for codes in s.codes_of(t, x, b, [(p, o) for p in s.PARTS for o in (0, 1)]):
            for q in quests:
                stream = s.STREAMS.index((q, 2 if q in "LT" else 0))
                assert not vote(codes[stream]).any() and not average(codes[stream]).any()


def test_weight_is_the_copys_share_of_votes():
    # 5 of 6 frames say 1 -> round(15 * |2 * 5/6 - 1|) = 10.
    t = np.arange(6) * 100_000
    level = np.zeros((6, 16))
    level[:5, 0] = 200
    (codes,) = s.codes_of(t, level, TODAY, [("1.25", 0)])
    assert weight(codes)[0, 0].tolist() == [10] + [15] * 15
    assert not codes[:, 1:].any()  # parts without frames
    other = codes ^ 31  # every vote and weight changed
    assert s.part_distances(other, codes, "weighted")[0, 0] == 10 + 15 * 15  # the copy's weights
    level[3:, 0] = 0  # 3 of 6: the bit is 1, with weight 0
    (codes,) = s.codes_of(t, level, TODAY, [("1.25", 0)])
    assert codes[0, 0, 0] & 31 == 16


def test_phash_takes_the_frame_nearest_the_middle_of_each_part():
    import harness
    import imagehash
    from PIL import Image

    pts = 5 + np.sort(np.random.default_rng(3).uniform(0, 10, 40))
    g = frames("random", 40, 64)
    g = np.stack([np.roll(x, 3 * k, 0) for k, x in enumerate(g)])
    (codes,) = s.phash_codes(s.micros(pts), g)
    want = [imagehash.phash(Image.fromarray(g[i])).hash.ravel() for i in harness._middles(pts)]
    assert vote(codes)[0].tolist() == np.array(want, int).tolist()


def test_edits_replace_the_same_frames_as_search_prepare():
    t = donor_t = np.arange(300) / 30
    e = {"start_s": 2.991667, "length_s": 0.5, "donor_start_s": 6.995833}
    at, donor_at = s.splice(s.micros(t), s.micros(donor_t), e)
    assert at.tolist() == list(range(90, 105))
    assert donor_at.tolist() == list(range(210, 225))
    assert search_prepare.splice is s.splice and search_prepare.micros is s.micros


# --- Limits. -------------------------------------------------------------------------------------


def test_match_limit():
    same = np.array([1, 4, 4, 7, 9])
    assert s.match_limit(6, same, 1) == 3  # t = 4 would match three
    assert s.match_limit(6, same, 3) == 5  # stopped by a different-video pair at 6
    assert s.match_limit(1, same, 0) == 0
    assert s.match_limit(0, same, 5) is None
    assert s.match_limit(50, np.array([0, 0]), 1) is None
    assert s.match_limit(50, same, 5) == 49
    rng = np.random.default_rng(4)
    for _ in range(300):
        lowest, allowed = int(rng.integers(0, 12)), int(rng.integers(0, 12))
        same = rng.integers(0, 12, 10)
        good = [t for t in range(lowest) if (same <= t).sum() <= allowed]
        assert s.match_limit(lowest, same, allowed) == max(good, default=None)


def of(n: int) -> dict:
    return {c: range(n) for c in (*s.HONEST, *s.EDITS, *s.REPORT)}


def blank_near(n: int, parts: int) -> dict:
    return {c: np.zeros((n, parts), np.uint16) for c in (*s.HONEST, *s.EDITS, *s.REPORT)}


def test_old_rule_is_the_registered_threshold():
    assert s.MAX_FAR == analyze.MAX_FAR
    rng = np.random.default_rng(4)
    found = set()
    keep = np.ones(8, bool)
    for _ in range(300):
        n = int(rng.choice([30, 1000, 2000, 5000]))
        neg = rng.integers(int(rng.integers(0, 4)), 40, n)
        same = rng.random(n) < rng.choice([0, 0.1, 1])
        neg[same] = neg[same] // int(rng.integers(1, 3))
        cat_a, cat_b = rng.integers(0, 3, (2, n)).astype(str)
        want = analyze.threshold(
            {"neg": neg, "same": same, "cat_a": cat_a, "cat_b": cat_b}, 40, ["0", "1", "2"]
        )
        # Row 1 holds the original queries; the others must not matter.
        d = np.zeros((7, n), np.uint16)
        d[1] = np.concatenate([neg[~same], neg[same]])
        wrong = [s.summary(d, int((~same).sum()), 0, keep, None)]
        row, _ = s.score(wrong, blank_near(1, 8), of(1), 1, keep, 1, 0, s.Fixed())
        assert row["t_old_rule"] == (want if want is None or same.any() or want < 40 else 39)
        found.add(want)
    assert None in found and len(found) > 3


def loop_edit_limits(stats: list[list[int]]) -> list[int]:
    """Section 6, point 5, for every a in turn."""
    best = None
    for a in range(len(stats[0])):
        limits = [
            next(v for v in range(max(x) + 1) if sum(y > v for y in x) <= a) for x in stats
        ]  # fmt: skip
        over = sum(any(v > m for v, m in zip(row, limits, strict=True))
                   for row in zip(*stats, strict=True))  # fmt: skip
        if 200 * over <= len(stats[0]):
            best = limits
    return best


def test_edit_limits_are_fitted_jointly():
    # The reviewer's case: five of 1,000 copies have one differing bit. One statistic or two
    # that say the same must both give the limit 0 and flag those five.
    one = np.array([1] * 5 + [0] * 995)
    assert s.edit_limits([one]) == [0]
    assert s.edit_limits([one, one]) == [0, 0]
    # Different copies exceed the two limits: 2 + 2 are allowed of 800, 3 + 3 are not.
    a, b = np.zeros((2, 800), int)
    a[:3], b[10:13] = (9, 8, 7), (19, 18, 17)
    assert s.edit_limits([a, b]) == [7, 17]
    assert s.flagged([a, b], [7, 17]).sum() == 4
    rng = np.random.default_rng(5)
    for _ in range(30):
        n = int(rng.integers(1, 700))
        x = rng.poisson(rng.uniform(0, 3), n)
        y = x + rng.poisson(rng.uniform(0, 3), n)
        for stats in ([x], [x, y]):
            limits = s.edit_limits(stats)
            assert 200 * s.flagged(stats, limits).sum() <= n
            want = loop_edit_limits([v.tolist() for v in stats])
            # The loop's smallest value is never below 0; the code's is one that occurs.
            assert s.flagged(stats, limits).tolist() == s.flagged(stats, want).tolist()
            assert all(g == w or w < v.min() for g, w, v in zip(limits, want, stats, strict=True))


def test_edit_stats():
    d = np.array([[1, 5, 0, 4, 4]], np.uint16)
    assert [x.tolist() for x in s.edit_stats(d, 1)] == [[5]]
    assert [x.tolist() for x in s.edit_stats(d, 2)] == [[5], [8]]
    assert [x.tolist() for x in s.edit_stats(d, 3)] == [[5], [9]]


def test_trim_coverage_and_scaling():
    """By hand, on 8 parts of 1.25 s: trim compares parts 1 to 6, and only 2 to 6 for M."""
    wrong = {}
    keeps = {m: s.inside("1.25", 0, m) for m in (False, True)}
    assert np.flatnonzero(keeps[False]).tolist() == [1, 2, 3, 4, 5, 6]
    assert np.flatnonzero(keeps[True]).tolist() == [2, 3, 4, 5, 6]
    d = np.full((7, 10), 5, np.uint16)  # so t = 4
    near = blank_near(100, 8)
    trim = near["trim"]
    trim[:, [0, 7]] = 50  # not inside
    trim[0, 1] = 3  # 3 * 8 / 6 = 4, a match
    trim[1, 1] = 4  # 5.3, no match; M does not compare part 1
    trim[2, 3] = 3  # 4, but for M 3 * 8 / 5 = 4.8, no match
    near["edit_1"][:50, 2] = 7
    for moves, keep in keeps.items():
        w = [s.summary(d, 9, 6 if moves else 0, keep, None)]
        wrong[moves], copies = s.score(w, near, of(100), 0 if moves else 1, keep, 1, 0, s.Fixed())
        assert wrong[moves]["t"] == 4
        lost = 2 if moves else 1
        assert np.flatnonzero(~copies["trim"][1]).tolist() == [lost]
    assert (wrong[False]["edit_0.5"], wrong[False]["edit_1"]) == (0, 0.5)
    # A trimmed query at 3 of 6 parts is at distance 4 of 8, which is what the limit must see.
    d[0] = 3
    lower = s.summary(d, 9, 0, keeps[False], 4)
    assert lower.lowest[0] == 4 and lower.same[0, 0] == 4 and lower.matches == 9
    assert s.summary(d, 9, 0, keeps[False], 3).matches == 0


def test_edits_whose_crf28_copy_was_flagged_before_are_not_new():
    near = blank_near(100, 8)
    near["crf28"][:2, 0] = 9  # 2 of 600 honest copies may be over the limit, which is then 0
    near["edit_1"] = np.zeros((5, 8), np.uint16)
    near["edit_1"][[0, 2, 3], 1] = 5
    keep = np.ones(8, bool)
    wrong = [s.summary(np.full((7, 10), 5, np.uint16), 9, 0, keep, None)]
    where = of(100) | {"edit_1": [1, 50, 0, 41, 42]}  # segments 0 and 1 were flagged before
    row, _ = s.score(wrong, near, where, 1, keep, 1, 0, s.Fixed())
    assert (row["edit_1_count"], row["edit_1_total"]) == (3, 5)
    assert (row["edit_1_new_count"], row["edit_1_new_total"]) == (1, 3)


def test_a_given_missing_limit_matches_nothing_and_keeps_its_edit_limits():
    near = blank_near(100, 8)
    near["edit_1"][:50, 2] = 7
    keep = np.ones(8, bool)
    fixed = s.Fixed(s.NO_LIMIT, (6, 6))
    d = np.zeros((7, 10), np.uint16)
    row, copies = s.score([s.summary(d, 9, 0, keep, fixed.t)], near, of(100), 1, keep, 1, 0, fixed)
    assert row["t"] is None and row["copies"] == 0 and row["edit_1"] == 0.5
    assert row["different_matches"] == row["same_matches"] == 0 and row["limit_part"] == 6
    assert not any(x[1].any() for x in copies.values())


# --- Whole batches on a tiny data set. -----------------------------------------------------------


PREPARE = os.path.join(os.path.dirname(s.__file__), "search_prepare.py")


def write_index(root, entries, complete=True) -> None:
    for e in entries:
        with open(e["file"], "rb") as f:
            e["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    index = {"entries": entries, "search_prepare.py": s._sha(PREPARE), "complete": complete}
    (root / "index.json").write_text(json.dumps(index))


def make_data(root, seed: int):
    """Section 8's format at 6 fps: 3 clips of 2 segments in one source, 2 of 2 in another.
    Segments of one clip look alike, and the copies of clip a are nearly perfect."""
    rng = np.random.default_rng(seed)
    entries, edits = [], []
    for source, clips in (("original", "abc"), ("lowlight15", "bc")):
        for n, clip in enumerate(clips):
            arrays = {"segments": np.array([0, 2])}
            place = rng.integers(0, 256, (6, 64, 64)).repeat(10, 0)
            loud = 2 if clip == "a" else 60
            for i in (0, 2):
                scene = (place + rng.integers(0, 256, (6, 64, 64)).repeat(10, 0)) / 2
                for c in ("orig", *s.HONEST[:5], *(s.REPORT if source == "original" else ())):
                    keep = slice(None, None, 2) if c == "fps15" else slice(None)
                    noise = 0 if c == "orig" else rng.integers(-loud, loud + 1, (60, 64, 64))
                    g = np.clip(scene + noise, 0, 255).astype(np.uint8)[keep]
                    arrays[f"s{i}_{c}_pts"] = 3.0 + (np.arange(60) / 6)[keep]
                    arrays[f"s{i}_{c}_g64"] = g
                    arrays[f"s{i}_{c}_g32"] = g[:, ::2, ::2]
                for length in (0.5, 1.0, 2.0):
                    edits.append({"source": source, "clip": clip, "segment": i,
                                  "length_s": length, "start_s": 4.125,
                                  "donor_segment": 2 - i, "donor_start_s": 1.145833})  # fmt: skip
            file = str(root / f"{source}-{clip}.npz")
            np.savez(file, **arrays)
            entries.append({"source": source, "category": f"C{n % 2}", "clip": clip,
                            "segments": [0, 2], "file": file})  # fmt: skip
    write_index(root, entries)
    (root / "edits.json").write_text(json.dumps({"seed": 0, "edits": edits}))
    return root


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = make_data(tmp_path_factory.mktemp("search"), 6)
    yield root
    shutil.rmtree(root)  # /tmp can be memory


def read(root) -> tuple[list, list]:
    index = json.loads((root / "index.json").read_text())["entries"]
    return index, json.loads((root / "edits.json").read_text())["edits"]


def loop_score(b: s.Batch, d: s.Design, index: list, edits: list, levels: dict, allowed) -> dict:
    """Section 6 for one design. levels: (source, clip, segment, condition) -> (t, levels)."""
    parts = loop_parts(d)
    lag = round(SECONDS[d.part] * 1e6) if "M" in d.quest else 0
    inside = [a - lag >= 600_000 and z <= 9_400_000 for a, z in parts]
    originals, honest_bits, dist = [], [], {}

    def trimmed(x: list, c: str) -> list:
        return [v for v, ok in zip(x, inside, strict=True) if ok] if c == "trim" else x

    def on_10_s(x: list, c: str) -> Fraction:
        return Fraction(sum(trimmed(x, c)) * len(parts), sum(inside) if c == "trim" else len(parts))

    for entry in index:
        for i in entry["segments"]:
            key = (entry["source"], entry["clip"], i)
            ref = loop_bits(b, d, *levels[*key, "orig"])
            originals.append((entry["source"], entry["clip"], ref))
            t, level = levels[*key, "crf28"]
            copies = {c: x for (*k, c), x in levels.items() if tuple(k) == key}
            keep = [n for n, x in enumerate(t) if 600_000 <= x <= 9_400_000]
            copies["trim"] = ([t[n] for n in keep], [level[n] for n in keep])
            for e in edits:
                if (e["source"], e["clip"], e["segment"]) == key:
                    donor_t, donor = levels[*key[:2], e["donor_segment"], "crf28"]
                    a, z = e["start_s"] * 1e6, (e["start_s"] + e["length_s"]) * 1e6
                    new = [
                        donor[max(n for n, x in enumerate(donor_t)
                                  if x <= now - a + e["donor_start_s"] * 1e6)]
                        if a <= now < z else old
                        for now, old in zip(t, level, strict=True)
                    ]  # fmt: skip
                    copies[f"edit_{e['length_s']:g}"] = (t, new)
            bits = {c: loop_bits(b, d, *track) for c, track in copies.items()}
            honest_bits.append({c: bits[c] for c in ("orig", *s.HONEST)})
            for c, x in bits.items():
                dist.setdefault(c, []).append(loop_distances(ref, x))

    wrong = {"different": [], "same": []}  # (query condition, distance)
    for n, ((source, clip, _), queries) in enumerate(zip(originals, honest_bits, strict=True)):
        for m, (source2, clip2, ref) in enumerate(originals):
            if source == source2 and n != m:
                kind = "same" if clip == clip2 else "different"
                wrong[kind] += [(c, on_10_s(loop_distances(ref, q), c)) for c, q in queries.items()]
    values = {k: [x for _, x in v] for k, v in wrong.items()}

    def largest(ok) -> int | None:
        return max(
            (t for t in range(math.ceil(min(values["different"])) + 1) if ok(t)), default=None
        )

    t = largest(lambda t: not any(x <= t for x in values["different"])
                and sum(x <= t for x in values["same"]) <= allowed)  # fmt: skip
    old = {k: [x for c, x in v if c == "orig"] for k, v in wrong.items()}
    both = old["different"] + old["same"]
    t_old = max(
        (t for t in range(math.ceil(min(old["different"])))
         if Fraction(sum(x <= t for x in both), len(both)) <= Fraction(1, 1000)),
        default=None,
    )  # fmt: skip

    def matched(c: str) -> list[bool]:
        return [t is not None and on_10_s(x, c) <= t for x in dist[c]]

    span = {
        k: SECONDS[d.part] + (k - 1) * SECONDS[d.part] / (2 if d.ovt else 1) for k in range(1, 9)
    }
    r = min(span, key=lambda k: (round(abs(span[k] - 1.25), 9), k))

    def stats(c):
        for x in dist[c]:
            x = trimmed(x, c)
            sums = [sum(x[k : k + r]) for k in range(len(x) - r + 1)]
            yield (max(x),) if r == 1 else (max(x), max(sums))

    honest = [x for c in s.HONEST for x in stats(c)]
    limits = loop_edit_limits([list(x) for x in zip(*honest, strict=True)])

    def over(rows) -> list[bool]:
        return [any(x > m for x, m in zip(row, limits, strict=True)) for row in rows]

    hits = {c: matched(c) for c in s.HONEST} | {c: over(stats(c)) for c in s.EDITS}
    hits["honest_flagged"] = over(honest)
    before = over(stats("crf28"))
    for c in s.EDITS:  # every segment has one edit of each length, in the same order
        hits[f"{c}_new"] = [x for x, was in zip(hits[c], before, strict=True) if not was]
    for c in s.REPORT:
        hits |= {f"{c}_matched": matched(c), f"{c}_flagged": over(stats(c))}
    row = {"t": t, "t_old_rule": t_old, "min_different": math.ceil(min(values["different"]))}
    row |= {"different_matches": 0, "different_pairs": len(values["different"])}
    row |= {"same_matches": 0 if t is None else sum(x <= t for x in values["same"])}
    row |= {"same_pairs": len(values["same"]), "bits": sum(len(x) for x, _ in originals[0][2])}
    for c, x in hits.items():
        row |= {c: sum(x) / len(x), f"{c}_count": sum(x), f"{c}_total": len(x)}
    row["copies"] = sum(row[c] for c in s.HONEST) / 6
    row["edits"] = sum(row[c] for c in s.EDITS) / 3
    return row


@pytest.mark.parametrize("b", [TODAY, s.Batch(32, 4, 1, "x", 5), s.Batch(64, 8, 0, "star", 2)])
def test_scores_equal_the_loops(b, data):
    index, edits = read(data)
    every = s.designs(b)
    allowed = 4
    rows, _ = s.score_batch(b, every, index, edits, allowed, {}, False)
    rows = {r["name"]: r for r in rows}
    assert len(rows) == len(every)
    levels = {}
    for entry in index:
        with np.load(entry["file"]) as z:
            for name in z.files:
                if name.endswith("_pts"):
                    i, c, _ = name[1:].split("_")
                    pts, g = z[name], z[f"s{i}_{c}_g{b.img}"]
                    t = [round((x - pts[0]) * 1e6) for x in pts.tolist()]
                    levels[entry["source"], entry["clip"], int(i), c] = (t, checked_levels(g, b))
    rng = random.Random(7)
    some = [rng.choice([d for d in every if d.join == j and ("M" in d.quest) == m])
            for j, m in product(s.JOINS, (False, True))]  # fmt: skip
    stopped_by = set()
    for d in some:
        want, got = loop_score(b, d, index, edits, levels, allowed), rows[d.name(b)]
        for field, value in want.items():
            assert got[field] == (value if value is None else pytest.approx(value)), (d, field)
        stopped_by.add("different" if got["t"] == got["min_different"] - 1 else "same")
    assert "same" in stopped_by or b != TODAY


def test_named_designs_and_given_limits_repeat_the_full_run(data):
    """Steps 2 and 3: fewer designs in memory, and limits that are not fitted."""
    index, edits = read(data)
    b = TODAY
    every = s.designs(b)
    full = dict(zip(every, s.score_batch(b, every, index, edits, 4, {}, False)[0], strict=True))
    some = [d for d in random.Random(8).sample(every, 25) if full[d]["t"] is not None]
    rows, fitted = s.score_batch(b, some, index, edits, 4, {}, True)
    assert rows == [full[d] for d in some]
    limits = {d: s.Fixed(full[d]["t"], (full[d]["limit_part"], full[d]["limit_window"]))
              for d in some}  # fmt: skip
    again, given = s.score_batch(b, some, index, edits, 0, limits, True)
    assert again == rows and given == fitted
    # The rows per segment are the decisions behind the counts.
    for r in rows:
        mine = [x for x in fitted if x["design"] == r["name"]]
        assert len(mine) == 6 * 10 + 3 * 10 + 3 * 6
        for c in s.HONEST:
            assert sum(x["matched"] for x in mine if x["condition"] == c) == r[f"{c}_count"]
            assert all((x["distance"] <= r["t"]) == x["matched"] for x in mine)
        for c in s.EDITS:
            assert sum(x["flagged"] for x in mine if x["condition"] == c) == r[f"{c}_count"]
    # A given match limit that is too high shows its different-video matches.
    d = some[0]
    high = {d: s.Fixed(full[d]["min_different"], (0, 0))}
    ((row,), _) = s.score_batch(b, [d], index, edits, 0, high, True)
    assert row["different_matches"] > 0
    assert row["limit_part"] == row["limit_window"] == 0  # given ones are used as they are
    assert row["honest_flagged_count"] > full[d]["honest_flagged_count"]


# --- Ranking. ------------------------------------------------------------------------------------


def ranking_row(name, bits, copies, edits=(1, 1, 1), t=3, total=822) -> dict:
    row = {"name": name, "bits": bits, "t": t}
    for c, n in zip(s.HONEST, copies, strict=True):
        row |= {f"{c}_count": n, f"{c}_total": total}
    for c, n, of in zip(s.EDITS, edits, (798, 793, 796), strict=True):
        row |= {f"{c}_count": n, f"{c}_total": of}
    return row


def test_ranking_compares_exact_fractions():
    # The reviewer's case: 4,230 of 4,932 matches each, whose float means differ.
    rng = random.Random(0)
    counts = [[rng.randrange(650, 760) for _ in range(5)] for _ in range(500)]
    counts = [[*x, 4230 - sum(x)] for x in counts if 0 <= 4230 - sum(x) <= 822]
    counts.sort(key=lambda x: sum(v / 822 for v in x) / 6)
    pair = counts[0], counts[-1]
    assert sum(v / 822 for v in pair[0]) / 6 < sum(v / 822 for v in pair[1]) / 6
    today = ranking_row("today", 256, [680] * 6)
    rows = [ranking_row("a", 2048, pair[1]), ranking_row("b", 256, pair[0])]
    for order in (rows, rows[::-1]):
        assert [r["name"] for r in s.ranked(order, today)["any"]] == ["b", "a"]


def test_ranking_order_qualification_and_size_classes():
    # Of 800 each: designs need 700, today's 684 and 2 % more.
    today = ranking_row("today", 256, [684] * 6, total=800)
    rows = [
        ranking_row("edits-win", 2048, [700] * 6, (9, 9, 9), total=800),
        ranking_row("too-few-copies", 256, [700] * 5 + [699], (99, 99, 99), total=800),
        ranking_row("no-limit", 256, [800] * 6, (99, 99, 99), t=None, total=800),
        ranking_row("copies-win", 1024, [702] * 6, (5, 5, 5), total=800),
        ranking_row("name-b", 512, [701] * 6, (5, 5, 5), total=800),
        ranking_row("name-a", 512, [701] * 6, (5, 5, 5), total=800),
        ranking_row("small", 256, [700] * 6, (1, 1, 1), total=800),
    ]
    classes = {c: [r["name"] for r in rs] for c, rs in s.ranked(rows, today).items()}
    assert classes == {
        "256": ["small"],
        "512": ["name-a", "name-b", "small"],
        "1024": ["copies-win", "name-a", "name-b", "small"],
        "any": ["edits-win", "copies-win", "name-a", "name-b", "small"],
    }


# --- Step 3. -------------------------------------------------------------------------------------

TODAY_ROW = {"same_matches": "10", "different_matches": "0", "honest_flagged_count": "20",
             "honest_flagged_total": "4932"}  # fmt: skip
TODAY_ROW |= ranking_row("today", 256, [700] * 6, (100, 100, 100), t=2)
# One candidate exactly on every bound, and one that is one count beyond each bound.
ON_THE_BOUNDS = TODAY_ROW | {"edit_1_count": 101, "honest_flagged_count": 49}
CANDIDATES = {
    "good": ({}, None),
    "different": ({"different_matches": 1}, "no_different_video_matches"),
    "same": ({"same_matches": 11}, "same_video_matches_within_today"),
    "honest": ({"honest_flagged_count": 50}, "honest_flagged_within_1_percent"),
    "copies": ({"heavy_count": 699}, "copies_at_least_today"),
    "edits": ({"edit_1_count": 100}, "edits_above_today"),
}


@pytest.mark.parametrize("name", CANDIDATES)
def test_each_pass_rule(name):
    change, failed = CANDIDATES[name]
    rules = s.pass_rules(ON_THE_BOUNDS | change, TODAY_ROW)
    assert len(rules) == 5 and [k for k, ok in rules.items() if not ok] == [failed] * bool(failed)


def clip_rows(design: str, seed: int) -> list[dict]:
    """Per-segment rows of 6 clips with 1 to 3 segments."""
    rng = random.Random(seed)
    return [
        {"design": design, "source": "original", "clip": f"c{n}", "segment": str(i),
         "condition": c, "distance": "0", "matched": str(int(rng.random() < 0.8 - n / 20)),
         "flagged": str(int(rng.random() < 0.3 + n / 20))}
        for n in range(6) for i in range(1 + n % 3) for c in (*s.HONEST, *s.EDITS, "bright")
    ]  # fmt: skip


def test_intervals_resample_whole_clips(monkeypatch):
    monkeypatch.setattr(s, "RESAMPLES", 60)
    rows = {"today": clip_rows("today", 1), "x": clip_rows("x", 2)}
    got = s.intervals(rows)
    picks = np.random.default_rng(s.SEED).integers(0, 6, (60, 6))
    drawn = {name: {"copies": [], "edits": [], "honest_flagged": []} for name in rows}
    for pick in picks.tolist():
        for name, mine in rows.items():
            sample = [r for n in pick for r in mine if r["clip"] == f"c{n}"]

            def share(field, *conditions, sample=sample):
                x = [int(r[field]) for r in sample if r["condition"] in conditions]
                return sum(x) / len(x)

            drawn[name]["copies"].append(np.mean([share("matched", c) for c in s.HONEST]))
            drawn[name]["edits"].append(np.mean([share("flagged", c) for c in s.EDITS]))
            drawn[name]["honest_flagged"].append(share("flagged", *s.HONEST))
    for name, x in drawn.items():
        for k in ("copies", "edits"):
            x[f"{k}_minus_today"] = np.subtract(x[k], drawn["today"][k])
        for k, values in x.items():
            span = got[name][f"{k}_low"], got[name][f"{k}_high"]
            assert span == pytest.approx(tuple(np.percentile(values, [2.5, 97.5]))), (name, k)
    assert got["today"]["copies_minus_today_low"] == got["today"]["copies_minus_today_high"] == 0


def judge(tmp_path, first: str, capsys) -> tuple[dict, str]:
    """verdict.csv for all of CANDIDATES, with `first` as step 2's any-size winner."""
    args = SimpleNamespace(index=str(tmp_path / "index.json"), limits=str(tmp_path / "limits.csv"))
    totals = {"copies": 0.8, "edits": 0.1, "honest_flagged": 0.01, "different_pairs": 9,
              "same_pairs": 9}  # fmt: skip
    rows = {
        k: ON_THE_BOUNDS | totals | change | {"name": k} for k, (change, _) in CANDIDATES.items()
    }
    ranks = [
        {"name": k} | {f"rank_{c}": "1" if (c == "any") == (k == first) else "" for c in s.CLASSES}
        for k in rows
    ]
    s.save(args.limits, s.to_csv(ranks))
    s.save(s.results(args, "baseline.csv"), s.to_csv([TODAY_ROW | totals | {"name": "today"}]))
    s.save(s.results(args, "baseline_segments.csv"), s.to_csv(clip_rows("today", 1)))
    per_segment = [r for n, k in enumerate(rows) for r in clip_rows(k, n)]
    s.save(s.results(args, "batch_segments.csv"), s.to_csv(per_segment))
    s.verdicts(args, ["batch"], rows)
    return rows_of(s.results(args, "verdict.csv")), capsys.readouterr().out


def test_verdicts_name_the_failed_rule_and_no_failed_winner(tmp_path, capsys):
    out, text = judge(tmp_path, "good", capsys)
    assert "the first candidate passes: good" in text
    assert list(out)[0] == "good" and out["good"]["size_classes"] == "any"
    assert out["same"]["size_classes"] == "1024 512 256"
    for name, (_, failed) in CANDIDATES.items():
        r = out[name]
        assert r["verdict"] == ("fail" if failed else "pass")
        assert [k for k in s.pass_rules(TODAY_ROW, TODAY_ROW) if r[k] == "fail"] == [failed] * bool(
            failed
        )
        assert (f"FAIL {name}" in text) == bool(failed)
    assert out["today"]["verdict"] == "reference"
    out, text = judge(tmp_path, "different", capsys)
    assert "the first candidate fails; smaller options that pass: good" in text
    assert "the first candidate passes" not in text


def test_no_candidate_passes(tmp_path, capsys, monkeypatch):
    monkeypatch.delitem(CANDIDATES, "good")
    _, text = judge(tmp_path, "edits", capsys)
    assert "no candidate passes: today's hash stays" in text


# --- The program. --------------------------------------------------------------------------------


def command(root, *args) -> list[str]:
    return [sys.executable, s.__file__, "--index", str(root / "index.json"), *map(str, args)]


def run(root, *args) -> subprocess.CompletedProcess:
    return subprocess.run(command(root, *args), capture_output=True, text=True, timeout=120)


@pytest.fixture
def folder(data, tmp_path):
    """A copy of the data set with a baseline and designs.txt: 2 designs in each of 4 batches."""
    root = tmp_path / "search"
    shutil.copytree(data, root)
    index, _ = read(root)
    write_index(root, [e | {"file": e["file"].replace(str(data), str(root))} for e in index])
    some = [b for b in s.batches() if b[1:] == (4, 1, "x", 2) or b[1:] == (4, 1, "plus", 2)]
    names = [d.name(b) for b in some for d in s.designs(b)[:2]]
    (root / "designs.txt").write_text("\n".join(names) + "\n")
    first = run(root, "--baseline")
    assert first.returncode == 0, first.stderr
    assert "already finished" in run(root, "--baseline").stdout
    yield root
    shutil.rmtree(tmp_path)


BATCHES = [f"img{i}-grid4-ovb1-{shape}-stretch2" for i in (32, 64) for shape in ("x", "plus")]


def snapshot(root) -> dict:
    return {p.name: p.read_bytes() for p in (root / "results").glob("*.csv")}


def rows_of(path) -> dict[str, dict]:
    return {r["name"]: r for r in s.read_csv(path)}


def test_run_of_named_designs_status_and_rank(folder):
    one = folder / "designs.txt"
    today = TODAY_DESIGN.name(TODAY)
    one.write_text(one.read_text() + today + "\n")
    done = run(folder, "--all", "--workers", 2, "--designs", one)
    assert done.returncode == 0, done.stderr
    assert "5 of 5 batches finished" in run(folder, "--status", "--designs", one).stdout
    results = folder / "results"
    want = {f"{b}{end}" for b in (*BATCHES, TODAY.name, "baseline")
            for end in (".csv", "_segments.csv", ".json")}  # fmt: skip
    assert {p.name for p in results.iterdir()} == want
    made = json.loads((results / f"{BATCHES[0]}.json").read_text())
    assert set(made) == {"seconds", "peak_mb", "commit", "inputs", "outputs"}
    assert None not in (made["inputs"]["designs"], made["inputs"]["baseline.json"])
    assert "0 problems" in run(folder, "--check", "--designs", one).stdout

    ranked = run(folder, "--rank", "--designs", one)
    assert ranked.returncode == 0, ranked.stderr
    rows = s.read_csv(results / "ranking.csv")
    names = [r["name"] for r in rows]
    assert len(names) == len(set(names)) == 11 and {"phash512", "today", today} <= set(names)
    # The reference stays at 2 bits; the same design as a candidate has the limit it got here.
    by_name = rows_of(results / "ranking.csv")
    assert by_name["today"]["t"] == "2" and by_name["today"]["rank_any"] == ""
    assert by_name[today]["t"] != "2"
    assert set((results / "step3_designs.txt").read_text().split()) == {
        r["name"] for r in rows if "1" in [r[f"rank_{c}"] for c in s.CLASSES]
    }


def test_rank_needs_a_complete_index_but_all_does_not(folder):
    index, _ = read(folder)
    write_index(folder, index, complete=False)
    shutil.rmtree(folder / "results")
    more = ("--designs", folder / "designs.txt")
    assert run(folder, "--baseline").returncode == 0
    assert run(folder, "--all", *more).returncode == 0
    refused = run(folder, "--rank", *more)
    assert refused.returncode == 1 and "not complete" in refused.stderr


def test_designs_get_seven_tenths_of_todays_same_video_matches(monkeypatch):
    seen = []

    def score_batch(b, designs, index, edits, allowed, fixed, detail):
        seen.append(allowed)
        raise KeyboardInterrupt

    monkeypatch.setattr(s, "baseline", lambda args: {"same_matches": 1220})
    monkeypatch.setattr(s, "state", lambda args, name: "missing")
    monkeypatch.setattr(s, "inputs", lambda args: {})
    monkeypatch.setattr(s, "read_inputs", lambda args: ([], [], {}))
    monkeypatch.setattr(s, "score_batch", score_batch)
    with pytest.raises(KeyboardInterrupt):
        s.run_batch(argparse.Namespace(designs=None, limits=None), s.TODAY[0], [])
    assert seen == [854]


def test_steps_1_2_and_3(tmp_path):
    """The three steps on three small sets of clips, with step 3's limits given."""
    one, two, three = (tmp_path / x for x in ("one", "two", "three"))
    for seed, root in enumerate((one, two, three), 20):
        root.mkdir()
        make_data(root, seed)

    def step(root, *more):
        out = ""
        for what in (("--baseline",), ("--all", "--workers", 4), ("--rank",)):
            got = run(root, *what, *more)
            assert got.returncode == 0, got.stderr
            out = got.stdout
        return out

    step(one)
    fifty = one / "results" / "step2_designs.txt"
    names = fifty.read_text().split()
    assert len(names) == len(set(names)) == 50
    ranking = s.read_csv(one / "results" / "ranking.csv")
    assert len(ranking) == 52272 + 2
    for c in s.CLASSES:  # the first 10 of each class are in
        place = {r[f"rank_{c}"]: r["name"] for r in ranking}
        assert {place[str(k)] for k in range(1, 11)} <= set(names)

    step(two, "--designs", fifty)
    limits = two / "results" / "ranking.csv"
    winners = two / "results" / "step3_designs.txt"
    before = rows_of(limits)
    # pHash got no limit in step 2: step 3 must still score it, as matching nothing.
    rows = s.read_csv(limits)
    for r in rows:
        if r["name"] == "phash512":
            r["t"] = ""
    limits.write_text(s.to_csv(rows))
    out = step(three, "--designs", winners, "--limits", limits)
    verdict = rows_of(three / "results" / "verdict.csv")
    won = winners.read_text().split()
    assert list(verdict) == [*s.winners(limits), "today", "phash512"]
    assert set(won) == set(s.winners(limits)) and not (three / "results" / "ranking.csv").exists()
    assert verdict["today"]["t"] == "2" and verdict["today"]["verdict"] == "reference"
    assert verdict["phash512"]["t"] == "" and float(verdict["phash512"]["copies"]) == 0
    for name, r in verdict.items():
        for k in ("limit_part", "limit_window"):
            assert r[k] == before[name][k]
        assert float(r["copies_low"]) <= float(r["copies"]) <= float(r["copies_high"])
    for name in won:
        assert verdict[name]["t"] == before[name]["t"]
    first = next(n for n, c in s.winners(limits).items() if "any" in c)
    passes = verdict[first]["verdict"] == "pass"
    assert (f"the first candidate passes: {first}" in out) == passes

    # A first candidate with limits that are far off fails, and is not called a winner.
    rows = s.read_csv(limits)
    for r in rows:
        if r["name"] == first:
            r |= {"t": "9000", "limit_part": "0", "limit_window": "0"}
    limits.write_text(s.to_csv(rows))
    shutil.rmtree(three / "results")
    out = step(three, "--designs", winners, "--limits", limits)
    bad = rows_of(three / "results" / "verdict.csv")[first]
    assert bad["verdict"] == bad["no_different_video_matches"] == "fail"
    assert bad["same_video_matches_within_today"] == "fail"
    assert bad["honest_flagged_within_1_percent"] == "fail"
    assert f"FAIL {first}" in out and "the first candidate passes" not in out

    # Step 3 is for step 2's winners only.
    other = tmp_path / "other.txt"
    other.write_text(names[0] + "\n" + names[1] + "\n" + names[2] + "\n" + names[3] + "\n")
    refused = run(three, "--all", "--designs", other, "--limits", limits)
    assert refused.returncode == 1 and "does not hold the winners" in refused.stderr
    shutil.rmtree(tmp_path)


def test_a_batch_needs_a_baseline_from_the_same_inputs(folder):
    batch = ("--batch", BATCHES[0], "--designs", folder / "designs.txt")
    os.rename(folder / "results", folder / "old")
    refused = run(folder, *batch)
    assert refused.returncode == 1 and "run --baseline first" in refused.stderr
    os.rename(folder / "old", folder / "results")
    assert run(folder, *batch).returncode == 0
    edits = folder / "edits.json"
    edits.write_text(edits.read_text() + "\n")
    for args in (batch, ("--all", *batch[2:]), ("--baseline",)):
        refused = run(folder, *args)
        assert refused.returncode == 1 and ("stale" in refused.stderr or "other" in refused.stderr)
    checked = run(folder, "--check", *batch[2:])
    assert checked.returncode == 1 and "result is stale" in checked.stdout


def test_a_damaged_result_is_found_and_made_again(folder):
    more = ("--designs", folder / "designs.txt")
    assert run(folder, "--batch", BATCHES[0], *more).returncode == 0
    path = folder / "results" / f"{BATCHES[0]}.csv"
    good = path.read_bytes()
    before = path.stat().st_mtime_ns
    assert "already finished" in run(folder, "--batch", BATCHES[0], *more).stdout
    assert path.stat().st_mtime_ns == before
    for damage in (lambda: path.write_bytes(good[:-20]), path.unlink):
        damage()
        checked = run(folder, "--check", *more)
        assert checked.returncode == 0 and "result is damaged, --all makes" in checked.stdout
        assert run(folder, "--batch", BATCHES[0], *more).returncode == 0
        assert path.read_bytes() == good
    # --all cannot repair the baseline, but --baseline can, and the batches stay valid.
    path = folder / "results" / "baseline.csv"
    path.write_bytes(b"")
    checked = run(folder, "--check", *more)
    assert checked.returncode == 1 and "baseline: result is damaged" in checked.stdout
    assert run(folder, "--baseline").returncode == 0
    assert run(folder, "--check", *more).returncode == 0
    assert "already finished" in run(folder, "--batch", BATCHES[0], *more).stdout


def test_check_finds_a_changed_frame_file(folder):
    assert run(folder, "--check").returncode == 0
    file = folder / "original-b.npz"
    data = bytearray(file.read_bytes())
    data[len(data) // 2] ^= 1
    file.write_bytes(data)
    checked = run(folder, "--check")
    assert checked.returncode == 1 and "original-b.npz: not the file in the index" in checked.stdout


def test_check_finds_another_search_prepare(folder):
    index = json.loads((folder / "index.json").read_text())
    (folder / "index.json").write_text(json.dumps(index | {"search_prepare.py": "0" * 64}))
    shutil.rmtree(folder / "results")
    checked = run(folder, "--check")
    assert checked.returncode == 1 and "not the program that made the index" in checked.stdout


def test_all_goes_on_past_a_failed_batch(folder):
    file = folder / "original-a.npz"
    with np.load(file) as z:
        arrays = {k: z[k] for k in z.files if k != "s2_half_g64"}
    np.savez(file, **arrays)
    done = run(folder, "--all", "--designs", folder / "designs.txt")
    assert done.returncode == 1
    assert done.stdout.count("FAILED with exit code 1") == 2 and "2 batches failed" in done.stdout
    finished = {p.stem for p in (folder / "results").glob("img*.json")}
    assert finished == set(BATCHES[:2])


@pytest.mark.parametrize("stop", [signal.SIGTERM, signal.SIGKILL])
def test_a_killed_run_resumes(folder, stop):
    more = ("--all", "--workers", 2, "--designs", folder / "designs.txt")
    results = folder / "results"
    p = subprocess.Popen(command(folder, *more), stdout=subprocess.DEVNULL)
    deadline = time.monotonic() + 60
    while not list(results.glob("img*.json")) and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.4)  # the next batch has started
    found = subprocess.run(["pgrep", "-P", str(p.pid)], capture_output=True, text=True).stdout
    p.send_signal(stop)
    assert p.wait(timeout=30) == (128 + 15 if stop == signal.SIGTERM else -9)
    time.sleep(0.2)
    assert found and not [pid for pid in found.split() if os.path.exists(f"/proc/{pid}/exe")]
    args = SimpleNamespace(index=str(folder / "index.json"), limits=None)
    args.designs = str(folder / "designs.txt")
    states = {b: s.state(args, b) for b in BATCHES}
    assert set(states.values()) == {"finished", "missing"}
    kept = {
        b: (results / f"{b}.csv").stat().st_mtime_ns for b in BATCHES if states[b] == "finished"
    }
    assert run(folder, *more).returncode == 0
    assert {b: (results / f"{b}.csv").stat().st_mtime_ns for b in kept} == kept
    resumed = snapshot(folder)
    for p in results.glob("img*"):
        p.unlink()
    assert run(folder, *more).returncode == 0
    assert snapshot(folder) == resumed

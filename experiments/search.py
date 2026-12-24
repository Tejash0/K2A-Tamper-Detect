"""Hash search: scores the 52,272 designs of experiments/SEARCH_PLAN.md (sections 4, 6, 8).

One batch is one level stream (img, grid, ovb, shape, stretch). Its block levels are computed once
per frame and reduced to bits per part for every question. A design's distance is the sum of its
questions' distances, so designs are scored from per-question results.

Usage (section 2 of the plan has the full command, with the memory cap):
  uv run --no-sync python experiments/search.py --list | --check | --baseline | --batch NAME |
      --all [--workers W] | --status | --rank  [--index PATH] [--designs FILE] [--limits CSV]
Order:  --check, --baseline, --all, --rank. Step 2 adds --designs with step 1's
        step2_designs.txt; step 3 adds step 2's step3_designs.txt and, as --limits, its
        ranking.csv, and there --rank writes verdict.csv: the pass rules and intervals.
Input:  index.json (--index), and edits.json beside it, from experiments/search_prepare.py.
Output: results/ beside the index: baseline.*, <batch>.csv and then <batch>.json, ranking.csv.
        A result is finished when its .json is there, was made from these inputs and agrees with
        its files. Finished results are never made again, damaged ones are, and results made from
        other inputs stop the program.
"""

import argparse
import csv
import ctypes
import hashlib
import io
import json
import os
import resource
import signal
import subprocess
import sys
import time
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product
from typing import NamedTuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX = os.path.join(ROOT, "experiments", ".cache", "search", "index.json")

SHAPES = ("diag", "x", "plus", "star", "full")
REFS = ("128", "mean")
MARGINS = (0, 2, 4)
QUESTIONS = "RBLTNM"
QUESTS = (*QUESTIONS, *map("".join, combinations(QUESTIONS, 2)))
PARTS = {"1.25": Fraction(5, 4), "0.625": Fraction(5, 8), "0.333": Fraction(1, 3)}  # seconds
JOINS = ("vote", "weighted", "average")
# What a block is asked: bit 1 per ref, then every question with each of its margins.
STREAMS = [*REFS, *((q, m) for q in QUESTIONS for m in MARGINS if m or q not in "LT")]
ROW_BITS = 512
MIN_ROW_S = 2.5
SEGMENT_S = 10

HONEST = ("crf23", "crf28", "half", "heavy", "fps15", "trim")
TRIM_US = (600_000, 9_400_000)
EDITS = ("edit_0.5", "edit_1", "edit_2")
REPORT = ("bright", "darken", "overlay")  # original source only, not scored
MAX_FAR = 0.001  # the old rule, analyze.MAX_FAR
MAX_FLAGGED = Fraction(1, 200)  # of the honest copies
WINDOW_S = Fraction(5, 4)
EPS = 1e-10  # levels closer than this are tied: float noise in a mean must not set a bit
CLASSES = {"256": 256, "512": 512, "1024": 1024, "any": ROW_BITS * 1000}  # bits per 10 s
TODAY_BITS = 2  # the match limit of today's hash as the reference, row "today"
NO_LIMIT = -1  # a given match limit of a design that got none: it matches nothing
# Limits are fitted, and designs qualify, with room to spare against today's hash: a design exactly
# at its level would fail step 3's strict rules half the time by chance.
SAME_ROOM = Fraction(7, 10)  # of its same-video matches
COPIES_ROOM = Fraction(1, 50)  # above its copies score
MAX_FLAGGED_NEW = Fraction(1, 100)  # step 3: of the honest copies
RESAMPLES = 2000
SEED = 20261224


class Batch(NamedTuple):
    img: int
    grid: int
    ovb: int
    shape: str
    stretch: int

    @property
    def name(self) -> str:
        return f"img{self.img}-grid{self.grid}-ovb{self.ovb}-{self.shape}-stretch{self.stretch}"

    @property
    def side(self) -> int:
        return (1 + self.ovb) * self.grid - self.ovb


class Design(NamedTuple):
    ref: str
    quest: str
    margin: int
    part: str
    ovt: int
    join: str

    def name(self, b: Batch) -> str:
        rest = f"{self.ref}-{self.quest}-m{self.margin}-p{self.part}-ovt{self.ovt}-{self.join}"
        return f"{b.name}-{rest}"

    @property
    def streams(self) -> list[int]:
        return [STREAMS.index(x) for x in (self.ref, *((q, self.margin) for q in self.quest))]


TODAY = Batch(32, 4, 0, "plus", 2), Design("128", "R", 0, "1.25", 0, "vote")


# --- The design space. --------------------------------------------------------------------------


def layouts(b: Batch) -> list[tuple[str, int, int]]:
    """The allowed (part, ovt, bits per block) of a batch."""
    out = []
    for part, ovt, bits in product(PARTS, (0, 1), (2, 3)):
        rows = ROW_BITS // (b.side**2 * bits)
        if rows * PARTS[part] / (1 + ovt) >= MIN_ROW_S:
            out.append((part, ovt, bits))
    return out


def batches() -> list[Batch]:
    """Every batch that has a layout, the one with today's hash first."""
    every = [
        b
        for b in map(Batch._make, product((32, 64), (4, 8), (0, 1), SHAPES, (2, 5)))
        if layouts(b) and not (b.img // b.grid == 4 and b.shape == "star")  # there star = full
    ]
    return sorted(every, key=lambda b: b != TODAY[0])


def designs(b: Batch) -> list[Design]:
    return [
        Design(ref, quest, margin, part, ovt, join)
        for part, ovt, bits in layouts(b)
        for ref, quest, margin, join in product(REFS, QUESTS, MARGINS, JOINS)
        if len(quest) == bits - 1 and (margin or not set("LT") & set(quest))
    ]


# --- From frames to bits per part. --------------------------------------------------------------


def shape_pixels(shape: str, p: int) -> np.ndarray:
    """Flat pixel indices of a shape in a p x p block."""
    if p == 16:  # each pixel of the 8x8 mask becomes 2x2 pixels
        mask = np.zeros((8, 8), bool)
        mask.flat[shape_pixels(shape, 8)] = True
        return np.flatnonzero(mask.repeat(2, 0).repeat(2, 1))
    r, c = np.divmod(np.arange(p * p), p)
    centre = (p // 2 - 1, p // 2)
    x = (r == c) | (r + c == p - 1)
    plus = np.isin(r, centre) | np.isin(c, centre)
    masks = {"diag": r == c, "x": x, "plus": plus, "star": x | plus, "full": r >= 0}
    return np.flatnonzero(masks[shape])


def block_levels(gray: np.ndarray, b: Batch) -> np.ndarray:
    """(n, img, img) uint8 frames -> (n, blocks) levels, the stretch and mean as hash_v3's."""
    g = gray.astype(np.float64)
    low, high = np.percentile(g, [b.stretch, 100 - b.stretch], axis=(1, 2))[:, :, None, None]
    span = high - low
    g = np.clip((g - low) * 255 / np.where(span < 1, 1, span), 0, 255)
    g[span[:, 0, 0] < 1] = 0
    p = b.img // b.grid
    step = p // (1 + b.ovb)
    blocks = np.lib.stride_tricks.sliding_window_view(g, (p, p), (1, 2))[:, ::step, ::step]
    return blocks.reshape(len(g), b.side**2, p * p)[:, :, shape_pixels(b.shape, p)].mean(2)


def ask(level: np.ndarray, earlier: np.ndarray, b: Batch, eps: float = 0) -> np.ndarray:
    """(n, blocks) levels -> (n, STREAMS, blocks) bits. earlier: the row M compares with, or -1.
    eps: tolerance of all but N and M; 0 on frames, where hash_v3 compares the bare floats."""
    side, o = b.side, 1 + b.ovb  # neighbours are one full block width away
    grid = level.reshape(-1, side, side)
    padded = np.pad(np.stack([grid, np.ones_like(grid)]), ((0, 0), (0, 0), (o, o), (o, o)))
    total, count = sum(
        padded[:, :, y : y + side, x : x + side]
        for y, x in product((0, o, 2 * o), repeat=2)
        if (y, x) != (o, o)
    )
    other = {
        "128": np.nextafter(128, 0) - eps,  # level >= 128
        "mean": level.mean(1)[:, None, None] + eps,
        "R": np.roll(grid, -o, 2) + eps,
        "L": np.roll(grid, o, 2) + eps,
        "B": np.roll(grid, -o, 1) + eps,
        "T": np.roll(grid, o, 1) + eps,
        "N": total / count + EPS,
        "M": np.where((earlier >= 0)[:, None, None], grid[earlier] + EPS, np.inf),
    }
    asked = [(x, 0) if x in REFS else x for x in STREAMS]
    return np.stack([grid > other[x] + m for x, m in asked], 1).reshape(len(level), -1, side**2)


def part_edges(part: str, ovt: int) -> tuple[np.ndarray, np.ndarray]:
    """Start and end of every part inside the segment, in integer microseconds."""
    length = PARTS[part]
    step = length / (1 + ovt)
    starts = [k * step for k in range((SEGMENT_S - length) // step + 1)]
    return tuple(np.array([round(x * 1_000_000) for x in e])
                 for e in (starts, [s + length for s in starts]))  # fmt: skip


def micros(pts: np.ndarray) -> np.ndarray:
    """Integer microseconds from the first frame."""
    t = np.array([round(x * 1_000_000) for x in pts.tolist()])
    if (np.diff(t) < 0).any():
        raise ValueError("frame times decrease")
    return t - t[0]


def codes_of(t: np.ndarray, level: np.ndarray, b: Batch, times: list) -> list[np.ndarray]:
    """Per (part, ovt) in times, a (STREAMS, parts, blocks) uint8 array: bits 0 to 3 are the
    vote's weight, bit 4 is the vote's bit and bit 5 the average's. t: frame times in us."""
    frame_ones = {}
    for part in {part for part, _ in times}:
        lag = round(PARTS[part] * 1_000_000)
        bits = ask(level, np.searchsorted(t, t - lag, "right") - 1, b)
        frame_ones[part] = np.concatenate([bits, bits[:1]]).astype(np.int32)
    padded = np.concatenate([level, level[:1]])  # reduceat needs every edge to be a valid row
    out = []
    for part, ovt in times:
        starts, ends = part_edges(part, ovt)
        lo, hi = np.searchsorted(t, starts), np.searchsorted(t, ends)
        n, edges = hi - lo, np.stack([lo, hi], 1).ravel()
        some = (n > 0)[:, None, None]
        size = np.maximum(n, 1)[:, None, None]
        ones = np.add.reduceat(frame_ones[part], edges)[::2]
        lead = 2 * ones - n[:, None, None]  # n (2f - 1)
        weight = np.rint(15 * np.abs(lead) / size).astype(np.uint8)
        mean = np.add.reduceat(padded, edges)[::2] / size[:, 0]
        earlier = np.arange(len(n)) - (1 + ovt)
        earlier[(earlier < 0) | (n[earlier] == 0)] = -1
        average = ask(mean, earlier, b, EPS)
        code = (weight | (lead >= 0) * np.uint8(16) | average * np.uint8(32)) * some
        out.append(code.transpose(1, 0, 2))
    return out


def phash_codes(t: np.ndarray, g64: np.ndarray) -> list[np.ndarray]:
    """pHash-512 as one question with 64 blocks: per 1.25 s part, the hash of the frame nearest
    the part's middle, the earlier one on a tie (harness._middles)."""
    import imagehash
    from PIL import Image

    out = np.zeros((1, 8, 64), np.uint8)
    for k, (start, end) in enumerate(zip(*part_edges("1.25", 0), strict=True)):
        at = np.flatnonzero((t >= start) & (t < end))
        if len(at):
            i = at[np.argmin(np.abs(t[at] - start - (end - start) // 2))]
            out[0, k] = 16 * imagehash.phash(Image.fromarray(g64[i])).hash.ravel()
    return [out]


def splice(t: np.ndarray, donor_t: np.ndarray, edit: dict) -> tuple[np.ndarray, np.ndarray]:
    """The frames an edit replaces, and the donor frames that replace them (as search_prepare)."""
    start, length, donor_start = (
        round(edit[k] * 1_000_000) for k in ("start_s", "length_s", "donor_start_s")
    )
    at = np.flatnonzero((t >= start) & (t < start + length))
    return at, np.searchsorted(donor_t, t[at] - start + donor_start, "right") - 1


def inside(part: str, ovt: int, moves: bool) -> np.ndarray:
    """The parts a trimmed copy is compared on; with M, the earlier part must be inside too."""
    starts, ends = part_edges(part, ovt)
    lag = round(PARTS[part] * 1_000_000) if moves else 0
    return (starts - lag >= TRIM_US[0]) & (ends <= TRIM_US[1])


# --- Distances. ---------------------------------------------------------------------------------


def part_distances(ref: np.ndarray, copy: np.ndarray, join: str) -> np.ndarray:
    """(..., parts, blocks) codes -> (..., parts) distances of a copy from its reference."""
    differ = (ref ^ copy) >> (5 if join == "average" else 4) & 1
    return (differ * (copy & 15) if join == "weighted" else differ).sum(-1, dtype=np.uint16)


def pair_distances(ref: np.ndarray, copy: np.ndarray, join: str, keep: np.ndarray) -> np.ndarray:
    """Distance [reference, copy] of every pair of (n, parts, blocks) codes, on the kept parts.
    Whole numbers below 2**16, so float32 is exact."""
    shift = 5 if join == "average" else 4
    x, y = ((c[:, keep].reshape(len(c), -1) >> shift & 1).astype(np.float32) for c in (ref, copy))
    w = (copy[:, keep].reshape(len(copy), -1) & 15).astype(np.float32) if join == "weighted" else 1
    return (x @ (w * (1 - 2 * y)).T + (w * y).sum(1)).astype(np.uint16)


# The codes a wrong pair's query can have: 0 is the original, then HONEST. The trimmed copy is
# there twice, compared without and with M's rule, so rows 0-6 serve designs without M, 1-7 with.
QUERIES = (6, 0, 1, 2, 3, 4, 5, 6)


def wrong_pairs(codes: np.ndarray, join: str, part: str, ovt: int, source, clip):
    """Per source: the (streams, QUERIES, pairs) distances of every segment from every other
    original, different-video pairs first, and how many of those there are."""
    keeps = [np.ones(codes.shape[3], bool)] * len(QUERIES)
    keeps[0], keeps[-1] = inside(part, ovt, False), inside(part, ovt, True)
    for s in dict.fromkeys(source.tolist()):
        at = np.flatnonzero(source == s)
        different = clip[at][:, None] != clip[at]
        same = ~different & ~np.eye(len(at), dtype=bool)
        order = np.concatenate([np.flatnonzero(different), np.flatnonzero(same)])
        out = np.empty((codes.shape[1], len(QUERIES), len(order)), np.uint16)
        for q, (row, kind) in product(range(len(out)), enumerate(QUERIES)):
            d = pair_distances(codes[0, q][at], codes[kind, q][at], join, keeps[row])
            out[q, row] = d.ravel()[order]
        yield out, int(different.sum())


# --- Limits. ------------------------------------------------------------------------------------


def match_limit(lowest_different: int, same: np.ndarray, allowed: int) -> int | None:
    """The largest t with no different-video and at most `allowed` same-video distances <= t."""
    t = lowest_different - 1
    if allowed < same.size:
        t = min(t, np.partition(same, allowed)[allowed] - 1)
    return int(t) if t >= 0 else None


def neighbours(part: str, ovt: int) -> int:
    """How many neighbouring parts together span closest to 1.25 s."""
    step = PARTS[part] / (1 + ovt)
    return min(range(1, 10), key=lambda r: (abs(PARTS[part] + (r - 1) * step - WINDOW_S), r))


def edit_stats(d: np.ndarray, r: int) -> list[np.ndarray]:
    """Per row of (n, parts) distances: the largest part, and the largest sum of r neighbours."""
    if r == 1:
        return [d.max(1)]
    total = np.pad(d.cumsum(1, dtype=np.int64), ((0, 0), (1, 0)))
    return [d.max(1), (total[:, r:] - total[:, :-r]).max(1)]


def flagged(stats: list[np.ndarray], limits: list[int]) -> np.ndarray:
    return np.any([s > limit for s, limit in zip(stats, limits, strict=True)], axis=0)


def edit_limits(stats: list[np.ndarray]) -> list[int]:
    """Each limit is the smallest value at most a honest copies exceed, for the largest a that
    flags at most MAX_FLAGGED of them. More are flagged as a grows, so a is bisected."""
    ordered = [np.sort(s)[::-1] for s in stats]
    low, high = 0, len(stats[0]) - 1
    while low < high:
        a = (low + high + 1) // 2
        if flagged(stats, [o[a] for o in ordered]).sum() <= MAX_FLAGGED * len(stats[0]):
            low = a
        else:
            high = a - 1
    return [int(o[low]) for o in ordered]


# --- Scores. ------------------------------------------------------------------------------------


class Fixed(NamedTuple):
    """Limits that are given instead of fitted; None is fitted."""

    t: int | None = None
    edit: tuple[int, int] | None = None


def mean_share(row: dict, names) -> Fraction:
    """Exact mean of the shares whose counts a row holds."""
    return sum(Fraction(int(row[f"{c}_count"]), int(row[f"{c}_total"])) for c in names) / len(names)


def scaled(d: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Distances on the kept parts, scaled to all parts. Rounded up, which does not change
    whether D <= t, as t is a whole number."""
    return -(-d.astype(np.int64) * len(keep) // int(keep.sum()))


class Wrong(NamedTuple):
    """What the scores need from one source's wrong pairs. A row per query kind."""

    lowest: np.ndarray  # the smallest different-video distances
    same: np.ndarray  # every same-video distance
    different: int  # pairs
    matches: int  # of them within a fixed match limit


def summary(d: np.ndarray, n: int, trim: int, keep: np.ndarray, t: int | None) -> Wrong:
    """d: (queries, pairs) distances, the first n pairs from different videos."""
    lowest, same = d[:, :n].min(1, initial=65535).astype(np.int64), d[:, n:].astype(np.int64)
    lowest[trim], same[trim] = scaled(lowest[trim], keep), scaled(same[trim], keep)
    matches = 0
    if t not in (None, NO_LIMIT):
        limits = np.full(len(d), t, np.uint16)
        limits[trim] = t * int(keep.sum()) // len(keep)
        matches = int((d[:, :n] <= limits[:, None]).sum())
    return Wrong(lowest, same, n, matches)


def score(
    wrong: list[Wrong],
    near: dict,
    of: dict,
    orig: int,
    keep: np.ndarray,
    r: int,
    allowed: int,
    fixed: Fixed,
) -> tuple[dict, dict]:
    """The scores of one design, and per condition the (distance, matched, flagged) of its copies.
    near: condition -> (copies, parts) distances; of: condition -> the segment of each copy;
    orig: the row of the original queries."""
    lowest = np.min([w.lowest for w in wrong], 0)
    same = np.concatenate([w.same for w in wrong], 1)
    different = sum(w.different for w in wrong)
    pairs = different + same.shape[1]
    old_allowed = np.flatnonzero(np.arange(pairs) / pairs <= MAX_FAR)[-1]
    t = match_limit(lowest.min(), same.ravel(), allowed) if fixed.t is None else fixed.t
    t = None if t == NO_LIMIT else t
    limit = -1 if t is None else t

    # At least r neighbouring parts are kept, so zeros elsewhere never change a largest sum.
    near = near | {"trim": near["trim"] * keep}
    stats = {c: edit_stats(d, r) for c, d in near.items()}
    honest = [np.concatenate(s) for s in zip(*(stats[c] for c in HONEST), strict=True)]
    limits = edit_limits(honest) if fixed.edit is None else fixed.edit[: len(honest)]
    copies = {}
    for c, d in near.items():
        total = d.sum(1, dtype=np.int64)
        total = scaled(total, keep) if c == "trim" else total
        copies[c] = total, total <= limit, flagged(stats[c], limits)

    hits = {c: copies[c][1] for c in HONEST} | {c: copies[c][2] for c in EDITS}
    hits["honest_flagged"] = flagged(honest, limits)
    for c in EDITS:  # of the edits whose crf28 copy was not flagged before the edit
        hits[f"{c}_new"] = copies[c][2][~copies["crf28"][2][list(of[c])]]
    hits |= {f"{c}_matched": copies[c][1] for c in REPORT}
    hits |= {f"{c}_flagged": copies[c][2] for c in REPORT}
    shares = {}
    for c, x in hits.items():
        share = float(x.mean()) if x.size else None
        shares |= {c: share, f"{c}_count": int(x.sum()), f"{c}_total": x.size}
    return {
        "copies": float(mean_share(shares, HONEST)),
        "edits": float(mean_share(shares, EDITS)),
        "t": t,
        "t_old_rule": match_limit(lowest[orig], same[orig], old_allowed),
        "min_different": int(lowest.min()),
        "different_matches": sum(w.matches for w in wrong),  # 0 when t is fitted
        "different_pairs": len(lowest) * different,
        "same_matches": int((same <= limit).sum()),
        "same_pairs": same.size,
        "limit_part": limits[0],
        "limit_window": limits[-1],
        **shares,
    }, copies


# --- One batch. ---------------------------------------------------------------------------------


class Data(NamedTuple):
    """One (part, ovt) layout of every segment."""

    codes: np.ndarray  # (original and HONEST, streams, segments, parts, blocks)
    near: dict  # EDITS and REPORT: condition -> JOINS x copies of (streams, parts) distances
    of: dict  # condition -> the segment of each copy
    segments: list  # (source, clip, segment)


def gather(index: list[dict], edits: list[dict], load, reduce) -> list[Data]:
    """Read every clip file once. load(npz, segment, condition) gives a value per frame, and
    reduce(times, values) the codes per layout."""
    edits_of = defaultdict(list)
    for e in edits:
        edits_of[e["source"], e["clip"], e["segment"]].append(e)
    segments = [(e["source"], e["clip"], i) for e in index for i in e["segments"]]
    data: list[Data] = []
    n = -1
    for entry in index:
        with np.load(entry["file"]) as z:

            def track(i: int, c: str, z=z) -> tuple[np.ndarray, np.ndarray]:
                return micros(z[f"s{i}_{c}_pts"]), load(z, i, c)

            crf28 = {i: track(i, "crf28") for i in entry["segments"]}
            for i in entry["segments"]:
                n += 1
                t, x = crf28[i]
                keep = (t >= TRIM_US[0]) & (t < TRIM_US[1])
                for kind, c in enumerate(("orig", *HONEST)):
                    copy = (t[keep], x[keep]) if c == "trim" else crf28[i] if c == "crf28" else None
                    got = reduce(*(copy or track(i, c)))
                    for k, code in enumerate(got):
                        if len(data) == k:
                            shape = (7, len(code), len(segments), *code.shape[1:])
                            data.append(Data(np.empty(shape, np.uint8), {}, {}, segments))
                        data[k].codes[kind, :, n] = code
                copies = []
                for e in edits_of.pop((entry["source"], entry["clip"], i), []):
                    donor_t, donor = crf28[e["donor_segment"]]
                    at, donor_at = splice(t, donor_t, e)
                    edited = x.copy()
                    edited[at] = donor[donor_at]
                    copies.append((f"edit_{e['length_s']:g}", t, edited))
                if entry["source"] == "original":
                    copies += [(c, *track(i, c)) for c in REPORT]
                for c, *copy in copies:
                    for d, code in zip(data, reduce(*copy), strict=True):
                        near = d.near.setdefault(c, ([], [], []))
                        for join, out in zip(JOINS, near, strict=True):
                            out.append(part_distances(d.codes[0, :, n], code, join))
                        d.of.setdefault(c, []).append(n)
    if edits_of:
        raise ValueError(f"edits of segments that are not in the index: {list(edits_of)[:3]}")
    if missing := {*EDITS, *REPORT} - set(data[0].near):
        raise ValueError(f"no test data for {sorted(missing)}")
    if len({clip for _, clip, _ in segments}) < 2:
        raise ValueError("false matches need at least two clips")
    for d in data:
        d.of.update({c: range(len(segments)) for c in HONEST})
    return data


def score_layout(data: Data, designs: list[Design], streams: list[int], allowed: int, fixed: dict):
    """Yields (design, scores, copies) for designs of one part and ovt. data holds `streams`."""
    source, clip, _ = (np.array(x) for x in zip(*data.segments, strict=True))
    for j, join in enumerate(JOINS):
        mine = [d for d in designs if d.join == join]
        if not mine:
            continue
        part, ovt = mine[0].part, mine[0].ovt
        keep = {d: inside(part, ovt, "M" in d.quest) for d in mine}

        def total(x: np.ndarray, d: Design) -> np.ndarray:
            first, *others = (x[streams.index(q)] for q in d.streams)
            return sum(others, first)  # uint16 holds the largest distance, 15 * 2048

        wrong = {d: [] for d in mine}
        for pairs, n in wrong_pairs(data.codes, join, part, ovt, source, clip):
            for d in mine:
                rows, trim = (slice(1, 8), 6) if "M" in d.quest else (slice(0, 7), 0)
                got = summary(total(pairs[:, rows], d), n, trim, keep[d], fixed.get(d, Fixed()).t)
                wrong[d].append(got)
        near = {c: part_distances(data.codes[0], data.codes[k], join)
                for k, c in enumerate(HONEST, 1)}  # fmt: skip
        near |= {c: np.stack(x[j], 1) for c, x in data.near.items()}
        for d in mine:
            mine_near = {c: total(x, d) for c, x in near.items()}
            orig = 0 if "M" in d.quest else 1
            r = neighbours(part, ovt)
            limits = fixed.get(d, Fixed())
            yield d, *score(wrong[d], mine_near, data.of, orig, keep[d], r, allowed, limits)


def segment_rows(name: str, data: Data, copies: dict) -> list[dict]:
    return [
        {"design": name, "source": source, "clip": clip, "segment": i, "condition": c,
         "distance": int(distance), "matched": int(matched), "flagged": int(over)}
        for c, x in copies.items()
        for n, distance, matched, over in zip(data.of[c], *x, strict=True)
        for source, clip, i in [data.segments[n]]
    ]  # fmt: skip


def score_batch(
    b: Batch,
    designs: list[Design],
    index: list[dict],
    edits: list[dict],
    allowed: int,
    fixed: dict,
    detail: bool,
) -> tuple[list[dict], list[dict]]:
    """A row per design, and with detail a row per copy. fixed: design -> Fixed."""
    streams = sorted({q for d in designs for q in d.streams})
    times = list(dict.fromkeys((d.part, d.ovt) for d in designs))
    rows, per_segment = {}, []
    # With detail there are few designs but maybe many clips: one layout in memory at a time.
    for group in [[x] for x in times] if detail else [times]:
        data = gather(
            index,
            edits,
            lambda z, i, c: block_levels(z[f"s{i}_{c}_g{b.img}"], b),
            lambda t, x, group=group: [c[streams] for c in codes_of(t, x, b, group)],
        )
        for time_layout in group:
            layout = data.pop(0)
            mine = [d for d in designs if (d.part, d.ovt) == time_layout]
            for d, row, copies in score_layout(layout, mine, streams, allowed, fixed):
                bits = layout.codes.shape[3] * b.side**2 * len(d.streams)
                rows[d] = {"name": d.name(b), **b._asdict(), **d._asdict(), "bits": bits, **row}
                if detail:
                    per_segment += segment_rows(d.name(b), layout, copies)
            del layout
    return [rows[d] for d in designs], per_segment


# --- Files. -------------------------------------------------------------------------------------


def _sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def results(args, name: str) -> str:
    return os.path.join(os.path.dirname(args.index), "results", name)


def save(path: str, text: str) -> str:
    """Write a whole file or nothing, on the disk before it gets its name. Returns its sha256."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = f"{path}.{os.getpid()}.part"
    with open(part, "w", newline="") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, path)
    folder = os.open(os.path.dirname(path), os.O_RDONLY)
    os.fsync(folder)
    os.close(folder)
    return hashlib.sha256(text.encode()).hexdigest()


def to_csv(rows: list[dict]) -> str:
    f = io.StringIO()
    writer = csv.DictWriter(f, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue()


def inputs(args, name: str = "") -> dict[str, str | None]:
    """sha256 of everything a result depends on. The index holds the frame files' own."""
    paths = {
        "search.py": os.path.abspath(__file__),
        "index.json": args.index,
        "edits.json": os.path.join(os.path.dirname(args.index), "edits.json"),
        "designs": args.designs,
        "limits": args.limits,
    }
    if name != "baseline":
        paths["baseline.json"] = results(args, "baseline.json")
    else:
        del paths["designs"]
    return {k: path and _sha(path) for k, path in paths.items()}


def state(args, name: str) -> str:
    """missing, damaged (a file is gone or changed), stale (from other inputs) or finished."""
    try:
        with open(results(args, name + ".json")) as f:
            done = json.load(f)
        if done["inputs"] != inputs(args, name):
            return "stale"
        same = all(_sha(results(args, k)) == v for k, v in done["outputs"].items())
        return "finished" if same else "damaged"
    except FileNotFoundError:
        return "damaged" if os.path.exists(results(args, name + ".json")) else "missing"
    except (ValueError, KeyError):
        return "damaged"


def finish(args, name: str, made_from: dict, rows, per_segment, more: dict) -> None:
    """Write a result's CSVs, then the .json that makes it finished."""
    outputs = {f"{name}.csv": to_csv(rows)}
    if per_segment:
        outputs[f"{name}_segments.csv"] = to_csv(per_segment)
    shas = {k: save(results(args, k), text) for k, text in outputs.items()}
    done = more | {"inputs": made_from, "outputs": shas}
    save(results(args, name + ".json"), json.dumps(done, indent=1) + "\n")


def read_csv(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_inputs(args) -> tuple[list[dict], list[dict], dict]:
    """The index entries, the edits, and with --limits the Fixed of every name in it."""
    with open(args.index) as f, open(os.path.join(os.path.dirname(args.index), "edits.json")) as g:
        index, edits = json.load(f)["entries"], json.load(g)["edits"]
    fixed = {}
    if args.limits:
        for r in read_csv(args.limits):
            t = int(r["t"]) if r["t"] else NO_LIMIT
            fixed[r["name"]] = Fixed(t, (int(r["limit_part"]), int(r["limit_window"])))
    return index, edits, fixed


def fixed_for(args, fixed: dict, name: str) -> Fixed:
    if args.limits and name not in fixed:
        raise SystemExit(f"{args.limits} has no limits for {name}")
    return fixed.get(name, Fixed())


def winners(limits: str) -> dict[str, list[str]]:
    """The designs an earlier ranking.csv puts first -> the size classes they won, "any" first."""
    won = defaultdict(list)
    rows = read_csv(limits)
    for c in reversed(CLASSES):
        for r in rows:
            if r[f"rank_{c}"] == "1":
                won[r["name"]].append(c)
    return dict(won)


def wanted(args) -> dict[Batch, list[Design]]:
    """The batches to run and their designs: all, or those named in --designs."""
    every = {b: designs(b) for b in batches()}
    if not args.designs:
        return every
    with open(args.designs) as f:
        names = set(f.read().split())
    some = {b: [d for d in ds if d.name(b) in names] for b, ds in every.items()}
    if unknown := names - {d.name(b) for b, ds in some.items() for d in ds}:
        raise SystemExit(f"{args.designs}: unknown designs {sorted(unknown)}")
    if args.limits and names != set(winners(args.limits)):
        raise SystemExit(f"{args.designs} does not hold the winners of {args.limits}")
    return {b: ds for b, ds in some.items() if ds}


# --- Commands. ----------------------------------------------------------------------------------


def run_baseline(args) -> None:
    """Today's hash at its 2-bit limit, which sets the bar for every design, and pHash-512."""
    if (now := state(args, "baseline")) in ("finished", "stale"):
        if now == "stale":
            raise SystemExit("baseline.json is from other inputs; move the results away")
        print("baseline: already finished")
        return
    made_from = inputs(args, "baseline")
    index, edits, fixed = read_inputs(args)
    b, d = TODAY
    limits = {d: Fixed(TODAY_BITS, fixed_for(args, fixed, "today").edit)}
    (today,), per_segment = score_batch(b, [d], index, edits, 0, limits, True)
    # Its own name: the same design in a batch is a candidate, whose fitted limit may differ.
    today["name"] = "today"
    for r in per_segment:
        r["design"] = "today"
    share = float(100 * mean_share(today, HONEST[:3]))
    print(f"today's hash: old rule t = {today['t_old_rule']}, {share:.2f} % of crf23, crf28, half")
    if os.path.realpath(args.index) == os.path.realpath(INDEX):  # as roc_v3_dev.md
        if (today["t_old_rule"], round(share, 2)) != (2, 89.98):
            raise SystemExit("the development clips must give t = 2 and 89.98 %")
    (data,) = gather(index, edits, lambda z, i, c: z[f"s{i}_{c}_g64"], phash_codes)
    ref = Design("128", "", 0, "1.25", 0, "vote")  # one question
    limits = {ref: fixed_for(args, fixed, "phash512")}
    allowed = int(SAME_ROOM * today["same_matches"])
    ((_, row, copies),) = score_layout(data, [ref], ref.streams, allowed, limits)
    blank = dict.fromkeys((*Batch._fields, *Design._fields))
    phash = {"name": "phash512", **blank, "bits": 512, **row}
    per_segment += segment_rows("phash512", data, copies)
    bar = ("same_matches", *(f"{c}_{x}" for c in HONEST for x in ("count", "total")))
    more = {"today": {k: today[k] for k in bar}}
    finish(args, "baseline", made_from, [today, phash], per_segment, more)
    for r in (today, phash):
        print(f"{r['name']}: t = {r['t']}, copies {r['copies']:.4f}, edits {r['edits']:.4f}")


def baseline(args) -> dict:
    if (now := state(args, "baseline")) != "finished":
        raise SystemExit(f"the baseline is {now}: run --baseline first")
    with open(results(args, "baseline.json")) as f:
        return json.load(f)["today"]


def run_batch(args, b: Batch, ds: list[Design]) -> None:
    start = time.monotonic()
    today = baseline(args)
    if (now := state(args, b.name)) == "stale":
        raise SystemExit(f"{b.name}.json is from other inputs; move the results away")
    if now == "finished":
        print(f"{b.name}: already finished")
        return
    made_from = inputs(args)
    index, edits, fixed = read_inputs(args)
    limits = {d: fixed_for(args, fixed, d.name(b)) for d in ds}
    allowed = int(SAME_ROOM * today["same_matches"])
    rows, per_segment = score_batch(b, ds, index, edits, allowed, limits, bool(args.designs))
    git = ["git", "rev-parse", "HEAD"]
    more = {
        "seconds": round(time.monotonic() - start, 1),
        "peak_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
        "commit": subprocess.run(git, cwd=ROOT, capture_output=True, text=True).stdout.strip(),
    }
    finish(args, b.name, made_from, rows, per_segment, more)
    print(f"{b.name}: {len(rows)} designs, {more['seconds']} s, {more['peak_mb']} MB")


def run_all(args, names: list[str]) -> int:
    """Every unfinished batch in its own process, so one that dies takes no other with it."""
    baseline(args)
    states = {name: state(args, name) for name in names}
    if stale := [name for name, now in states.items() if now == "stale"]:
        raise SystemExit(f"from other inputs, move the results away: {', '.join(stale)}")
    todo = [name for name, now in states.items() if now != "finished"]
    print(f"{len(names) - len(todo)} of {len(names)} batches are finished", flush=True)
    made_from = inputs(args)
    command = [sys.executable, os.path.abspath(__file__), "--index", args.index]
    for option in ("designs", "limits"):
        command += [f"--{option}", getattr(args, option)] if getattr(args, option) else []
    env = os.environ | {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}

    def die_with_parent() -> None:
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda n, _: sys.exit(128 + n))
    running: dict[str, subprocess.Popen] = {}
    failed = []
    try:
        while todo or running:
            while todo and len(running) < args.workers:
                if inputs(args) != made_from:
                    raise SystemExit("an input changed during the run")
                name = todo.pop(0)
                running[name] = subprocess.Popen(
                    [*command, "--batch", name], env=env, preexec_fn=die_with_parent
                )
            time.sleep(0.2)
            for name in [name for name, p in running.items() if p.poll() is not None]:
                if code := running.pop(name).returncode:
                    failed.append(name)
                    print(f"{name}: FAILED with exit code {code}", flush=True)
    finally:
        for p in running.values():
            p.terminate()
        for p in running.values():
            p.wait()
    if failed:
        print(f"{len(failed)} batches failed, run --all again: {', '.join(failed)}")
    return bool(failed)


def check(args, names: list[str]) -> int:
    """Exit code 1 if --all must not start: a frame file or search_prepare.py is not the
    index's, a result is stale, or the baseline is damaged."""
    with open(args.index) as f:
        made = json.load(f)
    index = made["entries"]
    problems = [
        f"{e['file']}: not the file in the index"
        for e in index
        if not os.path.exists(e["file"]) or _sha(e["file"]) != e["sha256"]
    ]
    prepare = os.path.join(os.path.dirname(os.path.abspath(__file__)), "search_prepare.py")
    if _sha(prepare) != made["search_prepare.py"]:
        problems.append(f"{prepare}: not the program that made the index")
    states = {name: state(args, name) for name in ("baseline", *names)}
    problems += [f"{k}: result is stale" for k, now in states.items() if now == "stale"]
    if states["baseline"] == "damaged":
        problems.append("baseline: result is damaged, --baseline makes it again")
    for name in names:
        if states[name] == "damaged":
            print(f"{name}: result is damaged, --all makes it again")
    print("\n".join(problems) or "no problem found")
    done = sum(now == "finished" for now in states.values())
    print(f"{len(index)} frame files, {done} finished results, {len(problems)} problems")
    return bool(problems)


def status(args, names: list[str]) -> None:
    states = {name: state(args, name) for name in names}
    seconds = defaultdict(list)
    for name, now in states.items():
        if now == "finished":
            with open(results(args, name + ".json")) as f:
                seconds[name[:5]].append(json.load(f)["seconds"])  # by frame size
    every = [x for xs in seconds.values() for x in xs]
    left = [name for name, now in states.items() if now != "finished"]
    print(f"{len(every)} of {len(names)} batches finished, {len(left)} left")
    for name in left:
        print(f"  {name}: {states[name]}")
    if every:
        mean = sum(every) / len(every)
        rest = sum(np.mean(seconds.get(name[:5], [mean])) for name in left) / args.workers
        print(f"average {mean:.0f} s a batch, about {rest / 3600:.1f} h left "
              f"with {args.workers} workers")  # fmt: skip


def ranked(rows: list[dict], today: dict) -> dict[str, list[dict]]:
    """Per size class, the qualified designs, best first. All comparisons are exact."""
    bar = mean_share(today, HONEST) + COPIES_ROOM
    order = []
    for r in rows:
        copies = mean_share(r, HONEST)
        if r["t"] not in ("", None) and copies >= bar:
            order.append(((-mean_share(r, EDITS), -copies, int(r["bits"]), r["name"]), r))
    order = [r for _, r in sorted(order, key=lambda x: x[0])]
    return {c: [r for r in order if int(r["bits"]) <= most] for c, most in CLASSES.items()}


def rank(args, names: list[str]) -> None:
    """Merge every batch into ranking.csv, and list the designs of the next step. With given
    limits (step 3) there is nothing to rank: write the verdicts."""
    today = baseline(args)
    with open(args.index) as f:
        if json.load(f).get("complete") is not True:
            raise SystemExit("the index is not complete: some clips are not prepared")
    if left := [name for name in names if state(args, name) != "finished"]:
        raise SystemExit(f"{len(left)} batches are not finished: {', '.join(left)}")
    rows = [r for name in names for r in read_csv(results(args, name + ".csv"))]
    if args.limits:
        verdicts(args, names, {r["name"]: r for r in rows})
        return
    classes = ranked(rows, today)
    place = {c: {r["name"]: k for k, r in enumerate(rs, 1)} for c, rs in classes.items()}
    print(f"{len(classes['any'])} of {len(rows)} designs qualify")
    rows += read_csv(results(args, "baseline.csv"))  # today and phash512, not ranked
    rows = [{f"rank_{c}": place[c].get(r["name"]) for c in CLASSES} | r for r in rows]
    rows.sort(key=lambda r: (r["rank_any"] is None, r["rank_any"] or 0, r["name"]))
    save(results(args, "ranking.csv"), to_csv(rows))
    for c, rs in classes.items():
        for r in rs[:1]:
            print(f"best of size {c}: {r['name']}, copies {float(r['copies']):.4f},"
                  f" edits {float(r['edits']):.4f}, {r['bits']} bits")  # fmt: skip
    most, file = (1, "step3_designs.txt") if args.designs else (10, "step2_designs.txt")
    chosen = dict.fromkeys(r["name"] for rs in classes.values() for r in rs[:most])
    if not args.designs:
        for r in classes["any"]:
            if len(chosen) < 50:
                chosen[r["name"]] = None
    save(results(args, file), "".join(f"{name}\n" for name in chosen))
    print(f"{len(chosen)} designs in {results(args, file)}")


# --- Step 3. ------------------------------------------------------------------------------------


def pass_rules(r: dict, today: dict) -> dict[str, bool]:
    """Section 7's rules for one candidate, on exact counts. today: the reference's row."""
    honest = Fraction(int(r["honest_flagged_count"]), int(r["honest_flagged_total"]))
    return {
        "no_different_video_matches": int(r["different_matches"]) == 0,
        "same_video_matches_within_today": int(r["same_matches"]) <= int(today["same_matches"]),
        "honest_flagged_within_1_percent": honest <= MAX_FLAGGED_NEW,
        "copies_at_least_today": mean_share(r, HONEST) >= mean_share(today, HONEST),
        "edits_above_today": mean_share(r, EDITS) > mean_share(today, EDITS),
    }


def intervals(per_segment: dict[str, list[dict]]) -> dict[str, dict]:
    """Name -> 95 % intervals from resampling whole clips, a clip with all its sources. Every
    design sees the same resamples, so the differences from today's hash are paired."""
    clips = sorted({r["clip"] for r in per_segment["today"]})
    picks = np.random.default_rng(SEED).integers(0, len(clips), (RESAMPLES, len(clips)))
    weights = np.array([np.bincount(p, minlength=len(clips)) for p in picks])
    scores = {}
    for name, rows in per_segment.items():
        tally = np.zeros((len(clips), len(HONEST) + len(EDITS) + 1, 2), np.int64)  # hits, copies
        for r in rows:
            clip, c = clips.index(r["clip"]), r["condition"]
            if c in HONEST:
                tally[clip, HONEST.index(c)] += int(r["matched"]), 1
                tally[clip, -1] += int(r["flagged"]), 1
            elif c in EDITS:
                tally[clip, len(HONEST) + EDITS.index(c)] += int(r["flagged"]), 1
        hits, copies = np.moveaxis(np.tensordot(weights, tally, 1), 2, 0)
        share = hits / copies
        scores[name] = {
            "copies": share[:, : len(HONEST)].mean(1),
            "edits": share[:, len(HONEST) : -1].mean(1),
            "honest_flagged": share[:, -1],
        }
    out = {}
    for name, x in scores.items():
        x |= {f"{k}_minus_today": x[k] - scores["today"][k] for k in ("copies", "edits")}
        out[name] = {}
        for k, values in x.items():
            low, high = np.percentile(values, [2.5, 97.5]).tolist()
            out[name] |= {f"{k}_low": low, f"{k}_high": high}
    return out


def verdicts(args, names: list[str], rows: dict[str, dict]) -> None:
    """verdict.csv: every rule, the size classes of step 2 and the intervals per candidate, then
    today's hash and pHash-512 for comparison."""
    won = winners(args.limits)
    reference = {r["name"]: r for r in read_csv(results(args, "baseline.csv"))}
    today = reference["today"]
    per_segment = defaultdict(list)
    for name in ("baseline", *names):
        for r in read_csv(results(args, name + "_segments.csv")):
            per_segment[r["design"]].append(r)
    spans = intervals(per_segment)
    out, passed = [], []
    for name in (*won, *reference):
        r = (rows | reference)[name]
        rules = pass_rules(r, today) if name in won else {}
        ok = name in won and all(rules.values())
        row = {"name": name, "size_classes": " ".join(won.get(name, []))}
        row["verdict"] = ("pass" if ok else "fail") if name in won else "reference"
        for rule in pass_rules(today, today):
            row[rule] = ("pass" if rules[rule] else "fail") if name in won else ""
        for k in ("copies", "edits"):
            row[f"{k}_minus_today"] = float(r[k]) - float(today[k])
        out.append(row | spans[name] | {k: v for k, v in r.items() if k != "name"})
        passed += [name] if ok else []
        failed = [rule for rule, good in rules.items() if not good]
        print(f"{row['verdict'].upper()} {name} {row['size_classes']}"
              + (f" fails: {', '.join(failed)}" if failed else ""))  # fmt: skip
        for k in ("copies", "edits", "honest_flagged"):
            low, high = (spans[name][f"{k}_{end}"] for end in ("low", "high"))
            print(f"  {k} {float(r[k]):.4f} [{low:.4f}, {high:.4f}]")
        if name in won:
            print(f"  different-video matches {r['different_matches']} of {r['different_pairs']},"
                  f" same-video {r['same_matches']} (today {today['same_matches']})"
                  f" of {r['same_pairs']}")  # fmt: skip
    save(results(args, "verdict.csv"), to_csv(out))
    first = next((name for name, classes in won.items() if "any" in classes), None)
    if first in passed:
        print(f"the first candidate passes: {first}")
    elif passed:
        print(f"the first candidate fails; smaller options that pass: {', '.join(passed)}")
    else:
        print("no candidate passes: today's hash stays")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--list", action="store_true", help="print the batches and design counts")
    what.add_argument("--check", action="store_true", help="re-hash frame files and results")
    what.add_argument("--baseline", action="store_true", help="score today's hash and pHash-512")
    what.add_argument("--batch", metavar="NAME", help="run one batch")
    what.add_argument("--all", action="store_true", help="run every unfinished batch")
    what.add_argument("--status", action="store_true", help="show what is finished and time left")
    what.add_argument(
        "--rank", action="store_true", help="rank the finished batches, or judge step 3"
    )
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    parser.add_argument("--index", default=INDEX)
    parser.add_argument("--designs", help="only the designs named in this file, one per line")
    parser.add_argument("--limits", help="CSV of an earlier result whose limits are used")
    args = parser.parse_args()
    args.index = os.path.abspath(args.index)
    todo = {b.name: (b, ds) for b, ds in wanted(args).items()}
    names = list(todo)
    if args.list:
        for b, ds in todo.values():
            print(f"{b.name}: {len(layouts(b))} layouts, {len(ds)} designs")
        distinct = {(b[:3], x) for b, _ in todo.values() for x in layouts(b)}
        total = sum(len(ds) for _, ds in todo.values())
        print(f"{len(distinct)} layouts, {len(todo)} batches, {total} designs")
    elif args.check:
        return check(args, names)
    elif args.baseline:
        run_baseline(args)
    elif args.batch:
        if args.batch not in todo:
            raise SystemExit(f"unknown batch {args.batch}; --list prints them")
        run_batch(args, *todo[args.batch])
    elif args.all:
        return run_all(args, names)
    elif args.status:
        status(args, names)
    else:
        rank(args, names)
    return 0


if __name__ == "__main__":
    sys.exit(main())

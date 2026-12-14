"""Verification logic: what recorded footage does this file look like, and how far is that trusted.

Pure functions over plain data; the only I/O is reading the uploaded file. The caller
(server.api) looks up the upload's SHA-256 first: only an exact hit (plus a valid seal) proves
where a file came from, and it is not decoded. Everything else is perceptual similarity
("looks like segment N"), never proof of origin; `match` (the one matcher, the experiments call
it too) produces it.

An alignment is (camera, c): recorded wall time = upload time + c. A row's k2a is 8 bucket
words of 1.25 s from its segment's first frame, so along an alignment every recorded bucket
lands on a known stretch of the upload and can be compared with it.

1. Normalise the track once: finite times, sorted, one frame per time, at most MAX_TRACK_S
   from the earliest frame (the rest, and anything not decoded, is unresolved).
2. Seed: bucket the upload on a grid of one-frame phases; a recorded bucket word within one
   bit of an upload word votes for an alignment.
3. Fit: walk the recording along each alignment (rows by start time), keep runs of at least
   MIN_BUCKETS buckets within MATCH_BITS per 8, judged per segment as in v0 and split only
   where content clearly differs, and refine c by the shift that minimises the summed
   distance; the shifts within the noise of it are the reported offset range.
4. Anchor: runs are taken longest first. A run anchors only if no other alignment explains
   half of its evidence about as well on the same stretch, and it reproduces enough of the
   recording's changes over time (`_conclusive`). Other runs are unresolved stretches.
5. Label: one ordered partition of the upload into matched / partial / altered / foreign /
   unresolved spans; recording-only events between anchors (missing rows, recording gaps
   between consecutive seqs, unindexed seq holes) are listed separately.
6. Decide: every cap that could hide a seed or a rival marks the search incomplete, and an
   incomplete or partly unresolved upload is at most inconclusive.
It describes similarity; it does not detect tampering in general (a change within the
threshold is reported as matched).
"""

import bisect
import hashlib
import math
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import numpy as np

from k2a import hash_v2, record
from k2a.video import VideoError, iter_frames

# Provisional: experiments/v2_precheck.md measured re-encodes at max 5 bits and
# unrelated dark pairs at min 19 (variant d). The final value comes from the
# iteration-2 ROC study.
MATCH_BITS = 12
AMBIGUOUS_BITS = 2  # a rival this close to the best match makes the answer ambiguous
NEAR_BITS = MATCH_BITS + AMBIGUOUS_BITS  # rivals are kept up to here (the v0 margin)
FAR_BITS = MATCH_BITS // 2  # one bucket this far off is content that differs there
DIFF_BITS = MATCH_BITS // 4  # twice the match rate: a stretch this far off differs too
MIN_BUCKETS = 2  # 2.5 s: the shortest stretch that can match on its own
EVIDENCE_BITS = 8  # recorded bit changes a run must reproduce ...
EVIDENCE_RATE = 4  # ... and per 8 buckets of it; see _conclusive
MAX_TRACK_S = 600.0  # the upload is compared up to 10 minutes from its earliest frame
MAX_FRAMES = 300 * 600  # 300 fps over MAX_TRACK_S; more is not camera footage
MAX_PTS_S = 2.0**32  # about 136 years; larger frame times are crafted, not recorded
DECODE_S = 60.0  # wall-clock decode budget per upload; the rest is reported unresolved
# shortcut: EVIDENCE_BITS and EVIDENCE_RATE are calibrated on one clip (Shoplifting003); Stage 3
# recalibrates them on the 60-clip set with held-out same-camera times as negatives.
# shortcut: DECODE_S is wall-clock and checked between frames, so a loaded server examines less
# (reported as unresolved); a pixel budget would make it deterministic.
MAX_ROWS = 100_000  # candidate rows read per upload (about 11 camera-days)
# shortcut: the rows read are held in memory (about 0.5 KB each, 50 MB at MAX_ROWS); a word
# index in SQLite would let the server seed without reading every candidate row.
MAX_HITS = 4096  # recorded buckets per upload word; more hides rivals, so the search stops
MAX_SEEDS = 200_000  # distinct alignment votes accumulated
MAX_MAPPINGS = 8192  # alignments fitted, most voted first
MAX_WALKS = 150_000  # row comparisons per upload (fitting, refining, labelling)
MAX_PHASES = 400  # phases per bucket (one per frame up to 320 fps)
MAX_SPANS = 60  # recording events listed per junction
JOIN_US = 2_000  # buckets this close are contiguous (start times are whole milliseconds)
PERCEPTUAL = (
    "perceptual comparison: this says what recorded footage the file looks like, not where"
    " it came from; only an exact SHA-256 match with a valid seal proves origin"
)

BUCKET_US = round(hash_v2.BUCKET_S * 1_000_000)
_BITS = [1 << i for i in range(32)]
_SHIFTS = np.arange(32, dtype=np.uint64)


class NotVideo(ValueError):
    """The upload has no exact match and does not decode as video."""


class Candidate(NamedTuple):
    """A stored row as the matcher sees it; every field of the committed Merkle leaf."""

    camera: str  # 0x + 64 hex
    seq: int
    k2a: str
    source: str  # "chain" | "backup"
    start_ms: int
    duration_ms: int
    sha256: str
    event_flag: int


@dataclass(frozen=True)
class Batch:
    """An indexed (sealed) batch with all its rows, in seq order."""

    batch_no: int
    root: str
    pq_sig_hash: str
    sealed_at: int  # block timestamp, unix seconds
    rows: list[record.Row]


@dataclass(frozen=True)
class Evidence:
    camera: str
    row: record.Row | None  # the matched row (None only if it vanished since the match)
    chain_row: record.Row | None  # indexed row with this camera and seq
    batch: Batch | None
    pq_key_hash: str | None  # on-chain
    pq_public: bytes | None  # backed up by the edge
    batch_sig: bytes | None
    backup_row: record.Row | None
    row_sig: bytes | None


@dataclass(frozen=True)
class FileInfo:
    sha256: str
    frames: int | None  # None: not decoded (an exact hit)
    duration_s: float | None
    digest: str | None  # first SEGMENT_S of the normalised track; None when not decoded
    pts: list[float] = field(default_factory=list, repr=False)  # normalised, <= MAX_TRACK_S
    bits: list[int] = field(default_factory=list, repr=False)
    truncated: bool = False  # the file goes on past what was compared


@dataclass(frozen=True)
class Span:
    """A stretch of the upload, or a recording event at a place in it.

    upload_* are seconds from the upload's earliest frame, record_* seconds from the row's
    first frame; offset_s is the upload time of that first frame, offset_range_s the range of
    offsets that fit about as well.
    """

    type: str  # matched | partial | altered | foreign | unresolved | missing | gap | unindexed
    upload_from_s: float
    upload_to_s: float
    camera: str | None = None
    seq: int | None = None
    record_from_s: float | None = None
    record_to_s: float | None = None
    offset_s: float | None = None
    offset_range_s: tuple[float, float] | None = None
    distance: int | None = None  # bits over the compared buckets
    buckets: int | None = None
    cand: Candidate | None = None  # the stored row, when the store holds it


@dataclass(frozen=True)
class Decision:
    verdict: str  # exact | content_match | edited | ambiguous | inconclusive | no_match
    match: tuple[Candidate, int | None] | None  # main segment, Hamming distance
    alternatives: list[tuple[Candidate, int | None]]
    checked: int
    notes: list[str]
    spans: list[Span] = field(default_factory=list)  # an ordered partition of the upload
    recording: list[Span] = field(default_factory=list)  # missing / gap / unindexed events


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "0x" + h.hexdigest()


def inspect(path: str, sha: str | None = None, budget_s: float = DECODE_S) -> FileInfo:
    """The upload's normalised frame track and the v2 digest of its first segment's span.

    Decoding is bounded for untrusted uploads: MAX_FRAMES frames and sane timestamps (else it
    does not decode as video); it stops once the decoded span exceeds MAX_TRACK_S or after
    budget_s of wall-clock time, and the file is then marked truncated.
    """
    sha = sha or sha256_file(path)
    pts: list[float] = []
    bits: list[int] = []
    more, lo, hi = False, MAX_PTS_S, -MAX_PTS_S
    deadline = time.monotonic() + budget_s
    try:
        for t, gray in iter_frames(path):
            if not -MAX_PTS_S < t < MAX_PTS_S:
                raise VideoError(f"frame time {t} s is out of range")
            if len(pts) == MAX_FRAMES:
                raise VideoError(f"more than {MAX_FRAMES} frames in {MAX_TRACK_S} s")
            lo, hi = min(lo, t), max(hi, t)
            if pts and (hi - lo >= MAX_TRACK_S or time.monotonic() > deadline):
                more = True  # past the compared span, or out of time
                break
            pts.append(t)
            bits.append(hash_v2.frame_bits(gray, hash_v2.DEFAULT_VARIANT))
    except VideoError:
        pts, bits = [], []
    tr = _Track(pts, bits)
    if not tr.n:
        return FileInfo(sha, 0, 0.0, None)
    norm = [int(x) / 1e6 for x in tr.t]
    words, _ = hash_v2.buckets(norm, [int(b) for b in tr.b], norm[0])
    b = [int(x) for x in tr.b]
    return FileInfo(sha, tr.n, tr.s(tr.end), hash_v2.digest(words), norm, b, more or tr.cut)


def decide(
    file: FileInfo, exact: list[Candidate], candidates: Iterable[Candidate] | None
) -> Decision:
    """Exact sha256 hits win; otherwise `match` describes what the frame track looks like."""
    if exact:
        seen, hits = set(), []
        for c in exact:
            if (c.camera, c.seq) not in seen:
                seen.add((c.camera, c.seq))
                dist = None if file.digest is None else hash_v2.hamming(file.digest, c.k2a)
                hits.append((c, dist))
        notes = []
        if hits[0][1]:
            notes.append(
                f"identical bytes, but the recorded k2a differs by {hits[0][1]} bits from the"
                " recomputed one: the recorder used another hash variant or version"
            )
        c, dist = hits[0]
        d = c.duration_ms / 1000
        whole = Span("matched", 0.0, d, c.camera, c.seq, 0.0, d, 0.0, (0.0, 0.0), dist, None, c)
        return Decision("exact", hits[0], hits[1:], len(exact), notes, [whole])
    if file.digest is None:
        raise NotVideo("the file does not decode as video and matches no recorded bytes")
    return match(file.pts, file.bits, candidates or (), file.truncated)


# --- the matcher --------------------------------------------------------------------------


class _Track:
    """A normalised upload track, ready to be bucketed from any start time."""

    def __init__(self, pts: Sequence[float], bits: Sequence[int]):
        if len(pts) != len(bits):
            raise ValueError("pts and bits differ in length")
        raw = np.array(pts, dtype=float)
        ok = np.isfinite(raw) & (np.abs(raw) < MAX_PTS_S)  # direct callers too
        t = np.round(raw[ok] * 1_000_000).astype(np.int64)
        b = np.array([int(x) & 0xFFFFFFFF for x in bits], dtype=np.uint64)[ok]
        order = np.argsort(t, kind="stable")
        t, b = t[order], b[order]
        first = np.ones(len(t), dtype=bool)
        first[1:] = t[1:] != t[:-1]  # one frame per time: the first decoded
        t, b = t[first], b[first]
        cap = round(MAX_TRACK_S * 1_000_000)
        keep = t < t[0] + cap if len(t) else np.ones(0, dtype=bool)
        self.cut = not ok.all() or not keep.all()  # frames dropped: the file goes on
        last = int(t[-1]) if len(t) else 0
        t, b = t[keep], b[keep]
        step = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
        self.dense = 0 < step < BUCKET_US / MAX_PHASES  # over 320 fps: phases are coarser
        self.step = max(step, BUCKET_US / MAX_PHASES) if len(t) > 1 else 0.0
        self.t, self.b, self.n = t, b, len(t)
        self.start = int(t[0]) if len(t) else 0
        self.end = min(int(t[-1] + self.step), self.start + cap) if len(t) else 0
        self.full_end = max(self.end, min(int(last + self.step), self.start + 2 * cap))
        self.cut |= len(t) > 0 and int(t[-1] + self.step) > self.end
        ones = ((b[:, None] >> _SHIFTS) & np.uint64(1)).astype(np.int32)
        self.cum = np.zeros((len(b) + 1, 32), dtype=np.int32)
        np.cumsum(ones, axis=0, out=self.cum[1:])

    def words(self, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Words and frame counts of buckets [s, s + BUCKET_S), exactly as hash_v2.buckets."""
        lo = np.searchsorted(self.t, starts, "left")
        hi = np.searchsorted(self.t, starts + BUCKET_US, "left")
        n = hi - lo
        set_bits = (2 * (self.cum[hi] - self.cum[lo]) >= n[:, None]) & (n[:, None] > 0)
        return (set_bits.astype(np.uint64) << _SHIFTS).sum(1), n

    def s(self, us: float) -> float:
        """Upload time in seconds from the earliest frame."""
        return round((us - self.start) / 1_000_000, 3) + 0.0  # no -0.0


@dataclass
class _Work:
    """Counts the comparison work; any cap that could hide a seed or a rival is recorded."""

    walks: int = 0
    cut: set[str] = field(default_factory=set)

    def spend(self, n: int) -> bool:
        self.walks += n
        if self.walks > MAX_WALKS:
            self.cut.add("comparisons")
        return self.walks <= MAX_WALKS


class _Bucket(NamedTuple):
    row: Candidate
    k: int
    u0: int  # upload interval, µs
    u1: int
    dist: int
    rec: int  # recorded word
    up: int  # upload word


@dataclass
class _Run:
    """Contiguous matching buckets along one alignment."""

    cam: str
    c: int  # recorded time - upload time, µs
    buckets: list[_Bucket]
    shifts: tuple[int, int] = (0, 0)  # plausible shifts of the offset, µs
    refined: bool = True  # c came from a shift search (else +-half a bucket is plausible)
    lo: int = 0  # bounds in the partition
    hi: int = 0

    @property
    def n(self) -> int:
        return len(self.buckets)

    @property
    def dist(self) -> int:
        return sum(x.dist for x in self.buckets)

    @property
    def u0(self) -> int:
        return self.buckets[0].u0

    @property
    def u1(self) -> int:
        return self.buckets[-1].u1


def _usable(c: Candidate) -> int:
    """Recorded buckets that lie whole inside the segment."""
    return min(hash_v2.BUCKETS, c.duration_ms * 1000 // BUCKET_US)


def _fits(dist: Sequence[int], a: int, b: int, bits: int = MATCH_BITS) -> bool:
    n = b - a + 1
    return n >= MIN_BUCKETS and sum(dist[a : b + 1]) <= bits * n // hash_v2.BUCKETS


def _runs(dist: Sequence[int], bits: int = MATCH_BITS, base: int = 0) -> list[tuple[int, int]]:
    """(first, last) of each matching run in one row's contiguous bucket distances.

    The whole list if it fits (so a whole segment is judged as in v0). Otherwise it is split
    only where the content clearly differs: at a bucket over FAR_BITS (a neighbour of which
    may straddle the cut and is dropped if that makes the part fit), or before a stretch of
    MIN_BUCKETS or more averaging DIFF_BITS. Noise spread over a segment never splits it.
    """
    n = len(dist)
    if n >= MIN_BUCKETS and _fits(dist, 0, n - 1, bits):
        return [(base, base + n - 1)]
    out, x = [], 0
    while x < n:
        if dist[x] > FAR_BITS:
            x += 1
            continue
        y = x
        while y + 1 < n and dist[y + 1] <= FAR_BITS:
            y += 1
        lo, hi = int(x > 0), int(y < n - 1)
        tries = [(x, y), (x + lo, y), (x, y - hi), (x + lo, y - hi)] if lo or hi else []
        ok = [(p, q) for p, q in tries if _fits(dist, p, q, bits)]
        if ok:
            p, q = max(ok, key=lambda r: (r[1] - r[0], -sum(dist[r[0] : r[1] + 1])))
            out.append((base + p, base + q))
        else:
            out += _change(dist[x : y + 1], bits, base + x)
        x = y + 1
    return out


def _change(dist: Sequence[int], bits: int, base: int) -> list[tuple[int, int]]:
    """Runs of a failing stretch split before (or after) a clearly different stretch."""
    n, best = len(dist), []
    for i in range(MIN_BUCKETS, n - MIN_BUCKETS + 1):
        if _fits(dist, 0, i - 1, bits) and sum(dist[i:]) >= DIFF_BITS * (n - i):
            got = [(base, base + i - 1)] + _runs(dist[i:], bits, base + i)
        elif _fits(dist, i, n - 1, bits) and sum(dist[:i]) >= DIFF_BITS * i:
            got = _runs(dist[:i], bits, base) + [(base + i, base + n - 1)]
        else:
            continue
        if sum(q - p + 1 for p, q in got) > sum(q - p + 1 for p, q in best):
            best = got
    return best


class _Rows(NamedTuple):
    """One camera's rows, sorted by start, for lookups by time."""

    rows: list[Candidate]
    starts: list[int]  # ms
    longest: int  # ms, the longest duration

    def near(self, lo: int, hi: int) -> list[Candidate]:
        """Rows overlapping [lo, hi) µs."""
        i = bisect.bisect_left(self.starts, lo // 1000 - self.longest)
        j = bisect.bisect_left(self.starts, -(-hi // 1000))
        return [r for r in self.rows[i:j] if (r.start_ms + r.duration_ms) * 1000 > lo]


def _walk(tr: _Track, rows: _Rows, c: int, work: _Work, edge: float = 1.0) -> list[_Bucket]:
    """Every recorded bucket that lands inside the upload along alignment c, short by at most
    `edge` frames at its ends (one by default: an offset at the edge of its plausible range can
    put a bucket there; the shift search uses half, so it cannot gain buckets by squeezing)."""
    out = []
    near = rows.near(tr.start + c, tr.end + c)
    if not work.spend(len(near)):
        return out
    for row in near:
        tau = row.start_ms * 1000 - c
        starts = tau + BUCKET_US * np.arange(hash_v2.BUCKETS, dtype=np.int64)
        up, n = tr.words(starts)
        rec = hash_v2.words_of(row.k2a)
        for k in range(_usable(row)):
            s = int(starts[k])  # shown clipped to the upload
            if n[k] and s >= tr.start - edge * tr.step and s + BUCKET_US <= tr.end + edge * tr.step:
                u = int(up[k])
                out.append(_Bucket(row, k, s, s + BUCKET_US, (u ^ rec[k]).bit_count(), rec[k], u))
    return out


def _run_parts(buckets: list[_Bucket], bits: int = MATCH_BITS) -> list[list[_Bucket]]:
    """Matching runs judged row by row (v0's budget per segment), joined where they abut. A
    row too short for MIN_BUCKETS joins its neighbours if no bucket of it clearly differs."""
    out: list[list[_Bucket]] = []
    for row in dict.fromkeys(x.row for x in buckets):
        stretches: list[list[_Bucket]] = []  # a row's buckets with no frame gap between them
        for x in (x for x in buckets if x.row == row):
            if stretches and x.u0 - stretches[-1][-1].u1 <= JOIN_US:
                stretches[-1].append(x)
            else:
                stretches.append([x])
        for mine in stretches:
            short = _usable(row) < MIN_BUCKETS and all(x.dist <= DIFF_BITS for x in mine)
            for a, b in [(0, len(mine) - 1)] if short else _runs([x.dist for x in mine], bits):
                if out and abs(mine[a].u0 - out[-1][-1].u1) <= JOIN_US:
                    out[-1] += mine[a : b + 1]
                else:
                    out.append(mine[a : b + 1])
    return [r for r in out if len(r) >= MIN_BUCKETS]


def _changes(run: _Run) -> list[float]:
    """Per bucket, the recorded bit changes to and from its neighbours that the upload repeats
    (each change shared by the two buckets it lies between)."""
    pairs = zip(run.buckets, run.buckets[1:], strict=False)
    p = [0, *(((a.rec ^ b.rec) & (a.up ^ b.up)).bit_count() for a, b in pairs), 0]
    return [(x + y) / 2 for x, y in zip(p, p[1:], strict=False)]


def _conclusive(run: _Run) -> bool:
    """Whether a run carries temporal evidence, not just a similar picture (the one rule
    Stage 3 calibrates).

    It counts the recorded bit changes between consecutive buckets that the upload reproduces
    at the same place: at least EVIDENCE_BITS, and EVIDENCE_RATE per 8 buckets so that a long
    run of quiet footage cannot add up a little evidence everywhere. A static or slowly
    changing scene matches the same camera at other times within MATCH_BITS; only the changes
    pin the time. Calibration (2026-12-13, Shoplifting003 first 60 s as archive): 98 later
    10 s windows (CRF 23 and 28) reproduced at most 3; copies 16-21 per active segment, 71-95
    per minute; quiet segments 1-4, so their lone copies are inconclusive.
    """
    got = sum(_changes(run))
    return got >= EVIDENCE_BITS and got * hash_v2.BUCKETS >= EVIDENCE_RATE * run.n


def _seed(tr: _Track, rows: Iterable[Candidate], work: _Work) -> tuple[dict, list, int]:
    """(rows by camera, alignments most voted first, rows checked)."""
    if tr.dense:
        work.cut.add("frame phases")
    phases = math.ceil(BUCKET_US / tr.step)  # one per frame, at most MAX_PHASES
    grid = [round(i * BUCKET_US / phases) for i in range(phases)]
    spots: dict[int, list[int]] = {}  # upload word -> bucket starts
    for r in grid:
        first = tr.start + r
        m = max(0, (tr.end - first) // BUCKET_US)
        words, n = tr.words(first + BUCKET_US * np.arange(m, dtype=np.int64))
        for j in np.flatnonzero(n):
            spots.setdefault(int(words[j]), []).append(first + int(j) * BUCKET_US)
    seen: set = set()
    cams: dict[str, list[Candidate]] = {}
    hits: dict[int, list[tuple[Candidate, int]]] = {}
    checked = 0
    for c in rows:
        if checked == MAX_ROWS:
            work.cut.add("candidate rows")
            break
        checked += 1
        if (c.camera, c.seq) in seen:
            continue  # chain rows come first; the backup copy of a row adds nothing
        seen.add((c.camera, c.seq))
        cams.setdefault(c.camera, []).append(c)
        for b, w in enumerate(hash_v2.words_of(c.k2a)[: _usable(c)]):
            for v in (w, *(w ^ bit for bit in _BITS)):  # within one bit
                if v in spots:
                    h = hits.setdefault(v, [])
                    if len(h) < MAX_HITS:
                        h.append((c, b))
                    else:
                        work.cut.add("recorded buckets per word")
    # A vote counts less when its word recurs (a static or common picture locates little); a
    # common word lends an even sample of its positions. Ranking only: nothing is dropped
    # silently, and the order of the archive never matters.
    votes: Counter = Counter()
    exact: dict[tuple[str, int], int] = {}
    for v in sorted((v for v in hits if hits[v]), key=lambda v: (len(spots[v]) * len(hits[v]), v)):
        sp = spots[v]
        weight = min(1.0, len(grid) / len(sp)) * min(1.0, hash_v2.BUCKETS / len(hits[v]))
        sp = sp[:: -(-len(sp) // (2 * len(grid)))]
        for c, b in sorted(hits[v], key=lambda h: (h[0].camera, h[0].seq, h[1])):
            for s in sp:
                cc = c.start_ms * 1000 - s + b * BUCKET_US
                key = (c.camera, round(cc / tr.step))
                votes[key] += weight
                exact[key] = min(exact.get(key, cc), cc)
        if len(votes) > MAX_SEEDS:
            work.cut.add("alignment votes")
            break
    by_cam = {}
    for cam, rs in cams.items():
        rs.sort(key=lambda c: (c.start_ms, c.seq))
        by_cam[cam] = _Rows(rs, [c.start_ms for c in rs], max(c.duration_ms for c in rs))

    def smooth(k: tuple[str, int]) -> float:
        return votes[k] + votes.get((k[0], k[1] - 1), 0) + votes.get((k[0], k[1] + 1), 0)

    chosen, taken = [], set()
    for k in sorted(votes, key=lambda k: (-smooth(k), k)):
        if any((k[0], k[1] + d) in taken for d in range(-2, 3)):
            continue
        if len(chosen) == MAX_MAPPINGS:
            work.cut.add("alignments")
            break
        chosen.append((k[0], exact[k]))
        taken.add(k)
    return by_cam, chosen, checked


def _fit(
    tr: _Track, rows: _Rows, cam: str, c: int, work: _Work, refine: bool
) -> tuple[list[_Run], list[list[_Bucket]]]:
    """Runs along an alignment (c refined by a shift search if asked), and its runs within
    NEAR_BITS: the stretches it could explain, for the rival test."""
    walk = _walk(tr, rows, c, work, 0.5)
    if not _run_parts(walk, NEAR_BITS):
        return [], []
    parts = _run_parts(walk)
    shifts = (0, 0) if refine else (-BUCKET_US // 2, BUCKET_US // 2)
    if parts and refine:
        # Run ends may straddle a cut or run on into similar footage; fit on the cores.
        ref = {(x.row.seq, x.k) for p in parts for x in (p[2:-2] if len(p) > 4 else p[1:-1] or p)}
        r = round(BUCKET_US / 2 / tr.step)
        dists = []
        for dk in range(-r, r + 1):
            moved = _walk(tr, rows, c - round(dk * tr.step), work, 0.5)
            dists.append((dk, {(x.row.seq, x.k): x.dist for x in moved}, len(moved)))
        cols = [key for key in ref if all(key in d for _, d, _ in dists)]
        totals = [(sum(d[key] for key in cols), -n, abs(dk), dk) for dk, d, n in dists]
        best = min(totals)
        # Plausible offsets: within the noise of the best fit (a Poisson-like spread of the
        # bits that differ), so a flat score gives a wide range rather than a false seam.
        noise = max(1, math.isqrt(best[0] + 1))
        flat = [dk for t, _, _, dk in totals if t <= best[0] + noise]
        shifts = (round((min(flat) - best[3]) * tr.step), round((max(flat) - best[3]) * tr.step))
        c -= round(best[3] * tr.step)
        walk = _walk(tr, rows, c, work)
    runs = [_Run(cam, c, p, shifts, refined=refine) for p in _run_parts(walk)]
    return runs, _run_parts(walk, NEAR_BITS)


def _rival(tr: _Track, run: _Run, rivals: dict, work: _Work) -> tuple[Candidate, int] | None:
    """Another alignment (another camera, or recorded time at least a bucket away) whose run
    within NEAR_BITS covers half of this run's evidence (half its buckets if it has none) and
    is within AMBIGUOUS_BITS per 8 of this run on the same stretch: the whole overlap, its
    longest fitting prefix or suffix, or one row of it. Each rival is judged on its own, so
    adding a worse one, or the archive's order, never hides another."""
    ev = _changes(run) if _conclusive(run) else [1.0] * run.n
    total = sum(ev)

    def rate(xs: list[_Bucket]) -> float:
        return sum(x.dist for x in xs) * hash_v2.BUCKETS / len(xs)

    def beats(g: list[_Bucket]) -> bool:
        lo, hi = g[0].u0 - BUCKET_US // 2, g[-1].u1 + BUCKET_US // 2
        mine = [(x, e) for x, e in zip(run.buckets, ev, strict=True) if lo <= x.u0 and x.u1 <= hi]
        if not mine or 2 * sum(e for _, e in mine) < total:
            return False
        return rate(g) <= min(rate([x for x, _ in mine]) + AMBIGUOUS_BITS, NEAR_BITS)

    for (cam, c), near in rivals.items():
        if cam == run.cam and abs(c - run.c) < BUCKET_US:
            continue
        for alt in near:
            g = [x for x in alt if x.u1 > run.u0 and x.u0 < run.u1]
            if not g:
                continue
            rows = [[x for x in g if x.row == r] for r in dict.fromkeys(x.row for x in g)]
            ends = [g[:i] for i in range(1, len(g))] + [g[i:] for i in range(1, len(g))]
            if not work.spend(len(ends) // 8 + 1):
                return None
            for t in [g, *rows, *ends]:
                if len(t) >= MIN_BUCKETS and beats(t):
                    return t[0].row, sum(x.dist for x in t)
    return None


def _cover(tr: _Track, runs: list[_Run], work: _Work) -> list[_Run]:
    """Runs taken longest first (ties: the alignment already taken, then camera and offset);
    buckets overlapping a taken run by over half a bucket are dropped, the rest must still be
    a matching run. Returned in upload order with partition bounds that never overlap."""
    taken: list[_Run] = []
    rest = sorted(runs, key=lambda r: (-r.n, r.dist, not r.refined, r.cam, r.c))
    used, i = set(), 0
    while i < len(rest) and work.spend(1):
        group = [j for j in range(i, min(i + 64, len(rest))) if j not in used]
        group = [
            j for j in group if (rest[j].n, rest[j].dist) == (rest[group[0]].n, rest[group[0]].dist)
        ]
        aligned = {(t.cam, t.c) for t in taken}
        j = next((j for j in group if (rest[j].cam, rest[j].c) in aligned), group[0])
        used.add(j)
        while i in used:
            i += 1
        run = rest[j]
        free = [
            x
            for x in run.buckets
            if all(min(x.u1, t.u1) - max(x.u0, t.u0) <= BUCKET_US // 2 for t in taken)
        ]
        taken += [
            _Run(run.cam, run.c, p, run.shifts, refined=run.refined) for p in _run_parts(free)
        ]
    taken.sort(key=lambda r: r.u0)
    for r in taken:
        r.lo, r.hi = max(r.u0, tr.start), min(r.u1, tr.end)
    for a, b in zip(taken, taken[1:], strict=False):
        if b.lo < a.hi:  # an overlap of under half a bucket: split once, used everywhere
            a.hi = b.lo = (a.hi + b.lo) // 2
    return taken


def _content(tr: _Track, run: _Run) -> list[tuple[int, int, Span]]:
    """(from, to, span) per row of a run, clipped to the run's bounds and the row's duration."""
    out = []
    for row in dict.fromkeys(x.row for x in run.buckets):
        xs = [x for x in run.buckets if x.row == row]
        tau = row.start_ms * 1000 - run.c
        u0, u1 = max(xs[0].u0, tau, run.lo), min(xs[-1].u1, tau + row.duration_ms * 1000, run.hi)
        if u1 <= u0:
            continue
        # Matched only if the recorded interval shown covers the row's comparable extent: all
        # its whole buckets, from its first frame (a cut can leave a straddling bucket matching).
        # The slack is one frame at the best fit; the offset's own uncertainty is reported in
        # offset_range_s, not spent here (it could hide a cut of up to half a bucket).
        slack = tr.step + JOIN_US
        whole = (
            len(xs) == _usable(row)
            and u0 - tau <= slack
            and u1 - tau >= min(row.duration_ms * 1000, _usable(row) * BUCKET_US) - slack
        )
        kind = "matched" if whole else "partial"
        off = tr.s(tau)
        rng = (round(off + run.shifts[0] / 1e6, 3), round(off + run.shifts[1] / 1e6, 3))
        rec = round((u0 - tau) / 1e6, 3), round((u1 - tau) / 1e6, 3)
        span = Span(kind, tr.s(u0), tr.s(u1), run.cam, row.seq, *rec, off, rng, None, len(xs), row)
        out.append((u0, u1, replace(span, distance=sum(x.dist for x in xs))))
    return out


def _between(
    tr: _Track, cams: dict, a: _Run | None, b: _Run | None, lo: int, hi: int, holes, ok, work
) -> list[tuple[int, int, Span]]:
    """Labels for upload [lo, hi), which no anchor explains. Holes (runs that look like
    recorded footage without proof) are unresolved. Between two anchors on one alignment each
    row compared there is altered if it clearly differs, unresolved otherwise. Anything else is
    foreign if the search was complete and it spans MIN_BUCKETS + 1 buckets, else unresolved."""
    if hi <= lo:
        return []
    marks = [
        (max(f, lo), min(t, hi), Span("unresolved", 0, 0)) for f, t in holes if t > lo and f < hi
    ]
    same = a is not None and b is not None and a.cam == b.cam and abs(b.c - a.c) <= _tol(tr, a, b)
    if same:
        walk = [x for x in _walk(tr, cams[a.cam], a.c, work) if x.u0 >= lo and x.u1 <= hi]
        for row in dict.fromkeys(x.row for x in walk):
            xs = [x for x in walk if x.row == row]
            d = [x.dist for x in xs]
            if max(d) > FAR_BITS or (len(d) >= MIN_BUCKETS and sum(d) >= DIFF_BITS * len(d)):
                tau = row.start_ms * 1000 - a.c
                f, t = xs[0].u0, xs[-1].u1
                rec = round((f - tau) / 1e6, 3), round((t - tau) / 1e6, 3)
                span = Span(
                    "altered", 0, 0, a.cam, row.seq, *rec, tr.s(tau), None, sum(d), len(d), row
                )
                marks.append((f, t, span))
    out, pos = [], lo
    for f, t, span in sorted(marks, key=lambda m: m[0]):
        f = max(f, pos)
        if t <= f:
            continue
        if f > pos:
            out.append(_gap(tr, pos, f, ok and not same))
        out.append((f, t, replace(span, upload_from_s=tr.s(f), upload_to_s=tr.s(t))))
        pos = t
    if hi > pos:
        out.append(_gap(tr, pos, hi, ok and not same))
    return out


def _gap(tr: _Track, lo: int, hi: int, may_be_foreign: bool) -> tuple[int, int, Span]:
    big = may_be_foreign and hi - lo >= (MIN_BUCKETS + 1) * BUCKET_US
    return lo, hi, Span("foreign" if big else "unresolved", tr.s(lo), tr.s(hi))


def _tol(tr: _Track, a: _Run, b: _Run) -> float:
    """Offset change within the fits' own uncertainty: not a jump."""
    return 2 * tr.step + (a.shifts[1] - a.shifts[0] + b.shifts[1] - b.shifts[0]) / 2


def _recording(
    tr: _Track, rows: _Rows, a: _Run, b: _Run, tol: float
) -> tuple[list[Span], float, bool]:
    """Recording events where the upload skips recorded time between anchors a and b of one
    camera: missing (a known row's interval), gap (between consecutive seqs: nothing was
    recorded) or unindexed (a seq hole or time no known row covers: unknown). Returns
    (events, seconds of known rows missing, whether anything is unindexed)."""
    r0, r1 = a.hi + a.c, b.lo + b.c  # recorded times, µs
    at = tr.s(a.hi), tr.s(b.lo)
    out, missing, unknown = [], 0, False
    pos, prev = r0, a.buckets[-1].row
    for row in rows.near(r0, r1):
        s, e = row.start_ms * 1000, (row.start_ms + row.duration_ms) * 1000
        if s - pos > tol:  # time no row covers, before this one
            kind = "gap" if row.seq == prev.seq + 1 else "unindexed"
            unknown |= kind == "unindexed"
            out.append(Span(kind, *at, a.cam, row.seq))
        f, t = max(s, r0), min(e, r1)
        if t - f > tol and len(out) < MAX_SPANS:
            rec = round((f - s) / 1e6, 3), round((t - s) / 1e6, 3)
            out.append(Span("missing", *at, a.cam, row.seq, *rec, cand=row))
            missing += t - f
        pos, prev = max(pos, e), row
    if r1 - pos > tol:  # after the last known row: unknown unless b's row follows on
        follows = b.buckets[0].row.seq == prev.seq + 1
        unknown |= not follows
        out.append(Span("gap" if follows else "unindexed", *at, a.cam))
    return out, missing / 1e6, unknown


def _junction(tr: _Track, cams: dict, a: _Run, b: _Run) -> tuple[list[Span], list[str], str]:
    """(recording events, notes, outcome) between consecutive anchors; outcome is "edit",
    "open" (unresolved: a shift too small to tell an edit from a speed change, or unindexed
    time) or ""."""
    at = f"upload {tr.s(a.hi)}-{tr.s(b.lo)} s"
    if a.cam != b.cam:
        return [], [f"at {at} the upload switches to another camera"], "edit"
    net, tol = b.c - a.c, _tol(tr, a, b)  # recorded time the upload skips (or repeats)
    if abs(net) <= tol:
        return [], [], ""
    if abs(net) < BUCKET_US:
        note = f"at {at} the offset shifts {round(net / 1e6, 2)} s: an edit or a speed change"
        return [], [note + " too small to tell apart"], "open"
    if net < 0:
        g = b.lo - a.hi
        if g + net < -tol and g < BUCKET_US:
            return (
                [],
                [f"at {at} the upload jumps back {round(-net / 1e6, 1)} s and repeats"],
                "edit",
            )
        return [], [f"about {round(-net / 1e6, 1)} s at {at} is not in the recording here"], "edit"
    events, missing, unknown = _recording(tr, cams[a.cam], a, b, tol)
    # Bounds: the upload's own gap may show some of it, and both offsets are uncertain.
    doubt = (a.shifts[1] - a.shifts[0] + b.shifts[1] - b.shifts[0]) / 2e6
    least = max(0.0, missing - (b.lo - a.hi) / 1e6 - doubt)
    most = missing + doubt
    notes = []
    if least * 1e6 > 2 * tr.step:
        span = f"{round(least, 1)}" + (f" to {round(most, 1)}" if most - least >= 0.05 else "")
        notes.append(f"at {at} the upload skips {span} s of recorded footage")
    if any(e.type == "gap" for e in events):
        notes.append(f"at {at} the upload spans a recording gap (nothing recorded)")
    if unknown:
        notes.append(f"at {at} the upload skips time the store has no rows for (unindexed)")
    return events, notes, "edit" if least * 1e6 > 2 * tr.step else ("open" if unknown else "")


def match(
    pts: Sequence[float], bits: Sequence[int], rows: Iterable[Candidate], truncated: bool = False
) -> Decision:
    """Describe what recorded footage an upload's frame track (pts in seconds, per-frame bits)
    looks like, among candidate rows.

    Pure: rows may be any iterable of Candidates (chain rows before their backup copies); the
    result depends only on the arguments, not on their order. truncated: the file goes on past
    the track (the caller stopped decoding); that part is unresolved.
    """
    tr = _Track(pts, bits)
    cut = truncated or tr.cut
    notes = [f"only the first {tr.s(tr.end)} s of the upload were examined"] if cut else []
    verdict_none = "inconclusive" if cut else "no_match"  # unexamined footage could match
    need = MIN_BUCKETS * hash_v2.BUCKET_S
    if tr.end - tr.start < MIN_BUCKETS * BUCKET_US:
        return Decision(verdict_none, None, [], 0, notes + [f"under {need} s: nothing to compare"])
    work = _Work()
    cams, chosen, checked = _seed(tr, rows, work)
    if work.cut:  # it can only end inconclusive now: spend a tenth of the budget describing it
        work.walks = MAX_WALKS - MAX_WALKS // 10
    runs, rivals, refined = [], {}, {}
    for cam, c in chosen:
        # The shift search runs once per region; nearby seeds are walked as they are.
        fresh = all(abs(c - x) > BUCKET_US // 2 for x in refined.get(cam, ()))
        got, near = _fit(tr, cams[cam], cam, c, work, fresh)
        if got and fresh:
            refined.setdefault(cam, []).append(got[0].c)
        if near:
            rivals[(cam, got[0].c if got else c)] = near
        runs += got
    taken = _cover(tr, runs, work)
    if work.cut:
        notes.append(
            f"search incomplete ({', '.join(sorted(work.cut))}); narrow the camera or time"
        )
    if not taken:
        notes.append(
            f"no {need} s of the upload is within {MATCH_BITS} bits per 10 s of a recorded segment"
        )
        return Decision(verdict_none if not work.cut else "inconclusive", None, [], checked, notes)
    anchors, holes, ambiguous = [], [], []
    for run in taken:
        where = f"upload {tr.s(run.lo)}-{tr.s(run.hi)} s"
        rival = _rival(tr, run, rivals, work)
        if rival is not None:
            ambiguous.append(((run.buckets[0].row, run.dist), rival))
            notes.append(
                f"other recorded footage fits {where} about as well; narrow the camera or time"
            )
        elif not _conclusive(run):
            notes.append(
                f"{where} looks like segment {run.buckets[0].row.seq} but changes too little"
                " over time to tell it from other times of that camera"
            )
        else:
            anchors.append(run)
            continue
        holes.append((run.lo, run.hi))
    if not anchors and ambiguous:
        return Decision("ambiguous", None, list(ambiguous[0]), checked, notes)
    shown, ok = anchors or taken, not work.cut
    holes = holes if anchors else []
    parts, events, outcome = [], [], set()
    prev, pos = None, tr.start
    for run in shown:
        parts += _between(tr, cams, prev, run, pos, run.lo, holes, ok, work)
        if prev is not None:
            got, more, how = _junction(tr, cams, prev, run)
            events, notes = events + got, notes + more
            outcome.add(how)
        cursor = run.lo
        for f, t, span in _content(tr, run):
            if f > cursor:
                parts.append((cursor, f, Span("unresolved", tr.s(cursor), tr.s(f))))
            parts.append((max(f, cursor), t, replace(span, upload_from_s=tr.s(max(f, cursor)))))
            cursor = t
        if run.hi > cursor:
            parts.append((cursor, run.hi, Span("unresolved", tr.s(cursor), tr.s(run.hi))))
        prev, pos = run, run.hi
    parts += _between(tr, cams, prev, None, pos, tr.end, holes, ok, work)
    if tr.full_end > tr.end:  # the dropped part of the track; a caller's cut has no known length
        parts.append((tr.end, tr.full_end, Span("unresolved", tr.s(tr.end), tr.s(tr.full_end))))
    # Parts are cut in µs but reported in ms: one under half a ms would show as zero length.
    spans = [span for _, _, span in parts if span.upload_to_s > span.upload_from_s]
    main = max(shown, key=lambda r: (r.n, -r.dist, -r.u0))
    best = max(main.buckets, key=lambda x: sum(y.row == x.row for y in main.buckets)).row
    found = (best, sum(x.dist for x in main.buckets if x.row == best))
    edited = "edit" in outcome or any(s.type in ("altered", "foreign") for s in spans)
    # A cut-off upload is at most inconclusive, even with edit evidence in the examined part.
    if not anchors or work.cut or cut:
        return Decision("inconclusive", found, [], checked, notes, spans, events)
    if edited:
        return Decision("edited", found, [], checked, notes, spans, events)
    open_parts = [
        s for s in spans if s.type == "unresolved" and s.upload_to_s - s.upload_from_s >= 1.25
    ]
    if open_parts or "open" in outcome:
        notes.append("parts of the upload are not verified, so it is not a whole-file match")
        return Decision("inconclusive", found, [], checked, notes, spans, events)
    return Decision("content_match", found, [], checked, notes, spans, events)


def trust(ev: Evidence, dep: record.Deployment) -> tuple[str, str, list[str]]:
    """(trust, pq_signature, notes) for the matched row.

    trust: sealed (Merkle-proven under an indexed root, and the camera's ML-DSA
    batch signature verifies and hashes to the on-chain pqSigHash) | signed
    (row signed by the camera, seal not proven) | unknown.
    The submitter's ECDSA key alone never makes a row sealed: it is not
    quantum-safe, and it is not the camera.
    pq_signature: valid | missing | invalid - of the batch signature when that
    decides, else of the row signature.
    """
    row, cam = ev.row, bytes.fromhex(ev.camera[2:])
    if row is None:
        return "unknown", "missing", ["the matched row is no longer in the store"]
    public = ev.pq_public
    key_ok = (
        public is not None
        and ev.pq_key_hash is not None
        and "0x" + record.pq_key_hash(public).hex() == ev.pq_key_hash
    )
    notes = []
    if ev.chain_row == row and ev.batch is not None and _proven(cam, row, ev.batch):
        b = ev.batch
        if ev.batch_sig is None or not key_ok:
            notes.append(
                "anchored on-chain, but the camera's batch signature is not backed up,"
                " so the seal is not proven to come from the camera"
            )
        elif (
            record.verify_batch(public, ev.batch_sig, dep, cam, b.batch_no, _b(b.root))
            and "0x" + record.sig_hash(ev.batch_sig).hex() == b.pq_sig_hash
        ):
            return "sealed", "valid", []
        else:
            return "unknown", "invalid", [_TAMPER_SEAL]
    if ev.backup_row == row and ev.row_sig is not None:
        if not key_ok:
            return "unknown", "missing", notes + ["signed row, but the camera key is not backed up"]
        if record.verify_row(public, ev.row_sig, dep, cam, row):
            return "signed", "valid", notes or ["signed by the camera, not sealed on-chain yet"]
        return "unknown", "invalid", [_tamper("row")]
    return "unknown", "missing", notes or ["not proven by the chain index or a camera signature"]


_TAMPER_SEAL = (
    "TAMPER WARNING: the on-chain seal and the camera's batch signature disagree; either the"
    " seal was not made from this camera's batch, or the server's records were altered"
)


def _b(h: str) -> bytes:
    return bytes.fromhex(h[2:])


def _tamper(what: str) -> str:
    return (
        f"TAMPER WARNING: the stored {what} signature does not verify with the camera's"
        " registered key; the server's records may have been altered"
    )


def _proven(cam: bytes, row: record.Row, b: Batch) -> bool:
    """Rebuild this row's Merkle proof from the batch's indexed rows and check the root."""
    idx = next((i for i, r in enumerate(b.rows) if r.seq == row.seq), None)
    if idx is None:
        return False
    leaves = [record.leaf(cam, r) for r in b.rows]
    proof = record.merkle_proof(leaves, idx)
    return record.verify_segment(cam, row, proof, bytes.fromhex(b.root[2:]))


def _describe(c: Candidate, distance: int | None) -> dict:
    return {"camera": c.camera, "seq": c.seq, "source": c.source, "distance": distance}


def same_row(ev: Evidence | None, c: Candidate) -> bool:
    """The evidence is about the very row that was matched: every field of the committed leaf
    (the store may have replaced the row since, even with a valid seal of its own)."""
    r = None if ev is None else ev.row
    return (
        r is not None
        and ev.camera == c.camera
        and (r.seq, r.start_ms, r.duration_ms, r.event_flag, r.sha256, r.k2a)
        == (c.seq, c.start_ms, c.duration_ms, c.event_flag, c.sha256, c.k2a)
    )


_RANK = {"unknown": 0, "signed": 1, "sealed": 2}
_SPAN_KEYS = (
    "type upload_from_s upload_to_s camera seq record_from_s record_to_s offset_s offset_range_s"
    " distance buckets"
).split()


def report(
    file: FileInfo, d: Decision, evidence: dict[Candidate, Evidence], dep: record.Deployment
) -> dict:
    """The verification result as JSON-ready data. evidence: the store's record of each row
    named; a record that is not the matched row (it changed) gets no trust.

    basis: "sha256" for an exact hit (the only proof of origin), else "perceptual": the spans
    say what recorded footage the file looks like, and their trust (and the top-level trust of
    content_match / edited) describes that reference row, not the file.
    """
    exact = d.verdict == "exact"
    out = {
        "verdict": d.verdict,
        "basis": "sha256" if exact else "perceptual",
        "file": {"sha256": file.sha256, "frames": file.frames, "duration_s": file.duration_s},
        "match": None,
        "alternatives": [_describe(c, dist) for c, dist in d.alternatives],
        "trust": "unknown",
        "pq_signature": None,
        "candidates_checked": d.checked,
        "notes": ([] if exact else [PERCEPTUAL]) + list(d.notes),
    }
    if d.match is None:
        return out
    trusts: dict[Candidate, tuple[str, str | None, list[str]]] = {}

    def label(s: Span) -> dict:
        if s.cand is not None and s.cand not in trusts:
            ev = evidence.get(s.cand)
            changed = f"segment {s.seq} changed in the store during verification; no trust shown"
            trusts[s.cand] = (
                trust(ev, dep) if same_row(ev, s.cand) else ("unknown", None, [changed])
            )
        t = trusts.get(s.cand, ("unknown", None, []))
        source = s.cand.source if s.cand else None
        return {k: getattr(s, k) for k in _SPAN_KEYS} | {
            "source": source,
            "trust": t[0],
            "pq_signature": t[1],
        }

    spans = [label(s) for s in d.spans]
    recording = [label(s) for s in d.recording]
    shared = [(s, trusts[s.cand]) for s in d.spans if s.type in ("matched", "partial") and s.cand]
    weakest: list[str] = []
    if shared and d.verdict in ("exact", "content_match", "edited"):
        _, t = min(shared, key=lambda st: (_RANK[st[1][0]], st[1][1] != "invalid"))
        out["trust"], out["pq_signature"], weakest = t
        out["notes"] += weakest
    out["notes"] += sorted(
        {
            n
            for _, _, ns in trusts.values()
            for n in ns
            if (n.startswith("TAMPER") or "changed in the store" in n) and n not in weakest
        }
    )
    c, dist = d.match
    m = _describe(c, dist)
    ev = evidence.get(c)
    if same_row(ev, c):
        r = ev.row
        m |= {
            "start_ms": r.start_ms,
            "duration_ms": r.duration_ms,
            "end_ms": r.end_ms,
            "event_flag": r.event_flag,
            "sha256": r.sha256,
            "k2a": r.k2a,
        }
        if trusts[c][0] == "sealed":
            m |= {
                "batch_no": ev.batch.batch_no,
                "sealed_at": ev.batch.sealed_at,
                "seal_delay_s": round(ev.batch.sealed_at - r.end_ms / 1000, 3),
            }
    out["match"] = m | {"spans": spans, "recording": recording}
    return out

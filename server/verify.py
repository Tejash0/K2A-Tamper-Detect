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
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field, replace
from itertools import accumulate
from typing import NamedTuple

import numpy as np

from k2a import hash_v2, hash_v3, note, record
from k2a.video import VideoError, iter_frames

# Registered for K2A v3 norm.128.nb.plus (experiments/roc_v3_dev_registration.json, t = 2):
# zero unrelated matches and FAR <= 0.1 % on dev and on 180 held-out clips; TPR 85-90 % for
# benign re-encodes (experiments/roc_v3_heldout.md).
MATCH_BITS = 2
AMBIGUOUS_BITS = 2  # a rival this close to the best match makes the answer ambiguous
NEAR_BITS = MATCH_BITS + AMBIGUOUS_BITS  # rivals are kept up to here (the v0 margin)
# Where a run may split: the margins keep their values from MATCH_BITS 12 (at 2 they would be 1
# and 0, and one bit of re-encode noise would split a segment).
FAR_BITS = 6  # one bucket this far off splits a run: the content changes there
DIFF_BITS = 3  # so does a stretch of MIN_BUCKETS or more averaging this per bucket
# Labelling a stretch altered or foreign says it was edited, so it needs clear evidence: well
# beyond every benign copy on the dev clips (results_v3_dev.csv, CRF 23, CRF 28 and half size
# of 2,466 segments, 19,728 buckets: no bucket over 9 bits, no 2 or more averaging over 5.5),
# with room for unseen footage and alignment error. Unrelated footage: half its buckets are 15
# or more bits off.
CHANGED_BITS = 12  # one bucket over this differs from the recording ...
CHANGED_RATE = 8  # ... and so do MIN_BUCKETS or more, each over DIFF_BITS, averaging this
MIN_BUCKETS = 2  # 2.5 s: the shortest stretch that can match on its own
OFFSET_STEP_US = 50_000  # plausible offsets are tried this far apart (4 % of a bucket)
PICK_US = 100_000  # how far an offset may move from the best core fit to explain more buckets
REFITS = 6  # at most this many shift searches per alignment, each from the last one's offset
EVIDENCE_BITS = 8  # recorded bit changes a run must reproduce ...
EVIDENCE_RATE = 4  # ... and per 8 buckets of it; see _conclusive
MAX_TRACK_S = 600.0  # the upload is compared up to 10 minutes from its earliest frame
MAX_FRAMES = 300 * 600  # 300 fps over MAX_TRACK_S; more is not camera footage
MAX_PTS_S = 2.0**32  # about 136 years; larger frame times are crafted, not recorded
DECODE_S = 60.0  # wall-clock decode budget per upload; the rest is reported unresolved
# shortcut: EVIDENCE_BITS and EVIDENCE_RATE were set on one clip with K2A v2 d and re-checked at v3
# on the 60 dev clips only (see _conclusive); no held-out same-camera check yet.
# shortcut: DECODE_S is wall-clock and checked between frames, so a loaded server examines less
# (reported as unresolved); a pixel budget would make it deterministic.
MAX_ROWS = 100_000  # different candidate rows per upload (about 11 camera-days)
# shortcut: a candidate does not carry its batch's hash tag (sw_version), so rows of another hash
# (v2d before K2A v3) would be compared as v3 and miss; the edge refuses a mixed logbook. Join the
# tag in store.candidates if an archive ever holds both.
# shortcut: the rows read are held in memory (about 0.5 KB each, 50 MB at MAX_ROWS); a word
# index in SQLite would let the server seed without reading every candidate row.
MAX_HITS = 4096  # recorded buckets per upload word; more hides rivals, so the search stops
MAX_SEEDS = 200_000  # distinct alignment votes accumulated
MAX_MAPPINGS = 8192  # alignments fitted, most voted first
MAX_WALKS = 150_000  # row comparisons per upload (fitting, refining, labelling)
MAX_PHASES = 400  # phases per bucket (one per frame up to 320 fps)
MAX_SPANS = 60  # recording events listed per junction
MAX_TIMES = 20  # possible times listed for an upload that cannot be placed
# The brightness note (k2a/note.py) is asked only where the hash fits but cannot choose. Set on
# the 60 development clips (2026-12-20): true copies are at most 0.41 gray levels off at CRF 23
# and 28 and half size (10 s pieces 0.60); 495 such pieces, 0 placed wrongly. It names a likely
# time, never a match: of 1650 random cuts (2026-12-21) 12 still fitted one moment.
NOTE_CLOSE = 0.6  # gray levels the best moment may differ
NOTE_GAP = 0.2  # every moment over a bucket away must be this much further off ...
NOTE_RATIO = 2.0  # ... and this many times as far
NOTE_MOVES = 0.4  # gray levels the upload itself must change: a frozen picture has no time
NOTE_STEP_US = 100_000  # moments are tried this far apart
NOTE_PART_US = 3_750_000  # pieces of a stretch that must each agree on its moment
MAX_LOOKS = 10_000_000  # note buckets compared per upload (about 4 s of work)
JOIN_US = 2_000  # buckets this close are contiguous (start times are whole milliseconds)
PERCEPTUAL = (
    "perceptual comparison: this says what recorded footage the file looks like, not where"
    " it came from; only an exact SHA-256 match with a valid seal proves origin"
)

BUCKET_US = round(hash_v2.BUCKET_S * 1_000_000)
# shortcut: inspect gives frame_bits no reference frame; a motion variant needs reference_index.
assert hash_v3.DEFAULT_VARIANT not in hash_v3.MOTION
_BITS = [1 << i for i in range(32)]
_SHIFTS = np.arange(32, dtype=np.uint64)


class NotVideo(ValueError):
    """The upload has no exact match and does not decode as video."""


class Candidate(NamedTuple):
    """A stored row as the matcher sees it: every field of the committed Merkle leaf, and the
    note its camera signed with it."""

    camera: str  # 0x + 64 hex
    seq: int
    k2a: str
    source: str  # "chain" | "backup"
    start_ms: int
    duration_ms: int
    sha256: str
    event_flag: int
    note: bytes | None = None  # the brightness note, where the store holds one


@dataclass(frozen=True)
class Batch:
    """An indexed (sealed) batch with all its rows, in seq order."""

    batch_no: int
    root: str
    pq_sig_hash: str
    sealed_at: int  # block timestamp, unix seconds
    rows: list[record.Row]
    notes: list[bytes | None]  # of those rows, as backed up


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
    note: bytes | None  # the brightness note backed up with that very row


@dataclass(frozen=True)
class FileInfo:
    sha256: str
    frames: int | None  # None: not decoded (an exact hit)
    duration_s: float | None
    digest: str | None  # first SEGMENT_S of the normalised track; None when not decoded
    pts: list[float] = field(default_factory=list, repr=False)  # normalised, <= MAX_TRACK_S
    bits: list[int] = field(default_factory=list, repr=False)
    truncated: bool = False  # the file goes on past what was compared
    levels: np.ndarray | None = field(default=None, repr=False, compare=False)  # per frame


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
class Place:
    """Recorded footage of one camera, without a break, that an upload stretch looks like which
    cannot be placed (it could be anywhere in it) or only by its brightness (it is likely it)."""

    upload_from_s: float
    upload_to_s: float
    camera: str
    from_seq: int
    to_seq: int
    from_ms: int
    to_ms: int


@dataclass(frozen=True)
class Decision:
    verdict: str  # exact | content_match | edited | ambiguous | inconclusive | no_match
    match: tuple[Candidate, int | None] | None  # main segment, Hamming distance
    alternatives: list[tuple[Candidate, int | None]]
    checked: int
    notes: list[str]
    spans: list[Span] = field(default_factory=list)  # an ordered partition of the upload
    recording: list[Span] = field(default_factory=list)  # missing / gap / unindexed events
    places: list[Place] = field(
        default_factory=list
    )  # not placed, or by brightness only: where it could be
    more_places: bool = False  # the list is not complete


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "0x" + h.hexdigest()


def inspect(path: str, sha: str | None = None, budget_s: float = DECODE_S) -> FileInfo:
    """The upload's normalised frame track (K2A v3 per-frame bits, the system variant) and the
    digest of its first segment's span.

    Decoding is bounded for untrusted uploads: MAX_FRAMES frames and sane timestamps (else it
    does not decode as video); it stops once the decoded span exceeds MAX_TRACK_S or after
    budget_s of wall-clock time, and the file is then marked truncated.
    """
    sha = sha or sha256_file(path)
    pts: list[float] = []
    bits: list[int] = []
    levels: list[np.ndarray] = []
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
            bits.append(hash_v3.frame_bits(gray, None, hash_v3.DEFAULT_VARIANT))
            levels.append(note.levels(gray))
    except VideoError:
        pts, bits, levels = [], [], []
    tr = _Track(pts, bits, np.array(levels) if levels else None)
    if not tr.n:
        return FileInfo(sha, 0, 0.0, None)
    norm = [int(x) / 1e6 for x in tr.t]
    words, _ = hash_v2.buckets(norm, [int(b) for b in tr.b], norm[0])
    b = [int(x) for x in tr.b]
    return FileInfo(sha, tr.n, tr.s(tr.end), hash_v2.digest(words), norm, b, more or tr.cut, tr.lv)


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
                f" recomputed K2A v3 {hash_v3.DEFAULT_VARIANT} one: the recorder used another"
                " hash variant or version"
            )
        c, dist = hits[0]
        d = c.duration_ms / 1000
        whole = Span("matched", 0.0, d, c.camera, c.seq, 0.0, d, 0.0, (0.0, 0.0), dist, None, c)
        return Decision("exact", hits[0], hits[1:], len(exact), notes, [whole])
    if file.digest is None:
        raise NotVideo("the file does not decode as video and matches no recorded bytes")
    return match(file.pts, file.bits, candidates or (), file.truncated, file.levels)


# --- the matcher --------------------------------------------------------------------------


class _Track:
    """A normalised upload track, ready to be bucketed from any start time."""

    def __init__(self, pts: Sequence[float], bits: Sequence[int], levels: np.ndarray | None = None):
        if len(pts) != len(bits) or (levels is not None and len(levels) != len(pts)):
            raise ValueError("pts, bits and levels differ in length")
        raw = np.array(pts, dtype=float)
        ok = np.isfinite(raw) & (np.abs(raw) < MAX_PTS_S)  # direct callers too
        t = np.round(raw[ok] * 1_000_000).astype(np.int64)
        b = np.array([int(x) & 0xFFFFFFFF for x in bits], dtype=np.uint64)[ok]
        order = np.argsort(t, kind="stable")
        t, b = t[order], b[order]
        lv = None if levels is None else np.asarray(levels)[ok][order]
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
        self.lv = None if lv is None else lv[first][keep]
        if self.lv is not None:
            self.sums = np.zeros((self.n + 1, note.AREAS))
            np.cumsum(self.lv, axis=0, out=self.sums[1:])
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

    def means(self, starts: np.ndarray) -> np.ndarray:
        """Mean levels of buckets [s, s + BUCKET_S) (any shape of starts; nan where no frame)."""
        lo = np.searchsorted(self.t, starts, "left")
        hi = np.searchsorted(self.t, starts + BUCKET_US, "left")
        with np.errstate(invalid="ignore"):
            return (self.sums[hi] - self.sums[lo]) / (hi - lo)[..., None]

    def s(self, us: float) -> float:
        """Upload time in seconds from the earliest frame."""
        return round((us - self.start) / 1_000_000, 3) + 0.0  # no -0.0


@dataclass
class _Work:
    """Counts the comparison work; any cap that could hide a seed or a rival is recorded."""

    walks: int = 0
    looks: int = 0  # note buckets compared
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
    noted: bool = False  # placed by its brightness note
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


def _weight(run: _Run) -> tuple[int, int, int]:
    """Orders runs by how much they say: the longest, then the closest, then the earliest."""
    return run.n, -run.dist, -run.u0


def _usable(c: Candidate) -> int:
    """Recorded buckets that lie whole inside the segment."""
    return min(hash_v2.BUCKETS, c.duration_ms * 1000 // BUCKET_US)


def _fits(dist: Sequence[int], a: int, b: int, bits: int = MATCH_BITS) -> bool:
    n = b - a + 1
    return n >= MIN_BUCKETS and sum(dist[a : b + 1]) <= bits * n // hash_v2.BUCKETS


def _runs(dist: Sequence[int], bits: int = MATCH_BITS, base: int = 0) -> list[tuple[int, int]]:
    """(first, last) of each matching run in one row's contiguous bucket distances.

    The whole list if it fits (so a whole segment is judged as in v0). Otherwise it is split
    only where the content changes: at a bucket over FAR_BITS (a neighbour of which may
    straddle the cut and is dropped if that makes the part fit), or before a stretch of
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


def _walk(
    tr: _Track,
    rows: _Rows,
    c: int,
    work: _Work,
    edge: float = 1.0,
    room: tuple[int, int] = (0, 0),
    span: tuple[int, int] | None = None,
) -> list[_Bucket]:
    """Every recorded bucket that lands inside the upload along alignment c, short by at most
    `edge` frames at its ends (one by default: an offset at the edge of its plausible range can
    put a bucket there; the shift search uses half, so it cannot gain buckets by squeezing),
    plus `room` µs at the start and the end. span: only rows reaching that upload interval."""
    out = []
    lo, hi = span or (tr.start, tr.end)
    near = rows.near(lo + c, hi + c)
    if not work.spend(len(near)):
        return out
    first, last = tr.start - edge * tr.step - room[0], tr.end + edge * tr.step + room[1]
    for row in near:
        tau = row.start_ms * 1000 - c
        starts = tau + BUCKET_US * np.arange(hash_v2.BUCKETS, dtype=np.int64)
        up, n = tr.words(starts)
        rec = hash_v2.words_of(row.k2a)
        for k in range(_usable(row)):
            s = int(starts[k])  # shown clipped to the upload
            if n[k] and s >= first and s + BUCKET_US <= last:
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
    pin the time. Set with K2A v2 d (2026-12-13, Shoplifting003 first 60 s as archive): 98
    later 10 s windows (CRF 23 and 28) reproduced at most 3; copies 16-21 per active segment,
    71-95 per minute; quiet segments 1-4, so their lone copies are inconclusive. Re-checked at
    v3 norm.128.nb.plus (2026-12-14, the 60 dev clips): the 90 runs taken on 137 same-camera
    uploads reproduced at most 3; of 150 runs on benign copies (CRF 23, CRF 28, half size,
    both ends trimmed, 33 clips) 90 pass. EVIDENCE_BITS 8 keeps 5 bits of margin over the
    same-camera runs; the price is 8 benign runs with 4 to 7 changes left inconclusive.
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
        if (c.camera, c.seq) in seen:
            continue  # chain rows come first; the backup copy of a row adds nothing
        if checked == MAX_ROWS:
            work.cut.add("candidate rows")
            break
        checked += 1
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
        # Seed at the most voted of the smoothed bins: on footage that changes every frame only
        # the exact alignment fits, and a neighbour bin's seed is a frame off.
        top = max((j for j in ((k[0], k[1] + d) for d in (0, -1, 1)) if j in votes), key=votes.get)
        chosen.append((k[0], exact[top]))
        taken.add(k)
    return by_cam, chosen, checked


def _frame_offsets(tr: _Track, rows: _Rows, c: int) -> list[int]:
    """Alignments within two frames of c that put the first frame of the earliest row it
    reaches on an upload frame, nearest first (on a frame grid of the upload's median step)."""
    near = rows.near(tr.start + c, tr.end + c)
    if not near or not tr.step:
        return []
    start = near[0].start_ms * 1000 - tr.start
    m0 = (start - c) / tr.step  # the row's first frame, in upload frames
    ms = sorted(range(math.floor(m0) - 1, math.ceil(m0) + 2), key=lambda m: abs(m - m0))
    return [x for x in (start - round(m * tr.step) for m in ms) if x != c]


def _fit(
    tr: _Track, rows: _Rows, cam: str, c: int, work: _Work, refine: bool, done: Sequence[int] = ()
) -> tuple[list[_Run], list[list[_Bucket]]]:
    """Runs along an alignment (c refined by a shift search if asked, stopping where it reaches
    an alignment in `done`, already refined), and its runs within NEAR_BITS: the stretches it
    could explain, for the rival test."""
    walk = _walk(tr, rows, c, work, 0.5)
    parts = _run_parts(walk, NEAR_BITS)
    # Bucket majorities can be a frame wide; then only an offset that puts the recorded frames
    # on the upload's fits, and a seed a frame or two off finds nothing.
    for alt in [] if parts else _frame_offsets(tr, rows, c):
        if "comparisons" in work.cut:
            break
        walk = _walk(tr, rows, alt, work, 0.5)
        parts = _run_parts(walk, NEAR_BITS)
        if parts:
            c = alt
            break
    if not parts:
        return [], []
    shifts = (0, 0) if refine else (-BUCKET_US // 2, BUCKET_US // 2)
    # A seed can sit up to half a bucket off, where at MATCH_BITS only slivers of the true run
    # fit and a fit on them is flat: fit on the stretches within NEAR_BITS, and again from the
    # refined offset while its stretches grow. Only a seed where something matches is refined
    # (a quiet scene is near most of its recording).
    for _ in range(REFITS if refine and _run_parts(walk) else 0):
        # Run ends may straddle a cut or run on into similar footage; fit on the cores.
        ref = {(x.row.seq, x.k) for p in parts for x in (p[2:-2] if len(p) > 4 else p[1:-1] or p)}
        r = round(BUCKET_US / 2 / tr.step)
        dists, walks = [], {}
        for dk in range(-r, r + 1):
            walks[dk] = _walk(tr, rows, c - round(dk * tr.step), work, 0.5)
            dists.append((dk, {(x.row.seq, x.k): x.dist for x in walks[dk]}, len(walks[dk])))
            if "comparisons" in work.cut:
                break
        if "comparisons" in work.cut:
            break  # out of budget: keep the offset found so far
        cols = [key for key in ref if all(key in d for _, d, _ in dists)]
        totals = [(sum(d[key] for key in cols), -n, abs(dk), dk) for dk, d, n in dists]
        best = min(totals)
        # Plausible offsets: within the noise of the best fit (a Poisson-like spread of the
        # bits that differ), so a flat score gives a wide range rather than a false seam.
        noise = max(1, math.isqrt(best[0] + 1))
        flat = [x for x in totals if x[0] <= best[0] + noise]
        # The best core fit leads. Within PICK_US of it and within the noise, the offset whose
        # runs explain more buckets is as good a fit (at MATCH_BITS a frame can drop an end
        # bucket); further off, that would be a compromise across a cut or a trim.
        close = [x for x in flat if abs(x[3] - best[3]) * tr.step <= PICK_US]
        explained = {x[3]: [y for p in _run_parts(walks[x[3]]) for y in p] for x in close}
        dk = min(
            close, key=lambda x: (-len(explained[x[3]]), sum(y.dist for y in explained[x[3]]), x)
        )[3]
        lo, hi = min(x[3] for x in flat), max(x[3] for x in flat)
        shifts = (round((lo - dk) * tr.step), round((hi - dk) * tr.step))
        c -= round(dk * tr.step)
        if any(abs(c - x) <= BUCKET_US // 2 for x in done):
            break  # that region is fitted already
        grown = _run_parts(walks[dk], NEAR_BITS) if dk else []  # the walk at the new offset
        if sum(map(len, grown)) <= sum(map(len, parts)):
            break  # converged, or the stretches did not grow (a flat fit on a quiet scene)
        parts = grown
    if refine:
        # A bucket inside the upload at any plausible offset is compared.
        walk = _walk(tr, rows, c, work, room=(shifts[1], -shifts[0]))
    runs = [_Run(cam, c, p, shifts, refined=refine) for p in _run_parts(walk)]
    return runs, _run_parts(walk, NEAR_BITS)


def _rivals(run: _Run, rivals: dict, work: _Work) -> Iterator[list[_Bucket]]:
    """Every other alignment (another camera, or recorded time at least a bucket away) whose run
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
                return
            t = next((t for t in [g, *rows, *ends] if len(t) >= MIN_BUCKETS and beats(t)), None)
            if t:
                yield t


def _recorded(cams: dict, cam: str, c: int, run: _Run) -> tuple[str, int, int, int, int]:
    """(camera, from, to, first seq, last seq): the recorded time run covers at alignment c."""
    near = cams[cam].near(run.lo + c, run.hi + c)
    f = max(run.lo + c, near[0].start_ms * 1000)
    e = min(run.hi + c, max(r.start_ms + r.duration_ms for r in near) * 1000)
    return cam, f, e, near[0].seq, near[-1].seq


def _places(
    tr: _Track, cams: dict, notes: dict, run: _Run, rivals: dict, fits: list, work: _Work
) -> list[Place]:
    """Where a run that cannot be placed could lie: the recorded time its notes allow, else what
    it and its rivals cover; merged per camera where less than a bucket apart."""
    at: list[tuple[str, int, int, int, int]] = []
    got = _moments(tr, cams, notes, fits, run.lo, run.hi, work) if notes else None
    for cam, c in got[0] if got else ():
        at.append(_recorded(cams, cam, c, run))
    for t in [] if got else [run.buckets, *_rivals(run, rivals, work)]:
        a, b = t[0], t[-1]
        f = a.row.start_ms * 1000 + a.k * BUCKET_US
        e = b.row.start_ms * 1000 + (b.k + 1) * BUCKET_US
        at.append((a.row.camera, f, e, a.row.seq, b.row.seq))
    out: list[list] = []
    for cam, f, e, p, q in sorted(at):
        if out and out[-1][0] == cam and f - out[-1][2] < BUCKET_US:
            out[-1][2:] = [max(out[-1][2], e), min(out[-1][3], p), max(out[-1][4], q)]
        else:
            out.append([cam, f, e, p, q])
    return [_place(tr, run, *x) for x in out]


def _place(tr: _Track, run: _Run, cam: str, f: int, e: int, p: int, q: int) -> Place:
    return Place(tr.s(run.lo), tr.s(run.hi), cam, p, q, f // 1000, -(-e // 1000))


class _Notes:
    """The notes of one camera's rows as one list of recorded buckets in time order."""

    def __init__(self, rows: _Rows):
        starts, lv = [], []
        for r in rows.rows:
            if r.note is not None:
                n = _usable(r)
                starts += [r.start_ms * 1000 + k * BUCKET_US for k in range(n)]
                lv.append(note.unpack(r.note)[:n])
        self.starts = np.array(starts, dtype=np.int64)
        self.lv = np.concatenate(lv) if lv else np.zeros((0, note.AREAS))
        self.lv[~self.lv.any(1)] = np.nan  # an empty bucket

    def off(self, tr: _Track, lo: int, hi: int, cs: np.ndarray) -> np.ndarray:
        """Mean gray-level difference between upload [lo, hi) and the recording at each alignment,
        an even shift of brightness aside; nan where the recording does not cover it."""
        out = np.full(len(cs), np.nan)
        slack = round(tr.step)
        i = np.searchsorted(self.starts, cs + lo - slack)
        n = np.searchsorted(self.starts, cs + hi + slack - BUCKET_US, "right") - i
        need = max(MIN_BUCKETS, (hi - lo - 1_000_000) // BUCKET_US - 2)
        for k in np.unique(n[n >= need]):
            at = np.flatnonzero(n == k)
            for part in np.array_split(at, len(at) // 512 + 1):  # bounded memory
                ix = i[part, None] + np.arange(k)
                d = tr.means(self.starts[ix] - cs[part, None]) - self.lv[ix]
                d = d.reshape(len(part), -1)
                off = np.abs(d - np.median(d, axis=1, keepdims=True)).mean(1)
                for j in np.flatnonzero(np.isnan(off)):  # a pause in the video: the other buckets
                    x = d[j][~np.isnan(d[j])]
                    if len(x) >= need * note.AREAS:
                        off[j] = np.abs(x - np.median(x)).mean()
                out[part] = off
        return out


def _moments(
    tr: _Track,
    cams: dict,
    notes: dict[str, _Notes],
    fits: list[tuple[str, int, int, int]],
    lo: int,
    hi: int,
    work: _Work,
) -> tuple[list[tuple[str, int]], bool] | None:
    """The alignments (camera, c) at which upload [lo, hi) fits the recorded notes about as well
    as at the best one, best first, and whether they are one moment. fits: where the hash fits
    (camera, c, upload from, to); the time around them is tried too, so a moment is never picked
    because the hash ends beside it. None: the notes cannot say (none stored, too far off, no
    change in it)."""
    m = tr.means(np.arange(lo, hi - BUCKET_US + 1, BUCKET_US))
    m = m[~np.isnan(m).any(1)]
    if len(m) < MIN_BUCKETS or not np.abs(m - np.median(m, axis=0)).mean() >= NOTE_MOVES:
        return None
    got: list[tuple[float, str, int]] = []
    pad = range(-2 * BUCKET_US, 2 * BUCKET_US + 1, NOTE_STEP_US)
    found = {(k, c) for k, c, u0, u1 in fits if min(u1, hi) - max(u0, lo) > BUCKET_US}
    for cam in sorted({cam for cam, *_ in fits}):
        steps = {(c + d) // NOTE_STEP_US for k, c in found if k == cam for d in pad}
        work.looks += len(steps) * len(m)
        if work.looks > MAX_LOOKS:
            return None
        cs = np.array(sorted(steps), dtype=np.int64) * NOTE_STEP_US
        if any(
            r.note is None
            for f, t in _joined([(lo + int(c), hi + int(c)) for c in cs])
            for r in cams[cam].near(f, t)
        ):
            return None  # a moment without a note cannot be ruled out
        off = notes[cam].off(tr, lo, hi, cs)
        got += [(float(x), cam, int(c)) for x, c in zip(off, cs, strict=True) if x == x]
    if not got:
        return None
    best = min(got)
    if best[0] > NOTE_CLOSE:
        return None
    lim = max(best[0] + NOTE_GAP, best[0] * NOTE_RATIO)
    ties = [(cam, c) for x, cam, c in sorted(got) if x <= lim]
    one = all(cam == best[1] and abs(c - best[2]) <= BUCKET_US for cam, c in ties)
    return ties, one


def _noted(
    tr: _Track, cams: dict, notes: dict[str, _Notes], fits: list, lo: int, hi: int, work: _Work
) -> list[_Run]:
    """Upload [lo, hi) as runs at the one moment its notes fit, or [] if they cannot choose."""
    got = _moments(tr, cams, notes, fits, lo, hi, work)
    if got is None or not got[1]:
        return []
    ties = got[0]
    cam, c = ties[0]
    # A cut in a still scene moves the light only a little, which a long stretch averages away:
    # every NOTE_PART_US of it, its end included, must fit here about as well as anywhere near.
    part, far = NOTE_PART_US, 2 * hash_v2.BUCKETS * BUCKET_US
    near = np.arange(c - far, c + far + 1, NOTE_STEP_US)
    for f in {*range(lo, hi - part, part // 2), hi - part} if hi - lo > part else ():
        off = notes[cam].off(tr, f, f + part, near)
        here = off[far // NOTE_STEP_US]
        if not here <= NOTE_CLOSE or here > max(
            np.nanmin(off) + NOTE_GAP, np.nanmin(off) * NOTE_RATIO
        ):
            return []
    # The note's grid is coarser than a frame; the hash picks the frame.
    best: tuple = ()
    for m in range(-math.ceil(NOTE_STEP_US / tr.step), math.ceil(NOTE_STEP_US / tr.step) + 1):
        at = c + round(m * tr.step)
        parts = _run_parts(_walk(tr, cams[cam], at, work, span=(lo, hi)))
        half = BUCKET_US // 2
        parts = [[x for x in p if min(x.u1, hi) - max(x.u0, lo) > half] for p in parts]
        parts = [p for p in parts if len(p) >= MIN_BUCKETS]
        xs = [x for p in parts for x in p]
        key = (-len(xs), sum(x.dist for x in xs), abs(m), m)
        if not best or key < best[0]:
            best = key, at, parts
    _, at, parts = best
    shifts = at - max(x for _, x in ties), at - min(x for _, x in ties)
    shifts = min(shifts[0], 0), max(shifts[1], 0)
    return [_Run(cam, at, p, shifts, noted=True) for p in parts]


def _settle(
    tr: _Track,
    cams: dict,
    notes: dict[str, _Notes],
    taken: list[_Run],
    unsure: list[bool],
    fits: list,
    work: _Work,
) -> list[_Run]:
    """The taken runs, with those the hash cannot place (unsure) put where their notes say: the
    whole upload at one moment if it fits there and no settled run disagrees, else each."""
    settled = [r for r, u in zip(taken, unsure, strict=True) if not u]
    whole = _noted(tr, cams, notes, fits, tr.start, tr.end, work)
    slack = round(tr.step) + JOIN_US
    if whole and all(
        r.cam == whole[0].cam
        and r.c - r.shifts[1] - slack <= whole[0].c <= r.c - r.shifts[0] + slack
        for r in settled
    ):
        return _bound(tr, whole)
    out = []
    for run, u in zip(taken, unsure, strict=True):
        out += (_noted(tr, cams, notes, fits, run.lo, run.hi, work) if u else []) or [run]
    return _bound(tr, out)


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
    return _bound(tr, taken)


def _bound(tr: _Track, taken: list[_Run]) -> list[_Run]:
    """Runs in upload order with partition bounds that never overlap."""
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


def _support(xs: list[_Bucket]) -> list[_Bucket]:
    """Of buckets in time order, those that support a change: one over CHANGED_BITS, or
    MIN_BUCKETS or more in a row, each over DIFF_BITS and with no frame gap between them,
    averaging CHANGED_RATE. An outlier counts as CHANGED_BITS in an
    average, so it cannot carry more than one quiet bucket beside it."""
    keep = {i for i, x in enumerate(xs) if x.dist > CHANGED_BITS}
    chains: list[list[int]] = []
    for i, x in enumerate(xs):
        if x.dist <= DIFF_BITS:
            continue  # this bucket shows no change; a window cannot pass over it
        if chains and chains[-1][-1] == i - 1 and x.u0 - xs[i - 1].u1 <= JOIN_US:
            chains[-1].append(i)
        else:
            chains.append([i])
    for ch in chains:
        cum = [0, *accumulate(min(xs[i].dist, CHANGED_BITS) for i in ch)]
        for a in range(len(ch)):
            for b in range(a + MIN_BUCKETS, len(ch) + 1):
                if cum[b] - cum[a] >= CHANGED_RATE * (b - a):
                    keep.update(ch[a:b])
    return [xs[i] for i in sorted(keep)]


def _differing(
    tr: _Track, cams: dict, cam: str, c: int, lo: int, hi: int, work: _Work
) -> list[_Bucket]:
    """The recorded buckets alignment c puts mostly inside upload [lo, hi) that clearly differ
    from the upload (_support). A miss near the threshold is not a difference."""
    walk = _walk(tr, cams[cam], c, work, span=(lo, hi))
    inside = [x for x in walk if min(x.u1, hi) - max(x.u0, lo) > BUCKET_US // 2]
    return _support(sorted(inside, key=lambda x: x.u0))


def _offsets(run: _Run) -> set[int]:
    """The run's alignment and its plausible range: the ends and every OFFSET_STEP_US between."""
    lo, hi = run.c - run.shifts[1], run.c - run.shifts[0]
    return {run.c, hi, *range(lo, hi, OFFSET_STEP_US)}


def _meet(xs: list[tuple[int, int]], ys: list[tuple[int, int]]) -> list[tuple[int, int]]:
    return [(max(f, g), min(t, u)) for f, t in xs for g, u in ys if min(t, u) > max(f, g)]


def _between(
    tr: _Track, cams: dict, a: _Run | None, b: _Run | None, lo: int, hi: int, holes, ok, work
) -> list[tuple[int, int, Span]]:
    """Labels for upload [lo, hi), which no anchor explains. Holes (runs that look like
    recorded footage without proof) are unresolved. The rest is labelled only where it clearly
    differs from the recording (_support) at every plausible alignment of the neighbouring
    anchors (_offsets): between two anchors on one alignment
    those buckets are altered, elsewhere 3.75 s or more of them are foreign once the search was
    complete. Everything else is unresolved: a benign copy just over the threshold, a stretch
    another plausible offset explains, or time the store has no rows for."""
    if hi <= lo:
        return []

    def in_hole(f: int, t: int) -> bool:
        return any(min(t, z) - max(f, y) > BUCKET_US // 2 for y, z in holes)

    marks = [
        (max(f, lo), min(t, hi), Span("unresolved", 0, 0)) for f, t in holes if t > lo and f < hi
    ]
    same = a is not None and b is not None and _same(tr, a, b)
    sides = [r for r in (a, b) if r is not None] if same or ok else []
    # Where every plausible alignment differs (certain), and where the anchors' own offsets do
    # (the extent shown, as for matched spans).
    differs: list[tuple[int, int]] | None = None
    point: list[tuple[int, int]] | None = None
    for r in sides:
        for c in _offsets(r):
            got = [
                (max(x.u0, lo), min(x.u1, hi)) for x in _differing(tr, cams, r.cam, c, lo, hi, work)
            ]
            differs = got if differs is None else _meet(differs, got)
            if c == r.c:
                point = got if point is None else _meet(point, got)
    differs, point = differs or [], point or []
    foreign: list[tuple[int, int]] = []
    if same:
        # Altered buckets: a's own, where every plausible alignment differs, outside holes.
        ok_x = [
            x for x in _differing(tr, cams, a.cam, a.c, lo, hi, work)
            if not in_hole(x.u0, x.u1)
            and sum(t - f for f, t in _meet([(x.u0, x.u1)], differs)) > BUCKET_US // 2
        ]  # fmt: skip
        groups: list[list[_Bucket]] = []
        for x in ok_x:
            if groups and groups[-1][-1].row == x.row and x.u0 - groups[-1][-1].u1 <= JOIN_US:
                groups[-1].append(x)
            else:
                groups.append([x])
        for xs in groups:
            row = xs[0].row
            f, t = max(xs[0].u0, lo), min(xs[-1].u1, hi)
            tau = row.start_ms * 1000 - a.c
            rec = round((f - tau) / 1e6, 3), round((t - tau) / 1e6, 3)
            d = sum(x.dist for x in xs)
            marks.append((f, t, Span("altered", 0, 0, a.cam, row.seq, *rec, tr.s(tau), None, d,
                                     len(xs), row)))  # fmt: skip
    else:
        # Foreign where 3.75 s of it is certain, shown over the anchors' own extent.
        need = (MIN_BUCKETS + 1) * BUCKET_US
        foreign = [
            (f, t)
            for f, t in _joined(point)
            if max((z - y for y, z in _joined(_meet([(f, t)], differs))), default=0) >= need
        ]
    out, pos = [], lo
    for f, t, span in sorted(marks, key=lambda m: m[0]):
        f = max(f, pos)
        if t <= f:
            continue
        out += _gap(tr, pos, f, foreign)
        out.append((f, t, replace(span, upload_from_s=tr.s(f), upload_to_s=tr.s(t))))
        pos = t
    return out + _gap(tr, pos, hi, foreign)


def _joined(ivs: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Intervals merged where they overlap or lie within JOIN_US."""
    out: list[list[int]] = []
    for f, t in sorted(ivs):
        if out and f - out[-1][1] <= JOIN_US:
            out[-1][1] = max(out[-1][1], t)
        else:
            out.append([f, t])
    return [(f, t) for f, t in out]


def _gap(tr: _Track, lo: int, hi: int, foreign: list) -> list[tuple[int, int, Span]]:
    """Upload [lo, hi): foreign where the foreign intervals cover MIN_BUCKETS + 1 buckets or
    more of it without a break, unresolved elsewhere."""
    clipped = ((max(f, lo), min(t, hi)) for f, t in foreign if min(t, hi) > max(f, lo))
    out, pos = [], lo
    for f, t in _joined(clipped):
        if t - f >= (MIN_BUCKETS + 1) * BUCKET_US:
            if f > pos:
                out.append((pos, f, Span("unresolved", tr.s(pos), tr.s(f))))
            out.append((f, t, Span("foreign", tr.s(f), tr.s(t))))
            pos = t
    if hi > pos:
        out.append((pos, hi, Span("unresolved", tr.s(pos), tr.s(hi))))
    return out


def _tol(tr: _Track, a: _Run, b: _Run) -> float:
    """Offset change within the fits' own uncertainty: not a jump."""
    return 2 * tr.step + (a.shifts[1] - a.shifts[0] + b.shifts[1] - b.shifts[0]) / 2


def _jumps(tr: _Track, a: _Run, b: _Run) -> tuple[float, float]:
    """The range of recorded-time jumps (b's alignment minus a's) their plausible ranges allow,
    each widened by a frame."""
    return (
        b.c - b.shifts[1] - (a.c - a.shifts[0]) - 2 * tr.step,
        b.c - b.shifts[0] - (a.c - a.shifts[1]) + 2 * tr.step,
    )


def _same(tr: _Track, a: _Run, b: _Run) -> bool:
    """One camera, and plausible alignments that meet: no jump between the two runs."""
    lo, hi = _jumps(tr, a, b)
    return a.cam == b.cam and lo <= 0 <= hi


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
        if a.noted or b.noted:  # brightness alone chose the camera
            return [], [f"at {at} the upload may switch to another camera"], "open"
        return [], [f"at {at} the upload switches to another camera"], "edit"
    net, tol = b.c - a.c, _tol(tr, a, b)  # recorded time the upload skips (or repeats)
    if _same(tr, a, b):
        return [], [], ""
    if max(map(abs, _jumps(tr, a, b))) < BUCKET_US:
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
    if least * 1e6 > 2 * tr.step:
        return events, notes, "edit"
    # The alignments do not meet; only a gap in the recording itself explains that.
    explained = any(e.type == "gap" for e in events) and not any(
        e.type == "missing" for e in events
    )
    return events, notes, "open" if unknown or not explained else ""


def match(
    pts: Sequence[float],
    bits: Sequence[int],
    rows: Iterable[Candidate],
    truncated: bool = False,
    levels: np.ndarray | None = None,
) -> Decision:
    """Describe what recorded footage an upload's frame track (pts in seconds, per-frame bits)
    looks like, among candidate rows.

    Pure: rows may be any iterable of Candidates (chain rows before their backup copies); the
    result depends only on the arguments, not on their order. truncated: the file goes on past
    the track (the caller stopped decoding); that part is unresolved. levels: the frames'
    note.levels; with them and rows that hold a note, a stretch the hash cannot place may be.
    """
    tr = _Track(pts, bits, levels)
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
        if "comparisons" in work.cut:
            break
        # The shift search runs once per region; nearby seeds are walked as they are.
        fresh = all(abs(c - x) > BUCKET_US // 2 for x in refined.get(cam, ()))
        got, near = _fit(tr, cams[cam], cam, c, work, fresh, refined.get(cam, ()))
        if got and fresh:
            refined.setdefault(cam, []).append(got[0].c)
        if near:
            rivals[(cam, got[0].c if got else c)] = near
        runs += got
    taken = _cover(tr, runs, work)

    def told() -> list[str]:  # every budget cut says why, whenever it tripped
        why = f"search incomplete ({', '.join(sorted(work.cut))}); narrow the camera or time"
        return notes + [why] if work.cut else notes

    if not taken:
        notes.append(
            f"no {need} s of the upload is within {MATCH_BITS} bits per 10 s of a recorded segment"
        )
        verdict = verdict_none if not work.cut else "inconclusive"
        return Decision(verdict, None, [], checked, told(), more_places=bool(work.cut))
    fits = [(r.cam, r.c, r.u0, r.u1) for r in runs]
    fits += [(*k, x[0].u0, x[-1].u1) for k, near in rivals.items() for x in near]
    lit: dict[str, _Notes] = {}  # only where a row holds a note: the rest is judged as ever
    if tr.lv is not None and any(r.note for cam, *_ in fits for r in cams[cam].rows):
        lit = {cam: _Notes(cams[cam]) for cam in {cam for cam, *_ in fits}}
        unsure = [bool(next(_rivals(r, rivals, work), None)) or not _conclusive(r) for r in taken]
        if any(unsure) and not work.cut:
            taken = _settle(tr, cams, lit, taken, unsure, fits, work)
    anchors, holes, ambiguous = [], [], []
    for run in taken:
        where = f"upload {tr.s(run.lo)}-{tr.s(run.hi)} s"
        rival = None if run.noted else next(_rivals(run, rivals, work), None)
        if run.noted:
            notes.append(
                f"{where} was placed by its brightness; its picture alone fits other times"
            )
            anchors.append(run)
            continue
        if rival is not None:
            other = rival[0].row, sum(x.dist for x in rival)
            ambiguous.append(((run.buckets[0].row, run.dist), other))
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
    places, more = [], False
    if not anchors:
        listing = _Work()  # its own budget: listing the places never changes a verdict
        # The longest stretch only: a scrap of a few seconds fits anywhere and tells nothing.
        places = _places(tr, cams, lit, max(taken, key=_weight), rivals, fits, listing)
        more = len(places) > MAX_TIMES or bool(listing.cut or work.cut)
        places = places[:MAX_TIMES]
    if not anchors and ambiguous:
        pair = list(ambiguous[0])
        return Decision("ambiguous", None, pair, checked, told(), places=places, more_places=more)
    # Without an anchor nothing is established: every run is a hole, labels are unresolved.
    shown, ok = anchors, not work.cut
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
    main = max(anchors or taken, key=_weight)
    best = max(main.buckets, key=lambda x: sum(y.row == x.row for y in main.buckets)).row
    found = (best, sum(x.dist for x in main.buckets if x.row == best))
    edited = "edit" in outcome or any(s.type in ("altered", "foreign") for s in spans)
    # A compared bucket that failed along an anchor's alignment is evidence against a whole-file
    # match, however short the unresolved stretch over it; an ordinary trim sliver holds none.
    # One that fits in the upload only at another plausible offset counts if it clearly differs
    # at each offset where it fits (a little off the truth, a benign bucket differs a little).
    ran = {(x.row, x.k) for r in anchors for x in r.buckets}
    failed = []
    for r in anchors:
        tried: dict[tuple[Candidate, int], list[_Bucket]] = {}
        for c in _offsets(r):
            for x in _walk(tr, cams[r.cam], c, work):
                if (x.row, x.k) not in ran:
                    tried.setdefault((x.row, x.k), []).append(x)
                    if c == r.c and x.u0 >= tr.start and x.u1 <= tr.end:
                        failed.append((x.u0, x.u1))
        for xs in tried.values():
            if min(x.dist for x in xs) > CHANGED_BITS:
                failed += [(x.u0, x.u1) for x in xs]
    open_parts = [
        s
        for f, t, s in parts
        if s.type == "unresolved"
        and (s.upload_to_s - s.upload_from_s >= 1.25 or _meet([(f, t)], failed))
    ]
    # A cut-off upload is at most inconclusive, even with edit evidence in the examined part.
    if not anchors or work.cut or cut:
        return Decision("inconclusive", found, [], checked, told(), spans, events, places, more)
    if edited:
        return Decision("edited", found, [], checked, notes, spans, events)
    by_note = [r for r in anchors if r.noted]
    if by_note:  # a short cut, or light that repeats, can look the same: a likely time, no match
        notes.append("a time told by brightness alone is the likely one, not a match")
        places = [_place(tr, r, *_recorded(cams, r.cam, r.c, r)) for r in by_note][:MAX_TIMES]
        return Decision("inconclusive", found, [], checked, notes, spans, events, places)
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
            None not in b.notes
            and record.verify_batch(public, ev.batch_sig, dep, cam, b.batch_no, _b(b.root), b.notes)
            and "0x" + record.sig_hash(ev.batch_sig).hex() == b.pq_sig_hash
        ):
            return "sealed", "valid", []
        else:
            return "unknown", "invalid", [_TAMPER_SEAL]
    if ev.backup_row == row and ev.row_sig is not None and ev.note is not None:
        if not key_ok:
            return "unknown", "missing", notes + ["signed row, but the camera key is not backed up"]
        if record.verify_row(public, ev.row_sig, dep, cam, row, ev.note):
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
    """The evidence is about the very row that was matched: every field of the committed leaf and
    the note (the store may have replaced the row since, even with a valid seal of its own). A
    row matched before its backup arrived was matched without a note: any note is news to it."""
    r = None if ev is None else ev.row
    return (
        r is not None
        and ev.camera == c.camera
        and c.note in (None, ev.note)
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
        "places": [asdict(p) for p in d.places],
        "more_places": d.more_places,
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
        if c in trusts and trusts[c][0] == "sealed":  # no span names an unanchored match
            m |= {
                "batch_no": ev.batch.batch_no,
                "sealed_at": ev.batch.sealed_at,
                "seal_delay_s": round(ev.batch.sealed_at - r.end_ms / 1000, 3),
            }
    out["match"] = m | {"spans": spans, "recording": recording}
    return out

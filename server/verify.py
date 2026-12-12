"""Verification logic: which recorded segment is this file, and how far can that be trusted.

Pure functions over plain data; the only I/O is reading the uploaded file. The
caller (server.api) fetches candidates and evidence from the store.

Matching is v0, whole-segment only: the upload's v2 digest is anchored at its
first frame and compared with each recorded row's k2a. Trimmed or partial copies
need the sliding per-frame timeline (iteration 2); its result will be a list of
matched spans added under `match`, so callers reading today's keys keep working.
"""

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import median
from typing import NamedTuple

from k2a import hash_v2, record
from k2a.video import VideoError

# Provisional: experiments/v2_precheck.md measured re-encodes at max 5 bits and
# unrelated dark pairs at min 19 (variant d). The final value comes from the
# iteration-2 ROC study.
MATCH_BITS = 12
AMBIGUOUS_BITS = 2  # a runner-up this close to the best match makes the answer ambiguous


class NotVideo(ValueError):
    """The upload has no exact match and does not decode as video."""


class Candidate(NamedTuple):
    camera: str  # 0x + 64 hex
    seq: int
    k2a: str
    source: str  # "chain" | "backup"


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
    frames: int
    duration_s: float
    digest: str | None  # None when the file does not decode as video


@dataclass(frozen=True)
class Decision:
    verdict: str  # exact | content_match | ambiguous | no_match
    match: tuple[Candidate, int | None] | None  # candidate, Hamming distance
    alternatives: list[tuple[Candidate, int | None]]
    checked: int
    notes: list[str]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "0x" + h.hexdigest()


def inspect(path: str) -> FileInfo:
    """sha256 of the bytes, and the v2 digest anchored at the first decoded frame."""
    sha = sha256_file(path)
    try:
        pts, bits = hash_v2.frame_track(path, hash_v2.DEFAULT_VARIANT)
    except VideoError:
        pts, bits = [], []
    if not pts:
        return FileInfo(sha, 0, 0.0, None)
    step = median(b - a for a, b in zip(pts, pts[1:], strict=False)) if len(pts) > 1 else 0.0
    words, _ = hash_v2.buckets(pts, bits, pts[0])
    return FileInfo(sha, len(pts), round(pts[-1] - pts[0] + step, 3), hash_v2.digest(words))


def _distance(file: FileInfo, k2a: str) -> int | None:
    return None if file.digest is None else hash_v2.hamming(file.digest, k2a)


def decide(
    file: FileInfo, exact: list[Candidate], candidates: Iterable[Candidate] | None
) -> Decision:
    """Exact sha256 hits win; otherwise the closest k2a, if within MATCH_BITS and unambiguous.

    Candidates may list a segment twice (chain row, then its backup row); the
    runner-up is the best candidate from a *different* segment.
    """
    if exact:
        seen, hits = set(), []
        for c in exact:
            if (c.camera, c.seq) not in seen:
                seen.add((c.camera, c.seq))
                hits.append((c, _distance(file, c.k2a)))
        notes = []
        if hits[0][1]:
            notes.append(
                f"identical bytes, but the recorded k2a differs by {hits[0][1]} bits from the"
                " recomputed one: the recorder used another hash variant or version"
            )
        return Decision("exact", hits[0], hits[1:], len(exact), notes)
    if file.digest is None:
        raise NotVideo("the file does not decode as video and matches no recorded bytes")
    best = second = None  # (distance, key, candidate)
    checked = 0
    for c in candidates or ():
        checked += 1
        d, key = hash_v2.hamming(file.digest, c.k2a), (c.camera, c.seq)
        if best is not None and key == best[1]:
            if d < best[0]:
                best = (d, key, c)
        elif best is None or d < best[0]:
            second, best = best, (d, key, c)
        elif second is None or d < second[0]:
            second = (d, key, c)
    if best is None:
        return Decision("no_match", None, [], 0, ["no recorded segments to compare against"])
    if best[0] > MATCH_BITS:
        return Decision(
            "no_match",
            None,
            [],
            checked,
            [f"closest segment is {best[0]} bits away; a match needs <= {MATCH_BITS}"],
        )
    if second is not None and second[0] - best[0] <= AMBIGUOUS_BITS:
        return Decision(
            "ambiguous",
            None,
            [(best[2], best[0]), (second[2], second[0])],
            checked,
            [
                f"two segments are within {AMBIGUOUS_BITS} bits of each other;"
                " narrow the search with a camera or time range"
            ],
        )
    return Decision("content_match", (best[2], best[0]), [], checked, [])


def trust(ev: Evidence, dep: record.Deployment) -> tuple[str, str, list[str]]:
    """(trust, pq_signature, notes) for the matched row.

    trust: sealed (Merkle-proven under an indexed root) | signed (backup row with a
    valid camera signature, not sealed yet) | unknown.
    pq_signature: valid | missing | invalid - of the batch signature when sealed,
    else of the row signature.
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
    if ev.chain_row == row and ev.batch is not None and _proven(cam, row, ev.batch):
        b = ev.batch
        if ev.batch_sig is None or not key_ok:
            return (
                "sealed",
                "missing",
                ["sealed on-chain; the camera's batch signature is not backed up"],
            )
        root = bytes.fromhex(b.root[2:])
        if (
            record.verify_batch(public, ev.batch_sig, dep, cam, b.batch_no, root)
            and "0x" + record.sig_hash(ev.batch_sig).hex() == b.pq_sig_hash
        ):
            return "sealed", "valid", []
        return "sealed", "invalid", [_tamper("batch")]
    if ev.backup_row == row and ev.row_sig is not None:
        if not key_ok:
            return "unknown", "missing", ["signed row, but the camera key is not backed up"]
        if record.verify_row(public, ev.row_sig, dep, cam, row):
            return "signed", "valid", ["signed by the camera, not sealed on-chain yet"]
        return "unknown", "invalid", [_tamper("row")]
    return "unknown", "missing", ["not proven by the chain index or a camera signature"]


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


def report(file: FileInfo, d: Decision, ev: Evidence | None, dep: record.Deployment) -> dict:
    """The verification result as JSON-ready data."""
    out = {
        "verdict": d.verdict,
        "file": {"sha256": file.sha256, "frames": file.frames, "duration_s": file.duration_s},
        "match": None,
        "alternatives": [_describe(c, dist) for c, dist in d.alternatives],
        "trust": "unknown",
        "pq_signature": None,
        "candidates_checked": d.checked,
        "notes": list(d.notes),
    }
    if d.match is None or ev is None:
        return out
    c, dist = d.match
    out["trust"], out["pq_signature"], notes = trust(ev, dep)
    out["notes"] += notes
    m = _describe(c, dist)
    if ev.row is not None:
        r = ev.row
        m |= {
            "start_ms": r.start_ms,
            "duration_ms": r.duration_ms,
            "end_ms": r.end_ms,
            "event_flag": r.event_flag,
            "sha256": r.sha256,
            "k2a": r.k2a,
        }
    if out["trust"] == "sealed":
        m |= {
            "batch_no": ev.batch.batch_no,
            "sealed_at": ev.batch.sealed_at,
            "seal_delay_s": round(ev.batch.sealed_at - ev.row.end_ms / 1000, 3),
        }
    out["match"] = m
    return out

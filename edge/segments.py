"""Turn one closed segment file into the fields of its evidence row."""

import hashlib
from dataclasses import dataclass
from statistics import median

from k2a import hash_v2, hash_v3, note
from k2a.video import iter_frames

# The hash this edge writes, as a short tag (a variant's name does not fit in the bytes32 batch
# tag): v3np = hash_v3 "norm.128.nb.plus", +n1 = with a brightness note (k2a/note.py). Rows from
# before are v3np, or v2d (hash_v2 "d").
HASH_TAG = {"norm.128.nb.plus": "v3np+n1"}[hash_v3.DEFAULT_VARIANT]


@dataclass(frozen=True)
class Described:
    start_ms: int
    duration_ms: int
    sha256: str
    k2a: str
    note: bytes


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "0x" + h.hexdigest()


def describe(
    path: str, start_s: float | None, end_s: float, variant: str = hash_v3.DEFAULT_VARIANT
) -> Described:
    """Hash the written file exactly as a verifier will, and fix its wall-clock span.

    start_s is None for the first segment of an ffmpeg run (ffmpeg reports 0
    there); its start is then its end minus its decoded length, one frame
    interval included.
    """
    pts: list[float] = []
    grays = []
    for t, gray in iter_frames(path):
        pts.append(t)
        grays.append(gray)
    if not pts:
        raise ValueError(f"no frames decoded from {path}")
    bits = hash_v3.track_bits(grays, pts, (variant,))[variant]
    words, _ = hash_v2.buckets(pts, bits, pts[0])
    end_ms = round(end_s * 1000)
    if start_s is not None:
        start_ms = round(start_s * 1000)
    else:
        step = median(b - a for a, b in zip(pts, pts[1:], strict=False)) if len(pts) > 1 else 0.0
        start_ms = end_ms - round((pts[-1] - pts[0] + step) * 1000)
    if end_ms <= start_ms:
        raise ValueError(f"segment {path} has no duration ({start_ms}..{end_ms})")
    return Described(
        start_ms,
        end_ms - start_ms,
        sha256_file(path),
        hash_v2.digest(words),
        note.note(pts, grays),
    )

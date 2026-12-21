"""The brightness note: how bright each area of a segment is, beside its K2A hash.

The hash says only bright or dark, so a still scene has the same hash at 2:00 and 2:05. The
note keeps the level itself, which drifts with the light: the mean gray level of 4x4 equal
areas in each of the segment's 8 buckets, one byte each, 128 bytes per segment. It is only
compared where the hash fits several recorded times; it proves nothing on its own.
"""

from collections.abc import Sequence

import numpy as np

from k2a import hash_v2
from k2a.video import SIZE

GRID = 4
AREAS = GRID * GRID
BYTES = hash_v2.BUCKETS * AREAS


def levels(gray: np.ndarray) -> np.ndarray:
    """Mean gray level of each area of one 32x32 frame, row by row."""
    n = SIZE // GRID
    return gray.reshape(GRID, n, GRID, n).mean((1, 3), dtype=np.float64).ravel()


def note(pts: Sequence[float], grays: Sequence[np.ndarray]) -> bytes:
    """A segment's note, its buckets anchored at the first frame (as hash_v2.buckets). An empty
    bucket is all zero: no data, like its zero word in the hash."""
    t = np.round(np.array(pts) * 1_000_000).astype(np.int64)
    t -= t[0]
    k = t // round(hash_v2.BUCKET_S * 1_000_000)
    lv = np.array([levels(g) for g in grays])
    out = np.zeros((hash_v2.BUCKETS, AREAS))
    for i in range(hash_v2.BUCKETS):
        if (k == i).any():
            out[i] = lv[k == i].mean(0)
    return np.round(out).astype(np.uint8).tobytes()


def unpack(data: bytes) -> np.ndarray:
    """(bucket, area) levels of a stored note."""
    if len(data) != BYTES:
        raise ValueError(f"a note is {BYTES} bytes, got {len(data)}")
    return np.frombuffer(data, dtype=np.uint8).reshape(hash_v2.BUCKETS, AREAS).astype(np.float64)

"""K2A-Hash v2: a 256-bit, time-anchored digest of one 10-second segment.

Layout: the segment is cut into 8 buckets of 1.25 s by presentation time.
Every frame gives 32 bits (16 blocks of 8x8 on a 32x32 gray frame, 2 bits per
block); a bucket's 32 bits are the per-bit majority over its frames. The 8
bucket words, bucket 0 first, form the bytes32 digest.

Per-frame bits depend on that frame alone, so a verifier can rebuild buckets
at any time offset from per-frame bits and align a trimmed copy.

Variants (which per-frame encoding wins is decided by the experiments):
  a - main-diagonal majority vs 128 (strict) and anti-diagonal majority
      vs 128 (inclusive): the July 2026 design, absolute thresholds only.
  b - both diagonals' mean vs 128 (absolute) and vs the frame's median of
      block means (relative, keeps entropy on dark footage).
  c - as b, but on the full 8x8 block mean instead of the diagonals.
  d - diagonals' mean vs 128 (absolute) and vs the next block in the same
      row, cyclically (relative, dHash-like: uniform letterbox bars tie to 0
      instead of dominating a frame median).
  e - as d, but on the full 8x8 block mean.
"""

from collections.abc import Iterable

import numpy as np

from k2a.video import iter_frames

SEGMENT_S = 10.0
BUCKETS = 8
BUCKET_S = SEGMENT_S / BUCKETS
VARIANTS = ("a", "b", "c", "d", "e")
# Provisional default from experiments/v2_precheck.md (2026-12-12): the only
# variants with no unrelated dark pair within 8 bits are d and e; d re-encodes
# tighter. Final choice comes from the iteration-2 ROC study.
DEFAULT_VARIANT = "d"

_IDX = np.arange(8)
_MAIN = (_IDX, _IDX)
_ANTI = (_IDX, 7 - _IDX)
# Block index of the right-hand neighbour in the same row, wrapping around.
_RIGHT = np.array([4 * (i // 4) + (i + 1) % 4 for i in range(16)])


def _blocks(gray32: np.ndarray) -> np.ndarray:
    """(32, 32) -> (16, 8, 8), blocks in row-major order."""
    return gray32.reshape(4, 8, 4, 8).transpose(0, 2, 1, 3).reshape(16, 8, 8)


def _pack(first: np.ndarray, second: np.ndarray) -> int:
    """Block i contributes bit 2i (first) and bit 2i+1 (second)."""
    bits = np.empty(32, dtype=np.uint64)
    bits[0::2] = first
    bits[1::2] = second
    return int((bits << np.arange(32, dtype=np.uint64)).sum())


def frame_bits(gray32: np.ndarray, variant: str) -> int:
    """32 bits for one 32x32 uint8 frame; depends on nothing but the frame."""
    if gray32.shape != (32, 32):
        raise ValueError(f"expected a 32x32 frame, got {gray32.shape}")
    blocks = _blocks(gray32.astype(np.int32))
    if variant == "a":
        main = blocks[:, _MAIN[0], _MAIN[1]]
        anti = blocks[:, _ANTI[0], _ANTI[1]]
        return _pack((main >= 128).sum(1) > 4, (anti >= 128).sum(1) >= 4)
    if variant in ("b", "d"):
        diag = np.concatenate(
            [blocks[:, _MAIN[0], _MAIN[1]], blocks[:, _ANTI[0], _ANTI[1]]], axis=1
        )
        level = diag.mean(1)
    elif variant in ("c", "e"):
        level = blocks.mean((1, 2))
    else:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    if variant in ("b", "c"):
        return _pack(level >= 128, level > np.median(level))
    return _pack(level >= 128, level > level[_RIGHT])


def _us(seconds: float) -> int:
    # Integer microseconds keep bucket edges exact (1.25 s is not exact in binary).
    return round(seconds * 1_000_000)


def buckets(
    pts: Iterable[float], bits: Iterable[int], t0: float, width: int = 32
) -> tuple[list[int], list[int]]:
    """Fold per-frame bits into BUCKETS words by time since t0.

    Frame with time t belongs to bucket floor((t - t0) / BUCKET_S); frames
    outside [t0, t0 + SEGMENT_S) are ignored. Each output bit is 1 when at
    least half the bucket's frames have it set. An empty bucket is 0 with a
    count of 0, which callers must treat as "no data", not as a dark scene.
    width: bits per frame. Returns (words, frame_counts).
    """
    t = np.array([_us(x) for x in pts], dtype=np.int64)
    b = np.array(list(bits), dtype=np.uint64)
    if t.shape != b.shape:
        raise ValueError("pts and bits differ in length")
    shifts = np.arange(width, dtype=np.uint64)
    k = (t - _us(t0)) // _us(BUCKET_S)
    keep = (k >= 0) & (k < BUCKETS)
    k, matrix = k[keep], ((b[keep, None] >> shifts) & np.uint64(1)).astype(np.int64)
    ones = np.zeros((BUCKETS, width), dtype=np.int64)
    np.add.at(ones, k, matrix)
    counts = np.bincount(k, minlength=BUCKETS)
    set_bits = (2 * ones >= counts[:, None]) & (counts[:, None] > 0)
    words = (set_bits.astype(np.uint64) << shifts).sum(1)
    return [int(w) for w in words], [int(c) for c in counts]


def digest(words: list[int]) -> str:
    """8 bucket words -> 0x-prefixed 64-hex-digit bytes32, bucket 0 first."""
    if len(words) != BUCKETS:
        raise ValueError(f"expected {BUCKETS} words, got {len(words)}")
    return "0x" + b"".join(w.to_bytes(4, "big") for w in words).hex()


def words_of(dig: str) -> list[int]:
    """Inverse of digest()."""
    raw = bytes.fromhex(dig.removeprefix("0x"))
    if len(raw) != 4 * BUCKETS:
        raise ValueError(f"expected a {4 * BUCKETS}-byte digest, got {len(raw)} bytes")
    return [int.from_bytes(raw[i : i + 4], "big") for i in range(0, len(raw), 4)]


def bucket_distances(d1: str, d2: str) -> list[int]:
    """Hamming distance per bucket (0..32 each), for partial-segment matching."""
    return [(a ^ b).bit_count() for a, b in zip(words_of(d1), words_of(d2), strict=True)]


def hamming(d1: str, d2: str) -> int:
    """Total Hamming distance between two v2 digests (0..256)."""
    return sum(bucket_distances(d1, d2))


def frame_track(
    path: str, variant: str, until: float | None = None
) -> tuple[list[float], list[int]]:
    """Decode a file once into (pts, per-frame bits); stop past `until` seconds if given."""
    pts: list[float] = []
    bits: list[int] = []
    for t, gray in iter_frames(path):
        if until is not None and t > until:
            break
        pts.append(t)
        bits.append(frame_bits(gray, variant))
    return pts, bits


def segment_digest(path: str, variant: str = DEFAULT_VARIANT) -> tuple[str, list[int]]:
    """Digest of a segment file, anchored at its first frame's time."""
    pts, bits = frame_track(path, variant)
    if not pts:
        raise ValueError(f"no frames decoded from {path}")
    words, counts = buckets(pts, bits, pts[0])
    return digest(words), counts

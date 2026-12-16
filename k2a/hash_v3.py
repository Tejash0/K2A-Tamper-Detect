"""K2A-Hash v3 candidates: per-frame 32-bit encodings for the v3 study.

DEFAULT_VARIANT (norm.128.nb.plus) is the system hash: edge rows and the verifier use it.

v2 variant d lost half its bits on dark footage (its "block level >= 128" bit
is always 0 there), so unrelated dark clips collided. v3 tests four fixes as a
factorial grid. Every variant still gives exactly 32 bits per frame, so
hash_v2.buckets and hash_v2.digest are reused unchanged and the segment digest
stays 256 bits (bytes32 on chain).

Grid variants are named "<norm>.<ref>.<second>.<pattern>" (48 in all):
  norm    raw  - the 32x32 uint8 frame as is.
          norm - per-frame percentile stretch: p2, p98 = np.percentile(g,
                 [2, 98]) (numpy's default linear method, float64), then
                 clip((g - p2) * 255 / (p98 - p2), 0, 255). If p98 - p2 < 1
                 the frame is flat and the stretched frame is all zeros.
  pattern how one 8x8 block's level is computed (on the raw or stretched frame):
          x    - mean of both diagonals (16 pixels, as hash_v2 b/d),
          plus - mean of centre rows 3, 4 and centre columns 3, 4 (28 pixels),
          full - mean of all 64 pixels.
  ref     the block's first bit: 128 = level >= 128 (as v2),
          mean = level > mean of the frame's 16 block levels.
  second  the block's second bit: nb = level > level of the right-hand block
          in the same row, cyclically (hash_v2._RIGHT); mo1 / mo2 / mo4 =
          motion, abs(level - the reference frame's level of the same block,
          same norm and pattern) > 1 / 2 / 4. The reference frame is the
          latest frame at least MOTION_LAG_S (0.5 s) earlier (reference_index);
          with none it is 0. Consecutive frames (33 ms apart) differ by more
          than 1-4 levels too rarely to survive the bucket majority: over 60 s
          of three development clips, 0-8 % of the motion bits were set with
          the previous frame, 12-75 % with a 0.5 s lag.
Bit layout as hash_v2._pack: block i (row-major) gives bit 2i (ref) and bit
2i + 1 (second). raw.128.nb.x is hash_v2 "d" and raw.128.nb.full is hash_v2
"e", bit for bit.

dct: orthonormal 2D DCT-II of the 32x32 frame as float64 (D = C @ g @ C.T,
D[r, c] with r the vertical frequency), rounded to 1e-6 so that float noise in
mathematically zero coefficients cannot decide a bit. The first 32 coefficients
after DC in JPEG zig-zag order ((0,1), (1,0), (2,0), (1,1), (0,2), ...) give
bit i = coefficient i > median of the 32, packed as bit i of the word.

Per-frame bits depend only on the frame and, for the MOTION variants, the
decoded frame MOTION_LAG_S earlier, so a verifier can still rebuild buckets at
any time offset. Known limitation: the first 0.5 s of a file (a segment, or a
trimmed upload) has no reference frame, so its motion bits are 0 where a longer
recording had real values.
"""

from collections.abc import Iterable, Sequence
from itertools import product

import numpy as np

from k2a.hash_v2 import _RIGHT, _blocks, _pack, buckets, digest
from k2a.video import iter_frames

NORMS = ("raw", "norm")
REFS = ("128", "mean")
SECONDS = ("nb", "mo1", "mo2", "mo4")
PATTERNS = ("x", "plus", "full")
_SPEC = {".".join(s): s for s in product(NORMS, REFS, SECONDS, PATTERNS)}
VARIANTS: tuple[str, ...] = (*_SPEC, "dct")
MOTION = frozenset(v for v, s in _SPEC.items() if s[2] != "nb")
_TAU = {"mo1": 1, "mo2": 2, "mo4": 4}
MOTION_LAG_S = 0.5
_LAG_US = 500_000  # MOTION_LAG_S in integer microseconds, as hash_v2 keeps bucket edges exact
# The system hash: the first registered candidate to pass the held-out run, at 2 bits per segment
# (experiments/roc_v3_dev_registration.json, experiments/roc_v3_heldout.md).
DEFAULT_VARIANT = "norm.128.nb.plus"

_ROW, _COL = np.divmod(np.arange(64), 8)  # row and column of each pixel of a flattened block
# Flat pixel indices into a row-major 8x8 block; x is main then anti diagonal, as hash_v2.
_PATTERN = {
    "x": np.concatenate([np.arange(8) * 9, np.arange(8) * 7 + 7]),
    "plus": np.flatnonzero(np.isin(_ROW, (3, 4)) | np.isin(_COL, (3, 4))),
    "full": np.arange(64),
}

_K = np.arange(32)
_DCT = np.sqrt(2 / 32) * np.cos(np.pi * (2 * _K[None, :] + 1) * _K[:, None] / 64)
_DCT[0] /= np.sqrt(2)  # orthonormal DCT-II matrix: D = _DCT @ g @ _DCT.T
# JPEG zig-zag: anti-diagonal s = r + c; odd s runs top-right to bottom-left, even s back up.
_ZIGZAG = sorted(product(range(8), repeat=2), key=lambda p: (sum(p), p[sum(p) % 2 == 0]))
_ZZ_R, _ZZ_C = np.array(_ZIGZAG[1:33]).T  # skip DC, keep the next 32
_DCT_DECIMALS = 6
_CHUNK = 4096  # frames per vectorised pass, bounds the float64 temporaries


def _check_variant(variant: str) -> None:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")


def _frame_levels(gray32: np.ndarray, norm: str, pattern: str) -> np.ndarray:
    """16 block levels of one frame, blocks in row-major order."""
    if gray32.shape != (32, 32):
        raise ValueError(f"expected a 32x32 frame, got {gray32.shape}")
    g = gray32.astype(np.float64)
    if norm == "norm":
        p2, p98 = np.percentile(g, [2, 98])
        if p98 - p2 < 1:
            g = np.zeros_like(g)
        else:
            g = np.clip((g - p2) * 255 / (p98 - p2), 0, 255)
    return _blocks(g).reshape(16, 64)[:, _PATTERN[pattern]].mean(1)


def reference_index(pts: Sequence[float]) -> np.ndarray:
    """Per frame, the index of its motion reference frame: the latest frame at least
    MOTION_LAG_S earlier, or -1 if there is none. Frame times must not decrease.
    Times are rounded to integer microseconds before the lag is applied, as every time in the
    system is (hash_v2's bucket edges too), so [0, 0.4999996] gives [-1, 0]."""
    t = np.array([round(x * 1_000_000) for x in pts], dtype=np.int64)
    if (np.diff(t) < 0).any():
        raise ValueError("frame times decrease; motion bits need presentation order")
    return np.searchsorted(t, t - _LAG_US, side="right") - 1


def frame_bits(gray32: np.ndarray, prev32: np.ndarray | None, variant: str) -> int:
    """32 bits for one 32x32 uint8 frame; motion variants also read prev32, the frame's
    motion reference (see reference_index), or None if it has none."""
    _check_variant(variant)
    if gray32.shape != (32, 32):
        raise ValueError(f"expected a 32x32 frame, got {gray32.shape}")
    if variant == "dct":
        d = np.round(_DCT @ gray32.astype(np.float64) @ _DCT.T, _DCT_DECIMALS)
        coef = d[_ZZ_R, _ZZ_C]
        bits = coef > np.median(coef)
        return _pack(bits[0::2], bits[1::2])  # _pack puts bits[i] at bit i
    norm, ref, second, pattern = _SPEC[variant]
    level = _frame_levels(gray32, norm, pattern)
    first = level >= 128 if ref == "128" else level > level.mean()
    if second == "nb":
        other = level > level[_RIGHT]
    elif prev32 is None:
        other = np.zeros(16, dtype=bool)
    else:
        other = np.abs(level - _frame_levels(prev32, norm, pattern)) > _TAU[second]
    return _pack(first, other)


def _stretch(g: np.ndarray) -> np.ndarray:
    """Per-frame percentile stretch of an (n, 32, 32) float64 stack."""
    p2, p98 = np.percentile(g, [2, 98], axis=(1, 2))[:, :, None, None]
    span = p98 - p2
    out = np.clip((g - p2) * 255 / np.where(span < 1, 1, span), 0, 255)
    out[span[:, 0, 0] < 1] = 0
    return out


def _words(bits: np.ndarray) -> list[int]:
    """(n, 32) bools, column k = bit k -> n Python ints."""
    packed = np.packbits(bits, axis=1, bitorder="little")
    return packed.view("<u4").ravel().tolist()


def track_bits(
    grays: Sequence[np.ndarray], pts: Sequence[float], variants: Iterable[str] = VARIANTS
) -> dict[str, list[int]]:
    """Per-frame bits of a decoded track (frames and their times in seconds) for each variant.

    Same output as frame_bits frame by frame with prev32 = the reference_index frame,
    vectorised over frames.
    """
    variants = tuple(dict.fromkeys(variants))
    for v in variants:
        _check_variant(v)
    n = len(grays)
    if len(pts) != n:
        raise ValueError("grays and pts differ in length")
    # Frame order matters only for a motion variant's reference frame.
    lag = reference_index(pts) if MOTION.intersection(variants) else np.full(n, -1)
    has_ref = lag >= 0
    combos = {(_SPEC[v][0], _SPEC[v][3]) for v in variants if v != "dct"}
    levels = {c: np.empty((n, 16)) for c in combos}
    dct = np.empty((n, 32), dtype=bool)
    for start in range(0, n, _CHUNK):
        g = np.stack(grays[start : start + _CHUNK]).astype(np.float64)
        if g.shape[1:] != (32, 32):
            raise ValueError(f"expected 32x32 frames, got {g.shape[1:]}")
        rows = slice(start, start + len(g))
        stacks = {"raw": g}
        if any(norm == "norm" for norm, _ in combos):
            stacks["norm"] = _stretch(g)
        blocks = {
            norm: s.reshape(-1, 4, 8, 4, 8).transpose(0, 1, 3, 2, 4).reshape(-1, 16, 64)
            for norm, s in stacks.items()
        }
        for norm, pattern in combos:
            levels[norm, pattern][rows] = blocks[norm][:, :, _PATTERN[pattern]].mean(2)
        if "dct" in variants:
            coef = np.round(_DCT @ g @ _DCT.T, _DCT_DECIMALS)[:, _ZZ_R, _ZZ_C]
            dct[rows] = coef > np.median(coef, axis=1, keepdims=True)
    out = {}
    for v in variants:
        if v == "dct":
            out[v] = _words(dct)
            continue
        norm, ref, second, pattern = _SPEC[v]
        level = levels[norm, pattern]
        first = level >= 128 if ref == "128" else level > level.mean(1, keepdims=True)
        if second == "nb":
            other = level > level[:, _RIGHT]
        else:
            other = np.zeros((n, 16), dtype=bool)
            other[has_ref] = np.abs(level[has_ref] - level[lag[has_ref]]) > _TAU[second]
        out[v] = _words(np.stack([first, other], axis=2).reshape(n, 32))
    return out


def frame_track(
    path: str, variant: str = DEFAULT_VARIANT, until: float | None = None
) -> tuple[list[float], list[int]]:
    """Decode a file once into (pts, per-frame bits); stop past `until` seconds if given."""
    pts: list[float] = []
    grays: list[np.ndarray] = []
    for t, gray in iter_frames(path):
        if until is not None and t > until:
            break
        pts.append(t)
        grays.append(gray)
    return pts, track_bits(grays, pts, (variant,))[variant]


def segment_digest(path: str, variant: str = DEFAULT_VARIANT) -> tuple[str, list[int]]:
    """Digest of a segment file, anchored at its first frame's time (hash_v2's buckets)."""
    pts, bits = frame_track(path, variant)
    if not pts:
        raise ValueError(f"no frames decoded from {path}")
    words, counts = buckets(pts, bits, pts[0])
    return digest(words), counts

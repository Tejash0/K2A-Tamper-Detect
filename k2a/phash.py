"""The system's perceptual hash: pHash per frame, voted over 1.25 s buckets.

pHash as in the imagehash library (hash size 8): the frame at 32x32 pixels, its 2D DCT, and one
bit for each of the 8x8 lowest frequencies, "above their median". A segment holds 8 buckets of
1.25 s (hash_v2.buckets), and each of a bucket's 64 bits is the majority of its frames: 64 bytes
per 10 s. The verifier also asks how clear each majority is in the copy, and counts a differing
bit by that weight, 0 to 15 (server/verify.py). Weighting unreliable bits is a known idea.

Why this hash: experiments/search_results.md and experiments/phash_verifier.md.
"""

from collections.abc import Iterable

import numpy as np
from PIL import Image
from scipy.fftpack import dct

from k2a import hash_v2

SIZE = 64  # iter_frames' frames for this hash; shrunk again below, as in the experiments
BITS = 64  # per frame and per bucket
BYTES = hash_v2.BUCKETS * BITS // 8


def frame_bits(gray64: np.ndarray) -> int:
    """64 bits for one 64x64 uint8 frame; bit 8 * row + column of the lowest frequencies."""
    if gray64.shape != (SIZE, SIZE):
        raise ValueError(f"expected a {SIZE}x{SIZE} frame, got {gray64.shape}")
    small = np.asarray(Image.fromarray(gray64).resize((32, 32), Image.Resampling.LANCZOS))
    low = dct(dct(small, axis=0), axis=1)[:8, :8]
    return int.from_bytes(np.packbits(low > np.median(low), bitorder="little").tobytes(), "little")


def buckets(pts: Iterable[float], bits: Iterable[int], t0: float) -> tuple[list[int], list[int]]:
    """hash_v2.buckets for this hash: (words, frame counts)."""
    return hash_v2.buckets(pts, bits, t0, BITS)


def digest(words: list[int]) -> str:
    """8 bucket words -> 0x + 128 hex digits, bucket 0 first."""
    if len(words) != hash_v2.BUCKETS:
        raise ValueError(f"expected {hash_v2.BUCKETS} words, got {len(words)}")
    return "0x" + b"".join(int(w).to_bytes(BITS // 8, "big") for w in words).hex()


def words_of(dig: str) -> list[int]:
    """Inverse of digest()."""
    raw = bytes.fromhex(dig.removeprefix("0x"))
    if len(raw) != BYTES:
        raise ValueError(f"expected a {BYTES}-byte digest, got {len(raw)} bytes")
    return [int.from_bytes(raw[i : i + BITS // 8], "big") for i in range(0, BYTES, BITS // 8)]


def hamming(d1: str, d2: str) -> int:
    """Differing bits of two digests (0..512), unweighted."""
    return sum((a ^ b).bit_count() for a, b in zip(words_of(d1), words_of(d2), strict=True))

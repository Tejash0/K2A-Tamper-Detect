"""The system's perceptual hash (k2a/phash.py).

The fixed values are what the exam's own code gives: compare.frame_bits("phash", frames, 8) in the
tag k2a-v3-final, compared on 2027-01-01. If one changes, stored hashes no longer match.
"""

import hashlib

import numpy as np
import pytest
from conftest import clip_path

from k2a import hash_v2, phash
from k2a.video import iter_frames

RNG = np.random.default_rng(5)


def sha(words: list[int]) -> str:
    return hashlib.sha256(b"".join(w.to_bytes(8, "big") for w in words)).hexdigest()


def test_made_up_frames_give_the_fixed_values():
    rng = np.random.default_rng(5)
    frames = list(rng.integers(0, 256, (200, 64, 64), dtype=np.uint8))
    frames += list(rng.integers(0, 12, (50, 64, 64), dtype=np.uint8))  # dark
    frames += [np.full((64, 64), v, np.uint8) for v in (0, 7, 128, 255)]  # flat: only ties
    frames.append(np.tile(np.arange(64, dtype=np.uint8), (64, 1)))
    words = [phash.frame_bits(g) for g in frames]
    assert (len(words), words[0], words[-1]) == (255, 0x4E1484C9AAF6D26F, 0x55)
    assert sha(words) == "432b0ce114ad6f2804efe57c530d4d6a8c3cac8b5d77a74f489e86c8481eea0c"


def test_real_frames_give_the_fixed_values(require_clip):
    path = require_clip(clip_path("Shoplifting", "Shoplifting003_x264.mp4"))
    frames = []
    for t, g in iter_frames(path, phash.SIZE):
        if t > 5:
            break
        frames.append(g)
    words = [phash.frame_bits(g) for g in frames]
    assert (len(words), words[0], words[-1]) == (151, 0x69A659FC24DA116B, 0x694B3BD6950B12AD)
    assert sha(words) == "8ee0e4f5c7f140a15540b6ac1d7c5d8510a636814a0eb6f7015ab1c513789906"


def test_buckets_vote_over_64_bits_and_a_tie_is_a_one():
    top, low = 1 << 63, 1
    pts = [0.0, 0.5, 1.0, 1.1, 1.25]
    words, counts = phash.buckets(pts, [top | low, top, low, 0, top], 0.0)
    assert counts[:3] == [4, 1, 0]
    assert words[:3] == [top | low, top, 0]  # 2 of 4 frames each


def test_digest_round_trip_and_distance():
    words = [int(x) for x in RNG.integers(0, 2**63, 8, dtype=np.uint64)]
    d = phash.digest(words)
    assert len(d) == 2 + 128 and phash.words_of(d) == words
    assert phash.hamming(d, phash.digest([words[0] ^ (1 << 63) ^ 1, *words[1:]])) == 2
    with pytest.raises(ValueError):
        phash.digest(words[:7])
    with pytest.raises(ValueError):
        phash.words_of("0x" + "00" * 32)  # a 32-byte hash of an older version
    with pytest.raises(ValueError):
        phash.frame_bits(np.zeros((32, 32), np.uint8))


def test_hash_v2_keeps_32_bits():
    words, _ = hash_v2.buckets([0.0], [2**32 - 1], 0.0)
    assert words[0] == 2**32 - 1

"""The system's perceptual hash (k2a/phash.py) against the code its exam ran on."""

import sys

import numpy as np
import pytest
from conftest import ROOT, clip_path

from k2a import hash_v2, phash
from k2a.video import iter_frames

sys.path.insert(0, ROOT + "/experiments")
compare = pytest.importorskip("compare", reason="needs the exp extra")

RNG = np.random.default_rng(5)


def exam_bits(frames) -> list[int]:
    bits = compare.frame_bits("phash", np.stack(frames), 8)
    return [int(x) for x in np.packbits(bits, axis=1, bitorder="little").view("<u8").ravel()]


def test_equals_the_exams_code_on_made_up_frames():
    frames = list(RNG.integers(0, 256, (200, 64, 64), dtype=np.uint8))
    frames += list(RNG.integers(0, 12, (50, 64, 64), dtype=np.uint8))  # dark
    frames += [np.full((64, 64), v, np.uint8) for v in (0, 7, 128, 255)]  # flat: only ties
    frames.append(np.tile(np.arange(64, dtype=np.uint8), (64, 1)))
    assert [phash.frame_bits(g) for g in frames] == exam_bits(frames)


def test_equals_the_exams_code_on_real_frames(require_clip):
    path = require_clip(clip_path("Shoplifting", "Shoplifting003_x264.mp4"))
    frames = []
    for t, g in iter_frames(path, phash.SIZE):
        if t > 5:
            break
        frames.append(g)
    assert len(frames) > 50 and [phash.frame_bits(g) for g in frames] == exam_bits(frames)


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

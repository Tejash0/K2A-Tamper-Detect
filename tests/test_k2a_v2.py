import shutil
import subprocess

import numpy as np
import pytest

from k2a import hash_v2 as h

RNG = np.random.default_rng(7)
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True)


@pytest.fixture(scope="module")
def clip20(tmp_path_factory):
    """20 s zooming fractal at 30 fps: changes at block scale, unlike testsrc2."""
    p = tmp_path_factory.mktemp("v") / "src.mp4"
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "mandelbrot=size=320x240:rate=30",
        "-t",
        "20",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(p),
    )
    return p


@pytest.mark.parametrize("variant", h.VARIANTS)
def test_frame_bits_deterministic_and_32_bit(variant):
    g = RNG.integers(0, 256, (32, 32), dtype=np.uint8)
    assert h.frame_bits(g, variant) == h.frame_bits(g.copy(), variant)
    assert 0 <= h.frame_bits(g, variant) < 2**32


def test_dark_frame_relative_bits_stay_balanced():
    dark = RNG.integers(5, 60, (32, 32), dtype=np.uint8)  # everything below 128
    for variant in ("b", "c", "d", "e"):
        bits = h.frame_bits(dark, variant)
        absolute = sum((bits >> (2 * i)) & 1 for i in range(16))
        relative = sum((bits >> (2 * i + 1)) & 1 for i in range(16))
        assert absolute == 0
        assert 6 <= relative <= 10, f"variant {variant}: {relative} of 16"
    assert h.frame_bits(dark, "a") == 0  # the entropy collapse v2b/v2c fix


@pytest.mark.parametrize("variant", ["b", "c", "d", "e"])
def test_brightness_flips_absolute_bits_only(variant):
    g = RNG.integers(60, 120, (32, 32), dtype=np.uint8)
    bright = np.clip(g.astype(int) + 70, 0, 255).astype(np.uint8)
    before, after = h.frame_bits(g, variant), h.frame_bits(bright, variant)
    rel = int("".join("10" * 16), 2)  # mask of odd (relative) bit positions
    assert (before ^ after) & ~rel & (2**32 - 1)  # absolute bits moved
    assert (before ^ after) & rel == 0  # relative order unchanged by a uniform shift


def test_buckets_majority_tie_and_empty():
    pts = [0.0, 0.5, 2.0]  # bucket 0 gets two frames, bucket 1 one, rest empty
    words, counts = h.buckets(pts, [0b1, 0b10, 0b11], t0=0.0)
    assert counts == [2, 1, 0, 0, 0, 0, 0, 0]
    assert words[0] == 0b11  # each bit set in 1 of 2 frames: tie rounds up
    assert words[1] == 0b11 and words[2:] == [0] * 6


def test_bucket_edges_are_exact():
    # 1.25 s is not exact in binary; a frame at exactly 1.25 s must open bucket 1.
    _, counts = h.buckets([1.249999, 1.25, 9.9999], [1, 1, 1], t0=0.0)
    assert counts == [1, 1, 0, 0, 0, 0, 0, 1]
    _, counts = h.buckets([10.0, -0.1], [1, 1], t0=0.0)
    assert counts == [0] * 8  # outside the segment is ignored


def test_digest_round_trip_and_distance():
    words = [int(x) for x in RNG.integers(0, 2**32, 8, dtype=np.uint64)]
    d = h.digest(words)
    assert len(d) == 66 and h.words_of(d) == words
    flipped = h.digest([words[0] ^ 0b111] + words[1:])
    assert h.bucket_distances(d, flipped) == [3, 0, 0, 0, 0, 0, 0, 0]
    assert h.hamming(d, flipped) == 3


@pytest.mark.parametrize("variant", ["d", "e"])
def test_letterbox_bars_add_no_relative_bits(variant):
    g = np.zeros((32, 32), np.uint8)
    g[8:24] = RNG.integers(40, 200, (16, 32), dtype=np.uint8)  # picture only in middle rows
    bits = h.frame_bits(g, variant)
    bar_blocks = [*range(0, 4), *range(12, 16)]
    assert all((bits >> (2 * i + 1)) & 1 == 0 for i in bar_blocks)


def test_unknown_variant_rejected():
    with pytest.raises(ValueError):
        h.frame_bits(np.zeros((32, 32), np.uint8), "z")


@needs_ffmpeg
@pytest.mark.parametrize("variant", h.VARIANTS)
def test_reencode_stays_close(clip20, tmp_path, variant):
    copy = tmp_path / "crf28.mp4"
    _ffmpeg("-i", str(clip20), "-c:v", "libx264", "-crf", "28", str(copy))
    a, _ = h.segment_digest(str(clip20), variant)
    b, _ = h.segment_digest(str(copy), variant)
    assert h.hamming(a, b) <= 16, h.bucket_distances(a, b)


@needs_ffmpeg
@pytest.mark.parametrize("variant", h.VARIANTS)
def test_trimmed_copy_realigns(clip20, tmp_path, variant):
    """Buckets of a copy trimmed by 5 s and re-encoded match the original at offset 5 s."""
    trimmed = tmp_path / "trim.mp4"
    _ffmpeg("-ss", "5", "-i", str(clip20), "-c:v", "libx264", "-crf", "23", str(trimmed))
    pts_o, bits_o = h.frame_track(str(clip20), variant)
    pts_t, bits_t = h.frame_track(str(trimmed), variant)
    orig, _ = h.buckets(pts_o, bits_o, t0=pts_o[0] + 5.0)
    trim, _ = h.buckets(pts_t, bits_t, t0=pts_t[0])
    dist = h.bucket_distances(h.digest(orig), h.digest(trim))
    assert sum(dist) <= 16, dist
    # and the trimmed copy is far from a wrong alignment
    wrong, _ = h.buckets(pts_o, bits_o, t0=pts_o[0])
    assert h.hamming(h.digest(wrong), h.digest(trim)) > sum(dist) + 16

import shutil
import subprocess

import numpy as np
import pytest
from conftest import clip_path

from k2a import hash_v2
from k2a import hash_v3 as h
from k2a.video import iter_frames

RNG = np.random.default_rng(11)
NORM_STILL = [v for v in h.VARIANTS if v.startswith("norm.") and v not in h.MOTION]


def _pts(n: int, step: float = 1 / 30) -> list[float]:
    return [i * step for i in range(n)]


def _letterbox(g: np.ndarray) -> np.ndarray:
    g = g.copy()
    g[:6], g[-6:] = 0, 0  # top and bottom bars
    return g


def _anchors_hold(frames) -> None:
    for g in frames:
        assert h.frame_bits(g, None, "raw.128.nb.x") == hash_v2.frame_bits(g, "d")
        assert h.frame_bits(g, None, "raw.128.nb.full") == hash_v2.frame_bits(g, "e")
    fast = h.track_bits(frames, _pts(len(frames)), ["raw.128.nb.x", "raw.128.nb.full"])
    assert fast["raw.128.nb.x"] == [hash_v2.frame_bits(g, "d") for g in frames]
    assert fast["raw.128.nb.full"] == [hash_v2.frame_bits(g, "e") for g in frames]


def test_grid_is_48_plus_dct():
    assert len(h.VARIANTS) == len(set(h.VARIANTS)) == 49
    assert h.VARIANTS[-1] == "dct" and h.VARIANTS[0] == "raw.128.nb.x"
    assert len(h.MOTION) == 36 and all(v.split(".")[2].startswith("mo") for v in h.MOTION)


def test_anchors_equal_v2_on_random_and_letterbox_frames():
    frames = list(RNG.integers(0, 256, (300, 32, 32), dtype=np.uint8))
    frames += [_letterbox(g) for g in frames[:50]]
    frames += list(RNG.integers(0, 40, (50, 32, 32), dtype=np.uint8))  # dark
    _anchors_hold(frames)


def test_anchors_equal_v2_on_real_frames(require_clip):
    path = require_clip(clip_path("Shoplifting", "Shoplifting003_x264.mp4"))
    frames = []
    for t, g in iter_frames(path):
        if t > 2.0:
            break
        frames.append(g)
    assert len(frames) > 20
    _anchors_hold(frames)


def test_track_bits_equals_frame_bits_for_every_variant():
    frames = list(RNG.integers(0, 256, (50, 32, 32), dtype=np.uint8))
    frames[10] = np.full((32, 32), 90, dtype=np.uint8)  # flat
    frames[20] = frames[19].copy()  # repeated
    frames[30] = _letterbox(frames[30])
    frames[40] = RNG.integers(0, 30, (32, 32), dtype=np.uint8)  # dark
    pts = np.cumsum(RNG.uniform(0.05, 0.3, len(frames))).tolist()  # irregular frame times
    ref = h.reference_index(pts)
    assert (ref[:3] == -1).all() and ref.max() >= 0
    fast = h.track_bits(frames, pts)
    assert set(fast) == set(h.VARIANTS)
    for v in h.VARIANTS:
        prevs = [frames[r] if r >= 0 else None for r in ref]
        slow = [h.frame_bits(g, p, v) for g, p in zip(frames, prevs, strict=True)]
        assert fast[v] == slow, v
        assert all(type(b) is int and 0 <= b < 2**32 for b in fast[v])


def _motion_bits(bits: int) -> list[int]:
    return [(bits >> (2 * i + 1)) & 1 for i in range(16)]


def test_motion_bits():
    a = RNG.integers(10, 240, (32, 32), dtype=np.uint8)
    b = a.copy()
    b[8:16, 16:24] += 3  # block 6 (row 1, column 2): its level rises by exactly 3
    fast = h.track_bits([a, a.copy(), b], [0.0, 0.5, 1.0])  # each frame's reference: the one before
    near = h.track_bits([a, a.copy(), b], [0.0, 0.2, 0.4])  # within MOTION_LAG_S: no reference
    for v in h.MOTION:
        assert all(_motion_bits(x) == [0] * 16 for x in near[v]), v
        assert _motion_bits(h.frame_bits(a, None, v)) == [0] * 16, v
        assert _motion_bits(fast[v][0]) == [0] * 16, v  # no previous frame
        assert _motion_bits(fast[v][1]) == [0] * 16, v  # identical to its predecessor
        if v.startswith("raw."):
            expected = [int(i == 6 and v.split(".")[2] != "mo4") for i in range(16)]
            assert _motion_bits(fast[v][2]) == expected, v
            assert _motion_bits(h.frame_bits(b, a, v)) == expected, v


def test_norm_flat_frame_is_all_zero():
    near_flat = np.full((32, 32), 100, dtype=np.uint8)
    near_flat.flat[:10] = 200  # under 2 % of the pixels: p98 - p2 == 0
    for g in (np.full((32, 32), 77, dtype=np.uint8), near_flat):
        assert h._frame_levels(g, "norm", "full").tolist() == [0.0] * 16
        for v in NORM_STILL:
            assert h.frame_bits(g, None, v) == 0, v  # 0 >= 128, 0 > 0 and 0 > 0 are all false
    assert (
        h.frame_bits(near_flat, None, "raw.mean.nb.full") != 0
    )  # raw still sees the bright corner


def test_norm_is_gain_offset_invariant():
    def frame():
        # Even values, and 40 pixels at each extreme, so p2 and p98 hit exact pixel values
        # (order statistics 20/21 and 1002/1003 tie) and g * 0.5 + 10 stays an exact integer.
        g = RNG.integers(11, 115, 1024) * 2
        g[RNG.permutation(1024)[:80]] = [20] * 40 + [230] * 40
        return g.reshape(32, 32).astype(np.uint8)

    for _ in range(20):
        g, prev = frame(), frame()
        g2, prev2 = (g // 2 + 10).astype(np.uint8), (prev // 2 + 10).astype(np.uint8)
        for pattern in h.PATTERNS:
            levels = h._frame_levels(g, "norm", pattern)
            assert np.array_equal(levels, h._frame_levels(g2, "norm", pattern))
        for v in h.VARIANTS:
            if v.startswith("norm."):
                assert h.frame_bits(g, prev, v) == h.frame_bits(g2, prev2, v), v


def test_dct_gradients_and_constant():
    # Every row of a horizontal ramp is the same, so D[r, c] = 0 for r >= 1, and a linear
    # ramp has zero even DCT terms. Of the 32 zig-zag coefficients only (0,1), (0,3), (0,5),
    # (0,7) are nonzero: zig-zag positions 0, 5, 14 and 27. The median of 28 zeros and 4
    # others is 0. A falling ramp makes the odd terms positive (each odd cosine starts at +1
    # where the ramp is high), so exactly those four bits are set; a rising ramp makes them
    # negative, so no bit is set. A falling vertical ramp moves them to (1,0), (3,0), (5,0)
    # (positions 1, 8, 19; (7,0) is past the 32 kept).
    falling = np.tile(248 - 8 * np.arange(32), (32, 1)).astype(np.uint8)
    assert h.frame_bits(falling, None, "dct") == (1 << 0) | (1 << 5) | (1 << 14) | (1 << 27)
    assert h.frame_bits(falling[:, ::-1].copy(), None, "dct") == 0
    assert h.frame_bits(falling.T.copy(), None, "dct") == (1 << 1) | (1 << 8) | (1 << 19)
    assert h.frame_bits(np.full((32, 32), 123, dtype=np.uint8), None, "dct") == 0
    assert h.track_bits([falling, falling.T.copy()], [0.0, 0.04], ["dct"]) == {
        "dct": [(1 << 0) | (1 << 5) | (1 << 14) | (1 << 27), (1 << 1) | (1 << 8) | (1 << 19)]
    }


def test_deterministic():
    frames = list(RNG.integers(0, 256, (20, 32, 32), dtype=np.uint8))
    assert h.track_bits(frames, _pts(20)) == h.track_bits([g.copy() for g in frames], _pts(20))
    for v in h.VARIANTS:
        assert h.frame_bits(frames[1], frames[0], v) == h.frame_bits(
            frames[1].copy(), frames[0].copy(), v
        )


def test_rejects_bad_input():
    g = np.zeros((32, 32), dtype=np.uint8)
    with pytest.raises(ValueError, match="unknown variant"):
        h.frame_bits(g, None, "d")
    with pytest.raises(ValueError, match="unknown variant"):
        h.track_bits([g], [0.0], ["raw.128.nb.x", "nope"])
    with pytest.raises(ValueError, match="32x32"):
        h.frame_bits(np.zeros((32, 31), dtype=np.uint8), None, "dct")
    with pytest.raises(ValueError, match="32x32"):
        h.frame_bits(g, np.zeros((16, 16), dtype=np.uint8), "raw.128.mo1.x")
    with pytest.raises(ValueError, match="32x32"):
        h.track_bits([np.zeros((16, 16), dtype=np.uint8)], [0.0])
    assert h.track_bits([], [], ["dct", "norm.mean.mo2.plus"]) == {
        "dct": [],
        "norm.mean.mo2.plus": [],
    }


def test_reference_index_is_the_latest_frame_at_least_the_lag_earlier():
    assert h.MOTION_LAG_S == 0.5
    assert h.reference_index([0.0, 0.2, 0.5, 0.6, 1.2]).tolist() == [-1, -1, 0, 0, 3]
    assert h.reference_index([]).tolist() == []
    with pytest.raises(ValueError, match="decrease"):
        h.reference_index([0.0, 1.0, 0.9])
    with pytest.raises(ValueError, match="length"):
        h.track_bits([np.zeros((32, 32), dtype=np.uint8)], [])


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_frame_track_and_segment_digest_use_the_system_variant(tmp_path):
    path = str(tmp_path / "clip.mp4")
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "mandelbrot=size=160x120:rate=15",
         "-t", "12", "-c:v", "libx264", "-pix_fmt", "yuv420p", path],
        check=True, timeout=120,
    )  # fmt: skip
    assert h.DEFAULT_VARIANT == "norm.128.nb.plus" and h.DEFAULT_VARIANT not in h.MOTION
    frames = list(iter_frames(path))
    head_pts, head_bits = h.frame_track(path, until=2.0)
    assert head_pts == [t for t, _ in frames if t <= 2.0] and len(head_pts) == 31
    assert head_bits == [h.frame_bits(g, None, h.DEFAULT_VARIANT) for _, g in frames[:31]]
    pts, bits = h.frame_track(path)
    assert len(pts) == len(frames) == 180 and pts[:31] == head_pts
    assert h.segment_digest(path)[0] == hash_v2.digest(hash_v2.buckets(pts, bits, pts[0])[0])


def test_track_bits_needs_ordered_times_only_for_motion_variants():
    """Review fix: describe() must not newly fail on out-of-order frame times for the system
    variant, which reads no reference frame; a motion variant still refuses them."""
    frames = list(RNG.integers(0, 256, (3, 32, 32), dtype=np.uint8))
    pts = [0.0, 1.0, 0.9]
    out = h.track_bits(frames, pts, [h.DEFAULT_VARIANT])
    assert out[h.DEFAULT_VARIANT] == [h.frame_bits(g, None, h.DEFAULT_VARIANT) for g in frames]
    with pytest.raises(ValueError, match="decrease"):
        h.track_bits(frames, pts, ["norm.128.mo2.plus"])

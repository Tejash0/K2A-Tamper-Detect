import shutil
import subprocess

import numpy as np
import pytest

from k2a.video import VideoError, iter_frames

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")


def _make_clip(path, seconds=3, fps=10):
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=320x240:rate={fps}:duration={seconds}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )


def test_frames_are_timestamped_32x32_in_order(tmp_path):
    clip = tmp_path / "c.mp4"
    _make_clip(clip)
    frames = list(iter_frames(str(clip)))
    assert len(frames) == 30
    pts = [t for t, _ in frames]
    assert pts == sorted(pts) and pts[0] == pytest.approx(0.0, abs=1e-6)
    assert pts[-1] == pytest.approx(2.9, abs=1e-6)
    assert all(g.shape == (32, 32) and g.dtype == np.uint8 for _, g in frames)


def test_rejects_non_video(tmp_path):
    bad = tmp_path / "x.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(VideoError):
        list(iter_frames(str(bad)))

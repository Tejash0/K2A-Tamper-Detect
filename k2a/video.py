"""The single video decoder for K2A v2: timestamped 32x32 grayscale frames.

PyAV is used instead of OpenCV because v2 buckets frames by presentation time,
and OpenCV's position properties are unreliable for variable-frame-rate files.
"""

from collections.abc import Iterator

import av
import cv2
import numpy as np

SIZE = 32


class VideoError(ValueError):
    """The file cannot be decoded into timestamped frames."""


def iter_frames(path: str) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (pts_seconds, gray 32x32 uint8) for every decoded frame, in order."""
    try:
        container = av.open(path)
    except av.FFmpegError as e:
        raise VideoError(f"cannot open {path}: {e}") from e
    with container:
        if not container.streams.video:
            raise VideoError(f"no video stream in {path}")
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        try:
            for frame in container.decode(stream):
                if frame.time is None:
                    raise VideoError(f"frame without timestamp in {path}")
                luma = frame.to_ndarray(format="gray")
                yield frame.time, cv2.resize(luma, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        except av.FFmpegError as e:
            raise VideoError(f"decode failed in {path}: {e}") from e

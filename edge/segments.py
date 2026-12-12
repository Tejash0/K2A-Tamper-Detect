"""Turn one closed segment file into the fields of its evidence row."""

import hashlib
from dataclasses import dataclass
from statistics import median

from k2a import hash_v2


@dataclass(frozen=True)
class Described:
    start_ms: int
    duration_ms: int
    sha256: str
    k2a: str


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "0x" + h.hexdigest()


def describe(
    path: str, start_s: float | None, end_s: float, variant: str = hash_v2.DEFAULT_VARIANT
) -> Described:
    """Hash the written file exactly as a verifier will, and fix its wall-clock span.

    start_s is None for the first segment of an ffmpeg run (ffmpeg reports 0
    there); its start is then its end minus its decoded length, one frame
    interval included.
    """
    pts, bits = hash_v2.frame_track(path, variant)
    if not pts:
        raise ValueError(f"no frames decoded from {path}")
    words, _ = hash_v2.buckets(pts, bits, pts[0])
    end_ms = round(end_s * 1000)
    if start_s is not None:
        start_ms = round(start_s * 1000)
    else:
        step = median(b - a for a, b in zip(pts, pts[1:], strict=False)) if len(pts) > 1 else 0.0
        start_ms = end_ms - round((pts[-1] - pts[0] + step) * 1000)
    if end_ms <= start_ms:
        raise ValueError(f"segment {path} has no duration ({start_ms}..{end_ms})")
    return Described(start_ms, end_ms - start_ms, sha256_file(path), hash_v2.digest(words))

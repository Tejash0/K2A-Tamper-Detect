"""k2a.hash_v1 must reproduce paper 1's published digests byte for byte."""

import hashlib

import pytest
from conftest import clip_path, golden_rows

from k2a.hash_v1 import compute_video_k2a_hash

ROWS = golden_rows()
# Three small clips from different categories keep the default run fast.
FAST = sorted(ROWS, key=lambda r: float(r["file_size_mb"]))[:3]


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "0x" + h.hexdigest()


def _check(row, require_clip):
    path = require_clip(clip_path(row["category"], row["filename"]))
    assert _sha256(path) == row["sha256_original"], "clip file differs from the published one"
    assert compute_video_k2a_hash(path) == row["k2a_original"]


def test_golden_has_60_rows():
    assert len(ROWS) == 60


@pytest.mark.parametrize("row", FAST, ids=lambda r: r["filename"])
def test_v1_reproduces_fast(row, require_clip):
    _check(row, require_clip)


@pytest.mark.slow
@pytest.mark.parametrize("row", ROWS, ids=lambda r: r["filename"])
def test_v1_reproduces_all(row, require_clip):
    _check(row, require_clip)

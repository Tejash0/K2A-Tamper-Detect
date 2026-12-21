"""The brightness note (k2a/note.py)."""

import numpy as np
import pytest

from k2a import note


def test_areas_are_read_row_by_row():
    gray = np.zeros((32, 32), dtype=np.uint8)
    gray[:8, 8:16] = 200  # first row of areas, second column
    gray[24:, :8] = 40  # last row, first column
    lv = note.levels(gray)
    assert lv.shape == (note.AREAS,) and lv[1] == 200 and lv[12] == 40 and lv.sum() == 240


def test_each_bucket_holds_its_own_mean_and_an_empty_one_is_zero():
    pts = [5.0 + i / 10 for i in range(100)]  # anchored at the first frame, not at 0
    grays = [np.full((32, 32), 10 * int((i / 10) // 1.25) + i % 2, np.uint8) for i in range(100)]
    data = note.note(pts, grays)
    assert len(data) == note.BYTES == 128
    assert np.abs(note.unpack(data).mean(1) - [10 * k + 0.5 for k in range(8)]).max() <= 0.5
    short = note.unpack(note.note(pts[:50], grays[:50]))  # 5 s: four buckets
    assert short[3].any() and not short[4:].any()


def test_frames_past_the_segment_are_ignored():
    pts = [i / 10 for i in range(120)]
    grays = [np.full((32, 32), 50 if i < 100 else 250, np.uint8) for i in range(120)]
    assert set(note.note(pts, grays)) == {50}


def test_a_note_of_another_size_is_refused():
    with pytest.raises(ValueError, match="128 bytes"):
        note.unpack(b"\0" * 64)

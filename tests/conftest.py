import csv
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_VIDEOS = os.path.join(ROOT, "test_videos")
RESULTS_CSV = os.path.join(ROOT, "experiments", "results.csv")
# results.csv names the category "Normal"; its folder carries the UCF-Crime long name.
FOLDER = {"Normal": "Normal_Videos_for_Event_Recognition"}


def clip_path(category: str, filename: str) -> str:
    return os.path.join(TEST_VIDEOS, FOLDER.get(category, category), filename)


def golden_rows() -> list[dict]:
    with open(RESULTS_CSV, newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def require_clip():
    def _require(path: str) -> str:
        if not os.path.exists(path):
            pytest.skip(f"test clip not present: {path}")
        return path

    return _require

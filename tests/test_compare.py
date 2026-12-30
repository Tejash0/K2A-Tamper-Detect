"""experiments/compare.py against the imagehash library, scipy and search.py."""

import os
import sys

import imagehash
import numpy as np
import pytest
import scipy.fft
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "experiments"))
import compare as c  # noqa: E402
import search as s  # noqa: E402


@pytest.fixture(autouse=True)
def long_part(monkeypatch):
    for part, seconds in c.LONG.items():
        monkeypatch.setitem(s.PARTS, part, seconds)


def frames(n: int, size: int = 64, seed: int = 1) -> np.ndarray:
    """Smooth random pictures that change slowly, like a camera's."""
    rng = np.random.default_rng(seed)
    small = rng.uniform(0, 255, (2, 9, 9))
    x = np.linspace(0, 1, n)[:, None, None]
    mixed = small[0] * (1 - x) + small[1] * x + rng.normal(0, 4, (n, 9, 9))
    big = [Image.fromarray(m.astype(np.float32)).resize((size, size)) for m in mixed]
    return np.clip(np.stack(big), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("n", [4, 5, 8, 11, 16])
@pytest.mark.parametrize("method", ["ahash", "dhash", "phash", "whash"])
def test_frame_bits_are_the_librarys(method, n):
    if n not in c.SIDES[method]:
        pytest.skip("not a setting")
    library = {
        "ahash": imagehash.average_hash,
        "dhash": imagehash.dhash,
        "phash": imagehash.phash,
        "whash": imagehash.whash,
    }[method]
    g = frames(40)
    expected = np.stack([library(Image.fromarray(x), hash_size=n).hash.ravel() for x in g])
    same = (c.frame_bits(method, g, n) == expected).mean()
    # The wavelet library's float noise decides ties at the median.
    assert same > 0.995 if method == "whash" else same == 1


def test_middle_frame_is_the_searchs_phash_512():
    t = np.sort(np.random.default_rng(2).integers(0, 10_000_000, 290))
    t -= t[0]
    g = frames(290)
    codes = c.frame_codes(t, c.frame_bits("phash", g, 8), "1.25")
    np.testing.assert_array_equal(codes >> 5 & 1, s.phash_codes(t, g)[0] >> 4 & 1)


def test_vote_and_weight():
    t = np.arange(10) * 1_000_000
    bits = np.zeros((10, 2), bool)
    bits[[0, 1], 0] = True  # part 0 holds the frames at 0, 1 and 2 s
    code = c.frame_codes(t, bits, "2.5")[0]
    assert (code[0] >> 4 & 1).tolist() == [1, 0]
    assert (code[0] & 15).tolist() == [5, 15]  # 15 * |2 * 2/3 - 1|


def test_cube_is_the_3d_dct():
    g = frames(64, 32)
    t = (np.arange(64) * 2 + 1) * 10_000  # the middles of 64 equal steps: no interpolation
    full = scipy.fft.dctn(g.astype(float))[1:5, 1:5, 1:5].ravel()
    np.testing.assert_array_equal(c.cube_bits(t, g, 0, 1_280_000, 4), full > np.median(full))


def test_sizes():
    for method in c.SIDES:
        power = 3 if method == "dct3" else 2
        got = [n**power * len(s.part_edges(part, 0)[0]) for n, part in c.settings(method)]
        assert max(got) <= 2048
        assert all(s.inside(part, 0, False).any() for _, part in c.settings(method))


def test_choose_takes_the_qualified_setting_with_the_most_edits():
    def row(name, bits, copies, edits, t="5"):
        counts = {f"{x}_count": n for xs, n in ((s.HONEST, copies), (s.EDITS, edits)) for x in xs}
        totals = {f"{x}_total": 100 for x in (*s.HONEST, *s.EDITS)}
        return {"name": name, "bits": bits, "t": t} | counts | totals

    today = row("today", 256, 80, 10)
    rows = [
        row("few copies", 256, 81, 90),  # under today's 80 + 2
        row("good", 512, 85, 30),
        row("fewer edits", 512, 95, 20),
        row("no limit", 512, 99, 99, t=""),
        row("big", 1024, 85, 40),
    ]
    got = {most: c.choose(rows, today, most) for most in (128, 256, 512, 1024)}
    assert got[128] is None
    names = {most: (x[0]["name"], x[1]) for most, x in got.items() if x}
    assert names == {256: ("few copies", False), 512: ("good", True), 1024: ("big", True)}

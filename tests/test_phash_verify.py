"""experiments/phash_verify.py: verify.py's matcher with pHash-512 and the weighted vote."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "experiments"))
import compare as c  # noqa: E402
import phash_verify as p  # noqa: E402
import search as s  # noqa: E402

from server import verify  # noqa: E402

T0 = 1_700_000_000_000  # ms
FPS = 20


def recording(seconds: int, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Frame times and 64 bits per frame that drift slowly, some of them undecided."""
    rng = np.random.default_rng(seed)
    n = seconds * FPS
    knots = np.arange(0, n + 25, 25)
    slow = rng.normal(0, 1, (len(knots), 64))
    level = np.stack([np.interp(np.arange(n), knots, x) for x in slow.T], 1)
    return np.arange(n) / FPS, level + rng.normal(0, 0.1, (n, 64)) > 0


def archive(t: np.ndarray, bits: np.ndarray, camera: str = "0x" + "11" * 32) -> list:
    rows = []
    for i in range(len(t) // (10 * FPS)):
        at = slice(i * 10 * FPS, (i + 1) * 10 * FPS)
        dig = p.digest(t[at], p.pack(bits[at]))
        sha = f"0x{i:064x}"
        rows.append(p.P.Candidate(camera, i + 1, dig, "chain", T0 + i * 10_000, 10_000, sha, 0))
    return rows


def test_hash_and_distance_equal_the_hash_test():
    t, a = recording(10)
    _, noise = recording(10, seed=2)
    b = np.where(np.random.default_rng(3).random(a.shape) < 0.2, noise, a)
    code = [c.frame_codes(s.micros(t), x, "1.25")[0] for x in (a, b)]
    words = p.words_of(p.digest(t, p.pack(a)))
    want = [[w >> i & 1 for i in range(64)] for w in words]
    assert np.array_equal(want, code[0] >> 4 & 1)
    (row,) = archive(t, a)
    tr = p.P._Track(t, p.pack(b))
    walk = p.P._walk(tr, p.P._Rows([row], [T0], 10_000), T0 * 1000, p.P._Work())
    assert [x.dist for x in walk] == s.part_distances(*code, "weighted").tolist()
    assert sum(x.dist for x in walk) > 0


def test_a_copy_is_found_at_its_time_and_other_footage_is_not():
    t, bits = recording(60)
    rows = archive(t, bits)
    cut = slice(round(13.4 * FPS), round(38.4 * FPS))
    d = p.P.match(t[cut] - t[cut][0], p.pack(bits[cut]), rows)
    assert d.verdict == "content_match"
    assert {x.seq for x in d.spans if x.type in ("matched", "partial")} == {2, 3, 4}
    whole = next(x for x in d.spans if x.seq == 3)
    assert whole.type == "matched" and abs(whole.offset_s - 6.6) < 0.1
    t2, other = recording(30, seed=9)
    assert p.P.match(t2, p.pack(other), rows).verdict == "no_match"


def test_replaced_footage_is_an_edit():
    t, bits = recording(60)
    mixed = bits.copy()
    mixed[20 * FPS : 30 * FPS] = recording(10, seed=9)[1]
    assert p.P.match(t, p.pack(mixed), archive(t, bits)).verdict == "edited"


def test_a_changed_verifier_is_refused():
    with open(verify.__file__) as f:
        source = f.read()
    with pytest.raises(SystemExit, match="has changed"):
        p.matcher_source(source.replace("up, n = tr.words(starts)", "up, m = tr.words(starts)"))
    with pytest.raises(SystemExit, match="MATCH_BITS"):
        p.matcher_source(source.replace("MATCH_BITS = 2\n", "MATCH_BITS = limit()\n"))


def test_the_system_matcher_is_unchanged():
    assert (verify.MATCH_BITS, len(verify._BITS), len(p.P._BITS)) == (2, 32, 64)
    assert p.P.NEAR_BITS == p.SETTINGS["MATCH_BITS"] + p.SETTINGS["AMBIGUOUS_BITS"]


def test_interval_is_around_the_mean():
    low, high = p.interval(np.array([0.0, 1.0] * 50))
    assert 0.3 < low < 0.5 < high < 0.7

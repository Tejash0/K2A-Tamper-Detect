"""experiments/search_select4.py: finding double videos, and which clip of a pair is dropped."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "experiments"))
import search_select4 as s  # noqa: E402

A, B, C, OLD = ("Abuse", "a.mp4"), ("Abuse", "b.mp4"), ("Arson", "a.mp4"), ("Abuse", "old.mp4")


def test_likeness_finds_a_shifted_copy_and_ignores_plain_frames():
    rng = np.random.default_rng(1)
    film = rng.integers(0, 256, (60, 32, 32))
    copy = np.concatenate([rng.integers(0, 256, (7, 32, 32)), film[20:35] * 0.5 + 40])
    score, i, j = s.likeness(s.unit(film), s.unit(copy))
    assert score == pytest.approx(1, abs=1e-5) and i - j == 13
    assert s.likeness(s.unit(film), s.unit(rng.integers(0, 256, (40, 32, 32))))[0] < 0.2
    plain = s.unit(np.full((30, 32, 32), 9) + rng.integers(0, 3, (30, 32, 32)))
    assert s.likeness(plain, plain)[0] == 0
    assert s.likeness(s.unit(film), s.unit(film[: s.WINDOW - 1]))[0] == -1


def test_drop():
    assert s.drop([A, B, C], []) == {}
    assert s.drop([C, B, A], [(C, A, "x"), (A, B, "y")]) == {C: (A, "x"), B: (A, "y")}
    # A goes because of a used clip, so B, which is only like A, stays.
    assert s.drop([A, B], [(A, OLD, "x"), (A, B, "y")]) == {A: (OLD, "x")}
    # B is dropped for A, so C, which is only like B, stays.
    assert s.drop([A, B, C], [(A, B, "x"), (B, C, "y")]) == {B: (A, "x")}


def test_write_never_replaces_a_set_and_drops_the_judged_clip(tmp_path, monkeypatch):
    for name in ("MANIFEST", "DROPPED"):
        monkeypatch.setattr(s, name, str(tmp_path / f"{name}.csv"))
    monkeypatch.setattr(s, "SCREEN", str(tmp_path))
    monkeypatch.setattr(s, "path_of", lambda clip: __file__)
    monkeypatch.setattr(s, "clip_lists", lambda: ({A: 30.0, B: 25.0}, [OLD]))
    header = "pair,score,category,filename,at_s,twin_category,twin,twin_at_s\n"
    pairs = "1,0.99,Abuse,a.mp4,0,Abuse,b.mp4,0\n2,0.9,Abuse,b.mp4,0,Abuse,old.mp4,0\n"
    (tmp_path / "pairs.csv").write_text(header + pairs)
    (tmp_path / "same.csv").write_text("pair,reason\n2,same camera\n")
    s.write()
    assert [r["filename"] for r in s.read_csv(s.MANIFEST)] == ["a.mp4"]
    (gone,) = s.read_csv(s.DROPPED)
    assert (gone["filename"], gone["twin"], gone["reason"]) == ("b.mp4", "old.mp4", "same camera")
    with pytest.raises(SystemExit, match="never replaced"):
        s.write()

"""experiments/search_prepare.py: stored frames, stopping and resuming, and the drawn edits."""

import csv
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from k2a.video import iter_frames

EXPERIMENTS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "experiments")
sys.path.insert(0, EXPERIMENTS)
import harness  # noqa: E402
import search_prepare as sp  # noqa: E402
from search import micros, splice  # noqa: E402

CLIPS = {"a.mp4": "160x120:rate=10:duration=25", "b.mp4": "352x198:rate=25:duration=21"}


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    """Two clips of two full segments and a partial one, of different size and frame rate, with
    their manifest and one finished run in out/."""
    root = tmp_path_factory.mktemp("work")
    (root / "videos" / "A").mkdir(parents=True)
    with open(root / "manifest.csv", "w", newline="") as f:
        rows = csv.writer(f)
        rows.writerow(("category", "filename", "sha256"))
        for name, spec in CLIPS.items():
            path = str(root / "videos" / "A" / name)
            harness._ffmpeg(["-f", "lavfi", "-i", f"testsrc2=size={spec}", *sp.X264, path])
            rows.writerow(("A", name, harness._sha(path)))
    done = subprocess.run(command(root, "out"), capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    return root


def command(root: Path, out: str, *more: str) -> list[str]:
    """The real program, with harness.py's cache inside root."""
    code = (
        f"import sys; sys.path.insert(0, {EXPERIMENTS!r}); import harness, search_prepare;"
        f"harness.CACHE = {str(root / 'cache')!r}; search_prepare.main()"
    )
    return [sys.executable, "-c", code, "--manifest", str(root / "manifest.csv"),
            "--videos", str(root / "videos"), "--out", str(root / out), "--workers", "2",
            *more]  # fmt: skip


def run(root: Path, out: str, *more: str) -> subprocess.CompletedProcess:
    return subprocess.run(command(root, out, *more), capture_output=True, text=True, timeout=120)


def files(out: Path) -> dict[str, tuple[int, int]]:
    return {str(p): (p.stat().st_mtime_ns, p.stat().st_ino) for p in out.rglob("*.npz")}


def shas(out: Path) -> list[str]:
    return [e["sha256"] for e in json.loads((out / "index.json").read_text())["entries"]]


def test_frames_equal_iter_frames(work):
    for name, n in (("a.mp4", 250), ("b.mp4", 525)):
        path = str(work / "videos" / "A" / name)
        pts, g32, g64 = sp.frames(path)
        want = list(iter_frames(path))
        assert pts.tolist() == [t for t, _ in want]
        assert np.array_equal(g32, np.stack([g for _, g in want]))
        assert g64.shape == (n, 64, 64) and g64.dtype == np.uint8


def test_index_and_files(work):
    index = json.loads((work / "out" / "index.json").read_text())
    assert list(index) == [
        "entries", "clips", "without_segments", "complete", "search_prepare.py", "versions",
    ]  # fmt: skip
    assert (index["clips"], index["without_segments"], index["complete"]) == (2, [], True)
    assert index["search_prepare.py"] == harness._sha(sp.__file__)
    assert {"ffmpeg", "x264", "PyAV", "OpenCV", "NumPy"} <= set(index["versions"])
    order = [(e["source"], e["clip"], e["segments"]) for e in index["entries"]]
    assert order == [(s, c, [0, 1]) for s in harness.SOURCES for c in CLIPS]
    for e in index["entries"]:
        assert list(e) == ["source", "category", "clip", "segments", "file", "sha256"]
        assert e["sha256"] == harness._sha(e["file"])
        extra = {"bright", "darken", "overlay"} if e["source"] == "original" else set()
        conditions = {"orig", "crf23", "crf28", "half", "heavy", "fps15"} | extra
        with np.load(e["file"]) as z:
            assert set(z.files) == {"segments"} | {
                f"s{i}_{c}_{k}" for i in (0, 1) for c in conditions for k in ("pts", "g32", "g64")
            }
            assert len(z["s0_orig_pts"]) == {"a.mp4": 100, "b.mp4": 250}[e["clip"]]
            assert len(z["s0_fps15_pts"]) == 150
    edits = json.loads((work / "out" / "edits.json").read_text())
    assert len(edits["edits"]) + sum(edits["segments_without_edit"].values()) == 3 * 2 * 2 * 3


def test_a_finished_run_is_not_repeated(work):
    out = work / "out"
    before = files(out), [(out / n).read_bytes() for n in ("index.json", "edits.json")]
    assert run(work, "out").returncode == 0
    assert (files(out), [(out / n).read_bytes() for n in ("index.json", "edits.json")]) == before


def test_part_of_the_clip_list_is_not_complete(work):
    """And a clip without a full segment is named, not counted as missing."""
    lines = (work / "manifest.csv").read_text().splitlines()
    path = str(work / "videos" / "A" / "short.mp4")
    harness._ffmpeg(["-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=4", path])
    longer = work / "longer.csv"
    longer.write_text("\n".join([lines[0], f"A,short.mp4,{harness._sha(path)}", *lines[1:]]) + "\n")
    for more, entries, complete in ((["--clips", "2"], 3, False), ([], 6, True)):
        done = run(work, "longer", "--manifest", str(longer), *more)
        assert done.returncode == 0, done.stderr
        index = json.loads((work / "longer" / "index.json").read_text())
        assert len(index["entries"]) == entries and index["complete"] is complete
        assert index["clips"] == 3 and index["without_segments"] == ["short.mp4"]
    (work / "longer" / "frames" / "lowlight33" / "b.npz").unlink()
    sp.write_lists(harness.select(str(longer), None), str(work / "longer"))
    assert json.loads((work / "longer" / "index.json").read_text())["complete"] is False


def test_frames_need_their_record(work, tmp_path):
    """The record is there before the first frame file; frames without one are refused."""
    made = json.loads((work / "out" / "made_with.json").read_text())
    assert made["search_prepare.py"] == harness._sha(sp.__file__)
    record = (work / "out" / "made_with.json").stat().st_mtime_ns
    assert all(record < t for t, _ in files(work / "out").values())
    rows = harness.select(str(work / "manifest.csv"), None)
    path = tmp_path / "made_with.json"
    sp.check_made_with(rows, str(tmp_path))  # an empty folder gets its record
    path.write_text(json.dumps(made | {"search_prepare.py": "0"}))
    with pytest.raises(SystemExit, match="other search_prepare.py"):
        sp.check_made_with(rows, str(tmp_path))
    first = {k: v for k, v in made.items() if k != "search_prepare.py"}
    path.write_text(json.dumps(first))  # the development folder's record has no program hash
    sp.check_made_with(rows, str(tmp_path))
    assert json.loads(path.read_text()) == first
    path.unlink()
    (tmp_path / "frames" / "original").mkdir(parents=True)
    (tmp_path / "frames" / "original" / "a.npz").write_bytes(b"")
    with pytest.raises(SystemExit, match="frames without made_with.json"):
        sp.check_made_with(rows, str(tmp_path))
    assert not path.exists()


def test_only_the_missing_source_is_made(work, monkeypatch):
    out = work / "out"
    want, before = shas(out), files(out)
    lost = out / "frames" / "lowlight15" / "a.npz"
    lost.unlink()
    monkeypatch.setattr(harness, "CACHE", str(work / "cache"))
    made, cut = [], harness.cut
    monkeypatch.setattr(harness, "cut", lambda src, pre: made.append(pre) or cut(src, pre))
    row = harness.select(str(work / "manifest.csv"), None)[0]
    sp.prepare(row, str(work / "videos"), str(out))
    assert made == [harness.SOURCES["lowlight15"][0]]
    after = files(out)
    assert after.keys() == before.keys()
    assert [k for k in after if after[k] != before[k]] == [str(lost)]
    assert harness._sha(str(lost)) in want


def test_killed_run_resumes_to_the_same_result(work):
    """SIGKILL at the first finished file; its workers must die too, and nothing is made twice."""
    out = work / "killed"
    job = subprocess.Popen(command(work, "killed"), stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 60
    while not files(out) and time.monotonic() < deadline:
        time.sleep(0.005)
    children = Path(f"/proc/{job.pid}/task/{job.pid}/children").read_text().split()
    job.send_signal(signal.SIGKILL)
    job.wait(timeout=10)
    assert len(children) == 2
    while any(os.path.exists(f"/proc/{c}") for c in children) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not any(os.path.exists(f"/proc/{c}") for c in children)
    early = files(out)
    assert 0 < len(early) < 6 and not (out / "index.json").exists()
    rest = {p.replace("/out/", "/killed/") for p in files(work / "out")} - early.keys()
    half = Path(sorted(rest)[0] + ".part")  # a torn file longer than the real one
    half.parent.mkdir(parents=True, exist_ok=True)
    half.write_bytes(b"torn" * 10_000_000)
    done = run(work, "killed")
    assert done.returncode == 0, done.stderr
    assert {k: v for k, v in files(out).items() if k in early} == early
    assert shas(out) == shas(work / "out")
    assert (out / "edits.json").read_bytes() == (work / "out" / "edits.json").read_bytes()
    assert not list(out.rglob("*.part"))


def test_refusals(work):
    lines = (work / "manifest.csv").read_text().splitlines()
    wrong = work / "wrong.csv"
    wrong.write_text("\n".join([lines[0], lines[1][:-4] + "beef", lines[2]]) + "\n")
    got = run(work, "wrong", "--manifest", str(wrong))  # the other clip is still prepared
    assert got.returncode == 1 and "a.mp4 does not have the manifest's sha256" in got.stderr
    assert {Path(p).name for p in files(work / "wrong")} == {"b.npz"}
    assert not (work / "wrong" / "index.json").exists()
    got = run(work, "out", "--manifest", str(wrong))  # another clip list in a used folder
    assert got.returncode == 1 and "other clips" in got.stderr
    made = work / "wrong" / "made_with.json"
    made.write_text(made.read_text().replace(np.__version__, "0.0"))
    got = run(work, "wrong", "--manifest", str(wrong))
    assert got.returncode == 1 and "other versions" in got.stderr


def test_a_cut_off_copy_is_refused(work, tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "CACHE", str(work / "cache"))
    short = str(tmp_path / "short.mp4")
    harness._ffmpeg(["-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=9", short])
    monkeypatch.setattr(harness, "encode", lambda *_: short)
    row = harness.select(str(work / "manifest.csv"), None)[0]
    with pytest.raises(ValueError, match="shorter than its original"):
        sp.prepare(row, str(work / "videos"), str(tmp_path / "out"))
    assert not files(tmp_path)


def test_edits_are_reproducible_inside_the_segment_and_visible():
    t = np.arange(300) / 30
    levels = np.random.default_rng(0).integers(0, 256, (3, 300, 64, 64), dtype=np.uint8)
    tracks = {i: (t, g) for i, g in zip((0, 2, 5), levels, strict=True)}
    for seed in range(50):
        for i in tracks:
            for length in sp.LENGTHS:
                e = sp.draw_edit(random.Random(seed), tracks, i, length)
                assert e == sp.draw_edit(random.Random(seed), tracks, i, length)
                assert e["segment"] == i and e["donor_segment"] in set(tracks) - {i}
                for start in (e["start_s"], e["donor_start_s"]):
                    assert 0 <= start and start + length <= 10
                at, donor_at = splice(micros(t), micros(t), e)
                assert len(at) == length * 30
                assert (np.diff(donor_at) == 1).all() and 0 <= donor_at[0] and donor_at[-1] < 300


@pytest.mark.parametrize("first", [0, 11970])
def test_irregular_times_are_checked_on_the_frames_search_replaces(monkeypatch, first):
    """Frame times on a 90 kHz clock, not evenly spaced. Each picture is its frame's number."""
    ticks = np.random.default_rng(0).integers(1500, 4500, (2, 340)).cumsum(1)
    tracks = {i: ((first + t - t[0]) / 90_000, np.arange(340)) for i, t in enumerate(ticks)}
    seen = []
    monkeypatch.setattr(sp, "visible", lambda old, new: seen.append((old, new)) or True)
    for seed in range(3000):
        e = sp.draw_edit(random.Random(seed), tracks, seed % 2, 0.5)
        want = splice(*(micros(tracks[e[k]][0]) for k in ("segment", "donor_segment")), e)
        assert all(map(np.array_equal, seen.pop(), want)), e


def test_no_edit_without_a_donor_or_a_visible_change():
    t, g = np.arange(300) / 30, np.zeros((300, 64, 64), np.uint8)
    assert sp.draw_edit(random.Random(0), {0: (t, g)}, 0, 1.0) is None
    assert sp.draw_edit(random.Random(0), {0: (t, g), 1: (t, g + 9)}, 0, 1.0) is None
    assert sp.draw_edit(random.Random(0), {0: (t, g), 1: (t, g + 10)}, 0, 1.0)


def test_visible_needs_half_the_frames_and_one_cell():
    old = np.zeros((4, 64, 64), np.uint8)
    new = old.copy()
    new[0, 8:16, 8:16] = 10
    assert not sp.visible(old, new)
    new[1, :8, :8] = 10
    assert sp.visible(old, new)
    new[1, 0, 0] = 9  # the cell's mean falls below 10
    assert not sp.visible(old, new)

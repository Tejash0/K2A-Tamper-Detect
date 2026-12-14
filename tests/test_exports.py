"""Stage 2 gate: every export of one clip verifies as its ground truth says.

experiments/make_exports.py records the clip as the edge does, makes the exports and writes
expected/<name>.json from the edits it applied and the frames it wrote (never from the
matcher). Each export then goes through the server's own steps (server/api.py: an exact
SHA-256 hit is not decoded; otherwise inspect and decide) against every recorded segment of
the clip, and make_exports.check, the oracle, compares the result with the expected file.
The rest tests the ground truth and the oracle themselves, mostly without ffmpeg.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict
from fractions import Fraction
from itertools import accumulate

import pytest
from conftest import clip_path
from server_helpers import assert_partition

from server import verify

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "experiments"))
import make_exports as me  # noqa: E402

SHOP = clip_path("Shoplifting", "Shoplifting003_x264.mp4")
# Verifier defects these exports reveal (server/verify.py is not changed for them in Stage 2):
# each is xfail only while the oracle reports exactly these problems, and nothing else.
KNOWN = {
    "crf28": (
        "verify.match picks offset -0.033 s, the low end of its own range [-0.033, 0.0]; the"
        " first bucket then falls one frame before the upload, so segment 1 is labelled partial"
        " and 0-1.217 s unresolved although all of segment 1 is in the file",
        [r"partial span 1\.217-9\.967 s: segment 1 is all there"],
    ),
    "cut_mid": (
        "verify._content labels a row matched by its bucket count, not its extent: segment 4"
        " is shown matched from recorded 0.243 s while its first 1.0 s is cut (the straddling"
        " bucket stays within MATCH_BITS)",
        [r"matched span 22\.257-32\.015 s: segment 4 is only partly there"],
    ),
}


@pytest.fixture(scope="module")
def exports(tmp_path_factory):
    if shutil.which("ffmpeg") is None or not os.path.exists(SHOP):
        pytest.skip(f"needs ffmpeg and {SHOP}")
    out = str(tmp_path_factory.mktemp("exports"))
    camera, segs = me.from_clip(SHOP, out)
    me.build(camera, me.select(segs, None, 6), out)
    rows = [
        verify.Candidate(camera, s.seq, s.k2a, "chain", s.start_ms, s.duration_ms, s.sha256, 0)
        for s in segs
    ]
    return out, rows


def verify_like_api(path: str, rows: list[verify.Candidate]) -> verify.Decision:
    """server/api.py verify_upload's steps with the clip's rows as the store."""
    sha = verify.sha256_file(path)
    exact = [c for c in rows if c.sha256 == sha]
    info = verify.FileInfo(sha, None, None, None) if exact else verify.inspect(path, sha)
    return verify.decide(info, exact, None if exact else rows)


@pytest.mark.slow  # about 70 s: 16 exports of 60 s, each verified against the clip's 37 segments
@pytest.mark.parametrize("name", me.NAMES)
def test_export_verifies_as_expected(exports, name):
    out, rows = exports
    with open(os.path.join(out, "expected", f"{name}.json")) as f:
        exp = json.load(f)
    path = os.path.join(out, exp["file"])
    assert verify.sha256_file(path) == exp["sha256"]
    d = verify_like_api(path, rows)
    assert_partition(d, exp["duration_s"])  # record bounds within each row, ordered events
    bad = me.check(exp, d.verdict, [asdict(s) for s in d.spans], [asdict(e) for e in d.recording])
    if name in KNOWN:
        reason, patterns = KNOWN[name]
        assert bad, f"{name} now verifies as expected: drop it from KNOWN"
        unexplained = [b for b in bad if not any(re.fullmatch(p, b) for p in patterns)]
        assert not unexplained and all(any(re.fullmatch(p, b) for b in bad) for p in patterns), bad
        pytest.xfail(reason)
    assert not bad, (bad, d.verdict, d.notes)


# --- source bytes and timing ------------------------------------------------------------------


def test_select_refuses_a_file_that_is_not_its_row(tmp_path):
    segs = []
    for q in range(1, 7):
        path = tmp_path / f"{q}.mp4"
        path.write_bytes(f"segment {q}".encode())
        segs.append(me.Segment(q, 10_000 * q, 10_000, me._sha(str(path)), "", str(path)))
    assert me.select(segs, 1, 6) == segs
    os.replace(tmp_path / "3.mp4", tmp_path / "2.mp4")  # segment 3's bytes under segment 2's row
    with pytest.raises(ValueError, match="segment 2: .* does not hash to its row's sha256"):
        me.select(segs, 1, 6)
    segs[1] = me.Segment(2, 20_000, 10_000, me._sha(str(tmp_path / "2.mp4")), "", segs[1].file)
    with pytest.raises(ValueError, match="segment 3: file missing"):
        me.select(segs, 1, 6)


def test_timing_refuses_a_recording_gap_the_window_would_hide():
    t, first = frames(30, [300] * 6)
    win = [me.Segment(q, 10_000 * q, 10_000, "", "", "") for q in range(1, 7)]
    me._timing(win, t, first)
    late = [*win[:4], *(me.Segment(s.seq, s.start_ms + 40, 10_000, "", "", "") for s in win[4:])]
    with pytest.raises(ValueError, match="segment 5: its row starts 40.040 s"):
        me._timing(late, t, first)  # 40 ms the edge did not record, between rows 4 and 5
    short = [*win[:5], me.Segment(6, 60_000, 9_900, "", "", "")]
    with pytest.raises(ValueError, match="segment 6"):
        me._timing(short, t, first)


# --- ground truth from frames (the reviews' 15, 29.97 and 20 fps cases) ------------------------

CAM = "0x" + "ab" * 32
WIN = [me.Segment(q, 10_000 * q, 10_000, "", "", "") for q in range(1, 7)]


def frames(rate, counts):
    """Window frame times (plus the end) of segments with these frame counts, and the index of
    each segment's first frame."""
    n = sum(counts)
    return [k / Fraction(rate) for k in range(n + 1)], [0, *accumulate(counts)]


def expected(name: str, rate=30, counts=(300,) * 6) -> dict:
    """An expected file for a window of these frames, with an export written frame for frame."""
    t, first = frames(rate, counts)
    t = [float(x) for x in t]
    e = me.plan(t, first, Fraction(rate))[name]
    n = sum(z - a for _, a, z in e["pieces"])
    u = [float(k / Fraction(rate)) for k in range(n + 1)]
    pieces, removed, duration = me.truth(e["pieces"], WIN[: len(counts)], t, first, u)
    return {"camera": CAM, "duration_s": duration, "pieces": pieces, "removed": removed,
            "verdicts": e["verdicts"], "changed": e["changed"],
            "inserted_labels": e["inserted"]}  # fmt: skip


def test_truth_uses_the_frame_a_trim_starts_on():
    exp = expected("trim_start", 15, [150] * 6)  # 3.7 s falls between frames: 3.733 is kept
    assert exp["pieces"][0] == {
        "upload_s": [0.0, 6.267], "source": "recording", "seq": 1, "record_s": [3.733, 10.0],
        "whole": False,
    }  # fmt: skip
    assert exp["duration_s"] == 56.267 and exp["pieces"][1]["upload_s"] == [6.267, 16.267]


def test_truth_of_a_splice_at_29_97_fps():
    exp = expected("splice", Fraction(30000, 1001), [300] * 6)  # 300 frames: 10.01 s each
    assert [p["upload_s"] for p in exp["pieces"]][1:4] == [[10.01, 20.02], [20.02, 30.03],
                                                          [30.03, 40.04]]  # fmt: skip
    assert exp["pieces"][2]["source"] == "foreign" and exp["duration_s"] == 70.07
    assert exp["removed"] == []


def test_truth_of_a_trim_past_a_short_last_segment():
    exp = expected("trim_both", 20, [200] * 4 + [99])  # a 44.95 s clip, 5 segments
    assert exp["duration_s"] == 41.25 and exp["pieces"][-1]["record_s"] == [0.0, 4.95]
    assert exp["pieces"][-1]["whole"] and not exp["pieces"][0]["whole"]


def test_truth_of_a_cut_across_a_boundary_and_a_replacement():
    cut = expected("cut_mid")
    assert [(p["seq"], p["upload_s"], p["record_s"]) for p in cut["pieces"]] == [
        (1, [0, 10], [0, 10]), (2, [10, 20], [0, 10]), (3, [20, 23], [0, 3]),
        (4, [23, 32], [1, 10]), (5, [32, 42], [0, 10]), (6, [42, 52], [0, 10]),
    ]  # fmt: skip
    assert [(r["seq"], r["record_s"], r["upload_at_s"], r["replaced"]) for r in cut["removed"]] == [
        (3, [3, 10], 23, False), (4, [0, 1], 23, False),
    ]  # fmt: skip
    rep = expected("replace")
    assert rep["pieces"][2] == {"upload_s": [20, 30], "source": "foreign"}
    assert rep["removed"] == [{"seq": 3, "record_s": [0, 10], "upload_at_s": 20, "replaced": True}]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_build_checks_every_join_at_29_97_fps(tmp_path):
    clip = str(tmp_path / "ntsc.mp4")
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
         "testsrc2=size=160x120:rate=30000/1001", "-t", "51", "-pix_fmt", "yuv420p", clip],
        check=True, timeout=120,
    )  # fmt: skip
    camera, segs = me.from_clip(clip, str(tmp_path))
    me.build(camera, me.select(segs, None, 5), str(tmp_path), ["trim_start", "splice", "cut_mid"])
    with open(tmp_path / "expected" / "splice.json") as f:
        splice = json.load(f)
    assert splice["pieces"][2] == {"upload_s": [20.02, 30.03], "source": "foreign"}
    with open(tmp_path / "expected" / "trim_start.json") as f:
        assert json.load(f)["pieces"][0]["record_s"] == [3.704, 10.01]  # frame 111 of 300


# --- the oracle ---------------------------------------------------------------------------


def span(kind, a, z, seq=None, off=None, cam=CAM):
    rec = (None, None) if off is None else (round(a - off, 3), round(z - off, 3))
    cam = cam if seq else None
    return {"type": kind, "upload_from_s": a, "upload_to_s": z, "camera": cam, "seq": seq,
            "offset_s": off, "record_from_s": rec[0], "record_to_s": rec[1]}  # fmt: skip


def missing(seq, a, z, at, cam=CAM):
    return {"type": "missing", "upload_from_s": at, "upload_to_s": at, "camera": cam,
            "seq": seq, "record_from_s": a, "record_to_s": z}  # fmt: skip


CUT = [span("matched", 10 * i, 10 * i + 10, q, 10 * i) for i, q in enumerate((1, 2, 4, 5, 6))]
GONE = [missing(3, 0, 10, 20)]


def test_check_accepts_the_truth():
    assert me.check(expected("cut_segment"), "edited", CUT, GONE) == []
    later = [span("matched", x, x + 10, q, x) for x, q in ((30, 4), (40, 5), (50, 6))]
    rep = [*CUT[:2], span("altered", 20, 30, 3, 20), *later]
    assert me.check(expected("replace"), "edited", rep, []) == []
    trim = [span("unresolved", 0, 0.05), span("partial", 0.05, 6.3, 1, -3.7)]
    trim += [span("matched", 6.3 + 10 * i, 16.3 + 10 * i, i + 2, 6.3 + 10 * i) for i in range(5)]
    assert me.check(expected("trim_start"), "content_match", trim, []) == []


def test_check_rejects_wrong_footage_kinds_and_times():
    cut = expected("cut_segment")
    other = [CUT[0] | {"camera": "0x" + "cd" * 32}, *CUT[1:]]
    assert len(me.check(cut, "edited", other, GONE)) == 1  # right seq, wrong camera
    late = [*CUT[:2], CUT[2] | {"record_from_s": 0.5}, *CUT[3:]]
    assert len(me.check(cut, "edited", late, GONE)) == 1  # recorded times off the offset
    trim = expected("trim_start")
    whole = [span("matched", 0, 6.3, 1, 0.0)]  # matched, at record 0-6.3, for a trimmed segment
    assert any("holds no such footage" in b for b in me.check(trim, "content_match", whole, []))
    partly = [span("matched", 0, 6.3, 1, -3.7)]
    assert any("only partly there" in b for b in me.check(trim, "content_match", partly, []))
    half = [*CUT[:4], span("partial", 40, 50, 6, 40)]
    assert any("all there" in b for b in me.check(cut, "edited", half, GONE))


def test_check_rejects_a_missing_event_of_the_wrong_extent_or_place():
    cut = expected("cut_segment")
    sliver = [missing(3, 4, 5, 0)]  # 1 s of segment 3 at upload 0; the truth: 0-10 s at 20
    bad = me.check(cut, "edited", CUT, sliver)
    assert any("skips no such recording" in b for b in bad)
    assert any("is not reported missing" in b for b in bad)
    assert any("is not reported missing" in b for b in me.check(cut, "edited", CUT, []))


def test_check_rejects_spurious_labels():
    cut = expected("cut_segment")
    seam = [*CUT[:1], span("partial", 10, 18.75, 2, 10), span("foreign", 18.75, 21.25),
            span("partial", 21.25, 30, 4, 20), *CUT[3:]]  # fmt: skip
    assert any("no foreign footage there" in b for b in me.check(cut, "edited", seam, GONE))
    hole = [*CUT[:2], span("partial", 20, 25, 4, 20), span("unresolved", 25, 27),
            span("partial", 27, 30, 4, 20), *CUT[3:]]  # fmt: skip
    assert any("not at an end or a join" in b for b in me.check(cut, "edited", hole, GONE))
    assert not any("not at an end" in b for b in me.check(cut, "inconclusive", hole, GONE))
    rep = expected("replace")
    stranger = [*CUT[:2], span("altered", 20, 30, 1, 999.0)]  # an unrelated row, wrong offset
    assert any("holds no such footage" in b for b in me.check(rep, "edited", stranger, []))
    assert any("contiguous" in b for b in me.check(cut, "edited", CUT, [*GONE, missing(3, 0, 0, 20)
               | {"type": "gap"}]))  # fmt: skip


def test_check_holds_the_spans_to_one_partition():
    cut = expected("cut_segment")
    overlap = [CUT[0] | {"upload_to_s": 11}, *CUT[1:]]
    assert any("do not join" in b for b in me.check(cut, "edited", overlap, GONE))
    short = CUT[:-1]
    assert any("the upload 0-50.0 s" in b for b in me.check(cut, "edited", short, GONE))
    empty = [*CUT, span("unresolved", 50, 50)]
    assert any("empty unresolved span" in b for b in me.check(cut, "edited", empty, GONE))


def test_check_holds_photometric_results_to_the_rows():
    exp = expected("darken")
    assert exp["verdicts"] == ["no_match", "edited", "inconclusive"] and exp["changed"]
    assert me.check(exp, "no_match", [], []) == []
    assert me.check(exp, "content_match", [], []) != []  # not an expected verdict
    six = [span("matched", 10 * i, 10 * i + 10, i + 1, 10 * i) for i in range(6)]
    edited = [*six[:2], span("altered", 20, 30, 3, 20), *six[3:]]
    assert me.check(exp, "edited", edited, []) == []
    wrong_row = [*six[:2], span("altered", 20, 30, 4, 20), *six[3:]]
    assert me.check(exp, "edited", wrong_row, []) != []
    gap = [*six[:2], span("unresolved", 20, 30), *six[3:]]
    assert any("not shown as segment 3" in b for b in me.check(exp, "edited", gap, []))


def test_check_holds_the_verdict_to_its_own_spans():
    # confirmation pass: a verdict that contradicts its spans must be reported.
    exp = {
        "verdicts": ["no_match", "edited", "content_match"],
        "camera": "c",
        "duration_s": 10.0,
        "pieces": [],
        "changed": False,
        "inserted_labels": [],
        "removed": [],
    }
    span = {
        "type": "unresolved",
        "upload_from_s": 0.0,
        "upload_to_s": 10.0,
        "camera": None,
        "seq": None,
        "record_from_s": None,
        "record_to_s": None,
        "offset_s": None,
    }
    assert any("no_match with spans" in b for b in me.check(exp, "no_match", [span], []))
    altered = {**span, "type": "altered"}
    assert any("content_match with" in b for b in me.check(exp, "content_match", [altered], []))
    assert any("edited without" in b for b in me.check(exp, "edited", [span], []))

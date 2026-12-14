"""Toy ROC cases with known answers for experiments/analyze.py (Stage 3 threshold study)."""

import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "experiments"))
import analyze as a  # noqa: E402


def arr(*xs: int) -> np.ndarray:
    return np.array(xs, dtype=np.int64)


@pytest.mark.parametrize(
    ("pos", "neg", "auc", "eer"),
    [
        (arr(0, 1), arr(2, 3), 1.0, 0.0),  # perfect separation
        (arr(2, 3), arr(0, 1), 0.0, 1.0),  # perfectly wrong
        (arr(1), arr(1), 0.5, 0.5),  # one tie: half credit; EER interpolated mid-way
        (arr(0, 2), arr(1, 3), 0.75, 0.5),  # 3 of 4 pairs ordered; FAR = FRR = 0.5 at t = 1
        (arr(0, 0, 0, 3), arr(2, 5, 5, 5), 0.9375, 0.25),  # FAR = FRR = 0.25 exactly at t = 2
        (arr(0, 1, 1, 1), arr(1, 2, 2, 2), 0.90625, 0.1875),  # 14.5 of 16; EER between t 0, 1
    ],
)
def test_auc_and_eer_known_answers(pos, neg, auc, eer):
    assert a.auc(pos, neg) == pytest.approx(auc)
    assert a.eer(pos, neg) == pytest.approx(eer)


def test_metrics_without_data_are_nan():
    for f in (a.auc, a.eer, a.d_prime):
        assert math.isnan(f(arr(), arr(1, 2)))
        assert math.isnan(f(arr(1, 2), arr()))
    assert math.isnan(a.rate(arr(), 3))


def test_d_prime():
    assert a.d_prime(arr(0, 2), arr(10, 12)) == pytest.approx(10 / math.sqrt(2))
    assert a.d_prime(arr(0, 0), arr(5, 5)) == math.inf
    assert math.isnan(a.d_prime(arr(1, 1), arr(1, 1)))


def test_rate_counts_ties_as_matches_and_none_as_no_match():
    assert a.rate(arr(3, 4, 5), 4) == pytest.approx(2 / 3)
    assert a.rate(arr(0, 0), None) == 0.0


def test_rule_largest_threshold_below_closest_unrelated_pair():
    folds = [arr(10, 20), arr(15)]
    assert a.registered_threshold(folds, arr(10, 15, 20), 32) == 9


def test_rule_tie_at_threshold_is_a_match():
    assert a.registered_threshold([arr(5)], arr(5), 32) == 4


def test_rule_false_accept_cap_binds_on_same_clip_pairs():
    # One same-clip pair at 3 bits, unrelated pairs all >= 50.
    same, far = arr(3), np.full(499, 50, np.int64)
    assert a.registered_threshold([far], np.concatenate([same, far]), 64) == 2  # 1/500 > 0.1%
    far = np.full(999, 50, np.int64)
    assert a.registered_threshold([far], np.concatenate([same, far]), 64) == 49  # 1/1000 ok


def test_rule_without_negatives_or_with_an_identical_unrelated_pair_gives_none():
    assert a.registered_threshold([], arr(), 256) is None
    assert a.registered_threshold([arr()], arr(), 256) is None
    assert a.registered_threshold([arr(0, 40)], arr(0, 40), 256) is None


def test_rule_with_only_same_clip_negatives_uses_the_false_accept_cap():
    assert a.registered_threshold([arr()], arr(7), 32) == 6


@pytest.mark.parametrize(
    ("tpr", "chosen"),
    [
        ({"a": 0.5, "b": 0.9, "c": 0.9, "d": 0.9, "e": 0.8}, "d"),  # ties keep d
        ({"a": 0.5, "b": 0.6, "c": 0.95, "d": 0.9, "e": 0.91}, "c"),  # highest winner
        ({"a": 0.95, "b": 0.6, "c": 0.95, "d": 0.9, "e": 0.8}, "a"),  # equal winners: by name
        ({v: math.nan for v in a.VARIANTS}, "d"),  # no dark data: keep d
        ({}, "d"),
    ],
)
def test_variant_rule(tpr, chosen):
    assert a.registered_variant(tpr) == chosen


def test_leave_one_category_out_thresholds_come_from_the_other_categories():
    # Unrelated pairs: A-A at 10, B-B at 4, A-B at 30. Positives: A [3, 8], B [2].
    m = {
        "neg": arr(10, 4, 30),
        "same": np.zeros(3, bool),
        "cat_a": np.array(["A", "B", "A"]),
        "cat_b": np.array(["A", "B", "B"]),
        "pos": arr(3, 8, 2),
        "pos_cat": np.array(["A", "A", "B"]),
        "pos_dark": np.array([True, False, True]),
    }
    assert a.threshold(m, 32, ["A", "B"]) == 3
    fa, fb = a.loco(m, 32, ["A", "B"])
    assert (fa["t"], fa["tp"], fa["pos"], fa["tp_dark"], fa["dark"]) == (3, 1, 2, 1, 1)
    assert (fa["neg"], fa["fa_unrelated"]) == (2, 0)
    # B's threshold comes from A alone (9 bits), so B's own pair at 4 leaks through.
    assert (fb["t"], fb["tp"], fb["pos"], fb["neg"], fb["fa_unrelated"]) == (9, 1, 1, 2, 1)
    assert a.pooled([fa, fb], "tp", "pos") == pytest.approx(2 / 3)


# --- verifier parts ---------------------------------------------------------------------------


def test_tally_and_false_similarity_rate():
    verdicts = [("B", "no_match"), ("A", "content_match"), ("B", "edited"), ("B", "ambiguous")]
    t = a.tally([{"category": c, "verdict": v} for c, v in verdicts], "category")
    assert list(t) == ["all", "A", "B"]
    assert t["all"] == Counter(no_match=1, content_match=1, edited=1, ambiguous=1)
    assert a.similar_rate(t["all"]) == 0.5  # content_match and edited are similarity verdicts
    assert a.similar_rate(t["A"]) == 1.0
    assert a.similar_rate(t["B"]) == pytest.approx(1 / 3)
    assert math.isnan(a.similar_rate(a.tally([], "category")["all"]))


def test_span_scores_per_export_then_all():
    rows = [
        {"export": "crf28", "verdict": "inconclusive", "verdict_ok": "1", "oracle_ok": "0"},
        {"export": "exact", "verdict": "exact", "verdict_ok": "1", "oracle_ok": "1"},
        {"export": "crf28", "verdict": "no_match", "verdict_ok": "0", "oracle_ok": "0"},
        {"export": "bright", "verdict": "no_match", "verdict_ok": "1", "oracle_ok": "1"},
    ]
    scores = a.span_scores(rows)
    assert scores == {
        "crf28": [2, 1, 0, 0],
        "exact": [1, 1, 1, 0],
        "bright": [1, 1, 1, 1],  # an accepted no_match is an oracle pass, counted apart
        "all": [4, 3, 2, 1],
    }
    assert list(scores) == ["crf28", "exact", "bright", "all"]
    assert a.span_scores([]) == {}


def test_sections_read_the_companion_files(tmp_path):
    main = str(tmp_path / "results_v2.csv")
    cols = ["set", "category", "clip", "archive_s", "upload", "crf", "verdict", "seq",
            "distance", "spans"]  # fmt: skip
    rows = [
        ["systematic", "Robbery", "r.mp4", "0-60", "64.4-74.4", "23", "inconclusive", "4", "3",
         "partial;unresolved"],
        ["systematic", "Robbery", "r.mp4", "0-60", "74.4-84.4", "23", "content_match", "5", "2",
         "partial"],
        ["systematic", "Stealing", "s.mp4", "0-60", "64.4-74.4", "23", "no_match", "", "", ""],
        ["fixture", "Shoplifting", "x.mp4", "0-10", "36.8-46.8", "28", "edited", "1", "6",
         "partial;foreign"],
    ]  # fmt: skip
    with open(tmp_path / "results_v2_samecam.csv", "w", newline="") as f:
        csv.writer(f).writerows([cols, *rows])
    text = "\n".join(a.samecam_section(main))
    assert "| all | 3 | 33.33% | 1 | 0 | 1 | 0 | 1 |" in text  # the fixture is listed apart
    assert "| Robbery | 2 | 50.00% | 1 | 0 | 1 | 0 | 0 |" in text
    assert "| x.mp4 | 0-10 | 36.8-46.8 | 28 | edited | partial;foreign |" in text
    assert "1 of 1 uploads got a false similarity verdict" in text
    assert "Every upload is footage" not in text  # a listed upload may hold another clip
    assert "valid seal" in text
    # no provenance: the verifier settings are the code's at analysis time, and say so
    assert f"MATCH_BITS = {a.verify.MATCH_BITS}, variant {a.hash_v2.DEFAULT_VARIANT}" in text
    assert "at analysis time; the run recorded none" in text
    assert "Not run: no `results_v2_spans.csv`." in a.spans_section(main)


def test_span_section_labels_the_export_level_oracle_pass_rate(tmp_path):
    main = str(tmp_path / "results_v2.csv")
    with open(tmp_path / "results_v2_spans.csv", "w", newline="") as f:
        csv.writer(f).writerows(
            [
                ["category", "clip", "export", "verdict", "expected", "verdict_ok", "oracle_ok",
                 "problems"],
                ["A", "a.mp4", "bright", "no_match", "no_match|edited", "1", "1", ""],
                ["A", "a.mp4", "crf28", "content_match", "content_match", "1", "0", "x"],
            ]
        )  # fmt: skip
    with open(tmp_path / "results_v2_spans.csv", "rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    prov = {"match_bits": 9, "variant": "c", "outputs": {"results_v2_spans.csv": sha}}
    text = "\n".join(a.spans_section(main, prov))
    assert "Export-level oracle pass | Oracle passes with no_match |" in text
    assert "includes acceptable no_match outcomes" in text
    assert "| all | 2 | 2 (100.00%) | 1 (50.00%) | 1 |" in text
    assert "MATCH_BITS = 9, variant c (recorded by the run)" in text


# --- the whole report on toy data -------------------------------------------------------------

BITS = {"k2a_v1": 64, "k2a_v2_a": 256, "k2a_v2_d": 256, "phash": 512}
CLIPS = {"a1": "A", "a2": "A", "b1": "B", "b2": "B"}  # one full segment each
# pHash: unrelated distances a1-a2 100, a1-b1 50, a1-b2 200, a2-b1 150, a2-b2 300, b1-b2 250
PHASH = {"a1": 0, "a2": (1 << 100) - 1, "b1": ((1 << 50) - 1) << 200, "b2": ((1 << 200) - 1) << 300}
COLLIDE = {"a1": 5, "a2": 1 << 40 | 7, "b1": 5, "b2": (1 << 100) - 1}  # a1 = b1: no threshold
SAME = dict.fromkeys(CLIPS, 3)  # every pair at 0 bits


def write_toy(path, hashes: dict) -> None:
    """A results_v2.csv: per (source, method), {clip: hash}; a crf23 copy 1 bit off and, in the
    original source, a bright copy 40 bits off."""
    rows = []
    for (source, method), by_clip in hashes.items():
        for clip, x in by_clip.items():
            hx = "0x" + format(x, f"0{BITS[method] // 4}x")
            conds = [("orig", 0), ("crf23", 1)] + [("bright", 40)] * (source == "original")
            rows += [
                (source, CLIPS[clip], clip, 0, f"{10 + len(rows)}.000", cond, method,
                 BITS[method], x.bit_count(), dist, 300, hx)
                for cond, dist in conds
            ]  # fmt: skip
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("source", "category", "clip", "segment", "clip_luma", "condition", "method",
                    "bits", "set_bits", "distance", "frames", "hash"))  # fmt: skip
        w.writerows(rows)


def sha_of(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_prov(path, **over) -> dict:
    """A provenance record for the toy CSV at path, as the harness writes it."""
    outputs = {
        os.path.basename(p): sha_of(p)
        for p in (path, *(os.path.splitext(path)[0] + f"_{x}.csv" for x in ("samecam", "spans")))
        if os.path.exists(p)
    }
    prov = {
        "git_commit": "abc123", "git_dirty": False, "harness_sha256": "h" * 64,
        "command": ["experiments/harness.py", "--limit", "4"],
        "clips": {f"test_videos/{CLIPS[c]}/{c}": "0" * 64 for c in CLIPS},
        "fixture_clips": {}, "input_files": {"experiments/results.csv": "r" * 64},
        "uv_lock_sha256": "u" * 64, "ffmpeg": "ffmpeg version test\nconfiguration: --x\n",
        "x264": "x264 - core 1 r1 abc", "drawtext_font": {"path": "/f/Sans.ttf", "sha256": "s"},
        "av_library_versions": {"libavcodec": [1, 2, 3]}, "packages": {"numpy": "1"},
        "python": "3.13.0", "match_bits": 13, "variant": "d", "outputs": outputs,
    } | over  # fmt: skip
    with open(os.path.splitext(path)[0] + "_provenance.json", "w") as f:
        json.dump(prov, f)
    return prov


def toy_report(tmp_path, hashes: dict, companions: bool = False, **prov) -> str:
    path = str(tmp_path / "results_v2.csv")
    write_toy(path, hashes)
    if companions:  # one same-camera row and one span row, so both sections name their settings
        with open(tmp_path / "results_v2_samecam.csv", "w", newline="") as f:
            csv.writer(f).writerows([SAMECAM_COLS, ["systematic", "A", "a1", "0-60", "64.4-74.4",
                                                    "23", "ambiguous", "", "", ""]])  # fmt: skip
        with open(tmp_path / "results_v2_spans.csv", "w", newline="") as f:
            csv.writer(f).writerows(
                [SPAN_COLS, ["A", "a1", "exact", "exact", "exact", "1", "1", ""]]
            )
    write_prov(path, **prov)
    return a.report(path, str(tmp_path))


SAMECAM_COLS = ["set", "category", "clip", "archive_s", "upload", "crf", "verdict", "seq",
                "distance", "spans"]  # fmt: skip
SPAN_COLS = ["category", "clip", "export", "verdict", "expected", "verdict_ok", "oracle_ok",
             "problems"]  # fmt: skip


def test_report_without_a_threshold_says_so_and_never_reports_100_percent(tmp_path):
    text = toy_report(tmp_path, {("original", "k2a_v2_d"): COLLIDE, ("original", "phash"): PHASH})
    assert "**Chosen: variant d, no threshold**" in text
    assert "threshold none bits" not in text
    assert "| k2a_v2_d | none | n/a | n/a | n/a |" in text  # photometric
    assert "| phash | 49 | 0.00% | n/a | n/a |" in text  # bright at 40 <= 49: not noticed
    row = next(x for x in text.splitlines() if x.startswith("| k2a_v2_d | 256 |"))
    assert "| none | n/a | n/a |" in row  # rule t, FAR at t, TPR at t


def test_report_names_the_sources_and_tabulates_collisions_per_source(tmp_path):
    hashes = {("original", "k2a_v2_d"): COLLIDE, ("lowlight15", "k2a_v2_d"): SAME,
              ("lowlight33", "k2a_v2_d"): SAME}  # fmt: skip
    text = toy_report(tmp_path, hashes)
    assert "## All methods (original, lowlight15, lowlight33 pooled)" in text
    assert "both sources" not in text
    assert "| Set bits original / lowlight15 / lowlight33 |" in text
    assert "| k2a_v2_d | original | 6 | 0 | n/a | 1 |" in text
    assert "| k2a_v2_d | lowlight15 | 6 | 0 | n/a | 6 |" in text
    assert "| k2a_v2_d | lowlight33 | 6 | 0 | n/a | 6 |" in text
    # the pairing choices are stated
    assert "one source only (no mixed-exposure pairs)" in text
    assert "darkest eligible clips" in text and "first 10 s only" in text


def test_loco_tables_show_false_accepts_for_the_variant_and_baselines_with_a_threshold(tmp_path):
    hashes = {("original", "k2a_v2_d"): COLLIDE, ("original", "phash"): PHASH,
              ("original", "k2a_v1"): SAME}  # fmt: skip
    text = toy_report(tmp_path, hashes)
    assert "### k2a_v2_d" in text and "### phash" in text
    assert "### k2a_v1" not in text  # no threshold in any fold
    # Fold A learns t from B-B (250 bits) and accepts 4 of A's 5 pairs; fold B from A-A (100).
    assert "| A | 249 | 2/2 | 2/2 | 4/5 | 80.00% | 4 |" in text
    assert "| B | 99 | 2/2 | 2/2 | 1/5 | 20.00% | 1 |" in text


@pytest.mark.parametrize("tpr", [{"a": 0.9}, {"a": 0.9, "d": math.nan}])
def test_variant_rule_as_registered_keeps_d_without_data_for_d(tpr):
    assert a.registered_variant(tpr) == "d"


def test_report_without_variant_d_says_the_kept_variant_had_no_data(tmp_path):
    text = toy_report(tmp_path, {("original", "k2a_v2_a"): PHASH | {"b2": 1}})
    assert "**Chosen: variant d, no data.**" in text and "no `k2a_v2_d` rows" in text


def test_report_says_when_variant_d_had_no_dark_data(tmp_path, monkeypatch):
    monkeypatch.setattr(a, "DARK_CLIPS", 0)  # original footage only: no dark positives
    text = toy_report(tmp_path, {("original", "k2a_v2_d"): COLLIDE})
    assert "Held-out dark TPR: d n/a." in text
    assert "Variant d had no held-out dark data (TPR n/a); the rule keeps it anyway." in text


def test_roc_plot_draws_zero_apart_from_a_single_false_accept():
    n = 112203  # the first run's negatives: one false accept is 8.9e-6, below 1e-5
    x = a.far_x(np.array([0.0, 1 / n, 0.5]), n)
    assert x[0] == a.zero_far(n) and x[1] == 1 / n and x[2] == 0.5
    assert math.log10(x[1] / x[0]) == pytest.approx(0.5)  # half a decade apart


def test_provenance_is_reported_and_checked_against_the_csv(tmp_path):
    text = toy_report(tmp_path, {("original", "phash"): PHASH})
    assert "matches the run's provenance record" in text
    assert "- `results_v2.csv`: sha256 matches the run's record." in text
    assert "libx264 `x264 - core 1 r1 abc`" in text and "git commit `abc123`" in text
    assert "so no rows): none (input list: the run's record)" in text
    assert "- Verifier: MATCH_BITS = 13, variant d." in text
    assert "overlay font `/f/Sans.ttf`" in text and "experiments/results.csv sha256 `rrr" in text


def test_a_record_that_does_not_match_its_csv_is_not_used(tmp_path, monkeypatch):
    toy = tmp_path / "toy_results.csv"  # hermetic stand-in for experiments/results.csv
    toy.write_text("category,filename\n" + "".join(f"{c},{k}\n" for k, c in CLIPS.items()))
    monkeypatch.setattr(a, "RESULTS", str(toy))
    stale = {"match_bits": 1, "variant": "a", "clips": {"test_videos/C/c9.mp4": "0" * 64},
             "outputs": {"results_v2.csv": "f" * 64, "results_v2_samecam.csv": "f" * 64,
                         "results_v2_spans.csv": "f" * 64}}  # fmt: skip
    text = toy_report(tmp_path, {("original", "phash"): PHASH}, companions=True, **stale)
    assert "**does not match the run's provenance record**" in text
    assert "**`results_v2.csv` does not match the run's record" in text
    now = f"MATCH_BITS = {a.verify.MATCH_BITS}, variant {a.hash_v2.DEFAULT_VARIANT}"
    assert text.count(f"{now} (server/verify.py and k2a/hash_v2.py at analysis time; the run's "
                      "record does not match this file)") == 2  # fmt: skip
    assert "recorded by the run" not in text and "MATCH_BITS = 1," not in text.split("## Prov")[0]
    assert "c9.mp4" not in text  # the stale manifest does not feed the unranked list
    assert "none (input list: experiments/results.csv, since the run's record does not" in text


def test_each_companion_uses_the_record_only_if_its_own_sha256_matches(tmp_path):
    path = str(tmp_path / "results_v2.csv")
    text = toy_report(tmp_path, {("original", "phash"): PHASH}, companions=True)
    assert text.count("MATCH_BITS = 13, variant d (recorded by the run)") == 2
    prov = write_prov(path)  # the same-camera file now differs from what the record says
    prov["outputs"]["results_v2_samecam.csv"] = "f" * 64
    with open(tmp_path / "results_v2_provenance.json", "w") as f:
        json.dump(prov, f)
    text = a.report(path, str(tmp_path))
    same, spans = text.split("## Same-camera")[1].split("## Span accuracy")
    assert "the run's record does not match this file" in same
    assert "MATCH_BITS = 13, variant d (recorded by the run)" in spans.split("## Prov")[0]


def test_report_without_provenance_says_the_run_recorded_none(tmp_path, monkeypatch):
    # The fallback clip list is experiments/results.csv; a toy stand-in keeps this hermetic.
    toy = tmp_path / "toy_results.csv"
    toy.write_text("category,filename\n" + "".join(f"{c},{k}\n" for k, c in CLIPS.items()))
    with open(toy, "a") as f:
        f.write("C,c9\n")  # an input clip without rows
    monkeypatch.setattr(a, "RESULTS", str(toy))
    path = str(tmp_path / "results_v2.csv")
    write_toy(path, {("original", "phash"): PHASH})
    text = a.report(path, str(tmp_path))
    assert "no provenance record" in text
    assert "The run recorded no generation environment (no `results_v2_provenance.json`" in text
    assert "(at analysis time)." in text
    assert "so no rows): c9 (input list: experiments/results.csv)." in text
    # clips that are not all in the fallback list: the input list is unknown, not guessed
    toy.write_text("category,filename\nA,a1\n")
    text = a.report(path, str(tmp_path))
    assert "so no rows): unknown (input list: unknown, the clips are not all in " in text


def test_roc_axis_always_shows_the_reference_line():
    for n in (6, 1000, 112203):
        assert a.zero_far(n) / 10**0.25 < a.MAX_FAR / 10  # the left limit

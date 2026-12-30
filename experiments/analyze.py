"""Iteration-2 ROC analysis (Stage 3): the match threshold and hash variant from results_v2.csv.

Positives: a segment against its own original after benign processing (crf23, crf28, half),
in the same source. Negatives: every pair of different original segments within one source
(original, lowlight15 or lowlight33; no mixed-exposure pairs), same clip included; "unrelated"
pairs come from two different clips. The three sources are pooled. A match is distance <= t.
Photometric edits give detection rates only, never the threshold.
Dark subset: the 20 darkest eligible clips (at least one full segment) by the mean 32x32 luma of
their first 10 s (v2_precheck's measure), plus every low-light segment.
Held-out numbers are leave-one-category-out: the threshold comes from the other categories.

The harness's companion files are read when present: same-camera footage the archive does not
hold (<CSV>_samecam.csv; a content_match or edited verdict there is a false similarity, since
only an exact SHA-256 match with a valid seal proves origin), span accuracy of the Stage 2
exports (<CSV>_spans.csv, scored by make_exports.check()) and how the run was made
(<CSV>_provenance.json, checked against the CSVs' sha256).

K2A v3 (harness.py --methods v3; the companion files are not needed):
- --study v3-dev on the 60 dev clips: every method under the same rule, the 48 v3 grid codes
  ranked, and the registration of one v3 code, dct and pHash with fixed thresholds
  (registered_v3), written before the held-out set is hashed.
- --study v3-heldout on the held-out clips: each registered (method, t) passes with zero
  unrelated matches and a false-accept rate <= 0.1% (heldout_pass); the first that passes, in
  the registered order, is the system's hash (system_choice). Dark subset: the clips the
  manifest marks dark, plus every low-light segment.

Usage:  uv run --extra exp python experiments/analyze.py [CSV] [--out-dir DIR]
            [--study v2|v3-dev|v3-heldout] [--registration JSON] [--manifest CSV]
Writes: DIR/roc_v2.md, DIR/roc_v2_roc.png, DIR/roc_v2_dist.png (DIR defaults to the CSV's folder);
        v3-dev: DIR/roc_v3_dev.md, DIR/roc_v3_dev_registration.json; v3-heldout:
        DIR/roc_v3_heldout.md
"""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shlex
import subprocess
import sys
from collections import Counter
from importlib.metadata import version

import av
import numpy as np

from edge.segments import HASH_TAG
from k2a import hash_v3
from server import verify

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "experiments", "results.csv")  # the harness's default clip list
FOLDER = {"Normal": "Normal_Videos_for_Event_Recognition"}
SOURCES = ("original", "lowlight15", "lowlight33")
BASELINES = ("k2a_v1", "phash", "dhash", "ahash")
VARIANTS = ("a", "b", "c", "d", "e")
BENIGN = ("crf23", "crf28", "half")
PHOTOMETRIC = ("bright", "darken", "overlay")
DARK_CLIPS = 20
GRID = (4, 8, 12, 16, 20, 24, 32)  # v2 thresholds tabulated; 12 is the provisional MATCH_BITS
SIMILAR = ("content_match", "edited")  # perceptual "looks like recorded footage" verdicts
VERDICTS = ("content_match", "edited", "inconclusive", "ambiguous", "no_match")
NAN = float("nan")
V3 = "k2a_v3_"  # method prefix of the hash_v3 variants
DCT = "k2a_v3_dct"
FACTORS = ("norm", "ref", "second", "pattern")  # the parts of a grid code, in name order
LEVELS = (hash_v3.NORMS, hash_v3.REFS, hash_v3.SECONDS, hash_v3.PATTERNS)
HELDOUT_GRID = (4, 8, 12, 16)  # exploratory held-out thresholds

# --- The rule registered before the run (iteration2-stages.md, 2026-12-13). -----------------
# Do not change these after seeing results.
MAX_FAR = 0.001
KEEP_VARIANT = "d"


def registered_threshold(
    held_out_unrelated: list[np.ndarray], negatives: np.ndarray, bits: int, max_far=MAX_FAR
) -> int | None:
    """The largest threshold with zero held-out unrelated matches and false-accept rate <= 0.1%.

    held_out_unrelated: per leave-one-category-out fold, the distances of the unrelated pairs
    (two different clips) it holds out; negatives: every negative pair, same clip included,
    for the false-accept rate. A pair matches at t when its distance is <= t. None when no
    t >= 0 qualifies or there are no negatives to measure a false-accept rate on.
    """
    if negatives.size == 0:
        return None
    best = None
    for t in range(bits + 1):  # both conditions only get worse as t grows
        if any((u <= t).any() for u in held_out_unrelated):
            break
        if (negatives <= t).mean() > max_far:
            break
        best = t
    return best


def registered_variant(held_out_dark_tpr: dict[str, float]) -> str:
    """Keep variant d unless another variant wins held-out true-positive rate on the dark subset.

    Wins = strictly higher; among several winners the highest, then the first in name order.
    """
    best, best_tpr = KEEP_VARIANT, held_out_dark_tpr.get(KEEP_VARIANT, NAN)
    for v, tpr in sorted(held_out_dark_tpr.items()):
        if tpr > best_tpr:  # False for NaN, so no data never wins
            best, best_tpr = v, tpr
    return best


# --- K2A v3 (approved 2026-12-14): screen on the dev clips, register, then one held-out run. ---


def _desc(x: float) -> float:
    """Sort key for descending order with NaN (no data) last."""
    return math.inf if math.isnan(x) else -x


def registered_v3(scores: dict[str, tuple[int | None, float, float]]) -> str | None:
    """The v3 code registered for the held-out run. scores: method -> (pooled rule t, pooled
    leave-one-category-out dark TPR, TPR at t). Among the k2a_v3 grid codes (dct apart) that get
    a rule t: the highest dark TPR, then the highest TPR at t, then name order; None if none."""
    ok = [n for n, (t, _, _) in scores.items() if n.startswith(V3) and n != DCT and t is not None]
    return min(ok, key=lambda n: (_desc(scores[n][1]), _desc(scores[n][2]), n), default=None)


def heldout_pass(neg: np.ndarray, same: np.ndarray, t: int, max_far=MAX_FAR) -> bool:
    """A registered (method, t) passes the held-out run: no unrelated pair (same False) within t
    (a tie at t is a match) and a false-accept rate over all negatives, same clip included,
    <= max_far. No negatives: no pass."""
    return not (neg[~same] <= t).any() and rate(neg, t) <= max_far


def system_choice(reg: dict, passed: dict[str, bool]) -> str:
    """The system's hash: the first registered candidate that passes, in the registered order."""
    if passed.get("v3"):
        return f"K2A v3 {reg['v3']['method'].removeprefix(V3)}"
    if passed.get("dct"):
        return "DCT-256"
    if passed.get("phash"):
        return "pHash-512 (needs a contract change: ask the user)"
    return "none passes: ask the user"


def dark_from_manifest(manifest: list[dict]) -> set[str]:
    """Held-out dark clips: those the manifest selected for darkness (reason == dark)."""
    return {r["filename"] for r in manifest if r["reason"] == "dark"}


# --- Metrics. Distances are non-negative integers; positives should be the small ones. --------


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(a negative distance exceeds a positive one), ties count half; 1.0 = perfect."""
    if pos.size == 0 or neg.size == 0:
        return NAN
    size = int(max(pos.max(), neg.max())) + 1
    p, n = np.bincount(pos, minlength=size), np.bincount(neg, minlength=size)
    above = n[::-1].cumsum()[::-1] - n  # negatives strictly farther than each distance
    return float((p * (above + 0.5 * n)).sum() / (pos.size * neg.size))


def d_prime(pos: np.ndarray, neg: np.ndarray) -> float:
    """|mean difference| / pooled s.d., as in discriminability.py (sample s.d.)."""
    if pos.size < 2 or neg.size < 2:
        return NAN
    diff = abs(float(neg.mean() - pos.mean()))
    spread = math.sqrt((pos.var(ddof=1) + neg.var(ddof=1)) / 2)
    return diff / spread if spread else (math.inf if diff else NAN)


def eer(pos: np.ndarray, neg: np.ndarray) -> float:
    """Equal error rate on the ROC through every integer threshold, linearly interpolated."""
    if pos.size == 0 or neg.size == 0:
        return NAN
    ts = np.arange(-1, int(max(pos.max(), neg.max())) + 1)
    far = np.searchsorted(np.sort(neg), ts, "right") / neg.size
    frr = 1 - np.searchsorted(np.sort(pos), ts, "right") / pos.size
    gap = far - frr  # -1 at t = -1, +1 at the largest distance, never decreasing
    k = int(np.argmax(gap >= 0))
    if gap[k] == 0:
        return float(far[k])
    lam = -gap[k - 1] / (gap[k] - gap[k - 1])
    return float(far[k - 1] + lam * (far[k] - far[k - 1]))


def rate(d: np.ndarray, t: int | None) -> float:
    """Share of distances <= t (t None: nothing matches)."""
    return float((d <= (-1 if t is None else t)).mean()) if d.size else NAN


# --- Data. ------------------------------------------------------------------------------------


def pair_distances(hexes: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hamming distance of every unordered pair of 0x-hex hashes, with the pair indices."""
    b = np.array([np.frombuffer(bytes.fromhex(x[2:]), np.uint8) for x in hexes])
    i, j = np.triu_indices(len(hexes), 1)
    return np.unpackbits(b[i] ^ b[j], axis=1).sum(1, dtype=np.int64), i, j


def dark_clips(rows: list[dict]) -> set[str]:
    luma = {r["clip"]: float(r["clip_luma"]) for r in rows}
    return set(sorted(luma, key=lambda c: (luma[c], c))[:DARK_CLIPS])


def method_data(rows: list[dict], dark: set[str]) -> dict[str, np.ndarray]:
    """Negatives, positives and photometric edits of one method, the sources pooled."""
    keys = ("neg", "same", "cat_a", "cat_b", "neg_dark", "neg_src")
    parts: dict[str, list] = {k: [] for k in keys}
    for source in sorted({r["source"] for r in rows}):
        orig = [r for r in rows if r["source"] == source and r["condition"] == "orig"]
        d, i, j = pair_distances([r["hash"] for r in orig])
        clip = np.array([r["clip"] for r in orig])
        cat = np.array([r["category"] for r in orig])
        is_dark = np.array([source.startswith("lowlight") or r["clip"] in dark for r in orig], bool)
        parts["neg"].append(d)
        parts["same"].append(clip[i] == clip[j])
        parts["cat_a"].append(cat[i])
        parts["cat_b"].append(cat[j])
        parts["neg_dark"].append(is_dark[i] & is_dark[j])
        parts["neg_src"].append(np.full(d.size, source))
    out = {k: np.concatenate(v) for k, v in parts.items()}
    pos = [r for r in rows if r["condition"] in BENIGN]
    edits = [r for r in rows if r["condition"] in PHOTOMETRIC]
    out |= {
        "pos": np.array([int(r["distance"]) for r in pos], np.int64),
        "pos_cat": np.array([r["category"] for r in pos]),
        "pos_cond": np.array([r["condition"] for r in pos]),
        "pos_dark": np.array(
            [r["source"].startswith("lowlight") or r["clip"] in dark for r in pos], bool
        ),
        "edit": np.array([int(r["distance"]) for r in edits], np.int64),
        "edit_cond": np.array([r["condition"] for r in edits]),
        "set_bits": np.array([int(r["set_bits"]) for r in rows if r["condition"] == "orig"]),
        "set_src": np.array([r["source"] for r in rows if r["condition"] == "orig"]),
    }
    return out


def held_out_unrelated(m: dict, keep: np.ndarray, cats: list[str]) -> list[np.ndarray]:
    """Per fold (one category held out), the unrelated pair distances it holds out."""
    unrelated = keep & ~m["same"]
    return [m["neg"][unrelated & ((m["cat_a"] == c) | (m["cat_b"] == c))] for c in cats]


def threshold(m: dict, bits: int, cats: list[str], keep: np.ndarray | None = None) -> int | None:
    """The registered threshold over the negatives selected by keep (default: all)."""
    keep = np.ones(m["neg"].size, bool) if keep is None else keep
    return registered_threshold(held_out_unrelated(m, keep, cats), m["neg"][keep], bits)


def loco(m: dict, bits: int, cats: list[str]) -> list[dict]:
    """Leave-one-category-out: threshold from the other categories, scored on the held-out one.

    Held-out pairs are those with at least one segment in the held-out category.
    """
    out = []
    for c in cats:
        held = (m["cat_a"] == c) | (m["cat_b"] == c)
        t = threshold(m, bits, [x for x in cats if x != c], ~held)
        pos, dark = m["pos_cat"] == c, (m["pos_cat"] == c) & m["pos_dark"]
        lim = -1 if t is None else t
        out.append(
            {
                "cat": c,
                "t": t,
                "pos": int(pos.sum()),
                "tp": int((m["pos"][pos] <= lim).sum()),
                "dark": int(dark.sum()),
                "tp_dark": int((m["pos"][dark] <= lim).sum()),
                "neg": int(held.sum()),
                "fa": int((m["neg"][held] <= lim).sum()),
                "fa_unrelated": int((m["neg"][held & ~m["same"]] <= lim).sum()),
            }
        )
    return out


def pooled(folds: list[dict], hits: str, total: str) -> float:
    n = sum(f[total] for f in folds)
    return sum(f[hits] for f in folds) / n if n else NAN


# --- Verifier parts. --------------------------------------------------------------------------


def tally(rows: list[dict], key: str) -> dict[str, Counter]:
    """Verdict counts over all rows ("all" first), then per value of key in sorted order."""
    out = {"all": Counter(r["verdict"] for r in rows)}
    for r in sorted(rows, key=lambda r: r[key]):
        out.setdefault(r[key], Counter())[r["verdict"]] += 1
    return out


def similar_rate(counts: Counter) -> float:
    """Share of uploads given a similarity verdict (content_match or edited)."""
    n = counts.total()
    return sum(counts[v] for v in SIMILAR) / n if n else NAN


def span_scores(rows: list[dict]) -> dict[str, list[int]]:
    """Per export type in first-seen order, then "all":
    [exports, verdict expected, oracle ok, oracle ok with a no_match verdict]."""
    out: dict[str, list[int]] = {}
    for r in rows:
        s = out.setdefault(r["export"], [0, 0, 0, 0])
        s[0] += 1
        s[1] += int(r["verdict_ok"])
        s[2] += int(r["oracle_ok"])
        s[3] += int(r["oracle_ok"]) * (r["verdict"] == "no_match")
    if out:
        out["all"] = [sum(s[i] for s in out.values()) for i in range(4)]
    return out


def _companion(path: str, part: str) -> tuple[str, list[dict] | None]:
    """The harness's <CSV>_<part>.csv beside path, and its rows (None when absent)."""
    other = os.path.splitext(path)[0] + f"_{part}.csv"
    if not os.path.exists(other):
        return other, None
    with open(other, newline="") as f:
        return other, list(csv.DictReader(f))


def _sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _prov_path(path: str) -> str:
    return os.path.splitext(path)[0] + "_provenance.json"


def load_provenance(path: str) -> dict | None:
    """The harness's <CSV base>_provenance.json beside path (None when absent)."""
    if not os.path.exists(_prov_path(path)):
        return None
    with open(_prov_path(path)) as f:
        return json.load(f)


def prov_matches(path: str, prov: dict | None) -> bool | None:
    """Whether the record's sha256 for this file is the file's own (None: no record)."""
    return None if prov is None else prov["outputs"].get(os.path.basename(path)) == _sha(path)


def verifier_settings(prov: dict | None, path: str) -> str:
    """The verifier's MATCH_BITS and hash variant behind the file at path: the run's record if
    it matches that file, else the code now, saying why."""
    if prov_matches(path, prov):
        return f"MATCH_BITS = {prov['match_bits']}, variant {prov['variant']} (recorded by the run)"
    why = "the run recorded none" if prov is None else "the run's record does not match this file"
    return (
        f"MATCH_BITS = {verify.MATCH_BITS}, variant {HASH_TAG} (server/verify.py"
        f" and edge/segments.py at analysis time; {why})"
    )


def samecam_section(path: str, prov: dict | None = None) -> list[str]:
    name, rows = _companion(path, "samecam")
    lines = ["", "## Same-camera footage the archive does not hold (false similarity)", ""]
    if rows is None:
        return lines + [f"Not run: no `{os.path.basename(name)}`."]
    lines += [
        "Verified with server/verify.py's own decision steps (exact SHA-256 lookup, then the "
        f"perceptual matcher; no seal check) at {verifier_settings(prov, name)}. Only an exact "
        "SHA-256 match with a valid seal proves origin; content_match or edited here is a false "
        "similarity (perceptual, not proof).",
        "",
        "Systematic set: archive = a clip's first 60 s cut like the edge; each upload is a later "
        "10 s window of the same clip (footage of the archived camera from a time the archive "
        "does not hold), 4.4 s off the segment grid, CRF 23.",
        "",
        "| Group | Uploads | False similarity | " + " | ".join(VERDICTS) + " |",
        "|---|---|---|" + "---|" * len(VERDICTS),
    ]
    for group, c in tally([r for r in rows if r["set"] == "systematic"], "category").items():
        lines.append(
            f"| {group} | {c.total()} | {_pct(similar_rate(c))} | "
            + " | ".join(str(c[v]) for v in VERDICTS)
            + " |"
        )
    fixture = [r for r in rows if r["set"] == "fixture"]
    lines += [
        "",
        "Listed cases (tests/fixtures/same_camera_negatives.json): "
        f"{sum(r['verdict'] in SIMILAR for r in fixture)} of {len(fixture)} uploads got a false"
        " similarity verdict. Upload pieces are times of the archived clip that the archive "
        "does not hold, except a piece written `<file>:a-b`, which is footage of another clip.",
        "",
        "| Clip | Archive s | Upload | CRF | Verdict | Spans |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r['clip']} | {r['archive_s']} | {r['upload']} | {r['crf']} | {r['verdict']} | "
        f"{r['spans'] or '-'} |"
        for r in fixture
    ]
    return lines


def spans_section(path: str, prov: dict | None = None) -> list[str]:
    name, rows = _companion(path, "spans")
    lines = ["", "## Span accuracy (Stage 2 exports)", ""]
    if rows is None:
        return lines + [f"Not run: no `{os.path.basename(name)}`."]
    clips = len({r["clip"] for r in rows})
    exports = len({r["export"] for r in rows})
    lines += [
        f"The {exports} make_exports.py copies of the first 6 segments of {clips} clips of at "
        "least 60 s, each verified against every segment of its clip at "
        f"{verifier_settings(prov, name)} and scored by make_exports.check(), the oracle "
        "(verdict, spans, missing recording). "
        "The export-level oracle pass rate is the share of exports with no oracle problem; it "
        "includes acceptable no_match outcomes (a no_match where the expected verdicts allow it, "
        f"last column). Problems per export: `{os.path.basename(name)}`.",
        "",
        "| Export | Exports | Verdict as expected | Export-level oracle pass | "
        "Oracle passes with no_match |",
        "|---|---|---|---|---|",
    ]
    for export, (n, ok, oracle, none) in span_scores(rows).items():
        lines.append(
            f"| {export} | {n} | {ok} ({_pct(ok / n)}) | {oracle} ({_pct(oracle / n)}) | {none} |"
        )
    return lines


def provenance_section(path: str, prov: dict | None) -> list[str]:
    lines = ["", "## Provenance", ""]
    name = os.path.basename(_prov_path(path))
    if prov is None:
        return lines + [
            f"The run recorded no generation environment (no `{name}`; the first run did not "
            "write one). The software line below is the analysis-time environment, which need "
            "not be the one that generated the data.",
            "",
            f"Software: {software()}.",
        ]
    for p in (path, *(_companion(path, part)[0] for part in ("samecam", "spans"))):
        if not os.path.exists(p):
            continue
        b, recorded = os.path.basename(p), prov["outputs"].get(os.path.basename(p))
        if recorded == _sha(p):
            lines.append(f"- `{b}`: sha256 matches the run's record.")
        else:
            lines.append(
                f"- **`{b}` does not match the run's record: its sha256 is `{_sha(p)}`, the "
                f"record says `{recorded}`. The record below does not describe this file.**"
            )
    libs = ", ".join(f"{k} {'.'.join(map(str, v))}" for k, v in prov["av_library_versions"].items())
    files = "; ".join(f"{p} sha256 `{sha}`" for p, sha in prov["input_files"].items())
    font = prov["drawtext_font"]
    run = []
    if "methods" in prov:  # recorded since the K2A v3 harness
        srcs = "; ".join(f"{p} `{sha}`" for p, sha in prov["hash_sources"].items())
        run = [
            f"- Run: methods {prov['methods']}"
            + (", hashes only (no verifier parts)" if prov["hashes_only"] else "")
            + f"; manifest `{prov['manifest']}`; clips from `{prov['videos']}`. Hash sources "
            f"sha256: {srcs}."
        ]
    lines += [
        f"- Code: git commit `{prov['git_commit']}`, tracked files "
        + ("**with uncommitted changes**" if prov["git_dirty"] else "clean")
        + f"; experiments/harness.py sha256 `{prov['harness_sha256']}`.",
        f"- Command: `{shlex.join(prov['command'])}`.",
        *run,
        f"- Inputs: {len(prov['clips'])} clips and {len(prov['fixture_clips'])} fixture clips "
        f"(path and sha256 of each in `{name}`); {files}; uv.lock sha256 "
        f"`{prov['uv_lock_sha256']}`.",
        f"- Builds: {prov['ffmpeg'].splitlines()[0]} (the whole `ffmpeg -version` output is in "
        f"the record); libx264 `{prov['x264']}`; overlay font `{font['path']}` (sha256 "
        f"`{font['sha256']}`); PyAV's FFmpeg {libs}.",
        f"- Python {prov['python']}; "
        + ", ".join(f"{k} {v}" for k, v in prov["packages"].items())
        + ".",
        "- Verifier: not run (--hashes-only)."
        if prov.get("hashes_only")
        else f"- Verifier: MATCH_BITS = {prov['match_bits']}, variant {prov['variant']}.",
        "",
        f"Software: {software()}.",
    ]
    return lines


def unranked(clips: set[str], prov: dict | None) -> tuple[list[str] | None, str]:
    """Input clips without a full 10 s segment (so without rows), with their length if the file
    is here, and where the input list came from. prov: a record that matches the CSV, else
    None; then experiments/results.csv (the harness's default list) if it holds every analysed
    clip, else the list is unknown (None)."""
    if prov is not None:
        paths, source = list(prov["clips"]), "the run's record"
    else:
        with open(RESULTS, newline="") as f:
            paths = [
                os.path.join("test_videos", FOLDER.get(r["category"], r["category"]), r["filename"])
                for r in csv.DictReader(f)
            ]
        if not clips <= {os.path.basename(p) for p in paths}:
            return None, "unknown, the clips are not all in experiments/results.csv"
        source = "experiments/results.csv"
    out = []
    for p in paths:
        name, full = os.path.basename(p), os.path.join(ROOT, p)
        if name in clips:
            continue
        if os.path.exists(full):
            with av.open(full) as c:
                name += f" ({c.duration / 1e6:.2f} s)" if c.duration else ""
        out.append(name)
    return out, source


# --- Report. ----------------------------------------------------------------------------------


def _f(x: float, digits: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


def _pct(x: float) -> str:
    return "n/a" if math.isnan(x) else f"{100 * x:.2f}%"


def _t(t: int | None) -> str:
    return "none" if t is None else str(t)


def _at(d: np.ndarray, t: int | None, beyond: bool = False) -> str:
    """Share of d within t (beyond: farther than t); n/a when there is no threshold."""
    if t is None or not d.size:
        return "n/a"
    return _pct(1 - rate(d, t) if beyond else rate(d, t))


def _min(d: np.ndarray) -> str:
    return str(int(d.min())) if d.size else "n/a"


def _max(d: np.ndarray) -> str:
    return str(int(d.max())) if d.size else "n/a"


def software() -> str:
    try:
        ff = subprocess.run(
            ["ffmpeg", "-version"], capture_output=True, text=True, timeout=30
        ).stdout.split("\n")[0]
    except OSError:
        ff = "ffmpeg not found"
    pkgs = ", ".join(
        f"{p} {version(p)}" for p in ("numpy", "av", "opencv-python-headless", "imagehash")
    )
    return f"Python {platform.python_version()}, {pkgs}, {ff} (at analysis time)"


def zero_far(n_max: int) -> float:
    """Where FAR 0 is drawn on the log axis: half a decade below 1 / n_max, the smallest nonzero
    FAR of the largest negative set, so a single false accept never plots at 0. n_max counts as
    at least 10^4, so the axis always reaches below the 0.1% line."""
    return 10**-0.5 / max(n_max, 10_000)


def far_x(far: np.ndarray, n_max: int) -> np.ndarray:
    return np.where(far > 0, far, zero_far(n_max))


def plot(data: dict, chosen: str, t_star: int | None, out_dir: str) -> list[str]:
    """ROC curves and the chosen variant's distance distributions; returns the file names."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator

    colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
    panels = [
        ("K2A v2 variants", [f"k2a_v2_{v}" for v in VARIANTS]),
        (
            f"K2A v2 {chosen} vs baselines",
            [f"k2a_v2_{chosen}", "k2a_v1", "phash", "dhash", "ahash"],
        ),
    ]
    n_max = max(m["neg"].size for m in data.values())
    zero = zero_far(n_max)
    decades = [10.0**k for k in range(-9, 1) if 10.0**k > 2 * zero]  # from 1 / n_max up
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    for row, (subset, label) in enumerate([(False, "all segments"), (True, "dark subset")]):
        for col, (title, methods) in enumerate(panels):
            ax = axes[row][col]
            for k, name in enumerate(methods):
                if name not in data:
                    continue
                m = data[name]
                neg = m["neg"][m["neg_dark"]] if subset else m["neg"]
                pos = m["pos"][m["pos_dark"]] if subset else m["pos"]
                if not neg.size or not pos.size:
                    continue
                ts = np.arange(0, int(max(neg.max(), pos.max())) + 1)
                far = np.searchsorted(np.sort(neg), ts, "right") / neg.size
                tpr = np.searchsorted(np.sort(pos), ts, "right") / pos.size
                ax.plot(far_x(far, n_max), tpr, color=colors[k], lw=2, label=name)
            ax.axvline(MAX_FAR, color="#9c9c9c", lw=1, ls="--")
            ax.set_xscale("log")
            ax.set_xlim(zero / 10**0.25, 1)
            ax.set_xticks(
                [zero, *decades], ["0", *(f"$10^{{{round(math.log10(x))}}}$" for x in decades)]
            )
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_ylim(0, 1.01)
            ax.grid(alpha=0.25)
            ax.set_title(f"{title}, {label}", fontsize=10)
            if row == 1:
                ax.set_xlabel("false-accept rate (log; 0 drawn apart at the left; dashed = 0.1%)")
            if col == 0:
                ax.set_ylabel("true-positive rate")
            if ax.get_legend_handles_labels()[0]:  # a tiny subset may have no dark pairs
                ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "roc_v2_roc.png"), dpi=150)
    plt.close(fig)
    if f"k2a_v2_{chosen}" not in data:
        return ["roc_v2_roc.png"]

    m = data[f"k2a_v2_{chosen}"]
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.arange(-0.5, 257.5, 2)
    series = [
        ("benign positives", m["pos"]),
        ("same-clip negatives", m["neg"][m["same"]]),
        ("unrelated negatives", m["neg"][~m["same"]]),
    ]
    for k, (label, d) in enumerate(series):
        if d.size:
            ax.hist(d, bins=bins, density=True, histtype="step", lw=2, color=colors[k], label=label)
    if t_star is not None:
        ax.axvline(t_star + 0.5, color="#191919", lw=1, ls="--", label=f"t = {t_star}")
    ax.set_yscale("log")
    ax.set_xlabel(f"Hamming distance, K2A v2 variant {chosen} (of 256 bits)")
    ax.set_ylabel("density (log)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "roc_v2_dist.png"), dpi=150)
    plt.close(fig)
    return ["roc_v2_roc.png", "roc_v2_dist.png"]


def _check_labels(path: str, conditions: set[str], sources: set[str]) -> None:
    unknown = (conditions - {"orig", *BENIGN, *PHOTOMETRIC}) | (sources - set(SOURCES))
    if unknown:
        raise SystemExit(f"unknown conditions or sources in {path}: {sorted(unknown)}")


def intro(
    path: str, title: str, first: list[dict], m0: dict, prov: dict | None, dark: set[str],
    manifest: list[dict] | None = None,
) -> tuple[list[str], list[str]]:  # fmt: skip
    """The report's title and data paragraph, and the sources present. first: one method's
    rows (every method has the same segments); m0: its method_data. manifest: the held-out clip
    list, whose reason column defines the dark subset (None: the dev rule, the darkest clips)."""
    orig_rows = [r for r in first if r["condition"] == "orig"]
    n_seg = len({(r["clip"], r["segment"]) for r in orig_rows})
    sources = [s for s in SOURCES if s in {r["source"] for r in orig_rows}]
    clips = sorted({r["clip"] for r in orig_rows})
    cats = sorted({r["category"] for r in first})
    match = prov_matches(path, prov)
    record = {
        None: "no provenance record",
        True: "matches the run's provenance record",
        False: "**does not match the run's provenance record**",
    }[match]
    lines = [
        f"# {title}",
        "",
        f"Data: `{os.path.basename(path)}` (sha256 `{_sha(path)}`; {record}).",
        f"{len(clips)} clips in {len(cats)} categories; {n_seg} full 10 s segments, each as "
        f"{', '.join(sources)} footage.",
        "Pairs: a positive is a segment and its own benign copy in the same source; a negative is "
        "two original segments of one source only (no mixed-exposure pairs), and the "
        f"{len(sources)} sources are pooled.",
    ]
    if manifest is None:
        lumas = sorted({float(r["clip_luma"]) for r in orig_rows if r["clip"] in dark})
        luma = f"{_f(lumas[0], 1)} to {_f(lumas[-1], 1)}" if lumas else "n/a"
        # the record's clip list only if it describes this CSV
        skipped, source = unranked(set(clips), prov if match else None)
        if match is False:
            source += ", since the run's record does not match this CSV"
        lines.append(
            f"Dark subset: the {len(dark)} darkest eligible clips (at least one full segment), "
            f"ranked by the mean 32x32 luma of each clip's first 10 s only (v2_precheck's measure;"
            f" {luma}), plus every low-light segment. Not ranked (no full 10 s segment, so no "
            "rows): "
            + ("unknown" if skipped is None else ", ".join(skipped) or "none")
            + f" (input list: {source})."
        )
    else:
        lines.append(
            "Dark subset: the clips the manifest selected for darkness (reason = dark; "
            f"{len(dark & set(clips))} with rows), plus every low-light segment."
        )
    lines += [
        f"Positives: {m0['pos'].size} (same segment after {', '.join(BENIGN)}). Negatives: "
        f"{m0['neg'].size} pairs of different segments within one source, same clip included "
        f"({int((~m0['same']).sum())} unrelated = different clips, {int(m0['same'].sum())} "
        "same-clip). A match is distance <= t.",
    ]
    if _subset(cats, clips):
        lines += ["", f"**SUBSET RUN ({len(clips)} clips): not a study result.**"]
    return lines, sources


def _subset(cats, clips) -> bool:
    return len(cats) < 6 or len(clips) < 50


def method_head(held: str = "Held-out") -> list[str]:
    return [
        f"| Method | Bits | Set bits {' / '.join(SOURCES)} | AUC | d' | EER | Min unrelated | "
        f"Min same-clip | Max benign | Rule t | FAR at t | TPR at t | {held} TPR | "
        f"{held} dark TPR |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]


def method_row(name: str, m: dict, bits: int, t: int | None, folds: list[dict]) -> str:
    """One method's row of the all-methods table."""
    sb = " / ".join(
        _f(float(m["set_bits"][m["set_src"] == s].mean()), 1)
        if (m["set_src"] == s).any()
        else "n/a"
        for s in SOURCES
    )
    mx = "/".join(_max(m["pos"][m["pos_cond"] == k]) for k in BENIGN)
    return (
        f"| {name} | {bits} | {sb} | {_f(auc(m['pos'], m['neg']))} | "
        f"{_f(d_prime(m['pos'], m['neg']), 2)} | {_pct(eer(m['pos'], m['neg']))} | "
        f"{_min(m['neg'][~m['same']])} | {_min(m['neg'][m['same']])} | {mx} | {_t(t)} | "
        f"{_at(m['neg'], t)} | {_at(m['pos'], t)} | "
        f"{_pct(pooled(folds, 'tp', 'pos'))} | "
        f"{_pct(pooled(folds, 'tp_dark', 'dark'))} |"
    )


COLLISION_HEAD = [
    "| Method | Source | Negatives | Min unrelated | Min same-clip | Unrelated at 0 bits |",
    "|---|---|---|---|---|---|",
]


def collision_rows(name: str, m: dict, sources: list[str]) -> list[str]:
    """Per source: its negatives, closest unrelated and same-clip pairs, unrelated at 0 bits."""
    out = []
    for s in sources:
        here = m["neg_src"] == s
        u = m["neg"][here & ~m["same"]]
        out.append(
            f"| {name} | {s} | {int(here.sum())} | {_min(u)} | "
            f"{_min(m['neg'][here & m['same']])} | {int((u == 0).sum())} |"
        )
    return out


def report(path: str, out_dir: str) -> str:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    _check_labels(path, {r["condition"] for r in rows}, {r["source"] for r in rows})
    prov = load_provenance(path)
    dark = dark_clips(rows)
    cats = sorted({r["category"] for r in rows})
    methods = list(dict.fromkeys(r["method"] for r in rows))
    by_method = {m: [r for r in rows if r["method"] == m] for m in methods}
    bits = {m: int(by_method[m][0]["bits"]) for m in methods}
    data = {m: method_data(by_method[m], dark) for m in methods}
    rule_t = {m: threshold(data[m], bits[m], cats) for m in methods}
    folds = {m: loco(data[m], bits[m], cats) for m in methods}
    dark_tpr = {
        v: pooled(folds[f"k2a_v2_{v}"], "tp_dark", "dark")
        for v in VARIANTS
        if f"k2a_v2_{v}" in data
    }
    chosen = registered_variant(dark_tpr)
    cname = f"k2a_v2_{chosen}"
    c, t_star = data.get(cname), rule_t.get(cname)
    m0 = data[methods[0]]  # pair counts are the same for every method
    title = "K2A v2 ROC study (iteration 2, Stage 3)"
    lines, sources = intro(path, title, by_method[methods[0]], m0, prov, dark)
    if c is None:
        decision = (
            f"**Chosen: variant {chosen}, no data.** The rule keeps {KEEP_VARIANT} unless another "
            f"variant beats it, and nothing beats missing data; but this CSV has no `{cname}` "
            "rows, so there is no threshold or rate to report."
        )
    elif t_star is None:
        decision = (
            f"**Chosen: variant {chosen}, no threshold**: no t meets the rule, so its false-accept"
            " and true-positive rates are n/a."
        )
    else:
        decision = (
            f"**Chosen: variant {chosen}, threshold {t_star} bits** (false-accept rate "
            f"{_at(c['neg'], t_star)}, true-positive rate {_at(c['pos'], t_star)}, "
            f"dark {_at(c['pos'][c['pos_dark']], t_star)})."
        )
    if c is not None and math.isnan(dark_tpr[chosen]):
        decision += (
            f" Variant {chosen} had no held-out dark data (TPR n/a); the rule keeps it anyway."
        )
    lines += [
        "",
        "## Decision (rule registered 2026-12-13)",
        "",
        "Threshold: the largest t with zero held-out unrelated matches (every leave-one-category-"
        f"out fold) and a false-accept rate over all negatives <= {MAX_FAR:.1%}. Variant: keep "
        f"{KEEP_VARIANT} unless another variant wins held-out true-positive rate on the dark "
        "subset.",
        "",
        "Held-out dark TPR: " + ", ".join(f"{v} {_pct(x)}" for v, x in dark_tpr.items()) + ".",
        "",
        decision,
        "",
        f"## All methods ({', '.join(sources)} pooled)",
        "",
        "Baselines hash each bucket's middle frame (8 x 64 bits). Set bits are means over original"
        " segments. Max benign = largest positive distance per condition ("
        + "/".join(BENIGN)
        + "). Rates at t are n/a without a threshold; held-out rates count a fold without one as "
        "matching nothing.",
        "",
        *method_head(),
    ]
    lines += [method_row(n, data[n], bits[n], rule_t[n], folds[n]) for n in methods]
    lines += [
        "",
        "## Collisions per source",
        "",
        "What drives the pooled minima: per method and source, the negatives within that source, "
        "its closest unrelated and same-clip pairs, and its unrelated pairs at 0 bits (identical "
        "hashes of two different clips).",
        "",
        *COLLISION_HEAD,
    ]
    lines += [x for n in methods for x in collision_rows(n, data[n], sources)]
    lines += [
        "",
        "## Dark subset",
        "",
        "Negatives here are pairs of two dark segments; t is the rule threshold from all data.",
        "",
        "| Method | Positives | Negatives | AUC | d' | EER | Min unrelated | TPR at t | FAR at t |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name in methods:
        m, t = data[name], rule_t[name]
        p, nd = m["pos"][m["pos_dark"]], m["neg_dark"]
        n = m["neg"][nd]
        lines.append(
            f"| {name} | {p.size} | {n.size} | {_f(auc(p, n))} | {_f(d_prime(p, n), 2)} | "
            f"{_pct(eer(p, n))} | {_min(m['neg'][nd & ~m['same']])} | {_at(p, t)} | "
            f"{_at(n, t)} |"
        )
    lines += [
        "",
        "## Leave-one-category-out",
        "",
        "Per fold, t is chosen by the registered rule on the other categories only and scored on "
        "the held-out one: its positives, and the held-out negatives (pairs with at least one "
        "segment in the held-out category, same clip included). A fold without a t (none) "
        "matches nothing. Shown for the chosen variant and each baseline that gets a threshold.",
    ]
    shown = [cname] if c is not None else []
    shown += [b for b in BASELINES if b in data and any(f["t"] is not None for f in folds[b])]
    for name in shown:
        lines += [
            "",
            f"### {name}",
            "",
            "| Held-out category | t | TPR | Dark TPR | False accepts | FAR | Unrelated false "
            "accepts |",
            "|---|---|---|---|---|---|---|",
        ]
        for f in folds[name]:
            lines.append(
                f"| {f['cat']} | {_t(f['t'])} | {f['tp']}/{f['pos']} | {f['tp_dark']}/{f['dark']}"
                f" | {f['fa']}/{f['neg']} | {_pct(f['fa'] / f['neg'] if f['neg'] else NAN)} | "
                f"{f['fa_unrelated']} |"
            )
    lines += [
        "",
        "## FAR / TPR at fixed thresholds (K2A v2, all segments)",
        "",
        "| Variant | " + " | ".join(f"t = {t}" for t in GRID) + " |",
        "|---|" + "---|" * len(GRID),
    ]
    for v in VARIANTS:
        m = data.get(f"k2a_v2_{v}")
        if m is not None:
            cells = [f"{_pct(rate(m['neg'], t))} / {_pct(rate(m['pos'], t))}" for t in GRID]
            lines.append(f"| {v} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Photometric edits (detection rates only; not used for the threshold)",
        "",
        "Share of edited segments (original footage) farther than the method's rule threshold, "
        "i.e. that would not get a content match; n/a without a threshold. This measures what "
        "the hash notices, not tampering in general.",
        "",
        "| Method | t | " + " | ".join(PHOTOMETRIC) + " |",
        "|---|---|" + "---|" * len(PHOTOMETRIC),
    ]
    for name in methods:
        m, t = data[name], rule_t[name]
        cells = [_at(m["edit"][m["edit_cond"] == k], t, beyond=True) for k in PHOTOMETRIC]
        lines.append(f"| {name} | {_t(t)} | " + " | ".join(cells) + " |")
    lines += samecam_section(path, prov) + spans_section(path, prov)
    lines += ["", "## Figures", ""]
    lines += [f"![{n}]({n})" for n in plot(data, chosen, t_star, out_dir)]
    lines += provenance_section(path, prov)
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "roc_v2.md"), "w") as f:
        f.write(text)
    return text


# --- K2A v3 reports. --------------------------------------------------------------------------


def load_by_method(path: str) -> tuple[list[str], dict[str, list[tuple]]]:
    """The CSV's columns and its rows (tuples) per method, methods in first-seen order.
    Repeated values are interned: a v3 held-out CSV has about 800k rows."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        cols = next(reader)
        mi, hi = cols.index("method"), cols.index("hash")
        groups: dict[str, list[tuple]] = {}
        for r in reader:
            groups.setdefault(r[mi], []).append(
                tuple(x if k == hi else sys.intern(x) for k, x in enumerate(r))
            )
    if not groups:
        raise SystemExit(f"no rows in {path}")
    ci, si = cols.index("condition"), cols.index("source")
    every = [r for g in groups.values() for r in g]
    _check_labels(path, {r[ci] for r in every}, {r[si] for r in every})
    # every method must hold the same rows, so clips, categories and darkness from one hold
    key = [cols.index(c) for c in ("source", "category", "clip", "segment", "clip_luma",
                                   "condition")]  # fmt: skip
    ref_name, ref = None, None
    for name, g in groups.items():
        rows = [tuple(r[i] for i in key) for r in g]
        here = set(rows)
        if len(here) != len(rows):
            raise SystemExit(f"{path}: {name} repeats a (source, clip, segment, condition) row")
        if ref is None:
            ref_name, ref = name, here
        elif here != ref:
            raise SystemExit(
                f"{path}: {name} does not cover the same (source, category, clip, segment, "
                f"clip_luma, condition) rows as {ref_name}"
            )
    return cols, groups


def coverage(
    path: str, prov: dict | None, clips: set[str], manifest: str
) -> tuple[list[str], list[str], list[str]]:
    """Is the CSV at path a complete, recorded run of the manifest? Returns (why not, manifest
    clips the run's record lists but without rows, i.e. no full 10 s segment, manifest clips not
    in the run). Nothing is decoded: the record's clip list says which clips the run was given."""
    with open(manifest, newline="") as f:
        names = [r["filename"] for r in csv.DictReader(f)]
    why, ran = [], set()
    if prov is None:
        why.append("the run has no provenance record")
    elif not prov_matches(path, prov):
        why.append("the run's provenance record does not match this CSV")
    else:
        ran = {os.path.basename(p) for p in prov["clips"]}
        if _sha(manifest) not in prov["input_files"].values():
            why.append(
                f"the run's record does not list `{os.path.basename(manifest)}` (this sha256) as "
                "its clip list"
            )
        opts = [a.split("=")[0] for a in prov["command"]]
        if any(len(o) > 2 and "--limit".startswith(o) for o in opts):  # argparse takes prefixes
            why.append("the run used --limit")
    no_rows = [n for n in names if n not in clips and n in ran]
    absent = [n for n in names if n not in clips and n not in ran]
    if absent:
        why.append(f"{len(absent)} of {len(names)} manifest clips are not in the run")
    return why, no_rows, absent


def _rows(cols: list[str], group: list[tuple]) -> list[dict]:
    return [dict(zip(cols, r, strict=True)) for r in group]


def _candidate(name: str, t: int | None) -> dict | None:
    return None if t is None else {"method": name, "t": t}


def _registered_line(k: int, label: str, name: str, stats: dict) -> str:
    if name not in stats:
        return f"{k}. {label} (`{name}`): **not registered** (no rows)."
    s = stats[name]
    if s["t"] is None:
        return f"{k}. {label} (`{name}`): **not registered** (no threshold under the rule)."
    return (
        f"{k}. {label} (`{name}`): t = {s['t']} (TPR at t {_pct(s['tpr'])}, leave-one-category-"
        f"out dark TPR {_pct(s['dark'])})."
    )


def study_v3_dev(path: str, out_dir: str) -> str:
    """The v3 dev screening (roc_v3_dev.md) and the registration for the held-out run
    (roc_v3_dev_registration.json)."""
    cols, groups = load_by_method(path)  # every method covers the same rows
    missing = [n for n in (*(V3 + v for v in hash_v3.VARIANTS), "phash") if n not in groups]
    if missing:
        raise SystemExit(
            f"{path} lacks {len(missing)} registration candidates (first: {missing[0]}): a "
            "registration needs every k2a_v3 code and phash"
        )
    methods = list(groups)
    first = _rows(cols, groups[methods[0]])
    clips = {r["clip"] for r in first}
    with open(RESULTS, newline="") as f:
        stray = sorted(clips - {r["filename"] for r in csv.DictReader(f)})
    if stray:  # registering from held-out clips would void the held-out test
        raise SystemExit(f"{len(stray)} clips of {path} are not dev clips, first: {stray[0]}")
    prov, dark = load_provenance(path), dark_clips(first)
    why, _, _ = coverage(path, prov, clips, RESULTS)
    cats = sorted({r["category"] for r in first})
    title = "K2A v3 dev screening (iteration 2)"
    lines, sources = intro(path, title, first, method_data(first, dark), prov, dark)
    stats = {}
    for name in methods:  # one method's pair data at a time: all of them need gigabytes
        rows = first if name == methods[0] else _rows(cols, groups[name])
        bits = int(rows[0]["bits"])
        m = method_data(rows, dark)
        t, folds = threshold(m, bits, cats), loco(m, bits, cats)
        stats[name] = {
            "t": t,
            "dark": pooled(folds, "tp_dark", "dark"),
            "tpr": NAN if t is None else rate(m["pos"], t),
            "row": method_row(name, m, bits, t, folds),
            "collisions": collision_rows(name, m, sources),
        }
    grid = sorted(  # codes with a rule t first, so the registered code (if any) leads
        (n for n in methods if n.startswith(V3) and n != DCT),
        key=lambda n: (stats[n]["t"] is None, _desc(stats[n]["dark"]), _desc(stats[n]["tpr"]), n),
    )
    winner = registered_v3({n: (s["t"], s["dark"], s["tpr"]) for n, s in stats.items()})
    t_of = {n: s["t"] for n, s in stats.items()}
    reg = {
        "v3": None if winner is None else _candidate(winner, t_of[winner]),
        "dct": _candidate(DCT, t_of.get(DCT)),
        "phash": _candidate("phash", t_of.get("phash")),
        "dev_csv": os.path.basename(path),
        "dev_csv_sha256": _sha(path),
        "subset_run": bool(why),  # the held-out report makes no decision from such a file
        "subset_reasons": why,
        "dev_rule_t": t_of,  # every method's dev rule t: the exploratory held-out table only
    }
    v3_line = (
        _registered_line(1, f"K2A v3 {winner.removeprefix(V3)}", winner, stats)
        if winner
        else f"1. K2A v3 ({len(grid)} grid codes): **none registered**: no grid code gets a "
        "threshold under the rule."
    )
    lines += [
        "",
        "## Registration for the held-out run",
        "",
        "Rule (registered 2026-12-13, unchanged): for every method, the largest t with zero "
        "unrelated matches in every leave-one-category-out fold and a false-accept rate over all "
        f"negatives (same-clip pairs included) <= {MAX_FAR:.1%}. The v3 code: among the grid "
        "codes (dct apart) that get a t, the highest pooled leave-one-category-out (LOCO) dark "
        "TPR, then the highest TPR at t, then name order; dct and pHash-512 are registered at "
        "their own rule t. LOCO here is within these dev clips, not the held-out set. The "
        "held-out run tests the candidates once, in this order; the first that passes is the "
        "system's hash.",
        "",
        v3_line,
        _registered_line(2, "DCT-256", DCT, stats),
        _registered_line(3, "pHash-512", "phash", stats),
        "",
        "Written to `roc_v3_dev_registration.json` with this CSV's sha256. Commit it before the "
        "held-out set is hashed.",
        *(
            [
                "",
                "**SUBSET / INCOMPLETE DEV RUN: the registration is marked subset_run, and the "
                "held-out report makes no decision from it.** Why: " + "; ".join(why) + ".",
            ]
            if why
            else []
        ),
        "",
        f"## All methods ({', '.join(sources)} pooled)",
        "",
        "Columns as in roc_v2.md; LOCO = leave-one-category-out within the dev clips. The other "
        "methods first, in CSV order, then the grid codes: those with a rule t first, then by LOCO "
        "dark TPR, TPR at t and name.",
        "",
        *method_head("LOCO"),
        *(stats[n]["row"] for n in methods if n not in grid),
        *(stats[n]["row"] for n in grid),
        "",
        "## Factor summary (grid codes)",
        "",
        "Grid code = `<norm>.<ref>.<second>.<pattern>` (k2a/hash_v3.py). Per factor and level: "
        "the grid codes with that level, how many get a rule threshold, and the best and median "
        "LOCO dark TPR over them (codes without dark data left out).",
        "",
        "| Factor | Level | Codes | With a threshold | Best LOCO dark TPR | Median LOCO dark TPR |",
        "|---|---|---|---|---|---|",
    ]
    for k, (factor, levels) in enumerate(zip(FACTORS, LEVELS, strict=True)):
        for level in levels:
            codes = [n for n in grid if n.removeprefix(V3).split(".")[k] == level]
            if not codes:
                continue
            tprs = [stats[n]["dark"] for n in codes if not math.isnan(stats[n]["dark"])]
            lines.append(
                f"| {factor} | {level} | {len(codes)} | "
                f"{sum(stats[n]['t'] is not None for n in codes)} | "
                f"{_pct(max(tprs, default=NAN))} | "
                f"{_pct(float(np.median(tprs)) if tprs else NAN)} |"
            )
    shown = dict.fromkeys([*grid[:5], DCT, "phash", "k2a_v2_d"])  # grid[0]: the registered code
    lines += [
        "",
        "## Collisions per source (top 5 grid codes in table order, dct, pHash, v2 d)",
        "",
        *COLLISION_HEAD,
        *(x for n in shown if n in stats for x in stats[n]["collisions"]),
    ]
    lines += provenance_section(path, prov)
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "roc_v3_dev.md"), "w") as f:
        f.write(text)
    with open(os.path.join(out_dir, "roc_v3_dev_registration.json"), "w") as f:
        json.dump(reg, f, indent=2)
        f.write("\n")
    return text


def study_v3_heldout(path: str, out_dir: str, registration: str, manifest: str) -> str:
    """The held-out run (roc_v3_heldout.md): each registered (method, t) tested once."""
    with open(registration) as f:
        reg = json.load(f)
    with open(manifest, newline="") as f:
        man = list(csv.DictReader(f))
    if not man or "reason" not in man[0]:
        raise SystemExit(f"{manifest}: no rows or no reason column (random | dark)")
    cols, groups = load_by_method(path)  # every method covers the same rows
    methods = list(groups)
    first = _rows(cols, groups[methods[0]])
    clips = {r["clip"] for r in first}
    stray = sorted(clips - {r["filename"] for r in man})
    if stray:
        raise SystemExit(f"{len(stray)} clips of {path} are not in {manifest}, first: {stray[0]}")
    cands = {k: reg[k] for k in ("v3", "dct", "phash") if reg.get(k)}
    absent = [c["method"] for c in cands.values() if c["method"] not in groups]
    if absent:
        raise SystemExit(f"registered methods without rows in {path}: {absent}")
    prov, dark = load_provenance(path), dark_from_manifest(man)
    why, no_rows, not_run = coverage(path, prov, clips, manifest)
    if reg.get("subset_run"):
        why.append("the registration comes from a subset or incomplete dev run")
    recorded = (prov.get("registration") or {}) if prov_matches(path, prov) else None
    if recorded is not None and recorded.get("sha256") != _sha(registration):
        why.append("the run's record does not name this registration file (sha256)")
    title = "K2A v3 held-out run (iteration 2)"
    lines, _ = intro(path, title, first, method_data(first, dark), prov, dark, man)
    dev_t = reg.get("dev_rule_t", {})
    tested, explore = {}, []
    for name in methods:  # one method's pair data at a time
        rows = first if name == methods[0] else _rows(cols, groups[name])
        m = method_data(rows, dark)
        u, sc = m["neg"][~m["same"]], m["neg"][m["same"]]
        for key, c in cands.items():
            if c["method"] == name:
                t = c["t"]
                n_fa = int((m["neg"] <= t).sum())
                tested[key] = (
                    f"| {key} | `{name}` | {t} | {_pct(rate(m['pos'], t))} | "
                    f"{_pct(rate(m['pos'][m['pos_dark']], t))} | "
                    f"{int((u <= t).sum())}/{u.size} | {_pct(rate(sc, t))} "
                    f"({int((sc <= t).sum())}/{sc.size}) | "
                    f"{_pct(rate(m['neg'], t))} ({n_fa}/{m['neg'].size}) | ",
                    heldout_pass(m["neg"], m["same"], t),
                )
        t = dev_t.get(name)
        cells = [f"{_pct(rate(m['neg'], x))} / {_pct(rate(m['pos'], x))}" for x in HELDOUT_GRID]
        at = "n/a" if t is None else f"{_pct(rate(m['neg'], t))} / {_pct(rate(m['pos'], t))}"
        explore.append(
            f"| {name} | {_min(u)} | {_min(sc)} | {' | '.join(cells)} | {_t(t)} | {at} |"
        )
    passed = {k: ok for k, (_, ok) in tested.items()}
    lines += [
        "",
        f"Registration: `{os.path.basename(registration)}` (sha256 `{_sha(registration)}`), "
        f"from dev CSV `{reg['dev_csv']}` (sha256 `{reg['dev_csv_sha256']}`)"
        + (
            f"; the run's record names `{recorded['path']}` from commit `{recorded['commit']}`."
            if recorded
            else "."
        ),
        f"Manifest: `{os.path.basename(manifest)}` (sha256 `{_sha(manifest)}`). "
        f"{len(clips)} of {len(man)} manifest clips have rows; in the run's record but without "
        f"a full 10 s segment: {', '.join(no_rows) or 'none'}; not in the run: "
        + (", ".join(not_run[:10]) or "none")
        + (f" and {len(not_run) - 10} more" if len(not_run) > 10 else "")
        + ".",
        "",
        "## Decision",
        "",
        "Each registered (method, t) is tested once on the held-out clips. It passes with zero "
        "unrelated matches (pairs of two different clips within t; a tie at t is a match) and a "
        f"false-accept rate over all held-out negatives, same-clip pairs included, <= "
        f"{MAX_FAR:.1%}. The first candidate that passes, in the registered order, is the "
        "system's hash.",
        "",
        "| Candidate | Method | t | TPR | Dark TPR | Unrelated matches | Same-clip matches | "
        "FAR (all negatives) | Pass |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key in ("v3", "dct", "phash"):
        if key in tested:
            row, ok = tested[key]
            lines.append(row + ("**yes**" if ok else "no") + " |")
        else:
            lines.append(f"| {key} | not registered | - | - | - | - | - | - | no |")
    decision = (
        "**SUBSET / INCOMPLETE RUN: no decision.** Why: " + "; ".join(why) + "."
        if why
        else f"**Decision: {system_choice(reg, passed)}**"
    )
    lines += [
        "",
        decision,
        "",
        "## Exploratory: every method (not used for the decision)",
        "",
        "Held-out closest pairs, and FAR / TPR at fixed thresholds and at each method's dev rule "
        "t (from the registration file; none when the dev rule gave none). Looking at these does "
        "not change the decision above.",
        "",
        "| Method | Min unrelated | Min same-clip | "
        + " | ".join(f"t = {x}" for x in HELDOUT_GRID)
        + " | Dev rule t | At dev rule t |",
        "|---|---|---|" + "---|" * len(HELDOUT_GRID) + "---|---|",
        *explore,
    ]
    lines += provenance_section(path, prov)
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "roc_v3_heldout.md"), "w") as f:
        f.write(text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", nargs="?", default=os.path.join(ROOT, "experiments", "results_v2.csv"))
    ap.add_argument("--out-dir", help="default: the CSV's folder")
    ap.add_argument("--study", choices=("v2", "v3-dev", "v3-heldout"), default="v2")
    ap.add_argument("--registration", help="v3-heldout: the dev run's registration JSON")
    ap.add_argument("--manifest", help="v3-heldout: the held-out clip list (reason column)")
    args = ap.parse_args()
    if args.study == "v3-heldout" and not (args.registration and args.manifest):
        ap.error("--study v3-heldout needs --registration and --manifest")
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.csv))
    os.makedirs(out_dir, exist_ok=True)
    if args.study == "v2":
        print(report(args.csv, out_dir))
    elif args.study == "v3-dev":
        print(study_v3_dev(args.csv, out_dir))
    else:
        print(study_v3_heldout(args.csv, out_dir, args.registration, args.manifest))


if __name__ == "__main__":
    main()

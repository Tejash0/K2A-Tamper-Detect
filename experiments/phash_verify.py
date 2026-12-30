"""pHash-512 with the weighted vote in the real verifier, side by side with today's hash.

compare.py gave each hash the copy's place in time. Here server/verify.py's matcher has to find it.
The matcher's source is loaded and SWAPS changes the few lines that depend on the hash, so both
hashes run through the same logic. server/verify.py itself is not touched.

Uploads per clip (archive: every segment of the clip, or its first 60 s for "later"):
  exports        the 16 of make_exports.py, scored by its check()
  heavy, fps15   the export concat3 (segments 2 to 4) at CRF 35 and at 15 frames per second
  swap1, swap2   0 to 30 s of the clip at CRF 28, the 1 or 2 s from 12.3 s on replaced by what
                 follows 45 s
  later          10 s windows of the clip after its first 60 s, as harness.samecam_clip
  others, all    the export crf28 against all other clips of the set, and against all clips

Settings: MATCH_BITS is compare.py's limit for this hash. The others come from the 60 development
clips by today's proportions (see calibrate()), and are frozen before the exam.

Exam rules, written on 2026-12-27 before the first run. The exam is heldout2_manifest.csv, run once.
The hash passes if all hold:
1. No honest copy (HONEST or exact) is called edited.
2. No later window is called content_match or edited.
3. No copy is called content_match or edited against the other clips.
4. More honest copies (HONEST) are content_match than with today's hash: the 95 % interval of the
   difference, from resampling clips, is above zero.
5. At least as many known edits (EDITS) are called edited as with today's hash.
6. No more exports, heavy and fps15 included, name footage they do not hold than with today's hash.
Robbery135 replays its own footage (known from heldout2_verifier.md): it is left out of the rules
and shown separately. A match under rule 3 between clips that show the same footage, judged from the
pictures and not from a hash, is listed and not counted.
Nothing is tuned after the exam.

Usage: phash_verify.py --calibrate
       phash_verify.py --set dev|exam [--workers N] [--limit N]
       phash_verify.py --set dev|exam --report
Output: experiments/.cache/phash_verify/ (a finished clip is not run again)
"""

import argparse
import csv
import functools
import glob
import inspect
import json
import os
import re
import sys
import time
import types
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import av
import compare
import harness as H
import make_exports as me
import numpy as np
import search as s
import search_prepare as sp

from k2a import hash_v3
from server import verify

H.NOTES = False  # the system stores no brightness notes
OUT = os.path.join(H.ROOT, "experiments", ".cache", "phash_verify")
EXP = os.path.join(H.ROOT, "experiments")
SETS = {  # manifest, videos, results of today's hash from the earlier verifier runs
    "dev": ("results.csv", "test_videos", ".cache/v31_bareA/results"),
    "exam": ("heldout2_manifest.csv", "videos", "results_v31_heldout2_bare"),
}
REPLAY = "Robbery135_x264.mp4"
SAME_FOOTAGE = {  # pairs a person found to share footage, by looking at the pictures (rule 3)
    # Both start with the same 7.5 s title of one channel.
    frozenset({"Robbery005_x264.mp4", "Vandalism010_x264.mp4"}),
}
HONEST = ("concat3", "crf23", "crf28", "half", "trim_start", "trim_end", "trim_both", "heavy",
          "fps15")  # fmt: skip
EDITS = ("cut_segment", "cut_mid", "splice", "replace", "swap1", "swap2")
SIMILAR = ("content_match", "edited")
WRONG_PLACE = "the export holds no such footage there"  # make_exports.check()
RESAMPLES, SEED = 2000, 20261228

# Filled from --calibrate and the development runs; NOISE is not one of verify.py's own names.
SETTINGS = {
    "MATCH_BITS": 161,
    "AMBIGUOUS_BITS": 161,
    "FAR_BITS": 109,
    "DIFF_BITS": 55,
    "CHANGED_BITS": 219,
    "CHANGED_RATE": 185,
    "EVIDENCE_BITS": 15,
    "EVIDENCE_RATE": 8,
}
NOISE = 10

SWAPS = (
    ("_BITS = [1 << i for i in range(32)]", "_BITS = [1 << i for i in range(64)]"),
    ("_SHIFTS = np.arange(32, dtype=np.uint64)", "_SHIFTS = np.arange(64, dtype=np.uint64)"),
    ("int(x) & 0xFFFFFFFF", "int(x) & 0xFFFFFFFFFFFFFFFF"),
    ("np.zeros((len(b) + 1, 32), dtype=np.int32)", "np.zeros((len(b) + 1, 64), dtype=np.int32)"),
    (
        "    def means(self, starts: np.ndarray) -> np.ndarray:\n",
        "    def weights(self, starts: np.ndarray) -> np.ndarray:\n"
        '        """0 to 15 per bit: how far the bucket\'s frames agree (search.codes_of)."""\n'
        '        lo = np.searchsorted(self.t, starts, "left")\n'
        '        hi = np.searchsorted(self.t, starts + BUCKET_US, "left")\n'
        "        n = (hi - lo)[:, None]\n"
        "        lead = 2 * (self.cum[hi] - self.cum[lo]) - n\n"
        "        return np.rint(15 * np.abs(lead) / np.maximum(n, 1)).astype(np.int64)\n\n"
        "    def means(self, starts: np.ndarray) -> np.ndarray:\n",
    ),
    ("        up, n = tr.words(starts)\n",
     "        up, n = tr.words(starts)\n        w = tr.weights(starts)\n"),
    ("rec = hash_v2.words_of(row.k2a)", "rec = words_of(row.k2a)"),
    (
        "(u ^ rec[k]).bit_count(), rec[k], u)",
        "int(((np.uint64(u ^ rec[k]) >> _SHIFTS) & np.uint64(1)).astype(np.int64) @ w[k]),"
        " rec[k], u)",
    ),
    ("in enumerate(hash_v2.words_of(c.k2a)", "in enumerate(words_of(c.k2a)"),
    ("noise = max(1, math.isqrt(best[0] + 1))",
     "noise = max(NOISE, math.isqrt(NOISE * (best[0] + 1)))"),
)  # fmt: skip


def words_of(dig: str) -> list[int]:
    raw = bytes.fromhex(dig.removeprefix("0x"))
    if len(raw) != 64:
        raise ValueError(f"expected 64 bytes, got {len(raw)}")
    return [int.from_bytes(raw[i : i + 8], "big") for i in range(0, 64, 8)]


def matcher_source(source: str) -> str:
    """server/verify.py for the 512-bit hash. Every change must fit exactly once."""
    for old, new in SWAPS:
        if source.count(old) != 1:
            raise SystemExit(f"server/verify.py has changed: {source.count(old)} times {old!r}")
        source = source.replace(old, new)
    for name, value in SETTINGS.items():
        source, n = re.subn(rf"^{name} = \d+\b", f"{name} = {value}", source, flags=re.M)
        if n != 1:
            raise SystemExit(f"server/verify.py has changed: {n} times {name}")
    return source


def load_matcher(source: str) -> types.ModuleType:
    mod = types.ModuleType("phash_matcher")
    mod.words_of, mod.NOISE = words_of, NOISE
    sys.modules[mod.__name__] = mod  # dataclass looks its module up
    exec(compile(source, mod.__name__, "exec"), mod.__dict__)
    rule, mod.SEEN = mod._conclusive, []

    def conclusive(run) -> bool:  # keeps what EVIDENCE_BITS is set from
        mod.SEEN.append(sum(mod._changes(run)))
        return rule(run)

    mod._conclusive = conclusive
    return mod


with open(verify.__file__) as f:
    SOURCE = matcher_source(f.read())
P = load_matcher(SOURCE)
MATCHERS = {"k2a": verify, "phash": P}


# --- Hashes of files. ---------------------------------------------------------------------------


def pack(bits: np.ndarray) -> np.ndarray:
    """(frames, 64) bool -> uint64, column k = bit k."""
    return np.packbits(bits, axis=1, bitorder="little").view("<u8").ravel()


@functools.cache
def _code() -> str:
    files = (hash_v3.__file__, sp.__file__, compare.__file__)
    return H._key(*map(H._sha, files), json.dumps(H.packages()), inspect.getsource(tracks))


def tracks(path: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Frame times and each hash's per-frame bits (cached)."""
    dst = os.path.join(OUT, "tracks", H._key(H._sha(path), _code()) + ".npz")
    if not os.path.exists(dst):
        pts, g32, g64 = sp.frames(path)
        k2a = hash_v3.track_bits(g32, pts, (hash_v3.DEFAULT_VARIANT,))[hash_v3.DEFAULT_VARIANT]
        parts = [
            pack(compare.frame_bits("phash", g64[i : i + 2000], 8))
            for i in range(0, len(g64), 2000)
        ]
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = f"{dst}.{os.getpid()}.npz"
        np.savez(tmp, pts=pts, k2a=np.array(k2a, np.uint64), phash=np.concatenate(parts))
        os.replace(tmp, dst)
    with np.load(dst) as z:
        return z["pts"], {m: z[m] for m in MATCHERS}


def digest(pts: np.ndarray, bits: np.ndarray) -> str:
    """The 64 bytes a recorded segment would store."""
    tr = P._Track(pts, bits)
    words, _ = tr.words(tr.start + P.BUCKET_US * np.arange(8, dtype=np.int64))
    return "0x" + b"".join(int(w).to_bytes(8, "big") for w in words).hex()


def both(rows: list, paths: list[str]) -> dict[str, list]:
    """The archive for each hash."""
    out = {"k2a": rows, "phash": []}
    for row, path in zip(rows, paths, strict=True):
        assert row.sha256 == "0x" + H._sha(path), path
        pts, bits = tracks(path)
        out["phash"].append(P.Candidate(*row[:2], digest(pts, bits["phash"]), *row[3:]))
    return out


# --- One clip. ----------------------------------------------------------------------------------


def judge(path: str, rows: dict[str, list]) -> dict[str, object]:
    """Each hash's decision on an upload, by verify_upload's steps."""
    sha = verify.sha256_file(path)
    P.SEEN.clear()
    out = {}
    for m, v in MATCHERS.items():
        exact = [r for r in rows[m] if r.sha256 == sha]
        if exact:
            out[m] = v.decide(v.FileInfo(sha, None, None, None), exact, None)
        else:
            pts, bits = tracks(path)
            out[m] = v.match(pts, bits[m], rows[m])
    return out


def line(test: str, d, bad: list[str] = (), right: str | None = None) -> dict:
    """right: the camera an "all" search should name."""
    return {
        "test": test,
        "verdict": d.verdict,
        "seq": d.match[0].seq if d.match else None,
        "camera": d.match[0].camera if d.match else None,
        "right_camera": bool(d.match and d.match[0].camera == right),
        "wrong_place": any(WRONG_PLACE in b for b in bad),
        "bad": list(bad),
        "notes": d.notes,
    }


def archive_of(src: str) -> tuple[str, dict[str, list]]:
    """The folder of a clip's exports, and every segment of the clip as rows of both hashes."""
    out = H.exports(src)
    with open(os.path.join(out, "rows.json")) as f:
        rows = [verify.Candidate(*r) for r in json.load(f)]
    return out, both(rows, sorted(glob.glob(os.path.join(out, "segments", "*.mp4"))))


def clip_tests(src: str) -> dict[str, list[dict]]:
    """Every upload of a clip that needs only the clip's own archive."""
    result = {m: [] for m in MATCHERS}

    def add(test: str, path: str, rows: dict, exp: dict | None = None) -> None:
        for m, d in judge(path, rows).items():
            spans, events = [asdict(x) for x in d.spans], [asdict(x) for x in d.recording]
            bad = me.check(exp, d.verdict, spans, events) if exp else []
            result[m].append(line(test, d, bad))
        result["phash"][-1]["changes"] = max(P.SEEN, default=None)

    out, rows = archive_of(src)
    expected = {}
    for name in me.NAMES:
        with open(os.path.join(out, "expected", f"{name}.json")) as f:
            expected[name] = json.load(f)
        add(name, os.path.join(out, expected[name]["file"]), rows, expected[name])
    joined = os.path.join(out, expected["concat3"]["file"])
    for name in ("heavy", "fps15"):
        add(name, H.encode(joined, sp.ENCODES[name]), rows, expected["concat3"])
    for seconds in (1, 2):
        pieces = [(src, 0, 12.3), (src, 45, 45 + seconds), (src, 12.3 + seconds, 30)]
        add(f"swap{seconds}", H.upload(pieces, 28), rows)

    with av.open(src) as c:
        end = c.duration / 1e6 - 0.5  # as harness.samecam_clip
    first = H.SEGMENTS * H.h.SEGMENT_S
    starts = [first + H.UPLOAD_SHIFT_S + H.h.SEGMENT_S * k for k in range(H.UPLOADS_PER_CLIP)]
    starts = [a for a in starts if a + H.h.SEGMENT_S <= end]
    if starts:
        rows = both(H.archive(src, 0, first), [p for p, _, _ in H.cut(src, [], first)])
        for a in starts:
            add("later", H.upload([(src, a, a + H.h.SEGMENT_S)], 23), rows)
    return result


@functools.cache
def everyone(paths: tuple[str, ...]) -> dict[str, list]:
    """All clips' rows, each clip a camera of its own."""
    out = {m: [] for m in MATCHERS}
    for src in paths:
        for m, rows in archive_of(src)[1].items():
            out[m] += [r._replace(camera=camera_of(src)) for r in rows]
    return out


def camera_of(src: str) -> str:
    return "0x" + me.record.camera_id(os.path.basename(src)).hex()


def search_tests(src: str, paths: tuple[str, ...]) -> dict[str, list[dict]]:
    """The crf28 export against the other clips, and against all clips."""
    path, me_ = os.path.join(H.exports(src), "crf28.mp4"), camera_of(src)
    rows = everyone(paths)
    result = {m: [] for m in MATCHERS}
    for test, keep in (("others", lambda r: r.camera != me_), ("all", lambda r: True)):
        for m, d in judge(path, {m: [r for r in rows[m] if keep(r)] for m in rows}).items():
            result[m].append(line(test, d, right=me_))
    return result


# --- A set of clips. ----------------------------------------------------------------------------


def run_key(paths: tuple[str, ...]) -> str:
    """The results' folder: what they depend on. The report's code is not part of it."""
    code = map(inspect.getsource, (judge, line, both, digest, archive_of, clip_tests, search_tests))
    with open(verify.__file__) as f:
        return H._key(SOURCE, str(NOISE), f.read(), _code(), *paths, *code)[:16]


def folder(which: str, paths: tuple[str, ...]) -> str:
    return os.path.join(OUT, which, run_key(paths))


def work(kind: str, dst: str, paths: tuple[str, ...], src: str) -> str:
    path = os.path.join(dst, f"{os.path.basename(src)}.{kind}.json")
    if os.path.exists(path):
        return f"{os.path.basename(src)} {kind}: done before"
    start = time.monotonic()
    result = clip_tests(src) if kind == "own" else search_tests(src, paths)
    with open(path + ".part", "w") as f:
        json.dump(result, f)
    os.replace(path + ".part", path)
    return f"{os.path.basename(src)} {kind}: {time.monotonic() - start:.0f} s"


def clips(which: str, limit: int | None) -> tuple[str, ...]:
    """The set's clips that give exports (60 s or more), as the earlier verifier run had them."""
    manifest, videos, old = SETS[which]
    with open(os.path.join(EXP, old + "_spans.csv"), newline="") as f:
        has = {r["clip"] for r in csv.DictReader(f)}
    rows = H.select(os.path.join(EXP, manifest), None)
    return tuple(H.clip_path(r, videos) for r in rows if r["filename"] in has)[:limit]


def run(which: str, paths: tuple[str, ...], workers: int) -> None:
    dst = folder(which, paths)
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(dst, "settings.json"), "w") as f:
        json.dump(SETTINGS | {"NOISE": NOISE, "program": H._sha(os.path.abspath(__file__))}, f)
    for kind in ("own", "search"):  # the search needs every clip's rows, cached by then
        with ProcessPoolExecutor(workers) as pool:
            for text in pool.map(functools.partial(work, kind, dst, paths), paths):
                print(text, flush=True)


# --- The report. --------------------------------------------------------------------------------


def interval(per_clip: np.ndarray) -> tuple[float, float]:
    """95 % interval of a mean over clips, from resampling clips."""
    rng = np.random.default_rng(SEED)
    means = per_clip[rng.integers(0, len(per_clip), (RESAMPLES, len(per_clip)))].mean(1)
    return tuple(float(x) for x in np.percentile(means, [2.5, 97.5]))


def read(which: str, paths: tuple[str, ...]) -> dict[str, dict[str, list[dict]]]:
    """Hash -> clip -> its lines."""
    out = {m: defaultdict(list) for m in MATCHERS}
    for src in paths:
        clip = os.path.basename(src)
        for kind in ("own", "search"):
            with open(os.path.join(folder(which, paths), f"{clip}.{kind}.json")) as f:
                for m, lines in json.load(f).items():
                    out[m][clip] += lines
    return out


def numbers(per_clip: dict[str, list[dict]]) -> dict[str, int]:
    lines = [x for clip in per_clip.values() for x in clip]

    def n(tests, verdicts) -> int:
        return sum(x["test"] in tests and x["verdict"] in verdicts for x in lines)

    return {
        "honest_edited": n((*HONEST, "exact"), ("edited",)),
        "later_matched": n(("later",), SIMILAR),
        "others_matched": sum(not x.get("shared", True) for x in lines),
        "honest_matched": n(HONEST, ("content_match",)),
        "edits_found": n(EDITS, ("edited",)),
        "edits_missed_as_match": n(EDITS, ("content_match",)),
        "wrong_place": sum(x["wrong_place"] for x in lines),
        "all_right_clip": sum(x["test"] == "all" and x["verdict"] in SIMILAR and x["right_camera"]
                              for x in lines),
        "all_wrong_clip": sum(x["test"] == "all" and x["verdict"] in SIMILAR
                              and not x["right_camera"] for x in lines),
    }  # fmt: skip


def same_as_before(which: str, k2a: dict[str, list[dict]]) -> list[str]:
    """Where today's hash gives another verdict here than in the earlier verifier run."""
    base = os.path.join(EXP, SETS[which][2])
    old = defaultdict(list)
    with open(base + "_spans.csv", newline="") as f:
        for r in csv.DictReader(f):
            old[r["clip"], r["export"]].append(r["verdict"])
    with open(base + "_samecam.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["set"] == "systematic":
                old[r["clip"], "later"].append(r["verdict"])
    out = []
    for clip, lines in k2a.items():
        new = defaultdict(list)
        for x in lines:
            new[x["test"]].append(x["verdict"])
        for test in (*me.NAMES, "later"):
            if new[test] != old[clip, test]:
                out.append(f"{clip} {test}: {old[clip, test]} before, {new[test]} now")
    return out


def report(which: str, paths: tuple[str, ...]) -> None:
    data = read(which, paths)
    print(f"{which}: {len(paths)} clips, folder {os.path.basename(folder(which, paths))}")
    differ = same_as_before(which, data["k2a"])
    print(f"today's hash differs from the earlier run in {len(differ)} uploads", *differ[:20])
    print(f"\n{'test':12} {'uploads':>7}  today's hash / pHash with the weighted vote")
    tests = list(dict.fromkeys(x["test"] for c in data["k2a"].values() for x in c))
    for test in tests:
        cells = []
        for m in MATCHERS:
            count = Counter(x["verdict"] for c in data[m].values() for x in c if x["test"] == test)
            cells.append(", ".join(f"{k} {v}" for k, v in count.most_common()))
        print(f"{test:12} {sum(count.values()):7}  {cells[0]}  /  {cells[1]}")
    clip_of = {camera_of(src): os.path.basename(src) for src in paths}
    for m, d in data.items():
        for clip, lines in d.items():
            for x in lines:
                if x["test"] == "others" and x["verdict"] in SIMILAR:
                    other = clip_of[x["camera"]]
                    x["shared"] = frozenset({clip, other}) in SAME_FOOTAGE
                    print(f"{m}: {clip} matched {other}", "(same footage)" * x["shared"])
    counted = {m: {c: x for c, x in d.items() if c != REPLAY} for m, d in data.items()}
    got = {m: numbers(d) for m, d in counted.items()}
    print("\nwithout the replaying clip:", *(f"{k}: {got['k2a'][k]} / {got['phash'][k]}"
                                             for k in got["k2a"]), sep="\n  ")  # fmt: skip
    changes = [x["changes"] for c in counted["phash"].values() for x in c if x["test"] == "later"]
    print("most changes repeated by later windows:", sorted(x for x in changes if x)[-8:])
    if REPLAY in data["phash"]:
        for m in MATCHERS:
            print(f"{REPLAY} {m}: {numbers({REPLAY: data[m][REPLAY]})}")
    share = {
        m: np.array([numbers({c: x})["honest_matched"] / len(HONEST) for c, x in d.items()])
        for m, d in counted.items()
    }
    low, high = interval(share["phash"] - share["k2a"])
    p, k = got["phash"], got["k2a"]
    rules = {
        "1 no honest copy edited": p["honest_edited"] == 0,
        "2 no later window matched": p["later_matched"] == 0,
        "3 no other clip matched": p["others_matched"] == 0,
        "4 more honest copies matched": low > 0,
        "5 at least as many edits found": p["edits_found"] >= k["edits_found"],
        "6 no more wrong places": p["wrong_place"] <= k["wrong_place"],
    }
    print(f"\nhonest copies matched, gain in points: {100 * low:+.1f} to {100 * high:+.1f}")
    print(*(f"rule {name}: {'pass' if ok else 'FAIL'}" for name, ok in rules.items()), sep="\n")


# --- Settings from the development clips. -------------------------------------------------------


def calibrate() -> None:
    """The largest differences of honest copies from their recording at the right time, and today's
    proportions to them. verify.py: no bucket over 9 bits and no 2 or more averaging over 5.5 gave
    FAR 6, DIFF 3, CHANGED 12 and RATE 8. NOISE: a differing bit's typical weight, as one bit is
    for today's hash."""
    data = os.path.join(EXP, ".cache", "search")
    with open(os.path.join(data, "index.json")) as f:
        entries = json.load(f)["entries"]
    part, pair, square, total = Counter(), Counter(), 0, 0
    for e in entries:
        with np.load(os.path.join(data, e["file"])) as z:
            for i in sorted({int(k.split("_")[0][1:]) for k in z if k != "segments"}):
                code = {}
                for c in ("orig", *(x for x in s.HONEST if x != "trim")):
                    bits = compare.frame_bits("phash", z[f"s{i}_{c}_g64"], 8)
                    code[c] = compare.frame_codes(s.micros(z[f"s{i}_{c}_pts"]), bits, "1.25")[0]
                for c in code:
                    if c == "orig":
                        continue
                    d = s.part_distances(code["orig"], code[c], "weighted").astype(int)
                    w = ((code["orig"] ^ code[c]) >> 4 & 1) * (code[c] & 15).astype(int)
                    square, total = square + int((w * w).sum()), total + int(w.sum())
                    part[c] = max(part[c], int(d.max()))
                    pair[c] = max(pair[c], int((d[1:] + d[:-1]).max()) / 2)
    one, two = max(part.values()), max(pair.values())
    print("largest part:", dict(part), "\nlargest mean of 2 parts:", dict(pair))
    print("FAR", round(one * 6 / 9), "DIFF", round(one * 3 / 9), "CHANGED", round(one * 12 / 9),
          "RATE", round(two * 8 / 5.5), "NOISE", round(square / total))  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--set", choices=SETS)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, help="the first N clips only, a trial")
    args = ap.parse_args()
    if args.calibrate:
        return calibrate()
    if not args.set:
        ap.error("give --set or --calibrate")
    paths = clips(args.set, args.limit)
    if not args.report:
        run(args.set, paths, args.workers)
    report(args.set, paths)


if __name__ == "__main__":
    main()

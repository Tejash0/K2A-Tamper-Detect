"""The real system on the exam's uploads, and the final check of the mixed-frames rule.

The exam (phash_verifier.md) ran a copy of the verifier with swapped lines, on hashes made by the
experiment code. Here edge/segments.py describes the recording and server/verify.py inspects and
decides, on the same uploads: 33 development and 159 exam clips, about 23 uploads each. Compared
with experiments/results_phash_verify.csv: verdict, named segment, right camera, wrong place.
An upload the mixed-frames rule of server/verify.py holds back must have been content_match there.

--set final: the clips of heldout_manifest.csv with 60 s or more, new to this hash in the verifier.
The same uploads, and per clip (in all sets) copies of concat3 with another clip mixed in (MIXES).
Rules, written before the run: flicker.md; the first check with the first four kinds of MIXES, as
run at commit 8c0205e: mixed_frames.md. The old system judges them too: --old FOLDER is a checkout
of the tag k2a-v3-final. Writes results_flicker_<set>.csv.

Usage: system_verify.py --set dev|exam|final [--workers N] [--limit N] [--old FOLDER]
Output: experiments/.cache/system_verify/ (a finished clip is not run again); exit code 1 if any
upload differs.
"""

import argparse
import csv
import functools
import glob
import json
import os
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import av
import harness as H
import make_exports as me

from k2a import phash
from server import verify

EXP = os.path.join(H.ROOT, "experiments")
OUT = os.path.join(EXP, ".cache", "system_verify")
EXAM = os.path.join(EXP, "results_phash_verify.csv")
SPANS = "results_v3_heldout_verifier_spans.csv"
SETS = {  # manifest, videos, a table that names the clips long enough for the exports
    "dev": ("results.csv", "test_videos", "results_phash_verify.csv"),
    "exam": ("heldout2_manifest.csv", "videos", "results_phash_verify.csv"),
    "final": ("heldout_manifest.csv", "videos", SPANS),
}
COLUMNS = ("clip", "system", "test", "upload", "verdict", "seq", "right_camera", "wrong_place",
           "held_back")  # fmt: skip
HONEST = ("concat3", "crf23", "crf28", "half", "trim_start", "trim_end", "trim_both", "heavy",
          "fps15")  # fmt: skip
ENCODES = {  # the two copies the exam made besides those of make_exports.py
    "heavy": ["-an", "-c:v", "libx264", "-preset", "veryfast", "-threads", "1",
              "-pix_fmt", "yuv420p", "-crf", "35"],
    "fps15": ["-vf", "fps=15", *H.X264, "-crf", "23"],
}  # fmt: skip
HALF_REAL = ("halves", "halvesh")  # a majority vote follows these: a known limit
SHIFT = 7  # the other video is the clip this many places further on
CLEAN = "gte(mod(t,10),1.25)"
MIXES = {  # when (frame n, time t) the other video is shown, and when as its negative
    "mix2": ("not(mod(n,2))", None),
    "mix3": ("not(mod(n,3))", None),
    "mix4": ("not(mod(n,4))", None),
    "blocks": ("lt(mod(n,15),5)", None),
    # The first 1.25 s (..h: 5 s) of every 10 s left clean.
    "mix3c": (f"{CLEAN}*not(mod(n,3))", None),
    "mix4c": (f"{CLEAN}*not(mod(n,4))", None),
    "blocksc": (f"{CLEAN}*lt(mod(n,15),5)", None),
    "alt2": (f"{CLEAN}*mod(n,2)", None),
    "alt2h": ("gte(mod(t,10),5)*mod(n,2)", None),
    # The other video in turn with its own negative, so that the votes tie.
    "flick": (CLEAN, "mod(n,2)"),
    "flick3": (f"{CLEAN}*gt(mod(n,3),0)", "mod(n,2)"),
    "flickh": ("gte(mod(t,10),5)", "mod(n,2)"),
    "slow": (CLEAN, "gte(mod(t,0.6),0.3)"),
    "slowh": ("gte(mod(t,10),5)", "gte(mod(t,0.6),0.3)"),
    # Real, other, negative in every 1.25 s; the last two: a bit more than half real, no negative.
    "thirds": (f"{CLEAN}*gte(mod(t,1.25),0.42)", "gte(mod(t,1.25),0.84)"),
    "thirdsh": ("gte(mod(t,10),5)*gte(mod(t,1.25),0.42)", "gte(mod(t,1.25),0.84)"),
    "most": (f"{CLEAN}*gte(mod(t,1.25),0.5)", "gte(mod(t,1.25),0.875)"),
    "halves": (f"{CLEAN}*gte(mod(t,1.25),0.65)", None),
    "halvesh": ("gte(mod(t,10),5)*gte(mod(t,1.25),0.65)", None),
}
WRONG_PLACE = "the export holds no such footage there"  # make_exports.check()


def camera_of(src: str) -> str:
    return "0x" + me.record.camera_id(os.path.basename(src)).hex()


def rows_of(src: str) -> list[verify.Candidate]:
    with open(os.path.join(H.exports(src), "rows.json")) as f:
        return [verify.Candidate(*r) for r in json.load(f)]


@functools.cache
def everyone(paths: tuple[str, ...]) -> list[verify.Candidate]:
    """All clips' rows, each clip a camera of its own."""
    return [r._replace(camera=camera_of(src)) for src in paths for r in rows_of(src)]


def line(d: verify.Decision, bad: list[str] = (), right: str | None = None) -> list[str]:
    """COLUMNS from verdict on; the first four as in the exam's CSV."""
    named = d.match[0] if d.match else None
    return [
        d.verdict,
        str(named.seq) if named else "",
        str(int(bool(named and named.camera == right))),
        str(int(any(WRONG_PLACE in b for b in bad))),
        str(int(any(verify.MIXED in n for n in d.notes))),
    ]


def mixed(path: str, other: str, name: str) -> str:
    """The video at path with some frames replaced by those of another, encoded as CRF 28."""
    with av.open(path) as c:
        v = c.streams.video[0]
        size, rate = f"{v.codec_context.width}:{v.codec_context.height}", v.average_rate
    shown, negative = MIXES[name]
    turn = f",split[p][q];[q]negate[r];[p][r]overlay=enable='{negative}'" if negative else ""
    graph = (
        f"[1:v]fps={rate},scale={size},setsar=1{turn}[o];[0:v]setsar=1[a];"
        f"[a][o]overlay=enable='{shown}',format=yuv420p[v]"
    )
    args = ["-filter_complex", graph, "-map", "[v]", *H.X264, "-crf", "28"]
    key = H._key(H._sha(path), H._sha(other), *H.tools(), *args)
    dst = os.path.join(H.CACHE, "mixed", key + ".mp4")
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        H._ffmpeg(["-i", path, "-i", other, *args, dst + ".part.mp4"])
        os.replace(dst + ".part.mp4", dst)
    return dst


def concat3(src: str) -> str:
    """The clip's export of segments 2 to 4."""
    out = H.exports(src)
    with open(os.path.join(out, "expected", "concat3.json")) as f:
        return os.path.join(out, json.load(f)["file"])


def other_of(src: str, paths: tuple[str, ...]) -> str:
    return paths[(paths.index(src) + SHIFT) % len(paths)]


def own(src: str, other: str) -> dict[str, list]:
    """Every upload that needs only the clip's own archive, as the exam made them."""
    result = defaultdict(list)

    def add(test: str, path: str, rows: list, exp: dict | None = None) -> None:
        d = H.verify_upload(path, rows)
        spans, events = [asdict(x) for x in d.spans], [asdict(x) for x in d.recording]
        result[test].append(line(d, me.check(exp, d.verdict, spans, events) if exp else ()))

    out, rows, expected = H.exports(src), rows_of(src), {}
    for name in me.NAMES:
        with open(os.path.join(out, "expected", f"{name}.json")) as f:
            expected[name] = json.load(f)
        add(name, os.path.join(out, expected[name]["file"]), rows, expected[name])
    joined = concat3(src)
    for name in ("heavy", "fps15"):
        add(name, H.encode(joined, ENCODES[name]), rows, expected["concat3"])
    for name in MIXES:
        add(name, mixed(joined, concat3(other), name), rows)
    for seconds in (1, 2):
        pieces = [(src, 0, 12.3), (src, 45, 45 + seconds), (src, 12.3 + seconds, 30)]
        add(f"swap{seconds}", H.upload(pieces, 28), rows)

    with av.open(src) as c:
        end = c.duration / 1e6 - 0.5  # as harness.samecam_clip
    first = H.SEGMENTS * H.h.SEGMENT_S
    starts = [first + H.UPLOAD_SHIFT_S + H.h.SEGMENT_S * k for k in range(H.UPLOADS_PER_CLIP)]
    starts = [a for a in starts if a + H.h.SEGMENT_S <= end]
    if starts:
        rows = H.archive(src, 0, first)
        for a in starts:
            add("later", H.upload([(src, a, a + H.h.SEGMENT_S)], 23), rows)
    return result


def search(src: str, paths: tuple[str, ...]) -> dict[str, list]:
    """The crf28 export against the other clips, and against all clips."""
    path, me_ = os.path.join(H.exports(src), "crf28.mp4"), camera_of(src)
    rows = everyone(paths)
    others = [r for r in rows if r.camera != me_]
    return {t: [line(H.verify_upload(path, x), right=me_)]
            for t, x in (("others", others), ("all", rows))}  # fmt: skip


def work(kind: str, dst: str, paths: tuple[str, ...], src: str) -> str:
    path = os.path.join(dst, f"{os.path.basename(src)}.{kind}.json")
    if not os.path.exists(path):
        result = own(src, other_of(src, paths)) if kind == "own" else search(src, paths)
        with open(path + ".part", "w") as f:
            json.dump(result, f)
        os.replace(path + ".part", path)
    return f"{os.path.basename(src)} {kind}"


def old_system(folder: str, paths: tuple[str, ...]) -> list[dict[str, str]]:
    """The old system's verdicts on each clip's honest concat3 and its mixed copies."""
    jobs = []
    for src in paths:
        out, joined, theirs = H.exports(src), concat3(src), concat3(other_of(src, paths))
        with open(os.path.join(out, "rows.json")) as f:
            rows = json.load(f)
        segments = sorted(glob.glob(os.path.join(out, "segments", "*.mp4")))
        uploads = {"concat3": joined} | {m: mixed(joined, theirs, m) for m in MIXES}
        jobs.append(json.dumps({"rows": rows, "segments": segments, "uploads": uploads}))
    done = subprocess.run(
        [sys.executable, os.path.join(EXP, "old_system.py")],
        input="\n".join(jobs), stdout=subprocess.PIPE, text=True, check=True,
        env=os.environ | {"PYTHONPATH": os.path.abspath(folder)},
    )  # fmt: skip
    return [json.loads(x) for x in done.stdout.splitlines()]


def compare(which: str, got: dict[str, dict[str, list]]) -> bool:
    """Whether every upload has its exam verdict, or was a content match the new rule held back."""
    exam = defaultdict(list)
    with open(EXAM, newline="") as f:
        for r in csv.DictReader(f):
            if (r["set"], r["hash"]) == (which, "phash"):
                exam[r["clip"], r["test"]].append(
                    [r["verdict"], r["seq"], r["right_camera"], r["wrong_place"]]
                )
    n = differ = held = 0
    for clip, tests in got.items():
        for test, lines in tests.items():
            if test in MIXES:
                continue
            for a, b in zip(exam[clip, test], lines, strict=True):
                n += 1
                if b[4] == "1" and a == ["content_match", *b[1:4]]:
                    held += 1
                    print(f"HELD BACK {clip} {test}")
                elif a != b[:4]:
                    differ += 1
                    print(f"DIFFERS {clip} {test}: exam {a}, system {b}")
    print(f"{which}: {n} uploads compared, {held} held back by the new rule, {differ} differ")
    return not differ


def rules(got: dict[str, dict[str, list]], old: list[dict[str, str]]) -> bool:
    """The four rules of flicker.md."""
    lines = [(clip, t, x) for clip, tests in got.items() for t, xs in tests.items() for x in xs]
    similar = ("content_match", "edited")
    bad = [(c, t) for c, t, x in lines if t in (*HONEST, "exact") and x[0] == "edited"]
    bad += [(c, t) for c, t, x in lines if t in ("later", "others") and x[0] in similar]
    bad += [(c, t) for c, t, x in lines if t == "all" and x[0] in similar and x[2] == "0"]
    new = {m: sum(t == m and x[0] == "content_match" for _, t, x in lines) for m in MIXES}
    before = {m: sum(x[m] == "content_match" for x in old) for m in MIXES}
    honest = [x for _, t, x in lines if t in HONEST]
    matched, held = sum(x[0] == "content_match" for x in honest), sum(x[4] == "1" for x in honest)
    print("rule 1, honest copies edited and wrong matches:", bad)
    print("rule 2, mixed copies matched, new system:", new, "old system:", before)
    print("  held back by the new rule:",
          {m: sum(t == m and x[4] == "1" for _, t, x in lines) for m in MIXES})  # fmt: skip
    rest = [n for m, n in new.items() if m not in HALF_REAL]
    fakes = sum(t in MIXES and t not in HALF_REAL for _, t, _ in lines)
    print(f"  in all {sum(new.values())}, old system {sum(before.values())}")
    print(f"rule 3, without {HALF_REAL}: {sum(rest)} of {fakes} matched")
    print(f"rule 4, honest copies: {matched} of {len(honest)} matched, {held} held back"
          f" ({100 * held / len(honest):.1f} points)")  # fmt: skip
    ok = (
        not bad,
        sum(new.values()) <= sum(before.values()),
        100 * sum(rest) <= fakes,
        100 * held <= 2 * len(honest),
    )
    print("rules 1, 2, 3, 4:", *("pass" if x else "FAIL" for x in ok))
    return all(ok)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", choices=SETS, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, help="the first N clips only, a trial without the search")
    ap.add_argument("--old", help="a checkout of the tag k2a-v3-final")
    args = ap.parse_args()
    manifest, videos, listing = SETS[args.set]
    with open(os.path.join(EXP, listing), newline="") as f:  # the clips that give exports
        has = {r["clip"] for r in csv.DictReader(f) if r.get("set", args.set) == args.set}
    rows = [r for r in H.select(os.path.join(EXP, manifest), None) if r["filename"] in has]
    paths = tuple(H.clip_path(r, videos) for r in rows)[: args.limit]
    code = map(H._sha, (__file__, verify.__file__, phash.__file__, H.describe.__code__.co_filename))
    dst = os.path.join(OUT, args.set, H._key(H.hash_code(), *code, *paths)[:16])
    os.makedirs(dst, exist_ok=True)
    kinds = ("own",) if args.limit else ("own", "search")  # the search needs every clip's rows
    got = {os.path.basename(src): {} for src in paths}
    for kind in kinds:
        with ProcessPoolExecutor(args.workers) as pool:
            for text in pool.map(functools.partial(work, kind, dst, paths), paths):
                print(text, flush=True)
        for clip, tests in got.items():
            with open(os.path.join(dst, f"{clip}.{kind}.json")) as f:
                tests |= json.load(f)
    ok = args.set == "final" or compare(args.set, got)
    if args.old:
        old = old_system(args.old, paths)
        if not args.limit:
            with open(os.path.join(EXP, f"results_flicker_{args.set}.csv"), "w") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(COLUMNS)
                for (clip, tests), before in zip(got.items(), old, strict=True):
                    for test, lines in tests.items():
                        w.writerows([clip, "new", test, i, *x] for i, x in enumerate(lines, 1))
                    w.writerows([clip, "old", t, 1, v, "", "", "", ""] for t, v in before.items())
        ok &= rules(got, old)
    sys.exit(not ok)


if __name__ == "__main__":
    main()

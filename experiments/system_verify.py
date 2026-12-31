"""The real system against the pHash exam: every upload must get the verdict it got there.

The exam (phash_verifier.md) ran a copy of the verifier with swapped lines, on hashes made by the
experiment code. Here edge/segments.py describes the recording and server/verify.py inspects and
decides, on the same uploads: 33 development and 159 exam clips, about 23 uploads each. Compared
with experiments/results_phash_verify.csv: verdict, named segment, right camera, wrong place.

Usage: system_verify.py --set dev|exam [--workers N] [--limit N]
Output: experiments/.cache/system_verify/ (a finished clip is not run again); exit code 1 if any
upload differs.
"""

import argparse
import csv
import functools
import json
import os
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
SETS = {"dev": ("results.csv", "test_videos"), "exam": ("heldout2_manifest.csv", "videos")}
ENCODES = {  # the two copies the exam made besides those of make_exports.py
    "heavy": ["-an", "-c:v", "libx264", "-preset", "veryfast", "-threads", "1",
              "-pix_fmt", "yuv420p", "-crf", "35"],
    "fps15": ["-vf", "fps=15", *H.X264, "-crf", "23"],
}  # fmt: skip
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
    """As the exam's CSV has it: verdict, seq, right_camera, wrong_place."""
    named = d.match[0] if d.match else None
    return [
        d.verdict,
        str(named.seq) if named else "",
        str(int(bool(named and named.camera == right))),
        str(int(any(WRONG_PLACE in b for b in bad))),
    ]


def own(src: str) -> dict[str, list]:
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
    joined = os.path.join(out, expected["concat3"]["file"])
    for name in ("heavy", "fps15"):
        add(name, H.encode(joined, ENCODES[name]), rows, expected["concat3"])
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
        result = own(src) if kind == "own" else search(src, paths)
        with open(path + ".part", "w") as f:
            json.dump(result, f)
        os.replace(path + ".part", path)
    return f"{os.path.basename(src)} {kind}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", choices=SETS, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, help="the first N clips only, a trial without the search")
    args = ap.parse_args()
    exam = defaultdict(list)
    with open(EXAM, newline="") as f:
        for r in csv.DictReader(f):
            if (r["set"], r["hash"]) == (args.set, "phash"):
                exam[r["clip"], r["test"]].append(
                    [r["verdict"], r["seq"], r["right_camera"], r["wrong_place"]]
                )
    has = {clip for clip, _ in exam}
    manifest, videos = SETS[args.set]
    rows = [r for r in H.select(os.path.join(EXP, manifest), None) if r["filename"] in has]
    paths = tuple(H.clip_path(r, videos) for r in rows)[: args.limit]
    code = map(H._sha, (__file__, verify.__file__, phash.__file__, H.describe.__code__.co_filename))
    dst = os.path.join(OUT, args.set, H._key(H.hash_code(), *code, *paths)[:16])
    os.makedirs(dst, exist_ok=True)
    kinds = ("own",) if args.limit else ("own", "search")  # the search needs every clip's rows
    for kind in kinds:
        with ProcessPoolExecutor(args.workers) as pool:
            for text in pool.map(functools.partial(work, kind, dst, paths), paths):
                print(text, flush=True)
    n = differ = 0
    for src in paths:
        clip, got = os.path.basename(src), {}
        for kind in kinds:
            with open(os.path.join(dst, f"{clip}.{kind}.json")) as f:
                got |= json.load(f)
        want = {t: x for (c, t), x in exam.items() if c == clip and (t in got or not args.limit)}
        for test in want.keys() | got.keys():
            a, b = want.get(test, []), got.get(test, [])
            n += max(len(a), len(b))
            if a != b:
                differ += 1
                print(f"DIFFERS {clip} {test}: exam {a}, system {b}")
    print(f"{args.set}: {len(paths)} clips, {n} uploads compared, {differ} tests differ")
    sys.exit(bool(differ))


if __name__ == "__main__":
    main()

"""Pick the K2A v3 held-out set from the unseen UCF-Crime clips (registered 2026-12-14).

Unseen = every clip under --videos (archive.zip extracted) that is not a development clip in
experiments/results.csv. Eligible = container duration >= ELIGIBLE_S, so the clip yields at
least one full 10 s segment. From the eligible unseen clips:
- random: PER_CATEGORY clips per category, random.Random(SEED).sample over the sorted file
  names, categories in sorted order;
- dark: the DARK darkest of the rest, by mean 32x32 luma of the first 10 s (v2_precheck.track,
  the measure that ranks the development set), ties by category then file name.

Usage:  uv run python experiments/heldout_select.py [--videos videos] [--workers 4]
Writes: experiments/heldout_manifest.csv (category, filename, reason, luma, duration_s, sha256)

The defaults are that set. A later set names the manifests already used (--exclude) and its own
--seed, --min-s, --dark and --out.
"""

import argparse
import csv
import hashlib
import os
import random
from concurrent.futures import ProcessPoolExecutor

import av
from v2_precheck import track as precheck_track

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "experiments", "results.csv")
OUT = os.path.join(ROOT, "experiments", "heldout_manifest.csv")
FOLDER = {"Normal": "Normal_Videos_for_Event_Recognition"}  # as harness.py
SEED = 20261214
PER_CATEGORY = 10
DARK = 40
ELIGIBLE_S = 10.5  # one full 10 s segment plus margin


def category_of(folder: str) -> str:
    return next((c for c, f in FOLDER.items() if f == folder), folder)


def measure(path: str) -> tuple[float, float, str]:
    """(container duration s, first-10-s mean luma, sha256) of one clip."""
    with av.open(path) as c:
        duration = (c.duration or 0) / 1e6
    luma = precheck_track(path)[1] if duration >= ELIGIBLE_S else float("nan")
    with open(path, "rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    return duration, luma, sha


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--videos", default=os.path.join(ROOT, "videos"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--exclude", nargs="*", default=[], help="manifests of clips already used")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--min-s", type=float, default=ELIGIBLE_S, help="shortest eligible clip")
    ap.add_argument("--dark", type=int, default=DARK)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    if args.out != OUT and os.path.exists(args.out):
        ap.error(f"{args.out} exists: a registered set is never replaced")

    with open(RESULTS, newline="") as f:
        dev = {(r["category"], r["filename"]) for r in csv.DictReader(f)}
    used = set(dev)
    for path in args.exclude:
        with open(path, newline="") as f:
            used |= {(r["category"], r["filename"]) for r in csv.DictReader(f)}
    clips = sorted(
        (category_of(folder), name)
        for folder in os.listdir(args.videos)
        if os.path.isdir(os.path.join(args.videos, folder))
        for name in os.listdir(os.path.join(args.videos, folder))
        if name.endswith(".mp4")
    )
    assert dev <= set(clips), "some development clips are not in --videos"
    unseen = [c for c in clips if c not in used]
    paths = [os.path.join(args.videos, FOLDER.get(c, c), n) for c, n in unseen]
    with ProcessPoolExecutor(args.workers) as pool:
        info = dict(zip(unseen, pool.map(measure, paths, chunksize=4), strict=True))
    eligible = [c for c in unseen if info[c][0] >= args.min_s]

    rng = random.Random(args.seed)
    picked: dict[tuple[str, str], str] = {}
    for cat in sorted({c for c, _ in eligible}):
        names = sorted(n for c, n in eligible if c == cat)
        assert len(names) >= PER_CATEGORY, f"{cat}: only {len(names)} eligible unseen clips"
        picked |= dict.fromkeys(((cat, n) for n in rng.sample(names, PER_CATEGORY)), "random")
    rest = sorted((c for c in eligible if c not in picked), key=lambda c: (info[c][1], c))
    picked |= dict.fromkeys(rest[: args.dark], "dark")

    # self-check: the registered rule, re-stated as assertions
    cats = {c for c, _ in eligible}
    assert len(picked) == PER_CATEGORY * len(cats) + args.dark
    assert not set(picked) & used
    assert all(sum(1 for c, r in picked.items() if r == "random" and c[0] == k) == PER_CATEGORY
               for k in cats)  # fmt: skip
    dark_max = max(info[c][1] for c, r in picked.items() if r == "dark")
    assert all(info[c][1] >= dark_max for c in rest[args.dark :])

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("category", "filename", "reason", "luma", "duration_s", "sha256"))
        for c in sorted(picked):
            duration, luma, sha = info[c]
            w.writerow((*c, picked[c], f"{luma:.3f}", f"{duration:.2f}", sha))
    lumas = sorted(info[c][1] for c in eligible)
    print(
        f"{len(clips)} clips, {len(unseen)} unseen, {len(eligible)} eligible in {len(cats)}"
        f" categories; picked {len(picked)} ({args.dark} dark,"
        f" luma {lumas[0]:.1f} to {dark_max:.1f};"
        f" eligible median {lumas[len(lumas) // 2]:.1f}) -> {args.out}"
    )


if __name__ == "__main__":
    main()

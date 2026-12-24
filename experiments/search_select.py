"""Pick the clips of steps 2 and 3 of the hash search (experiments/SEARCH_PLAN.md, section 7).

Unused = in videos/ but in none of the earlier clip lists. Eligible = container duration of at
least MIN_S, so a clip has two full segments and its edits have a donor. Each category is shuffled
with SEED and gives both sets the same number of clips; the numbers are as equal between
categories as the clips allow. No frame is decoded and no result is read.

Usage:  uv run --no-sync python experiments/search_select.py
Writes: experiments/search_step2_manifest.csv, experiments/search_step3_manifest.csv
        (category, filename, duration_s, sha256). An existing set is never replaced.
"""

import csv
import hashlib
import os
import random

import av
from heldout_select import FOLDER, RESULTS, ROOT, category_of

SEED = 20261224
MIN_S = 20.5
CLIPS = 200
VIDEOS = os.path.join(ROOT, "videos")
USED = (RESULTS, *(os.path.join(ROOT, "experiments", f"heldout{n}_manifest.csv") for n in ("", 2)))
OUT = [os.path.join(ROOT, "experiments", f"search_step{n}_manifest.csv") for n in (2, 3)]


def quotas(available: dict[str, int], total: int) -> dict[str, int]:
    """One clip per category in turn until total is reached; a category stops when it is empty."""
    if sum(available.values()) < total:
        raise ValueError(f"only {sum(available.values())} clips for {total}")
    out = dict.fromkeys(sorted(available), 0)
    while True:
        for c in out:
            if sum(out.values()) == total:
                return out
            out[c] += out[c] < available[c]


def main() -> None:
    if any(map(os.path.exists, OUT)):
        raise SystemExit("a chosen set is never replaced")
    used = set()
    for path in USED:
        with open(path, newline="") as f:
            used |= {(r["category"], r["filename"]) for r in csv.DictReader(f)}
    eligible: dict[str, list[tuple[str, float]]] = {}
    for folder in sorted(os.listdir(VIDEOS)):
        cat = category_of(folder)
        for name in sorted(os.listdir(os.path.join(VIDEOS, folder))):
            if name.endswith(".mp4") and (cat, name) not in used:
                with av.open(os.path.join(VIDEOS, folder, name)) as c:
                    seconds = (c.duration or 0) / 1e6
                if seconds >= MIN_S:
                    eligible.setdefault(cat, []).append((name, seconds))
    take = quotas({c: len(x) // 2 for c, x in eligible.items()}, CLIPS)
    rng = random.Random(SEED)
    sets: list[list[tuple]] = [[], []]
    for cat, clips in sorted(eligible.items()):
        rng.shuffle(clips)
        for k, rows in enumerate(sets):
            rows += [(cat, *clip) for clip in clips[k * take[cat] : (k + 1) * take[cat]]]
    names = [{r[:2] for r in rows} for rows in sets]
    assert [len(n) for n in names] == [CLIPS, CLIPS]
    assert not names[0] & names[1] and not (names[0] | names[1]) & used
    for path, rows in zip(OUT, sets, strict=True):
        with open(path, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(("category", "filename", "duration_s", "sha256"))
            for cat, name, seconds in sorted(rows):
                with open(os.path.join(VIDEOS, FOLDER.get(cat, cat), name), "rb") as v:
                    sha = hashlib.file_digest(v, "sha256").hexdigest()
                w.writerow((cat, name, f"{seconds:.2f}", sha))
    print(f"{sum(map(len, eligible.values()))} eligible; per category in each set: {take}")


if __name__ == "__main__":
    main()

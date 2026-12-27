"""Pick the clips of step 4 of the hash search, without double videos (SEARCH_PLAN.md, section 12).

pairs  compares the pictures of every unused clip of at least MIN_S with each other one and with
       every used clip, and draws each pair that scores SHOW or more for a person to judge. No
       perceptual hash is involved.
write  reads the pairs judged to be the same footage or the same camera view, and writes the
       dropped clips and the manifest. An existing set is never replaced.

Usage:  uv run --no-sync python experiments/search_select4.py pairs [--workers W]
        uv run --no-sync python experiments/search_select4.py write
Writes: experiments/.cache/search_step4/screen/ (pairs.csv, sheet_NN.png), then
        experiments/search_step4_dropped.csv and experiments/search_step4_manifest.csv
Reads:  screen/same.csv (pair, reason): the numbers in pairs.csv judged to be the same
"""

import argparse
import csv
import hashlib
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import av
import cv2
import numpy as np
from heldout_select import FOLDER, ROOT, category_of
from search_select import MIN_S, USED, VIDEOS
from search_select import OUT as STEPS_2_AND_3

READ_S = 65  # the test uses at most the first six 10 s segments
FPS = 2
SIDE = 32
WINDOW = 5 * FPS  # frames compared at one time offset
PLAIN = 3.0  # a frame whose gray levels vary less (standard deviation) is like nothing
SHOW = 0.88
SCREEN = os.path.join(ROOT, "experiments", ".cache", "search_step4", "screen")
MANIFEST, DROPPED = (
    os.path.join(ROOT, "experiments", f"search_step4_{x}.csv") for x in ("manifest", "dropped")
)
Clip = tuple[str, str]  # category, file name


def read_csv(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: str, header: tuple, rows: list[tuple]) -> None:
    with open(path, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([header, *rows])


def path_of(clip: Clip) -> str:
    return os.path.join(VIDEOS, FOLDER.get(clip[0], clip[0]), clip[1])


def clip_lists() -> tuple[dict[Clip, float], list[Clip]]:
    """The eligible unused clips with their seconds, and every used clip, both in order."""
    used = {(r["category"], r["filename"]) for p in (*USED, *STEPS_2_AND_3) for r in read_csv(p)}
    new = {}
    for folder in os.listdir(VIDEOS):
        for name in os.listdir(os.path.join(VIDEOS, folder)):
            clip = category_of(folder), name
            if name.endswith(".mp4") and clip not in used:
                with av.open(path_of(clip)) as c:
                    seconds = (c.duration or 0) / 1e6
                if seconds >= MIN_S:
                    new[clip] = seconds
    return dict(sorted(new.items())), sorted(used)


def raw(path: str, start: float, seconds: float, filters: str, pixels: str) -> bytes:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-ss", f"{start}"]
    cmd += ["-t", f"{seconds}", "-i", path, "-vf", filters, "-f", "rawvideo", "-pix_fmt", pixels]
    return subprocess.run([*cmd, "-"], capture_output=True, check=True, timeout=300).stdout


def unit(frames: np.ndarray) -> np.ndarray:
    """Each frame with mean 0 and length 1, so a product of two is their correlation."""
    x = frames.reshape(len(frames), -1).astype(np.float32)
    x -= x.mean(1, keepdims=True)
    length = np.linalg.norm(x, axis=1, keepdims=True)
    return np.where(length > PLAIN * x.shape[1] ** 0.5, x / np.maximum(length, 1e-6), 0)


def frames_of(clip: Clip) -> np.ndarray:
    data = raw(path_of(clip), 0, READ_S, f"fps={FPS},scale={SIDE}:{SIDE}:flags=area", "gray")
    if not data:
        raise ValueError(f"no frame in {clip}")
    return unit(np.frombuffer(data, np.uint8).reshape(-1, SIDE, SIDE))


def likeness(a: np.ndarray, b: np.ndarray) -> tuple[float, int, int]:
    """The best mean correlation of WINDOW frames in a row at any time offset, and where."""
    n, m = len(a) - WINDOW + 1, len(b) - WINDOW + 1
    if min(n, m) < 1:
        return -1.0, 0, 0
    c = a @ b.T
    total = sum(c[k : n + k, k : m + k] for k in range(WINDOW))
    i, j = divmod(int(total.argmax()), m)
    return float(total[i, j]) / WINDOW, i, j


def strip(clip: Clip, start: float) -> np.ndarray:
    """Five pictures of the 5 s that look most alike, then one of 10 s and one of 40 s."""
    size, shots = (160, 120), []
    for at, count in ((start, 5), (10, 1), (40, 1)):
        data = raw(path_of(clip), at, count, f"fps=1,scale={size[0]}:{size[1]}", "bgr24")
        got = np.frombuffer(data, np.uint8).reshape(-1, size[1], size[0], 3)[:count]
        shots += [*got, *[np.zeros((size[1], size[0], 3), np.uint8)] * (count - len(got))]
    return np.hstack(shots)


def draw(found: list[tuple], per_sheet: int = 5) -> None:
    for k in range(0, len(found), per_sheet):
        rows = []
        for number, _, a, at_a, b, at_b in found[k : k + per_sheet]:
            title = np.full((22, 7 * 160, 3), 255, np.uint8)
            cv2.putText(title, f"pair {number}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0))
            rows += [title, strip(a, at_a), strip(b, at_b)]
        cv2.imwrite(os.path.join(SCREEN, f"sheet_{k // per_sheet + 1:02d}.png"), np.vstack(rows))


def pairs(workers: int) -> None:
    new, used = clip_lists()
    clips = [*new, *used]
    with ThreadPoolExecutor(workers) as pool:
        frames = list(pool.map(frames_of, clips))
    found = []
    for i in range(len(new)):
        for j in range(i + 1, len(clips)):
            score, at_i, at_j = likeness(frames[i], frames[j])
            if score >= SHOW:
                found.append((score, clips[i], at_i / FPS, clips[j], at_j / FPS))
    found = [(n, *x) for n, x in enumerate(sorted(found, key=lambda x: (-x[0], *x[1:])), 1)]
    os.makedirs(SCREEN, exist_ok=True)
    write_csv(
        os.path.join(SCREEN, "pairs.csv"),
        ("pair", "score", "category", "filename", "at_s", "twin_category", "twin", "twin_at_s"),
        [(n, f"{s:.4f}", *a, at_a, *b, at_b) for n, s, a, at_a, b, at_b in found],
    )
    draw(found)
    print(f"{len(new)} unused and {len(used)} used clips, {len(found)} pairs to judge in {SCREEN}")


def drop(new: list[Clip], same: list[tuple[Clip, Clip, str]]) -> dict[Clip, tuple[Clip, str]]:
    """Clip -> its twin and the reason. A clip like a used one goes; of new ones the first stays."""
    out: dict[Clip, tuple[Clip, str]] = {}
    ordered = sorted(new)
    both = same + [(b, a, why) for a, b, why in same]
    for a, b, why in both:
        if a in ordered and b not in ordered:
            out.setdefault(a, (b, why))
    for clip in ordered:
        for a, b, why in both:
            if a == clip and b in ordered and b < clip and b not in out:
                out.setdefault(clip, (b, why))
    return out


def write() -> None:
    if os.path.exists(MANIFEST) or os.path.exists(DROPPED):
        raise SystemExit("a chosen set is never replaced")
    new, used = clip_lists()
    listed = {r["pair"]: r for r in read_csv(os.path.join(SCREEN, "pairs.csv"))}
    same = []
    for judged in read_csv(os.path.join(SCREEN, "same.csv")):
        r = listed[judged["pair"]]
        twins = (r["category"], r["filename"]), (r["twin_category"], r["twin"])
        same.append((*twins, judged["reason"]))
    dropped = drop(list(new), same)
    kept = {c: s for c, s in new.items() if c not in dropped}
    assert not kept.keys() & set(used)
    rows = []
    for clip, seconds in kept.items():
        with open(path_of(clip), "rb") as f:
            rows.append((*clip, f"{seconds:.2f}", hashlib.file_digest(f, "sha256").hexdigest()))
    write_csv(
        DROPPED,
        ("category", "filename", "twin_category", "twin", "reason"),
        [(*clip, *twin, why) for clip, (twin, why) in sorted(dropped.items())],
    )
    write_csv(MANIFEST, ("category", "filename", "duration_s", "sha256"), rows)
    print(f"{len(new)} eligible, {len(dropped)} dropped, {len(rows)} in {MANIFEST}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("pairs", "write"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.command == "pairs":
        pairs(args.workers)
    else:
        write()


if __name__ == "__main__":
    main()

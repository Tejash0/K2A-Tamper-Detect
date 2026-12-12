"""Stage-2 pre-check: which K2A v2 per-frame encoding behaves best on dark footage.

Not the paper benchmark (that is the iteration-2 harness). It hashes the first
10-second segment of the darkest clips under every variant, plus a benign
re-encode and two exposure edits, and prints the numbers that pick the
provisional default variant.

Usage:  uv run python experiments/v2_precheck.py [--n 20] [--workers 4]
Writes: experiments/v2_precheck.md (cached encodes in experiments/.cache/precheck/)
"""

import argparse
import csv
import itertools
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from k2a import hash_v2 as h
from k2a.video import iter_frames

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "experiments", "clip_manifest.csv")
CACHE = os.path.join(ROOT, "experiments", ".cache", "precheck")
OUT = os.path.join(ROOT, "experiments", "v2_precheck.md")
FOLDER = {"Normal": "Normal_Videos_for_Event_Recognition"}
CUT_S = 12  # encodes keep a little more than one segment

# name -> (ffmpeg filter or None, is_tamper)
CONDITIONS = {
    "crf28": (None, False),
    "bright": ("eq=brightness=0.3", True),
    "darken": ("eq=brightness=-0.15", True),
}


def clip_paths() -> list[str]:
    with open(MANIFEST, newline="") as f:
        rows = list(csv.DictReader(f))
    return [
        os.path.join(ROOT, "test_videos", FOLDER.get(r["category"], r["category"]), r["filename"])
        for r in rows
    ]


def track(path: str) -> tuple[str, float, list[float], dict[str, list[int]]]:
    """Decode the first segment once; per-frame bits for every variant and mean luma."""
    pts, luma = [], []
    bits = {v: [] for v in h.VARIANTS}
    for t, gray in iter_frames(path):
        if pts and t >= pts[0] + h.SEGMENT_S:
            break
        pts.append(t)
        luma.append(float(gray.mean()))
        for v in h.VARIANTS:
            bits[v].append(h.frame_bits(gray, v))
    if not pts:
        raise ValueError(f"no frames in {path}")
    return path, float(np.mean(luma)), pts, bits


def encode(src: str, name: str) -> str:
    os.makedirs(CACHE, exist_ok=True)
    dst = os.path.join(CACHE, f"{os.path.splitext(os.path.basename(src))[0]}.{name}.mp4")
    if not os.path.exists(dst):
        vf, _ = CONDITIONS[name]
        crf = "28" if name == "crf28" else "23"
        tmp = dst + ".part.mp4"
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-t", str(CUT_S), "-an"]
        cmd += (["-vf", vf] if vf else []) + [
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            crf,
            tmp,
        ]
        subprocess.run(cmd, check=True, timeout=600)
        os.replace(tmp, dst)
    return dst


def encode_and_track(job: tuple[str, str]):
    src, name = job
    return src, name, track(encode(src, name))


def dig(pts, bits) -> str:
    words, _ = h.buckets(pts, bits, pts[0])
    return h.digest(words)


def auc(neg: list[int], pos: list[int]) -> float:
    """P(a random positive distance exceeds a random negative one), ties count half."""
    n, p = np.array(neg)[:, None], np.array(pos)[None, :]
    return float(((p > n).sum() + 0.5 * (p == n).sum()) / (n.size * p.size))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    with ProcessPoolExecutor(args.workers) as pool:
        tracks = list(pool.map(track, clip_paths()))
        dark = sorted(tracks, key=lambda t: t[1])[: args.n]
        jobs = [(t[0], c) for t in dark for c in CONDITIONS]
        edited = {(s, c): tr for s, c, tr in pool.map(encode_and_track, jobs)}

    lines = [
        "# K2A v2 dark-footage pre-check",
        "",
        f"First 10 s segment of the {len(dark)} darkest of {len(tracks)} clips "
        f"(mean 32x32 luma {dark[0][1]:.1f} to {dark[-1][1]:.1f}).",
        "Distances are Hamming bits out of 256. AUC = how often an edit lands farther than the "
        "benign re-encode (1.0 = perfect separation).",
        "",
        "| Variant | Set bits (mean / min of 256) | Re-encode dist (mean / max) | "
        "Bright +0.3 (mean / min) | Darken -0.15 (mean / min) | Unrelated pairs (mean / min) | "
        "Unrelated within 8 bits | AUC bright | AUC darken | AUC unrelated |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for v in h.VARIANTS:
        orig = {t[0]: dig(t[2], t[3][v]) for t in dark}
        sets = [int(d, 16).bit_count() for d in orig.values()]
        dist = {
            c: [h.hamming(orig[s], dig(edited[(s, c)][2], edited[(s, c)][3][v])) for s in orig]
            for c in CONDITIONS
        }
        unrel = [h.hamming(a, b) for a, b in itertools.combinations(orig.values(), 2)]
        benign = dist["crf28"]
        lines.append(
            f"| {v} | {np.mean(sets):.1f} / {min(sets)} | {np.mean(benign):.1f} / {max(benign)} | "
            f"{np.mean(dist['bright']):.1f} / {min(dist['bright'])} | "
            f"{np.mean(dist['darken']):.1f} / {min(dist['darken'])} | "
            f"{np.mean(unrel):.1f} / {min(unrel)} | {sum(u <= 8 for u in unrel)} of {len(unrel)} | "
            f"{auc(benign, dist['bright']):.3f} | "
            f"{auc(benign, dist['darken']):.3f} | {auc(benign, unrel):.3f} |"
        )
    report = "\n".join(lines) + "\n"
    with open(OUT, "w") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()

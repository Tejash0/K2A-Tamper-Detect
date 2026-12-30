"""K2A against other hashes at equal size: how many bits per 10 s does each one need?

Rules, fixed on 2026-12-27 before the first run (K2A's and pHash-512's step 4 results were known):
1. Same data, distances, limits and scores as the hash search (SEARCH_PLAN.md): search.py is called.
2. Every method is tuned like K2A: limits are fitted, and one setting per size class is chosen, on
   the 200 clips of step 2 only. The setting is the one with the most edits caught among those that
   match at least 2 points more copies than today's hash (search.ranked). If none does, the one that
   matches the most copies is shown and marked "not qualified".
3. The 127 clips of step 4 are the test, with those limits. Nothing is chosen on them.
4. Size classes: at most 256, 512, 1024 and 2048 bits per 10 s.
5. Settings tried per method: n x n bits per hash, 4, 8, 16 or 30 hashes per 10 s, and how the
   frames of a part give its hash: "middle" (the usual way, one frame), "vote" and "weighted"
   (K2A's own way, over all frames). So a win of K2A cannot come from voting alone.
6. K2A is not changed: its settings are step 2's winners, and today's hash for 256 bits.
7. Confirmation, added on 2026-12-27 after the step 4 results and before its run: pHash-512 with the
   weighted vote (phash-n8-p1.25-weighted, picked from step 4) on step 3's clips, where it was never
   run, with step 2's limits. Shooting015 is left out, as it is the same footage as Arrest009.
   Confirmed if it meets step 3's five pass rules, and the 95 % intervals of its gain over the
   middle frame (phash-n8-p1.25-middle) are above zero for copies and for edits.

Methods, all on the stored 64x64 gray frames (dct3: 32x32):
  ahash, dhash, phash, whash   as the imagehash library
  pdq    the DCT and median step of PDQ; its own way of shrinking the picture is not reproduced
  dct3   3D-DCT video hash (Coskun and Sankur, EUSIPCO 2004), made per part instead of per clip:
         the n x n x n lowest frequencies without the zero ones, against their median

Usage: compare.py --step 2|3|4 --method NAME [--limit-clips N], then compare.py --report
Output: experiments/.cache/compare/, and with --report also experiments/compare.md and compare.png
"""

import argparse
import json
import os
import resource
import time
from collections import defaultdict
from fractions import Fraction

import numpy as np
import scipy.fftpack
import search as s
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, ".cache")
OUT = os.path.join(CACHE, "compare")

DOUBLE = "Shooting015_x264.mp4"  # rule 7
LONG = {"2.5": Fraction(5, 2)}  # the search has no part this long; small sizes need it
PARTS = {"2.5": 4, "1.25": 8, "0.625": 16, "0.333": 30}  # part -> hashes per 10 s
CLASSES = (256, 512, 1024, 2048)
SIDES = {
    "ahash": (4, 5, 8, 11, 16),
    "dhash": (4, 5, 8, 11, 16),
    "phash": (4, 5, 8, 11, 16),
    "whash": (4, 8, 16),
    "pdq": (16,),
    "dct3": (3, 4, 5, 6),
}
JOINS = {"vote": "vote", "weighted": "weighted", "middle": "average"}  # -> the bit search.py reads
K2A = {
    256: "today",
    512: "img64-grid4-ovb0-star-stretch2-128-RL-m4-p1.25-ovt0-weighted",
    1024: "img64-grid4-ovb1-plus-stretch2-128-R-m2-p1.25-ovt0-average",
    2048: "img64-grid4-ovb1-full-stretch2-128-R-m4-p0.625-ovt0-weighted",
}


# --- The hashes. --------------------------------------------------------------------------------


def shrink(g64: np.ndarray, width: int, height: int) -> np.ndarray:
    size = (width, height)
    return np.stack(
        [np.asarray(Image.fromarray(g).resize(size, Image.Resampling.LANCZOS)) for g in g64]
    )


def over_median(x: np.ndarray) -> np.ndarray:
    x = x.reshape(len(x), -1)
    return x > np.median(x, 1, keepdims=True)


def dct2(x: np.ndarray) -> np.ndarray:
    return scipy.fftpack.dct(scipy.fftpack.dct(x, axis=1), axis=2)


def frame_bits(method: str, g64: np.ndarray, n: int) -> np.ndarray:
    """(frames, 64, 64) uint8 -> (frames, n * n) bool."""
    if method == "ahash":
        x = shrink(g64, n, n).reshape(len(g64), -1)
        return x > x.mean(1, keepdims=True)
    if method == "dhash":
        x = shrink(g64, n + 1, n)
        return (x[:, :, 1:] > x[:, :, :-1]).reshape(len(x), -1)
    if method == "phash":
        return over_median(dct2(shrink(g64, 4 * n, 4 * n))[:, :n, :n])
    if method == "whash":  # Haar's low band is the block mean
        p = 64 // n
        return over_median(g64.reshape(-1, n, p, n, p).sum((2, 4), dtype=np.int64))
    if method == "pdq":
        return over_median(dct2(g64)[:, 1 : n + 1, 1 : n + 1])
    raise ValueError(method)


def waves(size: int, n: int) -> np.ndarray:
    """The DCT-II's frequencies 1 to n over size samples, (n, size)."""
    return np.cos(np.pi * np.arange(1, n + 1)[:, None] * (2 * np.arange(size) + 1) / (2 * size))


def cube_bits(t: np.ndarray, g32: np.ndarray, start: int, end: int, n: int) -> np.ndarray:
    """dct3 of the frames of one part: resampled to 64 frames by linear interpolation."""
    at = start + (np.arange(64) + 0.5) * (end - start) / 64
    resample = np.stack([np.interp(at, t, row) for row in np.eye(len(t))], 1)
    x = np.tensordot(waves(64, n) @ resample, g32.astype(np.float64), 1)
    return over_median((waves(32, n) @ x @ waves(32, n).T)[None])[0]


# --- From frames to codes per part, in search.py's format. --------------------------------------


def settings(method: str) -> list[tuple[int, str]]:
    """Every (n, part) of at most 2048 bits per 10 s."""
    power = 3 if method == "dct3" else 2
    return [(n, p) for n in SIDES[method] for p, k in PARTS.items() if n**power * k <= CLASSES[-1]]


def frame_codes(t: np.ndarray, bits: np.ndarray, part: str) -> np.ndarray:
    """(1, parts, bits) uint8: the vote's weight and bit as search.codes_of, and as bit 5 the
    frame nearest the part's middle, as search.phash_codes."""
    out = np.zeros((1, PARTS[part], bits.shape[1]), np.uint8)
    for k, (start, end) in enumerate(zip(*s.part_edges(part, 0), strict=True)):
        lo, hi = np.searchsorted(t, (start, end))
        if lo == hi:
            continue
        n = hi - lo
        lead = 2 * bits[lo:hi].sum(0, dtype=np.int64) - n
        middle = lo + np.argmin(np.abs(t[lo:hi] - start - (end - start) // 2))
        weight = np.rint(15 * np.abs(lead) / n).astype(np.uint8)
        out[0, k] = weight | (lead >= 0) * np.uint8(16) | bits[middle] * np.uint8(32)
    return out


def cube_codes(t: np.ndarray, g32: np.ndarray, n: int, part: str) -> np.ndarray:
    out = np.zeros((1, PARTS[part], n**3), np.uint8)
    for k, (start, end) in enumerate(zip(*s.part_edges(part, 0), strict=True)):
        lo, hi = np.searchsorted(t, (start, end))
        if lo < hi:
            out[0, k] = 16 * cube_bits(t[lo:hi], g32[lo:hi], start, end, n)
    return out


def readers(method: str):
    """search.gather's load and reduce for a method."""
    every = settings(method)
    if method == "dct3":
        return (
            lambda z, i, c: z[f"s{i}_{c}_g32"],
            lambda t, x: [cube_codes(t, x, n, part) for n, part in every],
        )
    edges = np.cumsum([0, *(n * n for n in SIDES[method])])
    where = {n: slice(*edges[k : k + 2]) for k, n in enumerate(SIDES[method])}

    def load(z, i, c):
        g64 = z[f"s{i}_{c}_g64"]
        return np.concatenate([frame_bits(method, g64, n) for n in SIDES[method]], 1)

    return load, lambda t, x: [frame_codes(t, x[:, where[n]], part) for n, part in every]


# --- Running a method. --------------------------------------------------------------------------


def data_folder(step: int) -> str:
    return os.path.join(CACHE, f"search_step{step}")


def result(step: int, name: str) -> str:
    return os.path.join(OUT, f"step{step}_{name}.csv")


def run(step: int, method: str, limit_clips: int | None) -> None:
    start = time.monotonic()
    s.PARTS.update(LONG)  # here and not on import, which would change the search for its tests
    folder = data_folder(step)
    with open(os.path.join(folder, "index.json")) as f:
        index = json.load(f)["entries"]
    with open(os.path.join(folder, "edits.json")) as f:
        edits = json.load(f)["edits"]
    with open(os.path.join(folder, "results", "baseline.json")) as f:
        allowed = int(s.SAME_ROOM * json.load(f)["today"]["same_matches"])
    if limit_clips:
        clips = list(dict.fromkeys(e["clip"] for e in index))[:limit_clips]
        index = [e for e in index if e["clip"] in clips]
        edits = [e for e in edits if e["clip"] in clips]
    if step == 3:
        index = [e for e in index if e["clip"] != DOUBLE]
        edits = [e for e in edits if e["clip"] != DOUBLE]
    fixed, keep = {}, set()
    if step != 2:
        keep = {c[0]["name"] for c in chosen_on_step2(method).values() if c}
        keep |= {"phash-n8-p1.25-middle"} if step == 3 else set()
        for r in s.read_csv(result(2, method)):
            t = int(r["t"]) if r["t"] else s.NO_LIMIT
            fixed[r["name"]] = s.Fixed(t, (int(r["limit_part"]), int(r["limit_window"])))
    data = s.gather(index, edits, *readers(method))
    rows, per_segment = [], []
    for n, part in settings(method):
        layout = data.pop(0)
        size = layout.codes.shape[3] * layout.codes.shape[4]
        for join, reads in JOINS.items():
            if method == "dct3" and join != "vote":  # one hash per part: nothing to vote on
                continue
            name = f"{method}-n{n}-p{part}-{'cube' if method == 'dct3' else join}"
            d = s.Design("128", "", 0, part, 0, reads)
            limits = {d: fixed[name]} if step != 2 else {}
            ((_, row, copies),) = s.score_layout(layout, [d], d.streams, allowed, limits)
            rows.append({"name": name, "method": method, "bits": size, **row})
            if name in keep:  # the rows of every setting would fill the memory
                per_segment += s.segment_rows(name, layout, copies)
        del layout
    if limit_clips:
        print(*(f"{r['name']} {r['copies']:.3f} {r['edits']:.3f}" for r in rows), sep="\n")
    else:
        if per_segment:
            s.save(result(step, method + "_segments"), s.to_csv(per_segment))
        s.save(result(step, method), s.to_csv(rows))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    seconds = time.monotonic() - start
    print(f"step {step} {method}: {len(rows)} settings, {seconds:.0f} s, {peak} MB", flush=True)


# --- The report. --------------------------------------------------------------------------------


def choose(rows: list[dict], today: dict, most: int) -> tuple[dict, bool] | None:
    """Rule 2: the setting of one method for one size class, and whether it qualifies."""
    small = [r for r in rows if int(r["bits"]) <= most and r["t"] != ""]
    if not small:
        return None
    if best := s.ranked(small, today)["any"]:
        return best[0], True
    return max(small, key=lambda r: (s.mean_share(r, s.HONEST), -int(r["bits"]))), False


def chosen_on_step2(method: str) -> dict[int, tuple[dict, bool] | None]:
    """Size class -> choose() on the tuning clips."""
    rows = s.read_csv(os.path.join(data_folder(2), "results", "baseline.csv"))
    today = {r["name"]: r for r in rows}["today"]
    tuned = s.read_csv(result(2, method))
    return {most: choose(tuned, today, most) for most in CLASSES}


def verdict(low: float, high: float) -> str:
    """Of K2A minus the other method."""
    return "K2A" if low > 0 else "other" if high < 0 else "tie"


def report() -> None:
    folder = {step: os.path.join(data_folder(step), "results") for step in (2, 4)}
    test = {}
    segments = defaultdict(list)
    files = [f[:-4] for f in sorted(os.listdir(folder[4])) if f.endswith(".csv")]
    for f in files:
        if f.endswith("_segments"):
            for r in s.read_csv(os.path.join(folder[4], f + ".csv")):
                segments[r["design"]].append(r)
        elif f != "verdict":
            test |= {r["name"]: r for r in s.read_csv(os.path.join(folder[4], f + ".csv"))}
    # The search scored pHash-512 with its own code: this one must agree on every count.
    for step in (2, 4):
        old = {r["name"]: r for r in s.read_csv(os.path.join(folder[step], "baseline.csv"))}
        new = {r["name"]: r for r in s.read_csv(result(step, "phash"))}["phash-n8-p1.25-middle"]
        if wrong := [
            k for k in new if k not in ("name", "method") and new[k] != old["phash512"][k]
        ]:
            raise SystemExit(f"step {step}: pHash-512 differs from the search's in {wrong}")
    chosen = {}
    for method in SIDES:
        test |= {r["name"]: r for r in s.read_csv(result(4, method))}
        chosen |= {(method, most): c for most, c in chosen_on_step2(method).items()}
        for r in s.read_csv(result(4, method + "_segments")):
            segments[r["design"]].append(r)

    rows = []
    for most in CLASSES:
        ours = test[K2A[most]]
        others = {m: c for m in SIDES if (c := chosen[m, most])}
        spans = s.intervals(  # its "today" is the hash the others are compared with
            {"today": segments[K2A[most]]}
            | {c[0]["name"]: segments[c[0]["name"]] for c in others.values()}
        )
        for method, c in (("K2A", (ours, True)), *others.items()):
            name = c[0]["name"]
            r = test[name]
            row = {
                "size_class": most,
                "method": method,
                "setting": name,
                "bits": r["bits"],
                "qualified": c[1],
                "copies": float(r["copies"]),
                "edits": float(r["edits"]),
                "honest_flagged": float(r["honest_flagged"]),
                "wrong_video_matches": int(r["different_matches"]),
                "same_video_matches": int(r["same_matches"]),
            }
            for k in ("copies", "edits"):
                span = spans.get(name)
                low, high = (
                    (-span[f"{k}_minus_today_{e}"] for e in ("high", "low"))
                    if (method != "K2A")
                    else (0.0, 0.0)
                )
                row |= {f"k2a_minus_{k}_low": low, f"k2a_minus_{k}_high": high}
                row[f"{k}_better"] = "" if method == "K2A" else verdict(low, high)
            rows.append(row)
    s.save(os.path.join(OUT, "report.csv"), s.to_csv(rows))
    s.save(os.path.join(HERE, "compare.md"), markdown(rows))
    plot(rows)
    print(markdown(rows))


def markdown(rows: list[dict]) -> str:
    out = [
        "# K2A against other hashes at equal size",
        "",
        "Made by `compare.py --report`; its rules are at the top of that file. Tuned on 200 clips"
        " (step 2), tested on 127 other clips (step 4) with the limits of the tuning clips.",
        "Copies: share of honest copies matched. Edits: share of 0.5, 1 and 2 s swaps flagged."
        " Brackets: 95 % interval of K2A minus the other method, in points, from resampling clips.",
    ]
    for most in CLASSES:
        out += ["", f"## At most {most} bits ({most // 8} bytes) per 10 s", ""]
        out += [
            "| Method | Setting | Bits | Copies | Edits | Honest flagged | Wrong-video matches"
            " | Same-video matches | Copies: better | Edits: better |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in rows:
            if r["size_class"] != most:
                continue
            better = [
                f"{r[f'{k}_better']} [{100 * r[f'k2a_minus_{k}_low']:+.1f},"
                f" {100 * r[f'k2a_minus_{k}_high']:+.1f}]"
                if r["method"] != "K2A"
                else ""
                for k in ("copies", "edits")
            ]
            out.append(
                f"| {r['method']}{'' if r['qualified'] else ' (not qualified)'} | `{r['setting']}`"
                f" | {r['bits']} | {100 * r['copies']:.1f} % | {100 * r['edits']:.1f} %"
                f" | {100 * r['honest_flagged']:.2f} % | {r['wrong_video_matches']}"
                f" | {r['same_video_matches']} | {better[0]} | {better[1]} |"
            )
    return "\n".join(out) + "\n"


def plot(rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, k, title in zip(
        axes, ("copies", "edits"), ("Honest copies matched", "Short swaps flagged"), strict=True
    ):
        for method, marker in zip(("K2A", *SIDES), "osv^DPX", strict=True):
            mine = [r for r in rows if r["method"] == method]
            ax.plot(
                [r["size_class"] for r in mine],
                [100 * r[k] for r in mine],
                marker=marker,
                lw=2.5 if method == "K2A" else 1.2,
                label=method,
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks(CLASSES, CLASSES)
        ax.set(title=title, xlabel="At most this many bits per 10 s", ylabel="%")
        ax.grid(alpha=0.3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=7)
    fig.savefig(os.path.join(HERE, "compare.png"), dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--step", type=int, choices=(2, 3, 4))
    parser.add_argument("--method", choices=SIDES)
    parser.add_argument("--limit-clips", type=int, help="trial on the first clips, writes nothing")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        report()
    elif args.step and args.method:
        run(args.step, args.method, args.limit_clips)
    else:
        parser.error("give --step and --method, or --report")


if __name__ == "__main__":
    main()

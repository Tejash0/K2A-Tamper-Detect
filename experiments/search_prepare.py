"""Hash search, data preparation (experiments/SEARCH_PLAN.md, sections 5 and 8).

For each clip of a manifest and each source, every file the search needs (the original segments and
their copies, from harness.py's cache) is decoded once into 32x32 and 64x64 gray frames, so all
hash designs see the same frames. Then the edits (frames replaced by another segment's) are drawn.

Usage:  uv run --no-sync python experiments/search_prepare.py [--manifest CSV] [--videos DIR]
            [--out DIR] [--clips N] [--workers W]
        The defaults prepare the development clips. A manifest's sha256 column is checked.
Output: <out>/frames/<source>/<clip stem>.npz, edits.json, and index.json, written last.
        A finished file is never made again, so a stopped run continues where it was. Both lists
        cover every prepared clip of the manifest. made_with.json is written before the first
        frame: the clip list, encodes, tool versions and this program's sha256. A run with
        others is refused, so one folder never mixes two kinds of frames.

search.py's splice decides which frames an edit replaces and by which. All times count from the
segment's own first frame. start_s lies 1/4 and donor_start_s 1/8 of a frame before a frame, so
at a steady frame rate no choice of frames hangs on rounding.
"""

import argparse
import ctypes
import fcntl
import glob
import hashlib
import json
import os
import random
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from statistics import median

import av
import cv2
import harness
import numpy as np
from make_exports import CONDITIONS, EDGE_CUT, X264
from search import micros, splice

from k2a.hash_v2 import SEGMENT_S
from k2a.video import iter_frames

OUT = os.path.join(harness.ROOT, "experiments", ".cache", "search")
ENCODES = {
    **CONDITIONS,
    "heavy": ["-an", "-c:v", "libx264", "-preset", "veryfast", "-threads", "1",
              "-pix_fmt", "yuv420p", "-crf", "35"],
    "fps15": ["-vf", "fps=15", *X264, "-crf", "23"],
}  # fmt: skip
SEED = 20261224
LENGTHS = (0.5, 1.0, 2.0)
TRIES = 10
VISIBLE_LEVELS = 10


def frames(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(pts, g32, g64) of every frame; pts and g32 exactly as k2a.video.iter_frames."""
    pts, small, large = [], [], []
    try:
        with av.open(path) as container:
            for frame in container.decode(video=0):
                if frame.time is None:
                    raise ValueError(f"frame without timestamp in {path}")
                luma = frame.to_ndarray(format="gray")
                pts.append(frame.time)
                small.append(cv2.resize(luma, (32, 32), interpolation=cv2.INTER_AREA))
                large.append(cv2.resize(luma, (64, 64), interpolation=cv2.INTER_AREA))
    except av.FFmpegError as e:
        raise ValueError(f"cannot decode {path}: {e}") from e
    if not pts:
        raise ValueError(f"no frames decoded from {path}")
    return np.array(pts), np.stack(small), np.stack(large)


def npz_path(out: str, source: str, clip: str) -> str:
    return os.path.join(out, "frames", source, os.path.splitext(clip)[0] + ".npz")


@contextmanager
def finished(path: str):
    """A binary file that gets its name only when it is complete and on the disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "wb") as f:
        yield f
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".part", path)


def synced(path: str) -> str:
    """harness.py's cache does not flush, so a power cut could leave a broken file in it."""
    fd = os.open(path, os.O_RDONLY)
    os.fsync(fd)
    os.close(fd)
    return path


def seconds(pts) -> float:
    return pts[-1] - pts[0] + median(np.diff(pts)) if len(pts) > 1 else 0.0


def prepare(row: dict, videos: str, out: str) -> None:
    """Write one clip's missing files, with the segments harness.process_clip keeps."""
    paths = {s: npz_path(out, s, row["filename"]) for s in harness.SOURCES}
    todo = [s for s in paths if not os.path.exists(paths[s])]
    if not todo:
        return
    src = harness.clip_path(row, videos)
    if "sha256" in row and harness._sha(src) != row["sha256"]:
        raise ValueError(f"{src} does not have the manifest's sha256")
    done = [s for s in paths if s not in todo]
    segs = {}
    for s in todo:
        segs[s] = [p for p, _, _ in harness.cut(src, harness.SOURCES[s][0])][: harness.SEGMENTS]
        for name in os.listdir(os.path.dirname(segs[s][0])):
            synced(os.path.join(os.path.dirname(segs[s][0]), name))
    if done:  # its sources were compared when the first file was made
        with np.load(paths[done[0]]) as z:
            kept = z["segments"].tolist()
    else:  # without the clip's partial last segment
        kept = [
            i
            for i in range(min(map(len, segs.values())))
            if all(harness._full([t for t, _ in iter_frames(p[i])]) for p in segs.values())
        ]
    for s in todo:
        arrays = {}
        for i in kept:
            for c in ("orig", *harness.SOURCES[s][1], "heavy", "fps15"):
                orig = segs[s][i]
                path = orig if c == "orig" else synced(harness.encode(orig, ENCODES[c]))
                got = frames(path)
                if c == "orig":
                    whole = seconds(got[0])
                elif seconds(got[0]) < whole - 0.2:
                    raise ValueError(f"{path} is shorter than its original: delete it and rerun")
                for name, array in zip(("pts", "g32", "g64"), got, strict=True):
                    arrays[f"s{i}_{c}_{name}"] = array
        with finished(paths[s]) as f:
            np.savez(f, segments=np.array(kept, dtype=np.int64), **arrays)


def visible(old: np.ndarray, new: np.ndarray) -> bool:
    """In at least half of the frames, some 8x8 cell differs by VISIBLE_LEVELS on average."""
    diff = np.abs(old.astype(np.int16) - new).reshape(-1, 8, 8, 8, 8).mean((2, 4))
    return 2 * int((diff.max((1, 2)) >= VISIBLE_LEVELS).sum()) >= len(old)


def draw_edit(rng: random.Random, tracks: dict, i: int, length: float) -> dict | None:
    """A random visible edit of segment i, or None. tracks: segment -> (pts, g64)."""
    donors = [j for j in tracks if j != i]
    if not donors:
        return None

    def start(pts: np.ndarray, lead: float) -> float:
        t = pts - pts[0]
        step = median(np.diff(t))
        first = t[1:] - lead * step
        return round(float(rng.choice(first[first + length <= min(t[-1] + step, SEGMENT_S)])), 6)

    pts, g = tracks[i]
    for _ in range(TRIES):
        j = rng.choice(donors)
        donor_pts, donor_g = tracks[j]
        edit = {"segment": i, "length_s": length, "start_s": start(pts, 1 / 4),
                "donor_segment": j, "donor_start_s": start(donor_pts, 1 / 8)}  # fmt: skip
        at, donor_at = splice(micros(pts), micros(donor_pts), edit)
        if visible(g[at], donor_g[donor_at]):
            return edit
    return None


def write_json(path: str, value) -> None:
    with finished(path) as f:
        f.write((json.dumps(value, indent=1) + "\n").encode())


def versions() -> dict:
    """The builds the frames depend on (the full ffmpeg text: a rebuild can keep the number)."""
    return {
        "ffmpeg": harness.ffmpeg_version(),
        "x264": harness.x264_build(),
        "PyAV": av.__version__,
        "PyAV libraries": {k: ".".join(map(str, v)) for k, v in av.library_versions.items()},
        "OpenCV": cv2.__version__,
        "NumPy": np.__version__,
    }


def check_made_with(rows: list[dict], out: str) -> None:
    """Record what this folder's frames are made from; refuse a folder made from anything else."""
    recipe = [ENCODES, harness.SOURCES, EDGE_CUT, harness.SEGMENTS]
    now = {
        "clips": hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
        "recipe": hashlib.sha256(json.dumps(recipe).encode()).hexdigest(),
        "versions": versions(),
        "search_prepare.py": harness._sha(__file__),
    }
    path = os.path.join(out, "made_with.json")
    if not os.path.exists(path):
        if glob.glob(os.path.join(glob.escape(out), "frames", "*", "*.npz")):
            raise SystemExit(f"{out} has frames without made_with.json: their origin is unknown")
        return write_json(path, now)
    with open(path) as f:
        made = json.load(f)
    # The development folder's record was written before the program's hash was part of it.
    made.setdefault("search_prepare.py", now["search_prepare.py"])
    if changed := [k for k in now if now[k] != made.get(k)]:
        raise SystemExit(f"{out} was made with other {', '.join(changed)} ({path}): not mixing")


def write_lists(rows: list[dict], out: str) -> None:
    """edits.json and index.json over every prepared clip, by source, then in manifest order."""
    entries, edits, without = [], [], {f"{x:g}": 0 for x in LENGTHS}
    empty, complete = {}, True  # empty: the clips shorter than one full segment, in order
    for source in harness.SOURCES:
        for row in rows:
            clip, path = row["filename"], npz_path(out, source, row["filename"])
            if not os.path.exists(path):
                complete = False
                continue
            with np.load(path) as z:
                segments = z["segments"].tolist()
                tracks = {i: (z[f"s{i}_crf28_pts"], z[f"s{i}_crf28_g64"]) for i in segments}
            if not segments:
                empty[clip] = True
                continue
            entries.append({"source": source, "category": row["category"], "clip": clip,
                            "segments": segments, "file": path,
                            "sha256": harness._sha(path)})  # fmt: skip
            for i in segments:
                for x in LENGTHS:
                    rng = random.Random(f"{SEED}|{source}|{clip}|{i}|{x:g}")
                    if edit := draw_edit(rng, tracks, i, x):
                        edits.append({"source": source, "clip": clip, **edit})
                    else:
                        without[f"{x:g}"] += 1
    write_json(
        os.path.join(out, "edits.json"),
        {"seed": SEED, "edits": edits, "segments_without_edit": without},
    )
    index = {
        "entries": entries,
        "clips": len(rows),
        "without_segments": list(empty),
        "complete": complete,
        "search_prepare.py": harness._sha(__file__),
        "versions": versions(),
    }
    write_json(os.path.join(out, "index.json"), index)
    print(
        f"index: {len({e['clip'] for e in entries})} of {len(rows)} clips, {len(empty)} without a"
        f" full segment, {'complete' if complete else 'NOT COMPLETE'},"
        f" {sum(len(e['segments']) for e in entries)} segments in {len(harness.SOURCES)} sources,"
        f" {len(edits)} edits, without an edit {without}",
        file=sys.stderr,
    )


def die_with_parent() -> None:
    """Without this, a worker outlives a killed run and writes beside the next one."""
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", default=harness.RESULTS)
    parser.add_argument("--videos", default=harness.VIDEOS)
    parser.add_argument("--out", default=OUT)
    parser.add_argument("--clips", type=int, help="only N clips, round-robin across categories")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    start, out = time.monotonic(), os.path.abspath(args.out)
    rows = harness.select(args.manifest, None)
    if len({npz_path(out, "", r["filename"]) for r in rows}) != len(rows):
        raise SystemExit(f"{args.manifest}: two clips have the same name")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, ".lock"), "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another run is preparing {out}") from None
        check_made_with(rows, out)
        todo, failed = harness.select(args.manifest, args.clips), 0
        with ProcessPoolExecutor(args.workers, initializer=die_with_parent) as pool:
            clips = {pool.submit(prepare, r, args.videos, out): r["filename"] for r in todo}
            for n, job in enumerate(as_completed(clips), 1):
                try:
                    job.result()
                except BrokenProcessPool:
                    raise  # a worker was killed, for example by the memory cap: run again
                except Exception as e:
                    failed += 1
                    print(f"FAILED {clips[job]}: {e}", file=sys.stderr)
                print(f"{n}/{len(todo)} clips, {time.monotonic() - start:.0f} s", file=sys.stderr)
        if failed:
            raise SystemExit(f"{failed} clips failed; index.json and edits.json were not written")
        write_lists(rows, out)


if __name__ == "__main__":
    main()

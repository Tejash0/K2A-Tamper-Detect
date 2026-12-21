"""Iteration-2 ROC harness (Stage 3): per-segment hashes of every method under every condition.

For each clip in experiments/results.csv the first 6 segments of 10 s are cut as the edge cuts
them (edge/capture.py: libx264 veryfast CRF 23, keyframe every 10 s, segment muxer), once from
the original footage and once from each of two low-light simulations of it (-1.5 stops and
about -3.3 stops). Each segment is then processed
(benign: CRF 23, CRF 28, half-size downscale; photometric, original footage only: bright, darken,
text overlay),
every file is decoded once, and hashed with K2A v1, K2A v2 variants a-e, and pHash / dHash /
aHash on each bucket's middle frame (8 x 64 bits). --methods v3 adds every k2a/hash_v3.py
variant (k2a_v3_<variant>, 256 bits), from a second decode of each file kept in its own cache;
its rows follow the v2 methods' rows of each file, so a v3 CSV without them is the v2 CSV.

Writes one long CSV, one row per (source, clip, segment, condition, method): the hash, its set
bits and its distance to the same segment's original. Negative distances (every other original
segment) are computed from the hashes by analyze.py: 37k pairs per method and source would make
this file about 1.2 M rows. Only full 10 s segments are kept (a clip shorter than 60 s gives fewer).

Two verifier parts run server/verify.py's own steps (as server/api.py does) and write beside it:
- <out>_samecam.csv: same-camera footage the archive does not hold. The cases of
  tests/fixtures/same_camera_negatives.json, and per clip an archive of its first 60 s with
  uploads of later 10 s windows, 4.4 s off the segment grid, CRF 23. Any content_match or
  edited verdict there is a false similarity (only an exact SHA-256 match with a valid seal
  proves origin).
- <out>_spans.csv: span accuracy. Per clip of at least 60 s, the Stage 2 exports of its first
  6 segments (experiments/make_exports.py), verified against every segment of the clip and
  scored by make_exports.check(), the oracle.
- <out>_provenance.json: how the three files were made (git commit, command, input manifest,
  their sha256s, ffmpeg / libx264 / PyAV builds, verifier settings); analyze.py reports it.
--hashes-only skips the two verifier parts (and the fixture) and writes only <out> and
<out>_provenance.json.

Usage:  uv run --extra exp python experiments/harness.py --out PATH [--limit N] [--workers N]
            [--manifest CSV] [--videos DIR] [--methods v2|v3] [--hashes-only]
            [--registration JSON]
        The clip list (category, filename; an optional sha256 column is checked against each
        clip) defaults to experiments/results.csv, the clips folder to test_videos/. A list
        with a reason column is the held-out set: it needs --registration, committed and
        unmodified (check_registration); the provenance records its path, sha256 and commit.
Cache:  experiments/.cache/roc_v2/; delete it to start from scratch. Every key holds the input
        sha256s and the code that makes the entry. Cuts, encodes and uploads: + their ffmpeg args
        and tools() (full ffmpeg -version, libx264 build, overlay font file); per-file tracks:
        + hash_code() and the baseline functions; v3 digests (track_v3/): + v3_code() and
        track_v3; exports: + tools(), hash_code(), SEGMENTS and make_exports.py,
        edge/segments.py, k2a/record.py, k2a/hash_v3.py.
"""

import argparse
import csv
import functools
import glob
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from statistics import median

import av
import imagehash
import make_exports as me
import numpy as np
from make_exports import CONDITIONS, EDGE_CUT, LOWLIGHT_HARSH, LOWLIGHT_MODERATE, X264, edge_cut
from PIL import Image
from v2_precheck import track as precheck_track  # clip darkness exactly as the pre-check ranks it

from edge.segments import describe
from k2a import hash_v1, note
from k2a import hash_v2 as h
from k2a import hash_v3 as h3
from k2a.video import iter_frames
from server import verify

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "experiments", "results.csv")
VIDEOS = "test_videos"
# verified ground truth and the committed first run (5cd9acd): never written by a run
PROTECTED = {
    os.path.join(ROOT, "experiments", name)
    for name in ("results.csv", "robustness_results.csv", "results_v2.csv",
                 "results_v2_samecam.csv", "results_v2_spans.csv", "results_v2_provenance.json")
}  # fmt: skip
CACHE = os.path.join(ROOT, "experiments", ".cache", "roc_v2")
FOLDER = {"Normal": "Normal_Videos_for_Event_Recognition"}
FIXTURE = os.path.join(ROOT, "tests", "fixtures", "same_camera_negatives.json")
SEGMENTS = 6
NOTES = os.environ.get("K2A_NOTES", "1") == "1"  # 0: rows without brightness notes
UPLOAD_SHIFT_S = 4.4  # off the segment grid by 4.4 s and the bucket grid by half a bucket
UPLOADS_PER_CLIP = SEGMENTS  # later windows per clip: 60 s, as much as the archive holds
# the decoding and hashing packages every hash depends on (imagehash's pHash uses scipy, PIL)
PACKAGES = ("av", "opencv-python-headless", "imagehash", "numpy", "pillow", "scipy")

BENIGN = ("crf23", "crf28", "half")
# source -> (filter applied before the edge cut, conditions applied to its segments)
SOURCES = {
    "original": ([], tuple(CONDITIONS)),
    "lowlight15": (["-vf", LOWLIGHT_MODERATE], BENIGN),
    "lowlight33": (["-vf", LOWLIGHT_HARSH], BENIGN),
}
BASELINES = {"phash": imagehash.phash, "dhash": imagehash.dhash, "ahash": imagehash.average_hash}
METHODS = ("k2a_v1", *(f"k2a_v2_{v}" for v in h.VARIANTS), *BASELINES)
V3_METHODS = tuple(f"k2a_v3_{v}" for v in h3.VARIANTS)
METHOD_SETS = {"v2": METHODS, "v3": METHODS + V3_METHODS}
BITS = {
    "k2a_v1": 64, **{f"k2a_v2_{v}": 256 for v in h.VARIANTS}, **dict.fromkeys(BASELINES, 512),
    **dict.fromkeys(V3_METHODS, 256),
}  # fmt: skip
COLUMNS = (
    "source", "category", "clip", "segment", "clip_luma", "condition", "method",
    "bits", "set_bits", "distance", "frames", "hash",
)  # fmt: skip
SAMECAM_COLUMNS = (
    "set", "category", "clip", "archive_s", "upload", "crf", "verdict", "seq", "distance",
    "spans",
)  # fmt: skip
SPAN_COLUMNS = (
    "category", "clip", "export", "verdict", "expected", "verdict_ok", "oracle_ok", "problems",
    "places_ok", "places_s",
)  # fmt: skip


@functools.cache
def ffmpeg_version() -> str:
    """The whole `ffmpeg -version` output: version, configuration and libav* versions."""
    out = subprocess.run(
        ["ffmpeg", "-version"], capture_output=True, text=True, check=True, timeout=30
    )
    return out.stdout


@functools.cache
def x264_build() -> str:
    """libx264's build ("x264 - core N rN hash"). ffmpeg -version does not show it, but x264
    writes it into the SEI of every encode, so it is read from a tiny test encode."""
    with tempfile.TemporaryDirectory() as tmp:
        probe = os.path.join(tmp, "probe.mp4")
        _ffmpeg(["-f", "lavfi", "-i", "testsrc=size=64x64:rate=1:duration=1", *X264, probe])
        with open(probe, "rb") as f:
            found = re.search(rb"x264 - core \d+ r\d+ \w+", f.read())
    if not found:
        raise RuntimeError("no 'x264 - core' build string in a libx264 test encode")
    return found.group().decode()


@functools.cache
def drawtext_font() -> dict[str, str]:
    """The font file the overlay's drawtext renders with. The filter names none, so ffmpeg asks
    fontconfig for drawtext's default family "Sans" (frames match an explicit fontfile)."""
    cmd = ["fc-match", "-f", "%{file}", "Sans"]
    path = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30).stdout
    return {"path": path, "sha256": _sha(path)}


def tools() -> list[str]:
    """The builds every ffmpeg output depends on, for cache keys."""
    return [ffmpeg_version(), x264_build(), json.dumps(drawtext_font(), sort_keys=True)]


def _callable_id(f) -> str:
    """A callable's identity for a cache key: module, qualname and source; a partial's parts."""
    if isinstance(f, functools.partial):
        return repr((_callable_id(f.func), f.args, sorted(f.keywords.items())))
    return f"{f.__module__}.{f.__qualname__}\n{inspect.getsource(f)}"


@functools.cache
def packages() -> dict[str, str]:
    return {p: version(p) for p in PACKAGES}


@functools.cache
def hash_code() -> str:
    """What every hash depends on: the k2a hash and decoder sources, the decoding and hashing
    package versions and the FFmpeg libraries PyAV runs."""
    srcs = (hash_v1.__file__, h.__file__, inspect.getsourcefile(iter_frames))
    return _key(*map(_sha, srcs), json.dumps([packages(), av.library_versions], sort_keys=True))


def _ffmpeg(args: list[str]) -> None:
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-nostdin", "-y", *args], check=True, timeout=600
    )


def _sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _key(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:32]


def cut(
    src: str, pre: list[str], limit_s: float = SEGMENTS * h.SEGMENT_S
) -> list[tuple[str, float, float]]:
    """src up to limit_s, cut as the edge cuts it: (path, start_s, end_s) per segment (cached)."""
    code = map(inspect.getsource, (cut, edge_cut, me._ffmpeg))
    key = _key(_sha(src), *tools(), f"{limit_s:g}", *pre, *EDGE_CUT, *code)
    dst = os.path.join(CACHE, "cut", key)
    if not os.path.isdir(dst):
        tmp = dst + ".part"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        edge_cut(src, tmp, pre, limit_s)
        os.replace(tmp, dst)
    with open(os.path.join(dst, "list.csv"), newline="") as f:
        return [(os.path.join(dst, n), float(a), float(b)) for n, a, b in csv.reader(f)]


def encode(src: str, args: list[str]) -> str:
    """src processed with ffmpeg output args (cached)."""
    key = _key(_sha(src), *tools(), *args, *map(inspect.getsource, (encode, _ffmpeg)))
    dst = os.path.join(CACHE, "enc", key + ".mp4")
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".part.mp4"
        _ffmpeg(["-i", src, *args, tmp])
        os.replace(tmp, dst)
    return dst


def _middles(pts: list[float]) -> list[int | None]:
    """Per bucket, the index of the frame nearest the bucket's middle (earlier on a tie)."""
    width, t0 = h._us(h.BUCKET_S), h._us(pts[0])  # the exact bucket edges hash_v2 uses
    best: list[tuple[int, int] | None] = [None] * h.BUCKETS
    for i, t in enumerate(pts):
        k = (h._us(t) - t0) // width
        if 0 <= k < h.BUCKETS:
            off = abs(h._us(t) - t0 - k * width - width // 2)
            if best[k] is None or off < best[k][0]:
                best[k] = (off, i)
    return [None if b is None else b[1] for b in best]


def _luma_frames(path: str, wanted: set[float]) -> dict[float, np.ndarray]:
    """Full-resolution luma of the frames at the `wanted` times (what the baselines hash)."""
    out: dict[float, np.ndarray] = {}
    with av.open(path) as container:
        for frame in container.decode(video=0):
            if frame.time in wanted:
                out[frame.time] = frame.to_ndarray(format="gray")
                if len(out) == len(wanted):
                    break
    return out


def track(path: str) -> dict:
    """Decode once: pts, per-frame bits of every v2 variant, K2A v1, baselines per bucket (cached).

    The v2 part is the same (pts, bits) frame track the Stage 1 matcher consumes.
    """
    code = [inspect.getsource(f) for f in (track, _middles, _luma_frames)]
    names = json.dumps({k: _callable_id(f) for k, f in BASELINES.items()})
    dst = os.path.join(CACHE, "track", _key(_sha(path), hash_code(), *code, names) + ".json")
    if os.path.exists(dst):
        with open(dst) as f:
            return json.load(f)
    pts, grays = [], []
    for t, gray in iter_frames(path):
        pts.append(t)
        grays.append(gray)
    if not pts:
        raise ValueError(f"no frames decoded from {path}")
    out = {
        "pts": pts,
        "bits": {v: [h.frame_bits(g, v) for g in grays] for v in h.VARIANTS},
        "k2a_v1": hash_v1.compute_video_k2a_hash(path),
    }
    mids = _middles(pts)
    luma = _luma_frames(path, {pts[i] for i in mids if i is not None})
    for name, fn in BASELINES.items():
        # str(ImageHash) is 16 hex digits; an empty bucket (none in a full segment) is all zero
        out[name] = "".join(
            "0" * 16 if i is None else str(fn(Image.fromarray(luma[pts[i]]))) for i in mids
        )
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst + ".part", "w") as f:
        json.dump(out, f)
    os.replace(dst + ".part", dst)
    return out


@functools.cache
def v3_code() -> str:
    """What every v3 digest depends on: k2a/hash_v3.py, the hash_v2 code it reuses, the decoder,
    and the decoding package versions and FFmpeg libraries PyAV runs."""
    srcs = (h3.__file__, h.__file__, inspect.getsourcefile(iter_frames))
    pkgs = {p: packages()[p] for p in ("av", "opencv-python-headless", "numpy")}
    return _key(*map(_sha, srcs), json.dumps([pkgs, av.library_versions], sort_keys=True))


def track_v3(path: str) -> dict[str, str]:
    """Decode once: every hash_v3 variant's 0x digest, buckets anchored at the first frame as in
    hashes() (cached; digests only, no per-frame bits)."""
    key = _key(_sha(path), v3_code(), inspect.getsource(track_v3))
    dst = os.path.join(CACHE, "track_v3", key + ".json")
    if os.path.exists(dst):
        with open(dst) as f:
            return json.load(f)
    pts, grays = [], []
    for t, gray in iter_frames(path):
        pts.append(t)
        grays.append(gray)
    if not pts:
        raise ValueError(f"no frames decoded from {path}")
    out = {v: h.digest(h.buckets(pts, b, pts[0])[0]) for v, b in h3.track_bits(grays, pts).items()}
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst + ".part", "w") as f:
        json.dump(out, f)
    os.replace(dst + ".part", dst)
    return out


def hashes(tr: dict) -> dict[str, str]:
    """Every method's hash of one file, as 0x-hex; v2 buckets are anchored at the first frame."""
    out = {"k2a_v1": tr["k2a_v1"]}
    for v in h.VARIANTS:
        words, _ = h.buckets(tr["pts"], tr["bits"][v], tr["pts"][0])
        out[f"k2a_v2_{v}"] = h.digest(words)
    return out | {m: "0x" + tr[m] for m in BASELINES}


def _full(pts: list[float]) -> bool:
    """A whole 10 s segment: short by less than half a frame."""
    step = median(np.diff(pts)) if len(pts) > 1 else 0.0
    return len(pts) > 1 and pts[-1] - pts[0] + step >= h.SEGMENT_S - step / 2


# --- Verifier parts: server/verify.py's own steps, so the paper's numbers come from the code
# the server runs.


def verify_upload(path: str, rows: list[verify.Candidate]) -> verify.Decision:
    """server/api.py verify_upload's steps with `rows` as the store (as tests/test_exports.py)."""
    sha = verify.sha256_file(path)
    exact = [c for c in rows if c.sha256 == sha]
    info = verify.FileInfo(sha, None, None, None) if exact else verify.inspect(path, sha)
    # Cut by the span cap, an unbounded decode gives the same track; cut by the wall-clock
    # budget (a loaded machine), it does not, and the verdict would not be reproducible.
    if info.truncated and verify.inspect(path, sha, math.inf) != info:
        raise SystemExit(
            f"{path}: server/verify.py's {verify.DECODE_S:g} s decode budget cut this upload"
            f" before its {verify.MAX_TRACK_S:g} s span cap; rerun with fewer --workers"
        )
    return verify.decide(info, exact, None if exact else rows)


def archive(src: str, a: float, b: float) -> list[verify.Candidate]:
    """Clip time [a, b) recorded as the edge records it, rows described as the edge does."""
    pre = ["-vf", f"trim=start={a:g},setpts=PTS-STARTPTS"] if a else []
    rows, segs = [], cut(src, pre, b)
    for i, (path, start, end) in enumerate(segs):
        t0 = me.CLIP_BASE_S + a  # the edge derives the first segment's start (None)
        d = describe(path, None if i == 0 else t0 + start, t0 + end)
        rows.append(
            verify.Candidate(
                me.CLIP_CAMERA, i + 1, d.k2a, "chain", d.start_ms, d.duration_ms, d.sha256, 0
            )
        )
    return with_notes(rows, [path for path, _, _ in segs])


def upload(pieces: list[tuple[str, float, float]], crf: int) -> str:
    """Pieces (video, from s, to s) joined frame-exactly and encoded at crf (cached)."""
    srcs = list(dict.fromkeys(p for p, _, _ in pieces))
    parts = [
        f"[{srcs.index(p)}:v]trim=start={a:g}:end={b:g},setpts=PTS-STARTPTS,setsar=1,"
        f"format=yuv420p[p{i}]"
        for i, (p, a, b) in enumerate(pieces)
    ]
    joined = "".join(f"[p{i}]" for i in range(len(pieces)))
    graph = ";".join([*parts, f"{joined}concat=n={len(pieces)}:v=1:a=0[o]"])
    args = ["-filter_complex", graph, "-map", "[o]", *X264, "-crf", str(crf)]
    key = _key(*map(_sha, srcs), *tools(), *args, *map(inspect.getsource, (upload, _ffmpeg)))
    dst = os.path.join(CACHE, "upload", key + ".mp4")
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".part.mp4"
        _ffmpeg([*(x for s in srcs for x in ("-i", s)), *args, tmp])
        os.replace(tmp, dst)
    return dst


def _samecam_row(kind, src, span, pieces, crf, rows) -> tuple:
    d = verify_upload(upload(pieces, crf), rows)
    seq, dist = (d.match[0].seq, d.match[1]) if d.match else ("", "")
    what = "+".join(
        ("" if p == src else os.path.basename(p) + ":") + f"{a:g}-{b:g}" for p, a, b in pieces
    )
    return (kind, category_of(src), os.path.basename(src), span, what, crf, d.verdict, seq,
            "" if dist is None else dist, ";".join(s.type for s in d.spans))  # fmt: skip


def samecam_fixture() -> list[tuple]:
    """The listed same-camera cases, each at every listed CRF."""
    with open(FIXTURE) as f:
        cases = json.load(f)["cases"]
    out = []
    for c in cases:
        src, (a, b) = os.path.join(ROOT, c["clip"]), c["archive"]
        rows = archive(src, a, b)
        pieces = [
            (src, *p) if len(p) == 2 else (os.path.join(ROOT, p[0]), *p[1:]) for p in c["upload"]
        ]
        out += [_samecam_row("fixture", src, f"{a:g}-{b:g}", pieces, crf, rows) for crf in c["crf"]]
    return out


def samecam_clip(src: str) -> list[tuple]:
    """Archive: the clip's first 60 s. Uploads: up to UPLOADS_PER_CLIP later 10 s windows."""
    with av.open(src) as c:
        end = c.duration / 1e6 - 0.5  # metadata; half a second spare so a window is whole
    first = SEGMENTS * h.SEGMENT_S
    starts = [first + UPLOAD_SHIFT_S + h.SEGMENT_S * k for k in range(UPLOADS_PER_CLIP)]
    starts = [a for a in starts if a + h.SEGMENT_S <= end]
    if not starts:
        return []
    rows = archive(src, 0, first)
    return [
        _samecam_row("systematic", src, f"0-{first:g}", [(src, a, a + h.SEGMENT_S)], 23, rows)
        for a in starts
    ]


def exports(src: str) -> str:
    """Folder of the Stage 2 exports of the clip's first SEGMENTS segments (cached)."""
    # keyed on the code too: changed exports, ground truth, camera id or row hashes are rebuilt
    files = (me.__file__, inspect.getsourcefile(describe), me.record.__file__, h3.__file__)
    code = (*map(_sha, files), hash_code(), str(SEGMENTS), inspect.getsource(exports))
    out = os.path.join(CACHE, "exports", _key(_sha(src), *tools(), *code))
    if not os.path.isdir(out):
        tmp = out + ".part"
        shutil.rmtree(tmp, ignore_errors=True)
        camera, segs = me.from_clip(src, tmp)
        win = me.select(segs, None, SEGMENTS)
        for name in me.NAMES:  # one at a time: build() runs one ffmpeg per export it is given
            me.build(camera, win, tmp, [name])
        with open(os.path.join(tmp, "rows.json"), "w") as f:
            json.dump([[camera, s.seq, s.k2a, "chain", s.start_ms, s.duration_ms, s.sha256, 0]
                       for s in segs], f)  # fmt: skip
        os.replace(tmp, out)
    return out


def with_notes(rows: list[verify.Candidate], paths: list[str]) -> list[verify.Candidate]:
    """The rows with the brightness note of their segment files (cached), unless switched off."""
    if not NOTES:
        return rows
    out = []
    for row, path in zip(rows, paths, strict=True):
        assert row.sha256 == "0x" + _sha(path), path
        dst = os.path.join(CACHE, "note", _key(_sha(path), _sha(note.__file__), hash_code()))
        if not os.path.exists(dst):
            pts, grays = zip(*iter_frames(path), strict=True)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(f"{dst}.{os.getpid()}", "wb") as f:
                f.write(note.note(pts, grays))
            os.replace(f.name, dst)
        with open(dst, "rb") as f:
            out.append(row._replace(note=f.read()))
    return out


def places_ok(exp: dict, places: list[verify.Place]) -> bool:
    """Whether the stretch the verifier could not place lists its true recorded time."""
    starts = {s["seq"]: s["start_ms"] for s in exp["segments"]}
    for f, t in {(p.upload_from_s, p.upload_to_s) for p in places}:
        here = [p for p in places if (p.upload_from_s, p.upload_to_s) == (f, t)]
        for x in (f + 0.1 * (t - f), (f + t) / 2, t - 0.1 * (t - f)):
            got = (p for p in exp["pieces"] if p["upload_s"][0] <= x < p["upload_s"][1])
            piece = next(got, None)
            if piece is None or piece["source"] != "recording":
                return False
            at = starts[piece["seq"]] + 1000 * (piece["record_s"][0] + x - piece["upload_s"][0])
            if not any(p.camera == exp["camera"] and p.from_ms <= at <= p.to_ms for p in here):
                return False
    return bool(places)


def spans_clip(src: str) -> list[tuple]:
    """The clip's exports, each verified against every segment of the clip and scored by
    make_exports.check()."""
    out = exports(src)
    with open(os.path.join(out, "rows.json")) as f:
        rows = [verify.Candidate(*r) for r in json.load(f)]
    rows = with_notes(rows, sorted(glob.glob(os.path.join(out, "segments", "*.mp4"))))
    result = []
    for name in me.NAMES:
        with open(os.path.join(out, "expected", f"{name}.json")) as f:
            exp = json.load(f)
        d = verify_upload(os.path.join(out, exp["file"]), rows)
        bad = me.check(
            exp, d.verdict, [asdict(s) for s in d.spans], [asdict(e) for e in d.recording]
        )
        result.append(
            (category_of(src), os.path.basename(src), name, d.verdict, "|".join(exp["verdicts"]),
             int(d.verdict in exp["verdicts"]), int(not bad), "; ".join(bad),
             int(places_ok(exp, d.places)) if d.places or d.verdict == "ambiguous" else "",
             round(sum(p.to_ms - p.from_ms for p in d.places) / 1000, 1) if d.places else "")
        )  # fmt: skip
    return result


def clip_path(row: dict, videos: str = VIDEOS) -> str:
    return os.path.join(ROOT, videos, FOLDER.get(row["category"], row["category"]), row["filename"])


def category_of(path: str) -> str:
    folder = os.path.basename(os.path.dirname(path))
    return next((c for c, f in FOLDER.items() if f == folder), folder)


def process_clip(
    row: dict, videos: str = VIDEOS, methods: tuple[str, ...] = METHODS, hashes_only: bool = False
) -> dict:
    """One clip: hash rows, same-camera rows, span rows, full segments kept, seconds per part."""
    start = time.monotonic()
    src = clip_path(row, videos)
    luma = f"{precheck_track(src)[1]:.3f}"
    segs = {s: [p for p, _, _ in cut(src, pre)][:SEGMENTS] for s, (pre, _) in SOURCES.items()}
    v3 = any(m in V3_METHODS for m in methods)
    rows, kept, v3_s = [], 0, 0.0
    for i in range(min(len(v) for v in segs.values())):
        orig = {s: track(segs[s][i]) for s in SOURCES}
        if not all(_full(tr["pts"]) for tr in orig.values()):
            continue  # the clip's partial last segment
        kept += 1
        for s, (_, conditions) in SOURCES.items():
            for cond in ("orig", *conditions):  # "orig" first: its hashes are the reference
                path = segs[s][i] if cond == "orig" else encode(segs[s][i], CONDITIONS[cond])
                tr = orig[s] if cond == "orig" else track(path)
                hs = hashes(tr)
                if v3:
                    t0 = time.monotonic()
                    hs |= {f"k2a_v3_{v}": d for v, d in track_v3(path).items()}
                    v3_s += time.monotonic() - t0
                if cond == "orig":
                    ref = hs
                for m in methods:
                    a, b = int(hs[m], 16), int(ref[m], 16)
                    rows.append(
                        (s, row["category"], row["filename"], i, luma, cond, m, BITS[m],
                         a.bit_count(), (a ^ b).bit_count(), len(tr["pts"]), hs[m])
                    )  # fmt: skip
    secs = {"hashes": time.monotonic() - start} | ({"v3": v3_s} if v3 else {})
    out = {"rows": rows, "samecam": [], "spans": [], "kept": kept, "secs": secs}
    if hashes_only:
        return out
    start = time.monotonic()
    out["samecam"] = samecam_clip(src)
    secs["samecam"], start = time.monotonic() - start, time.monotonic()
    out["spans"] = spans_clip(src) if kept == SEGMENTS else []  # the clip is at least 60 s long
    secs["spans"] = time.monotonic() - start
    return out


def select(manifest: str, limit: int | None) -> list[dict]:
    """The clips of the manifest; --limit takes them round-robin across categories."""
    with open(manifest, newline="") as f:
        rows = [
            {k: r[k] for k in ("category", "filename", "sha256") if k in r}
            for r in csv.DictReader(f)
        ]
    if limit:
        rank: dict[str, int] = defaultdict(int)
        keyed = []
        for i, r in enumerate(rows):
            keyed.append((rank[r["category"]], i))
            rank[r["category"]] += 1
        rows = [rows[i] for i in sorted(i for _, i in sorted(keyed)[:limit])]
    return rows


def check_registration(manifest: str, registration: str | None) -> dict | None:
    """The pre-registration gate. A manifest with a reason column is the held-out set: its run
    needs --registration, a file tracked by git and unmodified against HEAD, so the candidates
    are committed before any held-out clip is hashed. Returns what the provenance records
    (path, sha256, last commit of the file), or None for a run without one."""
    with open(manifest, newline="") as f:
        held_out = "reason" in next(csv.reader(f), [])
    if registration is None:
        if held_out:
            raise SystemExit(f"{manifest} is a held-out manifest: --registration is required")
        return None
    path = os.path.abspath(registration)

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", "-C", ROOT, *args], capture_output=True, text=True, timeout=30
        )

    if git("ls-files", "--error-unmatch", "--", path).returncode:
        raise SystemExit(f"{registration} is not tracked by git: commit the registration first")
    if git("diff", "--quiet", "HEAD", "--", path).returncode:
        raise SystemExit(f"{registration} differs from HEAD: commit the registration first")
    commit = git("log", "-1", "--format=%H", "--", path).stdout.strip()
    return {"path": os.path.relpath(path, ROOT), "sha256": _sha(path), "commit": commit}


def provenance(clips: list[dict], args: argparse.Namespace) -> dict:
    """How the outputs are made; main() adds their sha256s once they are written."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", ROOT, *args], capture_output=True, text=True, check=True, timeout=30
        ).stdout.strip()

    def manifest(paths) -> dict[str, str]:
        return {os.path.relpath(p, ROOT): _sha(p) for p in sorted(set(paths))}

    with open(FIXTURE) as f:
        cases = json.load(f)["cases"]
    fixture = [c["clip"] for c in cases] + [p[0] for c in cases for p in c["upload"] if len(p) == 3]
    fixture = [] if args.hashes_only else fixture
    hash_srcs = (hash_v1.__file__, h.__file__, h3.__file__, inspect.getsourcefile(iter_frames))
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "harness_sha256": _sha(os.path.abspath(__file__)),  # untracked until it is committed
        "hash_sources": manifest(hash_srcs),  # an untracked k2a/hash_v3.py is not in git_dirty
        "command": sys.argv,
        "manifest": os.path.relpath(os.path.abspath(args.manifest), ROOT),
        "videos": args.videos,
        "methods": args.methods,
        "hashes_only": args.hashes_only,
        "clips": manifest(clip_path(r, args.videos) for r in clips),
        "fixture_clips": manifest(os.path.join(ROOT, p) for p in fixture),
        # the clip selection and, unless --hashes-only, the fixture
        "input_files": manifest([args.manifest] + ([] if args.hashes_only else [FIXTURE])),
        "uv_lock_sha256": _sha(os.path.join(ROOT, "uv.lock")),
        "ffmpeg": ffmpeg_version(),
        "x264": x264_build(),
        "drawtext_font": drawtext_font(),
        "av_library_versions": av.library_versions,
        "packages": packages(),
        "python": sys.version,
        "match_bits": verify.MATCH_BITS,
        "variant": h3.DEFAULT_VARIANT,
        "notes": NOTES,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, help="only N clips, round-robin across categories")
    ap.add_argument("--out", required=True, help="the main CSV; companions are written beside it")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--manifest", default=RESULTS, help="clip list CSV (category, filename)")
    ap.add_argument("--videos", default=VIDEOS, help="clips folder, relative to the repo root")
    ap.add_argument("--methods", choices=tuple(METHOD_SETS), default="v2")
    ap.add_argument("--hashes-only", action="store_true", help="skip the verifier parts")
    ap.add_argument("--registration", help="committed registration JSON (held-out runs)")
    args = ap.parse_args()
    args.manifest = os.path.abspath(args.manifest)
    base = os.path.splitext(args.out)[0]
    written = (args.out, *(base + x for x in ("_samecam.csv", "_spans.csv", "_provenance.json")))
    for p in written:
        if os.path.abspath(p) in PROTECTED:
            raise SystemExit(f"refusing to overwrite {p}: it is verified ground truth")
    registration = check_registration(args.manifest, args.registration)
    clips = select(args.manifest, args.limit)
    missing = [clip_path(r, args.videos) for r in clips]
    missing = [p for p in missing if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"{len(missing)} clips missing, first: {missing[0]}")
    prov = provenance(clips, args)  # before the pool: forked workers inherit the cached builds
    prov["registration"] = registration
    bad = [
        r["filename"]
        for r in clips
        if "sha256" in r
        and prov["clips"][os.path.relpath(clip_path(r, args.videos), ROOT)] != r["sha256"]
    ]
    if bad:
        raise SystemExit(f"{len(bad)} clips differ from the manifest's sha256, first: {bad[0]}")

    start = time.monotonic()
    work = functools.partial(
        process_clip,
        videos=args.videos,
        methods=METHOD_SETS[args.methods],
        hashes_only=args.hashes_only,
    )
    with ProcessPoolExecutor(args.workers) as pool:
        fixture = None if args.hashes_only else pool.submit(samecam_fixture)
        results = list(pool.map(work, clips))
        fixture = None if fixture is None else fixture.result()
    wall = time.monotonic() - start
    for r, res in zip(clips, results, strict=True):
        parts = ", ".join(f"{k} {v:.1f} s" for k, v in res["secs"].items())
        print(f"{r['filename']}: {res['kept']} segments, {parts}", file=sys.stderr)
    outputs = [(args.out, COLUMNS, [x for res in results for x in res["rows"]])]
    if not args.hashes_only:
        outputs += [
            (
                base + "_samecam.csv",
                SAMECAM_COLUMNS,
                fixture + [x for r in results for x in r["samecam"]],
            ),
            (base + "_spans.csv", SPAN_COLUMNS, [x for res in results for x in res["spans"]]),
        ]
    for path, columns, rows in outputs:
        with open(path, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(columns)
            w.writerows(rows)
    prov["outputs"] = {os.path.basename(p): _sha(p) for p, _, _ in outputs}
    prov_path = base + "_provenance.json"
    with open(prov_path + ".part", "w") as f:
        json.dump(prov, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(prov_path + ".part", prov_path)
    segments = sum(res["kept"] for res in results)
    total = {k: sum(res["secs"][k] for res in results) for k in results[0]["secs"]}
    parts = [f"hashes {total['hashes'] / max(segments, 1):.1f} s per segment"]
    if "v3" in total:  # included in hashes
        parts.append(f"of which v3 {total['v3'] / max(segments, 1):.2f} s")
    if not args.hashes_only:
        parts.append(f"same-camera {total['samecam']:.1f} s, spans {total['spans']:.1f} s")
    print(
        f"{len(clips)} clips, {segments} segments, {wall:.1f} s wall with {args.workers} workers;"
        f" in one worker: {', '.join(parts)} -> {', '.join(p for p, _, _ in outputs)},"
        f" {prov_path}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()

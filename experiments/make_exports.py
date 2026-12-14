"""Stage 2 export harness: evidence copies with known edits and machine-readable ground truth.

Takes the ordered segments of one recording, from an edge data dir (logbook.sqlite3 and
segments/, every file checked against its row's SHA-256) or a clip cut as the edge cuts it
(--clip), and writes exports of a window of consecutive segments, plus expected/<name>.json
for each. Every export is an edit list in frames: frame ranges of the window, or frames of
foreign footage (lavfi mandelbrot, never recorded), joined in order. The ground truth (which
segment and recorded time lands where in the upload, what recorded time it skips) comes from
the decoded frame times of the window and of the written file, never from the matcher. The
written file's frame count, every join and every piece's length are checked against the list.

The expected verdicts are what server/verify.py should answer (plan() gives the reasons).
check() is the oracle that compares a verify result with an expected file; its tolerances are
EDGE_TOL_S for span edges and OFFSET_TOL_S for offsets and recorded times.

Usage:
  uv run python experiments/make_exports.py --clip test_videos/Shoplifting/Shoplifting003_x264.mp4 \
      --out /tmp/exports
  uv run python experiments/make_exports.py --logbook .dev/edge-data --out .dev/smoke/exports \
      --only exact,crf28,trim_both,cut_segment,splice
"""

import argparse
import bisect
import csv
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import accumulate
from statistics import median

import av

from edge.segments import describe
from k2a import hash_v2 as h
from k2a import record

# The recording output of edge/capture.py Capture.command(); -threads 1 keeps x264 bit-exact
# across machines (its output depends on the thread count).
EDGE_CUT = [
    "-map", "0:v:0", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
    "-threads", "1", "-pix_fmt", "yuv420p",
    "-force_key_frames", f"expr:gte(t,n_forced*{h.SEGMENT_S:g})",
    "-f", "segment", "-segment_time", f"{h.SEGMENT_S:g}", "-segment_time_delta", "0.01",
    "-reset_timestamps", "1", "-segment_format", "mp4",
]  # fmt: skip
X264 = ["-an", "-c:v", "libx264", "-preset", "fast", "-threads", "1", "-pix_fmt", "yuv420p"]
# condition -> ffmpeg output args (shared with experiments/harness.py, Stage 3)
CONDITIONS = {
    "crf23": [*X264, "-crf", "23"],
    "crf28": [*X264, "-crf", "28"],
    "half": ["-vf", "scale=trunc(iw/4)*2:trunc(ih/4)*2", *X264, "-crf", "23"],  # 320x240 -> 160x120
    "bright": ["-vf", "eq=brightness=0.3", *X264, "-crf", "23"],  # paper 1's brightness edit
    "darken": ["-vf", "eq=brightness=-0.15", *X264, "-crf", "23"],  # v2_precheck's darken
    "overlay": [
        "-vf",
        "drawtext=text='TAMPERED':fontcolor=red:fontsize=24:x=10:y=10",  # paper 1's overlay
        *X264,
        "-crf",
        "23",
    ],
}
# Low light at two levels: luma gain = (2**-stops) ** (1/2.2) on video-range luma (gamma 2.2),
# then temporal luma noise; ffmpeg's noise filter has a fixed default seed, so it is repeatable.
LOWLIGHT_MODERATE = "lutyuv=y=16+(val-16)*0.623,noise=c0s=8:c0f=t"  # -1.5 stops
LOWLIGHT_HARSH = "lutyuv=y=16+(val-16)*0.351,noise=c0s=8:c0f=t"  # 10 % linear, about -3.3 stops

CLIP_BASE_S = 1_700_000_000.0  # wall-clock time given to the start of a --clip recording
CLIP_CAMERA = "0x" + record.camera_id("make-exports").hex()
EDGE_TOL_S = h.BUCKET_S  # a span edge may sit one bucket from a ground-truth boundary
OFFSET_TOL_S = 0.1  # offsets and recorded times vs the truth (3 frames at 30 fps)
MIN_SEGMENTS = 5  # the edits below reach into the window's 5th segment
AFFIRMATIVE = ("exact", "content_match", "edited")

BENIGN = ["content_match"]
EDITED = ["edited"]
NAMES = (
    "exact", "concat3", "crf23", "crf28", "half", "trim_start", "trim_end", "trim_both",
    "cut_segment", "cut_mid", "splice", "replace", "bright", "darken", "lowlight", "overlay",
)  # fmt: skip


@dataclass(frozen=True)
class Segment:
    seq: int
    start_ms: int
    duration_ms: int
    sha256: str
    k2a: str
    file: str


def _ffmpeg(args: Sequence[str]) -> None:
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-nostdin", "-y", *args], check=True, timeout=600
    )


def _sha(path: str) -> str:
    with open(path, "rb") as f:
        return "0x" + hashlib.file_digest(f, "sha256").hexdigest()


def edge_cut(
    src: str, out_dir: str, pre: Sequence[str] = (), limit_s: float | None = None
) -> list[tuple[str, float, float]]:
    """Cut src into 10 s files out_dir/seg_000.mp4, ... as edge/capture.py records them;
    (path, start_s, end_s) per segment from ffmpeg's segment list (start 0 for the first)."""
    listing = os.path.join(out_dir, "list.csv")
    limit = ["-t", f"{limit_s:g}"] if limit_s else []
    _ffmpeg(
        [*limit, "-i", src, *pre, *EDGE_CUT, "-segment_list", listing,
         "-segment_list_type", "csv", os.path.join(out_dir, "seg_%03d.mp4")]
    )  # fmt: skip
    with open(listing, newline="") as f:
        return [(os.path.join(out_dir, n), float(a), float(b)) for n, a, b in csv.reader(f)]


def from_clip(clip: str, out: str) -> tuple[str, list[Segment]]:
    """The whole clip recorded as the edge records it (into out/segments/) and described as the
    edge describes each segment."""
    seg_dir = os.path.join(out, "segments")
    os.makedirs(seg_dir, exist_ok=True)
    segs = []
    for i, (path, start, end) in enumerate(edge_cut(clip, seg_dir)):
        # ffmpeg reports the first segment's start as 0; the edge derives it (start None)
        d = describe(path, None if i == 0 else CLIP_BASE_S + start, CLIP_BASE_S + end)
        segs.append(Segment(i + 1, d.start_ms, d.duration_ms, d.sha256, d.k2a, path))
    return CLIP_CAMERA, segs


def from_logbook(data_dir: str) -> tuple[str, list[Segment]]:
    """Every row of an edge logbook (read-only), with its file under data_dir/segments/."""
    db = sqlite3.connect(f"file:{os.path.join(data_dir, 'logbook.sqlite3')}?mode=ro", uri=True)
    try:
        (identity,) = db.execute("SELECT value FROM meta WHERE key = 'identity'").fetchone()
        rows = db.execute(
            "SELECT seq, start_ms, duration_ms, sha256, k2a, file FROM segments ORDER BY seq"
        ).fetchall()
    finally:
        db.close()
    seg_dir = os.path.join(data_dir, "segments")  # the logbook's paths may be from another mount
    segs = [Segment(*r[:5], os.path.join(seg_dir, os.path.basename(r[5]))) for r in rows]
    return "0x" + identity.split(":")[0], segs


def select(segs: list[Segment], first: int | None, n: int) -> list[Segment]:
    """n consecutive segments from seq `first` (default: the first), each file present and
    hashing to its row's SHA-256: the exports attribute those bytes to that row."""
    if n < MIN_SEGMENTS:
        raise ValueError(f"need at least {MIN_SEGMENTS} segments, got {n}")
    i = next((i for i, s in enumerate(segs) if first is None or s.seq == first), None)
    win = [] if i is None else segs[i : i + n]
    if len(win) < n:
        raise ValueError(f"fewer than {n} segments from seq {first}")
    for a, b in zip(win, win[1:], strict=False):
        if b.seq != a.seq + 1:
            raise ValueError(f"segments {a.seq} and {b.seq} are not consecutive")
    for s in win:
        if not os.path.exists(s.file):
            raise ValueError(f"segment {s.seq}: file missing (pruned?): {s.file}")
        if _sha(s.file) != s.sha256:
            raise ValueError(f"segment {s.seq}: {s.file} does not hash to its row's sha256")
    return win


def _track(path: str) -> list[float]:
    """Decoded frame times of a video in seconds from its first frame, plus its end (the last
    frame plus the median frame step)."""
    with av.open(path) as c:
        t = sorted(float(f.time) for f in c.decode(video=0) if f.time is not None)
    if len(t) < 2:
        raise ValueError(f"{path}: fewer than 2 frames")
    step = median(b - a for a, b in zip(t, t[1:], strict=False))
    return [x - t[0] for x in t] + [t[-1] - t[0] + step]


def _step(t: list[float]) -> float:
    return median(b - a for a, b in zip(t, t[1:], strict=False))


def _joins(t: list[float], at: Iterable[int], what: str) -> None:
    """The frames on both sides of each join are one frame step apart: no gap, no overlap."""
    step = _step(t)
    for k in at:
        if 0 < k < len(t) - 1 and not 0.5 * step <= t[k] - t[k - 1] <= 1.5 * step:
            gap = t[k] - t[k - 1]
            raise RuntimeError(
                f"{what}: frames {k - 1} and {k} are {gap:.4f} s apart, not one step"
            )


def _timing(win: list[Segment], t: list[float], first: list[int]) -> None:
    """The rows' recorded times agree with the window's frames within half a frame, so the
    joined window is the recording as timed (no recording gap between rows is hidden)."""
    half = _step(t) / 2
    for i, s in enumerate(win):
        at, length = t[first[i]], t[first[i + 1]] - t[first[i]]
        row_at = (s.start_ms - win[0].start_ms) / 1000
        if abs(row_at - at) > half or abs(s.duration_ms / 1000 - length) > half:
            raise ValueError(
                f"segment {s.seq}: its row starts {row_at:.3f} s into the window and lasts"
                f" {s.duration_ms} ms, its frames {at:.3f} s and {length * 1000:.0f} ms"
                " (a recording gap or a clock step: choose another window)"
            )


def _r(x: float) -> float:
    return round(x, 3) + 0.0  # no -0.0


def _split(k0: int, k1: int, first: list[int]):
    """(segment index, from, to) of the window frames [k0, k1), per segment."""
    for i in range(len(first) - 1):
        a, z = max(k0, first[i]), min(k1, first[i + 1])
        if a < z:
            yield i, a, z


def truth(pieces, win: list[Segment], t: list[float], first: list[int], u: list[float]):
    """Ground truth of an edit list, from frame times: (pieces, removed, duration_s).

    pieces: ("rec", k0, k1), the window's frames [k0, k1), or ("foreign", 0, n), n frames of
    foreign footage, joined in that order. t: the window's frame times plus its end; first: the
    index in t of each segment's first frame, plus the frame count; u: the written file's frame
    times plus its end. Recorded pieces are split per segment, with recorded times from the
    segment's first frame (what its row's start_ms stands for), and are whole when they hold
    every frame of it. Removed: recorded frames skipped between two recorded pieces (not at the
    window's ends), per segment, at the upload time of the junction; replaced when foreign
    footage fills the skip.
    """
    out, removed, c, prev = [], [], 0, None  # c: the written file's frame where a piece starts

    def rec(i: int, a: int, z: int) -> list[float]:
        return [_r(t[a] - t[first[i]]), _r(t[z] - t[first[i]])]

    for src, k0, k1 in pieces:
        if src == "foreign":
            out.append({"upload_s": [_r(u[c]), _r(u[c + k1 - k0])], "source": "foreign"})
        else:
            if prev is not None:
                for i, a, z in _split(prev[0], k0, first):
                    removed.append(
                        {"seq": win[i].seq, "record_s": rec(i, a, z),
                         "upload_at_s": _r(u[prev[1]]), "replaced": prev[1] != c}
                    )  # fmt: skip
            for i, a, z in _split(k0, k1, first):
                out.append(
                    {"upload_s": [_r(u[c + a - k0]), _r(u[c + z - k0])], "source": "recording",
                     "seq": win[i].seq, "record_s": rec(i, a, z),
                     "whole": (a, z) == (first[i], first[i + 1])}
                )  # fmt: skip
            prev = (k1, c + k1 - k0)
        c += k1 - k0
    return out, removed, _r(u[c])


def plan(t: list[float], first: list[int], rate) -> dict[str, dict]:
    """Every export: what it is, how it is made, its edit list in window frames, the verdicts
    the current verifier should give (with the reason where it is not obvious), whether altered
    spans of the right rows are expected over recorded pieces (changed: photometric edits), and
    the span types allowed over foreign footage (inserted)."""
    n, (s1, s2, s3, s4) = first[-1], first[1:5]

    def at(x: float) -> int:  # the first window frame at or after x s (the window's end if none)
        return bisect.bisect_left(t, x - 1e-6, 0, n)

    head, tail = at(3.7), at(t[s4] + 5)  # 3.7 s into the 1st segment; 5 s into the 5th
    ten = round(10 * rate)  # 10 s of foreign footage, in frames
    whole = [("rec", 0, n)]

    def e(edit, verdicts, pieces, args=None, copy=None, inserted=(), changed=False, why=""):
        return dict(edit=edit, verdicts=verdicts, pieces=pieces, args=args, copy=copy,
                    inserted=list(inserted), changed=changed, why=why)  # fmt: skip

    # Photometric edits (K2A does not claim to detect them): variant d sets 16 bits by whether
    # a block's level is at least 128 (a global luma change moves these) and 16 by whether it
    # is above its right neighbour (an order a global change keeps). Numbers: v2_precheck.md,
    # variant d, first segment of the 20 darkest clips, MATCH_BITS = 12 per segment.
    bright = "+0.3 pushes blocks across 128; pre-check 77.5 bits per segment, min 15: none match"
    darken = (
        "-0.15 pushes blocks above 128 below it; pre-check mean 15.4 bits, min 1: some stretches"
        " may still match and anchor (edited, the rest altered on the same rows) or carry too"
        " little change to anchor (inconclusive); not content_match, the mean is over 12"
    )
    low = (
        "gain 0.623 drops every block in [128, 196) below 128, a wider band than darken's (the"
        " noise is outvoted in each bucket's majority): the same outcomes as darken"
    )
    overlay = "a 24 px caption at the top left touches 2 of the 16 blocks (80x60 px): all match"
    lowlight = ["-vf", LOWLIGHT_MODERATE, *X264, "-crf", "23"]
    some = ["no_match", "edited", "inconclusive"]
    return {
        "exact": e("bytes of the window's 2nd segment", ["exact"], [("rec", s1, s2)], copy=[1]),
        "concat3": e("segments 2-4 joined by stream copy", BENIGN, [("rec", s1, s4)],
                     copy=[1, 2, 3]),
        "crf23": e("re-encode, CRF 23", BENIGN, whole, CONDITIONS["crf23"]),
        "crf28": e("re-encode, CRF 28", BENIGN, whole, CONDITIONS["crf28"]),
        "half": e("half-size downscale", BENIGN, whole, CONDITIONS["half"]),
        "trim_start": e("first 3.7 s trimmed", BENIGN, [("rec", head, n)]),
        "trim_end": e("ends 5 s into the 5th segment", BENIGN, [("rec", 0, tail)]),
        "trim_both": e("both ends trimmed", BENIGN, [("rec", head, tail)]),
        "cut_segment": e("3rd segment cut out", EDITED, [("rec", 0, s2), ("rec", s3, n)]),
        "cut_mid": e("8 s cut across a segment boundary", EDITED,
                     [("rec", 0, at(t[s2] + 3)), ("rec", at(t[s3] + 1), n)]),
        "splice": e("10 s of foreign footage inserted before the 3rd segment", EDITED,
                    [("rec", 0, s2), ("foreign", 0, ten), ("rec", s2, n)], inserted=["foreign"]),
        # One alignment runs on both sides, so the verifier compares the replaced row there.
        "replace": e("3rd segment replaced by as many frames of foreign footage", EDITED,
                     [("rec", 0, s2), ("foreign", 0, s3 - s2), ("rec", s3, n)],
                     inserted=["altered", "foreign"]),
        "bright": e("brightened (eq brightness +0.3)", ["no_match"], whole, CONDITIONS["bright"],
                    changed=True, why=bright),
        "darken": e("darkened (eq brightness -0.15)", some, whole, CONDITIONS["darken"],
                    changed=True, why=darken),
        "lowlight": e("low light, -1.5 stops plus noise", some, whole, lowlight, changed=True,
                      why=low),
        "overlay": e("text overlay", BENIGN, whole, CONDITIONS["overlay"], changed=True,
                     why=overlay),
    }  # fmt: skip


def _concat_list(paths: list[str], at: str) -> str:
    with open(at, "w") as f:
        for p in paths:
            f.write("file '" + os.path.abspath(p).replace("'", "'\\''") + "'\n")
    return at


def _graph(pieces: list[tuple[str, int, int]]) -> str:
    """Take each piece's frames from input 0 (the window) or 1 (foreign) and join them."""
    parts = [
        f"[{int(src == 'foreign')}:v]trim=start_frame={a}:end_frame={z},setpts=PTS-STARTPTS,"
        f"setsar=1,format=yuv420p[p{i}]"
        for i, (src, a, z) in enumerate(pieces)
    ]
    joined = "".join(f"[p{i}]" for i in range(len(pieces)))
    return ";".join([*parts, f"{joined}concat=n={len(pieces)}:v=1:a=0[o]"])


def build(
    camera: str, win: list[Segment], out: str, only: Sequence[str] | None = None
) -> list[str]:
    """Write the exports of window `win` and their expected files into out; returns the names."""
    if unknown := set(only or ()) - set(NAMES):
        raise ValueError(f"unknown exports: {sorted(unknown)}")
    names = [n for n in NAMES if not only or n in only]
    os.makedirs(os.path.join(out, "expected"), exist_ok=True)
    with av.open(win[0].file) as c:
        v = c.streams.video[0]
        size, rate = f"{v.codec_context.width}x{v.codec_context.height}", v.average_rate
    if not rate:
        raise ValueError(f"{win[0].file}: no frame rate")

    def make(name: str) -> None:
        e, dst = plans[name], os.path.join(out, f"{name}.mp4")
        if e["copy"] and len(e["copy"]) == 1:
            shutil.copyfile(win[e["copy"][0]].file, dst)  # the very bytes, not a remux
            cmd = ["copy", win[e["copy"][0]].file]
        elif e["copy"]:
            lst = _concat_list([win[i].file for i in e["copy"]], os.path.join(tmp, f"{name}.txt"))
            cmd = ["-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", dst]
        elif e["args"]:
            cmd = ["-i", base, *e["args"], dst]
        else:
            alien = [z for src, _, z in e["pieces"] if src == "foreign"]
            lavfi = ["-f", "lavfi", "-t", f"{float(alien[0] / rate) + 1:.3f}", "-i",
                     f"mandelbrot=size={size}:rate={rate}"] if alien else []  # fmt: skip
            cmd = ["-i", base, *lavfi, "-filter_complex", _graph(e["pieces"]),
                   "-map", "[o]", *X264, "-crf", "23", dst]  # fmt: skip
        if cmd[0] != "copy":
            _ffmpeg(cmd)
        u = _track(dst)
        counts = [z - a for _, a, z in e["pieces"]]
        if len(u) - 1 != sum(counts):
            raise RuntimeError(f"{name}: {len(u) - 1} frames written, the edit has {sum(counts)}")
        starts = [0, *accumulate(counts)]
        _joins(u, starts[1:-1], name)
        for (src, a, z), c0, c1 in zip(e["pieces"], starts, starts[1:], strict=False):
            want = t[z] - t[a] if src == "rec" else float((z - a) / rate)
            if abs(u[c1] - u[c0] - want) > _step(u) / 2:
                raise RuntimeError(f"{name}: a piece lasts {u[c1] - u[c0]:.3f} s, not {want:.3f}")
        pieces, removed, duration = truth(e["pieces"], win, t, first, u)
        used = {p["seq"] for p in pieces if "seq" in p} | {r["seq"] for r in removed}
        segments = [
            {"seq": s.seq, "start_ms": s.start_ms, "duration_ms": s.duration_ms,
             "sha256": s.sha256, "file": os.path.basename(s.file),
             "window_s": [_r(t[first[i]]), _r(t[first[i + 1]])]}
            for i, s in enumerate(win) if s.seq in used
        ]  # fmt: skip
        expected = {
            "name": name,
            "file": f"{name}.mp4",
            "sha256": _sha(dst),
            "edit": e["edit"],
            # window.mp4: the window's segments joined by the concat demuxer (stream copy)
            "how": " ".join(os.path.basename(x) if os.path.exists(x) else x for x in cmd),
            "camera": camera,
            "segments": segments,
            "duration_s": duration,
            "pieces": pieces,
            "removed": removed,
            "verdicts": e["verdicts"],
            "why": e["why"],
            "changed": e["changed"],
            "inserted_labels": e["inserted"],
        }
        with open(os.path.join(out, "expected", f"{name}.json"), "w") as f:
            json.dump(expected, f, indent=1)
            f.write("\n")

    with tempfile.TemporaryDirectory() as tmp:
        base = os.path.join(tmp, "window.mp4")
        lst = _concat_list([s.file for s in win], os.path.join(tmp, "window.txt"))
        _ffmpeg(["-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", base])
        t = _track(base)
        first = [0, *accumulate(len(_track(s.file)) - 1 for s in win)]
        if first[-1] != len(t) - 1:
            raise RuntimeError(f"window.mp4 has {len(t) - 1} frames, its segments {first[-1]}")
        _joins(t, first[1:-1], "window.mp4")
        _timing(win, t, first)
        plans = plan(t, first, rate)
        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            list(pool.map(make, names))  # each export is its own ffmpeg process
    return names


def _covered(lo: float, hi: float, intervals: list[tuple[float, float]]) -> bool:
    for a, z in sorted(intervals):
        if a > lo + 0.002:
            break
        lo = max(lo, z)
    return lo >= hi


def _inside(a: float, z: float, lo: float, hi: float) -> bool:
    return lo - EDGE_TOL_S <= a and z <= hi + EDGE_TOL_S


def check(exp: dict, verdict: str, spans: list[dict], recording: list[dict]) -> list[str]:
    """What in a verify result disagrees with an expected file (empty: it agrees).

    spans / recording: dicts with the keys of /api/verify's match.spans and match.recording.
    Whatever the verdict: it is one of the expected ones; the spans are one partition of the
    upload; every matched, partial or altered span names the expected camera and segment where
    the export holds it (edges within EDGE_TOL_S), with its offset and recorded times within
    OFFSET_TOL_S of the truth, matched only for a whole segment and partial only for part of
    one (or beside an altered span of its row); altered spans sit on rows the edit changed or
    replaced, foreign spans on foreign footage, missing events on recording the export skipped
    there (extent and upload position within EDGE_TOL_S); no gap or unindexed events (the
    window is contiguous). For an affirmative verdict also: unresolved spans only within
    EDGE_TOL_S of the file's ends and joins; every piece covered by the spans it expects (its
    row's, or the inserted labels), except EDGE_TOL_S at each end; every skip nothing replaced
    reported missing over its extent.
    """
    tol, bad = EDGE_TOL_S, []
    if verdict not in exp["verdicts"]:
        bad.append(f"verdict {verdict}, expected one of {exp['verdicts']}")
    cam, dur, pieces = exp["camera"], exp["duration_s"], exp["pieces"]
    # The verdict must agree with its own spans (server/verify.py's rules).
    kinds = {s["type"] for s in spans}
    if verdict in ("no_match", "ambiguous") and spans:
        bad.append(f"{verdict} with spans")
    if verdict == "content_match" and kinds & {"altered", "foreign"}:
        bad.append("content_match with altered or foreign spans")
    if verdict == "edited" and not (
        kinds & {"altered", "foreign"} or any(e["type"] == "missing" for e in recording)
    ):
        bad.append("edited without an altered or foreign span or missing recording")
    if spans:
        if spans[0]["upload_from_s"] != 0 or abs(spans[-1]["upload_to_s"] - dur) > 0.002:
            bad.append(f"spans run {spans[0]['upload_from_s']}-{spans[-1]['upload_to_s']} s,"
                       f" the upload 0-{dur} s")  # fmt: skip
        bad += [f"spans {a['upload_to_s']} and {b['upload_from_s']} s do not join"
                for a, b in zip(spans, spans[1:], strict=False)
                if a["upload_to_s"] != b["upload_from_s"]]  # fmt: skip
        bad += [f"empty {s['type']} span at {s['upload_from_s']} s" for s in spans
                if not s["upload_from_s"] < s["upload_to_s"]]  # fmt: skip
    rec = [p for p in pieces if p["source"] == "recording"]
    alien = [p for p in pieces if p["source"] == "foreign"]
    # Where a row's footage may be shown: (upload from, to, offset, whole, how it may be shown).
    homes: dict[int, list[tuple]] = {}
    for p in rec:
        (u0, u1), r0 = p["upload_s"], p["record_s"][0]
        kinds = ("matched", "partial", "altered") if exp["changed"] else ("matched", "partial")
        homes.setdefault(p["seq"], []).append((u0, u1, u0 - r0, p["whole"], kinds))
    for q in alien:
        for r in exp["removed"]:  # a replaced row is compared over the footage that replaced it
            if r["replaced"] and "altered" in exp["inserted_labels"]:
                if abs(r["upload_at_s"] - q["upload_s"][0]) <= tol:
                    off = r["upload_at_s"] - r["record_s"][0]
                    homes.setdefault(r["seq"], []).append(
                        (*q["upload_s"], off, False, ("altered",))
                    )
    altered = {s["seq"] for s in spans if s["type"] == "altered"}
    for s in spans:
        kind, a, z = s["type"], s["upload_from_s"], s["upload_to_s"]
        where = f"{kind} span {a}-{z} s"
        if kind in ("matched", "partial", "altered"):
            fits = [
                (off, whole)
                for u0, u1, off, whole, kinds in homes.get(s["seq"], []) if kind in kinds
                and _inside(a, z, u0, u1) and abs(s["offset_s"] - off) <= OFFSET_TOL_S
                and abs(s["record_from_s"] - (a - off)) <= OFFSET_TOL_S
                and abs(s["record_to_s"] - (z - off)) <= OFFSET_TOL_S
            ]  # fmt: skip
            if s["camera"] != cam or not fits:
                bad.append(f"{where} names {s['camera']} segment {s['seq']} at offset"
                           f" {s['offset_s']} s, recorded {s['record_from_s']}-{s['record_to_s']}"
                           " s: the export holds no such footage there")  # fmt: skip
            elif kind == "matched" and not any(w for _, w in fits):
                bad.append(f"{where}: segment {s['seq']} is only partly there")
            elif kind == "partial" and all(w for _, w in fits) and s["seq"] not in altered:
                bad.append(f"{where}: segment {s['seq']} is all there")
        elif kind == "foreign":
            if "foreign" not in exp["inserted_labels"] or not any(
                _inside(a, z, *q["upload_s"]) for q in alien
            ):
                bad.append(f"{where}: the export holds no foreign footage there")
        elif kind == "unresolved":
            if verdict in AFFIRMATIVE:
                edges = {0.0, dur, *(x for p in pieces for x in p["upload_s"])}
                if not any(_inside(a, z, x, x) for x in edges):
                    bad.append(f"{where}: not at an end or a join of the export")
        else:
            bad.append(f"{where}: unknown span type")
    removed = exp["removed"]
    for e in recording:
        what = f"{e['type']} event for segment {e['seq']} at upload {e['upload_from_s']} s"
        if e["type"] != "missing":
            bad.append(f"{what}: the window is contiguous")
        elif e["camera"] != cam or not any(
            r["seq"] == e["seq"]
            and _inside(e["record_from_s"], e["record_to_s"], *r["record_s"])
            and abs(e["upload_from_s"] - r["upload_at_s"]) <= tol
            for r in removed
        ):
            bad.append(f"{what}: the export skips no such recording there")
    if verdict not in AFFIRMATIVE:
        return bad
    for p in pieces:
        lo, hi = p["upload_s"][0] + tol, p["upload_s"][1] - tol
        if lo >= hi:
            continue
        if p["source"] == "recording":
            kinds = ("matched", "partial", "altered") if exp["changed"] else ("matched", "partial")
            got = [s for s in spans if s["type"] in kinds and s["seq"] == p["seq"]]
            what = f"segment {p['seq']}"
        else:
            got = [s for s in spans if s["type"] in exp["inserted_labels"]]
            what = f"foreign footage ({'/'.join(exp['inserted_labels'])})"
        if not _covered(lo, hi, [(s["upload_from_s"], s["upload_to_s"]) for s in got]):
            bad.append(f"upload {p['upload_s'][0]}-{p['upload_s'][1]} s is not shown as {what}")
    for r in removed:
        lo, hi = r["record_s"][0] + tol, r["record_s"][1] - tol
        if r["replaced"] or lo >= hi:
            continue
        got = [
            (e["record_from_s"], e["record_to_s"])
            for e in recording
            if e["type"] == "missing" and e["seq"] == r["seq"]
            and abs(e["upload_from_s"] - r["upload_at_s"]) <= tol
        ]  # fmt: skip
        if not _covered(lo, hi, got):
            gone = f"recorded {r['record_s'][0]}-{r['record_s'][1]} s of segment {r['seq']}"
            bad.append(f"{gone}, skipped at upload {r['upload_at_s']} s, is not reported missing")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--clip", help="a video, recorded here as the edge records it")
    src.add_argument("--logbook", help="an edge data dir (logbook.sqlite3 and segments/)")
    ap.add_argument("--out", required=True, help="directory for the exports and expected/")
    ap.add_argument("--first-seq", type=int, help="first segment of the window (default: first)")
    ap.add_argument("--segments", type=int, default=6, help="window length in segments")
    ap.add_argument("--only", help=f"comma-separated subset of: {','.join(NAMES)}")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    camera, segs = from_clip(args.clip, args.out) if args.clip else from_logbook(args.logbook)
    with open(os.path.join(args.out, "segments.json"), "w") as f:
        rows = [s.__dict__ | {"file": os.path.basename(s.file)} for s in segs]
        json.dump({"camera": camera, "segments": rows}, f, indent=1)
        f.write("\n")
    try:
        win = select(segs, args.first_seq, args.segments)
        names = build(camera, win, args.out, args.only.split(",") if args.only else None)
    except ValueError as e:
        raise SystemExit(f"make_exports: {e}") from e
    seqs = f"{win[0].seq}-{win[-1].seq}"
    print(f"{len(names)} exports of segments {seqs} -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()

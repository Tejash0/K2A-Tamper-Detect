"""Time the steps of one recorded segment and of one verification, on this computer.

Uses the camera's and the server's own functions. The larger pictures are scaled up from a
320x240 clip, so a real HD camera gives more detail to decode. Nothing is sent or stored.

Usage: uv run python scripts/bench.py [--runs N] [--video FILE]   (prints Markdown)
"""

import argparse
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from statistics import median

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from edge import segments  # noqa: E402
from k2a import phash, record  # noqa: E402
from k2a.video import iter_frames  # noqa: E402
from server import verify  # noqa: E402

VIDEO = "test_videos/Shoplifting/Shoplifting003_x264.mp4"
SIZES = ("320:240", "1280:720", "1920:1080")
SEGMENT_S = 10
BATCH = 60  # rows per batch, the edge's default: 10 minutes
T0 = 1_700_000_000_000
CAM = "0x" + record.camera_id("bench").hex()
DEP = record.Deployment.of(31337, "0x" + "11" * 20)


def timed(name: str, runs: int, work) -> None:
    """One table row: median, 95th percentile and processor time of work(), after a warm-up."""
    work()
    wall, cpu = [], []
    for _ in range(runs):
        w, c = time.perf_counter(), time.process_time()
        work()
        wall.append(time.perf_counter() - w)
        cpu.append(time.process_time() - c)
    p95 = sorted(wall)[min(runs - 1, round(0.95 * runs))]
    cells = (
        f"{1000 * x:.3g}" if x < 1 else f"{1000 * x:.0f}" for x in (median(wall), p95, median(cpu))
    )
    print(f"| {name} | " + " | ".join(cells) + f" | {runs} |", flush=True)


def cut(src: str, dst: str, start: int, seconds: int, size: str, crf: int) -> str:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-t", str(seconds), "-i", src,
         "-an", "-vf", f"scale={size}", "-r", "30", "-c:v", "libx264", "-preset", "veryfast",
         "-pix_fmt", "yuv420p", "-crf", str(crf), dst],
        check=True, timeout=300,
    )  # fmt: skip
    return dst


def candidate(seq: int, k2a: str) -> verify.Candidate:
    start = T0 + 10_000 * seq
    return verify.Candidate(CAM, seq, k2a, "chain", start, 10_000, "0x" + f"{seq:064x}", 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--video", default=VIDEO)
    args = ap.parse_args()
    print(f"{platform.machine()}, {os.cpu_count()} processor threads, Python"
          f" {platform.python_version()}\n")  # fmt: skip
    print("| Step | Median ms | 95 % within ms | Processor ms | Runs |\n|---|---|---|---|---|")
    rng = random.Random(1)
    with tempfile.TemporaryDirectory() as tmp:
        for size in SIZES:
            name = size.replace(":", "x")
            seg = cut(args.video, f"{tmp}/{name}.mp4", 10, SEGMENT_S, size, 23)
            timed(f"Camera: read 10 s, both hashes, {name}", args.runs,
                  lambda p=seg: segments.describe(p, 0.0, 10.0))  # fmt: skip
            timed(f"- of it: decoding and shrinking, {name}", args.runs,
                  lambda p=seg: [None for _ in iter_frames(p, phash.SIZE)])  # fmt: skip
            timed(f"- of it: SHA-256, {name}", args.runs, lambda p=seg: segments.sha256_file(p))

        key, cam = record.new_key(), record.camera_id("bench")
        public, d = record.public_bytes(key), segments.describe(seg, 0.0, 10.0)
        rows = [record.Row(i + 1, T0 + 10_000 * i, 10_000, 0, d.sha256, d.k2a)
                for i in range(BATCH)]  # fmt: skip
        root = record.merkle_root([record.leaf(cam, r) for r in rows])
        row_sig = record.sign_row(key, DEP, cam, rows[0])
        batch_sig = record.sign_batch(key, DEP, cam, 1, root)
        fast = 10 * args.runs
        timed("Camera: sign one row (ML-DSA-44)", fast,
              lambda: record.sign_row(key, DEP, cam, rows[0]))  # fmt: skip
        timed(f"Camera: Merkle root of {BATCH} rows", fast,
              lambda: record.merkle_root([record.leaf(cam, r) for r in rows]))  # fmt: skip
        assert record.verify_row(public, row_sig, DEP, cam, rows[0])
        assert record.verify_batch(public, batch_sig, DEP, cam, 1, root)
        timed("Server: check one row signature", fast,
              lambda: record.verify_row(public, row_sig, DEP, cam, rows[0]))  # fmt: skip

        # A compressed copy of 30 s, searched in archives of one camera. The other rows are
        # made up: unlike footage, or a still scene that looks the same all day.
        parts = [cut(args.video, f"{tmp}/s{k}.mp4", 10 + 10 * k, 10, "320:240", 18)
                 for k in range(3)]  # fmt: skip
        real = [segments.describe(p, 0.0, 10.0).k2a for p in parts]
        copy = cut(args.video, f"{tmp}/copy.mp4", 10, 30, "320:240", 28)
        timed("Server: read and hash a 30 s copy, 320x240", args.runs,
              lambda: verify.inspect(copy))  # fmt: skip
        info = verify.inspect(copy)
        for count, name in ((360, "1 hour"), (8640, "1 day")):
            other = ["0x" + rng.randbytes(64).hex() for _ in range(count - 3)]
            for kind, rest in (("changing", other), ("still", [real[0]] * (count - 3))):
                half = len(rest) // 2
                archive = [candidate(i + 1, h)
                           for i, h in enumerate(rest[:half] + real + rest[half:])]  # fmt: skip
                found = verify.match(info.pts, info.bits, archive).verdict
                label = f"Server: search it in {name} of footage, {kind} scene (`{found}`)"
                timed(label, args.runs, lambda a=archive: verify.match(info.pts, info.bits, a))


if __name__ == "__main__":
    main()

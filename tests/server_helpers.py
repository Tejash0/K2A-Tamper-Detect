"""Synthetic chain-index and backup data, and edge-like recordings, for verification tests."""

import csv
import random
import subprocess

from edge.segments import describe
from k2a import hash_v2, phash, record
from server import verify

DEP = record.Deployment.of(31337, "0x" + "11" * 20)
KEY = record.new_key()
PUB = record.public_bytes(KEY)


def cam_hex(name: str) -> str:
    return "0x" + record.camera_id(name).hex()


def rand_hex(rng: random.Random) -> str:
    return "0x" + rng.getrandbits(256).to_bytes(32, "big").hex()


def rand_k2a(rng: random.Random) -> str:
    return "0x" + rng.randbytes(phash.BYTES).hex()


def flip(h: str, bits: int, rng: random.Random) -> str:
    """The perceptual hash h with `bits` distinct random bits flipped."""
    v = int(h, 16)
    for b in rng.sample(range(8 * phash.BYTES), bits):
        v ^= 1 << b
    return "0x" + v.to_bytes(phash.BYTES, "big").hex()


FULL = 15  # what a differing bit counts when all of the copy's frames agree on it
MOST = verify.MATCH_BITS // FULL  # differing bits per 10 s that still match in such a copy


def off(ws: list[int], bits: int, at: int = 0) -> list[int]:
    """Bucket words with `bits` bits flipped, spread evenly over the buckets, from bit `at` on."""
    n = len(ws)
    return [w ^ sum(1 << (at + j) for j in range(-(-(bits - k) // n))) for k, w in enumerate(ws)]


def rows(n: int, start_ms: int, rng: random.Random, first_seq: int = 1) -> list[record.Row]:
    return [
        record.Row(first_seq + i, start_ms + i * 10_000, 10_000, 1, rand_hex(rng), rand_k2a(rng))
        for i in range(n)
    ]


def register(store, cam: str, pub: bytes = PUB, block: int = 1) -> None:
    store.apply(
        [
            {
                "kind": "camera",
                "camera_id": cam,
                "pq_key_hash": "0x" + record.pq_key_hash(pub).hex(),
                "submitter": "0x" + "22" * 20,
            }
        ],
        block,
        "0x" + f"{block:064x}",
    )


def root_of(cam: str, rs: list[record.Row]) -> bytes:
    cb = bytes.fromhex(cam[2:])
    return record.merkle_root([record.leaf(cb, r) for r in rs])


def seal(store, cam: str, batch_no: int, rs: list[record.Row], sig: bytes, block: int) -> None:
    """Index a BatchSealed event, sealed 30 s after its last row ended."""
    store.apply(
        [
            {
                "kind": "batch",
                "camera_id": cam,
                "batch_no": batch_no,
                "root": "0x" + root_of(cam, rs).hex(),
                "pq_sig_hash": "0x" + record.sig_hash(sig).hex(),
                "sw_version": "test",
                "sealed_at": rs[-1].end_ms // 1000 + 30,
                "block_number": block,
                "tx_hash": "0x" + "ee" * 32,
                "rows": rs,
            }
        ],
        block,
        "0x" + f"{block:064x}",
    )


def sign_batch(cam: str, batch_no: int, rs: list[record.Row], key=KEY) -> bytes:
    return record.sign_batch(key, DEP, bytes.fromhex(cam[2:]), batch_no, root_of(cam, rs))


def row_sigs(cam: str, rs: list[record.Row], key=KEY) -> list[bytes]:
    return [record.sign_row(key, DEP, bytes.fromhex(cam[2:]), r) for r in rs]


def row_json(r: record.Row) -> dict:
    return {
        "seq": r.seq,
        "start_ms": r.start_ms,
        "duration_ms": r.duration_ms,
        "event_flag": r.event_flag,
        "sha256": r.sha256,
        "k2a": r.k2a,
    }


ENC = ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-an"]


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True, timeout=300)


def record_like_edge(src: list[str], out, cam: str, base_s: float = 1_700_000_000.0):
    """Cut a source into 10 s segments as edge/capture.py does and describe each as the edge
    does (archive truth that never uses the matcher); returns (joined recording, rows)."""
    out.mkdir()
    ffmpeg(
        *src, "-map", "0:v:0", *ENC, "-crf", "23", "-force_key_frames",
        "expr:gte(t,n_forced*10)", "-f", "segment", "-segment_time", "10",
        "-segment_time_delta", "0.01", "-reset_timestamps", "1", "-segment_format", "mp4",
        "-segment_list", str(out / "list.csv"), "-segment_list_type", "csv",
        str(out / "seg_%03d.mp4"),
    )  # fmt: skip
    rows = []
    with open(out / "list.csv") as f:
        for i, (name, start, end) in enumerate(csv.reader(f)):
            # ffmpeg reports the first segment's start as 0; the edge derives it (start None)
            first = None if i == 0 else base_s + float(start)
            d = describe(str(out / name), first, base_s + float(end))
            rows.append(
                verify.Candidate(cam, i + 1, d.k2a, "chain", d.start_ms, d.duration_ms, d.sha256, 0)
            )
    (out / "concat.txt").write_text("".join(f"file 'seg_{i:03d}.mp4'\n" for i in range(len(rows))))
    rec = str(out / "rec.mp4")
    ffmpeg("-f", "concat", "-safe", "0", "-i", str(out / "concat.txt"), "-c", "copy", rec)
    return rec, rows


def synthetic(words: list[int], fps: int = 10, start_s: float = 0.0):
    """A frame track whose 1.25 s buckets (from start_s) reproduce `words` exactly."""
    n = round(len(words) * hash_v2.BUCKET_S * fps)
    pts = [start_s + i / fps for i in range(n)]
    return pts, [words[int(i / fps // hash_v2.BUCKET_S)] for i in range(n)]


def cand(cam: str, seq: int, words: list[int], start_ms: int, duration_ms: int = 10_000):
    """A candidate row for synthetic tests (8 bucket words, padded with zero words)."""
    w = (words + [0] * 8)[:8]
    sha = "0x" + f"{seq:064x}"
    return verify.Candidate(cam, seq, phash.digest(w), "chain", start_ms, duration_ms, sha, 0)


def assert_partition(d: verify.Decision, duration_s: float) -> None:
    """d.spans is one ordered partition of the upload [0, duration_s]: no hole, no overlap,
    every span non-empty and every row's span inside that row (a truncated upload's unresolved
    tail may run past duration_s)."""
    sp = d.spans
    if d.match is None:
        return  # no_match and ambiguous carry no spans
    assert sp and sp[0].upload_from_s == 0.0, sp[:1]
    for a, b in zip(sp, sp[1:], strict=False):
        assert a.upload_to_s == b.upload_from_s, (a, b)
    for s in sp:
        assert s.upload_from_s < s.upload_to_s, s
        if s.cand is not None and s.record_from_s is not None:
            assert 0 <= s.record_from_s < s.record_to_s <= s.cand.duration_ms / 1000, s
    assert sp[-1].upload_to_s >= duration_s - 0.002, (sp[-1], duration_s)
    for e in d.recording:
        assert e.upload_from_s <= e.upload_to_s, e


def kinds(d: verify.Decision) -> list[tuple[str, int | None]]:
    """(type, seq) of the spans, without unresolved slivers too short to compare (< 1 bucket)."""
    short = hash_v2.BUCKET_S
    return [
        (s.type, s.seq)
        for s in d.spans
        if not (s.type == "unresolved" and s.upload_to_s - s.upload_from_s < short)
    ]

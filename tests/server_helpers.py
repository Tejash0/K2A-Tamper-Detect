"""Synthetic chain-index and backup data for verification-server tests."""

import random

from k2a import record

DEP = record.Deployment.of(31337, "0x" + "11" * 20)
KEY = record.new_key()
PUB = record.public_bytes(KEY)


def cam_hex(name: str) -> str:
    return "0x" + record.camera_id(name).hex()


def rand_hex(rng: random.Random) -> str:
    return "0x" + rng.getrandbits(256).to_bytes(32, "big").hex()


def flip(h: str, bits: int, rng: random.Random) -> str:
    """h with `bits` distinct random bits flipped."""
    v = int(h, 16)
    for b in rng.sample(range(256), bits):
        v ^= 1 << b
    return "0x" + v.to_bytes(32, "big").hex()


def rows(n: int, start_ms: int, rng: random.Random, first_seq: int = 1) -> list[record.Row]:
    return [
        record.Row(first_seq + i, start_ms + i * 10_000, 10_000, 1, rand_hex(rng), rand_hex(rng))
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

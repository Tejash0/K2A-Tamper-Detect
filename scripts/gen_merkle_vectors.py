"""Write test/fixtures/merkle_vectors.json: the Python side of the leaf/Merkle contract.

Both test suites read it: tests/test_record.py checks it still matches k2a.record,
test/EvidenceLogV2.ts checks the contract computes the same leaves, roots and proofs.
Usage: uv run python scripts/gen_merkle_vectors.py
"""

import json
import os

from k2a.record import Row, camera_id, leaf, merkle_proof, merkle_root

OUT = os.path.join(os.path.dirname(__file__), "..", "test", "fixtures", "merkle_vectors.json")
SIZES = (1, 2, 3, 4, 5, 6, 7, 8, 13, 16)


def rows(n: int) -> list[Row]:
    return [
        Row(
            seq=i + 1,
            start_ms=1_765_500_000_000 + 10_000 * i,
            duration_ms=10_000,
            event_flag=i % 3,
            sha256="0x" + f"{i + 1:02x}" * 32,
            k2a="0x" + f"{255 - i:02x}" * 32 + f"{128 + i:02x}" * 32,
        )
        for i in range(n)
    ]


def vectors() -> dict:
    cam = camera_id("cam-test")
    out = {"cameraId": "0x" + cam.hex(), "batches": []}
    for n in SIZES:
        rs = rows(n)
        leaves = [leaf(cam, r) for r in rs]
        out["batches"].append(
            {
                "rows": [
                    {
                        "seq": r.seq,
                        "startMs": r.start_ms,
                        "durationMs": r.duration_ms,
                        "eventFlag": r.event_flag,
                        "sha256": r.sha256,
                        "k2a": [r.k2a[:66], "0x" + r.k2a[66:]],  # bytes32[2]
                    }
                    for r in rs
                ],
                "leaves": ["0x" + x.hex() for x in leaves],
                "root": "0x" + merkle_root(leaves).hex(),
                "proofs": [["0x" + p.hex() for p in merkle_proof(leaves, i)] for i in range(n)],
            }
        )
    return out


if __name__ == "__main__":
    with open(OUT, "w") as f:
        json.dump(vectors(), f, indent=1)
        f.write("\n")
    print(f"wrote {os.path.normpath(OUT)}")

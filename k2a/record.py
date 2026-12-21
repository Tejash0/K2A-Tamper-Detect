"""The evidence record format shared by the edge, EvidenceLogV2 and the verifier.

A Row describes one closed 10-second segment. Rows are batched; the contract
recomputes the batch's Merkle root from the rows it is given, so the Python
functions here must stay byte-identical to EvidenceLogV2.sol:

  leaf  = keccak256(abi.encode(cameraId, seq, startMs, durationMs, eventFlag, sha256, k2a))
  node  = keccak256(min(a, b) ++ max(a, b))       (commutative, as OpenZeppelin)
  an odd node at the end of a level is carried up unchanged.

test/fixtures/merkle_vectors.json pins this agreement for both test suites.

Signatures are ML-DSA-44 (FIPS 204). The context string names the message kind
and the deployment (chain id + contract address), so a signature made for one
deployment never verifies for another. They are verified off-chain; the chain
stores only keccak256 of the batch signature. Both also cover the brightness notes
(k2a/note.py), which are not in the leaf: a row signature its own, a batch signature all of
its rows', so the sealed signature hash commits to them without the contract knowing.
"""

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA44PrivateKey, MLDSA44PublicKey
from eth_abi import encode
from eth_hash.auto import keccak

ROW_TYPES = ("bytes32", "uint64", "uint64", "uint32", "uint8", "bytes32", "bytes32")
ROW_CONTEXT = b"K2A/row/v2/"  # v2: with the brightness note
BATCH_CONTEXT = b"K2A/batch/v2/"
ALERT_CONTEXT = b"K2A/alert/v1/"
MAX_ROWS = 512  # EvidenceLogV2.MAX_ROWS
ZERO32 = b"\x00" * 32
NOTE_BYTES = 128  # k2a.note.BYTES, without loading the video decoder
EVENT_NONE, EVENT_SEEN, EVENT_UNKNOWN = 0, 1, 2  # UNKNOWN: detector unavailable

_HEX32 = re.compile(r"0x[0-9a-f]{64}")


@dataclass(frozen=True)
class Row:
    seq: int
    start_ms: int
    duration_ms: int
    event_flag: int
    sha256: str  # 0x + 64 lowercase hex
    k2a: str  # 0x + 64 lowercase hex

    def __post_init__(self):
        if not 1 <= self.seq < 2**64:
            raise ValueError(f"seq out of range: {self.seq}")
        if not 0 <= self.start_ms < 2**64:
            raise ValueError(f"start_ms out of range: {self.start_ms}")
        if not 0 < self.duration_ms < 2**32:
            raise ValueError(f"duration_ms out of range: {self.duration_ms}")
        if self.end_ms >= 2**64:
            raise ValueError("start_ms + duration_ms overflows uint64")
        if self.event_flag not in (EVENT_NONE, EVENT_SEEN, EVENT_UNKNOWN):
            raise ValueError(f"event_flag must be 0, 1 or 2: {self.event_flag}")
        for name in ("sha256", "k2a"):
            if not _HEX32.fullmatch(getattr(self, name)):
                raise ValueError(f"{name} must be 0x + 64 lowercase hex digits")
        if self.sha256 == "0x" + "0" * 64:
            raise ValueError("sha256 of a real segment cannot be zero")

    @property
    def end_ms(self) -> int:
        return self.start_ms + self.duration_ms

    def abi_tuple(self) -> tuple:
        """The Row struct as web3 passes it: (seq, startMs, durationMs, eventFlag, sha256, k2a)."""
        return (
            self.seq,
            self.start_ms,
            self.duration_ms,
            self.event_flag,
            bytes.fromhex(self.sha256[2:]),
            bytes.fromhex(self.k2a[2:]),
        )


@dataclass(frozen=True)
class Deployment:
    """Which EvidenceLogV2 a signature is for."""

    chain_id: int
    address: bytes  # 20-byte contract address

    def __post_init__(self):
        if len(self.address) != 20:
            raise ValueError("contract address must be 20 bytes")

    @classmethod
    def of(cls, chain_id: int, address: str) -> "Deployment":
        return cls(chain_id, bytes.fromhex(address.removeprefix("0x")))

    def context(self, kind: bytes) -> bytes:
        return kind + self.chain_id.to_bytes(8, "big") + self.address


def camera_id(name: str) -> bytes:
    """bytes32 camera identifier derived from a human-readable name."""
    return keccak(name.encode())


def leaf(cam: bytes, row: Row) -> bytes:
    if len(cam) != 32 or cam == ZERO32:
        raise ValueError("camera id must be a non-zero bytes32")
    return keccak(encode(ROW_TYPES, (cam, *row.abi_tuple())))


def _node(a: bytes, b: bytes) -> bytes:
    return keccak(a + b) if a < b else keccak(b + a)


def _levels(leaves: list[bytes]) -> list[list[bytes]]:
    if not 1 <= len(leaves) <= MAX_ROWS:
        raise ValueError(f"a batch holds 1 to {MAX_ROWS} rows, got {len(leaves)}")
    levels = [list(leaves)]
    while len(levels[-1]) > 1:
        cur = levels[-1]
        nxt = [_node(cur[i], cur[i + 1]) for i in range(0, len(cur) - 1, 2)]
        if len(cur) % 2:
            nxt.append(cur[-1])
        levels.append(nxt)
    return levels


def merkle_root(leaves: list[bytes]) -> bytes:
    return _levels(leaves)[-1][0]


def merkle_proof(leaves: list[bytes], index: int) -> list[bytes]:
    """Sibling hashes from leaf to root; levels where the node was carried up add nothing."""
    if not 0 <= index < len(leaves):
        raise IndexError(index)
    proof = []
    for level in _levels(leaves)[:-1]:
        sibling = index ^ 1
        if sibling < len(level):
            proof.append(level[sibling])
        index //= 2
    return proof


def verify_segment(cam: bytes, row: Row, proof: list[bytes], root: bytes) -> bool:
    """Was this row sealed under root? Mirrors EvidenceLogV2.verifySegment.

    Takes a Row, never a raw hash, so an internal node can't pass as a leaf.
    """
    if root == ZERO32 or any(len(p) != 32 for p in proof):
        return False
    node = leaf(cam, row)
    for p in proof:
        node = _node(node, p)
    return node == root


# --- ML-DSA-44 keys and signatures ---------------------------------------------


def new_key() -> MLDSA44PrivateKey:
    return MLDSA44PrivateKey.generate()


def save_key(key: MLDSA44PrivateKey, path: str) -> None:
    """Write the 32-byte seed with owner-only permissions, never over an existing key."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(key.private_bytes_raw())


def load_key(path: str) -> MLDSA44PrivateKey:
    with open(path, "rb") as f:
        return MLDSA44PrivateKey.from_seed_bytes(f.read())


def public_bytes(key: MLDSA44PrivateKey) -> bytes:
    return key.public_key().public_bytes_raw()


def pq_key_hash(public: bytes) -> bytes:
    """What the contract stores for a camera: keccak256 of its raw ML-DSA public key."""
    return keccak(public)


def notes_hash(notes: Sequence[bytes]) -> bytes:
    """keccak256 of the notes in row order (all of one length, so the split is unambiguous)."""
    if any(len(n) != NOTE_BYTES for n in notes):
        raise ValueError(f"a brightness note is {NOTE_BYTES} bytes")
    return keccak(b"".join(notes))


def row_message(cam: bytes, row: Row, note: bytes) -> bytes:
    return leaf(cam, row) + notes_hash([note])


def batch_message(cam: bytes, batch_no: int, root: bytes, notes: Sequence[bytes]) -> bytes:
    if batch_no < 1:
        raise ValueError("batch numbers start at 1")
    types = ("bytes32", "uint64", "bytes32", "bytes32")
    return encode(types, (cam, batch_no, root, notes_hash(notes)))


def alert_message(cam: bytes, t_ms: int, kind: str) -> bytes:
    return encode(("bytes32", "uint64", "string"), (cam, t_ms, kind))


def sign_row(key: MLDSA44PrivateKey, dep: Deployment, cam: bytes, row: Row, note: bytes) -> bytes:
    return key.sign(row_message(cam, row, note), dep.context(ROW_CONTEXT))


def sign_batch(
    key: MLDSA44PrivateKey,
    dep: Deployment,
    cam: bytes,
    batch_no: int,
    root: bytes,
    notes: Sequence[bytes],
) -> bytes:
    return key.sign(batch_message(cam, batch_no, root, notes), dep.context(BATCH_CONTEXT))


def sign_alert(key: MLDSA44PrivateKey, dep: Deployment, cam: bytes, t_ms: int, kind: str) -> bytes:
    return key.sign(alert_message(cam, t_ms, kind), dep.context(ALERT_CONTEXT))


def _verify(public: bytes, sig: bytes, msg: bytes, context: bytes) -> bool:
    try:
        MLDSA44PublicKey.from_public_bytes(public).verify(sig, msg, context)
    except (InvalidSignature, ValueError):
        return False
    return True


def verify_row(
    public: bytes, sig: bytes, dep: Deployment, cam: bytes, row: Row, note: bytes
) -> bool:
    if len(note) != NOTE_BYTES:
        return False
    return _verify(public, sig, row_message(cam, row, note), dep.context(ROW_CONTEXT))


def verify_batch(
    public: bytes,
    sig: bytes,
    dep: Deployment,
    cam: bytes,
    batch_no: int,
    root: bytes,
    notes: Sequence[bytes],
) -> bool:
    if any(len(n) != NOTE_BYTES for n in notes):
        return False
    msg = batch_message(cam, batch_no, root, notes)
    return _verify(public, sig, msg, dep.context(BATCH_CONTEXT))


def verify_alert(
    public: bytes, sig: bytes, dep: Deployment, cam: bytes, t_ms: int, kind: str
) -> bool:
    return _verify(public, sig, alert_message(cam, t_ms, kind), dep.context(ALERT_CONTEXT))


def sig_hash(sig: bytes) -> bytes:
    """pqSigHash as stored on-chain."""
    return keccak(sig)

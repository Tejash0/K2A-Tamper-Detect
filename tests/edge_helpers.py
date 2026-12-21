"""Shared fixtures for edge tests: a logbook factory and an in-memory chain."""

from edge.chain import Rejected, Signed
from edge.logbook import Logbook
from k2a import record

CAM = record.camera_id("cam-test")
DEP = record.Deployment.of(31337, "0x" + "11" * 20)
KEY = record.new_key()


def logbook(tmp_path, seal_rows=3, mirror=True, dep=DEP, cam=CAM):
    return Logbook(
        str(tmp_path / "lb.sqlite3"),
        cam,
        KEY,
        dep,
        seal_rows,
        str(tmp_path / "mirror.jsonl") if mirror else None,
    )


def note(h: str) -> bytes:
    """A made-up brightness note for a row whose hash is h (64 hex digits)."""
    return bytes.fromhex(h) * 4


def add(lb, start_ms, n=1, dur=10_000):
    rows = []
    for i in range(n):
        h = f"{(start_ms // 1000 + i) % 255 + 1:02x}" * 32
        rows.append(
            lb.append_segment(start_ms + i * dur, dur, 0, "0x" + h, "0x" + h, note(h), f"f{i}")
        )
    return rows


class FakeChain:
    """Applies the same ordering rules as EvidenceLogV2, in memory."""

    def __init__(self):
        self.roots: dict[int, bytes] = {}
        self.last_end = 0
        self.fail_sends = 0  # next N sends raise a network error
        self.stuck = False  # while True nothing is mined (wait() returns None)
        self.sends: list[tuple] = []
        self._pending = None
        self.next_nonce = 1
        self.receipt_timeout_s = 0.05

    def camera(self, cam):
        return {"lastEndMs": self.last_end}

    def batch_root(self, cam, n):
        return self.roots.get(n)

    def prepare_seal(self, cam, n, rows, sig_hash, sw, prev=None):
        return self._prepare(("seal", n, rows, prev))

    def prepare_gap(self, cam, to_ms, reason, prev=None):
        return self._prepare(("gap", to_ms, reason, prev))

    def _prepare(self, op):
        kind = op[0]
        if kind == "seal":
            _, n, rows, _ = op
            if n != len(self.roots) + 1 or (self.roots and rows[0].start_ms != self.last_end):
                raise Rejected("revert")
        elif op[1] <= self.last_end:
            raise Rejected("revert")
        nonce = op[3]["nonce"] if op[3] else self.next_nonce
        return Signed(op, f"0x{nonce:064x}", nonce, {"maxFeePerGas": 10 * (len(self.sends) + 1)})

    def broadcast(self, signed):
        if self.fail_sends:
            self.fail_sends -= 1
            raise ConnectionError("rpc down")
        self.sends.append(signed.raw)
        self._pending = signed.raw

    def wait(self, tx, timeout_s=None):
        if self.stuck:
            return None
        op, self._pending = self._pending, None
        if op is None:
            return None
        self.next_nonce += 1
        if op[0] == "seal":
            _, n, rows, _ = op
            self.roots[n] = record.merkle_root([record.leaf(CAM, r) for r in rows])
            self.last_end = rows[-1].end_ms
        else:
            self.last_end = op[1]
        return True

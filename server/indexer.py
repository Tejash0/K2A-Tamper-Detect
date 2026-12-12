"""The server's only background loop: mirror EvidenceLogV2's events into the store.

Each chunk of logs and the cursor that follows it are written in one
transaction, so a crash re-reads at most one chunk and never half of one. The
cursor keeps its block hash: if the chain under it changed (a reorg deeper than
`confirmations`, or a restarted dev chain at the same address), the chain index
is rebuilt from scratch. Backups are kept; they are verified on their own.
"""

import logging
import threading
from collections.abc import Callable

from k2a import record
from k2a.contract import contract

from .store import Store

log = logging.getLogger("k2a.indexer")
CHUNK_BLOCKS = 2000
MAX_BACKOFF_S = 60.0
EVENTS = ("CameraRegistered", "CameraActiveSet", "BatchSealed", "GapDeclared")


def _hex(b) -> str:
    return "0x" + bytes(b).hex()


class Indexer:
    def __init__(
        self,
        store: Store,
        w3,
        address: str,
        chain_id: int,
        confirmations: int,
        start_block: int,
        publish: Callable[[dict], None],
    ):
        self.store, self.w3, self.chain_id = store, w3, chain_id
        self.confirmations, self.start_block, self.publish = confirmations, start_block, publish
        self.c = contract(w3, address)
        self._events = {}
        for name in EVENTS:
            ev = self.c.events[name]()
            self._events[bytes.fromhex(ev.topic.removeprefix("0x"))] = ev
        self.error: str | None = None  # last sync failure, for /api/health

    def head(self) -> int:
        return self.w3.eth.block_number

    def sync_once(self, stop: threading.Event | None = None) -> int:
        """Index every confirmed block past the cursor; returns how many blocks were read."""
        if self.w3.eth.chain_id != self.chain_id:
            raise RuntimeError(
                f"RPC serves chain {self.w3.eth.chain_id}, configured {self.chain_id}"
            )
        latest = self.head()
        cur = self.store.cursor()
        if cur is not None and (
            cur.block > latest or _hex(self.w3.eth.get_block(cur.block)["hash"]) != cur.block_hash
        ):
            log.warning("chain changed under block %d; rebuilding the index", cur.block)
            self.store.reset_index()
            cur = None
        start = frm = cur.block + 1 if cur else self.start_block
        head = latest - self.confirmations
        while frm <= head and not (stop is not None and stop.is_set()):
            to = min(frm + CHUNK_BLOCKS - 1, head)
            logs = self.w3.eth.get_logs(
                {"address": self.c.address, "fromBlock": frm, "toBlock": to}
            )
            events = self._decode(logs)
            self.store.apply(events, to, _hex(self.w3.eth.get_block(to)["hash"]))
            for e in events:
                if e["kind"] == "batch":
                    self.publish(
                        {
                            "type": "batch",
                            "camera_id": e["camera_id"],
                            "batch_no": e["batch_no"],
                            "root": e["root"],
                            "row_count": len(e["rows"]),
                            "sealed_at": e["sealed_at"],
                        }
                    )
            frm = to + 1
        return frm - start

    def _decode(self, logs) -> list[dict]:
        out, times = [], {}
        for lg in logs:
            ev = self._events.get(bytes(lg["topics"][0])) if lg["topics"] else None
            if ev is None:
                continue
            a = ev.process_log(lg)["args"]
            cam = _hex(a["cameraId"])
            name = ev.event_name
            if name == "CameraRegistered":
                out.append(
                    {
                        "kind": "camera",
                        "camera_id": cam,
                        "pq_key_hash": _hex(a["pqKeyHash"]),
                        "submitter": a["submitter"],
                    }
                )
            elif name == "CameraActiveSet":
                out.append({"kind": "active", "camera_id": cam, "active": a["active"]})
            elif name == "BatchSealed":
                bn = lg["blockNumber"]
                if bn not in times:
                    times[bn] = self.w3.eth.get_block(bn)["timestamp"]
                rows = [
                    record.Row(
                        r["seq"],
                        r["startMs"],
                        r["durationMs"],
                        r["eventFlag"],
                        _hex(r["sha256"]),
                        _hex(r["k2a"]),
                    )
                    for r in a["rows"]
                ]
                out.append(
                    {
                        "kind": "batch",
                        "camera_id": cam,
                        "batch_no": a["batchNo"],
                        "root": _hex(a["root"]),
                        "pq_sig_hash": _hex(a["pqSigHash"]),
                        "sw_version": bytes(a["swVersion"])
                        .rstrip(b"\0")
                        .decode("ascii", "replace"),
                        "sealed_at": times[bn],
                        "block_number": bn,
                        "tx_hash": _hex(lg["transactionHash"]),
                        "rows": rows,
                    }
                )
            else:
                out.append(
                    {
                        "kind": "gap",
                        "camera_id": cam,
                        "after_seq": a["afterSeq"],
                        "from_ms": a["fromMs"],
                        "to_ms": a["toMs"],
                        "reason": a["reason"],
                        "block_number": lg["blockNumber"],
                        "tx_hash": _hex(lg["transactionHash"]),
                    }
                )
        return out

    def run(self, stop: threading.Event, poll_s: float) -> None:
        """sync_once until stop; RPC failures back off (capped) and never end the loop."""
        failures = 0
        while not stop.is_set():
            try:
                self.sync_once(stop)
                failures, self.error = 0, None
            except Exception as e:  # RPC down, timeout, bad response: retry later
                failures = min(failures + 1, 16)  # 2**16 * poll_s is already past the cap
                self.error = f"{type(e).__name__}: {e}"
                log.warning("index sync failed (%s); retrying", self.error)
            stop.wait(min(poll_s * 2**failures, MAX_BACKOFF_S) if failures else poll_s)

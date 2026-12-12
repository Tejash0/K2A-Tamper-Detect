"""The one sender: works through the logbook's chain operations strictly in order.

State per operation: pending -> sent -> confirmed. "Confirmed" is decided by
reading the chain (the batch's stored root, or the camera's lastEndMs for a
gap), never by a receipt alone, so a lost receipt, a restart mid-send, or a
duplicate send can never record a batch twice or mark one sealed that is not.
Network failures back off exponentially up to a cap; nothing is ever dropped.
"""

import logging
import threading
import time

from k2a import record

from .chain import ChainClient, Rejected
from .logbook import ChainOp, Logbook

log = logging.getLogger("k2a.outbox")
RECEIPT_SLICE_S = 2.0  # receipt waits are sliced so a shutdown is noticed within this


class Conflict(RuntimeError):
    """The chain holds a different root for this batch number: the logbook and chain diverged."""


class Outbox:
    def __init__(
        self,
        logbook: Logbook,
        chain: ChainClient,
        cam: bytes,
        sw_version: bytes,
        wake: threading.Event,
        max_backoff_s: float = 60.0,
    ):
        self.logbook, self.chain, self.cam, self.sw_version = logbook, chain, cam, sw_version
        self.wake, self.max_backoff_s = wake, max_backoff_s
        self._deadline: float | None = None  # set once shutdown starts
        self._stop = threading.Event()  # replaced by run()'s stop
        self._drain_s = 30.0

    def run(self, stop: threading.Event, drain_s: float = 30.0) -> None:
        """Send until stop is set; then keep draining for at most drain_s seconds.

        Whoever sets stop must also set wake, so an idle outbox notices at once.
        """
        self._stop, self._drain_s = stop, drain_s
        backoff = 1.0
        deadline = None
        while True:
            if stop.is_set() and deadline is None:
                deadline = self._deadline or time.monotonic() + drain_s
                self._deadline = deadline
            if deadline is not None and time.monotonic() >= deadline:
                return
            op = self.logbook.next_op()
            if op is None:
                if deadline is not None:
                    return
                self.wake.wait(30)  # woken on every new op; the timeout only bounds the wait
                self.wake.clear()
                continue
            try:
                self.step(op)
                backoff = 1.0
            except Conflict:
                log.critical("chain and logbook disagree on batch %s; stopping sends", op.batch_no)
                raise
            except Exception as e:  # network down, RPC error, revert: retry later, never drop
                log.warning(
                    "op %s (%s) not done: %s; retry in %.0fs", op.op_no, op.kind, e, backoff
                )
                if deadline is None:
                    stop.wait(backoff)  # returns early when shutdown starts
                else:  # draining: stop is already set, so wait plainly, within the deadline
                    time.sleep(max(0.0, min(backoff, deadline - time.monotonic())))
                backoff = min(backoff * 2, self.max_backoff_s)

    def step(self, op: ChainOp) -> None:
        """Advance one operation by at most one send."""
        if self._applied(op):
            self.logbook.mark(op.op_no, "confirmed")
            return
        prev = None
        if op.state == "sent" and op.tx_nonce is not None:
            prev = {"nonce": op.tx_nonce, "tx_hash": op.tx_hash, **(op.tx_fees or {})}
        try:
            signed = self._prepare(op, prev)
        except Rejected:
            if self._applied(op):  # an earlier send landed after all
                self.logbook.mark(op.op_no, "confirmed")
                return
            raise
        # Persist nonce and fees before broadcasting: a crash right after the broadcast
        # still leaves enough to replace the transaction instead of queueing behind it.
        self.logbook.mark(op.op_no, "sent", signed.tx_hash, signed.nonce, signed.fees)
        self.chain.broadcast(signed)
        tx = signed.tx_hash
        ok = self._await_receipt(tx)
        if ok is None:
            raise TimeoutError(f"tx {tx} not mined yet; will replace with a higher fee")
        if self._applied(op):
            self.logbook.mark(op.op_no, "confirmed")
        elif ok is False:
            raise Rejected(f"tx {tx} reverted")

    def _await_receipt(self, tx: str) -> bool | None:
        """Wait for the receipt in short slices, so shutdown starting mid-wait is noticed
        and the drain deadline bounds the wait."""
        limit = time.monotonic() + self.chain.receipt_timeout_s
        while True:
            if self._stop.is_set() and self._deadline is None:
                self._deadline = time.monotonic() + self._drain_s
            end = limit if self._deadline is None else min(limit, self._deadline)
            ok = self.chain.wait(tx, max(0.0, min(RECEIPT_SLICE_S, end - time.monotonic())))
            if ok is not None or time.monotonic() >= end:
                return ok

    def _prepare(self, op: ChainOp, prev: dict | None):
        if op.kind == "batch":
            return self.chain.prepare_seal(
                self.cam, op.batch_no, op.rows, record.sig_hash(op.batch_sig), self.sw_version, prev
            )
        return self.chain.prepare_gap(self.cam, op.gap_to_ms, op.gap_reason, prev)

    def _applied(self, op: ChainOp) -> bool:
        if op.kind == "gap":
            return self.chain.camera(self.cam)["lastEndMs"] >= op.gap_to_ms
        root = self.chain.batch_root(self.cam, op.batch_no)
        if root is not None and root != op.root:
            raise Conflict(f"batch {op.batch_no}: chain {root.hex()} != logbook {op.root.hex()}")
        return root is not None

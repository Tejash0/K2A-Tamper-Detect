"""The edge's web3 client: the only code on the device that sends transactions.

A stuck transaction is replaced, not queued behind: the outbox passes back the
nonce and fees of its last send (persisted in the logbook, so this survives a
restart) and the replacement reuses that nonce with higher fees. If the chain
has already consumed that nonce, the old transaction was mined, so a fresh
send is used instead and the outbox's chain check decides what happened.
"""

from dataclasses import dataclass

from web3 import Web3
from web3.exceptions import ContractLogicError, TimeExhausted, TransactionNotFound

from k2a.contract import contract

FEE_BUMP = 1.25  # a replacement must outbid the stuck transaction (geth needs >= 10%)
MAX_FEE_WEI = 1_000 * 10**9  # never pay more than 1000 gwei per gas, whatever happens
FEE_KEYS = ("maxFeePerGas", "maxPriorityFeePerGas", "gasPrice")


class Rejected(RuntimeError):
    """The contract refused the operation (estimation or execution reverted)."""


class ChainClient:
    def __init__(
        self,
        rpc_url: str,
        address: str,
        private_key: str,
        receipt_timeout_s=60,
        max_fee_wei: int = MAX_FEE_WEI,
    ):
        self.w3 = Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": 15}))
        self.c = contract(self.w3, address)
        self.account = self.w3.eth.account.from_key(private_key)
        self.receipt_timeout_s = receipt_timeout_s
        self.max_fee_wei = max_fee_wei

    def camera(self, cam: bytes) -> dict:
        pq, submitter, active, last_batch, last_seq, last_end = self.c.functions.cameras(cam).call()
        return {
            "pqKeyHash": pq,
            "submitter": submitter,
            "active": active,
            "lastBatchNo": last_batch,
            "lastSeq": last_seq,
            "lastEndMs": last_end,
        }

    def batch_root(self, cam: bytes, batch_no: int) -> bytes | None:
        root = self.c.functions.getBatch(cam, batch_no).call()[0]
        return None if root == b"\x00" * 32 else bytes(root)

    def prepare_seal(
        self, cam, batch_no, rows, pq_sig_hash: bytes, sw_version: bytes, prev: dict | None = None
    ) -> "Signed":
        fn = self.c.functions.sealBatch(
            cam, batch_no, [r.abi_tuple() for r in rows], pq_sig_hash, sw_version
        )
        return self._sign(fn, prev)

    def prepare_gap(self, cam, to_ms: int, reason: int, prev: dict | None = None) -> "Signed":
        return self._sign(self.c.functions.declareGap(cam, to_ms, reason), prev)

    def broadcast(self, signed: "Signed") -> None:
        self.w3.eth.send_raw_transaction(signed.raw)

    def wait(self, tx_hash: str, timeout_s: float | None = None) -> bool | None:
        """True = mined and succeeded, False = mined and reverted, None = not mined in time."""
        try:
            receipt = self.w3.eth.wait_for_transaction_receipt(
                tx_hash, timeout=self.receipt_timeout_s if timeout_s is None else timeout_s
            )
        except TimeExhausted:
            return None
        return receipt["status"] == 1

    def _sign(self, fn, prev: dict | None) -> "Signed":
        """Build and sign fn without sending it, so the caller can persist nonce and fees first.

        With prev (nonce + fees of a stuck send) the result replaces that transaction.
        """
        me = self.account.address
        if prev is not None and prev["nonce"] < self.w3.eth.get_transaction_count(me, "latest"):
            prev = None  # that nonce is already mined: the old tx landed (or reverted)
        nonce = prev["nonce"] if prev else self.w3.eth.get_transaction_count(me, "pending")
        try:
            tx = fn.build_transaction(
                {"from": me, "chainId": self.w3.eth.chain_id, "nonce": nonce}
            )  # estimates gas; a revert surfaces here
        except ContractLogicError as e:
            raise Rejected(str(e)) from e
        # Outbid only a transaction that is really waiting in the mempool; if the last
        # broadcast never arrived, reusing its fees is enough. Fees never exceed the cap.
        bump = prev is not None and self._pending(prev.get("tx_hash"))
        for k in FEE_KEYS:
            if k in tx:
                floor = 0 if prev is None else prev.get(k, 0)
                if bump:
                    floor = int(floor * FEE_BUMP) + 1
                tx[k] = min(max(tx[k], floor), self.max_fee_wei)
        if "maxFeePerGas" in tx:
            tx["maxPriorityFeePerGas"] = min(tx["maxPriorityFeePerGas"], tx["maxFeePerGas"])
        signed = self.account.sign_transaction(tx)
        fees = {k: tx[k] for k in FEE_KEYS if k in tx}
        return Signed(signed.raw_transaction, "0x" + bytes(signed.hash).hex(), tx["nonce"], fees)

    def _pending(self, tx_hash: str | None) -> bool:
        """Is this transaction known to the node and not yet mined?"""
        if not tx_hash:
            return False
        try:
            return self.w3.eth.get_transaction(tx_hash)["blockNumber"] is None
        except TransactionNotFound:
            return False


@dataclass(frozen=True)
class Signed:
    """A signed, not yet broadcast transaction."""

    raw: bytes
    tx_hash: str
    nonce: int
    fees: dict

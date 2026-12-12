"""Register an edge camera on EvidenceLogV2 (admin only).

Reads the camera's ML-DSA key hash from the edge itself
(uv run python -m edge.main --config edge.toml --show-registration) or takes it directly.

Usage:
  K2A_ADMIN_KEY=0x... uv run python scripts/register_camera.py \\
      --rpc http://127.0.0.1:8545 --contract 0x... --camera cam-01 \\
      --pq-key-hash 0x... --submitter 0x...
"""

import argparse
import os

from web3 import Web3

from k2a import record
from k2a.contract import contract


def register(
    w3: Web3, address: str, admin_key: str, camera: str, pq_key_hash: bytes, submitter: str
) -> str:
    c = contract(w3, address)
    admin = w3.eth.account.from_key(admin_key)
    tx = c.functions.registerCamera(
        record.camera_id(camera), pq_key_hash, w3.to_checksum_address(submitter)
    ).build_transaction(
        {
            "from": admin.address,
            "chainId": w3.eth.chain_id,
            "nonce": w3.eth.get_transaction_count(admin.address, "pending"),
        }
    )
    h = w3.eth.send_raw_transaction(admin.sign_transaction(tx).raw_transaction)
    receipt = w3.eth.wait_for_transaction_receipt(h, timeout=120)
    if receipt["status"] != 1:
        raise SystemExit(f"registerCamera reverted in {h.hex()}")
    return h.hex()


def main() -> None:
    ap = argparse.ArgumentParser(description="Register an edge camera on EvidenceLogV2")
    ap.add_argument("--rpc", required=True)
    ap.add_argument("--contract", required=True)
    ap.add_argument("--camera", required=True, help="camera name, as in edge.toml")
    ap.add_argument("--pq-key-hash", required=True)
    ap.add_argument("--submitter", required=True, help="address the edge sends from")
    ap.add_argument("--admin-key-env", default="K2A_ADMIN_KEY")
    a = ap.parse_args()
    key = os.environ.get(a.admin_key_env)
    if not key:
        raise SystemExit(f"set {a.admin_key_env} to the contract admin's private key")
    w3 = Web3(Web3.HTTPProvider(a.rpc))
    pq = bytes.fromhex(a.pq_key_hash.removeprefix("0x"))
    print(register(w3, a.contract, key, a.camera, pq, a.submitter))


if __name__ == "__main__":
    main()

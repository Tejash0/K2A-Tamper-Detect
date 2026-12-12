"""A throwaway Hardhat node with EvidenceLogV2 deployed, for chain-marked tests."""

import json
import os
import shutil
import socket
import subprocess
import time

from web3 import Web3

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT = os.path.join(ROOT, "artifacts", "contracts", "EvidenceLogV2.sol", "EvidenceLogV2.json")
# Hardhat's built-in development accounts #0 and #1: public keys, local chains only.
ADMIN_KEY = "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80"
EDGE_KEY = "0x59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def node_command(port: int) -> list[str]:
    """npx under Node 22 (the repo's hard requirement), via nvm when present."""
    nvm = os.path.expanduser("~/.nvm/nvm.sh")
    inner = f"npx hardhat node --hostname 127.0.0.1 --port {port}"
    if os.path.exists(nvm):
        return ["bash", "-c", f"source {nvm} >/dev/null && nvm use 22 >/dev/null && exec {inner}"]
    return inner.split()


def available() -> bool:
    return shutil.which("npx") is not None and os.path.exists(ARTIFACT)


class Node:
    def __enter__(self):
        self.port = _free_port()
        self.proc = subprocess.Popen(
            node_command(self.port),
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self.url = f"http://127.0.0.1:{self.port}"
        self.w3 = Web3(Web3.HTTPProvider(self.url))
        deadline = time.monotonic() + 60
        while not self.w3.is_connected():
            if self.proc.poll() is not None or time.monotonic() > deadline:
                self.__exit__()
                raise RuntimeError("hardhat node did not start")
            time.sleep(0.5)
        return self

    def deploy(self) -> str:
        with open(ARTIFACT) as f:
            art = json.load(f)
        admin = self.w3.eth.account.from_key(ADMIN_KEY)
        tx = self.w3.eth.contract(abi=art["abi"], bytecode=art["bytecode"]).constructor()
        tx = tx.build_transaction(
            {
                "from": admin.address,
                "chainId": self.w3.eth.chain_id,
                "nonce": self.w3.eth.get_transaction_count(admin.address),
            }
        )
        h = self.w3.eth.send_raw_transaction(admin.sign_transaction(tx).raw_transaction)
        return self.w3.eth.wait_for_transaction_receipt(h, timeout=60)["contractAddress"]

    def __exit__(self, *_):
        os.killpg(self.proc.pid, 15)  # npx spawns children; stop the whole group
        try:
            self.proc.wait(15)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, 9)

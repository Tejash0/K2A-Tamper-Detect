"""EvidenceLogV2's ABI and a web3 contract handle, shared by the edge and the server."""

import json
import os

ABI_PATH = os.path.join(os.path.dirname(__file__), "EvidenceLogV2.abi.json")

with open(ABI_PATH) as _f:
    ABI = json.load(_f)


def contract(w3, address: str):
    return w3.eth.contract(address=w3.to_checksum_address(address), abi=ABI)

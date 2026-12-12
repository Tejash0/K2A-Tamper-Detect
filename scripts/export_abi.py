"""Copy EvidenceLogV2's ABI from the Hardhat build into k2a/, so Python needs no Node.

Run after `npx hardhat compile`: uv run python scripts/export_abi.py
tests/test_contract_abi.py fails if the copy and the build ever disagree.
"""

import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ARTIFACT = os.path.join(ROOT, "artifacts", "contracts", "EvidenceLogV2.sol", "EvidenceLogV2.json")
OUT = os.path.join(ROOT, "k2a", "EvidenceLogV2.abi.json")


def artifact_abi() -> list:
    with open(ARTIFACT) as f:
        return json.load(f)["abi"]


if __name__ == "__main__":
    with open(OUT, "w") as f:
        json.dump(artifact_abi(), f, indent=1)
        f.write("\n")
    print(f"wrote {os.path.normpath(OUT)}")

import json
import os

import export_abi
import pytest

from k2a.contract import ABI


@pytest.mark.skipif(not os.path.exists(export_abi.ARTIFACT), reason="run npx hardhat compile")
def test_exported_abi_matches_build():
    assert ABI == export_abi.artifact_abi(), "re-run scripts/export_abi.py"


def test_abi_has_the_functions_python_calls():
    names = {e["name"] for e in ABI if e["type"] in ("function", "event")}
    assert {
        "sealBatch",
        "declareGap",
        "getBatch",
        "cameras",
        "registerCamera",
        "BatchSealed",
        "GapDeclared",
        "CameraRegistered",
    } <= names
    json.dumps(ABI)

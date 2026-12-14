"""The pre-registration gate of experiments/harness.py (check_registration), in a toy git repo."""

import hashlib
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "experiments"))
import harness  # noqa: E402

GIT = ["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
       "-c", "core.hooksPath=/dev/null"]  # fmt: skip


def git(repo, *args: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(repo), *GIT, *args], capture_output=True, text=True, check=True,
        timeout=30,
    )  # fmt: skip
    return out.stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    git(tmp_path, "init", "-q")
    (tmp_path / "README").write_text("toy\n")
    git(tmp_path, "add", "README")
    git(tmp_path, "commit", "-q", "-m", "first")
    monkeypatch.setattr(harness, "ROOT", str(tmp_path))
    held_out = tmp_path / "heldout.csv"
    held_out.write_text("category,filename,reason,sha256\nA,a.mp4,dark,00\n")
    dev = tmp_path / "dev.csv"
    dev.write_text("category,filename\nA,a.mp4\n")
    return tmp_path, str(held_out), str(dev)


def test_a_held_out_manifest_needs_a_registration(repo):
    _, held_out, dev = repo
    with pytest.raises(SystemExit, match="held-out manifest: --registration is required"):
        harness.check_registration(held_out, None)
    assert harness.check_registration(dev, None) is None


def test_the_registration_must_be_committed_and_unmodified(repo, tmp_path_factory):
    root, held_out, _ = repo
    reg = root / "reg.json"
    reg.write_text('{"v3": null}\n')
    with pytest.raises(SystemExit, match="not tracked by git"):
        harness.check_registration(held_out, str(reg))
    git(root, "add", "reg.json")  # staged, not committed
    with pytest.raises(SystemExit, match="differs from HEAD"):
        harness.check_registration(held_out, str(reg))
    git(root, "commit", "-q", "-m", "register")
    sha = hashlib.sha256(reg.read_bytes()).hexdigest()
    head = git(root, "rev-parse", "HEAD")
    assert harness.check_registration(held_out, str(reg)) == {
        "path": "reg.json", "sha256": sha, "commit": head,
    }  # fmt: skip
    git(root, "commit", "-q", "--allow-empty", "-m", "later")  # the commit is the file's own
    assert harness.check_registration(held_out, str(reg))["commit"] == head
    reg.write_text('{"v3": {"method": "k2a_v3_dct", "t": 3}}\n')  # edited after the commit
    with pytest.raises(SystemExit, match="differs from HEAD"):
        harness.check_registration(held_out, str(reg))
    outside = tmp_path_factory.mktemp("outside") / "reg.json"  # not in the repo
    outside.write_text("{}\n")
    with pytest.raises(SystemExit, match="not tracked by git"):
        harness.check_registration(held_out, str(outside))

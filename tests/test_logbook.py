import json
import sqlite3

import pytest
from edge_helpers import CAM, DEP, add, logbook

from edge.logbook import ClockError, WrongDeployment
from k2a import record


def kinds(lb):
    out = []
    while (op := lb.next_op()) is not None:
        out.append((op.kind, op.batch_no, [r.seq for r in op.rows], op.gap_to_ms))
        lb.mark(op.op_no, "confirmed")
    return out


def test_rows_are_numbered_signed_and_batched(tmp_path):
    lb = logbook(tmp_path, seal_rows=3)
    rows = add(lb, 1_000_000, n=7)
    assert [r.seq for r in rows] == list(range(1, 8))
    assert kinds(lb) == [("batch", 1, [1, 2, 3], None), ("batch", 2, [4, 5, 6], None)]
    lb.flush()
    assert kinds(lb) == [("batch", 3, [7], None)]


def test_batch_root_and_signature_verify(tmp_path):
    lb = logbook(tmp_path, seal_rows=2)
    add(lb, 0, n=2)
    op = lb.next_op()
    assert op.root == record.merkle_root([record.leaf(CAM, r) for r in op.rows])
    pub = record.public_bytes(lb.key)
    assert record.verify_batch(pub, op.batch_sig, DEP, CAM, 1, op.root)


def test_time_jump_seals_open_rows_then_declares_gap(tmp_path):
    lb = logbook(tmp_path, seal_rows=5)
    add(lb, 0, n=2)
    add(lb, 60_000, n=1)  # 40 s hole after the second segment
    assert kinds(lb) == [("batch", 1, [1, 2], None), ("gap", None, [], 60_000)]


def test_clock_going_backwards_is_refused_and_nothing_written(tmp_path):
    lb = logbook(tmp_path)
    add(lb, 100_000)
    with pytest.raises(ClockError):
        add(lb, 95_000)
    assert lb.last_segment().seq == 1


def test_hash_columns_are_append_only(tmp_path):
    lb = logbook(tmp_path)
    add(lb, 0)
    db = sqlite3.connect(tmp_path / "lb.sqlite3")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE segments SET sha256 = 'x' WHERE seq = 1")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("DELETE FROM segments")


def test_mirror_gets_committed_records_only(tmp_path):
    lb = logbook(tmp_path, seal_rows=2)
    add(lb, 0, n=2)
    with pytest.raises(ClockError):
        add(lb, 5_000)  # rolled back: must not reach the mirror
    lines = [json.loads(x) for x in open(tmp_path / "mirror.jsonl")]
    assert [x["type"] for x in lines] == ["segment", "segment", "batch"]


def test_logbook_refuses_another_deployment(tmp_path):
    logbook(tmp_path).close()
    with pytest.raises(WrongDeployment):
        logbook(tmp_path, dep=record.Deployment.of(1, "0x" + "22" * 20))


def test_prunable_only_sealed_and_unflagged(tmp_path):
    lb = logbook(tmp_path, seal_rows=2)
    add(lb, 0, n=2)
    lb.append_segment(20_000, 10_000, 1, "0x" + "aa" * 32, "0x" + "aa" * 32, "flagged")
    lb.flush()
    assert lb.prunable() == []  # nothing confirmed yet
    while (op := lb.next_op()) is not None:
        lb.mark(op.op_no, "confirmed")
    assert [f for _, f in lb.prunable()] == ["f0", "f1"]


def test_mirror_heals_after_a_failed_write(tmp_path):
    mirror_dir = tmp_path / "usb"
    lb = logbook(tmp_path, seal_rows=10, mirror=False)
    lb.mirror = str(mirror_dir / "m.jsonl")  # drive not mounted yet: writes fail, not fatal
    add(lb, 0, n=2)
    assert not mirror_dir.exists()
    mirror_dir.mkdir()
    add(lb, 20_000, n=1)  # next commit catches up everything missed
    seqs = [json.loads(x)["seq"] for x in open(mirror_dir / "m.jsonl")]
    assert seqs == [1, 2, 3]


def test_mirror_partial_line_is_trimmed_on_open(tmp_path):
    lb = logbook(tmp_path, seal_rows=10)
    add(lb, 0, n=2)
    lb.close()
    with open(tmp_path / "mirror.jsonl", "a") as f:
        f.write('{"type": "segment", "seq": 3, "start')  # power loss mid-line
    lb = logbook(tmp_path, seal_rows=10)
    add(lb, 20_000, n=1)
    lines = [json.loads(x) for x in open(tmp_path / "mirror.jsonl")]
    assert [x["seq"] for x in lines] == [1, 2, 3]

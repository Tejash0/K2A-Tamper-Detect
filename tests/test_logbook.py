import json
import sqlite3
import threading

import pytest
from edge_helpers import CAM, DEP, KEY, add, logbook, note

from edge.backup import Backup, ServerError
from edge.logbook import SCHEMA, ClockError, Logbook, WrongDeployment, WrongHash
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
    assert record.verify_batch(pub, op.batch_sig, DEP, CAM, 1, op.root, lb.unbacked_batch().notes)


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


def test_logbook_holds_one_hash(tmp_path):
    """Review fix: batches never mix hashes. A logbook keeps the tag it was started with; one
    with rows but no tag predates K2A v3 (v2d), and either is refused by an edge that writes
    another hash."""
    lb = logbook(tmp_path)
    add(lb, 0)
    lb.close()
    logbook(tmp_path).close()  # the same hash reopens
    args = (str(tmp_path / "lb.sqlite3"), CAM, KEY, DEP, 3)
    with pytest.raises(WrongHash, match="use hash v3np.n1, this edge writes v9xx; start a fresh"):
        Logbook(*args, hash_tag="v9xx")
    with sqlite3.connect(tmp_path / "lb.sqlite3") as db:
        db.execute("DELETE FROM meta WHERE key = 'hash'")  # as a logbook from before v3
    with pytest.raises(WrongHash, match="use hash v2d"):
        Logbook(*args)


def test_prunable_only_sealed_and_unflagged(tmp_path):
    lb = logbook(tmp_path, seal_rows=2)
    add(lb, 0, n=2)
    lb.append_segment(
        20_000, 10_000, 1, "0x" + "aa" * 32, "0x" + "aa" * 32, note("aa" * 32), "flagged"
    )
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


def test_backup_queue_follows_batches_and_flags(tmp_path):
    lb = logbook(tmp_path, seal_rows=2, mirror=False)
    for i, flag in enumerate([1, 0, 1]):
        h = "0x" + f"{i + 1:02x}" * 32
        lb.append_segment(1_000_000 + i * 10_000, 10_000, flag, h, h, note(h[2:]), f"f{i}")
    assert lb.unbacked_video() is None  # batch 1 not accepted by the server yet
    b = lb.unbacked_batch()
    assert b.batch_no == 1 and [r.seq for r in b.rows] == [1, 2]
    assert b.root == record.merkle_root([record.leaf(CAM, r) for r in b.rows])
    pub = record.public_bytes(KEY)
    assert record.verify_batch(pub, b.batch_sig, DEP, CAM, 1, b.root, b.notes)
    assert b.notes == [note("01" * 32), note("02" * 32)]
    signed = zip(b.rows, b.notes, b.row_sigs, strict=True)
    assert all(record.verify_row(pub, s, DEP, CAM, r, n) for r, n, s in signed)
    lb.mark_batch_backed_up(1)
    assert lb.unbacked_batch() is None  # seq 3 is still open
    assert lb.unbacked_video() == (1, "f0")  # seq 2 was not flagged
    lb.mark_video_backed_up(1)
    assert lb.unbacked_video() is None
    lb.flush()
    assert lb.unbacked_batch().batch_no == 2


def test_old_logbook_gets_backup_columns(tmp_path):
    old = SCHEMA.replace(",\n    video_backed_up INTEGER NOT NULL DEFAULT 0", "")
    old = old.replace(",\n    backed_up INTEGER NOT NULL DEFAULT 0", "")
    assert "backed_up" not in old
    db = sqlite3.connect(tmp_path / "lb.sqlite3")
    db.executescript(old)
    db.close()
    lb = logbook(tmp_path, mirror=False)
    add(lb, 1_000_000, 3)
    assert lb.unbacked_batch().batch_no == 1


def test_backup_stops_draining_alerts_on_shutdown(tmp_path):
    b = Backup(logbook(tmp_path, mirror=False), "http://127.0.0.1:1", CAM, KEY, DEP)
    sent = []
    b._post_json = lambda path, body, timeout=0: sent.append(path)
    for i in range(10):
        b.alert(i * 10.0, "motion")
    stop = threading.Event()
    stop.set()
    b._send_alerts(stop)
    assert sent == []  # a dead server cannot hold shutdown for queue length x timeout


def test_backup_re_registers_after_a_failure(tmp_path):
    b = Backup(logbook(tmp_path, mirror=False), "http://127.0.0.1:1", CAM, KEY, DEP)
    b.max_backoff_s = 0.01
    stop, calls = threading.Event(), []

    def step():
        calls.append("step")
        if calls.count("step") == 1:
            raise ServerError("409 camera key not backed up yet")  # server lost its data
        stop.set()
        b.wake.set()  # the run() contract: whoever sets stop also sets wake
        return False

    b._register = lambda: calls.append("register")
    b._step = step
    b.run(stop)
    assert calls == ["register", "step", "register", "step"]


def test_alerts_wait_for_registration_and_a_refused_alert_re_registers(tmp_path):
    b = Backup(logbook(tmp_path, mirror=False), "http://127.0.0.1:1", CAM, KEY, DEP)
    stop, calls = threading.Event(), []

    def post(path, body, timeout=0):
        calls.append(path)
        if path == "/api/alert" and calls.count(path) == 1:
            raise ServerError("/api/alert: HTTP 401 camera key not backed up yet")

    def step():
        if calls.count("/api/backup/camera") == 2:
            stop.set()
            b.wake.set()
        return False

    b._post_json, b._step = post, step
    b.alert(0.0, "person")
    b.run(stop)
    assert calls[:2] == ["/api/backup/camera", "/api/alert"]  # key first, then the alert
    assert calls.count("/api/backup/camera") == 2  # the refused alert caused a re-register

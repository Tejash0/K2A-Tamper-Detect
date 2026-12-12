import threading

import pytest
from edge_helpers import CAM, FakeChain, add, logbook

from edge.chain import Rejected
from edge.outbox import Conflict, Outbox


def outbox(lb, chain):
    return Outbox(lb, chain, CAM, b"sw".ljust(32, b"\0"), threading.Event(), max_backoff_s=0.01)


def drain(ob, lb, max_steps=50):
    for _ in range(max_steps):
        op = lb.next_op()
        if op is None:
            return
        try:
            ob.step(op)
        except (ConnectionError, TimeoutError, Rejected):
            pass
    raise AssertionError("outbox did not converge")


def test_batches_and_gaps_reach_chain_in_order(tmp_path):
    lb, chain = logbook(tmp_path, seal_rows=2), FakeChain()
    add(lb, 0, n=2)
    add(lb, 50_000, n=2)  # gap from 20 s to 50 s
    drain(outbox(lb, chain), lb)
    assert [s[0] for s in chain.sends] == ["seal", "gap", "seal"]
    assert chain.last_end == 70_000 and lb.next_op() is None


def test_network_errors_retry_without_loss(tmp_path):
    lb, chain = logbook(tmp_path, seal_rows=1), FakeChain()
    add(lb, 0, n=3)
    chain.fail_sends = 4
    drain(outbox(lb, chain), lb)
    assert sorted(chain.roots) == [1, 2, 3]


def test_unmined_tx_is_replaced_not_duplicated(tmp_path):
    lb, chain = logbook(tmp_path, seal_rows=1), FakeChain()
    add(lb, 0)
    chain.stuck = True
    ob = outbox(lb, chain)
    with pytest.raises(TimeoutError):
        ob.step(lb.next_op())
    assert lb.next_op().state == "sent"
    chain.stuck = False
    ob.step(lb.next_op())
    first_nonce = chain.sends[0][-1]
    assert first_nonce is None and chain.sends[-1][-1]["nonce"] == 1  # replaced, same nonce
    assert lb.next_op() is None and list(chain.roots) == [1]


def test_already_applied_op_is_confirmed_without_sending(tmp_path):
    lb, chain = logbook(tmp_path, seal_rows=1), FakeChain()
    add(lb, 0)
    op = lb.next_op()
    chain.roots[1], chain.last_end = op.root, 10_000  # e.g. sent before a crash
    outbox(lb, chain).step(op)
    assert chain.sends == [] and lb.next_op() is None


def test_conflicting_root_stops_everything(tmp_path):
    lb, chain = logbook(tmp_path, seal_rows=1), FakeChain()
    add(lb, 0)
    chain.roots[1] = b"\x01" * 32
    with pytest.raises(Conflict):
        outbox(lb, chain).step(lb.next_op())


def test_run_drains_and_exits_on_stop(tmp_path):
    lb, chain = logbook(tmp_path, seal_rows=1), FakeChain()
    add(lb, 0, n=2)
    stop, ob = threading.Event(), outbox(lb, chain)
    stop.set()
    ob.wake.set()
    t = threading.Thread(target=ob.run, args=(stop, 5.0))
    t.start()
    t.join(10)
    assert not t.is_alive() and sorted(chain.roots) == [1, 2]


def test_nonce_is_persisted_before_broadcast(tmp_path):
    lb, chain = logbook(tmp_path, seal_rows=1), FakeChain()
    add(lb, 0)
    chain.fail_sends = 1  # the broadcast itself fails, as in a crash right after signing
    with pytest.raises(ConnectionError):
        outbox(lb, chain).step(lb.next_op())
    op = lb.next_op()
    assert op.state == "sent" and op.tx_nonce == 1  # a restart can still replace it


def test_shutdown_mid_wait_is_bounded_by_the_drain_deadline(tmp_path):
    import time

    lb, chain = logbook(tmp_path, seal_rows=1), FakeChain()
    add(lb, 0)
    chain.stuck, chain.receipt_timeout_s = True, 60.0
    stop, ob = threading.Event(), outbox(lb, chain)
    t = threading.Thread(target=ob.run, args=(stop, 0.5))
    t.start()
    time.sleep(0.3)
    stop.set()
    ob.wake.set()
    t.join(5)
    assert not t.is_alive()  # well under the 60 s receipt timeout

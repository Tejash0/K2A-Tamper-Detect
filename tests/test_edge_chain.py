"""Edge -> local Hardhat: batches and gaps land on-chain and verify end to end."""

import os
import shutil
import sqlite3
import threading

import pytest
from chain_node import ADMIN_KEY, EDGE_KEY, Node, available
from register_camera import register

from edge.main import Agent, Config, build_chain
from k2a import record
from k2a.contract import contract

pytestmark = [
    pytest.mark.chain,
    pytest.mark.live,
    pytest.mark.skipif(
        not available() or shutil.which("ffmpeg") is None,
        reason="needs npx, a compiled contract and ffmpeg",
    ),
]


@pytest.fixture
def chain(monkeypatch):
    with Node() as node:
        node.address = node.deploy()
        monkeypatch.setenv("K2A_EDGE_ETH_KEY", EDGE_KEY)
        yield node


def run(data_dir, node, seconds):
    cfg = Config(
        camera="cam-chain",
        source="lavfi:mandelbrot=size=320x240:rate=15",
        data_dir=str(data_dir),
        fps=15,
        width=320,
        height=240,
        seal_rows=2,
        require_ntp=False,
        duration_s=seconds,
        chain={"rpc_url": node.url, "contract": node.address},
    )
    client, dep = build_chain(cfg)
    agent = Agent(cfg, client, dep)
    return agent, (lambda: agent.run(threading.Event()))


def test_edge_seals_on_chain_and_survives_restart(tmp_path, chain):
    agent, go = run(tmp_path, chain, 23)
    reg = agent.registration()
    register(
        chain.w3,
        chain.address,
        ADMIN_KEY,
        "cam-chain",
        bytes.fromhex(reg["pqKeyHash"][2:]),
        chain.w3.eth.account.from_key(EDGE_KEY).address,
    )
    assert go() == 0
    agent2, go2 = run(tmp_path, chain, 12)
    assert go2() == 0

    c = contract(chain.w3, chain.address)
    cam = record.camera_id("cam-chain")
    _, _, active, last_batch, last_seq, last_end = c.functions.cameras(cam).call()
    db = sqlite3.connect(os.path.join(tmp_path, "logbook.sqlite3"))
    rows = [
        record.Row(*r)
        for r in db.execute(
            "SELECT seq, start_ms, duration_ms, event_flag, sha256, k2a FROM segments ORDER BY seq"
        )
    ]
    ops = db.execute(
        "SELECT kind, batch_no, first_seq, last_seq, root, batch_sig, state"
        " FROM chain_ops ORDER BY op_no"
    ).fetchall()
    assert [o[0] for o in ops] == ["batch", "batch", "gap", "batch"]
    assert all(o[6] == "confirmed" for o in ops)
    assert (active, last_batch, last_seq, last_end) == (True, 3, 5, rows[-1].end_ms)

    pub = bytes.fromhex(reg["pqPublicKey"][2:])
    assert record.pq_key_hash(pub) == c.functions.cameras(cam).call()[0]
    dep = record.Deployment.of(chain.w3.eth.chain_id, chain.address)
    for kind, n, first, last, root, sig, _ in ops:
        if kind != "batch":
            continue
        stored = c.functions.getBatch(cam, n).call()[0]
        assert stored.hex() == root
        notes = [x for (x,) in db.execute(
            "SELECT note FROM segments WHERE seq BETWEEN ? AND ? ORDER BY seq", (first, last)
        )]  # fmt: skip
        assert record.verify_batch(pub, sig, dep, cam, n, stored, notes)  # quantum-safe signature
        batch_rows = rows[first - 1 : last]
        leaves = [record.leaf(cam, r) for r in batch_rows]
        for i, r in enumerate(batch_rows):
            proof = record.merkle_proof(leaves, i)
            assert c.functions.verifySegment(cam, n, r.abi_tuple(), proof).call()


def test_stuck_tx_is_replaced_after_restart_and_lands_once(tmp_path, chain):
    import time

    from edge.chain import ChainClient
    from edge.logbook import Logbook
    from edge.outbox import Outbox

    w3, edge = chain.w3, chain.w3.eth.account.from_key(EDGE_KEY).address
    key, cam = record.new_key(), record.camera_id("cam-stuck")
    dep = record.Deployment.of(w3.eth.chain_id, chain.address)
    register(
        chain.w3,
        chain.address,
        ADMIN_KEY,
        "cam-stuck",
        record.pq_key_hash(record.public_bytes(key)),
        edge,
    )
    lb = Logbook(str(tmp_path / "lb.sqlite3"), cam, key, dep, 1)
    now_ms = int(time.time() * 1000)
    lb.append_segment(
        now_ms - 20_000, 10_000, 0, "0x" + "ab" * 32, "0x" + "cd" * 32, bytes(128), "f"
    )

    w3.provider.make_request("evm_setAutomine", [False])  # nothing mines: the tx gets stuck
    sw = b"test".ljust(32, b"\0")
    first = Outbox(
        lb, ChainClient(chain.url, chain.address, EDGE_KEY, 1), cam, sw, threading.Event()
    )
    with pytest.raises(TimeoutError):
        first.step(lb.next_op())
    stuck = lb.next_op()
    assert stuck.state == "sent" and stuck.tx_nonce is not None

    # device restarts: new client and outbox, only the logbook survives
    again = Outbox(
        lb, ChainClient(chain.url, chain.address, EDGE_KEY, 1), cam, sw, threading.Event()
    )
    with pytest.raises(TimeoutError):
        again.step(lb.next_op())
    replaced = lb.next_op()
    assert replaced.tx_nonce == stuck.tx_nonce  # same nonce: replaces, never queues behind
    assert replaced.tx_fees["maxFeePerGas"] > stuck.tx_fees["maxFeePerGas"]

    w3.provider.make_request("evm_mine", [])
    again.step(lb.next_op())
    assert lb.next_op() is None
    assert again.chain.camera(cam)["lastBatchNo"] == 1  # exactly one batch landed
    assert w3.eth.get_transaction_count(edge, "pending") == stuck.tx_nonce + 1


def test_failed_broadcasts_do_not_escalate_fees_and_fees_are_capped(tmp_path, chain, monkeypatch):
    import time

    from edge.chain import ChainClient
    from edge.logbook import Logbook
    from edge.outbox import Outbox

    w3, edge = chain.w3, chain.w3.eth.account.from_key(EDGE_KEY).address
    key, cam = record.new_key(), record.camera_id("cam-fees")
    dep = record.Deployment.of(w3.eth.chain_id, chain.address)
    register(
        chain.w3,
        chain.address,
        ADMIN_KEY,
        "cam-fees",
        record.pq_key_hash(record.public_bytes(key)),
        edge,
    )
    lb = Logbook(str(tmp_path / "lb.sqlite3"), cam, key, dep, 1)
    lb.append_segment(
        int(time.time() * 1000) - 20_000,
        10_000,
        0,
        "0x" + "ab" * 32,
        "0x" + "cd" * 32,
        bytes(128),
        "f",
    )
    client = ChainClient(chain.url, chain.address, EDGE_KEY, 1)
    ob = Outbox(lb, client, cam, b"t".ljust(32, b"\0"), threading.Event())

    real = client.broadcast
    monkeypatch.setattr(client, "broadcast", lambda s: (_ for _ in ()).throw(ConnectionError()))
    fees = []
    for _ in range(5):  # five failed broadcasts: the tx never reached the node
        with pytest.raises(ConnectionError):
            ob.step(lb.next_op())
        fees.append(lb.next_op().tx_fees["maxFeePerGas"])
    assert max(fees) <= fees[0] * 1.01  # no 1.25x compounding for transactions nobody saw

    monkeypatch.setattr(client, "broadcast", real)
    ob.step(lb.next_op())
    assert lb.next_op() is None and client.camera(cam)["lastBatchNo"] == 1

    capped = ChainClient(chain.url, chain.address, EDGE_KEY, 1, max_fee_wei=10**9)
    stuck = {"nonce": 99, "tx_hash": None, "maxFeePerGas": 10**12, "maxPriorityFeePerGas": 10**11}
    signed = capped._sign(capped.c.functions.getBatch(cam, 1), stuck)
    assert signed.fees["maxFeePerGas"] <= 10**9  # the cap always wins

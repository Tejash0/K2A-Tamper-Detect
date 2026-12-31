"""Indexer edge cases against a fake RPC: a block that changes mid-read, stopping, key rotation."""

import sqlite3
import threading
from types import SimpleNamespace

import pytest
from server_helpers import DEP, PUB, cam_hex, register
from web3 import Web3

from k2a import record
from server.indexer import Indexer
from server.store import Store


class FakeEth:
    """Head at block 10; block `flip_at`'s hash changes after it has been read once."""

    chain_id = DEP.chain_id
    block_number = 10

    def __init__(self, flip_at=None):
        self.flip_at, self.reads = flip_at, {}

    def get_block(self, n):
        self.reads[n] = self.reads.get(n, 0) + 1
        fork = 1 if n == self.flip_at and self.reads[n] > 1 else 0
        return {"hash": bytes([fork]) + n.to_bytes(31, "big"), "timestamp": 1_700_000_000 + n}

    def get_logs(self, _filter):
        return []


def indexer(store, eth) -> Indexer:
    # Built on an unreachable RPC (construction makes no calls), then given the fake.
    w3 = Web3(Web3.HTTPProvider("http://127.0.0.1:1"))
    ix = Indexer(store, w3, "0x" + DEP.address.hex(), DEP.chain_id, 2, 0, lambda m: None)
    ix.w3 = SimpleNamespace(eth=eth)
    return ix


def test_block_changing_while_its_logs_are_read_is_not_applied(tmp_path):
    store = Store(str(tmp_path / "s.sqlite3"))
    with pytest.raises(RuntimeError, match="changed while"):
        indexer(store, FakeEth(flip_at=8)).sync_once()
    assert store.cursor() is None  # nothing written under a hash the logs may not belong to
    assert indexer(store, FakeEth()).sync_once() == 9  # blocks 0..8 on a stable chain
    assert store.cursor().block == 8


def test_block_below_the_chunk_changing_is_not_applied(tmp_path):
    store = Store(str(tmp_path / "s.sqlite3"))
    eth = FakeEth(flip_at=4)  # read once by the cursor check, then a reorg replaces it
    store.apply([], 4, "0x" + eth.get_block(4)["hash"].hex())
    eth.reads.clear()
    with pytest.raises(RuntimeError, match="changed under the index"):
        indexer(store, eth).sync_once()
    assert store.cursor().block == 4  # blocks 5..8 were not stacked on a replaced block


def test_stop_during_decode_applies_nothing(tmp_path):
    store = Store(str(tmp_path / "s.sqlite3"))
    ix = indexer(store, FakeEth())
    stop = threading.Event()
    stop.set()
    assert ix._decode([{"topics": []}], stop) is None


def test_reregistered_camera_key_replaces_the_old_one(tmp_path):
    store = Store(str(tmp_path / "s.sqlite3"))
    cam = cam_hex("cam-rotate")
    register(store, cam)
    store.put_camera_key(cam, PUB)
    new_pub = record.public_bytes(record.new_key())
    store.put_camera_key(cam, new_pub)  # e.g. after a dev chain restart with a new edge key
    assert store.camera_key(cam) == new_pub


def test_a_database_with_an_older_hash_is_refused(tmp_path):
    path = str(tmp_path / "s.sqlite3")
    for size, table in ((64, "rows"), (32, "rows"), (32, "backup_rows")):
        store = Store(path)
        store._db.execute("PRAGMA foreign_keys=OFF")
        names = [c[1] for c in store._db.execute(f"PRAGMA table_info({table})")]
        store._db.execute("DELETE FROM rows")
        store._db.execute(
            f"INSERT INTO {table} VALUES ({', '.join('?' * len(names))})",
            ["0x" + "11" * size if n == "k2a" else 1 for n in names],
        )
        store.close()
        if size == 64:
            Store(path).close()
        else:
            with pytest.raises(ValueError, match="another perceptual hash"):
                Store(path)
            with sqlite3.connect(path) as db:
                db.execute(f"DELETE FROM {table}")

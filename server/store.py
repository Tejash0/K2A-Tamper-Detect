"""The verification server's only state: one SQLite file (WAL), one connection, one lock.

Two halves:
  chain index - rebuilt from EvidenceLogV2 events by the indexer; never written by clients.
  backup      - what edges upload: camera keys, batch and row signatures, flagged videos.
Every write a client causes was verified first (signatures, Merkle root, on-chain key hash).
Camera ids, hashes and roots are stored as 0x-prefixed lowercase hex; keys and signatures as blobs.
"""

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from k2a import record

from .verify import Batch, Candidate, Evidence

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS cameras (
    camera_id TEXT PRIMARY KEY,
    pq_key_hash TEXT NOT NULL,
    submitter TEXT NOT NULL,
    active INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS batches (
    camera_id TEXT NOT NULL,
    batch_no INTEGER NOT NULL,
    root TEXT NOT NULL,
    pq_sig_hash TEXT NOT NULL,
    sw_version TEXT NOT NULL,
    sealed_at INTEGER NOT NULL,
    block_number INTEGER NOT NULL,
    tx_hash TEXT NOT NULL,
    first_seq INTEGER NOT NULL,
    row_count INTEGER NOT NULL,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    PRIMARY KEY (camera_id, batch_no)
);
CREATE TABLE IF NOT EXISTS rows (
    camera_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    batch_no INTEGER NOT NULL,
    index_in_batch INTEGER NOT NULL,
    start_ms INTEGER NOT NULL,
    duration_ms INTEGER NOT NULL,
    event_flag INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    k2a TEXT NOT NULL,
    PRIMARY KEY (camera_id, seq)
);
CREATE INDEX IF NOT EXISTS rows_sha ON rows (sha256);
CREATE INDEX IF NOT EXISTS rows_time ON rows (camera_id, start_ms);
CREATE TABLE IF NOT EXISTS gaps (
    camera_id TEXT NOT NULL,
    after_seq INTEGER NOT NULL,
    from_ms INTEGER NOT NULL,
    to_ms INTEGER NOT NULL,
    reason INTEGER NOT NULL,
    block_number INTEGER NOT NULL,
    tx_hash TEXT NOT NULL,
    PRIMARY KEY (camera_id, to_ms)
);
CREATE TABLE IF NOT EXISTS camera_keys (camera_id TEXT PRIMARY KEY, pq_public BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS batch_sigs (
    camera_id TEXT NOT NULL,
    batch_no INTEGER NOT NULL,
    root TEXT NOT NULL,
    sig BLOB NOT NULL,
    PRIMARY KEY (camera_id, batch_no)
);
CREATE TABLE IF NOT EXISTS backup_rows (
    camera_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    start_ms INTEGER NOT NULL,
    duration_ms INTEGER NOT NULL,
    event_flag INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    k2a TEXT NOT NULL,
    note BLOB NOT NULL CHECK (length(note) = 128),
    row_sig BLOB NOT NULL,
    PRIMARY KEY (camera_id, seq)
);
CREATE INDEX IF NOT EXISTS backup_rows_sha ON backup_rows (sha256);
CREATE INDEX IF NOT EXISTS backup_rows_time ON backup_rows (camera_id, start_ms);
CREATE TABLE IF NOT EXISTS videos (
    camera_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    path TEXT NOT NULL,
    PRIMARY KEY (camera_id, seq)
);
"""
_INDEX_TABLES = ("cameras", "batches", "rows", "gaps")
_ROW = "seq, start_ms, duration_ms, event_flag, sha256, k2a"
_CAND = "r.camera_id, r.seq, r.k2a, r.start_ms, r.duration_ms, r.sha256, r.event_flag"
_SAME_ROW = " AND ".join(f"b.{c} = r.{c}" for c in f"camera_id, {_ROW}".split(", "))
# The chain holds no notes: a row has the one backed up with it, if any.
_SOURCES = (
    ("chain", f"{_CAND}, b.note FROM rows r LEFT JOIN backup_rows b ON {_SAME_ROW}"),
    ("backup", f"{_CAND}, r.note FROM backup_rows r"),
)
SCAN_PAGE = 1000  # candidate rows held in memory at a time
EXACT_LIMIT = 10


class Conflict(ValueError):
    """A signed upload disagrees with what is already stored for the same camera and seq."""


@dataclass(frozen=True)
class Cursor:
    block: int
    block_hash: str


class Store:
    def __init__(self, path: str):
        self._lock = threading.RLock()  # one connection, shared by the indexer and requests
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.executescript(SCHEMA)
        if "note" not in [r[1] for r in self._db.execute("PRAGMA table_info(backup_rows)")]:
            raise RuntimeError(
                f"{path} holds backups from before the brightness note, whose signatures no longer"
                " verify; start the server with a fresh data_dir"
            )

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @contextmanager
    def _tx(self):
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")

    # --- chain index (written only by the indexer) ----------------------------------

    def cursor(self) -> Cursor | None:
        with self._lock:
            r = self._db.execute("SELECT value FROM meta WHERE key = 'cursor'").fetchone()
        if r is None:
            return None
        block, h = r[0].split(":")
        return Cursor(int(block), h)

    def apply(self, events: list[dict], block: int, block_hash: str) -> None:
        """Write one chunk of decoded events and advance the cursor, atomically."""
        with self._lock, self._tx():
            for e in events:
                getattr(self, f"_apply_{e['kind']}")(e)
            self._db.execute(
                "INSERT OR REPLACE INTO meta VALUES ('cursor', ?)", (f"{block}:{block_hash}",)
            )

    def reset_index(self) -> None:
        """Forget the chain index (the chain behind the cursor changed); backups stay."""
        with self._lock, self._tx():
            for t in _INDEX_TABLES:
                self._db.execute(f"DELETE FROM {t}")
            self._db.execute("DELETE FROM meta WHERE key = 'cursor'")

    def _apply_camera(self, e: dict) -> None:
        self._db.execute(
            "INSERT OR IGNORE INTO cameras VALUES (?, ?, ?, 1)",
            (e["camera_id"], e["pq_key_hash"], e["submitter"]),
        )

    def _apply_active(self, e: dict) -> None:
        self._db.execute(
            "UPDATE cameras SET active = ? WHERE camera_id = ?", (int(e["active"]), e["camera_id"])
        )

    def _apply_batch(self, e: dict) -> None:
        rows: list[record.Row] = e["rows"]
        self._db.execute(
            "INSERT OR IGNORE INTO batches VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                e["camera_id"],
                e["batch_no"],
                e["root"],
                e["pq_sig_hash"],
                e["sw_version"],
                e["sealed_at"],
                e["block_number"],
                e["tx_hash"],
                rows[0].seq,
                len(rows),
                rows[0].start_ms,
                rows[-1].end_ms,
            ),
        )
        self._db.executemany(
            "INSERT OR IGNORE INTO rows VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (e["camera_id"], r.seq, e["batch_no"], i, r.start_ms, r.duration_ms)
                + (r.event_flag, r.sha256, r.k2a)
                for i, r in enumerate(rows)
            ],
        )

    def _apply_gap(self, e: dict) -> None:
        self._db.execute(
            "INSERT OR IGNORE INTO gaps VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                e["camera_id"],
                e["after_seq"],
                e["from_ms"],
                e["to_ms"],
                e["reason"],
                e["block_number"],
                e["tx_hash"],
            ),
        )

    # --- chain index reads ------------------------------------------------------------

    def camera(self, cam: str) -> dict | None:
        with self._lock:
            r = self._db.execute(
                "SELECT pq_key_hash, submitter, active FROM cameras WHERE camera_id = ?", (cam,)
            ).fetchone()
        return None if r is None else {"pq_key_hash": r[0], "submitter": r[1], "active": bool(r[2])}

    def cameras(self) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT camera_id, pq_key_hash, submitter, active FROM cameras ORDER BY camera_id"
            ).fetchall()
        return [
            {"camera_id": c, "pq_key_hash": h, "submitter": s, "active": bool(a)}
            for c, h, s, a in rows
        ]

    def batches(self, cam: str, limit: int, offset: int) -> list[dict]:
        """Newest first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT batch_no, root, pq_sig_hash, sw_version, sealed_at, block_number, tx_hash,"
                " first_seq, row_count, start_ms, end_ms FROM batches WHERE camera_id = ?"
                " ORDER BY batch_no DESC LIMIT ? OFFSET ?",
                (cam, limit, offset),
            ).fetchall()
        keys = (
            "batch_no root pq_sig_hash sw_version sealed_at block_number tx_hash"
            " first_seq row_count start_ms end_ms"
        ).split()
        return [dict(zip(keys, r, strict=True)) for r in rows]

    def late_seals(self, cam: str, slack_ms: int, limit: int) -> list[dict]:
        """Batches sealed later than twice their own span plus slack after their last row ended."""
        with self._lock:
            rows = self._db.execute(
                "SELECT batch_no, sealed_at, start_ms, end_ms FROM batches WHERE camera_id = ?"
                " AND sealed_at * 1000 - end_ms > 2 * (end_ms - start_ms) + ?"
                " ORDER BY batch_no DESC LIMIT ?",
                (cam, slack_ms, limit),
            ).fetchall()
        return [
            {"batch_no": n, "sealed_at": s, "delay_s": round(s - e / 1000, 3)}
            for n, s, _, e in rows
        ]

    def gaps(self, cam: str, limit: int) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT after_seq, from_ms, to_ms, reason, block_number, tx_hash FROM gaps"
                " WHERE camera_id = ? ORDER BY to_ms DESC LIMIT ?",
                (cam, limit),
            ).fetchall()
        keys = "after_seq from_ms to_ms reason block_number tx_hash".split()
        return [dict(zip(keys, r, strict=True)) for r in rows]

    # --- backup -------------------------------------------------------------------------

    def camera_key(self, cam: str) -> bytes | None:
        with self._lock:
            r = self._db.execute(
                "SELECT pq_public FROM camera_keys WHERE camera_id = ?", (cam,)
            ).fetchone()
        return None if r is None else bytes(r[0])

    def put_camera_key(self, cam: str, public: bytes) -> None:
        """Caller checked keccak(public) against the current on-chain pqKeyHash.

        Replacing matters after an index rebuild: the camera may now be registered
        with a new key (a restarted dev chain, or a re-registration).
        """
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO camera_keys VALUES (?, ?)", (cam, public))

    def put_backup_batch(
        self,
        cam: str,
        batch_no: int,
        root: str,
        sig: bytes,
        rows: list[record.Row],
        notes: list[bytes],
        row_sigs: list[bytes],
    ) -> None:
        """Store a verified batch; identical re-uploads are no-ops, different ones Conflict."""
        with self._lock, self._tx():
            old = self._db.execute(
                "SELECT root FROM batch_sigs WHERE camera_id = ? AND batch_no = ?", (cam, batch_no)
            ).fetchone()
            if old is not None and old[0] != root:
                raise Conflict(f"batch {batch_no} already backed up with root {old[0]}")
            for r, n in zip(rows, notes, strict=True):
                have = self._backup_row(cam, r.seq)
                if have is not None and (have, self._note(cam, r.seq)) != (r, n):
                    raise Conflict(f"row {r.seq} already backed up with different content")
            self._db.execute(
                "INSERT OR IGNORE INTO batch_sigs VALUES (?, ?, ?, ?)", (cam, batch_no, root, sig)
            )
            self._db.executemany(
                "INSERT OR IGNORE INTO backup_rows VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (cam, r.seq, r.start_ms, r.duration_ms, r.event_flag, r.sha256, r.k2a, n, s)
                    for r, n, s in zip(rows, notes, row_sigs, strict=True)
                ],
            )

    def _backup_row(self, cam: str, seq: int) -> record.Row | None:
        r = self._db.execute(
            f"SELECT {_ROW} FROM backup_rows WHERE camera_id = ? AND seq = ?", (cam, seq)
        ).fetchone()
        return None if r is None else record.Row(*r)

    def _note(self, cam: str, seq: int) -> bytes | None:
        r = self._db.execute(
            "SELECT note FROM backup_rows WHERE camera_id = ? AND seq = ?", (cam, seq)
        ).fetchone()
        return None if r is None else bytes(r[0])

    def _chain_row(self, cam: str, seq: int) -> record.Row | None:
        r = self._db.execute(
            f"SELECT {_ROW} FROM rows WHERE camera_id = ? AND seq = ?", (cam, seq)
        ).fetchone()
        return None if r is None else record.Row(*r)

    def segment_sha(self, cam: str, seq: int) -> str | None:
        """The sha256 a video upload must have: from the chain index, else the backup."""
        with self._lock:
            row = self._chain_row(cam, seq) or self._backup_row(cam, seq)
        return None if row is None else row.sha256

    def put_video(self, cam: str, seq: int, path: str) -> None:
        with self._lock:
            self._db.execute("INSERT OR IGNORE INTO videos VALUES (?, ?, ?)", (cam, seq, path))

    # --- verification lookups -----------------------------------------------------------

    def by_sha(self, sha256: str) -> list[Candidate]:
        """Rows with exactly this file hash: chain index first, then backup rows."""
        with self._lock:
            found = []
            for source, cols in _SOURCES:
                found += [
                    Candidate(c, s, k, source, st, du, sha, ev, n)
                    for c, s, k, st, du, sha, ev, n in self._db.execute(
                        f"SELECT {cols} WHERE r.sha256 = ? LIMIT ?",
                        (sha256, EXACT_LIMIT),
                    )
                ]
            return found

    def candidates(
        self, cam: str | None, from_ms: int | None, to_ms: int | None
    ) -> Iterator[Candidate]:
        """Chain rows, then backup rows, overlapping the hints; one page in memory at a time."""
        where, args = ["r.rowid > ?"], []
        if cam is not None:
            where.append("r.camera_id = ?")
            args.append(cam)
        if from_ms is not None:
            where.append("r.start_ms + r.duration_ms > ?")
            args.append(from_ms)
        if to_ms is not None:
            where.append("r.start_ms < ?")
            args.append(to_ms)
        for source, cols in _SOURCES:
            sql = f"SELECT r.rowid, {cols} WHERE {' AND '.join(where)} ORDER BY r.rowid LIMIT ?"
            last = 0
            while True:
                with self._lock:
                    page = self._db.execute(sql, (last, *args, SCAN_PAGE)).fetchall()
                if not page:
                    break
                for _, c, s, k, st, du, sha, ev, n in page:
                    yield Candidate(c, s, k, source, st, du, sha, ev, n)
                last = page[-1][0]

    def evidence(self, cand: Candidate) -> Evidence:
        """Everything the trust decision needs about one matched segment."""
        cam, seq = cand.camera, cand.seq
        with self._lock:
            chain_row, backup_row = self._chain_row(cam, seq), self._backup_row(cam, seq)
            batch = None
            if chain_row is not None:
                n = self._db.execute(
                    "SELECT batch_no FROM rows WHERE camera_id = ? AND seq = ?", (cam, seq)
                ).fetchone()[0]
                root, pq_sig_hash, sealed_at = self._db.execute(
                    "SELECT root, pq_sig_hash, sealed_at FROM batches"
                    " WHERE camera_id = ? AND batch_no = ?",
                    (cam, n),
                ).fetchone()
                rows = [
                    record.Row(*r)
                    for r in self._db.execute(
                        f"SELECT {_ROW} FROM rows WHERE camera_id = ? AND batch_no = ?"
                        " ORDER BY seq",
                        (cam, n),
                    )
                ]
                notes = dict(
                    self._db.execute(
                        "SELECT seq, note FROM backup_rows"
                        " WHERE camera_id = ? AND seq BETWEEN ? AND ?",
                        (cam, rows[0].seq, rows[-1].seq),
                    )
                )
                notes = [notes.get(r.seq) for r in rows]
                batch = Batch(n, root, pq_sig_hash, sealed_at, rows, notes)
            cam_row = self.camera(cam)
            sig = None
            if batch is not None:
                r = self._db.execute(
                    "SELECT sig FROM batch_sigs WHERE camera_id = ? AND batch_no = ?",
                    (cam, batch.batch_no),
                ).fetchone()
                sig = None if r is None else bytes(r[0])
            row_sig = None
            if backup_row is not None:
                row_sig = bytes(
                    self._db.execute(
                        "SELECT row_sig FROM backup_rows WHERE camera_id = ? AND seq = ?",
                        (cam, seq),
                    ).fetchone()[0]
                )
            row = chain_row if cand.source == "chain" else backup_row
            return Evidence(
                camera=cam,
                row=row,
                note=self._note(cam, seq) if backup_row is not None and backup_row == row else None,
                chain_row=chain_row,
                batch=batch,
                pq_key_hash=cam_row["pq_key_hash"] if cam_row else None,
                pq_public=self.camera_key(cam),
                batch_sig=sig,
                backup_row=backup_row,
                row_sig=row_sig,
            )

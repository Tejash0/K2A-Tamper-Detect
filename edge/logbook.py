"""The edge's local logbook: the single source of truth for everything recorded.

Every closed segment becomes a signed row here before anything is sent
anywhere. Chain operations (seal a batch, declare a gap) are queued in one
ordered table and executed strictly in order by the outbox. Hash and signature
columns are append-only (SQLite triggers reject updates); what may change is
an operation's send state (pending -> sent -> confirmed, with the nonce and
fees of the last send so a restart can replace a stuck transaction), a
segment's `pruned` mark once retention deleted its video file, and the backup
marks (`chain_ops.backed_up`, `segments.video_backed_up`) set once the
verification server accepted a batch or a flagged segment's video.

The optional JSONL mirror on a second drive is at-least-once: after every
commit, all records past the mirror's high-water marks (kept in `meta`) are
appended, so a failed or interrupted mirror write heals on the next commit or
restart. Consumers deduplicate by key (segment seq, operation op_no). A mirror
failure is logged, never fatal: the mirror is a backup, not the record.
"""

import json
import logging
import os
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass

from k2a import record

from .segments import HASH_TAG

log = logging.getLogger("k2a.logbook")

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS segments (
    seq INTEGER PRIMARY KEY,
    start_ms INTEGER NOT NULL,
    duration_ms INTEGER NOT NULL,
    event_flag INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    k2a TEXT NOT NULL,
    note BLOB NOT NULL CHECK (length(note) = 128),
    row_sig BLOB NOT NULL,
    file TEXT NOT NULL,
    batch_no INTEGER,
    pruned INTEGER NOT NULL DEFAULT 0,
    video_backed_up INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS segments_open ON segments (batch_no, seq);
CREATE INDEX IF NOT EXISTS segments_retention ON segments (event_flag, pruned, seq);
CREATE INDEX IF NOT EXISTS segments_file ON segments (file);
CREATE TABLE IF NOT EXISTS chain_ops (
    op_no INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL CHECK (kind IN ('batch', 'gap')),
    batch_no INTEGER UNIQUE,
    first_seq INTEGER,
    last_seq INTEGER,
    root TEXT,
    batch_sig BLOB,
    gap_to_ms INTEGER,
    gap_reason INTEGER,
    state TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending', 'sent', 'confirmed')),
    tx_hash TEXT,
    tx_nonce INTEGER,
    tx_fees TEXT,
    backed_up INTEGER NOT NULL DEFAULT 0
);
CREATE TRIGGER IF NOT EXISTS segments_append_only BEFORE UPDATE OF
    seq, start_ms, duration_ms, event_flag, sha256, k2a, note, row_sig, file ON segments
BEGIN SELECT RAISE(ABORT, 'segments are append-only'); END;
CREATE TRIGGER IF NOT EXISTS segments_no_delete BEFORE DELETE ON segments
BEGIN SELECT RAISE(ABORT, 'segments are append-only'); END;
CREATE TRIGGER IF NOT EXISTS ops_append_only BEFORE UPDATE OF
    kind, batch_no, first_seq, last_seq, root, batch_sig, gap_to_ms, gap_reason ON chain_ops
BEGIN SELECT RAISE(ABORT, 'chain operations are append-only'); END;
CREATE TRIGGER IF NOT EXISTS ops_no_delete BEFORE DELETE ON chain_ops
BEGIN SELECT RAISE(ABORT, 'chain operations are append-only'); END;
"""

# The edge only sees that time jumped (restart, crash, capture stall), not why.
GAP_DISCONTINUITY = 1
_ROW_COLS = "seq, start_ms, duration_ms, event_flag, sha256, k2a"
_OP_COLS = (
    "op_no, kind, batch_no, first_seq, last_seq, root, batch_sig, gap_to_ms, gap_reason,"
    " state, tx_hash, tx_nonce, tx_fees"
)


class WrongDeployment(RuntimeError):
    """This logbook's rows were signed for another camera, chain or contract."""


class WrongHash(RuntimeError):
    """This logbook's rows carry another perceptual hash than this edge writes."""


class ClockError(RuntimeError):
    """The wall clock is not trustworthy: it went backwards or jumped while recording."""


@dataclass(frozen=True)
class ChainOp:
    op_no: int
    kind: str
    batch_no: int | None
    rows: list[record.Row]
    root: bytes | None
    batch_sig: bytes | None
    gap_to_ms: int | None
    gap_reason: int | None
    state: str
    tx_hash: str | None
    tx_nonce: int | None
    tx_fees: dict | None


@dataclass(frozen=True)
class BackupBatch:
    batch_no: int
    root: bytes
    batch_sig: bytes
    rows: list[record.Row]
    notes: list[bytes]
    row_sigs: list[bytes]


class Logbook:
    def __init__(
        self,
        path: str,
        cam: bytes,
        key,
        dep: record.Deployment,
        seal_rows: int,
        mirror: str | None = None,
        hash_tag: str = HASH_TAG,
    ):
        if not 1 <= seal_rows <= record.MAX_ROWS:
            raise ValueError(f"seal_rows must be 1 to {record.MAX_ROWS}")
        self.cam, self.key, self.dep = cam, key, dep
        self.seal_rows, self.mirror = seal_rows, mirror
        self._lock = threading.RLock()  # one connection, shared by the processor and outbox
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.executescript(SCHEMA)
        self._add_backup_columns()
        self._bind(f"{cam.hex()}:{dep.chain_id}:{dep.address.hex()}")
        self._bind_hash(hash_tag)
        self._mirror_clean = False  # trim the mirror's tail before the next append
        if self.mirror:
            self._sync_mirror()

    def _bind(self, identity: str) -> None:
        """A logbook belongs to one camera on one deployment for life."""
        self._db.execute("INSERT OR IGNORE INTO meta VALUES ('identity', ?)", (identity,))
        stored = self._db.execute("SELECT value FROM meta WHERE key = 'identity'").fetchone()[0]
        if stored != identity:
            raise WrongDeployment(
                f"logbook belongs to {stored}, not {identity}; use a new data_dir"
            )

    def _bind_hash(self, tag: str) -> None:
        """A logbook holds one perceptual hash: batches mix no hashes, and the verifier compares
        like with like. One with rows but no tag predates K2A v3 (hash_v2 "d")."""
        stored = self._db.execute("SELECT value FROM meta WHERE key = 'hash'").fetchone()
        if stored is None:
            rows = self._db.execute("SELECT 1 FROM segments LIMIT 1").fetchone()
            stored = ("v2d",) if rows else (tag,)
            self._db.execute("INSERT INTO meta VALUES ('hash', ?)", stored)
        if stored[0] != tag:
            raise WrongHash(
                f"logbook rows use hash {stored[0]}, this edge writes {tag}; start a fresh"
                " logbook (a new data_dir)"
            )

    def _add_backup_columns(self) -> None:
        """Logbooks created before the backup marks existed get them (mutable, not triggered)."""
        for table, col in (("chain_ops", "backed_up"), ("segments", "video_backed_up")):
            cols = [r[1] for r in self._db.execute(f"PRAGMA table_info({table})")]
            if col not in cols:
                self._db.execute(f"ALTER TABLE {table} ADD COLUMN {col} INTEGER NOT NULL DEFAULT 0")
        self._db.execute(
            "CREATE INDEX IF NOT EXISTS segments_video_backup"
            " ON segments (event_flag, video_backed_up, seq)"
        )

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # --- writing ------------------------------------------------------------------

    def last_segment(self) -> record.Row | None:
        with self._lock:
            r = self._db.execute(
                f"SELECT {_ROW_COLS} FROM segments ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            return record.Row(*r) if r else None

    def has_file(self, path: str) -> bool:
        """Does a row refer to this video file? (startup reconciliation, indexed)"""
        with self._lock:
            return (
                self._db.execute("SELECT 1 FROM segments WHERE file = ?", (path,)).fetchone()
                is not None
            )

    def append_segment(
        self,
        start_ms: int,
        duration_ms: int,
        event_flag: int,
        sha256: str,
        k2a: str,
        note: bytes,
        file: str,
    ) -> record.Row:
        """Sign and store one closed segment; queue a gap and/or a batch when due."""
        with self._lock, self._tx():
            last = self.last_segment()
            row = record.Row(
                (last.seq + 1) if last else 1, start_ms, duration_ms, event_flag, sha256, k2a
            )
            if last and start_ms < last.end_ms:
                raise ClockError(f"segment starts at {start_ms} before previous end {last.end_ms}")
            if last and start_ms > last.end_ms:
                # A discontinuity: seal what is open, then declare the gap, in that order.
                self._queue_batch(force=True)
                self._queue_gap(start_ms, GAP_DISCONTINUITY)
            sig = record.sign_row(self.key, self.dep, self.cam, row, note)
            self._db.execute(
                "INSERT INTO segments (seq, start_ms, duration_ms, event_flag, sha256, k2a,"
                " note, row_sig, file) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (row.seq, start_ms, duration_ms, event_flag, sha256, k2a, note, sig, file),
            )
            self._queue_batch(force=False)
            return row

    def flush(self) -> None:
        """Seal any open rows now (used on clean shutdown)."""
        with self._lock, self._tx():
            self._queue_batch(force=True)

    def mark(
        self,
        op_no: int,
        state: str,
        tx_hash: str | None = None,
        nonce: int | None = None,
        fees: dict | None = None,
    ) -> None:
        """Advance an operation's send state; a send records its nonce and fees."""
        with self._lock:
            self._db.execute(
                "UPDATE chain_ops SET state = ?, tx_hash = COALESCE(?, tx_hash),"
                " tx_nonce = COALESCE(?, tx_nonce), tx_fees = COALESCE(?, tx_fees)"
                " WHERE op_no = ?",
                (state, tx_hash, nonce, json.dumps(fees) if fees else None, op_no),
            )

    def _queue_batch(self, force: bool) -> None:
        open_rows = self._db.execute(
            "SELECT seq FROM segments WHERE batch_no IS NULL ORDER BY seq"
        ).fetchall()
        while open_rows and (force or len(open_rows) >= self.seal_rows):
            take = [s for (s,) in open_rows[: self.seal_rows]]
            open_rows = open_rows[self.seal_rows :]
            rows = self._rows(take[0], take[-1])
            last_no = self._db.execute("SELECT COALESCE(MAX(batch_no), 0) FROM chain_ops")
            batch_no = 1 + last_no.fetchone()[0]
            root = record.merkle_root([record.leaf(self.cam, r) for r in rows])
            notes = [
                n
                for (n,) in self._db.execute(
                    "SELECT note FROM segments WHERE seq BETWEEN ? AND ? ORDER BY seq",
                    (take[0], take[-1]),
                )
            ]
            sig = record.sign_batch(self.key, self.dep, self.cam, batch_no, root, notes)
            self._db.execute(
                "INSERT INTO chain_ops (kind, batch_no, first_seq, last_seq, root, batch_sig)"
                " VALUES ('batch', ?, ?, ?, ?, ?)",
                (batch_no, take[0], take[-1], root.hex(), sig),
            )
            self._db.execute(
                "UPDATE segments SET batch_no = ? WHERE seq BETWEEN ? AND ?",
                (batch_no, take[0], take[-1]),
            )

    def _queue_gap(self, to_ms: int, reason: int) -> None:
        self._db.execute(
            "INSERT INTO chain_ops (kind, gap_to_ms, gap_reason) VALUES ('gap', ?, ?)",
            (to_ms, reason),
        )

    # --- reading ------------------------------------------------------------------

    def _rows(self, first: int, last: int) -> list[record.Row]:
        return [
            record.Row(*r)
            for r in self._db.execute(
                f"SELECT {_ROW_COLS} FROM segments WHERE seq BETWEEN ? AND ? ORDER BY seq",
                (first, last),
            )
        ]

    def next_op(self) -> ChainOp | None:
        """The lowest chain operation not yet confirmed; operations run strictly in order."""
        with self._lock:
            r = self._db.execute(
                f"SELECT {_OP_COLS} FROM chain_ops WHERE state != 'confirmed'"
                " ORDER BY op_no LIMIT 1"
            ).fetchone()
            if r is None:
                return None
            op_no, kind, batch_no, first, last, root, sig, to_ms, reason, state, tx, n, fees = r
            return ChainOp(
                op_no,
                kind,
                batch_no,
                self._rows(first, last) if kind == "batch" else [],
                bytes.fromhex(root) if root else None,
                sig,
                to_ms,
                reason,
                state,
                tx,
                n,
                json.loads(fees) if fees else None,
            )

    def prunable(self, limit: int = 100) -> list[tuple[int, str]]:
        """Up to `limit` (seq, file) pairs safe to delete for disk space, oldest first.

        Only sealed (confirmed) segments the detector watched and saw nothing in;
        flagged or unwatched footage is never deleted automatically. The row
        itself always stays: only the video file goes.
        """
        with self._lock:
            return self._db.execute(
                "SELECT s.seq, s.file FROM segments s JOIN chain_ops c ON c.batch_no = s.batch_no"
                " WHERE s.event_flag = 0 AND s.pruned = 0 AND c.state = 'confirmed'"
                " ORDER BY s.seq LIMIT ?",
                (limit,),
            ).fetchall()

    def mark_pruned(self, seq: int) -> None:
        with self._lock:
            self._db.execute("UPDATE segments SET pruned = 1 WHERE seq = ?", (seq,))

    # --- backup to the verification server ------------------------------------------------

    def unbacked_batch(self) -> BackupBatch | None:
        """The lowest batch the server has not accepted yet, with every signature it needs."""
        with self._lock:
            r = self._db.execute(
                "SELECT batch_no, first_seq, last_seq, root, batch_sig FROM chain_ops"
                " WHERE kind = 'batch' AND backed_up = 0 ORDER BY op_no LIMIT 1"
            ).fetchone()
            if r is None:
                return None
            batch_no, first, last, root, sig = r
            segs = self._db.execute(
                f"SELECT {_ROW_COLS}, note, row_sig FROM segments"
                " WHERE seq BETWEEN ? AND ? ORDER BY seq",
                (first, last),
            ).fetchall()
            return BackupBatch(
                batch_no,
                bytes.fromhex(root),
                sig,
                [record.Row(*s[:6]) for s in segs],
                [s[6] for s in segs],
                [s[7] for s in segs],
            )

    def mark_batch_backed_up(self, batch_no: int) -> None:
        with self._lock:
            self._db.execute("UPDATE chain_ops SET backed_up = 1 WHERE batch_no = ?", (batch_no,))

    def unbacked_video(self) -> tuple[int, str] | None:
        """(seq, file) of the oldest flagged segment whose video the server lacks.

        Only segments whose batch the server already accepted: it checks the
        video's sha256 against that row.
        """
        with self._lock:
            return self._db.execute(
                "SELECT s.seq, s.file FROM segments s JOIN chain_ops c ON c.batch_no = s.batch_no"
                " WHERE s.event_flag = 1 AND s.video_backed_up = 0 AND c.backed_up = 1"
                " ORDER BY s.seq LIMIT 1"
            ).fetchone()

    def mark_video_backed_up(self, seq: int) -> None:
        with self._lock:
            self._db.execute("UPDATE segments SET video_backed_up = 1 WHERE seq = ?", (seq,))

    # --- transactions and the mirror ------------------------------------------------

    @contextmanager
    def _tx(self):
        """One SQLite transaction; the mirror catches up only after it commits."""
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")
        if self.mirror:
            self._sync_mirror()

    def _high_water(self, key: str) -> int:
        r = self._db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return int(r[0]) if r else 0

    def _sync_mirror(self) -> None:
        """Append everything past the mirror's high-water marks; never raises."""
        seq_hw, op_hw = self._high_water("mirror_seq"), self._high_water("mirror_op")
        segs = self._db.execute(
            f"SELECT {_ROW_COLS}, note, row_sig, file FROM segments WHERE seq > ? ORDER BY seq",
            (seq_hw,),
        ).fetchall()
        ops = self._db.execute(
            "SELECT op_no, kind, batch_no, first_seq, last_seq, root, batch_sig, gap_to_ms,"
            " gap_reason FROM chain_ops WHERE op_no > ? ORDER BY op_no",
            (op_hw,),
        ).fetchall()
        if not segs and not ops:
            return
        lines = [_segment_json(s) for s in segs] + [_op_json(o) for o in ops]
        try:
            if not self._mirror_clean:  # first write, or the last one failed: maybe half a line
                _trim_partial_line(self.mirror)
                self._mirror_clean = True
            with open(self.mirror, "a") as f:
                f.writelines(line + "\n" for line in lines)
                f.flush()
                os.fsync(f.fileno())
        except OSError as e:
            self._mirror_clean = False
            log.error(
                "mirror %s not written (%s); it will catch up on the next commit", self.mirror, e
            )
            return
        self._db.executemany(
            "INSERT OR REPLACE INTO meta VALUES (?, ?)",
            [
                ("mirror_seq", str(segs[-1][0] if segs else seq_hw)),
                ("mirror_op", str(ops[-1][0] if ops else op_hw)),
            ],
        )


def _segment_json(s: tuple) -> str:
    seq, start, dur, flag, sha, k2a, note, sig, file = s
    return json.dumps(
        {
            "type": "segment",
            "seq": seq,
            "start_ms": start,
            "duration_ms": dur,
            "event_flag": flag,
            "sha256": sha,
            "k2a": k2a,
            "note": note.hex(),
            "row_sig": sig.hex(),
            "file": file,
        }
    )


def _op_json(o: tuple) -> str:
    op_no, kind, batch_no, first, last, root, sig, to_ms, reason = o
    return json.dumps(
        {
            "type": kind,
            "op_no": op_no,
            "batch_no": batch_no,
            "first_seq": first,
            "last_seq": last,
            "root": root,
            "batch_sig": sig.hex() if sig else None,
            "gap_to_ms": to_ms,
            "gap_reason": reason,
        }
    )


def _trim_partial_line(path: str) -> None:
    """Cut a trailing half-written line (power loss mid-append) so the next append starts clean."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    with open(path, "rb+") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return
        end = f.seek(0, os.SEEK_END)
        pos = end
        while pos > 0:
            step = min(65536, pos)
            pos -= step
            f.seek(pos)
            i = f.read(step).rfind(b"\n")
            if i != -1:
                f.truncate(pos + i + 1)
                return
        f.truncate(0)

"""HTTP API of the verification server.

Everything a client sends is untrusted: bodies are size-capped before they are
read, every field is type- and length-checked, and every signed upload is
verified against the camera key whose keccak256 the chain holds. Bad input is
always a 4xx. The one background thread is the indexer; it is started and
stopped by the app's lifespan.
"""

import asyncio
import glob
import hashlib
import os
import shutil
import string
import tempfile
import threading
import time
import tomllib
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from web3 import Web3

from k2a import record

from . import verify
from .indexer import Indexer
from .store import Conflict, Store

MB = 1 << 20
JSON_LIMIT = 4 * MB  # a full 512-row batch with row signatures is about 2.8 MB
MULTIPART_OVERHEAD = 64 * 1024
UPLOAD_PATHS = ("/api/backup/video", "/api/verify")
MAX_UPLOADS = 4  # concurrent uploads; bounds temp disk use and decode CPU
SIG_BYTES, PUB_BYTES = 2420, 1312  # ML-DSA-44 (FIPS 204)
ALERT_WINDOW_MS = 300_000  # a replayed alert older (or newer) than this is refused
SEGMENT_S = 10  # nominal row length, for the silence estimate
SILENCE_SLACK_S = 60
LATE_SLACK_MS = 60_000
CAMERA_NAME_MAX = 64

HEX32 = r"^0x[0-9a-f]{64}$"
SIG_HEX = rf"^0x[0-9a-f]{{{2 * SIG_BYTES}}}$"
NOTE_HEX = rf"^0x[0-9a-f]{{{2 * record.NOTE_BYTES}}}$"
PUB_HEX = rf"^0x[0-9a-f]{{{2 * PUB_BYTES}}}$"
I64 = 2**63  # SQLite INTEGER is signed 64-bit; larger values would raise, not 4xx


@dataclass(frozen=True)
class Config:
    rpc_url: str
    contract: str
    chain_id: int
    data_dir: str
    confirmations: int = 2
    poll_s: float = 2.0
    start_block: int = 0  # the deployment block; indexing from 0 on a public chain takes hours
    host: str = "127.0.0.1"
    port: int = 8600
    max_upload_mb: int = 100
    frontend_origin: str = "http://localhost:5173"

    def __post_init__(self):
        record.Deployment.of(self.chain_id, self.contract)  # rejects a malformed address
        if self.confirmations < 0 or self.poll_s <= 0 or self.max_upload_mb <= 0:
            raise ValueError("confirmations >= 0, poll_s > 0 and max_upload_mb > 0 required")

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path, "rb") as f:
            return cls(**tomllib.load(f))


# --- request bodies ---------------------------------------------------------------------

Hex32 = Annotated[str, Field(pattern=HEX32)]
SigHex = Annotated[str, Field(pattern=SIG_HEX)]
NoteHex = Annotated[str, Field(pattern=NOTE_HEX)]


class _Body(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class CameraKeyIn(_Body):
    camera_id: Hex32
    pq_public: Annotated[str, Field(pattern=PUB_HEX)]


class RowIn(_Body):
    seq: int = Field(ge=1, lt=I64)
    start_ms: int = Field(ge=0, lt=I64)
    duration_ms: int = Field(gt=0, lt=2**32)
    event_flag: int = Field(ge=0, le=2)
    sha256: Hex32
    k2a: Hex32


class BatchIn(_Body):
    camera_id: Hex32
    batch_no: int = Field(ge=1, lt=I64)
    root: Hex32
    batch_sig: SigHex
    rows: list[RowIn] = Field(min_length=1, max_length=record.MAX_ROWS)
    notes: list[NoteHex] = Field(min_length=1, max_length=record.MAX_ROWS)
    row_sigs: list[SigHex] = Field(min_length=1, max_length=record.MAX_ROWS)


class AlertIn(_Body):
    camera_id: Hex32
    t_ms: int = Field(ge=0, lt=I64)
    kind: str = Field(pattern=r"^[a-z0-9_-]{1,32}$")
    sig: SigHex


def _b(h: str) -> bytes:
    return bytes.fromhex(h[2:])


# --- live hub -----------------------------------------------------------------------------


class Hub:
    """Fan-out of alert and batch messages to WebSocket clients, bounded per client."""

    MAX_CLIENTS = 32
    QUEUE = 100

    def __init__(self):
        self._clients: set[asyncio.Queue] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind(self, loop: asyncio.AbstractEventLoop | None) -> None:
        self._loop = loop

    def publish(self, msg: dict) -> None:
        """Safe from any thread; dropped when the server is not running."""
        loop = self._loop
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(self._fanout, msg)
        except RuntimeError:  # loop already closed: shutting down
            pass

    def _fanout(self, msg: dict) -> None:
        for q in self._clients:
            if q.full():
                q.get_nowait()  # a slow client loses its oldest message, never blocks others
            q.put_nowait(msg)

    def subscribe(self) -> asyncio.Queue | None:
        if len(self._clients) >= self.MAX_CLIENTS:
            return None
        q: asyncio.Queue = asyncio.Queue(self.QUEUE)
        self._clients.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._clients.discard(q)


# --- body size gate -----------------------------------------------------------------------


class BodyLimit:
    """Refuse oversized bodies from Content-Length before anything is read.

    The HTTP server never delivers more than Content-Length bytes, so the header
    check bounds the body; chunked uploads (no length) are refused.
    """

    def __init__(self, app, upload_bytes: int):
        self.app, self.upload_bytes = app, upload_bytes
        self.uploads = 0  # in flight; only touched on the event loop

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] in ("GET", "HEAD", "OPTIONS"):
            await self.app(scope, receive, send)
            return
        headers = dict(scope["headers"])
        upload = scope["path"] in UPLOAD_PATHS
        limit = self.upload_bytes if upload else JSON_LIMIT
        length = headers.get(b"content-length", b"0")
        refuse = None
        if b"transfer-encoding" in headers:
            refuse = (411, "send a Content-Length")
        elif not (length.isascii() and length.isdigit()):
            refuse = (400, "bad Content-Length")
        elif int(length) > limit:
            refuse = (413, f"body larger than {limit} bytes")
        elif upload and self.uploads >= MAX_UPLOADS:
            refuse = (503, "too many uploads in progress; retry shortly")
        if refuse:
            resp = JSONResponse({"detail": refuse[1]}, status_code=refuse[0])
            await resp(scope, receive, send)
            return
        self.uploads += upload
        try:
            await self.app(scope, receive, send)
        finally:
            self.uploads -= upload


# --- helpers ------------------------------------------------------------------------------


class TooLarge(Exception):
    pass


def _save(src, dst_dir: str, cap: int) -> tuple[str, str]:
    """Copy an upload to a new temp file in dst_dir; returns (path, sha256)."""
    fd, path = tempfile.mkstemp(dir=dst_dir, suffix=".part")
    h, n = hashlib.sha256(), 0
    try:
        with os.fdopen(fd, "wb") as out:
            while chunk := src.read(MB):
                n += len(chunk)
                if n > cap:
                    raise TooLarge
                h.update(chunk)
                out.write(chunk)
        if n == 0:
            raise HTTPException(400, "empty file")
    except BaseException:
        os.unlink(path)
        raise
    return path, "0x" + h.hexdigest()


def _camera_hint(value: str) -> str:
    """A camera id (0x + 64 hex) or the camera's name, as configured on the edge."""
    v = value.strip()
    if len(v) == 66 and v[:2].lower() == "0x" and all(c in string.hexdigits for c in v[2:]):
        return "0x" + v[2:].lower()
    if not 1 <= len(v) <= CAMERA_NAME_MAX or not v.isprintable():
        raise HTTPException(400, f"camera must be a 0x camera id or a name of 1-{CAMERA_NAME_MAX}")
    return "0x" + record.camera_id(v).hex()


def _int_field(form, name: str, lo: int, hi: int, required: bool) -> int | None:
    v = form.get(name)
    if v is None or v == "":
        if required:
            raise HTTPException(400, f"{name} is required")
        return None
    if not isinstance(v, str) or not (v.isascii() and v.isdigit()) or not lo <= int(v) < hi:
        raise HTTPException(400, f"{name} must be an integer in [{lo}, {hi})")
    return int(v)


def _file_field(form) -> UploadFile:
    f = form.get("file")
    if not isinstance(f, UploadFile):
        raise HTTPException(400, "file is required")
    return f


def _keep_video(
    store: Store, src, videos_dir: str, cam: str, seq: int, want: str, cap: int
) -> None:
    """Save an uploaded segment as videos/<cam>/<seq>.mp4 if its sha256 is the recorded one."""
    cam_dir = os.path.join(videos_dir, cam)
    os.makedirs(cam_dir, exist_ok=True)
    try:
        tmp, sha = _save(src, cam_dir, cap)
    except TooLarge as e:
        raise HTTPException(413, "file too large") from e
    try:
        if sha != want:
            raise HTTPException(400, f"sha256 {sha} differs from the recorded {want}")
        final = os.path.join(cam_dir, f"{seq}.mp4")
        os.replace(tmp, final)  # same bytes as any earlier upload: replacing is idempotent
        store.put_video(cam, seq, final)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def verify_upload(
    store: Store,
    dep: record.Deployment,
    path: str,
    cam: str | None,
    from_ms: int | None,
    to_ms: int | None,
) -> dict:
    """Run the verification pipeline for one saved upload (blocking; call off the event loop).

    An exact SHA-256 hit is not decoded. Evidence is fetched per named row and kept only if
    it is still that row (every committed leaf field); one retry, else no trust.
    """
    sha = verify.sha256_file(path)
    exact = store.by_sha(sha)
    info = verify.FileInfo(sha, None, None, None) if exact else verify.inspect(path, sha)
    cands = None if exact or info.digest is None else store.candidates(cam, from_ms, to_ms)
    decision = verify.decide(info, exact, cands)
    evidence = {}
    named = decision.spans + decision.recording
    for c in dict.fromkeys(s.cand for s in named if s.cand is not None):
        for _ in range(2):
            ev = store.evidence(c)
            if verify.same_row(ev, c):
                evidence[c] = ev
                break
    return verify.report(info, decision, evidence, dep)


# --- the app ------------------------------------------------------------------------------


def create_app(cfg: Config) -> FastAPI:
    os.makedirs(cfg.data_dir, exist_ok=True)
    tmp_dir = os.path.join(cfg.data_dir, "tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)  # uploads cut off by a crash
    os.makedirs(tmp_dir)
    videos_dir = os.path.join(cfg.data_dir, "videos")
    for part in glob.glob(os.path.join(videos_dir, "*", "*.part")):  # cut off by a crash
        os.unlink(part)
    upload_cap = cfg.max_upload_mb * MB
    dep = record.Deployment.of(cfg.chain_id, cfg.contract)
    store = Store(os.path.join(cfg.data_dir, "server.sqlite3"))
    hub = Hub()
    w3 = Web3(Web3.HTTPProvider(cfg.rpc_url, request_kwargs={"timeout": 10}))
    indexer = Indexer(
        store, w3, cfg.contract, cfg.chain_id, cfg.confirmations, cfg.start_block, hub.publish
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        hub.bind(asyncio.get_running_loop())
        stop = threading.Event()
        t = threading.Thread(target=indexer.run, args=(stop, cfg.poll_s), name="indexer")
        t.start()
        try:
            yield
        finally:
            stop.set()
            await run_in_threadpool(t.join)  # bounded: every RPC call has a timeout
            hub.bind(None)
            store.close()

    app = FastAPI(title="K2A verification server", lifespan=lifespan)
    app.state.store, app.state.hub, app.state.indexer, app.state.dep = store, hub, indexer, dep
    app.add_middleware(BodyLimit, upload_bytes=upload_cap + MULTIPART_OVERHEAD)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[cfg.frontend_origin],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    def need_key(cam: str, status: int) -> bytes:
        """The camera's backed-up key, only while it matches the current on-chain pqKeyHash."""
        key, onchain = store.camera_key(cam), store.camera(cam)
        if key is None or onchain is None:
            raise HTTPException(status, "camera key not backed up yet")
        if "0x" + record.pq_key_hash(key).hex() != onchain["pq_key_hash"]:
            raise HTTPException(status, "backed-up key is not the camera's current key; re-send it")
        return key

    @app.post("/api/backup/camera")
    def backup_camera(body: CameraKeyIn):
        onchain = store.camera(body.camera_id)
        if onchain is None:
            raise HTTPException(409, "camera not indexed yet; retry later")
        pub = _b(body.pq_public)
        if "0x" + record.pq_key_hash(pub).hex() != onchain["pq_key_hash"]:
            raise HTTPException(400, "keccak256(pq_public) differs from the on-chain pqKeyHash")
        store.put_camera_key(body.camera_id, pub)
        return {"ok": True}

    @app.post("/api/backup/batch")
    def backup_batch(body: BatchIn):
        if not len(body.rows) == len(body.row_sigs) == len(body.notes):
            raise HTTPException(400, "rows, notes and row_sigs differ in length")
        pub = need_key(body.camera_id, 409)
        cam = _b(body.camera_id)
        try:
            rows = [record.Row(**r.model_dump()) for r in body.rows]
        except ValueError as e:
            raise HTTPException(400, f"bad row: {e}") from e
        if any(r.seq != rows[0].seq + i for i, r in enumerate(rows)):
            raise HTTPException(400, "row seqs must be consecutive")
        root = _b(body.root)
        if record.merkle_root([record.leaf(cam, r) for r in rows]) != root:
            raise HTTPException(400, "rows do not hash to root")
        sig, notes = _b(body.batch_sig), [_b(n) for n in body.notes]
        if not record.verify_batch(pub, sig, dep, cam, body.batch_no, root, notes):
            raise HTTPException(401, "batch signature does not verify")
        row_sigs = [_b(s) for s in body.row_sigs]
        for r, n, s in zip(rows, notes, row_sigs, strict=True):
            if not record.verify_row(pub, s, dep, cam, r, n):
                raise HTTPException(401, f"row {r.seq} signature does not verify")
        try:
            store.put_backup_batch(
                body.camera_id, body.batch_no, body.root, sig, rows, notes, row_sigs
            )
        except Conflict as e:
            raise HTTPException(409, str(e)) from e
        return {"ok": True}

    @app.post("/api/backup/video")
    async def backup_video(request: Request):
        async with request.form(max_files=1, max_fields=2, max_part_size=1024) as form:
            cam = form.get("camera_id")
            if not isinstance(cam, str) or len(cam) != 66 or not cam.startswith("0x"):
                raise HTTPException(400, "camera_id must be 0x + 64 lowercase hex")
            if cam != cam.lower() or not all(c in "0123456789abcdef" for c in cam[2:]):
                raise HTTPException(400, "camera_id must be 0x + 64 lowercase hex")
            seq = _int_field(form, "seq", 1, I64, required=True)
            upload = _file_field(form)
            want = await run_in_threadpool(store.segment_sha, cam, seq)
            if want is None:
                raise HTTPException(409, f"segment {seq} not known yet; back up its batch first")
            await run_in_threadpool(
                _keep_video, store, upload.file, videos_dir, cam, seq, want, upload_cap
            )
        return {"ok": True}

    last_alert: dict[str, int] = {}  # newest accepted t_ms per camera; only keyed cameras get in
    alert_lock = threading.Lock()

    @app.post("/api/alert")
    def alert(body: AlertIn):  # plain def: the key lookup and ML-DSA check run off the loop
        pub = need_key(body.camera_id, 401)
        if abs(time.time() * 1000 - body.t_ms) > ALERT_WINDOW_MS:
            raise HTTPException(401, "alert time is outside the accepted window")
        cam = _b(body.camera_id)
        if not record.verify_alert(pub, _b(body.sig), dep, cam, body.t_ms, body.kind):
            raise HTTPException(401, "alert signature does not verify")
        with alert_lock:  # the edge sends alerts in time order, so a replay is never newer
            if body.t_ms <= last_alert.get(body.camera_id, -1):
                raise HTTPException(409, "alert already received (replay)")
            last_alert[body.camera_id] = body.t_ms
        hub.publish(
            {"type": "alert", "camera_id": body.camera_id, "t_ms": body.t_ms, "kind": body.kind}
        )
        return {"ok": True}

    @app.post("/api/verify")
    async def verify_file(request: Request):
        async with request.form(max_files=1, max_fields=3, max_part_size=1024) as form:
            cam = form.get("camera")
            if cam is not None and not isinstance(cam, str):
                raise HTTPException(400, "camera must be a text field")
            cam = _camera_hint(cam) if cam else None
            from_ms = _int_field(form, "from_ms", 0, I64, required=False)
            to_ms = _int_field(form, "to_ms", 0, I64, required=False)
            if from_ms is not None and to_ms is not None and from_ms >= to_ms:
                raise HTTPException(400, "from_ms must be before to_ms")
            upload = _file_field(form)
            try:
                path, _ = await run_in_threadpool(_save, upload.file, tmp_dir, upload_cap)
            except TooLarge as e:
                raise HTTPException(413, "file too large") from e
        try:
            return await run_in_threadpool(verify_upload, store, dep, path, cam, from_ms, to_ms)
        except verify.NotVideo as e:
            raise HTTPException(422, str(e)) from e
        finally:
            await run_in_threadpool(os.unlink, path)

    @app.get("/api/chain")
    def chain(limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0, le=10**9)) -> dict:
        now = time.time()
        out = []
        for c in store.cameras():
            cam = c["camera_id"]
            last = store.batches(cam, 1, 0)
            expected = last_seal = silent = None
            if last:
                # Expected time between seals, from the last batch's size; read-time, no timer.
                expected = last[0]["row_count"] * SEGMENT_S + SILENCE_SLACK_S
                last_seal = last[0]["sealed_at"]
                silent = c["active"] and now - last_seal > 2 * expected
            out.append(
                c
                | {
                    "key_backed_up": store.camera_key(cam) is not None,
                    "last_seal_at": last_seal,
                    "expected_interval_s": expected,
                    "silent": silent,
                    "batches": store.batches(cam, limit, offset),
                    "gaps": store.gaps(cam, limit),
                    "late_seals": store.late_seals(cam, LATE_SLACK_MS, limit),
                }
            )
        return {"now": round(now, 3), "limit": limit, "offset": offset, "cameras": out}

    @app.get("/api/health")
    def health() -> dict:
        cur = store.cursor()
        try:
            head, error = indexer.head(), indexer.error
        except Exception as e:  # RPC unreachable: report it, stay up
            head, error = None, f"{type(e).__name__}: {e}"
        return {
            "cursor": cur.block if cur else None,
            "head": head,
            "confirmations": cfg.confirmations,
            "index_error": error,
        }

    @app.websocket("/api/live")
    async def live(ws: WebSocket):
        q = hub.subscribe()
        if q is None:
            await ws.close(code=1013)  # try again later: too many clients
            return
        sender = None
        try:  # from here on the slot is always given back, even if the handshake fails
            await ws.accept()

            async def pump():
                while True:
                    await ws.send_json(await q.get())

            sender = asyncio.create_task(pump())
            # Clients only listen; reading is how a disconnect is noticed.
            while (await ws.receive())["type"] != "websocket.disconnect":
                pass
        finally:
            hub.unsubscribe(q)
            if sender is not None:
                sender.cancel()
                await asyncio.gather(sender, return_exceptions=True)

    return app

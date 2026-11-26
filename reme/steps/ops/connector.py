"""Cloud-side ops connector: any client can connect at any time.

The cloud instance stays a normal ReMe HTTP service; this module turns it into
a connector by subclassing the HTTP service and adding:

- ``WS /ops/connector`` — a persistent session: the client says ``hello``, the
  cloud answers ``welcome`` (carrying the ledger head ``latest_seq`` /
  ``latest_event_id``), then the cloud pushes ``muscle.updated`` events (each
  stamped with its ledger ``seq``) the moment promotion happens, and accepts
  ``usage.delta`` records any time.
- reconnect catch-up (Apiary §4.1 — recovery from the record): a client
  holding a cursor sends ``replay{since_seq}`` and gets ONE ``replay.batch``
  frame of the broadcast frames after that seq, in order; a cursor ahead of
  the ledger (cleared log / foreign cursor) gets ``replay.reset`` — the
  client then full-syncs over HTTP and re-baselines. Full-sync-on-welcome
  stays as the second layer for cursor-less clients.
- ``GET /ops/devices`` — presence: which clients are connected right now.

Disconnection is a normal state, not an error: offline clients catch up on
their next connection (the ``welcome`` event makes the client reconcile) or
through the scheduled sync jobs. Everything here is additive — dropping back
to the plain ``http`` service backend removes the connector entirely.
"""

import asyncio
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import WebSocket, WebSocketDisconnect

from ...components.service.http_service import HttpService
from ...components import R
from ...utils import get_logger

if TYPE_CHECKING:
    from ...application import Application

PROTOCOL_VERSION = 1

# Event log schema (Apiary §4.1: the durable log must survive crashes *and*
# version skew). v1 = every appended line carries ``schema_version`` plus a
# monotonic ``seq`` (append-time max+1) — the seq is the cursor coordinate for
# interval replay, instead of scanning event_ids linearly. Lines written
# before v1 (no ``schema_version``) are v0 and are migrated on read by
# :func:`migrate_event`.
EVENT_SCHEMA_VERSION = 1


def event_id(payload: dict) -> str:
    """Deterministic frame identity (Apiary-style exactly-once key)."""
    material = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:24]


class EventLedger:
    """Append-only connector event log with duplicate detection.

    Every delivered frame is appended to ``metadata/ops_events/events.jsonl``
    (the operational log IS the data — Apiary); ``seen`` backs the usage.delta
    dedup so a retried frame is acked but not double-ingested. Domain events
    (``record_event``) extend the same idempotency to the ops domain layer
    with their own seen-set, so a retried ``emit_domain_event`` appends
    nothing and domain ids never alias the usage.delta dedup.
    """

    def __init__(self, workspace, metadata_dir: str):
        self.workspace = Path(workspace)
        self.metadata_dir = str(metadata_dir)
        self.dir = self.workspace / metadata_dir / "ops_events"
        self.log_path = self.dir / "events.jsonl"
        self.seen_path = self.dir / "seen_ids.json"
        self.seen_events_path = self.dir / "seen_domain_ids.json"
        self._seen: set[str] | None = None
        self._seen_events: set[str] | None = None
        self._next_seq_cache: int | None = None

    def _load_seen(self) -> set[str]:
        if self._seen is None:
            try:
                data = json.loads(self.seen_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                data = []
            self._seen = {str(item) for item in data} if isinstance(data, list) else set()
        return self._seen

    def _load_event_seen(self) -> set[str]:
        if self._seen_events is None:
            try:
                data = json.loads(self.seen_events_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                data = []
            self._seen_events = {str(item) for item in data} if isinstance(data, list) else set()
        return self._seen_events

    def is_duplicate(self, identifier: str) -> bool:
        return identifier in self._load_seen()

    def is_event_duplicate(self, identifier: str) -> bool:
        return identifier in self._load_event_seen()

    def read_frames(self) -> list[dict]:
        """All ledger frames (v0 migrated), corrupt lines skipped, file order."""
        return read_events(self.workspace, self.metadata_dir)["events"]

    def latest_frame(self) -> dict | None:
        """Highest-seq frame — the welcome cursor hint; None when empty."""
        return max(self.read_frames(), key=lambda frame: frame.get("seq") or 0, default=None)

    def _scan_seq_state(self) -> tuple[int, int]:
        """(max stored seq, parseable entry count) of the log, for next-seq."""
        try:
            raw_lines = self.log_path.read_text(encoding="utf-8").splitlines()
        except (OSError, ValueError):
            return 0, 0
        max_seq = 0
        entries = 0
        for line in raw_lines:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            entries += 1
            if isinstance(entry, dict):
                seq = entry.get("seq")
                if isinstance(seq, int) and not isinstance(seq, bool) and seq > max_seq:
                    max_seq = seq
        return max_seq, entries

    def _next_seq(self) -> int:
        """Next append seq: max+1 over stored seqs *and* v0 virtual seqs.

        ``read_events`` grants pre-versioning (v0) lines virtual file-line-order
        seqs, so a legacy log of N entries already occupies seqs 1..N on read;
        appends must continue beyond that virtual max or the log would stop
        being monotonic for cursor replay (round-4 coordinate).
        """
        if self._next_seq_cache is None:
            max_seq, entries = self._scan_seq_state()
            self._next_seq_cache = max(max_seq, entries) + 1
        value = self._next_seq_cache
        self._next_seq_cache = value + 1
        return value

    def record(self, identifier: str, payload: dict) -> int:
        """Log the frame and remember its id; returns the assigned seq.

        The seq rides the wire (broadcast re-attaches it) so clients advance
        their replay cursor on live pushes, not only on reconnect batches.
        """
        seen = self._load_seen()
        seen.add(identifier)
        if len(seen) > 4096:
            self._seen = set(sorted(seen)[-2048:])
        self.dir.mkdir(parents=True, exist_ok=True)
        self.seen_path.write_text(json.dumps(sorted(self._seen), ensure_ascii=False), encoding="utf-8")
        seq = self._next_seq()
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "event_id": identifier,
                "ts": now_iso(),
                "schema_version": EVENT_SCHEMA_VERSION,
                "seq": seq,
                **payload,
            }, ensure_ascii=False) + "\n")
        return seq

    def record_event(self, identifier: str, payload: dict) -> int:
        """Log one domain event exactly once; returns the seq (new event) or -1 (duplicate).

        First sight appends ``{"event_id", "ts", "schema_version", "seq",
        "kind", ...payload}`` to the same ``events.jsonl``; a retried
        identifier appends nothing (the domain layer inherits the frame-level
        exactly-once semantics).
        """
        seen = self._load_event_seen()
        if identifier in seen:
            return -1
        seen.add(identifier)
        if len(seen) > 4096:
            self._seen_events = set(sorted(seen)[-2048:])
        self.dir.mkdir(parents=True, exist_ok=True)
        self.seen_events_path.write_text(json.dumps(sorted(self._seen_events), ensure_ascii=False), encoding="utf-8")
        seq = self._next_seq()
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "event_id": identifier,
                "ts": now_iso(),
                "schema_version": EVENT_SCHEMA_VERSION,
                "seq": seq,
                **payload,
            }, ensure_ascii=False) + "\n")
        return seq


def now_iso() -> str:
    """Timestamp for presence and event payloads."""
    return dt.datetime.now().isoformat(timespec="seconds")


class Connection:
    """One live client session tracked by the registry."""

    def __init__(self, device_id: str, websocket: WebSocket, meta: dict | None = None):
        self.device_id = device_id
        self.websocket = websocket
        self.meta = dict(meta or {})
        self.connected_at = now_iso()
        self.last_seen = self.connected_at
        self.messages_in = 0
        self.events_out = 0

    def touch(self) -> None:
        self.last_seen = now_iso()
        self.messages_in += 1

    def snapshot(self) -> dict:
        """Presence view for ``/ops/devices``; never exposes transport objects."""
        return {
            "device_id": self.device_id,
            "connected_at": self.connected_at,
            "last_seen": self.last_seen,
            "messages_in": self.messages_in,
            "events_out": self.events_out,
            **self.meta,
        }


class ConnectorRegistry:
    """Thread-light registry of live client sessions on the cloud side."""

    def __init__(self, event_ledger: "EventLedger | None" = None):
        self._connections: dict[str, Connection] = {}
        self._lock = asyncio.Lock()
        self.event_ledger = event_ledger

    @property
    def device_ids(self) -> list[str]:
        return list(self._connections)

    def count(self) -> int:
        return len(self._connections)

    async def register(self, websocket: WebSocket, device_id: str, meta: dict | None = None) -> Connection:
        """Accept a client; a reconnecting device replaces its stale session."""
        async with self._lock:
            stale = self._connections.get(device_id)
            if stale is not None:
                try:
                    await stale.websocket.close(code=4002, reason="replaced by a newer session")
                except Exception:  # noqa: BLE001 - the stale socket may already be gone
                    pass
            connection = Connection(device_id, websocket, meta)
            self._connections[device_id] = connection
            return connection

    async def unregister(self, device_id: str, websocket: WebSocket | None = None) -> None:
        """Drop a session; a replaced session must not unregister its successor."""
        async with self._lock:
            current = self._connections.get(device_id)
            if current is None:
                return
            if websocket is not None and current.websocket is not websocket:
                return
            self._connections.pop(device_id, None)

    async def broadcast(self, payload: dict, exclude: set[str] | None = None) -> int:
        """Send one event to every live client; dead sockets are pruned.

        Each broadcast gets a deterministic ``event_id`` and is written to the
        durable event ledger (Apiary: the operational log is the data); the
        ledger-assigned ``seq`` rides the wire so clients advance their replay
        cursor on live pushes too.
        """
        seq = None
        if self.event_ledger is not None:
            if not payload.get("event_id"):
                payload = {**payload, "event_id": event_id(payload)}
            seq = self.event_ledger.record(str(payload.get("event_id")), {"kind": "broadcast", **payload})
        if seq is not None:
            payload = {**payload, "seq": seq}
        delivered = 0
        message = json.dumps(payload, ensure_ascii=False)
        async with self._lock:
            targets = [c for device_id, c in self._connections.items() if device_id not in (exclude or set())]
        for connection in targets:
            try:
                await connection.websocket.send_text(message)
                connection.events_out += 1
                delivered += 1
            except Exception:  # noqa: BLE001 - a dead socket must not break others
                await self.unregister(connection.device_id)
        return delivered

    def snapshot(self) -> list[dict]:
        """Presence list, newest activity first."""
        connections = sorted(self._connections.values(), key=lambda c: c.last_seen, reverse=True)
        return [connection.snapshot() for connection in connections]


def get_connector_registry(app_context) -> "ConnectorRegistry | None":
    """Return the cloud connector registry when this process hosts one."""
    service = getattr(app_context, "service", None)
    if isinstance(service, OpsConnectorService):
        return service.connector_registry
    return None


def get_service_event_ledger(app_context) -> "EventLedger | None":
    """The process-local ledger when this instance hosts an ops_http connector.

    ``None`` until the service finalized (or on a plain ``http`` backend) —
    callers fall back to :func:`get_plain_event_ledger` so the unified log
    never depends on the connector being attached.
    """
    if app_context is None:
        return None
    registry = get_connector_registry(app_context)
    if registry is not None:
        return registry.event_ledger
    return None


def get_plain_event_ledger(app_context) -> "EventLedger | None":
    """Fallback ledger on the identical workspace path for plain http backends.

    Dropping back to the plain ``http`` service removes the connector (module
    header) but must not remove the ops event log: the fallback points at the
    same ``metadata/ops_events/events.jsonl`` the service ledger uses, so the
    two backends produce one continuous, replayable log per workspace.
    ``None`` when no workspace is resolvable (nothing to write into).
    """
    if app_context is None:
        return None
    config = getattr(app_context, "app_config", None)
    workspace = str(getattr(config, "workspace_dir", "") or "").strip()
    metadata_dir = str(getattr(config, "metadata_dir", "") or "metadata")
    if not workspace:
        return None
    try:
        return EventLedger(workspace, metadata_dir)
    except OSError:
        return None


def emit_domain_event(app_context, kind: str, payload: dict) -> dict:
    """Append one domain event to the unified ops event log; degrade loudly.

    The operational log IS the data (Apiary §5): every domain mutation of the
    ops loop — promote / ideal.update / demote / policy.deploy /
    ranking.calibrate — lands in the same workspace events.jsonl whether the
    process hosts the ops_http connector ledger or fell back to plain http.
    Identity is the deterministic ``event_id`` of ``{kind, **payload}``, so a
    retried emit appends nothing (exactly-once per occurrence; callers make
    occurrences distinguishable by carrying their own ts/score fields).

    Failure is a *loud* drop, never silent: when no ledger is reachable or the
    write fails, a warning is logged and the returned status tells the caller
    to annotate its response ``metadata["events_dropped"]``.

    Returns ``{"logged": bool, "reason": str}`` (reason empty when logged).
    """
    logger = get_logger()
    body = {"kind": str(kind or "").strip(), **(payload or {})}
    identifier = event_id(body)
    ledger = get_service_event_ledger(app_context) or get_plain_event_ledger(app_context)
    if ledger is None:
        logger.warning(f"[ops_event_log] dropped (no ledger/workspace): kind={kind} event_id={identifier}")
        return {"logged": False, "reason": "no event ledger (workspace unavailable)"}
    try:
        ledger.record_event(identifier, body)
    except Exception as exc:  # noqa: BLE001 - a log failure must never break the op itself
        logger.warning(
            f"[ops_event_log] dropped (ledger write failed): kind={kind} event_id={identifier}: "
            f"{type(exc).__name__}: {exc}",
        )
        return {"logged": False, "reason": f"{type(exc).__name__}: {exc}"}
    return {"logged": True, "reason": ""}


def migrate_event(raw, seq: int) -> "dict | None":
    """Normalize one logged frame to the current event schema; None = quarantine.

    v0 frames (pre-versioning lines: no ``schema_version``) are stamped with
    the current version and a file-line-order ``seq``, so round-1-era logs
    migrate into v1 without a rewrite (read-time migration, append-only file).
    v1 frames pass through — a hand-edited v1 line missing its ``seq`` is
    filled the same way. Anything claiming a different ``schema_version``
    returns ``None``: the reader quarantines it instead of crashing (Apiary
    §4.1 — a forward-versioned writer must not blind the reader).
    """
    if not isinstance(raw, dict):
        return None
    version = raw.get("schema_version")
    if version == EVENT_SCHEMA_VERSION and isinstance(raw.get("seq"), int) and not isinstance(raw.get("seq"), bool):
        return raw
    if version is not None and version != EVENT_SCHEMA_VERSION:
        return None
    # v0 (or v1 missing its seq): stamp the version and the line-order seq.
    return {"schema_version": EVENT_SCHEMA_VERSION, "seq": seq, **raw}


def read_events(workspace, metadata_dir: str = "metadata") -> dict:
    """Parse the unified event log: ``{"events": [...], "quarantined": [...]}``.

    The log is the rebuild source for downstream views and audits, so a torn
    line (crash mid-append) is skipped as before, v0 frames are migrated to
    the current schema (seq by file line order — the round-4 cursor
    coordinate), and unknown-version frames land in ``quarantined`` while the
    rest of the log is returned normally.
    """
    try:
        raw_lines = EventLedger(workspace, metadata_dir).log_path.read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        return {"events": [], "quarantined": []}
    events: list[dict] = []
    quarantined: list = []
    for line in raw_lines:
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        migrated = migrate_event(entry, len(events) + len(quarantined) + 1)
        if migrated is None:
            quarantined.append(entry)
        else:
            events.append(migrated)
    return {"events": events, "quarantined": quarantined}


def read_domain_events(workspace, metadata_dir: str = "metadata") -> list[dict]:
    """Events-only view of :func:`read_events` (quarantined frames excluded)."""
    return read_events(workspace, metadata_dir)["events"]


def safe_seq(value) -> int:
    """Best-effort non-negative int for protocol seq fields (0 for garbage)."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return 0


def replay_events(frames: list[dict], since_seq: int) -> list[dict]:
    """Broadcast-class frames after the cursor, in seq order — one batch.

    Only live-push events (``kind: broadcast``, today always muscle.updated)
    are replayed to clients; domain events (promote / ideal.update / ...) are
    the cloud state log and never travel as pushes.
    """
    return sorted(
        (
            frame
            for frame in frames
            if frame.get("kind") == "broadcast"
            and isinstance(frame.get("seq"), int)
            and not isinstance(frame.get("seq"), bool)
            and frame["seq"] > since_seq
        ),
        key=lambda frame: frame["seq"],
    )


async def broadcast_muscle_update(step, paths: list[str], *, reason: str = "promoted") -> None:
    """Push a muscle-updated event to every connected client; failure-safe."""
    registry = get_connector_registry(step.app_context) if step.app_context is not None else None
    if registry is None or not paths:
        return
    try:
        delivered = await registry.broadcast(
            {"type": "muscle.updated", "paths": list(paths), "reason": reason, "ts": now_iso()},
        )
        if delivered:
            step.logger.info(f"[{step.name}] muscle.updated broadcast to {delivered} client(s): {paths}")
    except Exception as exc:  # noqa: BLE001 - push failures never break promotion
        step.logger.warning(f"[{step.name}] muscle.updated broadcast failed: {type(exc).__name__}: {exc}")


@R.register("ops_http")
class OpsConnectorService(HttpService):
    """Standard ReMe HTTP service plus the ops connector WebSocket endpoint."""

    def __init__(self, connector_path: str = "/ops/connector", devices_path: str = "/ops/devices", **kwargs):
        super().__init__(**kwargs)
        self.connector_path = connector_path.rstrip("/") or "/ops/connector"
        self.devices_path = devices_path.rstrip("/") or "/ops/devices"
        self.connector_registry = ConnectorRegistry()
        self.event_ledger: EventLedger | None = None

    def finalize_service(self, app: "Application") -> None:  # noqa: F821 - typing only
        """Attach connector routes before the SPA catch-all is mounted."""
        app_config = app.context.app_config
        self.event_ledger = EventLedger(app_config.workspace_dir, str(app_config.metadata_dir))
        self.connector_registry.event_ledger = self.event_ledger

        async def devices():
            return {"success": True, "answer": f"{self.connector_registry.count()} client(s) connected", "metadata": {"devices": self.connector_registry.snapshot()}}

        async def connector_session(websocket: WebSocket):
            await self._connector_session(websocket, app)

        # Registered ahead of super()'s SPA catch-all so exact paths win.
        self.service.add_api_websocket_route(self.connector_path, connector_session)
        self.service.get(self.devices_path)(devices)
        super().finalize_service(app)

    async def _connector_session(self, websocket: WebSocket, app) -> None:  # noqa: F821 - typing only
        """One client session: hello -> welcome, then events and deltas."""
        await websocket.accept()
        try:
            raw = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
            hello = json.loads(raw)
        except Exception as exc:  # noqa: BLE001 - no valid hello in time
            await websocket.close(code=4001, reason=f"hello expected: {type(exc).__name__}")
            return
        device_id = str(hello.get("device_id") or "").strip()
        if not device_id:
            await websocket.close(code=4001, reason="device_id required")
            return
        meta = {"capabilities": hello.get("capabilities") or [], "protocol": hello.get("protocol") or PROTOCOL_VERSION}
        connection = await self.connector_registry.register(websocket, device_id, meta)
        head = self.event_ledger.latest_frame() if self.event_ledger is not None else None
        await websocket.send_text(json.dumps({
            "type": "welcome",
            "device_id": device_id,
            "protocol": PROTOCOL_VERSION,
            "hint": "reconcile now; muscle.updated events will follow",
            "latest_seq": safe_seq((head or {}).get("seq")),
            "latest_event_id": str((head or {}).get("event_id") or ""),
        }))
        try:
            while True:
                raw = await websocket.receive_text()
                connection.touch()
                try:
                    message = json.loads(raw)
                except json.JSONDecodeError:
                    await websocket.send_text(json.dumps({"type": "error", "error": "message must be JSON"}))
                    continue
                mtype = str(message.get("type") or "").strip()
                if mtype == "ping":
                    await websocket.send_text(json.dumps({"type": "pong", "ts": now_iso()}))
                elif mtype == "usage.delta":
                    await self._ingest_usage(app, websocket, device_id, message)
                elif mtype == "replay":
                    await self._replay_events(websocket, message)
                elif mtype == "bye":
                    break
                else:
                    await websocket.send_text(json.dumps({"type": "error", "error": f"unknown type {mtype!r}"}))
        except WebSocketDisconnect:
            pass
        except Exception as exc:  # noqa: BLE001 - a broken session is a disconnect
            connection_meta = {"last_error": f"{type(exc).__name__}: {exc}"}
            connection.meta.update(connection_meta)
        finally:
            await self.connector_registry.unregister(device_id, websocket)

    async def _replay_events(self, websocket: WebSocket, message: dict) -> None:
        """Answer one client ``replay{since_seq}`` with a single batch/reset frame.

        The client cursor ``{seq, event_id}`` names its last processed event.
        A ``since_seq`` ahead of the ledger (cursor restored from elsewhere,
        or the log cleared) means the incremental window no longer exists:
        ``replay.reset`` tells the client to full-sync over HTTP and
        re-baseline on the returned head. Otherwise ONE ``replay.batch``
        frame carries every broadcast-class frame after the cursor in seq
        order — the client reconciles once at its end, never per event.
        """
        since_seq = safe_seq(message.get("since_seq"))
        frames = self.event_ledger.read_frames() if self.event_ledger is not None else []
        latest = max((frame.get("seq") or 0) for frame in frames) if frames else 0
        if since_seq > latest:
            head = max(frames, key=lambda frame: frame.get("seq") or 0, default=None)
            await websocket.send_text(json.dumps({
                "type": "replay.reset",
                "reason": "cursor ahead of ledger",
                "latest_seq": latest,
                "latest_event_id": str((head or {}).get("event_id") or ""),
            }, ensure_ascii=False))
            return
        await websocket.send_text(json.dumps({
            "type": "replay.batch",
            "since_seq": since_seq,
            "latest_seq": latest,
            "events": replay_events(frames, since_seq),
        }, ensure_ascii=False))

    async def _ingest_usage(self, app, websocket: WebSocket, device_id: str, message: dict) -> None:
        """Run the usage ingest job in-process; fast-track judge follows inside it.

        Idempotent: a retried frame (same explicit or derived event_id) is
        acked as a duplicate without double-ingesting its records.
        """
        records = message.get("records")
        job = app.context.jobs.get("ops_usage_ingest")
        if job is None:
            await websocket.send_text(json.dumps({"type": "error", "error": "ops_usage_ingest job not available"}))
            return
        if not isinstance(records, list):
            await websocket.send_text(json.dumps({"type": "error", "error": "records must be a list"}))
            return
        identifier = str(message.get("event_id") or "") or event_id({"device": device_id, "records": records})
        if self.event_ledger is not None and self.event_ledger.is_duplicate(identifier):
            await websocket.send_text(json.dumps({
                "type": "usage.acked",
                "duplicate": True,
                "event_id": identifier,
                "accepted": 0,
                "success": True,
            }))
            return
        response = await job(records=records, source_device=device_id)
        if self.event_ledger is not None:
            self.event_ledger.record(identifier, {"kind": "usage.delta", "device": device_id, "records": len(records)})
        await websocket.send_text(json.dumps({
            "type": "usage.acked",
            "event_id": identifier,
            "accepted": (response.metadata.get("usage_ingest") or {}).get("accepted", 0),
            "fast_track_candidates": (response.metadata.get("usage_ingest") or {}).get("fast_track_candidates", []),
            "success": response.success,
        }))

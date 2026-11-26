"""Edge-side connector client: stay connected to the cloud, react in real time.

One background job keeps a WebSocket session open to the cloud connector:

- on connect it says ``hello``; the cloud answers ``welcome`` carrying the
  ledger head (``latest_seq`` / ``latest_event_id``). A client without a
  cursor (first session) full-syncs via ``ops_muscle_sync`` and baselines its
  cursor on the head; a client with a cursor asks for the incremental layer:
  ``replay{since_seq}``;
- ``replay.batch`` — ONE frame of the events after the cursor, in seq order.
  The client absorbs them (duplicates by event_id / stale seq suppressed),
  persists the cursor once, and reconciles exactly once at batch end — N
  events must not stack N full syncs;
- ``replay.reset`` — the incremental window is gone (ledger cleared or the
  cursor is ahead of it): the client falls back to the full HTTP sync and
  re-baselines its cursor on the returned head;
- live ``muscle.updated`` events (each stamped with its ledger ``seq``)
  advance the cursor and reconcile per event — a promotion reaches the edge
  within seconds instead of waiting for the nightly cron;
- ``ping``/``pong`` keeps the session alive through NATs and proxies;
- disconnection is normal: the job exits, and the BackgroundJob supervisor
  reconnects with capped exponential backoff. The scheduled sync jobs remain
  as the fallback path, so the connector is pure acceleration.

Any other client can implement the same protocol
(``hello``/``welcome``/``replay``/``replay.batch``/``replay.reset``/
``usage.delta``/``muscle.updated``) and connect at any time — see
``GET /ops/devices`` on the cloud for live presence.
"""

import asyncio
import json
import os
import platform
from pathlib import Path

from ...components import R
from ...components.job.background_job import BackgroundJob
from .connector import PROTOCOL_VERSION, safe_seq
from .multi_objective import atomic_write_text

PING_TYPE = "ping"


def default_device_id() -> str:
    """A stable-enough client identity without extra configuration."""
    return os.getenv("OPS_DEVICE_ID") or f"{platform.node() or 'edge'}"


def cursor_path(workspace, metadata_dir: str = "metadata") -> Path:
    """Workspace path of the replay cursor ``{seq, event_id}``."""
    return Path(workspace) / metadata_dir / "ops_connector" / "cursor.json"


def load_cursor(path: Path) -> dict:
    """Tolerant cursor read; corrupt/absent returns {} (full-sync fallback)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    seq = data.get("seq") if isinstance(data, dict) else None
    if not isinstance(seq, int) or isinstance(seq, bool) or seq < 0:
        return {}
    return {"seq": seq, "event_id": str(data.get("event_id") or "")}


def save_cursor(path: Path, seq: int, event_id: str) -> dict:
    """Persist ``{seq, event_id}`` atomically; returns the cursor."""
    cursor = {"seq": safe_seq(seq), "event_id": str(event_id or "")}
    atomic_write_text(path, json.dumps(cursor, ensure_ascii=False))
    return cursor


def absorb_batch(events: list, cursor: dict) -> tuple[list[dict], dict]:
    """Filter a replay batch down to genuinely new events, in order.

    An event is skipped when it carries no usable ``{event_id, seq}``, when
    its ``event_id`` equals the cursor's (already processed), when the same
    ``event_id`` repeats within the batch (re-broadcasts share a
    deterministic id), or when its ``seq`` is not ahead of the cursor. The
    returned cursor names the last accepted event.
    """
    accepted: list[dict] = []
    last_seq = safe_seq(cursor.get("seq"))
    last_event_id = str(cursor.get("event_id") or "")
    seen: set[str] = set()
    for event in events:
        if not isinstance(event, dict):
            continue
        event_id = str(event.get("event_id") or "")
        seq = event.get("seq")
        if not event_id or not isinstance(seq, int) or isinstance(seq, bool):
            continue
        if event_id == last_event_id or event_id in seen or seq <= last_seq:
            continue
        seen.add(event_id)
        accepted.append(event)
        last_seq = seq
        last_event_id = event_id
    return accepted, {"seq": last_seq, "event_id": last_event_id}


@R.register("ops_connector")
class OpsConnectorJob(BackgroundJob):
    """Persistent connector session to the cloud; the supervisor reconnects."""

    def __init__(
        self,
        cloud_host: str = "127.0.0.1",
        cloud_port: int = 2444,
        device_id: str = "",
        connector_path: str = "/ops/connector",
        ping_interval: float = 30.0,
        connect_timeout: float = 10.0,
        sync_job: str = "ops_muscle_sync",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.cloud_host = cloud_host
        self.cloud_port = cloud_port
        self.device_id = device_id or default_device_id()
        self.connector_path = connector_path.rstrip("/")
        self.ping_interval = ping_interval
        self.connect_timeout = connect_timeout
        self.sync_job = sync_job

    async def _reconcile(self, reason: str) -> None:
        """Run the sync job once; failures are logged, never fatal here."""
        job = self.app_context.jobs.get(self.sync_job) if self.app_context is not None else None
        if job is None:
            self.logger.warning(f"[{self.name}] sync job '{self.sync_job}' not found; cannot reconcile ({reason})")
            return
        try:
            response = await job()
            self.logger.info(f"[{self.name}] reconcile ({reason}): {response.answer}")
        except Exception as exc:  # noqa: BLE001 - a failed reconcile is retried by cron
            self.logger.warning(f"[{self.name}] reconcile ({reason}) failed: {type(exc).__name__}: {exc}")

    async def __call__(self, **kwargs):
        """Serve one session until it drops; the supervisor reconnects us."""
        try:
            import websockets
        except ImportError as exc:
            self.logger.warning(
                f"[{self.name}] 'websockets' not installed ({exc}); connector disabled, "
                "scheduled sync jobs remain the fallback",
            )
            return

        cursor_file = None
        cursor: dict = {}
        if self.app_context is not None:
            config = self.app_context.app_config
            cursor_file = cursor_path(config.workspace_dir, str(config.metadata_dir or "metadata"))
            cursor = load_cursor(cursor_file)

        uri = f"ws://{self.cloud_host}:{self.cloud_port}{self.connector_path}"
        self.logger.info(f"[{self.name}] connecting to {uri} as '{self.device_id}'")
        async with websockets.connect(uri, open_timeout=self.connect_timeout, ping_interval=20) as ws:
            await ws.send(json_dumps({
                "type": "hello",
                "device_id": self.device_id,
                "protocol": PROTOCOL_VERSION,
                "capabilities": ["ops.edge"],
            }))
            welcome = json_loads(await ws.recv())
            if welcome.get("type") != "welcome":
                raise RuntimeError(f"expected welcome, got: {str(welcome)[:120]}")
            if cursor:
                # Incremental first layer: one replay window after the cursor;
                # the single reconcile happens at batch end (or via reset).
                self.logger.info(f"[{self.name}] connected; requesting replay since seq={cursor['seq']}")
                await ws.send(json_dumps({"type": "replay", "since_seq": cursor["seq"]}))
            else:
                # Cursor-less (first session): full HTTP sync, then baseline.
                self.logger.info(f"[{self.name}] connected; reconciling on welcome")
                await self._reconcile("welcome")
                latest_seq = safe_seq(welcome.get("latest_seq"))
                if latest_seq and cursor_file is not None:
                    cursor = save_cursor(cursor_file, latest_seq, str(welcome.get("latest_event_id") or ""))

            while self._stop_event is None or not self._stop_event.is_set():
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=self.ping_interval)
                except asyncio.TimeoutError:
                    await ws.send(json_dumps({"type": PING_TYPE}))
                    continue
                message = json_loads(raw) if raw else {}
                mtype = str(message.get("type") or "")
                if mtype == "muscle.updated":
                    seq = safe_seq(message.get("seq")) if message.get("seq") is not None else None
                    if seq is not None and seq <= safe_seq(cursor.get("seq")):
                        self.logger.debug(f"[{self.name}] muscle.updated duplicate (seq={seq}); skipped")
                        continue
                    paths = message.get("paths") or []
                    self.logger.info(f"[{self.name}] muscle.updated from cloud: {paths}")
                    if cursor_file is not None and seq is not None:
                        cursor = save_cursor(cursor_file, seq, str(message.get("event_id") or ""))
                    await self._reconcile("muscle.updated")
                elif mtype == "replay.batch":
                    accepted, new_cursor = absorb_batch(message.get("events") or [], cursor)
                    if accepted:
                        cursor = new_cursor
                        if cursor_file is not None:
                            save_cursor(cursor_file, cursor["seq"], cursor["event_id"])
                        self.logger.info(f"[{self.name}] replay.batch: {len(accepted)} new event(s)")
                        await self._reconcile("replay.batch")  # once per batch, not per event
                    else:
                        self.logger.debug(f"[{self.name}] replay.batch: nothing after cursor")
                elif mtype == "replay.reset":
                    # Second layer: the incremental window is gone — full HTTP
                    # sync, then re-baseline on the server head.
                    self.logger.warning(f"[{self.name}] replay.reset from cloud; falling back to full sync")
                    await self._reconcile("replay.reset")
                    if cursor_file is not None:
                        cursor = save_cursor(
                            cursor_file,
                            safe_seq(message.get("latest_seq")),
                            str(message.get("latest_event_id") or ""),
                        )
                elif mtype == "pong":
                    continue
                elif mtype == "error":
                    self.logger.warning(f"[{self.name}] cloud error frame: {message}")
                else:
                    self.logger.debug(f"[{self.name}] ignored frame type {mtype!r}")
        self.logger.info(f"[{self.name}] session closed; supervisor will reconnect")


def json_dumps(payload: dict) -> str:
    """Compact JSON for the wire."""
    return json.dumps(payload, ensure_ascii=False)


def json_loads(raw: str | bytes) -> dict:
    """Tolerant frame decode; a bad frame becomes an empty mapping."""
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}

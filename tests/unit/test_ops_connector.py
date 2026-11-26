"""Ops connector: registry, wire protocol, broadcast hook, and the client job.

Covers the round-4 replay protocol too: welcome carries the ledger head,
``replay{since_seq}`` answers with ONE ``replay.batch`` (or ``replay.reset``
when the cursor is ahead of the ledger), the client persists a
``{seq, event_id}`` cursor, absorbs batches with per-event dedup and a single
end-of-batch reconcile, and falls back to a full sync on reset.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from reme.components import ApplicationContext
from reme.components.file_store import BaseFileStore
from reme.components.runtime_context import RuntimeContext
from reme.steps.ops.connector import (
    ConnectorRegistry,
    EventLedger,
    OpsConnectorService,
    get_connector_registry,
)
from reme.steps.ops.connector_client import (
    OpsConnectorJob,
    absorb_batch,
    cursor_path,
    load_cursor,
    save_cursor,
)
from reme.steps.ops.promote import OpsMusclePromoteStep


class FakeWebSocket:
    """WebSocket double: records sends, replays queued receives."""

    def __init__(self, incoming=(), *, fail_send_after=None):
        self.sent: list[str] = []
        self._incoming = list(incoming)
        self._fail_send_after = fail_send_after
        self.closed = None
        self.accepted = False

    async def accept(self):
        self.accepted = True

    async def send_text(self, text):
        if self._fail_send_after is not None and len(self.sent) >= self._fail_send_after:
            raise ConnectionError("socket dead")
        self.sent.append(text)

    async def recv(self):
        if not self._incoming:
            raise ConnectionError("closed")
        return self._incoming.pop(0)

    async def receive_text(self):
        return await self.recv()

    async def close(self, code=1000, reason=""):
        self.closed = (code, reason)

    def frames(self):
        return [json.loads(frame) for frame in self.sent]


def _service() -> OpsConnectorService:
    return OpsConnectorService()


@pytest.mark.asyncio
async def test_registry_register_replace_and_broadcast():
    registry = ConnectorRegistry()
    ws1, ws2 = FakeWebSocket(), FakeWebSocket()
    await registry.register(ws1, "edge-a")
    await registry.register(FakeWebSocket(), "edge-b")

    delivered = await registry.broadcast({"type": "muscle.updated", "paths": ["x"]}, exclude={"edge-b"})
    assert delivered == 1
    assert json.loads(ws1.sent[0])["type"] == "muscle.updated"
    assert registry.count() == 2

    # A reconnecting device replaces (and closes) its stale session.
    ws3 = FakeWebSocket()
    await registry.register(ws3, "edge-a")
    assert ws1.closed and ws1.closed[0] == 4002
    assert registry.device_ids == ["edge-b", "edge-a"] or set(registry.device_ids) == {"edge-b", "edge-a"}


@pytest.mark.asyncio
async def test_registry_broadcast_prunes_dead_sockets():
    registry = ConnectorRegistry()
    dead, alive = FakeWebSocket(fail_send_after=0), FakeWebSocket()
    await registry.register(dead, "dead-1")
    await registry.register(alive, "alive-1")

    delivered = await registry.broadcast({"type": "muscle.updated"})
    assert delivered == 1
    assert "dead-1" not in registry.device_ids
    assert alive.frames()[0]["type"] == "muscle.updated"


@pytest.mark.asyncio
async def test_session_protocol_hello_welcome_delta_ping_bye(monkeypatch):
    service = _service()
    ws = FakeWebSocket(incoming=[
        json.dumps({"type": "hello", "device_id": "edge-a"}),
        json.dumps({"type": "usage.delta", "records": [{"path": "p.md", "outcome": "solved"}]}),
        json.dumps({"type": "ping"}),
        json.dumps({"type": "bogus"}),
        json.dumps({"type": "bye"}),
    ])
    ingest_job = AsyncMock(return_value=Mock(success=True, metadata={"usage_ingest": {"accepted": 1, "fast_track_candidates": []}}))
    app = SimpleNamespace(context=SimpleNamespace(jobs={"ops_usage_ingest": ingest_job}))

    await service._connector_session(ws, app)

    frames = ws.frames()
    assert frames[0]["type"] == "welcome"
    assert frames[0]["device_id"] == "edge-a"
    types = [frame["type"] for frame in frames]
    assert "usage.acked" in types
    assert "pong" in types
    assert "error" in types  # bogus type rejected
    ingest_job.assert_awaited_once()
    assert ingest_job.await_args.kwargs["records"][0]["path"] == "p.md"
    assert service.connector_registry.count() == 0  # bye unregistered


@pytest.mark.asyncio
async def test_usage_delta_duplicate_is_acked_without_reingest(tmp_path, monkeypatch):
    import tempfile

    workspace = tempfile.mkdtemp()
    service = _service()
    # point the ledger at a tmp workspace
    from reme.steps.ops.connector import EventLedger

    ledger = EventLedger(workspace, "metadata")
    service.event_ledger = ledger
    ws = FakeWebSocket(incoming=[
        json.dumps({"type": "hello", "device_id": "edge-a"}),
        json.dumps({"type": "usage.delta", "event_id": "evt-1", "records": [{"path": "p.md", "outcome": "solved"}]}),
        json.dumps({"type": "usage.delta", "event_id": "evt-1", "records": [{"path": "p.md", "outcome": "solved"}]}),
        json.dumps({"type": "bye"}),
    ])
    ingest_job = AsyncMock(return_value=Mock(success=True, metadata={"usage_ingest": {"accepted": 1, "fast_track_candidates": []}}))
    app = SimpleNamespace(context=SimpleNamespace(jobs={"ops_usage_ingest": ingest_job}))

    await service._connector_session(ws, app)
    ingest_job.assert_awaited_once()  # second frame deduped
    acks = [f for f in ws.frames() if f["type"] == "usage.acked"]
    assert len(acks) == 2
    assert acks[0].get("duplicate") is None
    assert acks[1].get("duplicate") is True and acks[1]["event_id"] == "evt-1"
    # the operational log persisted the delivered frame (Apiary)
    log_lines = ledger.log_path.read_text(encoding="utf-8").strip().splitlines()
    assert any("usage.delta" in line for line in log_lines)


@pytest.mark.asyncio
async def test_session_requires_hello_with_device_id():
    service = _service()
    ws = FakeWebSocket(incoming=[json.dumps({"type": "ping"})])
    await service._connector_session(ws, SimpleNamespace(context=SimpleNamespace(jobs={})))
    assert ws.closed and ws.closed[0] == 4001

    ws2 = FakeWebSocket(incoming=[json.dumps({"type": "hello"})])
    await service._connector_session(ws2, SimpleNamespace(context=SimpleNamespace(jobs={})))
    assert ws2.closed and ws2.closed[0] == 4001


def test_get_connector_registry_detects_connector_service():
    ctx = ApplicationContext(workspace_dir=".")
    assert get_connector_registry(ctx) is None
    ctx.service = _service()
    assert get_connector_registry(ctx) is ctx.service.connector_registry


@pytest.mark.asyncio
async def test_promote_step_broadcasts_muscle_updated(tmp_path):
    source = tmp_path / "digest" / "procedure" / "a.md"
    source.parent.mkdir(parents=True)
    source.write_text("body", encoding="utf-8")

    ctx = ApplicationContext(workspace_dir=str(tmp_path))
    service = _service()
    ws = FakeWebSocket()
    await service.connector_registry.register(ws, "edge-a")
    ctx.service = service

    step = OpsMusclePromoteStep(app_context=ctx, file_store=Mock(spec=BaseFileStore, workspace_path=tmp_path))
    step.run_job = AsyncMock(
        side_effect=[
            Mock(success=True, answer="Moved"),
            Mock(success=True, answer="stamped"),
        ],
    )
    response = await step(RuntimeContext(path="digest/procedure/a.md"))

    assert response.success is True
    frames = ws.frames()
    assert frames[-1]["type"] == "muscle.updated"
    assert frames[-1]["paths"] == ["digest/muscle/a.md"]


class _FakeWebsocketsModule:
    """Minimal 'websockets' module double for the client job."""

    closed = type("ConnectionClosed", (Exception,), {})
    sessions = []

    def __init__(self, incoming):
        self._incoming = list(incoming)

    def connect(self, uri, open_timeout=None, ping_interval=None):
        session = _FakeSession(uri, self._incoming)
        _FakeWebsocketsModule.sessions.append(session)
        return session


class _FakeSession:
    def __init__(self, uri, incoming):
        self.uri = uri
        self.sent = []
        self._incoming = list(incoming)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    async def send(self, text):
        self.sent.append(json.loads(text))

    async def recv(self):
        if not self._incoming:
            raise ConnectionError("closed")
        return self._incoming.pop(0)

    async def receive_text(self):
        return await self.recv()


@pytest.mark.asyncio
async def test_connector_job_reconciles_on_welcome_and_events(tmp_path, monkeypatch):
    sync_job = AsyncMock(return_value=Mock(success=True, answer="synced"))
    incoming = [
        json.dumps({"type": "welcome", "device_id": "edge-x"}),
        json.dumps({"type": "muscle.updated", "paths": ["digest/muscle/a.md"]}),
    ]
    module = _FakeWebsocketsModule(incoming)
    monkeypatch.setitem(__import__("sys").modules, "websockets", module)

    ctx = ApplicationContext(workspace_dir=str(tmp_path))
    ctx.jobs = {"ops_muscle_sync": sync_job}
    job = OpsConnectorJob(
        app_context=ctx,
        cloud_host="127.0.0.1",
        cloud_port=2444,
        device_id="edge-x",
        ping_interval=5.0,
    )
    with pytest.raises(ConnectionError):  # incoming exhausted -> session drops, supervisor reconnects
        await job()

    session = _FakeWebsocketsModule.sessions[-1]
    assert session.uri == "ws://127.0.0.1:2444/ops/connector"
    assert session.sent[0]["type"] == "hello" and session.sent[0]["device_id"] == "edge-x"
    assert sync_job.await_count == 2  # once on welcome, once on muscle.updated


# ----- round 4: seq-cursor replay protocol ------------------------------------


def _seed_ledger(tmp_path) -> EventLedger:
    ledger = EventLedger(tmp_path, "metadata")
    seq_a = ledger.record("evt-1", {"kind": "broadcast", "type": "muscle.updated", "paths": ["a.md"]})
    ledger.record_event("dom-1", {"kind": "promote", "path": "digest/procedure/p.md"})  # never replayed
    seq_b = ledger.record("evt-2", {"kind": "broadcast", "type": "muscle.updated", "paths": ["b.md"]})
    assert seq_a < seq_b
    return ledger


@pytest.mark.asyncio
async def test_server_answers_replay_with_single_batch_in_seq_order(tmp_path):
    service = _service()
    service.event_ledger = _seed_ledger(tmp_path)
    ws = FakeWebSocket(incoming=[
        json.dumps({"type": "hello", "device_id": "edge-a"}),
        json.dumps({"type": "replay", "since_seq": 1}),
        json.dumps({"type": "bye"}),
    ])
    await service._connector_session(ws, SimpleNamespace(context=SimpleNamespace(jobs={})))

    frames = ws.frames()
    welcome = frames[0]
    assert welcome["latest_seq"] == 3 and welcome["latest_event_id"] == "evt-2"  # ledger head hint

    batches = [frame for frame in frames if frame["type"] == "replay.batch"]
    assert len(batches) == 1  # one frame, not per-event pushes
    batch = batches[0]
    assert [event["event_id"] for event in batch["events"]] == ["evt-2"]  # broadcast class only, seq order
    assert batch["events"][0]["seq"] == 3 and batch["events"][0]["paths"] == ["b.md"]


@pytest.mark.asyncio
async def test_server_sends_replay_reset_when_cursor_ahead_of_ledger(tmp_path):
    service = _service()
    service.event_ledger = _seed_ledger(tmp_path)
    ws = FakeWebSocket(incoming=[
        json.dumps({"type": "hello", "device_id": "edge-a"}),
        json.dumps({"type": "replay", "since_seq": 99}),  # cursor ahead (or log cleared)
        json.dumps({"type": "bye"}),
    ])
    await service._connector_session(ws, SimpleNamespace(context=SimpleNamespace(jobs={})))

    resets = [frame for frame in ws.frames() if frame["type"] == "replay.reset"]
    assert len(resets) == 1
    assert resets[0]["latest_seq"] == 3 and resets[0]["latest_event_id"] == "evt-2"
    assert not [frame for frame in ws.frames() if frame["type"] == "replay.batch"]  # no bogus batch


@pytest.mark.asyncio
async def test_broadcast_wire_frame_carries_seq_for_cursor_advance(tmp_path):
    ledger = EventLedger(tmp_path, "metadata")
    registry = ConnectorRegistry(event_ledger=ledger)
    ws = FakeWebSocket()
    await registry.register(ws, "edge-a")

    delivered = await registry.broadcast({"type": "muscle.updated", "paths": ["a.md"], "ts": "t1"})
    assert delivered == 1
    frame = ws.frames()[0]
    assert frame["seq"] == ledger.latest_frame()["seq"]  # live pushes advance the client cursor
    assert frame["event_id"]


def test_absorb_batch_dedups_and_advances_cursor():
    cursor = {"seq": 4, "event_id": "evt-4"}
    accepted, new_cursor = absorb_batch([
        {"event_id": "evt-4", "seq": 4, "paths": ["old.md"]},   # at cursor: already processed
        {"event_id": "evt-5", "seq": 5, "paths": ["a.md"]},
        {"event_id": "evt-5", "seq": 6, "paths": ["a.md"]},     # same id: re-broadcast, skip
        {"event_id": "evt-6", "seq": 6, "paths": ["b.md"]},
        {"no_id": True},                                        # unusable frame: skip
        "junk",                                                 # non-dict: skip
    ], cursor)
    assert [event["event_id"] for event in accepted] == ["evt-5", "evt-6"]
    assert new_cursor == {"seq": 6, "event_id": "evt-6"}

    stale, _ = absorb_batch([{"event_id": "evt-9", "seq": 2}], new_cursor)  # seq behind cursor
    assert stale == []


def test_cursor_roundtrip_and_corrupt_fallback(tmp_path):
    path = cursor_path(tmp_path, "metadata")
    assert load_cursor(path) == {}  # absent
    save_cursor(path, 7, "evt-7")
    assert load_cursor(path) == {"seq": 7, "event_id": "evt-7"}
    path.write_text("{corrupt", encoding="utf-8")
    assert load_cursor(path) == {}  # corrupt -> full-sync fallback
    path.write_text('{"seq": "x"}', encoding="utf-8")
    assert load_cursor(path) == {}  # garbage seq -> full-sync fallback


@pytest.mark.asyncio
async def test_client_replays_since_cursor_and_reconciles_once_per_batch(tmp_path, monkeypatch):
    ctx = ApplicationContext(workspace_dir=str(tmp_path))
    sync_job = AsyncMock(return_value=Mock(success=True, answer="synced"))
    ctx.jobs = {"ops_muscle_sync": sync_job}
    cursor_file = cursor_path(tmp_path, "metadata")
    cursor_file.parent.mkdir(parents=True, exist_ok=True)
    cursor_file.write_text(json.dumps({"seq": 4, "event_id": "evt-4"}), encoding="utf-8")

    incoming = [
        json.dumps({"type": "welcome", "device_id": "edge-x", "latest_seq": 6, "latest_event_id": "evt-6"}),
        json.dumps({"type": "replay.batch", "events": [
            {"type": "muscle.updated", "event_id": "evt-4", "seq": 4, "paths": ["old.md"]},  # at cursor: dup
            {"type": "muscle.updated", "event_id": "evt-5", "seq": 5, "paths": ["a.md"]},
            {"type": "muscle.updated", "event_id": "evt-5", "seq": 6, "paths": ["a.md"]},    # same id: dup
            {"type": "muscle.updated", "event_id": "evt-6", "seq": 6, "paths": ["b.md"]},
        ]}),
    ]
    module = _FakeWebsocketsModule(incoming)
    monkeypatch.setitem(__import__("sys").modules, "websockets", module)

    job = OpsConnectorJob(
        app_context=ctx, cloud_host="127.0.0.1", cloud_port=2444,
        device_id="edge-x", ping_interval=5.0,
    )
    with pytest.raises(ConnectionError):
        await job()

    session = _FakeWebsocketsModule.sessions[-1]
    assert {"type": "replay", "since_seq": 4} in session.sent  # incremental request, no welcome sync
    assert sync_job.await_count == 1  # exactly one reconcile at batch end for 2 new events
    assert load_cursor(cursor_file) == {"seq": 6, "event_id": "evt-6"}  # cursor persisted past the batch


@pytest.mark.asyncio
async def test_client_reset_falls_back_to_full_sync_and_rebaselines(tmp_path, monkeypatch):
    ctx = ApplicationContext(workspace_dir=str(tmp_path))
    sync_job = AsyncMock(return_value=Mock(success=True, answer="synced"))
    ctx.jobs = {"ops_muscle_sync": sync_job}
    cursor_file = cursor_path(tmp_path, "metadata")
    cursor_file.parent.mkdir(parents=True, exist_ok=True)
    cursor_file.write_text(json.dumps({"seq": 99, "event_id": "evt-99"}), encoding="utf-8")

    incoming = [
        json.dumps({"type": "welcome", "device_id": "edge-x", "latest_seq": 5, "latest_event_id": "evt-5"}),
        json.dumps({"type": "replay.reset", "latest_seq": 5, "latest_event_id": "evt-5"}),
    ]
    module = _FakeWebsocketsModule(incoming)
    monkeypatch.setitem(__import__("sys").modules, "websockets", module)

    job = OpsConnectorJob(
        app_context=ctx, cloud_host="127.0.0.1", cloud_port=2444,
        device_id="edge-x", ping_interval=5.0,
    )
    with pytest.raises(ConnectionError):
        await job()

    session = _FakeWebsocketsModule.sessions[-1]
    assert {"type": "replay", "since_seq": 99} in session.sent
    assert sync_job.await_count == 1  # full sync fallback
    assert load_cursor(cursor_file) == {"seq": 5, "event_id": "evt-5"}  # re-baselined on the server head


@pytest.mark.asyncio
async def test_client_without_cursor_full_syncs_then_tracks_live_events(tmp_path, monkeypatch):
    ctx = ApplicationContext(workspace_dir=str(tmp_path))
    sync_job = AsyncMock(return_value=Mock(success=True, answer="synced"))
    ctx.jobs = {"ops_muscle_sync": sync_job}

    incoming = [
        json.dumps({"type": "welcome", "device_id": "edge-x", "latest_seq": 7, "latest_event_id": "evt-7"}),
        json.dumps({"type": "muscle.updated", "event_id": "evt-8", "seq": 8, "paths": ["a.md"]}),
        json.dumps({"type": "muscle.updated", "event_id": "evt-8", "seq": 8, "paths": ["a.md"]}),  # live dup
        json.dumps({"type": "muscle.updated", "event_id": "evt-9", "seq": 9, "paths": ["b.md"]}),
    ]
    module = _FakeWebsocketsModule(incoming)
    monkeypatch.setitem(__import__("sys").modules, "websockets", module)

    job = OpsConnectorJob(
        app_context=ctx, cloud_host="127.0.0.1", cloud_port=2444,
        device_id="edge-x", ping_interval=5.0,
    )
    with pytest.raises(ConnectionError):
        await job()

    assert sync_job.await_count == 3  # welcome full-sync + two genuinely new live events
    assert load_cursor(cursor_path(tmp_path, "metadata")) == {"seq": 9, "event_id": "evt-9"}

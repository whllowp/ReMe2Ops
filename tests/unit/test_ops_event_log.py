"""Unified ops event log: domain events land exactly once and degrade loudly.

Covers ``emit_domain_event`` (service ledger + plain-http fallback), the
per-step pins (promote / ideal.update / demote / policy.deploy /
ranking.calibrate), the judge & scan promotion paths (event count == promotion
count), corrupt-line tolerance, the observable ``events_dropped`` marker, and
the event schema contract (schema_version + monotonic seq + v0 migration +
quarantine of unknown versions).
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from reme.components import ApplicationContext
from reme.components.as_decision_model.base_as_decision_model import BaseAsDecisionModel
from reme.components.file_store import BaseFileStore
from reme.components.runtime_context import RuntimeContext
from reme.steps.ops.connector import (
    EVENT_SCHEMA_VERSION,
    EventLedger,
    OpsConnectorService,
    emit_domain_event,
    migrate_event,
    read_domain_events,
    read_events,
)
from reme.steps.ops.judge import OpsMuscleJudgeStep
from reme.steps.ops.promote import OpsMusclePromoteStep, OpsPromotionScanStep

SOP = "digest/procedure/disk-space-cleanup.md"


class FakeDecision(BaseAsDecisionModel):
    """Callable decision model returning a fixed probability for every question."""

    def __init__(self, probability: float = 0.95, **kwargs):
        super().__init__(**kwargs)
        self.probability = probability

    async def __call__(self, state, questions):
        content = {name: SimpleNamespace(type="binary_answer", probability=self.probability) for name in questions}
        return SimpleNamespace(content=content, usage=None, model="fake")


def _store(tmp_path):
    return Mock(spec=BaseFileStore, workspace_path=tmp_path)


def _events(tmp_path):
    return read_domain_events(tmp_path, "metadata")


def _kinds(tmp_path):
    return [entry["kind"] for entry in _events(tmp_path)]


def _seed_usage(tmp_path, records: list[dict]):
    usage = tmp_path / "metadata" / "ops_usage" / "usage.jsonl"
    usage.parent.mkdir(parents=True, exist_ok=True)
    with usage.open("a", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _promote_child(ctx, tmp_path) -> OpsMusclePromoteStep:
    """A real promote step (its file jobs stubbed) so the pinned emit runs."""
    child = OpsMusclePromoteStep(app_context=ctx, file_store=_store(tmp_path))
    child.run_job = AsyncMock(side_effect=lambda name, **kw: Mock(success=True, answer="ok"))
    return child


# ----- emit_domain_event: idempotency, kinds, fallbacks -----------------------


def test_duplicate_event_id_appends_exactly_one_line(tmp_path):
    ctx = ApplicationContext(workspace_dir=str(tmp_path))
    payload = {"path": "digest/procedure/a.md", "to": "digest/muscle/a.md"}

    first = emit_domain_event(ctx, "promote", payload)
    second = emit_domain_event(ctx, "promote", payload)

    assert first == {"logged": True, "reason": ""}
    assert second["logged"] is True
    lines = (tmp_path / "metadata" / "ops_events" / "events.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1  # retried emit appends nothing (exactly-once per event_id)
    entry = json.loads(lines[0])
    assert entry["kind"] == "promote"
    assert isinstance(entry["event_id"], str) and entry["event_id"]
    assert entry["path"] == "digest/procedure/a.md"


def test_all_domain_kinds_share_one_log(tmp_path):
    ctx = ApplicationContext(workspace_dir=str(tmp_path))
    emit_domain_event(ctx, "promote", {"path": "a.md", "to": "b.md"})
    emit_domain_event(ctx, "ideal.update", {"rate": 1.0, "solved": 6.0, "breadth": 2.0})
    emit_domain_event(ctx, "demote", {"path": "digest/muscle/b.md", "heat": 0.1})
    emit_domain_event(ctx, "policy.deploy", {"policy": {"name": "grid-1", "params": {"min_solved": 2}}})
    emit_domain_event(ctx, "ranking.calibrate", {"policy": {"deployed": {"usage_boost": 0.05}}})

    assert _kinds(tmp_path) == ["promote", "ideal.update", "demote", "policy.deploy", "ranking.calibrate"]


def test_plain_http_fallback_still_lands_in_workspace_file(tmp_path):
    # No ops_http service attached: the plain-http fallback owns the log.
    ctx = ApplicationContext(workspace_dir=str(tmp_path))
    assert ctx.service is None

    assert emit_domain_event(ctx, "ideal.update", {"rate": 1.0, "solved": 3.0, "breadth": 1.0})["logged"] is True

    entries = _events(tmp_path)
    assert len(entries) == 1 and entries[0]["kind"] == "ideal.update"
    assert entries[0]["rate"] == 1.0 and entries[0]["solved"] == 3.0 and entries[0]["breadth"] == 1.0


def test_service_ledger_and_plain_fallback_share_one_log(tmp_path):
    plain_ctx = ApplicationContext(workspace_dir=str(tmp_path))
    service_ctx = ApplicationContext(workspace_dir=str(tmp_path))
    service = OpsConnectorService()
    service.event_ledger = EventLedger(tmp_path, "metadata")
    service.connector_registry.event_ledger = service.event_ledger
    service_ctx.service = service

    assert emit_domain_event(service_ctx, "promote", {"path": "via-service.md"})["logged"] is True
    assert emit_domain_event(plain_ctx, "promote", {"path": "via-service.md"})["logged"] is True

    # Same workspace, same file: the backends produce one continuous log and
    # the shared seen-set keeps a cross-backend retry a single line.
    entries = [entry["path"] for entry in _events(tmp_path)]
    assert entries == ["via-service.md"]


def test_emit_without_workspace_is_a_loud_drop():
    assert emit_domain_event(None, "promote", {"path": "a.md"})["logged"] is False
    bare = SimpleNamespace(app_config=SimpleNamespace(workspace_dir="", metadata_dir="metadata"))
    status = emit_domain_event(bare, "promote", {"path": "a.md"})
    assert status["logged"] is False and status["reason"]


def test_unwritable_ledger_reports_drop(tmp_path, monkeypatch):
    ctx = ApplicationContext(workspace_dir=str(tmp_path))

    def boom(self, identifier, payload):
        raise OSError("workspace read-only")

    monkeypatch.setattr(EventLedger, "record_event", boom)
    status = emit_domain_event(ctx, "demote", {"path": "a.md"})
    assert status["logged"] is False and "OSError" in status["reason"]


# ----- corrupt-input tolerance ------------------------------------------------


def test_corrupt_log_lines_are_skipped_and_appends_survive(tmp_path):
    log = tmp_path / "metadata" / "ops_events" / "events.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    good = '{"event_id": "abc", "ts": "t0", "kind": "promote", "path": "a.md"}'
    log.write_text("{broken json\n\n   \n" + good + "\n", encoding="utf-8")

    assert [entry["kind"] for entry in read_domain_events(tmp_path, "metadata")] == ["promote"]

    ctx = ApplicationContext(workspace_dir=str(tmp_path))
    assert emit_domain_event(ctx, "demote", {"path": "b.md"})["logged"] is True
    assert _kinds(tmp_path) == ["promote", "demote"]


def test_corrupt_seen_file_rebuilds_dedup_state(tmp_path):
    seen = tmp_path / "metadata" / "ops_events" / "seen_domain_ids.json"
    seen.parent.mkdir(parents=True, exist_ok=True)
    seen.write_text("{corrupt", encoding="utf-8")
    ctx = ApplicationContext(workspace_dir=str(tmp_path))

    assert emit_domain_event(ctx, "promote", {"path": "a.md"})["logged"] is True
    assert emit_domain_event(ctx, "promote", {"path": "a.md"})["logged"] is True  # retry after rebuild
    assert len(_events(tmp_path)) == 1


# ----- step pins: promote & ideal.update --------------------------------------


@pytest.mark.asyncio
async def test_promote_step_emits_one_event_and_marks_drops(tmp_path, monkeypatch):
    source = tmp_path / "digest" / "procedure" / "a.md"
    source.parent.mkdir(parents=True)
    source.write_text("body", encoding="utf-8")
    ctx = ApplicationContext(workspace_dir=str(tmp_path))
    step = OpsMusclePromoteStep(app_context=ctx, file_store=_store(tmp_path))
    step.run_job = AsyncMock(
        side_effect=[Mock(success=True, answer="Moved"), Mock(success=True, answer="stamped")],
    )
    response = await step(RuntimeContext(path="digest/procedure/a.md", promotion_score=0.3))

    assert response.success is True
    events = [entry for entry in _events(tmp_path) if entry["kind"] == "promote"]
    assert len(events) == 1
    entry = events[0]
    assert entry["path"] == "digest/procedure/a.md"
    assert entry["to"] == "digest/muscle/a.md"
    assert entry["promoted_by"] == "tchebycheff" and entry["promotion_score"] == pytest.approx(0.3)
    assert "events_dropped" not in response.metadata

    # Loud degradation: a failing ledger write annotates the step response.
    def boom(self, identifier, payload):
        raise OSError("workspace read-only")

    monkeypatch.setattr(EventLedger, "record_event", boom)
    step.run_job = AsyncMock(
        side_effect=[Mock(success=True, answer="Moved"), Mock(success=True, answer="stamped")],
    )
    dropped = await step(RuntimeContext(path="digest/procedure/a.md", promotion_score=0.3))
    assert dropped.metadata["events_dropped"].startswith("OSError")


@pytest.mark.asyncio
async def test_scan_emits_one_promote_event_per_promotion_and_one_ideal_update(tmp_path):
    (tmp_path / "digest" / "procedure").mkdir(parents=True)
    (tmp_path / "digest/procedure/fast.md").write_text("body", encoding="utf-8")
    (tmp_path / "digest/procedure/slow.md").write_text("body", encoding="utf-8")
    _seed_usage(tmp_path, [
        {"ts": "t1", "path": "digest/procedure/fast.md", "outcome": "solved"},
        {"ts": "t2", "path": "digest/procedure/fast.md", "outcome": "solved"},
        *[{"ts": f"t{i}", "path": "digest/procedure/slow.md", "outcome": "solved"} for i in range(3, 10)],
    ])
    ctx = ApplicationContext(workspace_dir=str(tmp_path))
    child = _promote_child(ctx, tmp_path)

    async def dispatch(name, **kwargs):
        assert name == "ops_muscle_promote"
        return await child(RuntimeContext(
            path=kwargs["path"],
            promotion_score=kwargs.get("promotion_score"),
            judge_probability=kwargs.get("judge_probability"),
        ))

    step = OpsPromotionScanStep(
        app_context=ctx,
        file_store=_store(tmp_path),
        as_decision_model=FakeDecision(probability=0.9),
        decision_fast_track=True,
        fast_track_min_solved=1,
    )
    step.run_job = AsyncMock(side_effect=dispatch)
    response = await step(RuntimeContext())

    meta = response.metadata["promotion"]
    promotions = len(meta["promoted"]) + len(meta["fast_tracked"])
    assert promotions == 2  # one via Tchebycheff bar, one via decision fast track
    promote_events = [entry for entry in _events(tmp_path) if entry["kind"] == "promote"]
    assert len(promote_events) == promotions
    assert len({entry["event_id"] for entry in promote_events}) == promotions
    assert {entry["promoted_by"] for entry in promote_events} == {"tchebycheff", "decision-model"}

    # ideal.update lands once per scan, promotion-independent, with the full
    # persisted ideal point {rate, solved, breadth}.
    ideal_events = [entry for entry in _events(tmp_path) if entry["kind"] == "ideal.update"]
    assert len(ideal_events) == 1
    entry = ideal_events[0]
    assert {"rate", "solved", "breadth", "scanned_at"} <= set(entry)
    assert entry["rate"] == pytest.approx(1.0) and entry["solved"] == pytest.approx(7.0)
    assert "events_dropped" not in response.metadata


@pytest.mark.asyncio
async def test_judge_auto_promote_emits_one_event_per_promotion(tmp_path):
    for name in ("a.md", "b.md"):
        path = tmp_path / "digest" / "procedure" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("body", encoding="utf-8")
        _seed_usage(tmp_path, [
            {"ts": f"t-{name}", "path": f"digest/procedure/{name}", "outcome": "solved"},
        ])
    ctx = ApplicationContext(workspace_dir=str(tmp_path))
    child = _promote_child(ctx, tmp_path)

    async def dispatch(name, **kwargs):
        assert name == "ops_muscle_promote"
        return await child(RuntimeContext(path=kwargs["path"], judge_probability=kwargs.get("judge_probability")))

    step = OpsMuscleJudgeStep(
        app_context=ctx,
        file_store=_store(tmp_path),
        as_decision_model=FakeDecision(probability=0.9),
        auto_promote=True,
    )
    step.run_job = AsyncMock(side_effect=dispatch)
    response = await step(RuntimeContext(paths=["digest/procedure/a.md", "digest/procedure/b.md"]))

    promoted = response.metadata["judge"]["promoted"]
    assert len(promoted) == 2
    promote_events = [entry for entry in _events(tmp_path) if entry["kind"] == "promote"]
    assert len(promote_events) == len(promoted)
    assert {entry["promoted_by"] for entry in promote_events} == {"decision-model"}


@pytest.mark.asyncio
async def test_low_confidence_verdicts_emit_no_promote_event(tmp_path):
    source = tmp_path / SOP
    source.parent.mkdir(parents=True)
    source.write_text("body", encoding="utf-8")
    _seed_usage(tmp_path, [{"ts": "t1", "path": SOP, "outcome": "solved"}])
    ctx = ApplicationContext(workspace_dir=str(tmp_path))
    child = _promote_child(ctx, tmp_path)

    async def dispatch(name, **kwargs):
        return await child(RuntimeContext(path=kwargs["path"], judge_probability=kwargs.get("judge_probability")))

    step = OpsMuscleJudgeStep(
        app_context=ctx,
        file_store=_store(tmp_path),
        as_decision_model=FakeDecision(probability=0.2),  # below both thresholds
        auto_promote=True,
    )
    step.run_job = AsyncMock(side_effect=dispatch)
    response = await step(RuntimeContext(paths=[SOP]))

    assert response.metadata["judge"]["promoted"] == []
    assert _events(tmp_path) == []


# ----- event schema: schema_version, monotonic seq, migration, quarantine -----


def test_appended_events_carry_schema_version_and_monotonic_seq(tmp_path):
    ctx = ApplicationContext(workspace_dir=str(tmp_path))
    for index in range(3):
        emit_domain_event(ctx, "promote", {"path": f"digest/procedure/p{index}.md"})

    events = read_domain_events(tmp_path, "metadata")
    assert [entry["seq"] for entry in events] == [1, 2, 3]  # append order == seq order
    assert all(entry["schema_version"] == EVENT_SCHEMA_VERSION for entry in events)
    assert all(entry["kind"] == "promote" for entry in events)


def test_service_frames_carry_version_and_seq_too(tmp_path):
    ledger = EventLedger(tmp_path, "metadata")
    ledger.record("frame-1", {"kind": "usage.delta", "device": "edge-a"})
    ledger.record_event("dom-1", {"kind": "promote", "path": "a.md"})
    ledger.record("frame-2", {"kind": "broadcast"})

    entries = read_domain_events(tmp_path, "metadata")
    assert [entry["seq"] for entry in entries] == [1, 2, 3]  # frames and domain events share one seq space
    assert [entry["kind"] for entry in entries] == ["usage.delta", "promote", "broadcast"]
    assert all(entry["schema_version"] == EVENT_SCHEMA_VERSION for entry in entries)


def test_migrate_event_version_matrix():
    v0 = {"event_id": "e", "ts": "t", "kind": "promote", "path": "a.md"}
    migrated = migrate_event(v0, seq=7)
    assert migrated["schema_version"] == EVENT_SCHEMA_VERSION
    assert migrated["seq"] == 7 and migrated["path"] == "a.md"

    v1 = {"schema_version": 1, "seq": 3, "kind": "demote"}
    assert migrate_event(v1, seq=99) is v1  # current version passes through untouched

    v1_no_seq = {"schema_version": 1, "kind": "demote"}
    assert migrate_event(v1_no_seq, seq=5)["seq"] == 5

    assert migrate_event({"schema_version": 2, "kind": "x"}, seq=1) is None  # future version
    assert migrate_event({"schema_version": "x"}, seq=1) is None  # alien version tag
    assert migrate_event(["not", "a", "dict"], seq=1) is None  # non-object JSON


def test_v0_frames_migrate_and_are_rebuild_consumable(tmp_path):
    log = tmp_path / "metadata" / "ops_events" / "events.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    # A round-1-era log: no schema_version, no seq on any line.
    log.write_text(
        "\n".join([
            json.dumps({"event_id": "e1", "ts": "t1", "kind": "promote", "path": "a.md"}),
            json.dumps({"event_id": "e2", "ts": "t2", "kind": "ideal.update", "rate": 1.0}),
            json.dumps({"event_id": "e3", "ts": "t3", "kind": "broadcast", "paths": ["a.md"]}),
        ]) + "\n",
        encoding="utf-8",
    )

    result = read_events(tmp_path, "metadata")
    assert result["quarantined"] == []
    events = result["events"]
    assert [entry["seq"] for entry in events] == [1, 2, 3]  # file line order
    assert all(entry["schema_version"] == EVENT_SCHEMA_VERSION for entry in events)

    # A round-3a rebuild walks the migrated log: domain kinds are addressable by seq.
    rebuild = [(entry["seq"], entry["path"]) for entry in events if entry["kind"] == "promote"]
    assert rebuild == [(1, "a.md")]

    # Appends continue past the virtual v0 max (globally monotonic).
    ctx = ApplicationContext(workspace_dir=str(tmp_path))
    assert emit_domain_event(ctx, "demote", {"path": "b.md"})["logged"] is True
    tail = read_domain_events(tmp_path, "metadata")[-1]
    assert tail["seq"] == 4 and tail["schema_version"] == EVENT_SCHEMA_VERSION


def test_seq_replay_interval_survives_out_of_order_read(tmp_path):
    ctx = ApplicationContext(workspace_dir=str(tmp_path))
    for index in range(5):
        emit_domain_event(ctx, "promote", {"path": f"digest/procedure/p{index}.md"})
    assert [entry["seq"] for entry in read_events(tmp_path, "metadata")["events"]] == [1, 2, 3, 4, 5]

    # Physically shuffle the stored lines (out-of-order read): each frame
    # carries its own seq, so replay order stays restorable.
    log = tmp_path / "metadata" / "ops_events" / "events.jsonl"
    lines = log.read_text(encoding="utf-8").splitlines()
    log.write_text("\n".join(lines[i] for i in (3, 0, 4, 2, 1)) + "\n", encoding="utf-8")

    reread = read_events(tmp_path, "metadata")["events"]
    assert [entry["seq"] for entry in reread] == [4, 1, 5, 3, 2]  # physical order, own seqs kept
    replay = sorted(reread, key=lambda entry: entry["seq"])
    assert [entry["path"] for entry in replay] == [f"digest/procedure/p{i}.md" for i in range(5)]

    # Replay interval [2, 4] by seq cursor: exactly the middle three, in order.
    window = [entry for entry in replay if 2 <= entry["seq"] <= 4]
    assert [entry["path"] for entry in window] == [
        "digest/procedure/p1.md",
        "digest/procedure/p2.md",
        "digest/procedure/p3.md",
    ]


def test_unknown_version_frames_are_quarantined_and_rest_returns(tmp_path):
    log = tmp_path / "metadata" / "ops_events" / "events.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(
        "\n".join([
            json.dumps({"event_id": "ok", "ts": "t", "kind": "promote", "schema_version": 1, "seq": 1, "path": "a.md"}),
            json.dumps({"event_id": "future", "ts": "t", "kind": "promote", "schema_version": 2, "seq": 2, "path": "b.md"}),
            json.dumps({"event_id": "alien", "ts": "t", "kind": "demote", "schema_version": "x", "path": "c.md"}),
            "{broken line",
        ]) + "\n",
        encoding="utf-8",
    )

    result = read_events(tmp_path, "metadata")
    assert [entry["event_id"] for entry in result["events"]] == ["ok"]
    assert [entry["event_id"] for entry in result["quarantined"]] == ["future", "alien"]  # corrupt line skipped
    # Legacy events-only view excludes the quarantined frames.
    assert [entry["event_id"] for entry in read_domain_events(tmp_path, "metadata")] == ["ok"]

    # Appends keep working and stay monotonic against the stored seqs
    # (max stored seq 2, 3 parseable entries -> next seq 4).
    ctx = ApplicationContext(workspace_dir=str(tmp_path))
    assert emit_domain_event(ctx, "demote", {"path": "d.md"})["logged"] is True
    assert read_domain_events(tmp_path, "metadata")[-1]["seq"] == 4


def test_missing_log_reads_empty(tmp_path):
    assert read_events(tmp_path, "metadata") == {"events": [], "quarantined": []}
    assert read_domain_events(tmp_path, "metadata") == []

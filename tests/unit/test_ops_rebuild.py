"""Ledger replay: rebuild state from the event log, detect on-disk drift.

Round-3a semantics are narrowed to what the round-1 event spec reconstructs
exactly: muscle set from promote/demote, ideal point from ideal.update, and
the deployed policy from policy.deploy events. Missing event categories report
unreconstructible; a missing ledger skips instead of claiming drift.
"""

import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from reme.components import ApplicationContext
from reme.components.as_decision_model.base_as_decision_model import BaseAsDecisionModel
from reme.components.file_store import BaseFileStore
from reme.components.runtime_context import RuntimeContext
from reme.steps.ops.connector import EventLedger, emit_domain_event
from reme.steps.ops.multi_objective import (
    IDEAL_FLOOR,
    atomic_write_text,
    ideal_point_path,
    load_ideal_point,
    save_ideal_point,
)
from reme.steps.ops.rebuild import (
    OpsLedgerReplayStep,
    diff_state,
    drift_check,
    rebuild_ideal_point,
    rebuild_muscle_set,
    rebuild_policy_chain,
)
from reme.steps.ops.replay import load_deployed_policy_file, policy_path, save_deployed_policy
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


def _seed_usage(tmp_path, records: list[dict]):
    usage = tmp_path / "metadata" / "ops_usage" / "usage.jsonl"
    usage.parent.mkdir(parents=True, exist_ok=True)
    with usage.open("a", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _log_events(tmp_path, events: list[dict]) -> None:
    """Append synthetic events through the real ledger (v1 frames with seq)."""
    ledger = EventLedger(tmp_path, "metadata")
    for index, event in enumerate(events, start=1):
        ledger.record_event(event.get("event_id", f"evt-{index}"), event)


def _policy_record(version: int, min_solved: int) -> dict:
    return {
        "params": {"name": f"grid-min_solved={min_solved}", "min_solved": min_solved},
        "replay_score": 0.42,
        "hypervolume": 0.5,
        "false_rate": 0.08,
        "deployed_at": "2026-11-20T03:30:00",
        "policy_version": version,
    }


# ----- pure rebuild functions -------------------------------------------------


def test_rebuild_muscle_set_folds_promote_and_demote():
    events = [
        {"seq": 1, "kind": "promote", "path": "digest/procedure/a.md", "to": "digest/muscle/a.md"},
        {"seq": 2, "kind": "promote", "path": "digest/procedure/b.md", "to": "digest/muscle/b.md"},
        {"seq": 3, "kind": "demote", "path": "digest/muscle/a.md", "demoted_to": "digest/procedure/a.md"},
        {"seq": 4, "kind": "ideal.update", "rate": 1.0},  # not muscle evidence
    ]
    rebuilt = rebuild_muscle_set(events)
    assert rebuilt["state"] == ["digest/muscle/b.md"]
    assert rebuilt["events_used"] == 3 and rebuilt["last_seq"] == 3

    empty = rebuild_muscle_set([])
    assert empty["state"] == [] and empty["events_used"] == 0  # unreconstructible, not "empty muscle"


def test_rebuild_ideal_point_last_update_wins():
    events = [
        {"seq": 1, "kind": "ideal.update", "rate": 1.0, "solved": 3.0, "breadth": 1.0},
        {"seq": 2, "kind": "promote", "to": "digest/muscle/x.md"},
        {"seq": 3, "kind": "ideal.update", "rate": 1.0, "solved": 7.0, "breadth": 2.0},
    ]
    rebuilt = rebuild_ideal_point(events)
    assert rebuilt["state"] == {"rate": 1.0, "solved": 7.0, "breadth": 2.0}
    assert rebuilt["events_used"] == 2 and rebuilt["last_seq"] == 3
    assert rebuild_ideal_point([])["state"] is None


def test_rebuild_policy_chain_replays_deploys():
    events = [
        {"seq": 1, "kind": "policy.deploy", "policy": {"policy_version": 1, "params": {"min_solved": 2}}},
        {"seq": 2, "kind": "policy.deploy", "policy": {"policy_version": 2, "params": {"min_solved": 3}}},
    ]
    rebuilt = rebuild_policy_chain(events)
    assert rebuilt["state"]["policy_version"] == 2  # last deploy is the live one
    assert [entry["seq"] for entry in rebuilt["chain"]] == [1, 2]
    assert rebuilt["events_used"] == 2
    assert rebuild_policy_chain([])["state"] is None


def test_diff_state_set_and_dict_modes():
    set_diff = diff_state({"a.md", "b.md"}, {"b.md", "c.md"})
    assert set_diff["matches"] is False
    assert set_diff["only_in_rebuilt"] == ["a.md"]
    assert set_diff["only_on_disk"] == ["c.md"]
    assert diff_state({"a.md"}, {"a.md"})["matches"] is True

    dict_diff = diff_state({"rate": 1.0, "solved": 7.0}, {"rate": 1.0, "solved": 3.0})
    assert dict_diff["matches"] is False
    assert dict_diff["mismatched"]["solved"] == {"rebuilt": 7.0, "on_disk": 3.0}
    assert diff_state({"rate": 1.0}, {"rate": 1.0})["matches"] is True


def test_drift_check_reports_unreconstructible_not_drift():
    assert drift_check({"state": None, "events_used": 0}, {"anything": 1})["status"] == "unreconstructible"
    matched = drift_check({"state": ["m.md"], "events_used": 1, "last_seq": 2}, {"m.md"})
    assert matched["status"] == "match" and matched["last_seq"] == 2
    drifted = drift_check({"state": ["m.md"], "events_used": 1}, set())
    assert drifted["status"] == "drift" and drifted["only_in_rebuilt"] == ["m.md"]


# ----- step: skip / drift / match ---------------------------------------------


def _step(tmp_path, **kwargs):
    return OpsLedgerReplayStep(app_context=ApplicationContext(workspace_dir=str(tmp_path)), file_store=_store(tmp_path), **kwargs)


@pytest.mark.asyncio
async def test_missing_ledger_skips_instead_of_drift(tmp_path):
    (tmp_path / "digest" / "muscle").mkdir(parents=True)
    (tmp_path / "digest" / "muscle" / "a.md").write_text("body", encoding="utf-8")
    save_ideal_point(ideal_point_path(tmp_path, "metadata"), {"rate": 1.0, "solved": 7.0, "breadth": 2.0})

    response = await _step(tmp_path)(RuntimeContext())
    replay = response.metadata["ledger_replay"]
    assert replay["skipped"] == "ledger unavailable"
    assert replay["drift"] is False and replay["checks"] == {}


@pytest.mark.asyncio
async def test_synthetic_chain_rebuild_matches_on_disk_state(tmp_path):
    (tmp_path / "digest" / "muscle").mkdir(parents=True)
    (tmp_path / "digest" / "muscle" / "b.md").write_text("body", encoding="utf-8")
    save_ideal_point(ideal_point_path(tmp_path, "metadata"), {"rate": 1.0, "solved": 7.0, "breadth": 2.0})
    record = _policy_record(version=2, min_solved=3)
    save_deployed_policy(tmp_path, "metadata", record)

    _log_events(tmp_path, [
        {"kind": "promote", "path": "digest/procedure/a.md", "to": "digest/muscle/a.md", "promoted_by": "tchebycheff"},
        {"kind": "promote", "path": "digest/procedure/b.md", "to": "digest/muscle/b.md", "promoted_by": "decision-model"},
        {"kind": "demote", "path": "digest/muscle/a.md", "demoted_to": "digest/procedure/a.md", "heat": 0.1},
        {"kind": "ideal.update", "rate": 1.0, "solved": 7.0, "breadth": 2.0, "scanned_at": "t1"},
        {"kind": "policy.deploy", "path": "metadata/ops_policy/policy.json", "policy": record},
    ])

    response = await _step(tmp_path)(RuntimeContext())
    replay = response.metadata["ledger_replay"]
    assert replay["skipped"] == ""
    assert replay["drift"] is False and replay["drifted"] == []
    assert replay["events"] == 5 and replay["policy_chain"] == 1
    assert {name: check["status"] for name, check in replay["checks"].items()} == {
        "muscle": "match",
        "ideal_point": "match",
        "policy": "match",
    }


@pytest.mark.asyncio
async def test_tampered_ideal_point_hits_drift(tmp_path):
    (tmp_path / "digest" / "muscle").mkdir(parents=True)
    (tmp_path / "digest" / "muscle" / "a.md").write_text("body", encoding="utf-8")
    save_ideal_point(ideal_point_path(tmp_path, "metadata"), {"rate": 1.0, "solved": 9.0, "breadth": 1.0})  # tampered
    record = _policy_record(1, 2)
    save_deployed_policy(tmp_path, "metadata", record)  # policy file agrees with its event

    _log_events(tmp_path, [
        {"kind": "promote", "path": "digest/procedure/a.md", "to": "digest/muscle/a.md"},
        {"kind": "ideal.update", "rate": 1.0, "solved": 7.0, "breadth": 2.0, "scanned_at": "t1"},
        {"kind": "policy.deploy", "path": "metadata/ops_policy/policy.json", "policy": record},
    ])

    response = await _step(tmp_path)(RuntimeContext())
    replay = response.metadata["ledger_replay"]
    assert replay["drift"] is True and replay["drifted"] == ["ideal_point"]
    ideal_check = replay["checks"]["ideal_point"]
    assert ideal_check["status"] == "drift"
    assert ideal_check["mismatched"]["solved"] == {"rebuilt": 7.0, "on_disk": 9.0}
    # muscle and policy still match — the report is per-item, not all-or-nothing
    assert replay["checks"]["muscle"]["status"] == "match"
    assert replay["checks"]["policy"]["status"] == "match"


@pytest.mark.asyncio
async def test_missing_event_category_is_unreconstructible(tmp_path):
    # promote events exist, but no ideal.update / policy.deploy ever landed.
    (tmp_path / "digest" / "muscle").mkdir(parents=True)
    (tmp_path / "digest" / "muscle" / "a.md").write_text("body", encoding="utf-8")
    save_ideal_point(ideal_point_path(tmp_path, "metadata"), {"rate": 1.0, "solved": 7.0, "breadth": 2.0})
    save_deployed_policy(tmp_path, "metadata", _policy_record(1, 2))

    _log_events(tmp_path, [
        {"kind": "promote", "path": "digest/procedure/a.md", "to": "digest/muscle/a.md"},
    ])

    response = await _step(tmp_path)(RuntimeContext())
    replay = response.metadata["ledger_replay"]
    assert replay["checks"]["muscle"]["status"] == "match"
    assert replay["checks"]["ideal_point"]["status"] == "unreconstructible"
    assert replay["checks"]["policy"]["status"] == "unreconstructible"
    assert replay["drift"] is False  # absence of evidence is never spun into drift


@pytest.mark.asyncio
async def test_muscle_drift_when_ledger_and_disk_disagree(tmp_path):
    (tmp_path / "digest" / "muscle").mkdir(parents=True)
    (tmp_path / "digest" / "muscle" / "logged.md").write_text("body", encoding="utf-8")
    (tmp_path / "digest" / "muscle" / "unlogged.md").write_text("body", encoding="utf-8")

    _log_events(tmp_path, [
        {"kind": "promote", "path": "digest/procedure/l.md", "to": "digest/muscle/logged.md"},
        {"kind": "promote", "path": "digest/procedure/g.md", "to": "digest/muscle/ghost.md"},  # never on disk
    ])

    response = await _step(tmp_path)(RuntimeContext())
    replay = response.metadata["ledger_replay"]
    muscle = replay["checks"]["muscle"]
    assert muscle["status"] == "drift"
    assert muscle["only_in_rebuilt"] == ["digest/muscle/ghost.md"]
    assert muscle["only_on_disk"] == ["digest/muscle/unlogged.md"]
    assert replay["drifted"] == ["muscle"]


# ----- real promotion paths feed the rebuild (dual path) ----------------------


def _promote_child(ctx, tmp_path) -> OpsMusclePromoteStep:
    child = OpsMusclePromoteStep(app_context=ctx, file_store=_store(tmp_path))
    child.run_job = AsyncMock(side_effect=lambda name, **kw: Mock(success=True, answer="ok"))
    return child


@pytest.mark.asyncio
async def test_judge_path_promotion_events_participate_in_rebuild(tmp_path):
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
        as_decision_model=FakeDecision(probability=0.9),
        auto_promote=True,
    )
    step.run_job = AsyncMock(side_effect=dispatch)
    judge_response = await step(RuntimeContext(paths=[SOP]))
    assert len(judge_response.metadata["judge"]["promoted"]) == 1

    # The promoted file exists on disk exactly where the event says it went.
    (tmp_path / "digest" / "muscle").mkdir(parents=True, exist_ok=True)
    (tmp_path / "digest" / "muscle" / "disk-space-cleanup.md").write_text("body", encoding="utf-8")

    replay = await OpsLedgerReplayStep(app_context=ctx, file_store=_store(tmp_path))(RuntimeContext())
    checks = replay.metadata["ledger_replay"]["checks"]
    assert checks["muscle"]["status"] == "match"
    assert checks["muscle"]["events_used"] == 1
    assert checks["ideal_point"]["status"] == "unreconstructible"  # judge path logs no ideal.update
    assert replay.metadata["ledger_replay"]["drift"] is False


@pytest.mark.asyncio
async def test_scan_path_events_rebuild_muscle_and_ideal_point(tmp_path):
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
        return await child(RuntimeContext(
            path=kwargs["path"],
            promotion_score=kwargs.get("promotion_score"),
            judge_probability=kwargs.get("judge_probability"),
        ))

    scan = OpsPromotionScanStep(
        app_context=ctx,
        file_store=_store(tmp_path),
        as_decision_model=FakeDecision(probability=0.9),
        decision_fast_track=True,
        fast_track_min_solved=1,
    )
    scan.run_job = AsyncMock(side_effect=dispatch)
    scan_response = await scan(RuntimeContext())
    meta = scan_response.metadata["promotion"]
    assert len(meta["promoted"]) + len(meta["fast_tracked"]) == 2

    # On-disk muscle state mirrors the two promotions; ideal_point.json was
    # persisted by the scan itself (update+save) alongside the event.
    muscle_dir = tmp_path / "digest" / "muscle"
    muscle_dir.mkdir(parents=True, exist_ok=True)
    (muscle_dir / "fast.md").write_text("body", encoding="utf-8")
    (muscle_dir / "slow.md").write_text("body", encoding="utf-8")
    assert load_ideal_point(ideal_point_path(tmp_path, "metadata"))["solved"] == pytest.approx(7.0)

    replay = await OpsLedgerReplayStep(app_context=ctx, file_store=_store(tmp_path))(RuntimeContext())
    ledger_replay = replay.metadata["ledger_replay"]
    assert ledger_replay["checks"]["muscle"]["status"] == "match"
    assert ledger_replay["checks"]["ideal_point"]["status"] == "match"  # z* exactly mirrored by the event
    assert ledger_replay["checks"]["policy"]["status"] == "unreconstructible"
    assert ledger_replay["drift"] is False


# ----- round 3b: atomic writes + corruption recovery from the event chain -----


def test_truncated_policy_json_recovers_last_valid_record(tmp_path):
    record = _policy_record(version=3, min_solved=2)
    save_deployed_policy(tmp_path, "metadata", record)
    _log_events(tmp_path, [
        {"kind": "policy.deploy", "path": "metadata/ops_policy/policy.json", "policy": record},
    ])
    policy_path(tmp_path, "metadata").write_text('{"params": {"nam', encoding="utf-8")  # crash-torn file

    loaded = load_deployed_policy_file(tmp_path, "metadata")
    assert loaded == record  # last valid record recovered from the policy.deploy chain
    assert loaded["replay_score"] == pytest.approx(0.42)  # never-regress: no -inf reset


def test_truncated_ideal_point_recovers_last_update(tmp_path):
    path = ideal_point_path(tmp_path, "metadata")
    save_ideal_point(path, {"rate": 1.0, "solved": 7.0, "breadth": 2.0})
    _log_events(tmp_path, [
        {"kind": "ideal.update", "rate": 1.0, "solved": 7.0, "breadth": 2.0, "scanned_at": "t1"},
    ])
    path.write_text('{"rate": 1.0, "solv', encoding="utf-8")  # crash-torn file

    assert load_ideal_point(path) == {"rate": 1.0, "solved": 7.0, "breadth": 2.0}


def test_corrupt_files_without_events_behave_exactly_as_before(tmp_path):
    policy_file = policy_path(tmp_path, "metadata")
    policy_file.parent.mkdir(parents=True, exist_ok=True)
    policy_file.write_text("{corrupt", encoding="utf-8")
    assert load_deployed_policy_file(tmp_path, "metadata") == {}  # {} as before, incl. non-object JSON
    policy_file.write_text("[1, 2]", encoding="utf-8")
    assert load_deployed_policy_file(tmp_path, "metadata") == {}

    ideal_file = ideal_point_path(tmp_path, "metadata")
    ideal_file.parent.mkdir(parents=True, exist_ok=True)
    ideal_file.write_text("{corrupt", encoding="utf-8")
    assert load_ideal_point(ideal_file) == dict(IDEAL_FLOOR)  # floors as before

    # Missing files keep the legacy silent-absent semantics (no recovery fan-out).
    assert load_deployed_policy_file(tmp_path, "metadata" + "_absent") == {}
    assert load_ideal_point(ideal_point_path(tmp_path, "metadata_absent")) == dict(IDEAL_FLOOR)


def test_atomic_write_interrupt_keeps_last_complete_state(tmp_path, monkeypatch):
    path = ideal_point_path(tmp_path, "metadata")
    save_ideal_point(path, {"rate": 1.0, "solved": 7.0, "breadth": 2.0})

    def crash_mid_rename(src, dst):
        raise OSError("process died between tmp write and rename")

    monkeypatch.setattr(os, "replace", crash_mid_rename)
    with pytest.raises(OSError):
        save_ideal_point(path, {"rate": 0.5, "solved": 1.0, "breadth": 0.0})
    monkeypatch.undo()

    # The target still holds the last complete state; the torn candidate
    # stayed in the .tmp sibling and is never read by the loader.
    assert load_ideal_point(path) == {"rate": 1.0, "solved": 7.0, "breadth": 2.0}
    assert path.with_name(path.name + ".tmp").exists()
    path.with_name(path.name + ".tmp").unlink()  # a later save replaces it cleanly


def test_torn_tmp_candidate_is_never_read(tmp_path):
    path = ideal_point_path(tmp_path, "metadata")
    atomic_write_text(path, json.dumps({"rate": 1.0, "solved": 7.0, "breadth": 2.0}))
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text('{"rate": 1.0, "sol', encoding="utf-8")  # half-written leftover

    assert load_ideal_point(path) == {"rate": 1.0, "solved": 7.0, "breadth": 2.0}
    # The next save overwrites the stale tmp and the target atomically.
    save_ideal_point(path, {"rate": 1.0, "solved": 9.0, "breadth": 3.0})
    assert load_ideal_point(path) == {"rate": 1.0, "solved": 9.0, "breadth": 3.0}
    assert not tmp.exists()


def test_policy_and_ideal_save_are_atomic_renames(tmp_path):
    policy_file = policy_path(tmp_path, "metadata")
    save_deployed_policy(tmp_path, "metadata", _policy_record(1, 2))
    assert policy_file.is_file() and not policy_file.with_name(policy_file.name + ".tmp").exists()

    ideal_file = ideal_point_path(tmp_path, "metadata")
    save_ideal_point(ideal_file, {"rate": 1.0, "solved": 3.0, "breadth": 1.0})
    assert ideal_file.is_file() and not ideal_file.with_name(ideal_file.name + ".tmp").exists()
    assert load_ideal_point(ideal_file)["solved"] == pytest.approx(3.0)


# ----- review fix: corruption must surface in the drift audit, not be
# laundered into a phantom match by the round-3b recovering loaders ----------


@pytest.mark.asyncio
async def test_corrupt_files_report_corrupt_instead_of_phantom_match(tmp_path):
    (tmp_path / "digest" / "muscle").mkdir(parents=True)
    (tmp_path / "digest" / "muscle" / "a.md").write_text("body", encoding="utf-8")
    record = _policy_record(2, 3)
    save_deployed_policy(tmp_path, "metadata", record)
    save_ideal_point(ideal_point_path(tmp_path, "metadata"), {"rate": 1.0, "solved": 7.0, "breadth": 2.0})
    ledger = EventLedger(tmp_path, "metadata")
    for index, event in enumerate([
        {"kind": "promote", "path": "digest/procedure/a.md", "to": "digest/muscle/a.md"},
        {"kind": "ideal.update", "rate": 1.0, "solved": 7.0, "breadth": 2.0, "scanned_at": "t1"},
        {"kind": "policy.deploy", "path": "metadata/ops_policy/policy.json", "policy": record},
    ], start=1):
        ledger.record_event(f"evt-{index}", event)

    # Tear both files AFTER the events landed: the round-3b loaders would
    # recover them from this very chain — the audit must still see the tear.
    (tmp_path / "metadata" / "ops_policy" / "policy.json").write_text('{"par', encoding="utf-8")
    ideal_point_path(tmp_path, "metadata").write_text('{"rat', encoding="utf-8")

    step = OpsLedgerReplayStep(app_context=ApplicationContext(workspace_dir=str(tmp_path)), file_store=_store(tmp_path))
    response = await step(RuntimeContext())
    replay = response.metadata["ledger_replay"]
    checks = replay["checks"]
    assert checks["ideal_point"]["status"] == "corrupt"
    assert checks["policy"]["status"] == "corrupt"
    assert checks["muscle"]["status"] == "match"
    assert replay["drift"] is True
    assert replay["drifted"] == ["ideal_point", "policy"]  # corruption counts into the drift summary


@pytest.mark.asyncio
async def test_corrupt_file_with_no_events_still_reports_corrupt(tmp_path):
    # Corruption is a fact about the disk even when nothing can be rebuilt
    # (a ledger must exist, else the whole replay skips).
    (tmp_path / "metadata" / "ops_policy").mkdir(parents=True, exist_ok=True)
    (tmp_path / "metadata" / "ops_policy" / "policy.json").write_text("{corrupt", encoding="utf-8")
    EventLedger(tmp_path, "metadata").record_event("evt-unrelated", {"kind": "promote", "to": "digest/muscle/x.md"})

    step = OpsLedgerReplayStep(app_context=ApplicationContext(workspace_dir=str(tmp_path)), file_store=_store(tmp_path))
    response = await step(RuntimeContext())
    replay = response.metadata["ledger_replay"]
    assert replay["checks"]["policy"]["status"] == "corrupt"
    assert replay["checks"]["policy"]["events_used"] == 0  # context kept alongside the verdict


def test_read_raw_state_states(tmp_path):
    from reme.steps.ops.rebuild import RAW_ABSENT, RAW_CORRUPT, RAW_OK, read_raw_state

    path = tmp_path / "state.json"
    assert read_raw_state(path) == (RAW_ABSENT, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"k": 1}', encoding="utf-8")
    assert read_raw_state(path) == (RAW_OK, {"k": 1})
    path.write_text("{corrupt", encoding="utf-8")
    assert read_raw_state(path) == (RAW_CORRUPT, None)
    path.write_text("[1, 2]", encoding="utf-8")
    assert read_raw_state(path) == (RAW_CORRUPT, None)  # non-object JSON is corrupt too

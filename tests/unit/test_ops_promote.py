"""Ops muscle promotion: threshold scan, fast track, and the promote step contract."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from reme.components import ApplicationContext
from reme.components.as_decision_model.base_as_decision_model import BaseAsDecisionModel
from reme.components.file_store import BaseFileStore
from reme.components.runtime_context import RuntimeContext
from reme.steps.ops.connector import EventLedger
from reme.steps.ops.promote import (
    OpsMusclePromoteStep,
    OpsPromotionScanStep,
    load_deployed_policy,
    promotion_candidates,
)

SOP = "digest/procedure/disk-space-cleanup.md"


class FakeDecision(BaseAsDecisionModel):
    """Callable decision model returning a fixed probability for every question."""

    def __init__(self, probability: float = 0.95, **kwargs):
        super().__init__(**kwargs)
        self.probability = probability
        self.calls = []

    async def __call__(self, state, questions):
        self.calls.append((state, questions))
        content = {name: SimpleNamespace(type="binary_answer", probability=self.probability) for name in questions}
        return SimpleNamespace(content=content, usage=None, model="fake")


def _store(tmp_path):
    store = Mock(spec=BaseFileStore)
    store.workspace_path = tmp_path
    return store


def test_promotion_candidates_filters_and_orders():
    usage_stats = {
        "digest/procedure/good.md": {"solved": 9, "failed": 1, "success_rate": 0.9},
        "digest/procedure/best.md": {"solved": 12, "failed": 0, "success_rate": 1.0},
        "digest/procedure/too-few.md": {"solved": 2, "failed": 0, "success_rate": 1.0},
        "digest/procedure/too-flaky.md": {"solved": 8, "failed": 4, "success_rate": 0.6667},
        "digest/muscle/already.md": {"solved": 20, "failed": 0, "success_rate": 1.0},
        "daily/2026-11-06/n.md": {"solved": 30, "failed": 0, "success_rate": 1.0},
    }
    candidates = promotion_candidates(
        usage_stats,
        procedure_dir="digest/procedure",
        min_solved=5,
        min_success_rate=0.8,
    )
    assert [path for path, _ in candidates] == ["digest/procedure/best.md", "digest/procedure/good.md"]
    assert candidates[0][1]["solved"] == 12


def _step(tmp_path, **kwargs):
    return OpsMusclePromoteStep(
        app_context=ApplicationContext(workspace_dir=str(tmp_path)),
        file_store=_store(tmp_path),
        **kwargs,
    )


def _seed_usage(tmp_path, records: list[dict]):
    usage = tmp_path / "metadata" / "ops_usage" / "usage.jsonl"
    usage.parent.mkdir(parents=True, exist_ok=True)
    with usage.open("a", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _seed_policy(tmp_path, params: dict):
    """Deploy a dreamed policy the way ops_policy_evolve would."""
    path = tmp_path / "metadata" / "ops_policy" / "policy.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"params": params, "replay_score": 0.9}), encoding="utf-8")


def _scan(tmp_path, **kwargs) -> OpsPromotionScanStep:
    return OpsPromotionScanStep(
        app_context=ApplicationContext(workspace_dir=str(tmp_path)),
        file_store=_store(tmp_path),
        **kwargs,
    )


def _seed_floor_world(tmp_path):
    """below-floor (solved 2, rate 1.0) is feasible under a 1/0.5 policy only."""
    (tmp_path / "digest" / "procedure").mkdir(parents=True)
    for name in ("below-floor.md", "above-floor.md"):
        (tmp_path / "digest" / "procedure" / name).write_text("body", encoding="utf-8")
    _seed_usage(tmp_path, [
        {"ts": "t1", "path": "digest/procedure/below-floor.md", "outcome": "solved"},
        {"ts": "t2", "path": "digest/procedure/below-floor.md", "outcome": "solved"},
        *[{"ts": f"t{i}", "path": "digest/procedure/above-floor.md", "outcome": "solved"} for i in range(3, 9)],
    ])
    _seed_policy(tmp_path, {"name": "dreamed-loose", "min_solved": 1, "min_success_rate": 0.5})


# ----- round 6: hard evidence floors vs searchable policy -----


@pytest.mark.asyncio
async def test_deployed_policy_clamped_to_hard_floors(tmp_path):
    """A dreamed min_solved=1/rate=0.5 policy cannot search the floor away."""
    _seed_floor_world(tmp_path)
    step = _scan(tmp_path, min_solved_floor=5, min_success_rate_floor=0.8)
    step.run_job = AsyncMock(return_value=Mock(success=True, answer="promoted"))
    response = await step(RuntimeContext())

    paths = [candidate["path"] for candidate in response.metadata["promotion"]["candidates"]]
    assert "digest/procedure/above-floor.md" in paths
    assert "digest/procedure/below-floor.md" not in paths  # clamped: infeasible under 5/0.8
    assert "min_solved=5" in response.answer and "min_success_rate=0.8" in response.answer


@pytest.mark.asyncio
async def test_explicit_kwargs_outrank_hard_floors(tmp_path):
    """An explicit deployment choice is the one thing above the floors."""
    _seed_floor_world(tmp_path)
    step = _scan(
        tmp_path,
        min_solved_floor=5,
        min_success_rate_floor=0.8,
        min_solved=2,
        min_success_rate=0.6,
    )
    step.run_job = AsyncMock(return_value=Mock(success=True, answer="promoted"))
    response = await step(RuntimeContext())

    paths = [candidate["path"] for candidate in response.metadata["promotion"]["candidates"]]
    assert "digest/procedure/below-floor.md" in paths  # explicit 2/0.6 beats floor 5/0.8
    assert "min_solved=2" in response.answer and "min_success_rate=0.6" in response.answer


@pytest.mark.asyncio
async def test_no_floors_keeps_policy_semantics_identical(tmp_path):
    """Without floors the dreamed policy applies verbatim, as before."""
    _seed_floor_world(tmp_path)
    step = _scan(tmp_path)
    step.run_job = AsyncMock(return_value=Mock(success=True, answer="promoted"))
    response = await step(RuntimeContext())

    paths = [candidate["path"] for candidate in response.metadata["promotion"]["candidates"]]
    assert "digest/procedure/below-floor.md" in paths  # policy 1/0.5 applies unchanged
    assert "min_solved=1" in response.answer and "min_success_rate=0.5" in response.answer


@pytest.mark.asyncio
async def test_promote_step_moves_and_stamps_frontmatter(tmp_path):
    source = tmp_path / "digest" / "procedure" / "disk-full.md"
    source.parent.mkdir(parents=True)
    source.write_text("---\nname: disk-full\n---\nRunbook body\n", encoding="utf-8")

    step = _step(tmp_path)
    step.run_job = AsyncMock(
        side_effect=[
            Mock(success=True, answer="Moved"),
            Mock(success=True, answer="stamped"),
        ],
    )
    response = await step(RuntimeContext(path="digest/procedure/disk-full.md"))

    assert response.success is True
    assert response.metadata["promoted"] == {"from": "digest/procedure/disk-full.md", "to": "digest/muscle/disk-full.md"}
    move_call = step.run_job.await_args_list[0]
    assert move_call.args[0] == "move"
    assert move_call.kwargs == {
        "src_path": "digest/procedure/disk-full.md",
        "dst_path": "digest/muscle/disk-full.md",
        "overwrite": True,
    }
    stamp_call = step.run_job.await_args_list[1]
    assert stamp_call.args[0] == "frontmatter_update"
    assert stamp_call.kwargs["path"] == "digest/muscle/disk-full.md"
    assert stamp_call.kwargs["metadata"]["memory_type"] == "muscle"
    assert stamp_call.kwargs["metadata"]["verified_status"] == "unconfirmed"  # neutral default; audit upgrades
    assert "promoted_by" not in stamp_call.kwargs["metadata"]
    # downstream reflex-card step consumes this context entry
    assert step.context["promoted"] == {"from": "digest/procedure/disk-full.md", "to": "digest/muscle/disk-full.md"}


@pytest.mark.asyncio
async def test_promote_step_stamps_decision_model_verdict(tmp_path):
    source = tmp_path / SOP
    source.parent.mkdir(parents=True)
    source.write_text("body", encoding="utf-8")
    step = _step(tmp_path)
    step.run_job = AsyncMock(
        side_effect=[
            Mock(success=True, answer="Moved"),
            Mock(success=True, answer="stamped"),
        ],
    )
    response = await step(RuntimeContext(path=SOP, judge_probability=0.93))

    assert response.success is True
    stamp_call = step.run_job.await_args_list[1]
    metadata = stamp_call.kwargs["metadata"]
    assert metadata["promoted_by"] == "decision-model"
    assert metadata["judge_probability"] == pytest.approx(0.93)


@pytest.mark.parametrize(
    "path,expected_error",
    [
        ("", "path is required"),
        ("daily/2026-11-06/n.md", "only long-term digest"),
        ("digest/muscle/a.md", "only long-term digest"),
        ("digest/procedure/missing.md", "does not exist"),
    ],
    ids=["empty", "daily", "muscle", "missing"],
)
@pytest.mark.asyncio
async def test_promote_step_validations(tmp_path, path, expected_error):
    (tmp_path / "digest" / "procedure").mkdir(parents=True)
    step = _step(tmp_path)
    step.run_job = AsyncMock()
    response = await step(RuntimeContext(path=path))
    assert response.success is False
    assert expected_error in response.answer
    step.run_job.assert_not_awaited()


@pytest.mark.asyncio
async def test_promote_step_propagates_move_failure(tmp_path):
    source = tmp_path / "digest" / "procedure" / "a.md"
    source.parent.mkdir(parents=True)
    source.write_text("body", encoding="utf-8")
    step = _step(tmp_path)
    step.run_job = AsyncMock(return_value=Mock(success=False, answer="dst exists"))
    response = await step(RuntimeContext(path="digest/procedure/a.md"))
    assert response.success is False
    assert "dst exists" in response.answer
    assert step.run_job.await_count == 1


@pytest.mark.asyncio
async def test_scan_fast_track_promotes_confident_low_usage_sop(tmp_path):
    """A SOP with usage below the thresholds is promoted on a confident verdict."""
    (tmp_path / "digest" / "procedure").mkdir(parents=True)
    source = tmp_path / SOP
    source.write_text("runbook body", encoding="utf-8")
    _seed_usage(tmp_path, [
        {"ts": "t1", "path": SOP, "outcome": "solved"},
        {"ts": "t2", "path": SOP, "outcome": "solved"},
    ])  # solved=2, rate=1.0: below min_solved=5 -> only the fast track can take it

    step = OpsPromotionScanStep(
        app_context=ApplicationContext(workspace_dir=str(tmp_path)),
        file_store=_store(tmp_path),
        as_decision_model=FakeDecision(probability=0.9),
        decision_fast_track=True,
        fast_track_min_solved=1,
        muscle_worthy_threshold=0.8,
        evidence_threshold=0.6,
    )
    step.run_job = AsyncMock(return_value=Mock(success=True, answer="promoted"))
    response = await step(RuntimeContext())

    meta = response.metadata["promotion"]
    assert [entry["path"] for entry in meta["fast_tracked"]] == [SOP]
    promote_kwargs = step.run_job.await_args.kwargs
    assert promote_kwargs["judge_probability"] == pytest.approx(0.9)
    assert "decision model, 1 promoted" in response.answer


@pytest.mark.asyncio
async def test_scan_fast_track_skips_low_confidence(tmp_path):
    (tmp_path / "digest" / "procedure").mkdir(parents=True)
    source = tmp_path / SOP
    source.write_text("runbook body", encoding="utf-8")
    _seed_usage(tmp_path, [{"ts": "t1", "path": SOP, "outcome": "solved"}])

    step = OpsPromotionScanStep(
        app_context=ApplicationContext(workspace_dir=str(tmp_path)),
        file_store=_store(tmp_path),
        as_decision_model=FakeDecision(probability=0.2),
        decision_fast_track=True,
    )
    step.run_job = AsyncMock(return_value=Mock(success=True, answer="promoted"))
    response = await step(RuntimeContext())

    assert response.metadata["promotion"]["fast_tracked"] == []
    step.run_job.assert_not_awaited()


# ----- review fix: the scan policy loader recovers from the event chain too -----


def test_scan_policy_loader_recovers_params_from_event_chain(tmp_path):
    params = {"name": "dreamed", "min_solved": 1, "min_success_rate": 0.5}
    ledger = EventLedger(tmp_path, "metadata")
    ledger.record_event("evt-policy-1", {
        "kind": "policy.deploy",
        "path": "metadata/ops_policy/policy.json",
        "policy": {"params": params, "replay_score": 0.4, "policy_version": 1},
    })
    policy_file = tmp_path / "metadata" / "ops_policy" / "policy.json"
    policy_file.parent.mkdir(parents=True, exist_ok=True)
    policy_file.write_text('{"params": {"nam', encoding="utf-8")  # torn by a crash

    assert load_deployed_policy(tmp_path, "metadata") == params  # last deployed params, not builtin


def test_scan_policy_loader_params_shape_broken_recovers(tmp_path):
    params = {"name": "dreamed", "min_solved": 3, "min_success_rate": 0.7}
    ledger = EventLedger(tmp_path, "metadata")
    ledger.record_event("evt-policy-1", {
        "kind": "policy.deploy",
        "path": "metadata/ops_policy/policy.json",
        "policy": {"params": params, "replay_score": 0.4, "policy_version": 1},
    })
    policy_file = tmp_path / "metadata" / "ops_policy" / "policy.json"
    policy_file.parent.mkdir(parents=True, exist_ok=True)
    policy_file.write_text(json.dumps({"replay_score": 0.4}), encoding="utf-8")  # valid JSON, no usable params

    assert load_deployed_policy(tmp_path, "metadata") == params


def test_scan_policy_loader_unrecoverable_keeps_legacy_outcome(tmp_path):
    policy_file = tmp_path / "metadata" / "ops_policy" / "policy.json"
    policy_file.parent.mkdir(parents=True, exist_ok=True)
    policy_file.write_text("{corrupt", encoding="utf-8")  # no policy.deploy event in the chain

    assert load_deployed_policy(tmp_path, "metadata") == {}  # legacy {} outcome, now logged loudly
    assert load_deployed_policy(tmp_path, "metadata_absent") == {}  # absent file: silent-absent as before

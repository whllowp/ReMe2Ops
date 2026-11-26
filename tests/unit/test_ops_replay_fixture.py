"""Golden replay fixtures: frozen worlds + event chain, byte-exact semantics.

Dream-RSI §3: the frozen tree + deterministic replay is the ground truth for
counterfactual evaluation. The fixtures under ``tests/fixtures/ops`` freeze
one usage world set (multi-session / multi-device / repeated session solves)
and its round-1 event chain, and this module pins the outputs of the shared
counting rules, the replay simulator, and the round-3a rebuild to byte-exact
golden JSON:

- ``aggregate_usage`` (session_dedupe on AND off) via ``solved_session_key``;
- ``replay_once`` / ``replay_score`` (raw and independent_only evidence);
- ``rebuild_muscle_set`` / ``rebuild_ideal_point`` / ``rebuild_policy_chain``.

Any semantic drift in those rules — a renamed key, a changed fallback, a
reordered frontier — breaks these assertions. Regenerate goldens ONLY as part
of an explicit, reviewed semantic change (update the fixture, re-run, review
the diff).
"""

import json
import shutil
from pathlib import Path

from reme.steps.ops.connector import read_events
from reme.steps.ops.multi_objective import objective_vector
from reme.steps.ops.rebuild import (
    rebuild_ideal_point,
    rebuild_muscle_set,
    rebuild_policy_chain,
)
from reme.steps.ops.replay import (
    build_session_trees,
    policy_params,
    replay_once,
    replay_score,
)
from reme.steps.ops.usage import aggregate_usage, read_usage_records, solved_session_key

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "ops"
USAGE_WORLDS = FIXTURES / "usage_worlds.jsonl"
EVENT_LEDGER = FIXTURES / "event_ledger.jsonl"

REPLAY_PARAMS = policy_params({"name": "golden", "min_solved": 2, "min_success_rate": 0.6, "solved_cap": 10, "score_bar": 0.55})

GOLDEN_USAGE_ON = '{"digest/procedure/cache-flush.md": {"device_list": ["edge-b"], "devices": 1, "distinct_session_solved": 1, "failed": 0, "last_used": "2026-03-03T11:00:00", "solved": 2, "success_rate": 1.0, "total": 2}, "digest/procedure/cert-rotate.md": {"device_list": ["edge-b", "edge-c", "edge-a"], "devices": 3, "distinct_session_solved": 2, "failed": 1, "last_used": "2026-03-03T09:00:00", "solved": 3, "success_rate": 0.75, "total": 4}, "digest/procedure/disk-cleanup.md": {"device_list": ["edge-a", "edge-b"], "devices": 2, "distinct_session_solved": 3, "failed": 1, "last_used": "2026-03-02T09:00:00", "solved": 4, "success_rate": 0.8, "total": 5}}'
GOLDEN_USAGE_OFF = '{"digest/procedure/cache-flush.md": {"device_list": ["edge-b"], "devices": 1, "failed": 0, "last_used": "2026-03-03T11:00:00", "solved": 2, "success_rate": 1.0, "total": 2}, "digest/procedure/cert-rotate.md": {"device_list": ["edge-b", "edge-c", "edge-a"], "devices": 3, "failed": 1, "last_used": "2026-03-03T09:00:00", "solved": 3, "success_rate": 0.75, "total": 4}, "digest/procedure/disk-cleanup.md": {"device_list": ["edge-a", "edge-b"], "devices": 2, "failed": 1, "last_used": "2026-03-02T09:00:00", "solved": 4, "success_rate": 0.8, "total": 5}}'
GOLDEN_REPLAY_ONCE_RAW = '{"false_reflex": 2, "muscle_size": 3, "promotions": 3, "reflex_hits": 3, "total_failed": 2, "total_solved": 9}'
GOLDEN_REPLAY_ONCE_INDEPENDENT = '{"distinct_solved_by_path": {"digest/procedure/cache-flush.md": 1, "digest/procedure/cert-rotate.md": 2, "digest/procedure/disk-cleanup.md": 3}, "false_reflex": 2, "muscle_size": 3, "promotions": 3, "reflex_hits": 3, "total_failed": 2, "total_solved": 9}'
GOLDEN_REPLAY_SCORE_RAW = '{"counts": {"0.25": {"false_reflex": 0, "muscle_size": 0, "promotions": 0, "reflex_hits": 0, "total_failed": 2, "total_solved": 9}, "0.4": {"false_reflex": 2, "muscle_size": 3, "promotions": 3, "reflex_hits": 3, "total_failed": 2, "total_solved": 9}, "0.55": {"false_reflex": 2, "muscle_size": 3, "promotions": 3, "reflex_hits": 3, "total_failed": 2, "total_solved": 9}, "0.7": {"false_reflex": 2, "muscle_size": 3, "promotions": 3, "reflex_hits": 3, "total_failed": 2, "total_solved": 9}, "0.85": {"false_reflex": 2, "muscle_size": 3, "promotions": 3, "reflex_hits": 3, "total_failed": 2, "total_solved": 9}}, "false_rate": 0.4, "frontier": [{"bar": 0.25, "cost": 0, "quality": 0}, {"bar": 0.4, "cost": 3, "quality": 3}, {"bar": 0.55, "cost": 3, "quality": 3}, {"bar": 0.7, "cost": 3, "quality": 3}, {"bar": 0.85, "cost": 3, "quality": 3}], "hypervolume": 0.0, "score": -0.04}'
GOLDEN_REPLAY_SCORE_INDEPENDENT = '{"counts": {"0.25": {"distinct_solved_by_path": {"digest/procedure/cache-flush.md": 1, "digest/procedure/cert-rotate.md": 2, "digest/procedure/disk-cleanup.md": 3}, "false_reflex": 0, "muscle_size": 0, "promotions": 0, "reflex_hits": 0, "total_failed": 2, "total_solved": 9}, "0.4": {"distinct_solved_by_path": {"digest/procedure/cache-flush.md": 1, "digest/procedure/cert-rotate.md": 2, "digest/procedure/disk-cleanup.md": 3}, "false_reflex": 2, "muscle_size": 3, "promotions": 3, "reflex_hits": 3, "total_failed": 2, "total_solved": 9}, "0.55": {"distinct_solved_by_path": {"digest/procedure/cache-flush.md": 1, "digest/procedure/cert-rotate.md": 2, "digest/procedure/disk-cleanup.md": 3}, "false_reflex": 2, "muscle_size": 3, "promotions": 3, "reflex_hits": 3, "total_failed": 2, "total_solved": 9}, "0.7": {"distinct_solved_by_path": {"digest/procedure/cache-flush.md": 1, "digest/procedure/cert-rotate.md": 2, "digest/procedure/disk-cleanup.md": 3}, "false_reflex": 2, "muscle_size": 3, "promotions": 3, "reflex_hits": 3, "total_failed": 2, "total_solved": 9}, "0.85": {"distinct_solved_by_path": {"digest/procedure/cache-flush.md": 1, "digest/procedure/cert-rotate.md": 2, "digest/procedure/disk-cleanup.md": 3}, "false_reflex": 2, "muscle_size": 3, "promotions": 3, "reflex_hits": 3, "total_failed": 2, "total_solved": 9}}, "false_rate": 0.4, "frontier": [{"bar": 0.25, "cost": 0, "quality": 0}, {"bar": 0.4, "cost": 3, "quality": 3}, {"bar": 0.55, "cost": 3, "quality": 3}, {"bar": 0.7, "cost": 3, "quality": 3}, {"bar": 0.85, "cost": 3, "quality": 3}], "hypervolume": 0.0, "score": -0.04}'
GOLDEN_MUSCLE = '{"events_used": 3, "last_seq": 5, "state": ["digest/muscle/disk-cleanup.md"]}'
GOLDEN_IDEAL = '{"events_used": 2, "last_seq": 6, "state": {"breadth": 3.0, "rate": 1.0, "solved": 9.0}}'
GOLDEN_POLICY = '{"chain": [{"path": "metadata/ops_policy/policy.json", "policy": {"deployed_at": "2026-03-03T03:30:00", "params": {"min_solved": 2, "name": "grid-v1"}, "policy_version": 1, "replay_score": 0.31}, "seq": 4}, {"path": "metadata/ops_policy/policy.json", "policy": {"deployed_at": "2026-03-04T03:30:00", "params": {"min_solved": 3, "name": "grid-v2"}, "policy_version": 2, "replay_score": 0.42}, "seq": 7}], "events_used": 2, "last_seq": 7, "state": {"deployed_at": "2026-03-04T03:30:00", "params": {"min_solved": 3, "name": "grid-v2"}, "policy_version": 2, "replay_score": 0.42}}'


def _canonical(value) -> str:
    """The byte-exact form goldens are frozen in."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _records() -> list[dict]:
    return read_usage_records(USAGE_WORLDS)


def _ledger_events(tmp_path: Path) -> list[dict]:
    """Load the frozen event chain through the real round-2 reader."""
    log = tmp_path / "metadata" / "ops_events" / "events.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(EVENT_LEDGER, log)
    parsed = read_events(tmp_path, "metadata")
    assert parsed["quarantined"] == []  # the frozen chain is fully well-formed v1
    return parsed["events"]


def test_aggregate_usage_session_dedupe_matches_golden():
    stats = aggregate_usage(_records(), session_dedupe=True)
    assert _canonical(stats) == GOLDEN_USAGE_ON
    # The exact drift this fixture guards: s1 solved disk-cleanup twice; the
    # shared counting rule collapses it to one evidence (4 raw -> 3 distinct).
    disk = stats["digest/procedure/disk-cleanup.md"]
    assert disk["solved"] == 4 and disk["distinct_session_solved"] == 3
    # s4 spans devices (edge-b -> edge-c) but shares one session: still one evidence.
    cert = stats["digest/procedure/cert-rotate.md"]
    assert cert["solved"] == 3 and cert["distinct_session_solved"] == 2


def test_aggregate_usage_default_off_matches_golden():
    # Default off keeps the historical shape byte-identical: no dedupe key.
    stats = aggregate_usage(_records())
    assert _canonical(stats) == GOLDEN_USAGE_OFF
    assert all("distinct_session_solved" not in entry for entry in stats.values())


def test_shared_counting_rule_is_the_replay_agreement():
    # replay_once's per-path independent evidence view must equal the online
    # aggregate's distinct_session_solved (the 5.4-round agreement contract).
    trees = build_session_trees(_records())
    counts = replay_once(trees, REPLAY_PARAMS, independent_only=True)
    online = aggregate_usage(_records(), session_dedupe=True)
    for path, distinct in counts["distinct_solved_by_path"].items():
        assert distinct == online[path]["distinct_session_solved"]
    # And both sides call the same counting rule, not parallel re-implementations.
    record = {"session_id": "s9", "outcome": "solved"}
    assert solved_session_key(record, "record:0") == "s9"
    assert solved_session_key({"outcome": "solved"}, "record:0") == "record:0"  # unsessioned: own evidence


def test_replay_once_matches_golden():
    trees = build_session_trees(_records())
    assert _canonical(replay_once(trees, REPLAY_PARAMS)) == GOLDEN_REPLAY_ONCE_RAW
    assert _canonical(replay_once(trees, REPLAY_PARAMS, independent_only=True)) == GOLDEN_REPLAY_ONCE_INDEPENDENT


def test_objective_vector_matches_golden_shape():
    # The breadth/solved objective extraction over one frozen aggregate row.
    disk = aggregate_usage(_records(), session_dedupe=True)["digest/procedure/disk-cleanup.md"]
    vector = objective_vector(disk, solved_cap=10.0, total_devices=3, independent_only=True)
    assert _canonical(vector) == '{"breadth": 2, "rate": 0.8, "solved": 3}'
    raw = objective_vector(disk, independent_only=False)
    assert raw["solved"] == 4  # raw basis unaffected by the dedupe flag


def test_replay_score_matches_golden():
    trees = build_session_trees(_records())
    assert _canonical(replay_score(trees, REPLAY_PARAMS)) == GOLDEN_REPLAY_SCORE_RAW
    assert _canonical(replay_score(trees, REPLAY_PARAMS, independent_only=True)) == GOLDEN_REPLAY_SCORE_INDEPENDENT


def test_rebuild_from_fixture_ledger_matches_golden(tmp_path):
    events = _ledger_events(tmp_path)
    assert _canonical(rebuild_muscle_set(events)) == GOLDEN_MUSCLE
    assert _canonical(rebuild_ideal_point(events)) == GOLDEN_IDEAL
    assert _canonical(rebuild_policy_chain(events)) == GOLDEN_POLICY

"""Replay simulator over usage history; promotion policies evaluated by dreaming.

Dream-RSI (arXiv 2609.14858 §3), scaled to the ops memory system: the cloud
usage aggregate is the accumulated discovery history. Each session of
query -> retrieved path -> solved/failed outcome is one small world. A
*promotion policy* (thresholds, weights, score bar) can be evaluated offline by
replaying sessions chronologically and asking: had this policy been live, which
SOPs would have become muscle memory, and how many later solves would the
reflex tier have served?

The replay objective mirrors Dream-RSI Eq. 1: a normalized hypervolume over the
(quality, cost) Pareto points obtained by sweeping a budget preference, minus a
penalty for false promotions. The best policy is deployed to
``metadata/ops_policy/policy.json`` and picked up by the promotion scan as its
runtime default — closing a policy-level RSI loop where online usage funds
cheap offline policy evaluation.
"""

import json
from pathlib import Path

from ...utils import get_logger
from .connector import read_events
from .multi_objective import DEFAULT_WEIGHTS, atomic_write_text
from .pareto import non_dominated
from .usage import solved_session_key

# Budget sweep: how lenient the score bar is during replay (Dream-RSI's rho).
REPLAY_BARS = (0.25, 0.4, 0.55, 0.7, 0.85)
POLICY_VERSIONS = 4  # M: current + 3 candidates per offline phase


def policy_path(workspace, metadata_dir: str) -> Path:
    """Where the deployed policy lives."""
    return Path(workspace) / metadata_dir / "ops_policy" / "policy.json"


def build_session_trees(records: list[dict]) -> list[list[dict]]:
    """Group records into per-session worlds, each a chronology of events.

    A session is one incident thread: it hits candidate SOPs and either solves
    or fails with them. Sessions without an id fall back to their query text,
    and events are ordered by timestamp. Records without any grouping key are
    dropped — they cannot form a world.
    """
    groups: dict[str, list[dict]] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        key = str(record.get("session_id") or "").strip() or str(record.get("query") or "").strip()
        if not key:
            continue
        groups.setdefault(key, []).append(record)
    trees: list[list[dict]] = []
    for events in groups.values():
        events.sort(key=lambda r: str(r.get("ts") or ""))
        trees.append(events)
    return trees


def policy_params(
    policy: dict,
    *,
    min_solved_floor: int | None = None,
    min_success_rate_floor: float | None = None,
) -> dict:
    """Normalize one policy candidate into replay parameters with defaults.

    ``min_solved_floor`` / ``min_success_rate_floor`` are deployment-level
    hard constraints (Harmony §6 Table 2 — constraints and searchable weights
    are separate): a candidate below them is clamped up, so dreaming can only
    search thresholds above the evidence floor it may never search away.
    Without floors the output is identical to the historical shape.
    """
    weights_in = policy.get("weights") if isinstance(policy.get("weights"), dict) else {}
    params = {
        "name": str(policy.get("name") or "candidate"),
        "min_solved": max(int(policy.get("min_solved", 1)), 1),
        "min_success_rate": float(policy.get("min_success_rate", 0.5)),
        "solved_cap": max(float(policy.get("solved_cap", 10)), 1.0),
        "score_bar": float(policy.get("score_bar", 0.55)),
        "weights": {
            "rate": float(weights_in.get("rate", DEFAULT_WEIGHTS["rate"])),
            "solved": float(weights_in.get("solved", DEFAULT_WEIGHTS["solved"])),
            "breadth": float(weights_in.get("breadth", DEFAULT_WEIGHTS["breadth"])),
        },
    }
    if min_solved_floor is not None:
        params["min_solved"] = max(params["min_solved"], int(min_solved_floor))
    if min_success_rate_floor is not None:
        params["min_success_rate"] = max(params["min_success_rate"], float(min_success_rate_floor))
    return params


def replay_once(trees: list[list[dict]], params: dict, *, independent_only: bool = False) -> dict:
    """Replay every world under one policy; return its (quality, cost) counts.

    The replayed universe is a single global promotion state: walking worlds in
    order, a path enters the would-be-muscle set when its running evidence
    passes the policy floors and Tchebycheff bar (using fixed replay caps so
    the simulation is deterministic). Afterwards, a solved event on a
    would-be-muscle path is a reflex hit; a failed one is a false reflex.

    With ``independent_only`` on, solved evidence is session-deduped via
    :func:`solved_session_key` — the exact counting rule of the online
    ``aggregate_usage(session_dedupe=True)`` — so replay and live scan share
    the same evidence semantics.
    """
    from .multi_objective import (  # local import to avoid cycles in tests
        IDEAL_FLOOR,
        objective_vector,
        tchebycheff_score,
    )

    min_solved = params["min_solved"]
    min_rate = params["min_success_rate"]
    bar = params["score_bar"]
    cap = params["solved_cap"]
    weights = params["weights"]

    stats: dict[str, dict] = {}
    solved_sessions: dict[str, set[str]] = {}
    muscle: set[str] = set()
    promotions = 0
    reflex_hits = 0
    false_reflex = 0
    total_solved = 0
    total_failed = 0
    event_index = 0

    for tree in trees:
        for record in tree:
            path = str(record.get("path") or "").strip()
            outcome = str(record.get("outcome") or "").strip().lower()
            if not path or outcome not in {"solved", "failed"}:
                continue
            entry = stats.setdefault(path, {"solved": 0, "failed": 0, "success_rate": 0.0, "devices": 0})
            entry[outcome] += 1
            total = entry["solved"] + entry["failed"]
            entry["success_rate"] = round(entry["solved"] / total, 4)
            if independent_only and outcome == "solved":
                solved_sessions.setdefault(path, set()).add(solved_session_key(record, f"record:{event_index}"))
                entry["distinct_session_solved"] = len(solved_sessions[path])
            event_index += 1

            if outcome == "solved":
                total_solved += 1
                if path in muscle:
                    reflex_hits += 1
            else:
                total_failed += 1
                if path in muscle:
                    false_reflex += 1

            # Evidence-driven promotion check after each event (like the live
            # scan, which runs after each sync): promote once, never demote.
            if path not in muscle and entry["solved"] >= min_solved and entry["success_rate"] >= min_rate:
                vector = objective_vector(
                    entry,
                    solved_cap=cap,
                    total_devices=IDEAL_FLOOR["breadth"] * 10,
                    independent_only=independent_only,
                )
                if tchebycheff_score(vector, IDEAL_FLOOR, weights) <= bar:
                    muscle.add(path)
                    promotions += 1

    counts = {
        "promotions": promotions,
        "reflex_hits": reflex_hits,
        "false_reflex": false_reflex,
        "total_solved": total_solved,
        "total_failed": total_failed,
        "muscle_size": len(muscle),
    }
    if independent_only:
        # Opt-in evidence view (same philosophy as aggregate_usage): the
        # session-independent solved count per path, straight from the shared
        # counting rule.
        counts["distinct_solved_by_path"] = {
            path: len(sessions) for path, sessions in sorted(solved_sessions.items())
        }
    return counts


def replay_score(
    trees: list[list[dict]],
    params: dict,
    *,
    independent_only: bool = False,
    parallelism_penalty: float = 0.1,
) -> dict:
    """Dream-RSI objective: hypervolume over the budget sweep, minus penalties.

    Sweeping the score bar across ``REPLAY_BARS`` yields (cost, quality) points
    where cost is promotions triggered and quality is reflex hits earned. The
    normalized hypervolume of the non-dominated frontier rewards policies that
    reach high quality with few promotions; the penalty term punishes the share
    of reflex misses among would-be reflex outcomes (the analogue of the paper's
    parallelism penalty: pay per bad decision, not per attempt).

    ``independent_only`` threads through to every :func:`replay_once` call so
    the deployed-policy evaluation runs under the same session-deduped
    evidence semantics the live promotion scan uses when its
    ``independent_only`` is on — thresholds tuned by dreaming must not target
    a counting basis the scan no longer applies.
    """
    counts_by_bar: list[tuple[float, dict]] = []
    for bar in REPLAY_BARS:
        swept = dict(params)
        swept["score_bar"] = bar
        counts = replay_once(trees, swept, independent_only=independent_only)
        counts_by_bar.append((bar, counts))

    # Non-dominated quality-cost frontier: quality = reflex hits, cost =
    # promotions. Round 9: the shared dominance definition (pareto.py), whose
    # output is byte-identical to the inline logic it replaced (pinned by the
    # round-5 golden fixtures).
    points = [
        {"bar": bar, "cost": counts["promotions"], "quality": counts["reflex_hits"]}
        for bar, counts in counts_by_bar
    ]
    frontier = non_dominated(
        points,
        maximize_keys=("quality",),
        minimize_keys=("cost",),
        tie_keys=("cost",),
    )

    max_cost = max((point["cost"] for point in points), default=0)
    max_quality = max((point["quality"] for point in points), default=0)
    hypervolume = 0.0
    prev_cost = 0
    prev_quality = 0.0
    if max_quality > 0:
        for point in frontier + [{"cost": max_cost, "quality": max_quality}]:
            hypervolume += (point["quality"] - prev_quality) * (max_cost - point["cost"])
            prev_cost = point["cost"]
            prev_quality = point["quality"]
        hypervolume /= max(max_quality * max_cost, 1)

    mid = counts_by_bar[len(counts_by_bar) // 2][1]
    reflex_outcomes = mid["reflex_hits"] + mid["false_reflex"]
    false_rate = (mid["false_reflex"] / reflex_outcomes) if reflex_outcomes else 0.0
    score = round(hypervolume - parallelism_penalty * false_rate, 4)

    return {
        "score": score,
        "hypervolume": round(hypervolume, 4),
        "false_rate": round(false_rate, 4),
        "frontier": frontier,
        "counts": {str(bar): counts for bar, counts in counts_by_bar},
    }


def holdout_split(trees: list[list[dict]], frac: float) -> tuple[list[list[dict]], list[list[dict]]]:
    """Temporal world-grouped split: train on the past, validate on the recent.

    Worlds (session trees) order by their first event ts; the newest ``frac``
    share becomes the hold-out set, the rest the training window. The split is
    deterministic (stable sort, floored count) and group-level — one session
    never straddles both sides, so no event a candidate is validated on leaks
    into the evidence it was selected on.
    """
    ordered = sorted(trees, key=lambda tree: str(tree[0].get("ts") or "") if tree else "")
    holdout_count = min(max(int(len(ordered) * max(float(frac or 0.0), 0.0)), 0), len(ordered))
    split_at = len(ordered) - holdout_count
    return ordered[:split_at], ordered[split_at:]


def score_holdout(
    trees: list[list[dict]],
    params: dict,
    *,
    frac: float,
    independent_only: bool = False,
    parallelism_penalty: float = 0.1,
) -> dict:
    """One candidate's scores on the temporal train/hold-out windows.

    Returns ``{"active", "train_worlds", "holdout_worlds", "train_score",
    "holdout_score"}``. ``active`` is false when the gate is off (``frac`` 0)
    or the split degenerates (either side empty) — callers then keep the
    full-history decision untouched (zero behavior change).
    """
    train, holdout = holdout_split(trees, frac)
    kwargs = {"independent_only": independent_only, "parallelism_penalty": parallelism_penalty}
    train_result = replay_score(train, params, **kwargs) if train else None
    holdout_result = replay_score(holdout, params, **kwargs) if holdout else None
    return {
        "active": bool(frac) and bool(train) and bool(holdout),
        "train_worlds": len(train),
        "holdout_worlds": len(holdout),
        "train_score": train_result["score"] if train_result else None,
        "holdout_score": holdout_result["score"] if holdout_result else None,
    }


def load_deployed_policy_file(workspace, metadata_dir: str) -> dict:
    """Full policy record (params + replay score + provenance), or {}.

    A corrupt file no longer silently reads as "no policy" — that reset the
    dreaming loop's ``deployed_score`` to -inf and let a worse policy take
    over, silently breaking the never-regress guarantee (finding4). The
    policy.deploy event payload carries the complete record, so the loader
    recovers the last one from the unified event log; when the chain holds
    nothing either, the old ``{}`` semantics apply — loudly, not silently.
    """
    path = policy_path(workspace, metadata_dir)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = None
    if isinstance(data, dict):
        return data

    from .rebuild import rebuild_policy_chain  # deferred: rebuild imports this module

    rebuilt = rebuild_policy_chain(read_events(workspace, metadata_dir)["events"])
    logger = get_logger()
    if rebuilt["state"] is not None:
        logger.warning(
            f"[ops_policy] corrupt {path.name}; recovered last deployed record from event chain (seq={rebuilt['last_seq']})",
        )
        return rebuilt["state"]
    logger.warning(f"[ops_policy] corrupt {path.name}; no policy.deploy event available — treating as absent")
    return {}


def save_deployed_policy(workspace, metadata_dir: str, record: dict) -> Path:
    """Persist the winning policy record (tmp+rename: a crash cannot tear it)."""
    path = policy_path(workspace, metadata_dir)
    atomic_write_text(path, json.dumps(record, ensure_ascii=False, indent=2))
    return path

"""Multi-objective muscle promotion with Tchebycheff decomposition.

Harmony-Harness-style decomposition, scaled down to one decision: which
long-term SOPs deserve muscle status. Each candidate carries three normalized
objectives — success rate, usage volume, cross-device breadth — and a weighted
Tchebycheff scalarization keeps pressure on whichever objective sits furthest
below the running ideal point. A candidate is promoted when its worst weighted
shortfall is small; trading one objective away for a cheaper other is therefore
not accepted the way a weighted sum would accept it.

The ideal point persists across runs (``metadata/ops_promotion/ideal_point.json``)
so ``z*`` tracks the best SOP ever observed instead of being re-derived each
night.
"""

import json
import os
from pathlib import Path

from ...utils import get_logger

OBJECTIVES = ("rate", "solved", "breadth")

DEFAULT_WEIGHTS = {"rate": 0.4, "solved": 0.3, "breadth": 0.3}
# z* tracks the best RAW objective values ever observed (Harmony Harness:
# z*_j = max_H f_j(H)); floors of 1 keep the division defined before any
# evidence exists and make the utopia point (1, 1, 1) the starting reference.
IDEAL_FLOOR = {"rate": 1.0, "solved": 1.0, "breadth": 1.0}


def atomic_write_text(path: Path, text: str) -> None:
    """Write via tmp+rename so a crash mid-write cannot tear the file.

    Readers only ever see either the previous complete file or the new
    complete file — a half-written candidate stays in the ``.tmp`` sibling
    and is never read (Apiary §4.1: durable state survives crashes).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def ideal_point_path(workspace: Path, metadata_dir: str) -> Path:
    """Workspace path of the persisted ideal point."""
    return Path(workspace) / metadata_dir / "ops_promotion" / "ideal_point.json"


def _recover_ideal_point(path: Path) -> dict | None:
    """Last ideal.update event when the file is corrupt; None when no events.

    Coordinates are derived from the canonical :func:`ideal_point_path` layout
    (workspace / metadata_dir / ops_promotion / ideal_point.json). A corrupt
    file used to reset z* to the (1, 1, 1) floors silently — breaking the
    monotonic never-shrinks contract; the event log carries the same values
    the scan persisted, so the last one is authoritative.
    """
    from .connector import read_events  # deferred: keeps this module import-light
    from .rebuild import rebuild_ideal_point  # deferred: rebuild imports this module

    metadata_root = path.parent.parent
    rebuilt = rebuild_ideal_point(read_events(metadata_root.parent, metadata_root.name)["events"])
    logger = get_logger()
    if rebuilt["state"] is None:
        logger.warning(f"[ops_ideal_point] corrupt {path.name}; no ideal.update event available — falling back to floors")
        return None
    logger.warning(
        f"[ops_ideal_point] corrupt {path.name}; recovered ideal point from event chain (seq={rebuilt['last_seq']})",
    )
    return rebuilt["state"]


def load_ideal_point(path: Path) -> dict:
    """Load the running ideal point, falling back to floors.

    A corrupt file (unparseable or non-object JSON) is recovered from the
    ideal.update event chain first; floors apply only when the log holds no
    such event either — the fallback stays identical to the old behavior but
    is no longer silent.
    """
    ideal = dict(IDEAL_FLOOR)
    stored: dict | None = None
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = None
        stored = data if isinstance(data, dict) else _recover_ideal_point(path)
    if stored is not None:
        for key in OBJECTIVES:
            value = stored.get(key)
            if isinstance(value, (int, float)) and value > 0:
                ideal[key] = float(value)
    return ideal


def save_ideal_point(path: Path, ideal: dict) -> None:
    """Persist the ideal point so later runs inherit the best ever seen."""
    payload = {key: float(ideal.get(key, IDEAL_FLOOR.get(key, 1.0))) for key in OBJECTIVES}
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


def update_ideal_point(ideal: dict, vectors: list[dict]) -> dict:
    """Grow z* toward the best objective values observed (never shrinks)."""
    updated = dict(ideal)
    for vector in vectors:
        for key in OBJECTIVES:
            value = float(vector.get(key) or 0.0)
            if value > updated.get(key, 0.0):
                updated[key] = value
    return updated


def objective_vector(stats: dict, *, solved_cap: float = 1.0, total_devices: int = 0, independent_only: bool = False) -> dict:
    """Extract the three RAW objectives for one usage-stat row.

    - ``rate``: solved share of all recorded outcomes, in [0, 1].
    - ``solved``: raw successful-use count — or, with ``independent_only`` on,
      the session-independent count (``distinct_session_solved``) when the key
      is present; stats without the key (older aggregates, raw replay rows)
      fall back to the raw count.
    - ``breadth``: raw distinct-device count (never session-deduped).

    ``solved_cap`` / ``total_devices`` are accepted for call compatibility but
    no longer clamp: the ideal point carries the scale, not a synthetic cap.
    """
    rate = min(max(float(stats.get("success_rate") or 0.0), 0.0), 1.0)
    solved = int(stats.get("solved") or 0)
    if independent_only:
        distinct = stats.get("distinct_session_solved")
        if distinct is not None:
            solved = int(distinct)
    devices = int(stats.get("devices") or 0)
    return {"rate": rate, "solved": solved, "breadth": devices}


def tchebycheff_score(vector: dict, ideal: dict, weights: dict) -> float:
    """Weighted Tchebycheff: the largest weighted shortfall below z* (lower=better)."""
    worst = 0.0
    for key in OBJECTIVES:
        weight = float(weights.get(key, 0.0))
        if weight <= 0.0:
            continue
        reference = max(float(ideal.get(key, IDEAL_FLOOR.get(key, 1.0))), 1e-6)
        shortfall = weight * (1.0 - float(vector.get(key) or 0.0) / reference)
        if shortfall > worst:
            worst = shortfall
    return worst


def total_device_population(usage_stats: dict) -> int:
    """Distinct devices seen anywhere in the aggregate."""
    devices: set[str] = set()
    for stats in usage_stats.values():
        for device in stats.get("device_list") or []:
            devices.add(str(device))
    return len(devices)


def rank_promotion_candidates(
    usage_stats: dict,
    *,
    ideal: dict,
    weights: dict,
    min_solved: int,
    min_success_rate: float,
    score_threshold: float,
    procedure_dir: str,
    independent_only: bool = False,
) -> list[dict]:
    """Score procedure SOPs; return feasible candidates ordered best-first.

    Hard floors (``min_solved`` / ``min_success_rate``) stay as a feasibility
    prefilter — the evidence floor, always on the RAW solved count — while
    ordering and acceptance come from the Tchebycheff score against
    ``score_threshold``. With ``independent_only`` on, the solved *objective*
    reads the session-independent count (see :func:`objective_vector`).
    """
    total_devices = total_device_population(usage_stats)
    floor_prefix = f"{procedure_dir.strip('/')}/"
    candidates: list[dict] = []
    for path, stats in usage_stats.items():
        if not path.startswith(floor_prefix):
            continue
        solved = int(stats.get("solved") or 0)
        rate = float(stats.get("success_rate") or 0.0)
        if solved < min_solved or rate < min_success_rate:
            continue
        vector = objective_vector(stats, independent_only=independent_only)
        score = tchebycheff_score(vector, ideal, weights)
        candidates.append({
            "path": path,
            "score": round(score, 4),
            "promotable": score <= score_threshold,
            **{f"{key}": round(vector[key], 4) for key in OBJECTIVES},
            "solved": solved,
            "success_rate": rate,
        })
    candidates.sort(key=lambda item: item["score"])
    return candidates

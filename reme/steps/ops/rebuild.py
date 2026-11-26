"""Ledger replay: rebuild expected state from events, detect on-disk drift.

Apiary §4.1 — the dispatcher recovers from the record, not from memory: the
unified event log (round-1 domain events, round-2 schema) is replayed into the
state it should have produced, and the result is diffed against what the
workspace actually holds. Semantics are deliberately narrowed to what the
round-1 event spec can reconstruct exactly:

- ``rebuild_muscle_set`` folds promote/demote events (muscle paths in = the
  ``to`` of a promote, out = the ``path`` of a demote);
- ``rebuild_ideal_point`` takes the last ideal.update event — every scan
  persists the ideal point and then logs the same values, so the file is
  exactly mirrored;
- ``rebuild_policy_chain`` replays policy.deploy events (each payload carries
  the full deployed record).

Anything the log cannot vouch for is reported ``unreconstructible`` — a
missing event category must not be spun into a fabricated answer or a false
drift alarm (finding1/finding8). Pure functions only; the step is read-only.
"""

import json

from ...components import R
from ..base_step import BaseStep
from .connector import EventLedger, read_events
from .multi_objective import ideal_point_path, load_ideal_point
from .replay import load_deployed_policy_file, policy_path

RAW_OK = "ok"
RAW_ABSENT = "absent"
RAW_CORRUPT = "corrupt"


def read_raw_state(path) -> tuple[str, "dict | None"]:
    """On-disk JSON state without the round-3b recovery lens.

    Returns ``(state, data)``: ``("ok", parsed)`` for a readable JSON object,
    ``("corrupt", None)`` for a file that exists but cannot yield an object,
    ``("absent", None)`` for a missing file. The drift audit must look at the
    raw file: the recovering loaders would silently repair exactly the
    corruption this report exists to surface, turning torn files into
    phantom "match" verdicts.
    """
    if not path.is_file():
        return RAW_ABSENT, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return RAW_CORRUPT, None
    return (RAW_OK, data) if isinstance(data, dict) else (RAW_CORRUPT, None)


def _ordered(events: list[dict]) -> list[dict]:
    """Event order = seq order (round-2 coordinate); stable for unseq'd input."""
    return sorted(
        [event for event in events if isinstance(event, dict)],
        key=lambda event: event.get("seq") or 0,
    )


def rebuild_muscle_set(events: list[dict]) -> dict:
    """Fold promote/demote events into the expected muscle path set.

    Returns ``{"state": sorted paths, "events_used", "last_seq"}``; a state of
    ``[]`` with ``events_used == 0`` means the log holds no muscle evidence at
    all — the caller reports unreconstructible instead of an empty muscle set.
    """
    muscle: set[str] = set()
    used = 0
    last_seq = None
    for event in _ordered(events):
        kind = event.get("kind")
        if kind == "promote":
            to = str(event.get("to") or "").strip()
            if to:
                muscle.add(to)
            used += 1
        elif kind == "demote":
            muscle.discard(str(event.get("path") or "").strip())
            used += 1
        else:
            continue
        last_seq = event.get("seq", last_seq)
    return {"state": sorted(muscle), "events_used": used, "last_seq": last_seq}


def rebuild_ideal_point(events: list[dict]) -> dict:
    """Last ideal.update wins: each scan persists the ideal point then logs the same values.

    Returns ``{"state": {rate, solved, breadth} | None, "events_used",
    "last_seq"}``; ``state is None`` (no ideal.update event) is
    unreconstructible — the log says nothing about the ideal point.
    """
    point = None
    used = 0
    last_seq = None
    for event in _ordered(events):
        if event.get("kind") != "ideal.update":
            continue
        point = {key: event[key] for key in ("rate", "solved", "breadth") if key in event}
        used += 1
        last_seq = event.get("seq", last_seq)
    return {"state": point, "events_used": used, "last_seq": last_seq}


def rebuild_policy_chain(events: list[dict]) -> dict:
    """Replay policy.deploy events into the deployed-policy history.

    Returns ``{"state": last deployed record | None, "chain": [entries in
    deploy order], "events_used", "last_seq"}``; each chain entry keeps the
    event's seq/path plus the full policy record payload. ``state is None``
    when no deploy event exists (unreconstructible, not "no policy").
    """
    chain: list[dict] = []
    for event in _ordered(events):
        if event.get("kind") != "policy.deploy":
            continue
        chain.append({"seq": event.get("seq"), "path": event.get("path"), "policy": event.get("policy")})
    return {
        "state": chain[-1]["policy"] if chain else None,
        "chain": chain,
        "events_used": len(chain),
        "last_seq": chain[-1]["seq"] if chain else None,
    }


def diff_state(rebuilt, on_disk) -> dict:
    """Symmetric diff between event-rebuilt state and on-disk state.

    Set-like inputs (muscle path sets) diff by membership; dict inputs (ideal
    point, deployed-policy record) diff per key. Comparison is exact
    equality: event payloads and on-disk files are JSON round-trips of the
    same values, so no float fuzzing is needed — a difference is drift.
    """
    if isinstance(rebuilt, (set, frozenset)) or isinstance(on_disk, (set, frozenset)):
        left = set(rebuilt or ())
        right = set(on_disk or ())
        return {
            "matches": left == right,
            "only_in_rebuilt": sorted(left - right),
            "only_on_disk": sorted(right - left),
        }
    left = rebuilt if isinstance(rebuilt, dict) else {}
    right = on_disk if isinstance(on_disk, dict) else {}
    return {
        "matches": left == right,
        "only_in_rebuilt": sorted(key for key in left if key not in right),
        "only_on_disk": sorted(key for key in right if key not in left),
        "mismatched": {
            key: {"rebuilt": left[key], "on_disk": right[key]}
            for key in left
            if key in right and left[key] != right[key]
        },
    }


def drift_check(rebuilt: dict, on_disk, *, corrupt: bool = False) -> dict:
    """One state item's verdict: match / drift / corrupt / unreconstructible.

    ``corrupt`` is checked first: an unreadable on-disk file can never match
    the event-derived expectation, and the round-3b loaders would silently
    recover it from this very event chain — the audit must still see the
    raw corruption, not launder it into a phantom match.
    ``unreconstructible`` when the log holds no events of that item's kind
    (or its rebuild produced no state) — absence of evidence is reported as
    such, never as drift.
    """
    if corrupt:
        detail: dict = {"status": "corrupt"}
    elif not rebuilt.get("events_used") or rebuilt.get("state") is None:
        return {"status": "unreconstructible"}
    else:
        detail = diff_state(rebuilt["state"], on_disk)
        detail["status"] = "match" if detail.pop("matches") else "drift"
    detail["events_used"] = rebuilt.get("events_used")
    if rebuilt.get("last_seq") is not None:
        detail["last_seq"] = rebuilt.get("last_seq")
    return detail


@R.register("ops_ledger_replay_step")
class OpsLedgerReplayStep(BaseStep):
    """Rebuild state from the unified event log and diff against on-disk.

    Read-only: three checks (muscle directory vs promote/demote fold,
    ideal_point.json vs last ideal.update, policy.json vs last policy.deploy
    record), each reporting match, drift with the exact diff, unreconstructible,
    or corrupt. On-disk files are read RAW — a torn file is reported
    ``corrupt`` (and counted into ``drifted``), never laundered into a match
    by the round-3b recovering loaders. A workspace without an event ledger
    reports ``skipped`` — no ledger, no drift claims (finding1/finding8).
    Shared Response contract: only ``metadata["ledger_replay"]`` is written.
    """

    async def execute(self):
        assert self.context is not None
        workspace = self.file_store.workspace_path
        metadata_dir = str(self.config_value("metadata_dir"))
        digest_dir = str(self.config_value("digest_dir")).strip("/")
        muscle_dir = str(self.kwargs.get("muscle_dir") or f"{digest_dir}/muscle").strip("/")

        ledger = EventLedger(workspace, metadata_dir)
        if not ledger.log_path.is_file():
            self.context.response.metadata["ledger_replay"] = {
                "skipped": "ledger unavailable",
                "checks": {},
                "drift": False,
            }
            return self.context.response

        parsed = read_events(workspace, metadata_dir)
        events = parsed["events"]

        muscle_rebuilt = rebuild_muscle_set(events)
        muscle_root = workspace / muscle_dir
        on_disk_muscle = {
            path.relative_to(workspace).as_posix()
            for path in muscle_root.rglob("*.md")
            if path.is_file()
        } if muscle_root.is_dir() else set()

        ideal_rebuilt = rebuild_ideal_point(events)
        ideal_state, ideal_raw = read_raw_state(ideal_point_path(workspace, metadata_dir))
        if ideal_state == RAW_OK:
            on_disk_ideal = ideal_raw
        elif ideal_state == RAW_ABSENT:
            on_disk_ideal = load_ideal_point(ideal_point_path(workspace, metadata_dir))
        else:
            on_disk_ideal = None  # corrupt: flagged by the check, never recovered here

        policy_rebuilt = rebuild_policy_chain(events)
        policy_state, policy_raw = read_raw_state(policy_path(workspace, metadata_dir))
        on_disk_policy = policy_raw if policy_state == RAW_OK else load_deployed_policy_file(workspace, metadata_dir)

        checks = {
            "muscle": drift_check(muscle_rebuilt, on_disk_muscle),
            "ideal_point": drift_check(ideal_rebuilt, on_disk_ideal, corrupt=(ideal_state == RAW_CORRUPT)),
            "policy": drift_check(policy_rebuilt, on_disk_policy, corrupt=(policy_state == RAW_CORRUPT)),
        }
        drifted = sorted(name for name, check in checks.items() if check["status"] in ("drift", "corrupt"))
        self.context.response.metadata["ledger_replay"] = {
            "skipped": "",
            "events": len(events),
            "quarantined": len(parsed["quarantined"]),
            "checks": checks,
            "policy_chain": len(policy_rebuilt["chain"]),
            "drift": bool(drifted),
            "drifted": drifted,
        }
        return self.context.response

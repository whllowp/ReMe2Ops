"""Cloud-side muscle promotion: usage-qualified SOPs become muscle memory."""

import json
from pathlib import Path

from ...components import R
from ...components.as_decision_model.base_as_decision_model import BaseAsDecisionModel
from ...enumeration import ComponentEnum
from ...utils import get_logger
from ..base_step import BaseStep, Ref
from .connector import broadcast_muscle_update, emit_domain_event
from .dream_audit import DEFAULT_VERIFIED_STATUS
from .judge import judge_sops
from .multi_objective import (
    DEFAULT_WEIGHTS,
    OBJECTIVES,
    ideal_point_path,
    load_ideal_point,
    rank_promotion_candidates,
    save_ideal_point,
    update_ideal_point,
)
from .usage import aggregate_usage, now_iso, read_usage_records, usage_file_path


def policy_path(workspace: Path, metadata_dir: str) -> Path:
    """Workspace path of the deployed promotion policy (Dream-RSI style)."""
    return Path(workspace) / metadata_dir / "ops_policy" / "policy.json"


def load_deployed_policy(workspace, metadata_dir: str) -> dict:
    """Read the policy written by ops_policy_evolve; empty when absent.

    The replay-evolved policy is the *runtime default*; explicit job kwargs
    (or config YAML) always win over it. A corrupt file (unparseable, non
    object, or params shape broken) recovers the last deployed params from
    the policy.deploy event chain — round 3b symmetry with
    ``replay.load_deployed_policy_file`` — and falls back to {} only when
    the chain holds nothing either, loudly (warning), never silently.
    """
    path = policy_path(workspace, metadata_dir)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = None
    if isinstance(data, dict) and isinstance(data.get("params"), dict):
        return data["params"]

    from .connector import read_events  # deferred: keeps the import graph flat
    from .rebuild import rebuild_policy_chain  # deferred: rebuild imports this module

    rebuilt = rebuild_policy_chain(read_events(workspace, metadata_dir)["events"])
    record = rebuilt["state"]
    logger = get_logger()
    if isinstance(record, dict) and isinstance(record.get("params"), dict):
        logger.warning(
            f"[ops_policy] corrupt {path.name}; recovered deployed params from event chain (seq={rebuilt['last_seq']})",
        )
        return record["params"]
    logger.warning(f"[ops_policy] corrupt {path.name}; no policy.deploy event available — falling back to builtin thresholds")
    return {}


def promotion_candidates(
    usage_stats: dict[str, dict],
    *,
    procedure_dir: str,
    min_solved: int,
    min_success_rate: float,
) -> list[tuple[str, dict]]:
    """Return procedure SOPs whose usage meets the muscle thresholds, best first."""
    prefix = f"{procedure_dir.strip('/')}/"
    candidates: list[tuple[str, dict]] = []
    for path, stats in usage_stats.items():
        if not path.startswith(prefix):
            continue
        if int(stats.get("solved") or 0) < min_solved:
            continue
        if float(stats.get("success_rate") or 0.0) < min_success_rate:
            continue
        candidates.append((path, stats))
    candidates.sort(key=lambda item: (-int(item[1].get("solved") or 0), -float(item[1].get("success_rate") or 0.0)))
    return candidates


@R.register("ops_muscle_promote_step")
class OpsMusclePromoteStep(BaseStep):
    """Promote one digest SOP into the muscle bucket (move + frontmatter stamp)."""

    async def execute(self):
        assert self.context is not None
        path = str(self.context.get("path") or self.kwargs.get("path") or "").strip()
        judge_probability = self.context.get("judge_probability")
        if judge_probability is None:
            judge_probability = self.kwargs.get("judge_probability")
        promotion_score = self.context.get("promotion_score")
        if promotion_score is None:
            promotion_score = self.kwargs.get("promotion_score")
        digest_dir = str(self.config_value("digest_dir")).strip("/")
        muscle_dir = str(self.kwargs.get("muscle_dir") or f"{digest_dir}/muscle").strip("/")
        workspace = self.file_store.workspace_path

        if not path:
            self.context.response.success = False
            self.context.response.answer = "Error: path is required"
            return self.context.response
        if not path.startswith(f"{digest_dir}/") or path.startswith(f"{muscle_dir}/"):
            self.context.response.success = False
            self.context.response.answer = (
                f"Error: only long-term digest SOPs can be promoted (got {path!r}); muscle is reachable only via usage"
            )
            return self.context.response
        if not (workspace / path).is_file():
            self.context.response.success = False
            self.context.response.answer = f"Error: {path} does not exist"
            return self.context.response

        dst = f"{muscle_dir}/{Path(path).name}"
        move_response = await self.run_job("move", src_path=path, dst_path=dst, overwrite=True)
        if not move_response.success:
            self.context.response.success = False
            self.context.response.answer = f"Error: move failed: {move_response.answer}"
            return self.context.response
        # verified_status starts at the neutral default and is orthogonal to
        # the promotion decision: only the dream audit (ops_dream_audit) moves
        # it to confirmed/conflict, in the edge-side status ledger.
        stamp = {"memory_type": "muscle", "promoted_at": now_iso(), "promoted_from": path,
                 "scope": "general", "verified_status": DEFAULT_VERIFIED_STATUS}
        if judge_probability is not None:
            stamp["promoted_by"] = "decision-model"
            stamp["judge_probability"] = round(float(judge_probability), 4)
        elif promotion_score is not None:
            stamp["promoted_by"] = "tchebycheff"
            stamp["promotion_score"] = round(float(promotion_score), 4)
        await self.run_job("frontmatter_update", path=dst, metadata=stamp)

        # The reflex-card step (if enabled) consumes this context entry.
        self.context["promoted"] = {"from": path, "to": dst}
        # Domain event pinned in the step body: every promotion path (usage
        # scan, judge auto_promote, serve job) funnels through this step, so
        # the unified log sees each promotion exactly once. The stamp's
        # promoted_at/score fields make repeat promotions (demote → promote
        # again) distinct occurrences instead of retried duplicates.
        event = emit_domain_event(self.app_context, "promote", {
            "path": path,
            "to": dst,
            "promoted_by": stamp.get("promoted_by", "manual"),
            "promoted_at": stamp["promoted_at"],
            **({"judge_probability": stamp["judge_probability"]} if "judge_probability" in stamp else {}),
            **({"promotion_score": stamp["promotion_score"]} if "promotion_score" in stamp else {}),
        })
        if not event["logged"]:
            self.context.response.metadata["events_dropped"] = event["reason"]
        await broadcast_muscle_update(self, [dst])
        self.context.response.answer = f"Promoted {path} → {dst}"
        self.context.response.metadata["promoted"] = {"from": path, "to": dst}
        return self.context.response


@R.register("ops_promotion_scan_step")
class OpsPromotionScanStep(BaseStep):
    """Promote procedure SOPs by multi-objective Tchebycheff score.

    Objectives (rate / solved / breadth) are normalized and scalarized against
    a persisted ideal point; a candidate is promoted when its worst weighted
    shortfall is at most ``score_threshold``. Runtime defaults may come from
    the replay-evolved ``policy.json``; explicit kwargs win over it. The old
    min_solved/min_success_rate pair remains as a feasibility prefilter, and
    ``decision_fast_track`` still lets the decision model promote confident
    below-floor candidates.

    ``min_solved_floor`` / ``min_success_rate_floor`` kwargs (deployment
    config) are hard constraints: the dreamed policy's thresholds are clamped
    up to them (explicit ``min_solved`` / ``min_success_rate`` kwargs remain
    the one thing above the floors), so dreaming cannot search the evidence
    floor away.

    ``independent_only`` (default false) switches the evidence basis to
    session-independent counts: repeated solves of the same SOP inside one
    session collapse to one piece of evidence (Sage-Taiyi: observations
    sharing an unexamined premise do not independently support each other).
    With the flag on, usage is aggregated with ``session_dedupe=True`` and the
    solved objective reads ``distinct_session_solved``; the breadth objective
    and the raw min_solved floor are unaffected.
    """

    as_decision_model = Ref(BaseAsDecisionModel, ComponentEnum.AS_DECISION_MODEL, optional=True)

    def _param(self, key: str, default):
        """Explicit kwargs win over the deployed policy; policy over builtin."""
        explicit = self.kwargs.get(key)
        if explicit is not None:
            return explicit
        return self._policy.get(key, default)

    async def execute(self):
        assert self.context is not None
        digest_dir = str(self.config_value("digest_dir")).strip("/")
        procedure_dir = str(self.kwargs.get("procedure_dir") or f"{digest_dir}/procedure").strip("/")
        workspace = self.file_store.workspace_path
        metadata_dir = str(self.config_value("metadata_dir"))
        self._policy = load_deployed_policy(workspace, metadata_dir)

        min_solved = max(int(self._param("min_solved", 5)), 1)
        min_success_rate = float(self._param("min_success_rate", 0.8))
        score_threshold = float(self._param("score_threshold", 0.45))
        # Hard evidence floors (Harmony §6 Table 2 — constraints and
        # searchable weights are separate): the feasibility prefilter is a
        # deployment-level constraint, not a genome entry. Precedence:
        # explicit kwargs (a deliberate deployment choice) > hard floor >
        # dreamed policy > builtin; policy (or absent) values are clamped up
        # to the floor, so a dreamed min_solved=1/rate=0.5 grid candidate can
        # never search the evidence floor away.
        solved_floor = self.kwargs.get("min_solved_floor")
        if solved_floor is not None and self.kwargs.get("min_solved") is None:
            min_solved = max(min_solved, int(solved_floor))
        rate_floor = self.kwargs.get("min_success_rate_floor")
        if rate_floor is not None and self.kwargs.get("min_success_rate") is None:
            min_success_rate = max(min_success_rate, float(rate_floor))
        weights = {
            "rate": float(self._param("lambda_rate", DEFAULT_WEIGHTS["rate"])),
            "solved": float(self._param("lambda_solved", DEFAULT_WEIGHTS["solved"])),
            "breadth": float(self._param("lambda_breadth", DEFAULT_WEIGHTS["breadth"])),
        }
        max_promotions = max(int(self.kwargs.get("max_promotions_per_run", 3)), 1)
        decision_fast_track = bool(self.kwargs.get("decision_fast_track", False))
        fast_track_min_solved = max(int(self.kwargs.get("fast_track_min_solved", 1)), 1)
        max_fast_tracks = max(int(self.kwargs.get("max_fast_tracks_per_run", 2)), 1)
        # Evidence basis is a deployment choice, deliberately not policy-loaded:
        # the replay-evolved policy tunes thresholds, not what counts as evidence.
        independent_only = bool(self.kwargs.get("independent_only", False))

        usage_stats = aggregate_usage(
            read_usage_records(usage_file_path(workspace, metadata_dir, cloud=True)),
            session_dedupe=independent_only,
        )
        ideal_path = ideal_point_path(workspace, metadata_dir)
        ideal = load_ideal_point(ideal_path)

        candidates = rank_promotion_candidates(
            usage_stats,
            ideal=ideal,
            procedure_dir=procedure_dir,
            min_solved=min_solved,
            min_success_rate=min_success_rate,
            score_threshold=score_threshold,
            weights=weights,
            independent_only=independent_only,
        )
        vectors = [{key: candidate[key] for key in ("rate", "solved", "breadth")} for candidate in candidates]
        ideal = update_ideal_point(ideal, vectors)
        save_ideal_point(ideal_path, ideal)
        # ideal.update is per-scan and promotion-independent: the persisted z*
        # stays rebuildable from the unified log even when nothing promoted.
        # scanned_at marks each scan as its own occurrence, so a steady-state
        # ideal point still lands one line per scan.
        event = emit_domain_event(self.app_context, "ideal.update", {
            **{key: ideal[key] for key in OBJECTIVES},
            "scanned_at": now_iso(),
        })
        if not event["logged"]:
            self.context.response.metadata["events_dropped"] = event["reason"]

        promotable = [candidate for candidate in candidates if candidate["promotable"]][:max_promotions]

        promoted: list[dict] = []
        skipped: list[dict] = []
        promoted_paths: set[str] = set()
        for candidate in promotable:
            path = candidate["path"]
            if not (workspace / path).is_file():
                skipped.append({"path": path, "reason": "file missing"})
                continue
            response = await self.run_job("ops_muscle_promote", path=path, promotion_score=candidate["score"])
            entry = {"path": path, "score": candidate["score"], "solved": candidate["solved"],
                     "success_rate": candidate["success_rate"], "breadth": candidate["breadth"]}
            if response.success:
                promoted.append(entry)
                promoted_paths.add(path)
            else:
                skipped.append({**entry, "reason": str(response.answer)})

        fast_tracked: list[dict] = []
        if decision_fast_track:
            prefix = f"{procedure_dir.strip('/')}/"
            scored_paths = {candidate["path"] for candidate in candidates}
            below = [
                (path, stats)
                for path, stats in usage_stats.items()
                if path.startswith(prefix)
                and path not in scored_paths
                and int(stats.get("solved") or 0) >= fast_track_min_solved
                and (workspace / path).is_file()
            ]
            below.sort(key=lambda item: (-int(item[1].get("solved") or 0), -float(item[1].get("success_rate") or 0.0)))
            verdicts = await judge_sops(
                self,
                [path for path, _ in below[:max_fast_tracks]],
                min_solved=fast_track_min_solved,
            )
            for path, verdict in verdicts.items():
                if not verdict.get("promotable"):
                    continue
                response = await self.run_job(
                    "ops_muscle_promote",
                    path=path,
                    judge_probability=verdict.get("muscle_worthy"),
                )
                entry = {"path": path, "muscle_worthy": verdict.get("muscle_worthy")}
                if response.success:
                    fast_tracked.append(entry)
                else:
                    verdict["promote_error"] = str(response.answer)

        answer = (
            f"Promotion scan: {len(candidates)} feasible, {len(promotable)} above Tchebycheff bar, "
            f"{len(promoted)} promoted, {len(skipped)} skipped "
            f"(min_solved={min_solved}, min_success_rate={min_success_rate}, score_threshold={score_threshold})"
        )
        if self._policy:
            answer += f"; policy from replay (score={self._policy.get('replay_score')})"
        if decision_fast_track:
            answer += f"; fast-track judged with decision model, {len(fast_tracked)} promoted"
        self.context.response.answer = answer
        self.context.response.metadata["promotion"] = {
            "candidates": candidates,
            "promoted": promoted,
            "fast_tracked": fast_tracked,
            "skipped": skipped,
            "ideal_point": {key: round(value, 4) for key, value in ideal.items()},
            "policy_applied": bool(self._policy),
            "independent_only": independent_only,
        }
        return self.context.response

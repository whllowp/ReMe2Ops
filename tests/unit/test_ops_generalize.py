"""Evidence-integrity gate for the generalize operator (Harmony §4).

The auditor's scope moves must cite the SOP they move: ``verify_quote``
checks a >= 24-char whitespace-normalized verbatim span against the SOP
body, and ``parse_audit_reply`` downgrades uncited moves to ``keep`` (the
step surfaces them in ``metadata["generalize"]["unverified_evidence"]``).
Pure functions -- the LLM output is verified by an LLM-free checker.
"""

import json
from unittest.mock import AsyncMock, Mock

import frontmatter
import pytest

from reme.components import ApplicationContext
from reme.components.agent_wrapper.base_agent_wrapper import BaseAgentWrapper
from reme.components.file_store import BaseFileStore
from reme.components.runtime_context import RuntimeContext
from reme.steps.ops.generalize import OpsGeneralizeStep, parse_audit_reply, verify_quote

BODY = "Check the disk usage and flush stale caches before rotating the host credentials."
PATH = "digest/muscle/disk-runbook.md"
KNOWN = {PATH}


def test_verify_quote_rejects_fabricated_and_short_quotes():
    assert verify_quote("Check the disk usage and flush", BODY) is True  # >= 24 chars, verbatim
    assert verify_quote("totally invented citation of a runbook", BODY) is False  # fabricated
    assert verify_quote("check the disk usage and flush", BODY) is False  # case change: not verbatim
    assert verify_quote("short quote", BODY) is False  # below the 24-char floor
    assert verify_quote("", BODY) is False
    assert verify_quote("Check the disk usage and flush", "") is False  # nothing to verify against


def test_verify_quote_passes_reflowed_whitespace():
    assert verify_quote("Check the disk usage and flush\nstale caches", BODY) is True  # newline reflow
    assert verify_quote("Check   the   disk usage\t and flush", BODY) is True  # collapsed runs
    assert verify_quote("  Check the disk usage and flush stale caches  ", BODY) is True  # trimmed


def test_verify_quote_min_chars_floor_is_configurable():
    assert verify_quote("Check the disk", BODY, min_chars=10) is True
    assert verify_quote("Check the disk", BODY, min_chars=24) is False


def test_parse_audit_reply_without_bodies_is_byte_identical():
    reply = json.dumps({"moves": [
        {"path": PATH, "action": "promote", "scope": "general", "reason": "short note"},
        {"path": PATH, "action": "demote", "scope": "device:edge-b", "device": "edge-b", "reason": "uncited"},
        {"path": PATH, "action": "keep", "scope": "general", "reason": "already right"},
    ]})
    legacy = parse_audit_reply(reply, KNOWN)
    assert legacy == [
        {"path": PATH, "action": "promote", "scope": "general", "reason": "short note"},
        {"path": PATH, "action": "demote", "scope": "device:edge-b", "reason": "uncited"},
        {"path": PATH, "action": "keep", "scope": "general", "reason": "already right"},
    ]
    assert parse_audit_reply(reply, KNOWN, bodies=None) == legacy  # explicit None == default


def test_parse_audit_reply_gates_moves_against_bodies():
    reply = json.dumps({"moves": [
        {"path": PATH, "action": "promote", "scope": "general",
         "reason": "Check the disk usage and flush stale caches"},  # verbatim citation: passes
        {"path": PATH, "action": "demote", "scope": "device:edge-b", "device": "edge-b",
         "reason": "invented rationale that quotes nothing"},  # fabricated: downgraded
        {"path": PATH, "action": "keep", "scope": "general", "reason": "whatever"},  # keep is not gated
    ]})
    moves = parse_audit_reply(reply, KNOWN, bodies={PATH: BODY})
    assert moves[0]["action"] == "promote"
    assert "evidence_verified" not in moves[0]  # cited moves keep the historical shape
    assert moves[1]["action"] == "keep"  # uncited move cannot change scope
    assert moves[1]["evidence_verified"] is False
    assert moves[1]["scope"] == "device:edge-b"  # computed scope retained for the report
    assert moves[2]["action"] == "keep" and "evidence_verified" not in moves[2]


def test_parse_audit_reply_missing_body_fails_closed():
    reply = json.dumps({"moves": [
        {"path": PATH, "action": "promote", "scope": "general", "reason": "Check the disk usage and flush"},
    ]})
    moves = parse_audit_reply(reply, KNOWN, bodies={})  # body unavailable: nothing to verify against
    assert moves[0]["action"] == "keep"
    assert moves[0]["evidence_verified"] is False


CERT_BODY = "Rotate the host certificates then restart the daemon with a fresh key set."
CERT_PATH = "digest/muscle/cert-runbook.md"


class _FakeWrapper(BaseAgentWrapper):
    def __init__(self, reply: str):
        super().__init__()
        self._reply = reply

    async def reply(self, inputs, **kwargs):
        return {"status": "completed", "error": None, "result": self._reply}


@pytest.mark.asyncio
async def test_step_downgrades_uncited_move_and_reports_unverified(tmp_path, monkeypatch):
    monkeypatch.setattr("reme.steps.ops.generalize.llm_available", lambda step: True)
    (tmp_path / CERT_PATH).parent.mkdir(parents=True)
    (tmp_path / CERT_PATH).write_text(
        frontmatter.dumps(frontmatter.Post(CERT_BODY, name="cert", description="d", scope="device:edge-a")),
        encoding="utf-8",
    )
    reply = json.dumps({"moves": [
        {"path": CERT_PATH, "action": "promote", "scope": "general",
         "reason": "sounds plausible to me"},  # no citation -> downgraded to keep
        {"path": CERT_PATH, "action": "demote", "scope": "device:edge-b", "device": "edge-b",
         "reason": "Rotate the host certificates then restart the daemon"},  # verbatim -> applied
    ]})
    step = OpsGeneralizeStep(
        app_context=ApplicationContext(workspace_dir=str(tmp_path)),
        file_store=Mock(spec=BaseFileStore, workspace_path=tmp_path),
        agent_wrapper=_FakeWrapper(reply),
    )
    step.run_job = AsyncMock(return_value=Mock(success=True, answer="stamped"))
    response = await step(RuntimeContext())

    moves = response.metadata["generalize"]["moves"]
    assert moves[0]["action"] == "keep" and moves[0]["applied"] is False
    assert moves[1]["applied"] is True and moves[1]["scope"] == "device:edge-b"
    assert response.metadata["generalize"]["unverified_evidence"] == [
        {"path": CERT_PATH, "reason": "sounds plausible to me"},
    ]
    assert step.run_job.await_count == 1  # only the cited demote touched frontmatter

"""The shipped catalog orders curator writes and real approved schedule changes.

These regressions exercise the catalog together with Strands rather than a
test-only list of mutations. The schedule test also uses real Cedar, signed
task identity, the change Inbox and SQLite, with only the model scripted.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from strands import Agent

from custom_agents import access_runtime
from custom_agents.default_tools import builtin_tool_catalog
from custom_agents.sdk.strands.changes_first import (
    NOT_RUN_WAIT_TEXT,
    ChangesFirstToolExecutor,
    DurableWaitStopHook,
)
from custom_messages.contracts.access_v2 import AccessLevel, AccessReviewChoice
from custom_messages.enums import ChangeRecordKind
from custom_tools.providers.changes import apply_change
from custom_tools.providers.schedules import disable_scheduled_job, pause_scheduled_job
from custom_tools.runtime_context import pending_durable_wait, task_work
from tests.task_work_support import set_agent_ref
from tests.change_approval_support import needs_cedar, owner, use_signed_contexts
from tests.test_changes_first_executor import CALLS, ScriptedModel, read_note, step_results
from tests.test_system_schedule_changes import _lead, _schedule, _stored, _version


@pytest.mark.parametrize(
    ("tool_id", "kind"),
    [
        ("fn:knowledge", ChangeRecordKind.KNOWLEDGE_PAGE),
        ("fn:knowledge_curation", ChangeRecordKind.KNOWLEDGE_PAGE),
        ("fn:changes", ChangeRecordKind.STAGED_CHANGE),
    ],
)
def test_every_mutation_in_the_knowledge_and_change_tools_is_ordered(tool_id, kind) -> None:
    """New writes in these record-owning tools must not silently run among reads."""

    catalog = builtin_tool_catalog()
    bindings = [binding for binding in catalog.functions.values() if binding.tool_id == tool_id]
    assert bindings
    for binding in bindings:
        assert binding.argument is None
        expected = None if binding.level is AccessLevel.READ else kind
        assert catalog.record_kind(binding.function) is expected, binding.function


@needs_cedar
def test_a_real_system_schedule_approval_skips_calls_and_applies_on_resumed_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_signed_contexts(monkeypatch)
    CALLS.clear()
    lead = _lead(tmp_path, authorization_enabled=True)
    _schedule(lead, "hb_sched_team", system=True)
    _schedule(lead, "sched_personal")
    set_agent_ref(lead)
    staged = json.loads(pause_scheduled_job("hb_sched_team", _version(lead, "hb_sched_team"), duration_minutes=30))
    assert staged["status"] == "approval_required"
    catalog = builtin_tool_catalog()
    agent = Agent(
        model=ScriptedModel(
            [
                ("read_note", {}),
                ("apply_change", {"change_id": staged["change_id"], "reason": "Pause for maintenance."}),
                (
                    "disable_scheduled_job",
                    {"schedule_id": "sched_personal", "expected_record_digest": _version(lead, "sched_personal")},
                ),
            ]
        ),
        tools=[read_note, apply_change, disable_scheduled_job],
        callback_handler=None,
        hooks=[DurableWaitStopHook()],
        tool_executor=ChangesFirstToolExecutor(catalog.record_kind, pauses_turn_of=catalog.pauses_turn),
    )
    try:
        with task_work(lead.task_manager.current_task_id, can_pause=True):
            paused = asyncio.run(agent.invoke_async("go"))
            wait_req = pending_durable_wait()

        assert paused.stop_reason == "end_turn"
        assert wait_req is not None
        assert CALLS == []
        assert _stored(lead, "hb_sched_team").paused_until is None
        first_results = {result["toolUseId"]: result for result in step_results(agent)}
        assert first_results["call-0"]["content"][0]["text"] == NOT_RUN_WAIT_TEXT
        assert first_results["call-2"]["content"][0]["text"] == NOT_RUN_WAIT_TEXT
        assert json.loads(first_results["call-1"]["content"][0]["text"])["status"] == "waiting"

        requests = access_runtime.runtime_requests(lead)
        requests.decide(wait_req.reason["access_request_id"], owner(lead), AccessReviewChoice.APPROVE)

        # Fresh turn after approval applies the approved change without re-running skipped calls.
        resumed_agent = Agent(
            model=ScriptedModel(
                [("apply_change", {"change_id": staged["change_id"], "reason": "Pause for maintenance."})]
            ),
            tools=[apply_change],
            callback_handler=None,
            hooks=[DurableWaitStopHook()],
            tool_executor=ChangesFirstToolExecutor(catalog.record_kind, pauses_turn_of=catalog.pauses_turn),
        )
        with task_work(lead.task_manager.current_task_id, can_pause=True):
            asyncio.run(resumed_agent.invoke_async("continue"))
            assert pending_durable_wait() is None

        results = {result["toolUseId"]: result for result in step_results(resumed_agent)}
        assert results["call-0"]["status"] == "success"
        assert json.loads(results["call-0"]["content"][0]["text"])["status"] == "applied"
        assert _stored(lead, "hb_sched_team").paused_until is not None
        assert _stored(lead, "sched_personal").enabled is True
        assert CALLS == []
    finally:
        set_agent_ref(None)
        access_runtime._runtime_access.cache_clear()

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
from custom_tools.providers.knowledge_curation import publish_contribution
from custom_tools.providers.schedules import disable_scheduled_job, pause_scheduled_job
from custom_tools.runtime_context import pending_durable_wait, task_work
from tests.task_work_support import set_agent_ref
from tests.change_approval_support import needs_cedar, owner, use_signed_contexts
from tests.test_changes_first_executor import CALLS, DenyCall, ScriptedModel, not_run, read_note, step_results
from tests.test_system_schedule_changes import _lead, _schedule, _stored, _version


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        (publish_contribution, {"contribution_id": "kc_pending"}),
        (apply_change, {"change_id": "sys_sched_chg_pending", "reason": "Pause for maintenance."}),
    ],
    ids=["curator-publication", "staged-plan-application"],
)
def test_a_denied_catalog_mutation_skips_the_steps_other_calls(tool, arguments) -> None:
    CALLS.clear()
    agent = Agent(
        model=ScriptedModel([("read_note", {}), (tool.tool_name, arguments)]),
        tools=[read_note, tool],
        callback_handler=None,
        hooks=[DenyCall(tool.tool_name)],
        tool_executor=ChangesFirstToolExecutor(builtin_tool_catalog().record_kind),
    )

    asyncio.run(agent.invoke_async("go"))

    assert CALLS == []
    results = step_results(agent)
    assert not_run(results[0])
    assert results[1]["status"] == "error" and not not_run(results[1])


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


def test_every_provider_calling_request_durable_wait_is_marked_pauses_turn_in_catalog() -> None:
    """C05: every tool provider module calling request_durable_wait must have its waiting operation(s) marked pauses_turn."""
    import ast

    catalog = builtin_tool_catalog()
    providers_dir = Path(__file__).resolve().parents[1] / "custom_tools" / "providers"
    pausing_modules: set[str] = set()
    for path in sorted(providers_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                name = func.id if isinstance(func, ast.Name) else (func.attr if isinstance(func, ast.Attribute) else "")
                if name in {"request_durable_wait", "submit_and_wait"}:
                    pausing_modules.add(path.stem)
                    break

    # Every module that requests a durable wait must have at least one catalog binding marked pauses_turn,
    # and every binding in the catalog marked pauses_turn must resolve via catalog.pauses_turn(...).
    assert pausing_modules == {
        "access",
        "access_proposals",
        "access_workflows",
        "capabilities",
        "changes",
        "timed_waits",
    }
    expected_pausing_calls = [
        ("wait", {}),
        ("long_wait", {}),
        ("request_access", {}),
        ("apply_change", {}),
        ("request_access_workflow_approvals", {}),
        ("propose_access_change", {}),
        ("mcp_connections", {"action": "propose"}),
        ("set_up_tools", {}),
    ]
    for fn, args in expected_pausing_calls:
        assert catalog.pauses_turn(fn, args) is True, (fn, args)

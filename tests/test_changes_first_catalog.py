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
    """C05 / C20: trace the real AST call graph across custom_tools/providers/*.py from every @tool
    function to request_durable_wait, and assert exact two-way parity with pauses_turn in the catalog."""
    import ast

    catalog = builtin_tool_catalog()
    providers_dir = Path(__file__).resolve().parents[1] / "custom_tools" / "providers"

    def _is_tool_decorator(dec: ast.expr) -> bool:
        if isinstance(dec, ast.Name):
            return dec.id == "tool"
        if isinstance(dec, ast.Attribute):
            return dec.attr == "tool"
        if isinstance(dec, ast.Call):
            return _is_tool_decorator(dec.func)
        return False

    def _collect_callees(
        node: ast.AST,
        mod: str,
        fn_imports: dict[str, tuple[str, str]],
        mod_imports: dict[str, str],
    ) -> set[tuple[str, str]]:
        """Collect both direct calls and function references (e.g. passed to asyncio.to_thread)."""
        callees: set[tuple[str, str]] = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Name):
                if child.id in fn_imports:
                    callees.add(fn_imports[child.id])
                else:
                    callees.add((mod, child.id))
            elif isinstance(child, ast.Attribute):
                if isinstance(child.value, ast.Name) and child.value.id in mod_imports:
                    callees.add((mod_imports[child.value.id], child.attr))
                elif child.attr == "request_durable_wait":
                    callees.add(("__runtime__", "request_durable_wait"))
        return callees

    tool_functions: dict[tuple[str, str], str] = {}
    call_graph: dict[tuple[str, str], set[tuple[str, str]]] = {}

    for path in sorted(providers_dir.glob("*.py")):
        mod = path.stem
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        fn_imports: dict[str, tuple[str, str]] = {}
        mod_imports: dict[str, str] = {}

        # Collect both module-level and inline imports across the file so helper imports are traced too.
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                target_mod = node.module or ""
                if target_mod.startswith("custom_tools.providers."):
                    src_mod = target_mod.split(".")[-1]
                elif node.level >= 1 and target_mod:
                    src_mod = target_mod.split(".")[-1]
                elif target_mod == "custom_tools.runtime_context":
                    src_mod = "__runtime__"
                elif target_mod == "custom_tools.providers" or (node.level >= 1 and not target_mod):
                    for alias in node.names:
                        mod_imports[alias.asname or alias.name] = alias.name
                    continue
                else:
                    continue
                for alias in node.names:
                    fn_imports[alias.asname or alias.name] = (src_mod, alias.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("custom_tools.providers."):
                        mod_imports[alias.asname or alias.name] = alias.name.split(".")[-1]

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                key = (mod, node.name)
                call_graph[key] = _collect_callees(node, mod, fn_imports, mod_imports)
                if any(_is_tool_decorator(dec) for dec in node.decorator_list):
                    tool_functions[key] = node.name

    # Compute transitive reachability to ("__runtime__", "request_durable_wait").
    sink = ("__runtime__", "request_durable_wait")
    reaching: set[tuple[str, str]] = {sink}
    changed = True
    while changed:
        changed = False
        for caller, callees in call_graph.items():
            if caller not in reaching and (callees & reaching):
                reaching.add(caller)
                changed = True

    discovered_pausing_tools = {name for key, name in tool_functions.items() if key in reaching}
    catalog_pausing_tools = {
        binding.function
        for binding in catalog.functions.values()
        if binding.pauses_turn or binding.pauses_turn_values
    }
    # Every @tool function whose call graph reaches request_durable_wait MUST be marked pauses_turn in the catalog,
    # and every pauses_turn catalog entry MUST correspond to a real pausing @tool function.
    assert discovered_pausing_tools == catalog_pausing_tools, (
        f"AST pausing tools {sorted(discovered_pausing_tools)} != catalog pauses_turn {sorted(catalog_pausing_tools)}"
    )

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
    assert catalog.pauses_turn("mcp_connections", {"action": "list"}) is False

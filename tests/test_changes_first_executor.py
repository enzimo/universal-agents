"""Record changes run first in a model step; a failed one skips the step's later calls.

Real pieces: Strands agents on the locked SDK version, with the executor
(``custom_agents.sdk.strands.changes_first``), durable wait stopping
(``DurableWaitStopHook``), structured-output handling, and a hook that denies a
call the way the access hook does. Only the model is scripted. These tests also
guard the private SDK names the executor uses.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Mapping
from typing import Any

import pytest
from pydantic import BaseModel
from strands import Agent, tool
from strands.hooks import BeforeToolCallEvent, HookProvider, HookRegistry
from strands.models.model import Model
from strands.tools.executors import ConcurrentToolExecutor
from strands.tools.executors._executor import ToolExecutor

from custom_agents.default_tools import builtin_tool_catalog
from custom_agents.sdk.strands.changes_first import (
    DURABLE_WAIT_END_TURN_TEXT,
    NOT_RUN_TEXT,
    NOT_RUN_WAIT_TEXT,
    ChangesFirstToolExecutor,
    DurableWaitStopHook,
)
from custom_agents.turn_work_notes import tool_calls_from_messages
from custom_messages.enums import ChangeRecordKind
from custom_tools.runtime_context import request_durable_wait, task_work

CALLS: list[str] = []


@tool
def read_note() -> str:
    """Read a note."""
    CALLS.append("read_note")
    return "note"


@tool
def change_a(outcome: str) -> Any:
    """A record change that succeeds, is refused, or fails."""
    CALLS.append(f"change_a:{outcome}")
    if outcome == "refused":
        return {"status": "error", "content": [{"text": json.dumps({"ok": False, "error_code": "refused"})}]}
    if outcome == "raises":
        raise RuntimeError("store unavailable")
    return "saved"


@tool
def change_b() -> str:
    """A second record change."""
    CALLS.append("change_b")
    return "saved"


@tool
def change_after_approval() -> str:
    """A record change that requests a durable wait for a person's decision first."""
    CALLS.append("change_after_approval:wait")
    request_durable_wait(
        kind="access_request",
        wait_id="req-approval-1",
        reason={"kind": "access_request", "access_request_id": "req-approval-1"},
        tool_name="change_after_approval",
    )
    return json.dumps({"status": "waiting", "request_id": "req-approval-1"})


TOOLS = [read_note, change_a, change_b, change_after_approval]
CHANGES = {"change_a", "change_b", "change_after_approval"}


def record_kind_of(name: str, _arguments: Mapping[str, Any]) -> ChangeRecordKind | None:
    return ChangeRecordKind.MEMORY_FACT if name in CHANGES else None


class TurnDecision(BaseModel):
    done: bool


class ScriptedModel(Model):
    """Asks for the given calls in one step; later steps answer, or give a TurnDecision when asked."""

    def __init__(self, calls: list[tuple[str, dict[str, Any]]]) -> None:
        self.calls = calls
        self.steps = 0

    def update_config(self, **config: Any) -> None:
        pass

    def get_config(self) -> dict[str, Any]:
        return {"model_id": "scripted"}

    async def structured_output(self, *args: Any, **kwargs: Any):
        raise AssertionError("No structured output call expected")
        yield

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.steps += 1
        yield {"messageStart": {"role": "assistant"}}
        if self.steps == 1:
            for index, (name, arguments) in enumerate(self.calls):
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": f"call-{index}", "name": name}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(arguments)}}}}
                yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            return
        if any(spec["name"] == "TurnDecision" for spec in tool_specs or ()):
            yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": f"decision-{self.steps}", "name": "TurnDecision"}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps({"done": True})}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            return
        yield {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "done"}}}
        yield {"contentBlockStop": {"contentBlockIndex": 0}}
        yield {"messageStop": {"stopReason": "end_turn"}}


class DenyCall(HookProvider):
    """Refuses one tool before it runs, as the access hook refuses a call."""

    def __init__(self, name: str) -> None:
        self.name = name

    def register_hooks(self, registry: HookRegistry, **_kwargs: Any) -> None:
        registry.add_callback(BeforeToolCallEvent, self._before)

    def _before(self, event: BeforeToolCallEvent) -> None:
        if event.tool_use["name"] == self.name:
            event.cancel_tool = "Access denied."


def make_agent(calls: list[tuple[str, dict[str, Any]]], hooks: list[HookProvider] | None = None) -> Agent:
    CALLS.clear()
    return Agent(
        model=ScriptedModel(calls),
        tools=TOOLS,
        callback_handler=None,
        hooks=hooks or [],
        tool_executor=ChangesFirstToolExecutor(record_kind_of),
    )


def step_results(agent: Agent) -> list[dict[str, Any]]:
    """The first step's tool results, in the order the model sees them."""

    for message in agent.messages:
        results = [block["toolResult"] for block in message["content"] if "toolResult" in block]
        if results:
            return results
    raise AssertionError("No tool results")


def not_run(result: Mapping[str, Any]) -> bool:
    return result["status"] == "error" and result["content"][0]["text"] == NOT_RUN_TEXT


def test_changes_run_first_one_at_a_time_and_results_keep_call_order() -> None:
    agent = make_agent([("read_note", {}), ("change_a", {"outcome": "ok"}), ("change_b", {})])

    asyncio.run(agent.invoke_async("go"))

    assert CALLS == ["change_a:ok", "change_b", "read_note"]
    assert [result["toolUseId"] for result in step_results(agent)] == ["call-0", "call-1", "call-2"]
    assert all(result["status"] == "success" for result in step_results(agent))


@pytest.mark.parametrize("outcome", ["refused", "raises"])
def test_a_failed_change_skips_every_later_call_of_the_step(outcome: str, caplog: pytest.LogCaptureFixture) -> None:
    agent = make_agent(
        [("read_note", {}), ("change_a", {"outcome": outcome}), ("change_b", {}), ("read_note", {})]
    )

    with caplog.at_level("INFO", logger="custom_agents.sdk.strands.changes_first"):
        asyncio.run(agent.invoke_async("go"))

    assert CALLS == [f"change_a:{outcome}"]
    results = step_results(agent)
    assert [result["toolUseId"] for result in results] == ["call-0", "call-1", "call-2", "call-3"]
    assert results[1]["status"] == "error" and not not_run(results[1])
    assert [not_run(results[index]) for index in (0, 2, 3)] == [True, True, True]
    assert "event=changes_first_step_stopped" in caplog.text
    assert "outcome=failed" in caplog.text


def test_an_access_denial_of_a_change_skips_the_rest_of_the_step() -> None:
    agent = make_agent([("change_a", {"outcome": "ok"}), ("read_note", {})], hooks=[DenyCall("change_a")])

    asyncio.run(agent.invoke_async("go"))

    assert CALLS == []
    assert not_run(step_results(agent)[1])


def test_a_denied_other_call_does_not_stop_the_changes() -> None:
    agent = make_agent([("read_note", {}), ("change_a", {"outcome": "ok"})], hooks=[DenyCall("read_note")])

    asyncio.run(agent.invoke_async("go"))

    assert CALLS == ["change_a:ok"]
    results = step_results(agent)
    assert results[1]["status"] == "success"
    assert results[0]["status"] == "error" and not not_run(results[0])


def test_skipped_calls_never_run_when_a_record_change_requests_a_durable_wait() -> None:
    """C28: a record change that starts a durable wait runs first and skips later calls without Strands interrupts."""
    CALLS.clear()
    model = ScriptedModel([("read_note", {}), ("change_after_approval", {}), ("change_b", {})])
    agent = Agent(
        model=model,
        tools=TOOLS,
        callback_handler=None,
        hooks=[DurableWaitStopHook()],
        tool_executor=ChangesFirstToolExecutor(
            record_kind_of,
            pauses_turn_of=lambda name, _args: name == "change_after_approval",
        ),
    )

    with task_work("t-change-wait", can_pause=True):
        paused = asyncio.run(agent.invoke_async("go"))

    assert paused.stop_reason == "end_turn"
    assert model.steps == 1
    assert CALLS == ["change_after_approval:wait"]
    results = {result["toolUseId"]: result for result in step_results(agent)}
    assert results["call-1"]["status"] == "success"
    assert results["call-0"]["status"] == "error" and results["call-0"]["content"][0]["text"] == NOT_RUN_WAIT_TEXT
    assert results["call-2"]["status"] == "error" and results["call-2"]["content"][0]["text"] == NOT_RUN_WAIT_TEXT


def test_a_turn_decision_skipped_with_the_step_is_asked_for_again() -> None:
    agent = make_agent([("change_a", {"outcome": "refused"}), ("TurnDecision", {"done": True})])

    result = asyncio.run(agent.invoke_async("go", structured_output_model=TurnDecision))

    assert CALLS == ["change_a:refused"]
    assert not_run(step_results(agent)[1])
    assert result.structured_output == TurnDecision(done=True)


def test_a_step_without_changes_runs_its_calls_as_before() -> None:
    agent = make_agent([("read_note", {}), ("read_note", {})])

    asyncio.run(agent.invoke_async("go"))

    assert CALLS == ["read_note", "read_note"]
    assert all(result["status"] == "success" for result in step_results(agent))


def test_the_private_sdk_names_the_executor_uses_are_unchanged() -> None:
    """The executor overrides ``_execute`` and calls ``_stream_with_trace`` (Strands' own executors do too)."""

    execute = inspect.signature(ConcurrentToolExecutor._execute)
    assert list(execute.parameters) == [
        "self",
        "agent",
        "tool_uses",
        "tool_results",
        "cycle_trace",
        "cycle_span",
        "invocation_state",
        "structured_output_context",
    ]
    stream = inspect.signature(ToolExecutor._stream_with_trace)
    assert list(stream.parameters)[:7] == [
        "agent",
        "tool_use",
        "tool_results",
        "cycle_trace",
        "cycle_span",
        "invocation_state",
        "structured_output_context",
    ]
    assert "tool_executor" in inspect.signature(Agent).parameters


@pytest.mark.parametrize(
    ("function", "arguments", "kind"),
    [
        ("memory", {"action": "replace"}, ChangeRecordKind.MEMORY_FACT),
        ("memory", {"action": "list"}, None),
        ("topic_tags", {"action": "tag_thread"}, None),
        ("knowledge_write", {}, ChangeRecordKind.KNOWLEDGE_PAGE),
        ("knowledge_read", {}, None),
        ("update_scheduled_job", {}, ChangeRecordKind.SCHEDULE),
        ("pause_scheduled_job", {}, ChangeRecordKind.SCHEDULE),
        ("authorize_scheduled_job_access", {}, None),
        ("update_heartbeat_item", {}, ChangeRecordKind.HEARTBEAT_ITEM),
        ("objectives", {"action": "update_status"}, ChangeRecordKind.OBJECTIVE),
        ("objectives", {"action": "get"}, None),
        ("objective_work_profiles", {"action": "apply"}, ChangeRecordKind.OBJECTIVE),
        ("objective_work_profiles", {"action": "export"}, None),
        ("start_isolated_recovery", {}, None),
        ("file_write", {}, ChangeRecordKind.FILE),
        ("file_read", {}, None),
        ("python_env", {"action": "write_file"}, ChangeRecordKind.FILE),
        ("python_env", {"action": "run"}, None),
        ("shell", {}, None),
    ],
)
def test_the_shipped_catalog_names_which_calls_change_records(
    function: str, arguments: dict[str, Any], kind: ChangeRecordKind | None
) -> None:
    assert builtin_tool_catalog().record_kind(function, arguments) is kind


@pytest.mark.parametrize(
    ("function", "arguments", "expected"),
    [
        ("wait", {}, True),
        ("long_wait", {}, True),
        ("request_access", {}, True),
        ("set_up_tools", {}, True),
        ("request_access_workflow_approvals", {}, True),
        ("apply_change", {}, True),
        ("propose_access_change", {}, True),
        ("mcp_connections", {"action": "propose"}, True),
        ("mcp_connections", {"action": "list"}, False),
        ("mcp_connections", {}, False),
        ("memory", {"action": "list"}, False),
        ("shell", {}, False),
    ],
)
def test_the_shipped_catalog_names_which_calls_pause_the_turn(
    function: str, arguments: dict[str, Any], expected: bool
) -> None:
    assert builtin_tool_catalog().pauses_turn(function, arguments) is expected


@tool
def read_after() -> str:
    """A read call listed after a waiting tool."""
    CALLS.append("read_after")
    return "after"


@tool
def wait_durably() -> str:
    """A tool that requests a durable wait without an in-process Strands interrupt."""
    CALLS.append("wait_durably")
    request_durable_wait(kind="timed_wait", wait_id="w-1", reason={"kind": "timed_wait"})
    return json.dumps({"status": "waiting", "wait_id": "w-1"})


def test_durable_wait_preserves_earlier_calls_skips_later_calls_as_not_run_and_stops_turn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C05/C10: calls listed before a waiting tool run; later calls are skipped with NOT_RUN_WAIT_TEXT and logged as not_run."""
    CALLS.clear()
    model = ScriptedModel([("read_note", {}), ("wait_durably", {}), ("read_after", {})])
    agent = Agent(
        model=model,
        tools=[read_note, wait_durably, read_after],
        callback_handler=None,
        hooks=[DurableWaitStopHook()],
        tool_executor=ChangesFirstToolExecutor(
            record_kind_of,
            pauses_turn_of=lambda name, _args: name == "wait_durably",
        ),
    )

    with caplog.at_level("INFO", logger="custom_agents.sdk.strands.changes_first"), task_work("t-1", can_pause=True):
        result = asyncio.run(agent.invoke_async("go", structured_output_model=TurnDecision))

    assert result.stop_reason == "end_turn"
    assert model.steps == 1
    assert CALLS == ["read_note", "wait_durably"]
    results = step_results(agent)
    assert [r["toolUseId"] for r in results] == ["call-0", "call-1", "call-2"]
    assert results[0]["status"] == "success"
    assert results[1]["status"] == "success"
    assert results[2]["status"] == "error" and results[2]["content"][0]["text"] == NOT_RUN_WAIT_TEXT
    assert str(result).strip() == DURABLE_WAIT_END_TURN_TEXT
    assert "event=changes_first_step_stopped" in caplog.text
    assert "outcome=waiting" in caplog.text

    # Turn work note records the skipped call as not_run rather than error (C10).
    recorded = tool_calls_from_messages(agent.messages)
    assert [(c["tool"], c["status"]) for c in recorded] == [
        ("read_note", "success"),
        ("wait_durably", "success"),
        ("read_after", "not_run"),
    ]

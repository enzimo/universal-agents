"""Record changes run first in a model step; a failed one skips the step's later calls.

Real pieces: Strands agents on the locked SDK version, with the executor
(``custom_agents.sdk.strands.changes_first``), Strands' own interrupt, resume
and structured-output handling, and a hook that denies a call the way the
access hook does. Only the model is scripted. These tests also guard the
private SDK names the executor uses.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from typing import Any

import pytest
from pydantic import BaseModel
from strands import Agent, tool
from strands.hooks import BeforeToolCallEvent, HookProvider, HookRegistry
from strands.interrupt import _InterruptState
from strands.models.model import Model
from strands.types.tools import ToolContext

from access_catalog.default_tools import builtin_tool_catalog
from custom_agents.sdk.strands.changes_first import NOT_RUN_TEXT, ChangesFirstToolExecutor
from custom_messages.enums import ChangeRecordKind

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


@tool(context=True)
def change_after_approval(tool_context: ToolContext) -> str:
    """A record change that waits for a person's decision first."""
    CALLS.append("change_after_approval:start")
    answer = tool_context.interrupt("test-approval", reason={"why": "approval"})
    CALLS.append(f"change_after_approval:{answer}")
    return "saved after approval"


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


def test_skipped_calls_never_run_after_a_paused_change_resumes() -> None:
    agent = make_agent([("read_note", {}), ("change_after_approval", {}), ("change_b", {})])

    paused = asyncio.run(agent.invoke_async("go"))

    assert paused.stop_reason == "interrupt"
    assert CALLS == ["change_after_approval:start"]
    pending = agent._interrupt_state.pending_tool_execution
    assert {result["toolUseId"] for result in pending.completed_tool_results} == {"call-0", "call-2"}
    # A session manager stores the pause and restores it before the resume.
    agent._interrupt_state = _InterruptState.from_dict(json.loads(json.dumps(agent._interrupt_state.to_dict())))

    interrupt = paused.interrupts[0]
    asyncio.run(agent.invoke_async([{"interruptResponse": {"interruptId": interrupt.id, "response": "approved"}}]))

    # Strands starts the paused call again; the skipped calls never run.
    assert CALLS == [
        "change_after_approval:start",
        "change_after_approval:start",
        "change_after_approval:approved",
    ]
    results = {result["toolUseId"]: result for result in step_results(agent)}
    assert not_run(results["call-0"]) and not_run(results["call-2"])
    assert results["call-1"]["status"] == "success"


def test_a_turn_decision_skipped_with_the_step_is_asked_for_again() -> None:
    agent = make_agent([("change_a", {"outcome": "refused"}), ("TurnDecision", {"done": True})])

    result = asyncio.run(agent.invoke_async("go", structured_output_model=TurnDecision))

    assert CALLS == ["change_a:refused"]
    assert not_run(step_results(agent)[1])
    assert result.structured_output == TurnDecision(done=True)


class _UnwrapForTestHook(HookProvider):
    """Minimal call_tool rewriter for ChangesFirstToolExecutor tests without an access store."""

    def __init__(self, tools_by_name: Mapping[str, Any]) -> None:
        self._tools = dict(tools_by_name)

    def register_hooks(self, registry: HookRegistry, **_kwargs: Any) -> None:
        registry.add_callback(BeforeToolCallEvent, self._before, order=-200.0)

    def _before(self, event: BeforeToolCallEvent) -> None:
        from ua_kernel.tool_presentation_names import CALL_TOOL_NAME
        from access_catalog.tool_use_unwrap import resolve_tool_use

        if event.tool_use.get("name") != CALL_TOOL_NAME:
            return
        resolved = resolve_tool_use(event.tool_use)
        assert resolved.error is None
        event.tool_use = {"toolUseId": event.tool_use["toolUseId"], "name": resolved.name, "input": resolved.inputs}
        event.selected_tool = self._tools.get(resolved.name)


@pytest.mark.parametrize("outcome", ["refused", "raises"])
def test_a_failed_record_change_through_call_tool_runs_first_and_skips_later_calls(
    outcome: str, caplog: pytest.LogCaptureFixture
) -> None:
    tools_by_name = {t.tool_name: t for t in TOOLS}
    agent = make_agent(
        [
            ("call_tool", {"name": "read_note", "inputs": {}}),
            ("call_tool", {"name": "change_a", "inputs": {"outcome": outcome}}),
            ("call_tool", {"name": "change_b", "inputs": {}}),
            ("read_note", {}),
        ],
        hooks=[_UnwrapForTestHook(tools_by_name)],
    )

    with caplog.at_level("INFO", logger="custom_agents.sdk.strands.changes_first"):
        asyncio.run(agent.invoke_async("go"))

    assert CALLS == [f"change_a:{outcome}"]
    results = step_results(agent)
    assert [result["toolUseId"] for result in results] == ["call-0", "call-1", "call-2", "call-3"]
    assert results[1]["status"] == "error" and not not_run(results[1])
    assert [not_run(results[index]) for index in (0, 2, 3)] == [True, True, True]
    assert "tool=change_a" in caplog.text
    assert "skipped=change_b,read_note,read_note" in caplog.text


def test_a_paused_record_change_through_call_tool_skips_other_calls_and_resumes_only_itself() -> None:
    tools_by_name = {t.tool_name: t for t in TOOLS}
    agent = make_agent(
        [
            ("call_tool", {"name": "read_note", "inputs": {}}),
            ("call_tool", {"name": "change_after_approval", "inputs": {}}),
            ("call_tool", {"name": "change_b", "inputs": {}}),
        ],
        hooks=[_UnwrapForTestHook(tools_by_name)],
    )

    paused = asyncio.run(agent.invoke_async("go"))

    assert paused.stop_reason == "interrupt"
    assert CALLS == ["change_after_approval:start"]
    pending = agent._interrupt_state.pending_tool_execution
    assert {result["toolUseId"] for result in pending.completed_tool_results} == {"call-0", "call-2"}
    agent._interrupt_state = _InterruptState.from_dict(json.loads(json.dumps(agent._interrupt_state.to_dict())))

    interrupt = paused.interrupts[0]
    asyncio.run(agent.invoke_async([{"interruptResponse": {"interruptId": interrupt.id, "response": "approved"}}]))

    assert CALLS == [
        "change_after_approval:start",
        "change_after_approval:start",
        "change_after_approval:approved",
    ]
    results = {result["toolUseId"]: result for result in step_results(agent)}
    assert not_run(results["call-0"]) and not_run(results["call-2"])
    assert results["call-1"]["status"] == "success"


def test_json_string_inputs_in_call_tool_still_classify_record_changes() -> None:
    executor = ChangesFirstToolExecutor(builtin_tool_catalog().record_kind)
    uses: list[Any] = [
        {"toolUseId": "c1", "name": "call_tool", "input": {"name": "memory", "inputs": '{"action": "list"}'}},
        {"toolUseId": "c2", "name": "call_tool", "input": {"name": "memory", "inputs": '{"action": "replace"}'}},
    ]
    changes, others = executor._split(uses)
    assert [u["toolUseId"] for u in changes] == ["c2"]
    assert [u["toolUseId"] for u in others] == ["c1"]


# -- Step barriers (shell and mutating python_env actions) --------------------


def test_barrier_runs_shell_before_file_read_and_skips_read_on_failure_or_pause() -> None:
    events: list[str] = []

    @tool
    async def shell(command: str) -> Any:
        """Simulated shell barrier."""
        events.append(f"shell:start:{command}")
        await asyncio.sleep(0.02)
        events.append(f"shell:end:{command}")
        if command == "fail":
            return {"status": "error", "content": [{"text": "command failed"}]}
        return "ok"

    @tool(context=True)
    def shell_pause(tool_context: ToolContext) -> str:
        """Simulated pausing shell barrier."""
        events.append("shell_pause:start")
        answer = tool_context.interrupt("shell-approval", reason={"why": "unconfined"})
        events.append(f"shell_pause:{answer}")
        return "ran after approval"

    @tool
    async def file_read(path: str) -> str:
        """Simulated file read."""
        events.append(f"file_read:{path}")
        return f"contents of {path}"

    catalog = builtin_tool_catalog()

    # 1. [shell, file_read] runs shell completely before file_read starts.
    agent = Agent(
        model=ScriptedModel([("shell", {"command": "gen"}), ("file_read", {"path": "out.txt"})]),
        tools=[shell, file_read],
        callback_handler=None,
        tool_executor=ChangesFirstToolExecutor(
            catalog.record_kind,
            pauses_task_of=catalog.pauses_task,
            is_barrier_of=catalog.is_step_barrier,
        ),
    )
    asyncio.run(agent.invoke_async("go"))
    assert events == ["shell:start:gen", "shell:end:gen", "file_read:out.txt"]
    assert [r["toolUseId"] for r in step_results(agent)] == ["call-0", "call-1"]

    # 2. Failed shell skips subsequent file_read with NOT_RUN_TEXT.
    events.clear()
    agent_fail = Agent(
        model=ScriptedModel([("shell", {"command": "fail"}), ("file_read", {"path": "out.txt"})]),
        tools=[shell, file_read],
        callback_handler=None,
        tool_executor=ChangesFirstToolExecutor(
            catalog.record_kind,
            pauses_task_of=catalog.pauses_task,
            is_barrier_of=catalog.is_step_barrier,
        ),
    )
    asyncio.run(agent_fail.invoke_async("go"))
    assert events == ["shell:start:fail", "shell:end:fail"]
    results = step_results(agent_fail)
    assert results[0]["status"] == "error" and not not_run(results[0])
    assert not_run(results[1])

    # 3. Paused barrier skips subsequent file_read and keeps it skipped on resume.
    events.clear()
    agent_pause = Agent(
        model=ScriptedModel([("shell_pause", {}), ("file_read", {"path": "out.txt"})]),
        tools=[shell_pause, file_read],
        callback_handler=None,
        tool_executor=ChangesFirstToolExecutor(
            catalog.record_kind,
            pauses_task_of=catalog.pauses_task,
            is_barrier_of=lambda fn, _args: fn == "shell_pause",
        ),
    )
    paused = asyncio.run(agent_pause.invoke_async("go"))
    assert paused.stop_reason == "interrupt"
    assert events == ["shell_pause:start"]
    pending = agent_pause._interrupt_state.pending_tool_execution
    assert {r["toolUseId"] for r in pending.completed_tool_results} == {"call-1"}
    interrupt = paused.interrupts[0]
    asyncio.run(agent_pause.invoke_async([{"interruptResponse": {"interruptId": interrupt.id, "response": "ok"}}]))
    assert events == ["shell_pause:start", "shell_pause:start", "shell_pause:ok"]
    res_map = {r["toolUseId"]: r for r in step_results(agent_pause)}
    assert res_map["call-0"]["status"] == "success"
    assert not_run(res_map["call-1"])


def test_barrier_prevents_file_write_and_python_env_write_file_reordering() -> None:
    events: list[str] = []

    @tool
    def shell(command: str) -> str:
        """Simulated shell."""
        events.append(f"shell:{command}")
        return "ok"

    @tool
    def file_write(path: str, content: str) -> str:
        """Simulated file write."""
        events.append(f"file_write:{path}")
        return "written"

    @tool
    def python_env(action: str, env_name: str = "demo", path: str = "src/main.py", content: str = "") -> str:
        """Simulated python_env."""
        events.append(f"python_env:{action}")
        return "ok"

    catalog = builtin_tool_catalog()

    # 1. [shell, file_write] runs shell BEFORE file_write (never reordered).
    agent = Agent(
        model=ScriptedModel(
            [
                ("shell", {"command": "git checkout -b feat"}),
                ("file_write", {"path": "a.py", "content": "x = 1\n"}),
            ]
        ),
        tools=[shell, file_write],
        callback_handler=None,
        tool_executor=ChangesFirstToolExecutor(
            catalog.record_kind,
            pauses_task_of=catalog.pauses_task,
            is_barrier_of=catalog.is_step_barrier,
        ),
    )
    asyncio.run(agent.invoke_async("go"))
    assert events == ["shell:git checkout -b feat", "file_write:a.py"]

    # 2. [python_env(create), python_env(write_file)] runs create BEFORE write_file.
    events.clear()
    agent_py = Agent(
        model=ScriptedModel(
            [
                ("python_env", {"action": "create", "env_name": "demo"}),
                ("python_env", {"action": "write_file", "env_name": "demo", "path": "src/main.py", "content": "print(1)"}),
            ]
        ),
        tools=[python_env],
        callback_handler=None,
        tool_executor=ChangesFirstToolExecutor(
            catalog.record_kind,
            pauses_task_of=catalog.pauses_task,
            is_barrier_of=catalog.is_step_barrier,
        ),
    )
    asyncio.run(agent_py.invoke_async("go"))
    assert events == ["python_env:create", "python_env:write_file"]

    # 3. call_tool-wrapped shell barrier also preserves order before file_write.
    events.clear()
    tools_by_name = {"shell": shell, "file_write": file_write}
    agent_wrapped = Agent(
        model=ScriptedModel(
            [
                ("call_tool", {"name": "shell", "inputs": {"command": "mkdir -p out"}}),
                ("file_write", {"path": "out/a.py", "content": "x = 1\n"}),
            ]
        ),
        tools=[shell, file_write],
        callback_handler=None,
        hooks=[_UnwrapForTestHook(tools_by_name)],
        tool_executor=ChangesFirstToolExecutor(
            catalog.record_kind,
            pauses_task_of=catalog.pauses_task,
            is_barrier_of=catalog.is_step_barrier,
        ),
    )
    asyncio.run(agent_wrapped.invoke_async("go"))
    assert events == ["shell:mkdir -p out", "file_write:out/a.py"]


def test_file_reads_without_barriers_still_run_in_parallel() -> None:
    both_entered = asyncio.Event()
    entered = 0

    @tool
    async def file_read(path: str) -> str:
        """Simulated async file read that proves concurrent execution via rendezvous."""
        nonlocal entered
        entered += 1
        if entered == 2:
            both_entered.set()
        await asyncio.wait_for(both_entered.wait(), timeout=2.0)
        return f"read:{path}"

    catalog = builtin_tool_catalog()
    agent = Agent(
        model=ScriptedModel([("file_read", {"path": "a.txt"}), ("file_read", {"path": "b.txt"})]),
        tools=[file_read],
        callback_handler=None,
        tool_executor=ChangesFirstToolExecutor(
            catalog.record_kind,
            pauses_task_of=catalog.pauses_task,
            is_barrier_of=catalog.is_step_barrier,
        ),
    )
    asyncio.run(agent.invoke_async("go"))
    results = step_results(agent)
    assert [r["status"] for r in results] == ["success", "success"]
    assert both_entered.is_set()


def test_pausing_call_before_barrier_pauses_and_skips_barrier() -> None:
    events: list[str] = []

    @tool(context=True)
    def wait(minutes: int, tool_context: ToolContext) -> str:
        """Simulated pausing wait."""
        events.append(f"wait:{minutes}")
        tool_context.interrupt("wait-timer", reason={"minutes": minutes})
        return "waited"

    @tool
    def shell(command: str) -> str:
        """Simulated shell."""
        events.append(f"shell:{command}")
        return "ok"

    catalog = builtin_tool_catalog()
    agent = Agent(
        model=ScriptedModel([("wait", {"minutes": 1}), ("shell", {"command": "echo hi"})]),
        tools=[wait, shell],
        callback_handler=None,
        tool_executor=ChangesFirstToolExecutor(
            catalog.record_kind,
            pauses_task_of=catalog.pauses_task,
            is_barrier_of=catalog.is_step_barrier,
        ),
    )
    paused = asyncio.run(agent.invoke_async("go"))
    assert paused.stop_reason == "interrupt"
    assert events == ["wait:1"]
    pending = agent._interrupt_state.pending_tool_execution
    assert [r["toolUseId"] for r in pending.completed_tool_results] == ["call-1"]
    assert not_run(pending.completed_tool_results[0])

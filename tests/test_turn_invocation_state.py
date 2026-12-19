"""A turn calls Strands only with the keywords ``Agent.invoke_async`` declares.

Strands treats any other keyword as deprecated: it warns
("`**kwargs` parameter is deprecating, use `invocation_state` instead") and
hands tools and hooks ``{**kwargs, "invocation_state": <the turn's dict>}``,
with the turn's values one level down. Turns used to pass their callback
handler that way. Now the turn's handler is the Strands agent's own callback
handler for the length of each call, and each call gets its own copy of the
turn's ``invocation_state`` (``custom_agents.sdk.strands.turn_tool_stop``).

Real pieces: a Strands agent, the production turn executor
(``LLMTurnExecutor.process_llm_interaction``), the production entry point
``invoke_with_tool_stop`` and the real guardrails and context plugins. Only
the model is scripted; nothing calls a provider.

The retry tests pin where each plugin keeps ``request_state`` across a turn's
retries: Strands' state is fresh for every call, as it always was, and the
turn's own count of fresh reinvocations after a provider overflow survives
between them.
"""

from __future__ import annotations

import json
import logging
import warnings
from collections import deque
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from strands import Agent, tool
from strands.handlers.callback_handler import null_callback_handler
from strands.hooks import AfterModelCallEvent, BeforeInvocationEvent, BeforeToolCallEvent, HookProvider, HookRegistry
from strands.models.model import Model
from strands.types.tools import ToolContext

from custom_agents import turn_action_outbox_runtime
from custom_agents.sdk.strands.turn_tool_stop import invoke_with_tool_stop
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_tools.tool_stop import ToolStop
from ua_kernel.ports.tool_stop import TOOL_STOP_STATE_KEY
from tests.test_runtime_owner_boundaries import build_turn_owner

LOGGER = logging.getLogger("tests.turn_invocation_state")
KWARGS_DEPRECATION = "`**kwargs` parameter is deprecating"
TASK_ID = "turn-1"
DECISION = {"actions": [{"action_type": "task_response", "task": {"answer": "done"}}]}


class ScriptedTurnModel(Model):
    """Answers each model call with the next step: ``probe``, ``decision`` or ``text``.

    ``decision`` calls the turn-answer tool the runtime offers (specialists get
    ModelWorkerTurnDecision), through Strands' real structured-output tool.
    """

    def __init__(self, *steps: str) -> None:
        self.steps = deque(steps)
        self.calls = 0

    def update_config(self, **model_config: Any) -> None:
        pass

    def get_config(self) -> dict[str, Any]:
        return {"model_id": "scripted-turn"}

    async def structured_output(self, *args: Any, **kwargs: Any):
        raise AssertionError("The runtime uses the structured-output tool protocol")
        yield

    async def stream(self, messages, tool_specs=None, *args: Any, **kwargs: Any):
        self.calls += 1
        step = self.steps.popleft()
        yield {"messageStart": {"role": "assistant"}}
        if step == "text":
            yield {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "plain text"}}}
            yield {"contentBlockStop": {"contentBlockIndex": 0}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            return
        if step == "probe":
            name, tool_input = "probe", {}
        else:
            [name] = [spec["name"] for spec in tool_specs or () if spec["name"].endswith("TurnDecision")]
            tool_input = DECISION
        yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": uuid4().hex, "name": name}}}}
        yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(tool_input)}}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use"}}


class StateRecorder(HookProvider):
    """Keeps the invocation_state each hook event carries."""

    def __init__(self) -> None:
        self.states: list[tuple[str, dict[str, Any]]] = []

    def register_hooks(self, registry: HookRegistry, **_: Any) -> None:
        for event_type in (BeforeInvocationEvent, BeforeToolCallEvent, AfterModelCallEvent):
            registry.add_callback(event_type, self._record)

    def _record(self, event: Any) -> None:
        self.states.append((type(event).__name__, event.invocation_state))


def recording_probe(seen: list[dict[str, Any]]):
    @tool(context=True)
    def probe(tool_context: ToolContext) -> str:
        """Record the invocation_state this tool call sees."""

        seen.append(tool_context.invocation_state)
        return "probed"

    return probe


async def run_real_turn(*steps: str) -> SimpleNamespace:
    """One production turn around a real Strands agent and a scripted model."""

    tool_states: list[dict[str, Any]] = []
    recorder = StateRecorder()
    agent = Agent(
        model=ScriptedTurnModel(*steps),
        tools=[recording_probe(tool_states)],
        hooks=[recorder],
        callback_handler=None,
    )
    executor, _ = build_turn_owner(invoke=None, guidance=deque(["", ""]), committed=[], cleared=[], model=agent)
    stops: list[ToolStop] = []
    activity: list[dict[str, Any]] = []

    def set_active_execution_context(task_id: str) -> ToolStop:
        stops.append(ToolStop(agent_id="independent", task_id=task_id))
        return stops[-1]

    executor.effects = replace(
        executor.effects,
        set_active_execution_context=set_active_execution_context,
        resolved_max_tool_calls_per_task=lambda: 10,
        emit_activity_event=lambda **event: activity.append(event),
        turn_decision_from_structured_output=lambda output: (
            turn_action_outbox_runtime._turn_decision_from_structured_output(None, output)
        ),
    )
    task = Task(task_id=TASK_ID, task_type=MessageMetaType.REQUEST, problem_statement="probe and answer")
    response = await executor.process_llm_interaction(task, MessageHeader(), MessageMeta())
    return SimpleNamespace(
        response=response, agent=agent, stop=stops[0], activity=activity, tool_states=tool_states, hooks=recorder
    )


def kwargs_deprecations(caught: list[warnings.WarningMessage]) -> list[str]:
    return [str(item.message) for item in caught if KWARGS_DEPRECATION in str(item.message)]


def turn_handler() -> tuple[list[dict[str, Any]], Any]:
    events: list[dict[str, Any]] = []
    return events, lambda **event: events.append(event)


@pytest.mark.asyncio
async def test_each_call_gets_fresh_strands_state_and_the_turns_dict_stays_its_own() -> None:
    """A turn reuses its keywords for every call: retries, late guidance, a resume."""

    seen: list[dict[str, Any]] = []
    already_marked: list[bool] = []

    @tool(context=True)
    def mark(tool_context: ToolContext) -> str:
        """Leave a mark in Strands' request_state."""

        seen.append(tool_context.invocation_state)
        already_marked.append("marked" in tool_context.invocation_state["request_state"])
        tool_context.invocation_state["request_state"]["marked"] = True
        return "marked"

    class MarkThenText(ScriptedTurnModel):
        async def stream(self, messages, tool_specs=None, *args: Any, **kwargs: Any):
            if self.calls % 2 == 0:
                self.calls += 1
                yield {"messageStart": {"role": "assistant"}}
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": uuid4().hex, "name": "mark"}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "tool_use"}}
                return
            async for event in super().stream(messages, tool_specs, *args, **kwargs):
                yield event

    agent = Agent(model=MarkThenText("text", "text"), tools=[mark], callback_handler=None)
    invoke_kwargs = {"invocation_state": {"turn_value": "kept"}}
    turn_state = invoke_kwargs["invocation_state"]
    first_stop, second_stop = ToolStop(agent_id="a", task_id="t"), ToolStop(agent_id="a", task_id="t")
    events, handler = turn_handler()

    await invoke_with_tool_stop(
        agent, "go", tool_stop=first_stop, invoke_kwargs=invoke_kwargs, callback_handler=handler, logger=LOGGER
    )
    await invoke_with_tool_stop(
        agent, "again", tool_stop=second_stop, invoke_kwargs=invoke_kwargs, callback_handler=handler, logger=LOGGER
    )

    first, second = seen
    assert already_marked == [False, False]
    assert first is not second and first["request_state"] is not second["request_state"]
    assert first[TOOL_STOP_STATE_KEY] is first_stop and second[TOOL_STOP_STATE_KEY] is second_stop
    assert first["turn_value"] == second["turn_value"] == "kept"
    # Strands' bookkeeping (request_state, agent, cycle ids) never reaches the turn's dict.
    assert turn_state == {"turn_value": "kept"} and invoke_kwargs == {"invocation_state": turn_state}
    assert [event for event in events if "result" in event] and agent.callback_handler is null_callback_handler


@pytest.mark.asyncio
async def test_a_turns_reinvocations_after_provider_overflow_share_one_budget() -> None:
    """The turn keeps its count of fresh reinvocations outside invocation_state.

    ``max_provider_retry_attempts`` allows two reinvocations, but
    ``max_total_recovery_attempts`` (1) allows only one: the count must survive
    from one call to the next. Each call still starts Strands with a fresh
    request_state, so reductions inside a call count separately, as before.
    """

    error = RuntimeError("maximum context length exceeded")
    states: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []

    async def invoke(prompt: Any, **kwargs: Any) -> Any:
        states.append(dict(kwargs["invocation_state"]))
        raise error

    executor, _ = build_turn_owner(
        invoke=invoke,
        guidance=deque([""]),
        committed=[],
        cleared=[],
        task_operations={
            "append_history_entry": lambda task_id, text, **entry: history.append(entry["details"]),
            "get_task_info": lambda task_id: None,
        },
        settings_overrides={
            "context_engine": {
                "strands_state_snapshots": {"enabled": False},
                "hard_limit_behavior": "recover_then_error",
                "overflow_recovery": {"enabled": True, "max_provider_retry_attempts": 2},
            },
            "inner_loop_context": {"reactive_overflow": {"max_total_recovery_attempts": 1}},
        },
    )
    task = Task(task_id=TASK_ID, task_type=MessageMetaType.REQUEST, problem_statement="too large")

    with pytest.raises(RuntimeError) as raised:
        await executor.process_llm_interaction(task, MessageHeader(), MessageMeta())

    assert raised.value is error
    assert len(states) == 2
    assert [item["reason"] for item in history] == [
        "provider_context_overflow_retry",
        "provider_context_overflow_retry_suppressed",
    ]
    assert history[-1]["suppression_reason"] == "total_recovery_budget_exhausted"
    assert all("request_state" not in state for state in states)

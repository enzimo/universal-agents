"""Mid-turn user guidance cancels the next tool call and reaches resumed durable-wait turns (C25, A3).

Real pieces: Strands agents on the locked SDK version with the production
executor (``ChangesFirstToolExecutor``), ``DurableWaitStopHook``, the real
``RuntimeSteeringPlugin``, a real ``TaskManager``, real guidance acceptance
(``handle_task_steering_message``), and real ``LLMTurnExecutor`` turns. Only
the model is scripted.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel
from strands import Agent, tool
from strands.models.model import Model

from custom_agents import durable_wait_runtime, paused_wait_resume
from custom_agents.sdk.strands.changes_first import ChangesFirstToolExecutor, DurableWaitStopHook
from custom_agents.sdk.strands.turn_tool_stop import invoke_with_tool_stop
from custom_agents.structured_llm_messages import (
    StructuredAgentTurnDecision,
    StructuredTaskPayload,
    TaskResponseAction,
)
from custom_agents.task_manager import TaskManager
from custom_agents.task_steering_runtime import (
    RuntimeSteeringPlugin,
    handle_task_steering_message,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskSteering
from custom_messages.enums import MessageMetaType, ProgressState, TaskSteeringType
from custom_tools.runtime_context import request_durable_wait, task_work
from custom_tools.tool_stop import ToolStop
from tests.llm_turn_fixtures import turn_executor_for
from tests.task_work_support import strands_parts

LOGGER = logging.getLogger(__name__)
TASK = "task_guidance_durable_wait"
GUIDANCE = "Stop: do not apply the change; cancel it instead."
CANCELLED_PREFIX = "Tool call cancelled because new requester steering arrived"
CALLS: list[str] = []


@pytest.fixture(autouse=True)
def _clear_calls() -> None:
    CALLS.clear()


@tool
def report(label: str) -> str:
    """Report progress."""
    CALLS.append(f"report:{label}")
    return f"reported {label}"


@tool
def staged_apply_change(change_id: str, action: str = "apply") -> str:
    """Simulates apply_change: requests approval wait on 'wait', applies on 'apply'."""
    CALLS.append(f"apply_change:{change_id}:{action}")
    if action == "wait":
        request_durable_wait(
            kind="access_request",
            wait_id=f"req-{change_id}",
            reason={
                "kind": "access_request",
                "access_request_id": f"req-{change_id}",
                "summary": f"Waiting for approval on {change_id}.",
            },
            tool_name="apply_change",
        )
        return json.dumps({"status": "waiting", "request_id": f"req-{change_id}"})
    return json.dumps({"status": "applied", "change_id": change_id})


class TurnDecision(BaseModel):
    done: bool


Step = list[tuple[str, dict[str, Any]]] | str


class StepsModel(Model):
    """Scripted Strands model that records every message history it reads."""

    def __init__(self, steps: list[Step]) -> None:
        self.steps = steps
        self.inputs: list[str] = []

    def update_config(self, **config: Any) -> None:
        pass

    def get_config(self) -> dict[str, Any]:
        return {"model_id": "scripted"}

    async def structured_output(self, *args: Any, **kwargs: Any):
        raise AssertionError("No structured output call expected")
        yield

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.inputs.append(json.dumps(messages, default=str))
        step_index = len(self.inputs)
        assert step_index <= len(self.steps), f"model called {step_index} times, only {len(self.steps)} scripted"
        step = self.steps[step_index - 1]
        yield {"messageStart": {"role": "assistant"}}
        if isinstance(step, str):
            yield {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": step}}}
            yield {"contentBlockStop": {"contentBlockIndex": 0}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            return
        for idx, (name, args) in enumerate(step):
            yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": f"step{step_index}-call{idx}", "name": name}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(args)}}}}
            yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use"}}


def _runtime_host(tmp_path: Path, *, mid_turn_steering: dict[str, Any] | None = None) -> tuple[TaskManager, SimpleNamespace]:
    manager = TaskManager(db_path=str(tmp_path / "tasks.db"))
    manager.set_owner_identity("lead", "Lead", "team-1", "TeamArchitect")
    task = Task(task_id=TASK, task_type=MessageMetaType.REQUEST, problem_statement="Apply the requested change.")
    assert manager.add_task(task, MessageHeader(from_agent_id="gateway"), MessageMeta(conversation_id="conv-1"), owner_person_id="user-1")
    assert manager.get_next_task_to_process() == TASK
    manager.update_main_task_state(TASK, ProgressState.IN_PROGRESS, datetime.now(timezone.utc).isoformat())
    host = SimpleNamespace(
        id="lead",
        name="Lead",
        named_agent_type="TeamArchitect",
        team_id="team-1",
        task_manager=manager,
        mid_turn_steering={"enabled": True, **(mid_turn_steering or {})},
        _pending_proactive_task_steering={},
        _processed_task_steering_ids=set(),
        _consumed_task_steering_ids={},
        _agent_id_by_name={},
        named_agent_type_queue_map={},
        team_comms=SimpleNamespace(send_message=AsyncMock()),
        _send_operational_message=AsyncMock(),
        _logger=LOGGER,
    )
    return manager, host


async def _send_guidance(host: SimpleNamespace, text: str, *, key: str = "steer-1") -> None:
    await handle_task_steering_message(
        host,
        TaskSteering(
            steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
            target_task_id=TASK,
            guidance_text=text,
            idempotency_key=key,
        ),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(conversation_id="conv-1"),
    )


def _strands_agent(host: SimpleNamespace, model: StepsModel) -> Agent:
    return Agent(
        model=model,
        tools=[report, staged_apply_change],
        callback_handler=None,
        hooks=[RuntimeSteeringPlugin(host), DurableWaitStopHook()],
        tool_executor=ChangesFirstToolExecutor(
            lambda _name, _args: None,
            pauses_turn_of=lambda name, args: name == "staged_apply_change" and args.get("action") == "wait",
        ),
    )


@pytest.mark.asyncio
async def test_pending_guidance_cancels_next_tool_call_and_delivers_text_to_model(tmp_path: Path) -> None:
    """C25: RuntimeSteeringPlugin.before_tool_call cancels the next tool call and hands waiting guidance to the model."""

    _manager, host = _runtime_host(tmp_path)
    await _send_guidance(host, GUIDANCE)
    model = StepsModel([[("report", {"label": "before-guidance"})], "Understood, cancelled."])
    sdk_agent = _strands_agent(host, model)

    with task_work(TASK):
        result = await invoke_with_tool_stop(
            sdk_agent,
            "Continue the task.",
            tool_stop=ToolStop(agent_id="lead", task_id=TASK),
            invoke_kwargs={},
            callback_handler=lambda **_: None,
            logger=LOGGER,
        )

    assert CALLS == [], "tool call must be cancelled before executing"
    assert len(model.inputs) == 2
    assert CANCELLED_PREFIX in model.inputs[1]
    assert GUIDANCE in model.inputs[1]
    assert "Understood, cancelled." in str(result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "steering_cfg",
    [
        {"enabled": False},
        {"enabled": True, "apply_proactive_guidance_before_tools": False},
    ],
    ids=["steering_disabled", "before_tools_disabled"],
)
async def test_guidance_hook_respects_steering_disabled_and_before_tools_flag(
    tmp_path: Path, steering_cfg: dict[str, Any]
) -> None:
    """C25: with steering off or apply_proactive_guidance_before_tools=False, tool calls run uncancelled."""

    _manager, host = _runtime_host(tmp_path, mid_turn_steering=steering_cfg)
    # Seed pending guidance directly so steering_disabled also tests the hook guard.
    host._pending_proactive_task_steering[TASK] = [
        TaskSteering(
            steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
            target_task_id=TASK,
            guidance_text=GUIDANCE,
            idempotency_key="steer-flag",
        )
    ]
    model = StepsModel([[("report", {"label": "runs-normally"})], "Done."])
    sdk_agent = _strands_agent(host, model)

    with task_work(TASK):
        await invoke_with_tool_stop(
            sdk_agent,
            "Continue the task.",
            tool_stop=ToolStop(agent_id="lead", task_id=TASK),
            invoke_kwargs={},
            callback_handler=lambda **_: None,
            logger=LOGGER,
        )

    assert CALLS == ["report:runs-normally"]
    assert CANCELLED_PREFIX not in model.inputs[1]


@pytest.mark.asyncio
async def test_a3_guidance_arriving_during_durable_wait_is_read_before_resumed_apply_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A3: mid-turn user guidance arriving while a task waits for approval is delivered to the resumed
    fresh turn before any resumed apply_change or other tool call executes."""

    manager, host = _runtime_host(tmp_path)
    wakes: list[Any] = []
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", wakes.append)

    # Turn 1: model calls staged_apply_change(action='wait') -> durable wait pauses the turn.
    turn1_model = StepsModel([[("staged_apply_change", {"change_id": "chg-1", "action": "wait"})]])
    sdk_turn1 = _strands_agent(host, turn1_model)
    host._strands_parts = strands_parts(sdk_turn1)
    host._strands_agent = sdk_turn1

    info = manager.get_task_info(TASK)
    with task_work(TASK):
        await invoke_with_tool_stop(
            sdk_turn1,
            "Stage and apply chg-1.",
            tool_stop=ToolStop(agent_id="lead", task_id=TASK),
            invoke_kwargs={},
            callback_handler=lambda **_: None,
            logger=LOGGER,
        )
        from custom_tools.runtime_context import pending_durable_wait

        wait_req = pending_durable_wait()
    assert wait_req is not None
    await durable_wait_runtime.pause_for_durable_wait(
        host, wait_request=wait_req, task=info.task, msg_meta=info.meta
    )
    assert manager.get_task_info(TASK).state == ProgressState.WAITING

    # While waiting for approval, the user sends mid-turn guidance to cancel instead of applying.
    await _send_guidance(host, GUIDANCE, key="steer-during-wait")

    # Approval arrives -> task resumes onto a fresh turn via resume_from_note.
    assert await paused_wait_resume.resume_from_note(
        host,
        task_id=TASK,
        kind="access_request",
        wait_id="req-chg-1",
        note="Access request req-chg-1 for chg-1 was approved. Continue the task.",
        history="Access request req-chg-1 approved.",
        history_details={"event": "access_request_resolved", "request_id": "req-chg-1"},
    )
    assert manager.get_task_info(TASK).state == ProgressState.ACCEPTED
    assert wakes == [host]

    # Turn 2 runs through real LLMTurnExecutor: prompt must carry BOTH the approval note AND
    # the waiting guidance BEFORE any model step or apply_change call can run.
    prompts_seen: list[str] = []
    decision = StructuredAgentTurnDecision(
        actions=[
            TaskResponseAction(
                task=StructuredTaskPayload(
                    task_type=MessageMetaType.RESPONSE,
                    answer="Skipped apply_change per user guidance.",
                )
            )
        ]
    )

    async def invoke_turn2(prompt_input: Any, **_kwargs: Any) -> Any:
        text = prompt_input if isinstance(prompt_input, str) else json.dumps(prompt_input, default=str)
        prompts_seen.append(text)
        # Model reads the guidance in its prompt and chooses NOT to call apply_change.
        return SimpleNamespace(stop_reason="end_turn", structured_output=decision)

    from custom_agents.context_engine.base import AssembledContext

    turn2_sdk = SimpleNamespace(invoke_async=invoke_turn2, messages=[], callback_handler=None)
    host._strands_parts = strands_parts(turn2_sdk)
    host._strands_agent = turn2_sdk
    host._context_engine = SimpleNamespace(
        assemble=lambda request: AssembledContext(
            sections=[],
            prompt=request.incoming_message_json,
            char_count=len(request.incoming_message_json),
            estimated_tokens=max(1, len(request.incoming_message_json) // 4),
            source_lengths=[],
        ),
        estimate_tokens=lambda text: max(1, len(text) // 4),
        post_invocation=lambda **_kwargs: None,
    )
    host._context_debug_dump_plugin = None
    host._history_task_id_for_content = lambda content: content.task_id
    host._set_active_execution_context = lambda task_id: ToolStop(agent_id="lead", task_id=task_id)
    host._clear_active_execution_context = lambda: None
    host._reset_llm_conversation = lambda: None
    host._refresh_skills_plugins = lambda: None
    host._resolved_max_tool_calls_per_task = lambda: None
    host._raise_if_stop_requested = lambda _task_id: None
    host._record_tool_result_budget_events = lambda **kwargs: None
    host._record_model_invocation_success = lambda **kwargs: None
    host._turn_decision_from_structured_output = lambda output: output
    host._execute_turn_decision_outbox = AsyncMock(
        return_value=Task(task_id=TASK, task_type=MessageMetaType.RESPONSE, answer="Skipped apply_change per user guidance.")
    )
    host._emit_activity_event = lambda **kwargs: None
    host._refresh_runtime_llm_selection = lambda: None
    host.model_provider = "openai"
    host.model_id = "scripted"
    host.otel_enabled = False
    host.otel_enable_traces = False
    host.reasoning_effort = None
    host.reasoning_summary = None
    host.litellm_api_mode = None
    host.max_waits_per_task = None
    host.turn_executor = None

    # Fresh turn clears in-process consumed ids just like UniversalAgent.process_llm_interaction.
    host._consumed_task_steering_ids.pop(TASK, None)
    executor = turn_executor_for(host)
    info = manager.get_task_info(TASK)
    with task_work(TASK):
        result = await executor.process_llm_interaction(info.task, info.header, info.meta)

    assert isinstance(result, Task) and result.answer == "Skipped apply_change per user guidance."
    assert len(prompts_seen) == 1
    assert "Access request req-chg-1 for chg-1 was approved" in prompts_seen[0]
    assert GUIDANCE in prompts_seen[0]
    # apply_change was only called with action='wait' in Turn 1, NEVER applied in Turn 2.
    assert CALLS == ["apply_change:chg-1:wait"]


@pytest.mark.asyncio
async def test_a3_late_guidance_arriving_during_resumed_turn_cancels_apply_change_before_it_runs(
    tmp_path: Path,
) -> None:
    """A3: if guidance arrives after Turn 2 started but before apply_change runs, RuntimeSteeringPlugin cancels apply_change."""

    _manager, host = _runtime_host(tmp_path)

    class ArrivesBeforeApplyModel(StepsModel):
        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            if len(self.inputs) == 0:
                await _send_guidance(host, GUIDANCE, key="steer-late")
            async for chunk in super().stream(messages, tool_specs=tool_specs, system_prompt=system_prompt, **kwargs):
                yield chunk

    model = ArrivesBeforeApplyModel([[("staged_apply_change", {"change_id": "chg-2", "action": "apply"})], "Cancelled chg-2."])
    sdk_agent = _strands_agent(host, model)

    with task_work(TASK):
        result = await invoke_with_tool_stop(
            sdk_agent,
            "Approval granted; apply chg-2.",
            tool_stop=ToolStop(agent_id="lead", task_id=TASK),
            invoke_kwargs={},
            callback_handler=lambda **_: None,
            logger=LOGGER,
        )

    assert CALLS == [], "late guidance must cancel apply_change before execution"
    assert CANCELLED_PREFIX in model.inputs[1]
    assert GUIDANCE in model.inputs[1]
    assert "Cancelled chg-2." in str(result)


@pytest.mark.asyncio
async def test_guidance_read_before_durable_wait_stays_visible_on_resumed_turn_until_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C25: guidance read by Turn 1 before pausing on a durable wait stays available to the fresh resumed
    Turn 2 (since no durable decision batch was recorded yet) until Turn 2 records its decision."""

    manager, host = _runtime_host(tmp_path)
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", lambda _agent: None)
    await _send_guidance(host, "Use the concise summary format.", key="steer-before-wait")

    # Turn 1 reads the guidance and then pauses on a durable wait without recording a decision batch.
    from custom_agents.task_steering_runtime import consume_pending_proactive_guidance_message

    read_turn1 = await consume_pending_proactive_guidance_message(host, TASK)
    assert "Use the concise summary format." in read_turn1

    info = manager.get_task_info(TASK)
    from custom_tools.runtime_context import DurableWaitRequest

    await durable_wait_runtime.pause_for_durable_wait(
        host,
        wait_request=DurableWaitRequest(
            kind="access_request",
            wait_id="req-keep-guide",
            reason={"kind": "access_request", "access_request_id": "req-keep-guide"},
            tool_name="request_access",
        ),
        task=info.task,
        msg_meta=info.meta,
    )
    assert await paused_wait_resume.resume_from_note(
        host,
        task_id=TASK,
        kind="access_request",
        wait_id="req-keep-guide",
        note="Access granted.",
        history="Access granted.",
        history_details={"event": "access_request_resolved", "request_id": "req-keep-guide"},
    )

    # Fresh Turn 2 clears in-process consumed ids -> still receives the guidance because Turn 1 had no decision batch.
    host._consumed_task_steering_ids.pop(TASK, None)
    read_turn2 = await consume_pending_proactive_guidance_message(host, TASK)
    assert "Use the concise summary format." in read_turn2

    # Once Turn 2 records a durable decision batch, the guidance is retired.
    batch = manager.create_turn_action_batch(TASK, [{"action_type": "task_response"}])
    manager.append_history_entry(
        TASK,
        "Turn action batch prepared.",
        details={"event": "turn_action_batch_prepared", "batch_id": batch.batch_id},
    )
    host._consumed_task_steering_ids.pop(TASK, None)
    assert await consume_pending_proactive_guidance_message(host, TASK) == ""

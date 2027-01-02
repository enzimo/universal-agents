"""Tests for delegated worker tool-limit handover (A5)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
import logging
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from strands import Agent, tool
from strands.handlers.callback_handler import CompositeCallbackHandler
from strands.models.model import Model as StrandsModel
from strands.types.tools import ToolContext

from access_catalog.tool_call_limits import ToolCallLimitCallbackHandler, ToolCallLimitExceeded
from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.protocol1_delegation import decode_task_result_body_to_envelope
from custom_agents.protocol1_work import _NOTE_TEXT_MAX, build_task_result_body
from custom_agents.runtime_guardrails import RuntimeGuardrailsPlugin
from custom_agents.strands_agent import UniversalAgent
from custom_agents.structured_llm_messages import StructuredAgentTurnDecision
from custom_agents.task_manager import TaskManager
from custom_agents.task_message_runtime import _handle_task_response
from custom_agents.task_steering_runtime import (
    StrandsInterruptedTurnSession,
    _run_resumed_turn,
)
from custom_agents.turn_failure_runtime import task_runtime_error_message
from custom_agents.turn_work_notes import ENDED_BY_TOOL_LIMIT, note_details, turn_work_notes
from custom_agents.worker_limit_handover import (
    WORKER_HANDOVER_COLLECTOR_KEY,
    WORKER_PAUSED_DETAIL_MAX_CHARS,
    WorkerHandoverCollector,
    build_paused_subtask_answer,
    extract_structured_handover,
    is_structured_handover,
    resolve_worker_limit_handover,
)
from custom_agents.worker_steering_hold import get_worker_hold_registry
from storage.task_runtime_state import TurnStartNotes
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskSteering
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    RecoverablePauseTrigger,
    TaskSteeringType,
)
from custom_messages.wire.models import TaskResultBody
from custom_tools.tool_stop import ToolStop
from tests.task_work_support import strands_parts
from tests.test_task_wait_limit import _executor, _manager
from ua_kernel.knowledge.sensitive_content import SensitiveContentRules


@tool(context=True)
def pause_then_work(tool_context: ToolContext) -> str:
    """Pause for approval on first call, then return a result."""

    tool_context.interrupt("approval-pause", reason={"access_request_id": "req-1"})
    return "approved-work-done"


@tool
def probe_step(step: int) -> str:
    """Run one read-only inspection step."""

    return f"step-{step}-ok"


class _BaseScriptedModel(StrandsModel):
    def update_config(self, **model_config) -> None:
        return None

    def get_config(self) -> dict:
        return {}

    async def structured_output(self, *args, **kwargs):
        raise NotImplementedError


class _NinetyPercentWorkerModel(_BaseScriptedModel):
    """Calls probe_step until limit; obeys the 90% instruction in the same message as call 10."""

    def __init__(self, *, max_calls: int = 10, post_warning_texts: list[str] | None = None) -> None:
        self.max_calls = max_calls
        self.calls = 0
        self.saw_handover_instruction_at_step: int | None = None
        self.saw_forced_structured_output = False
        self.post_warning_texts = list(post_warning_texts or [])
        self._post_warning_idx = 0

    @staticmethod
    def _latest_tool_result_text(messages) -> str:
        for msg in reversed(messages or []):
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            for block in msg.get("content") or []:
                tr = block.get("toolResult") if isinstance(block, dict) else None
                if not isinstance(tr, dict):
                    continue
                return "\n".join(
                    str(item.get("text") or "")
                    for item in (tr.get("content") or [])
                    if isinstance(item, dict) and item.get("text")
                )
        return ""

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.calls += 1
        tool_choice = kwargs.get("tool_choice")
        if isinstance(tool_choice, dict) and "tool" in tool_choice:
            self.saw_forced_structured_output = True
        latest_result = self._latest_tool_result_text(messages)
        if "in the same message as your next tool call" in latest_result and self.saw_handover_instruction_at_step is None:
            self.saw_handover_instruction_at_step = self.calls - 1

        yield {"messageStart": {"role": "assistant"}}
        if self.saw_handover_instruction_at_step is not None and self._post_warning_idx < len(self.post_warning_texts):
            text = self.post_warning_texts[self._post_warning_idx]
            self._post_warning_idx += 1
            if text:
                yield {"contentBlockStart": {"start": {}}}
                # Stream in two chunks to exercise incremental stream assembly.
                mid = max(1, len(text) // 2)
                yield {"contentBlockDelta": {"delta": {"text": text[:mid]}}}
                yield {"contentBlockDelta": {"delta": {"text": text[mid:]}}}
                yield {"contentBlockStop": {}}
        yield {
            "contentBlockStart": {
                "start": {"toolUse": {"toolUseId": f"tu_{self.calls}", "name": "probe_step"}}
            }
        }
        yield {"contentBlockDelta": {"delta": {"toolUse": {"input": f'{{"step": {self.calls}}}'}}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use"}}


class _InterruptThenExceedLimitModel(_BaseScriptedModel):
    """Calls pause_then_work (1), then after resume calls probe_step twice (2, 3 > limit 2)."""

    def __init__(self, *, write_handover_on_trip: bool = True) -> None:
        self.calls = 0
        self.write_handover_on_trip = write_handover_on_trip
        self.saw_handover_instruction = False

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.calls += 1
        for msg in reversed(messages or []):
            if isinstance(msg, dict) and msg.get("role") == "user":
                serialized = json.dumps(msg, default=str)
                if "in the same message as your next tool call" in serialized:
                    self.saw_handover_instruction = True
                break
        yield {"messageStart": {"role": "assistant"}}
        if self.calls == 1:
            yield {
                "contentBlockStart": {
                    "start": {"toolUse": {"toolUseId": "tu_pause", "name": "pause_then_work"}}
                }
            }
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            return
        step = self.calls - 1
        if self.write_handover_on_trip and self.calls == 3:
            yield {"contentBlockStart": {"start": {}}}
            yield {
                "contentBlockDelta": {
                    "delta": {
                        "text": (
                            "Found: approval succeeded and service A fails on retry.\n"
                            "Done: checked deployment config and logs.\n"
                            "Left: inspect dead-letter queue."
                        )
                    }
                }
            }
            yield {"contentBlockStop": {}}
        yield {
            "contentBlockStart": {
                "start": {"toolUse": {"toolUseId": f"tu_probe_{step}", "name": "probe_step"}}
            }
        }
        yield {"contentBlockDelta": {"delta": {"toolUse": {"input": f'{{"step": {step}}}'}}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use"}}


def _make_worker_executor(tmp_path, *, policy_mode: str = "user_guided", trigger_enabled: bool = True, max_pauses: int = 3):
    manager = _manager(tmp_path)
    worker_task = Task(
        task_id="child_worker_1",
        parent_task_id="lead_root_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Investigate flaky deployment.",
    )
    manager.add_task(
        worker_task,
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1"),
        MessageMeta(conversation_id="conv_1"),
        owner_person_id=None,
    )
    info = manager.get_task_info("child_worker_1")
    assert info is not None

    paused_calls: list[dict] = []

    async def fake_send_paused_subtask_response(**kwargs):
        paused_calls.append(kwargs)
        return Task(
            task_id=kwargs["task_request"].task_id,
            parent_task_id=kwargs["task_request"].parent_task_id,
            task_type=MessageMetaType.RESPONSE,
            task_state=[(ProgressState.PAUSED, "2027-01-01T00:00:00Z")],
            answer=build_paused_subtask_answer(
                kwargs["error_message"],
                handover=kwargs.get("handover"),
            ),
        )

    executor = _executor(manager, 5)
    executor.read_settings = lambda: SimpleNamespace(
        id="worker_1",
        name="worker",
        named_agent_type="DevWorker",
        max_waits_per_task=5,
        debug={},
    )
    executor.tasks = replace(
        executor.tasks,
        record_turn_work=manager.record_turn_work,
        get_task_info=manager.get_task_info,
        count_recoverable_pauses=manager.count_recoverable_pauses,
    )
    executor.effects = replace(
        executor.effects,
        transform_result=lambda _content, result: result,
        record_tool_call_limit_exceeded=AsyncMock(),
        runtime_budget_policy_mode=lambda: policy_mode,
        runtime_budget_trigger_enabled=lambda _trigger: trigger_enabled,
        max_user_guided_pauses_per_task=lambda: max_pauses,
        friendly_budget_reason=lambda **kwargs: "tool call budget reached",
        send_paused_subtask_response=fake_send_paused_subtask_response,
        wait_for_steering_hold_before_commit=AsyncMock(return_value="clear"),
        consume_pending_proactive_guidance_message=AsyncMock(return_value=""),
    )
    return manager, info, executor, paused_calls


def test_is_structured_handover_requires_found_plus_done_or_left() -> None:
    assert is_structured_handover("Found: 3 broken tests.\nDone: checked parser.\nLeft: check retry.")
    assert is_structured_handover("**Found:** timeout in auth.\n**Left:** verify fallback.")
    assert is_structured_handover("- found: db lock\n- done: read migration")
    assert is_structured_handover("### Found\ncache miss\n### Done\nchecked redis")
    assert is_structured_handover("Found: stale cache. Done: verified headers. Left: purge CDN.")

    assert not is_structured_handover("Let me check one more file.")
    assert not is_structured_handover("I found the bug and I am almost done.")
    assert not is_structured_handover("Not found: retrying another path. Nothing left: stopping.")
    assert not is_structured_handover("Found: only one label without done or left.")


@pytest.mark.asyncio
async def test_real_agent_90_percent_warning_keeps_working_with_structured_output_and_delivers_handover(
    tmp_path,
) -> None:
    """C01 + A5: 90% warning asks for handover alongside next tool call; worker keeps working and pauses with handover."""

    manager, info, executor, paused_calls = _make_worker_executor(tmp_path)
    handover_text = (
        "Found: worker queue stalls when lock TTL expires.\n"
        "Done: inspected lock.py and ran 9 probes.\n"
        "Left: check renewal timer."
    )
    model = _NinetyPercentWorkerModel(
        max_calls=10,
        # Call 10 carries the structured handover; call 11 carries only narration and trips the limit.
        post_warning_texts=[handover_text, "Let me check one last file before stopping."],
    )
    guardrails = RuntimeGuardrailsPlugin(max_tool_calls=10)
    sdk = Agent(
        model=model,
        tools=[probe_step],
        hooks=[guardrails],
        callback_handler=None,
    )
    limit_handler = ToolCallLimitCallbackHandler(
        max_tool_calls=10,
        raise_on_exceeded=False,
        cancel_callback=sdk.cancel,
    )
    collector = WorkerHandoverCollector(tool_call_limit_handler=limit_handler)
    sdk.callback_handler = CompositeCallbackHandler(collector, limit_handler)

    invocation_state = {
        RuntimeGuardrailsPlugin._TURN_DECISION_CONTEXT_KEY: {
            "agent_id": "worker_1",
            "task_id": info.task.task_id,
            "is_delegated_worker": True,
        },
        WORKER_HANDOVER_COLLECTOR_KEY: collector,
    }
    await sdk.invoke_async(
        "Investigate the flaky deployment.",
        structured_output_model=StructuredAgentTurnDecision,
        invocation_state=invocation_state,
    )

    # C01: Warning arrived at call 9 (90%), worker kept executing call 10 without forcing structured output.
    assert model.saw_handover_instruction_at_step == 9
    assert model.saw_forced_structured_output is False
    assert model.calls == 11
    assert limit_handler.limit_error is not None
    assert collector.handover_requested is True

    paused = await executor.handle_tool_call_limit_exceeded(
        msg_content=info.task,
        msg_header=info.header,
        msg_meta=info.meta,
        active_task_id=info.task.task_id,
        limit_error=limit_handler.limit_error,
        strands_agent=sdk,
        decision_tool_name="StructuredAgentTurnDecision",
        handover_collector=collector,
    )

    assert len(paused_calls) == 1
    assert isinstance(paused, Task)
    assert paused.task_state[-1][0] == ProgressState.PAUSED
    # C04: The earlier labeled handover survived later unlabeled narration on call 11.
    assert "Found: worker queue stalls when lock TTL expires." in paused.answer
    assert "Done: inspected lock.py and ran 9 probes." in paused.answer
    assert "Left: check renewal timer." in paused.answer
    assert "Let me check one last file" not in paused.answer
    assert len(paused.answer) <= WORKER_PAUSED_DETAIL_MAX_CHARS


@pytest.mark.asyncio
async def test_real_agent_non_delegated_task_gets_no_worker_handover_prompt() -> None:
    """Top-level (non-delegated) agents do not receive the delegated-worker handover prompt at 90%."""

    model = _NinetyPercentWorkerModel(max_calls=10)
    guardrails = RuntimeGuardrailsPlugin(max_tool_calls=10)
    sdk = Agent(model=model, tools=[probe_step], hooks=[guardrails], callback_handler=None)
    limit_handler = ToolCallLimitCallbackHandler(
        max_tool_calls=10,
        raise_on_exceeded=False,
        cancel_callback=sdk.cancel,
    )
    sdk.callback_handler = limit_handler

    await sdk.invoke_async(
        "Top-level task.",
        invocation_state={
            RuntimeGuardrailsPlugin._TURN_DECISION_CONTEXT_KEY: {
                "agent_id": "lead_1",
                "task_id": "root_1",
                "is_delegated_worker": False,
            }
        },
    )

    assert limit_handler.limit_error is not None
    assert model.saw_handover_instruction_at_step is None


@pytest.mark.asyncio
async def test_streamed_handover_in_same_message_that_trips_limit_is_captured(tmp_path) -> None:
    """C04: A labeled handover streamed in the exact message whose tool call trips the limit is captured."""

    manager, info, executor, _ = _make_worker_executor(tmp_path)
    # Budget=5 -> call 5 hits 100% (>=90% warning); call 6 streams handover and trips the limit before message commits.
    handover_on_trip = (
        "Found: race in cache invalidation.\n"
        "Done: reproduced in staging logs.\n"
        "Left: patch lock acquisition."
    )
    model = _NinetyPercentWorkerModel(max_calls=5, post_warning_texts=[handover_on_trip])
    guardrails = RuntimeGuardrailsPlugin(max_tool_calls=5)
    sdk = Agent(model=model, tools=[probe_step], hooks=[guardrails], callback_handler=None)
    limit_handler = ToolCallLimitCallbackHandler(
        max_tool_calls=5,
        raise_on_exceeded=False,
        cancel_callback=sdk.cancel,
    )
    collector = WorkerHandoverCollector(tool_call_limit_handler=limit_handler)
    sdk.callback_handler = CompositeCallbackHandler(collector, limit_handler)

    await sdk.invoke_async(
        "Investigate race condition.",
        invocation_state={
            RuntimeGuardrailsPlugin._TURN_DECISION_CONTEXT_KEY: {
                "agent_id": "worker_1",
                "task_id": info.task.task_id,
                "is_delegated_worker": True,
            },
            WORKER_HANDOVER_COLLECTOR_KEY: collector,
        },
    )

    assert limit_handler.limit_error is not None
    paused = await executor.handle_tool_call_limit_exceeded(
        msg_content=info.task,
        msg_header=info.header,
        msg_meta=info.meta,
        active_task_id=info.task.task_id,
        limit_error=limit_handler.limit_error,
        strands_agent=sdk,
        handover_collector=collector,
    )

    assert "Found: race in cache invalidation." in paused.answer
    assert "Left: patch lock acquisition." in paused.answer
    assert len(paused.answer) <= WORKER_PAUSED_DETAIL_MAX_CHARS


@pytest.mark.asyncio
async def test_narration_only_falls_back_to_redacted_saved_work_notes(tmp_path) -> None:
    """C04 + A5: Unlabeled post-warning narration falls back to saved work notes (with stray text only if room remains)."""

    manager, info, executor, _ = _make_worker_executor(tmp_path)
    model = _NinetyPercentWorkerModel(
        max_calls=5,
        post_warning_texts=["Let me check one more file."],
    )
    guardrails = RuntimeGuardrailsPlugin(max_tool_calls=5)
    sdk = Agent(model=model, tools=[probe_step], hooks=[guardrails], callback_handler=None)
    limit_handler = ToolCallLimitCallbackHandler(
        max_tool_calls=5,
        raise_on_exceeded=False,
        cancel_callback=sdk.cancel,
    )
    collector = WorkerHandoverCollector(tool_call_limit_handler=limit_handler)
    sdk.callback_handler = CompositeCallbackHandler(collector, limit_handler)

    await sdk.invoke_async(
        "Investigate deployment.",
        invocation_state={
            RuntimeGuardrailsPlugin._TURN_DECISION_CONTEXT_KEY: {
                "agent_id": "worker_1",
                "task_id": info.task.task_id,
                "is_delegated_worker": True,
            },
            WORKER_HANDOVER_COLLECTOR_KEY: collector,
        },
    )

    assert limit_handler.limit_error is not None
    paused = await executor.handle_tool_call_limit_exceeded(
        msg_content=info.task,
        msg_header=info.header,
        msg_meta=info.meta,
        active_task_id=info.task.task_id,
        limit_error=limit_handler.limit_error,
        strands_agent=sdk,
        handover_collector=collector,
    )

    # Saved work notes were persisted for the turn and used as fallback.
    saved_notes = turn_work_notes(manager.get_task(info.task.task_id))
    assert len(saved_notes) == 1
    assert saved_notes[0].details["ended_by"] == ENDED_BY_TOOL_LIMIT
    assert "No handover written by worker. Saved work notes:" in paused.answer
    assert "probe_step" in paused.answer
    assert "Last worker note: Let me check one more file." in paused.answer
    assert len(paused.answer) <= WORKER_PAUSED_DETAIL_MAX_CHARS


def test_handover_redacts_secrets_before_truncating_across_boundary(tmp_path) -> None:
    """C04 + A5: Redaction runs before length trimming so secrets crossing the 2,000-char boundary never leak."""

    manager = _manager(tmp_path)
    task = Task(
        task_id="child_redact",
        parent_task_id="lead_root",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Audit auth config.",
    )
    manager.add_task(task, MessageHeader(from_agent_id="lead_1"), MessageMeta(), owner_person_id=None)

    # Case 1: Worker handover with secret straddling the 1,500-char truncation point.
    collector = WorkerHandoverCollector()
    collector.mark_handover_requested()
    secret_token = "sk-proj-SUPERSECRETVALUE1234567890ABCDEFGH"
    custom_secret = "CORP_INTERNAL_SECRET_99887766"
    padding = "x" * 1475
    handover_with_boundary_secret = (
        f"Found: {padding} token={secret_token} custom={custom_secret}\n"
        "Done: checked env\n"
        "Left: rotate credentials"
    )
    collector(
        message={
            "role": "assistant",
            "content": [{"text": handover_with_boundary_secret}],
        }
    )
    rules = SensitiveContentRules.from_patterns([("corp_secret", r"CORP_INTERNAL_SECRET_\d+")])
    resolved = resolve_worker_limit_handover(
        collector=collector,
        task=manager.get_task("child_redact"),
        rules=rules,
        max_chars=1500,
    )
    assert len(resolved) <= 1500
    assert "SUPERSECRETVALUE" not in resolved
    assert "sk-proj-" not in resolved
    assert "CORP_INTERNAL_SECRET" not in resolved

    # Case 2: Fallback saved work notes with secrets and oversized entries + stray narration omitted when full.
    calls = [
        {
            "tool": "shell",
            "status": "success",
            "input": (
                f"curl -H 'Authorization: Bearer tok_supersecret_abcdef123456' "
                f"https://alice:hunter2secret@example.test/api/{i} "
                f"API_KEY=plain_secret_value_{i} {custom_secret} " + ("z" * 120)
            ),
            "result_preview": f"exit 0: ok {i}",
        }
        for i in range(12)
    ]
    manager.record_turn_work(
        "child_redact",
        note_details(tool_calls=calls, sent=[], started_wait=False, ended_by=ENDED_BY_TOOL_LIMIT),
    )
    stray_collector = WorkerHandoverCollector()
    stray_collector.mark_handover_requested()
    stray_collector(
        message={
            "role": "assistant",
            "content": [{"text": "Stray narration that should be omitted when notes fill budget."}],
        }
    )
    fallback = resolve_worker_limit_handover(
        collector=stray_collector,
        task=manager.get_task("child_redact"),
        rules=rules,
        max_chars=900,
    )
    assert len(fallback) <= 900
    assert "No handover written by worker. Saved work notes:" in fallback
    assert "tok_supersecret" not in fallback
    assert "hunter2secret" not in fallback
    assert "plain_secret_value" not in fallback
    assert "CORP_INTERNAL_SECRET" not in fallback
    assert "Stray narration" not in fallback

    answer = build_paused_subtask_answer(
        "Recoverable runtime pause: tool call budget reached.",
        handover=fallback,
        rules=rules,
    )
    assert len(answer) <= WORKER_PAUSED_DETAIL_MAX_CHARS


@pytest.mark.asyncio
async def test_resumed_worker_hitting_tool_limit_sends_paused_result_with_handover(tmp_path) -> None:
    """C06 + Lead ruling: Resuming a delegated worker after approval pause and hitting the limit uses the shared pause-and-handover path."""

    manager, info, executor, paused_calls = _make_worker_executor(tmp_path)
    model = _InterruptThenExceedLimitModel(write_handover_on_trip=True)
    guardrails = RuntimeGuardrailsPlugin(max_tool_calls=2)
    sdk = Agent(
        model=model,
        tools=[pause_then_work, probe_step],
        hooks=[guardrails],
        callback_handler=None,
    )
    limit_handler = ToolCallLimitCallbackHandler(
        max_tool_calls=2,
        raise_on_exceeded=False,
        cancel_callback=sdk.cancel,
    )
    collector = WorkerHandoverCollector(tool_call_limit_handler=limit_handler)
    composite_cb = CompositeCallbackHandler(collector, limit_handler)
    invoke_kwargs = {
        "invocation_state": {
            RuntimeGuardrailsPlugin._TURN_DECISION_CONTEXT_KEY: {
                "agent_id": "worker_1",
                "task_id": info.task.task_id,
                "is_delegated_worker": True,
            },
            WORKER_HANDOVER_COLLECTOR_KEY: collector,
        }
    }
    sdk.callback_handler = composite_cb
    paused_interrupt = await sdk.invoke_async("Start delegated work.", **invoke_kwargs)
    assert paused_interrupt.stop_reason == "interrupt"
    assert len(limit_handler.tool_sequence) == 1

    session = StrandsInterruptedTurnSession(
        task_id=info.task.task_id,
        strands=strands_parts(sdk),
        invoke_kwargs=invoke_kwargs,
        callback_handler=composite_cb,
        full_prompt="Start delegated work.",
        msg_content=info.task,
        msg_header=info.header,
        msg_meta=info.meta,
        created_at="2027-01-01T00:00:00Z",
        interrupts=[],
    )
    agent = SimpleNamespace(
        id="worker_1",
        turn_executor=executor,
        task_manager=manager,
        logger=executor.logger,
        apply_task_processing_result=AsyncMock(),
        turn_execution=AgentTurnExecutionState(
            interrupted_turn_sessions={info.task.task_id: session},
            pending_proactive_task_steering={},
        ),
        strands_runtime=AgentStrandsRuntimeState(strands_agent=sdk),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    steering = TaskSteering(
        steering_type=TaskSteeringType.INTERRUPT_RESPONSE,
        target_task_id=info.task.task_id,
    )
    response = [
        {"interruptResponse": {"interruptId": paused_interrupt.interrupts[0].id, "response": "approved"}}
    ]

    result = await _run_resumed_turn(
        agent,
        session,
        steering,
        info,
        response,
        ToolStop(agent_id="worker_1", task_id=info.task.task_id),
    )

    assert model.saw_handover_instruction is True
    assert limit_handler.limit_error is not None
    assert len(paused_calls) == 1
    assert isinstance(result, Task)
    assert result.task_state[-1][0] == ProgressState.PAUSED
    assert "Found: approval succeeded and service A fails on retry." in result.answer
    assert "Left: inspect dead-letter queue." in result.answer
    assert len(result.answer) <= WORKER_PAUSED_DETAIL_MAX_CHARS
    assert info.task.task_id not in agent.turn_execution.interrupted_turn_sessions


@pytest.mark.asyncio
async def test_resumed_worker_without_handover_falls_back_to_saved_work_notes(tmp_path) -> None:
    """C06 + A5: A resumed worker hitting the tool limit without writing a handover delivers saved work notes."""

    manager, info, executor, paused_calls = _make_worker_executor(tmp_path)
    model = _InterruptThenExceedLimitModel(write_handover_on_trip=False)
    guardrails = RuntimeGuardrailsPlugin(max_tool_calls=2)
    sdk = Agent(
        model=model,
        tools=[pause_then_work, probe_step],
        hooks=[guardrails],
        callback_handler=None,
    )
    limit_handler = ToolCallLimitCallbackHandler(
        max_tool_calls=2,
        raise_on_exceeded=False,
        cancel_callback=sdk.cancel,
    )
    collector = WorkerHandoverCollector(tool_call_limit_handler=limit_handler)
    composite_cb = CompositeCallbackHandler(collector, limit_handler)
    invoke_kwargs = {
        "invocation_state": {
            RuntimeGuardrailsPlugin._TURN_DECISION_CONTEXT_KEY: {
                "agent_id": "worker_1",
                "task_id": info.task.task_id,
                "is_delegated_worker": True,
            },
            WORKER_HANDOVER_COLLECTOR_KEY: collector,
        }
    }
    sdk.callback_handler = composite_cb
    paused_interrupt = await sdk.invoke_async("Start delegated work.", **invoke_kwargs)
    assert paused_interrupt.stop_reason == "interrupt"

    session = StrandsInterruptedTurnSession(
        task_id=info.task.task_id,
        strands=strands_parts(sdk),
        invoke_kwargs=invoke_kwargs,
        callback_handler=composite_cb,
        full_prompt="Start delegated work.",
        msg_content=info.task,
        msg_header=info.header,
        msg_meta=info.meta,
        created_at="2027-01-01T00:00:00Z",
        interrupts=[],
    )
    agent = SimpleNamespace(
        id="worker_1",
        turn_executor=executor,
        task_manager=manager,
        logger=executor.logger,
        apply_task_processing_result=AsyncMock(),
        turn_execution=AgentTurnExecutionState(
            interrupted_turn_sessions={info.task.task_id: session},
            pending_proactive_task_steering={},
        ),
        strands_runtime=AgentStrandsRuntimeState(strands_agent=sdk),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    steering = TaskSteering(
        steering_type=TaskSteeringType.INTERRUPT_RESPONSE,
        target_task_id=info.task.task_id,
    )
    response = [
        {"interruptResponse": {"interruptId": paused_interrupt.interrupts[0].id, "response": "approved"}}
    ]

    result = await _run_resumed_turn(
        agent,
        session,
        steering,
        info,
        response,
        ToolStop(agent_id="worker_1", task_id=info.task.task_id),
    )

    assert len(paused_calls) == 1
    assert isinstance(result, Task)
    assert result.task_state[-1][0] == ProgressState.PAUSED
    assert "No handover written by worker. Saved work notes:" in result.answer
    assert "pause_then_work" in result.answer
    assert "probe_step" in result.answer
    assert "Cancelled by user" not in result.answer
    assert len(result.answer) <= WORKER_PAUSED_DETAIL_MAX_CHARS


@pytest.mark.asyncio
async def test_hard_stop_failure_path_carries_handover_in_existing_failure_text(tmp_path) -> None:
    """Lead ruling: When pause is disallowed (hard_stop), the same helper carries the handover into failure text."""

    manager, info, executor, paused_calls = _make_worker_executor(
        tmp_path, policy_mode="hard_stop"
    )
    collector = WorkerHandoverCollector()
    collector.mark_handover_requested()
    collector(
        message={
            "role": "assistant",
            "content": [
                {
                    "text": (
                        "Found: invalid certificate on ingress.\n"
                        "Done: verified TLS chain.\n"
                        "Left: renew cert."
                    )
                }
            ],
        }
    )
    limit_error = ToolCallLimitExceeded(
        max_tool_calls=5,
        observed_tool_calls=6,
        tool_sequence=["probe_step"] * 6,
        last_attempted_tool="probe_step",
    )

    with pytest.raises(ToolCallLimitExceeded) as exc_info:
        await executor.handle_tool_call_limit_exceeded(
            msg_content=info.task,
            msg_header=info.header,
            msg_meta=info.meta,
            active_task_id=info.task.task_id,
            limit_error=limit_error,
            strands_agent=SimpleNamespace(messages=[]),
            handover_collector=collector,
        )

    assert paused_calls == []
    failure_text = task_runtime_error_message(exc_info.value, task_id=info.task.task_id)
    assert "ToolCallLimitExceeded" in failure_text
    assert "Found: invalid certificate on ingress." in failure_text
    assert "Left: renew cert." in failure_text
    assert len(failure_text) <= WORKER_PAUSED_DETAIL_MAX_CHARS


@pytest.mark.asyncio
async def test_paused_subtask_handover_wire_roundtrip_and_lead_handling(tmp_path, monkeypatch) -> None:
    """A5 + C07: Real _send_paused_subtask_response -> Protocol 1 task.result -> lead _handle_task_response asks person and preserves handover."""

    sent_envelopes = []

    async def fake_send_agent_outbound(_agent, *, message, routing_key):
        sent_envelopes.append((message, routing_key))

    monkeypatch.setattr("custom_agents.protocol1_work.send_agent_outbound", fake_send_agent_outbound)

    worker_agent = SimpleNamespace(
        id="worker_1",
        name="DevWorker",
        team_id="team_1",
        named_agent_type="DevWorker",
        named_agent_type_queue_map={},
        runtime_housekeeping=SimpleNamespace(agent_id_by_name={}),
        logger=logging.getLogger("test.worker_handover.wire"),
    )
    subtask_request = Task(
        task_id="sub_wire_1",
        parent_task_id="lead_root_wire_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Inspect failing CI build.",
    )
    handover_text = (
        "Found: test_auth.py fails due to expired fixture token.\n"
        "Done: ran pytest on auth suite and verified parser.\n"
        "Left: update fixture timestamp."
    )
    paused_task = await UniversalAgent._send_paused_subtask_response(
        worker_agent,
        task_request=subtask_request,
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1"),
        msg_meta=MessageMeta(conversation_id="conv_wire_1"),
        error_message="Recoverable runtime pause: tool call budget reached.",
        trigger=RecoverablePauseTrigger.TOOL_CALL_BUDGET_EXCEEDED,
        handover=handover_text,
    )

    assert len(sent_envelopes) == 1
    assert len(paused_task.answer) <= _NOTE_TEXT_MAX

    # Encode into the existing Protocol 1 task.result schema (no message contract change).
    wire_body_dict = build_task_result_body(
        task=paused_task,
        delivery_ref="dr_worker_handover_wire_0001",
        conversation_id="conv_wire_1",
    )
    wire_body = TaskResultBody.model_validate(wire_body_dict)
    assert wire_body.outcome.state == "paused"
    assert len(wire_body.outcome.detail) <= _NOTE_TEXT_MAX
    assert "Found: test_auth.py fails due to expired fixture token." in wire_body.outcome.detail
    assert "Left: update fixture timestamp." in wire_body.outcome.detail

    # Decode on the lead side and run the real _handle_task_response handler.
    decoded = decode_task_result_body_to_envelope(
        wire_body,
        message_id="msg_wire_1",
        idempotency_key="idem_wire_1",
        sender_agent_id="worker_1",
        sender_runtime_id="rt_worker_1",
        receiver_agent_id="lead_1",
        issued_at="2027-01-01T00:00:00Z",
    )
    decoded_task = decoded.envelope.msg_content.model_copy(
        update={"parent_task_id": "lead_root_wire_1"}
    )

    lead_manager = TaskManager(db_path=str(tmp_path / "lead.db"), logger=logging.getLogger("test.lead"))
    lead_manager.set_owner_identity("lead_1", "Lead", "team_1", "TeamArchitect")
    root_task = Task(
        task_id="lead_root_wire_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Fix failing CI build.",
    )
    lead_manager.add_task(
        root_task,
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(conversation_id="conv_wire_1"),
        owner_person_id=None,
    )
    lead_manager.add_subtask(
        "lead_root_wire_1",
        subtask_request,
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1"),
        MessageMeta(
            conversation_id="conv_wire_1",
            to_agent_name="DevWorker",
            to_named_agent_type="DevWorker",
        ),
    )

    pause_queries: list[dict] = []

    async def fake_send_runtime_pause_query(_self, **kwargs):
        pause_queries.append(kwargs)
        return None

    from tests.test_turn_action_outbox import _make_agent

    lead_agent = _make_agent(tmp_path / "lead_agent", task_manager=lead_manager)
    lead_agent.id = "lead_1"
    lead_agent.name = "Lead"
    lead_agent.team_id = "team_1"
    lead_agent.named_agent_type = "TeamArchitect"
    lead_agent.runtime_housekeeping.agent_id_by_name["DevWorker"] = "worker_1"
    monkeypatch.setattr(UniversalAgent, "_send_runtime_pause_query", fake_send_runtime_pause_query)

    await _handle_task_response(
        lead_agent,
        decoded_task,
        decoded.envelope.msg_header,
        decoded.envelope.msg_meta,
        from_runtime_mailbox=True,
    )

    # C07: Lead still asks the person (does not mark subtask failed) AND task history contains the handover.
    assert len(pause_queries) == 1
    assert pause_queries[0]["trigger"] == RecoverablePauseTrigger.SPECIALIST_RUNTIME_BUDGET_PAUSE
    assert pause_queries[0]["affected_subtask_id"] == "sub_wire_1"
    lead_subtask = lead_manager.get_task_info("sub_wire_1")
    assert lead_subtask is not None
    assert lead_subtask.state == ProgressState.PAUSED
    history_md = lead_manager.summarize_task_history_markdown("lead_root_wire_1")
    assert "Found: test_auth.py fails due to expired fixture token." in history_md
    assert "Left: update fixture timestamp." in history_md


@pytest.mark.asyncio
async def test_prepare_invocation_wires_worker_handover_collector_and_runs_end_to_end(tmp_path) -> None:
    """Real caller check: LLMTurnExecutor._prepare_invocation wires is_delegated_worker and collector without manual setup."""

    from custom_agents.sdk.strands.turn import _TurnState
    from custom_agents.sdk.strands.turn_tool_stop import invoke_with_tool_stop
    from custom_agents.worker_limit_handover import (
        find_tool_call_limit_handler,
        find_worker_handover_collector,
    )

    manager, info, executor, paused_calls = _make_worker_executor(tmp_path)
    handover_text = (
        "Found: worker pool stalls on stale lock.\n"
        "Done: inspected 5 steps via real _prepare_invocation.\n"
        "Left: clear stale lock."
    )
    model = _NinetyPercentWorkerModel(max_calls=5, post_warning_texts=[handover_text])
    guardrails = RuntimeGuardrailsPlugin(max_tool_calls=5)
    sdk = Agent(model=model, tools=[probe_step], hooks=[guardrails], callback_handler=None)

    executor.read_settings = lambda: SimpleNamespace(
        id="worker_1",
        name="worker",
        team_id="team_1",
        named_agent_type="DevWorker",
        model_provider="openai",
        model_id="test-model",
        stream=True,
        reasoning_effort=None,
        reasoning_summary=None,
        litellm_api_mode=None,
        litellm_api_base=None,
        otel_enabled=False,
        otel_enable_traces=False,
        supports_image_input=False,
        is_team_lead=False,
        max_waits_per_task=5,
        debug={},
    )
    executor.model = lambda: sdk
    executor.tasks = replace(
        executor.tasks,
        read_runtime_resume_directive=lambda _tid: None,
        read_partial_tool_call_limit=lambda _tid: None,
    )
    executor.effects = replace(
        executor.effects,
        ensure_fresh_strands_agent_for_new_turn=lambda **_kw: None,
        reset_llm_conversation=lambda: None,
        refresh_skills_plugins=lambda: None,
        resolved_max_tool_calls_per_task=lambda: 5,
        consume_pending_proactive_guidance_message=AsyncMock(return_value=None),
        is_steering_hold_timed_out_locally=lambda _tid: False,
        build_lead_steering_context=AsyncMock(return_value=None),
        build_worker_intent_context=AsyncMock(return_value=None),
        emit_activity_event=lambda **_kw: None,
        resolve_telemetry_context=lambda **_kw: None,
    )
    executor._take_optional_strands_snapshot = lambda: None
    executor._terminal_reasoning_enabled = lambda: False
    executor._terminal_reasoning_model_diagnostics = lambda: {}

    turn = _TurnState(msg_content=info.task, msg_header=info.header, msg_meta=info.meta)
    turn.active_task_id = info.task.task_id
    turn.work_session = None
    turn.turn_decision_model = StructuredAgentTurnDecision
    turn.turn_decision_tool_name = StructuredAgentTurnDecision.__name__
    turn.context_request = SimpleNamespace(incoming_content=info.task)
    turn.assembly = SimpleNamespace(prompt="Investigate stale lock.")
    turn.full_prompt = "Investigate stale lock."

    await executor._prepare_invocation(turn)

    inv_state = turn.invoke_kwargs["invocation_state"]
    assert inv_state[RuntimeGuardrailsPlugin._TURN_DECISION_CONTEXT_KEY]["is_delegated_worker"] is True
    collector = find_worker_handover_collector(turn.callback_handler)
    limit_handler = find_tool_call_limit_handler(turn.callback_handler)
    assert collector is not None
    assert limit_handler is not None
    assert inv_state[WORKER_HANDOVER_COLLECTOR_KEY] is collector
    # Collector precedes ToolCallLimitCallbackHandler in CompositeCallbackHandler.
    handlers = list(turn.callback_handler.handlers)
    assert handlers.index(collector) < handlers.index(limit_handler)

    await invoke_with_tool_stop(
        sdk,
        turn.full_prompt,
        tool_stop=ToolStop(agent_id="worker_1", task_id=info.task.task_id),
        invoke_kwargs=turn.invoke_kwargs,
        callback_handler=turn.callback_handler,
        logger=executor.logger,
    )

    assert limit_handler.limit_error is not None
    paused = await executor.handle_tool_call_limit_exceeded(
        msg_content=turn.msg_content,
        msg_header=turn.msg_header,
        msg_meta=turn.msg_meta,
        active_task_id=turn.active_task_id,
        limit_error=limit_handler.limit_error,
        strands_agent=sdk,
        decision_tool_name=turn.turn_decision_tool_name,
        handover_collector=turn.worker_handover_collector,
    )
    assert len(paused_calls) == 1
    assert "Found: worker pool stalls on stale lock." in paused.answer
    assert "Left: clear stale lock." in paused.answer

    # Non-delegated top-level task gets is_delegated_worker=False and no collector.
    top_task = Task(
        task_id="top_only_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Top-level task.",
    )
    top_turn = _TurnState(msg_content=top_task, msg_header=info.header, msg_meta=info.meta)
    top_turn.active_task_id = top_task.task_id
    top_turn.work_session = None
    top_turn.turn_decision_model = StructuredAgentTurnDecision
    top_turn.turn_decision_tool_name = StructuredAgentTurnDecision.__name__
    top_turn.context_request = SimpleNamespace(incoming_content=top_task)
    top_turn.assembly = SimpleNamespace(prompt="Top-level task.")
    top_turn.full_prompt = "Top-level task."

    await executor._prepare_invocation(top_turn)
    top_state = top_turn.invoke_kwargs["invocation_state"]
    assert top_state[RuntimeGuardrailsPlugin._TURN_DECISION_CONTEXT_KEY]["is_delegated_worker"] is False
    assert WORKER_HANDOVER_COLLECTOR_KEY not in top_state
    assert find_worker_handover_collector(top_turn.callback_handler) is None


class _ParallelBatchModel(_BaseScriptedModel):
    """Emits configured batches of parallel probe_step calls, then finishes cleanly."""

    def __init__(self, batch_sizes: list[int]) -> None:
        self.batch_sizes = list(batch_sizes)
        self.step = 0
        self.call_seq = 0
        self.seen_budget_warnings: list[dict] = []

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        for msg in reversed(messages or []):
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            for block in msg.get("content") or []:
                tr = block.get("toolResult") if isinstance(block, dict) else None
                if not isinstance(tr, dict):
                    continue
                for item in tr.get("content") or []:
                    text = item.get("text") if isinstance(item, dict) else None
                    if isinstance(text, str) and "tool_call_budget_pressure" in text:
                        self.seen_budget_warnings.append(json.loads(text))
            break

        yield {"messageStart": {"role": "assistant"}}
        if self.step < len(self.batch_sizes):
            count = self.batch_sizes[self.step]
            self.step += 1
            for _ in range(count):
                self.call_seq += 1
                yield {
                    "contentBlockStart": {
                        "start": {
                            "toolUse": {
                                "toolUseId": f"tu_par_{self.call_seq}",
                                "name": "probe_step",
                            }
                        }
                    }
                }
                yield {
                    "contentBlockDelta": {
                        "delta": {"toolUse": {"input": f'{{"step": {self.call_seq}}}'}}
                    }
                }
                yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            return

        yield {"contentBlockStart": {"start": {}}}
        yield {"contentBlockDelta": {"delta": {"text": "Finished parallel inspection."}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}


@pytest.mark.asyncio
async def test_parallel_tool_calls_with_worker_handover_collector_do_not_overcount_budget() -> None:
    """C18: Parallel tool batches are counted once per finished call, not once on stream plus again on finish."""

    for batch_sizes, expected_calls in [([10], 10), ([8, 4], 12)]:
        model = _ParallelBatchModel(batch_sizes)
        guardrails = RuntimeGuardrailsPlugin(max_tool_calls=20)
        sdk = Agent(model=model, tools=[probe_step], hooks=[guardrails], callback_handler=None)
        limit_handler = ToolCallLimitCallbackHandler(
            max_tool_calls=20,
            raise_on_exceeded=False,
            cancel_callback=sdk.cancel,
        )
        collector = WorkerHandoverCollector(tool_call_limit_handler=limit_handler)
        sdk.callback_handler = CompositeCallbackHandler(collector, limit_handler)

        await sdk.invoke_async(
            "Run parallel checks.",
            invocation_state={
                RuntimeGuardrailsPlugin._TURN_DECISION_CONTEXT_KEY: {
                    "agent_id": "worker_1",
                    "task_id": "child_par_1",
                    "is_delegated_worker": True,
                },
                WORKER_HANDOVER_COLLECTOR_KEY: collector,
            },
        )

        assert len(limit_handler.tool_sequence) == expected_calls
        assert model.seen_budget_warnings == []
        assert collector.handover_requested is False


class _PauseThenCountBudgetModel(_BaseScriptedModel):
    """Runs 14 parallel calls, pauses on call 15, then runs 3 single calls after resume (to reach 18/20 = 90%)."""

    def __init__(self) -> None:
        self.step = 0
        self.warnings_by_step: dict[int, list[dict]] = {}

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        warnings: list[dict] = []
        for msg in reversed(messages or []):
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            for block in msg.get("content") or []:
                tr = block.get("toolResult") if isinstance(block, dict) else None
                if not isinstance(tr, dict):
                    continue
                for item in tr.get("content") or []:
                    text = item.get("text") if isinstance(item, dict) else None
                    if isinstance(text, str) and "tool_call_budget_pressure" in text:
                        warnings.append(json.loads(text))
            break
        if warnings:
            self.warnings_by_step[self.step] = warnings

        self.step += 1
        yield {"messageStart": {"role": "assistant"}}
        if self.step == 1:
            for idx in range(1, 15):
                yield {
                    "contentBlockStart": {
                        "start": {"toolUse": {"toolUseId": f"tu_pre_{idx}", "name": "probe_step"}}
                    }
                }
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": f'{{"step": {idx}}}'}}}}
                yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            return
        if self.step == 2:
            yield {
                "contentBlockStart": {
                    "start": {"toolUse": {"toolUseId": "tu_pause_15", "name": "pause_then_work"}}
                }
            }
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            return
        if self.step in {3, 4, 5}:
            call_num = 13 + self.step  # 16, 17, 18
            yield {
                "contentBlockStart": {
                    "start": {
                        "toolUse": {"toolUseId": f"tu_post_{call_num}", "name": "probe_step"}
                    }
                }
            }
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": f'{{"step": {call_num}}}'}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            return

        yield {"contentBlockStart": {"start": {}}}
        yield {"contentBlockDelta": {"delta": {"text": "Done after 18 calls."}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}


@pytest.mark.asyncio
async def test_pause_followed_by_more_calls_warns_at_exact_cumulative_count() -> None:
    """C18: After 14 parallel calls and an interrupt pause, resumed calls still hit 75% at 15 and 90% at 18."""

    model = _PauseThenCountBudgetModel()
    guardrails = RuntimeGuardrailsPlugin(max_tool_calls=20)
    sdk = Agent(
        model=model,
        tools=[pause_then_work, probe_step],
        hooks=[guardrails],
        callback_handler=None,
    )
    limit_handler = ToolCallLimitCallbackHandler(
        max_tool_calls=20,
        raise_on_exceeded=False,
        cancel_callback=sdk.cancel,
    )
    collector = WorkerHandoverCollector(tool_call_limit_handler=limit_handler)
    sdk.callback_handler = CompositeCallbackHandler(collector, limit_handler)

    base_state = {
        RuntimeGuardrailsPlugin._TURN_DECISION_CONTEXT_KEY: {
            "agent_id": "worker_1",
            "task_id": "child_pause_20",
            "is_delegated_worker": True,
        },
        WORKER_HANDOVER_COLLECTOR_KEY: collector,
    }
    paused = await sdk.invoke_async("Start work.", invocation_state=dict(base_state))
    assert paused.stop_reason == "interrupt"
    assert len(limit_handler.tool_sequence) == 15
    assert model.warnings_by_step == {}
    assert collector.handover_requested is False

    # Resume with a fresh invocation_state (no request_state carried over, matching invoke_with_tool_stop).
    resumed = await sdk.invoke_async(
        [{"interruptResponse": {"interruptId": paused.interrupts[0].id, "response": "approved"}}],
        invocation_state=dict(base_state),
    )
    assert resumed.stop_reason == "end_turn"
    assert len(limit_handler.tool_sequence) == 18
    assert collector.handover_requested is True
    # Step 2 -> 15th call finished (75% warning); Step 5 -> 18th call finished (90% warning with handover).
    assert [w["warning_level"] for w in model.warnings_by_step.get(2, [])] == [75]
    assert model.warnings_by_step[2][0]["observed_tool_calls"] == 15
    assert 3 not in model.warnings_by_step
    assert 4 not in model.warnings_by_step
    assert [w["warning_level"] for w in model.warnings_by_step.get(5, [])] == [90]
    assert model.warnings_by_step[5][0]["observed_tool_calls"] == 18
    assert model.warnings_by_step[5][0].get("handover_requested") is True


def test_long_explanation_before_handover_starts_at_first_label_and_preserves_handover(tmp_path) -> None:
    """C20: A handover written after a long explanation starts at the earliest label so truncation keeps it."""

    manager = _manager(tmp_path)
    task = Task(
        task_id="child_long_preamble",
        parent_task_id="lead_root",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Audit service logs.",
    )
    manager.add_task(task, MessageHeader(from_agent_id="lead_1"), MessageMeta(), owner_person_id=None)

    preamble = "Detailed walkthrough of logs before summarizing. " * 40  # ~1,960 chars
    secret = "sk-proj-LONGPREAMBLESECRET9988776655"
    handover_body = (
        f"Found: retry loop on auth token={secret}.\n"
        "Done: checked 4 log shards.\n"
        "Left: inspect ingress timeout."
    )
    collector = WorkerHandoverCollector()
    collector.mark_handover_requested()
    collector(
        message={
            "role": "assistant",
            "content": [{"text": f"{preamble}\n\n{handover_body}"}],
        }
    )

    resolved = resolve_worker_limit_handover(
        collector=collector,
        task=manager.get_task("child_long_preamble"),
        max_chars=1500,
    )
    assert resolved.startswith("Found:")
    assert "Done: checked 4 log shards." in resolved
    assert "Left: inspect ingress timeout." in resolved
    assert "Detailed walkthrough" not in resolved
    assert "LONGPREAMBLESECRET" not in resolved
    assert len(resolved) <= 1500

    # When Done or Left precedes Found (including after inline separator '; '), slice at the earliest label.
    inline_text = f"{preamble}; Done: inspected queues; Found: stale consumer group; Left: reset offset."
    extracted = extract_structured_handover(inline_text)
    assert extracted is not None
    assert extracted.startswith("Done: inspected queues; Found: stale consumer group; Left: reset offset.")


class _WorkSessionExceedThenAnswerModel(_BaseScriptedModel):
    """Pauses on call 1, runs 2 more calls after resume (total 3 > limit 2), then returns a final answer."""

    def __init__(self) -> None:
        self.calls = 0

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.calls += 1
        yield {"messageStart": {"role": "assistant"}}
        if self.calls == 1:
            yield {
                "contentBlockStart": {
                    "start": {"toolUse": {"toolUseId": "tu_ws_pause", "name": "pause_then_work"}}
                }
            }
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            return
        if self.calls in {2, 3}:
            step = self.calls - 1
            yield {
                "contentBlockStart": {
                    "start": {"toolUse": {"toolUseId": f"tu_ws_{step}", "name": "probe_step"}}
                }
            }
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": f'{{"step": {step}}}'}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            return
        yield {"contentBlockStart": {"start": {}}}
        yield {"contentBlockDelta": {"delta": {"text": "Completed work-session answer after resume."}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}


@pytest.mark.asyncio
async def test_resumed_objective_work_session_without_cancel_callback_keeps_finished_answer(
    tmp_path,
    monkeypatch,
) -> None:
    """C19: A resumed turn whose limit handler has cancel_callback=None (Objective work session) decodes its finished answer."""

    manager, info, executor, paused_calls = _make_worker_executor(tmp_path)
    pause_queries: list[dict] = []

    async def fake_send_runtime_pause_query(**kwargs):
        pause_queries.append(kwargs)
        return None

    yield_checked = False

    async def fake_yield_for_missing_work_skills(**kwargs):
        nonlocal yield_checked
        yield_checked = True
        return None

    decoded_results: list[object] = []

    def fake_decode_result(*, result, msg_content, msg_meta):
        decoded_results.append(result)
        return SimpleNamespace(decision="decoded_final_decision", structured_output_details={})

    executor.effects = replace(
        executor.effects,
        send_runtime_pause_query=fake_send_runtime_pause_query,
    )
    executor.yield_for_missing_work_skills = fake_yield_for_missing_work_skills
    executor.decode_result = fake_decode_result
    executor.prepare_turn_decision = AsyncMock()
    executor.record_held_answer_work = AsyncMock()

    finished_task = Task(
        task_id=info.task.task_id,
        parent_task_id=info.task.parent_task_id,
        task_type=MessageMetaType.RESPONSE,
        answer="Completed work-session answer after resume.",
    )
    monkeypatch.setattr(
        "custom_agents.turn_action_outbox_runtime._execute_turn_decision_outbox",
        AsyncMock(return_value=finished_task),
    )

    model = _WorkSessionExceedThenAnswerModel()
    sdk = Agent(model=model, tools=[pause_then_work, probe_step], callback_handler=None)
    # Matches _prepare_invocation for an Objective work session: cancel_callback=None.
    limit_handler = ToolCallLimitCallbackHandler(
        max_tool_calls=2,
        raise_on_exceeded=False,
        cancel_callback=None,
    )
    sdk.callback_handler = limit_handler
    paused_interrupt = await sdk.invoke_async("Start objective step.")
    assert paused_interrupt.stop_reason == "interrupt"

    session = StrandsInterruptedTurnSession(
        task_id=info.task.task_id,
        strands=strands_parts(sdk),
        invoke_kwargs={"invocation_state": {}},
        callback_handler=limit_handler,
        full_prompt="Start objective step.",
        msg_content=info.task,
        msg_header=info.header,
        msg_meta=info.meta,
        created_at="2027-01-01T00:00:00Z",
        interrupts=[],
    )
    agent = SimpleNamespace(
        id="worker_1",
        turn_executor=executor,
        task_manager=manager,
        logger=executor.logger,
        apply_task_processing_result=AsyncMock(),
        turn_execution=AgentTurnExecutionState(
            interrupted_turn_sessions={info.task.task_id: session},
            pending_proactive_task_steering={},
        ),
        strands_runtime=AgentStrandsRuntimeState(strands_agent=sdk),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    steering = TaskSteering(
        steering_type=TaskSteeringType.INTERRUPT_RESPONSE,
        target_task_id=info.task.task_id,
    )
    response = [
        {"interruptResponse": {"interruptId": paused_interrupt.interrupts[0].id, "response": "approved"}}
    ]

    result = await _run_resumed_turn(
        agent,
        session,
        steering,
        info,
        response,
        ToolStop(agent_id="worker_1", task_id=info.task.task_id),
    )

    assert limit_handler.limit_error is not None
    assert yield_checked is True
    assert len(decoded_results) == 1
    assert paused_calls == []
    assert pause_queries == []
    assert result is finished_task


@pytest.mark.asyncio
async def test_resumed_turn_honors_steering_stop_before_handling_tool_limit(tmp_path) -> None:
    """C21: A stop arriving as a resumed turn hits the tool-call limit cancels cleanly instead of pausing."""

    manager, info, executor, paused_calls = _make_worker_executor(tmp_path)
    model = _InterruptThenExceedLimitModel(write_handover_on_trip=True)
    guardrails = RuntimeGuardrailsPlugin(max_tool_calls=2)
    sdk = Agent(
        model=model,
        tools=[pause_then_work, probe_step],
        hooks=[guardrails],
        callback_handler=None,
    )
    limit_handler = ToolCallLimitCallbackHandler(
        max_tool_calls=2,
        raise_on_exceeded=False,
        cancel_callback=sdk.cancel,
    )
    collector = WorkerHandoverCollector(tool_call_limit_handler=limit_handler)
    composite_cb = CompositeCallbackHandler(collector, limit_handler)
    invoke_kwargs = {
        "invocation_state": {
            RuntimeGuardrailsPlugin._TURN_DECISION_CONTEXT_KEY: {
                "agent_id": "worker_1",
                "task_id": info.task.task_id,
                "is_delegated_worker": True,
            },
            WORKER_HANDOVER_COLLECTOR_KEY: collector,
        }
    }
    sdk.callback_handler = composite_cb
    paused_interrupt = await sdk.invoke_async("Start delegated work.", **invoke_kwargs)
    assert paused_interrupt.stop_reason == "interrupt"

    session = StrandsInterruptedTurnSession(
        task_id=info.task.task_id,
        strands=strands_parts(sdk),
        invoke_kwargs=invoke_kwargs,
        callback_handler=composite_cb,
        full_prompt="Start delegated work.",
        msg_content=info.task,
        msg_header=info.header,
        msg_meta=info.meta,
        created_at="2027-01-01T00:00:00Z",
        interrupts=[],
    )
    agent = SimpleNamespace(
        id="worker_1",
        turn_executor=executor,
        task_manager=manager,
        logger=executor.logger,
        apply_task_processing_result=AsyncMock(),
        turn_execution=AgentTurnExecutionState(
            interrupted_turn_sessions={info.task.task_id: session},
            pending_proactive_task_steering={},
        ),
        strands_runtime=AgentStrandsRuntimeState(strands_agent=sdk),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    # Mark task stopped in the steering hold registry as the limit is hit.
    get_worker_hold_registry(agent).mark_stopped(info.task.task_id)

    steering = TaskSteering(
        steering_type=TaskSteeringType.INTERRUPT_RESPONSE,
        target_task_id=info.task.task_id,
    )
    response = [
        {"interruptResponse": {"interruptId": paused_interrupt.interrupts[0].id, "response": "approved"}}
    ]

    with pytest.raises(asyncio.CancelledError):
        await _run_resumed_turn(
            agent,
            session,
            steering,
            info,
            response,
            ToolStop(agent_id="worker_1", task_id=info.task.task_id),
        )

    assert limit_handler.limit_error is not None
    assert paused_calls == []


@pytest.mark.asyncio
async def test_resumed_turn_passes_partial_finalization_requested_from_start_notes(tmp_path) -> None:
    """C21: A resumed turn carrying partial_tool_call_limit in start_notes does not pause again at the limit."""

    manager, info, executor, paused_calls = _make_worker_executor(tmp_path)
    model = _InterruptThenExceedLimitModel(write_handover_on_trip=True)
    guardrails = RuntimeGuardrailsPlugin(max_tool_calls=2)
    sdk = Agent(
        model=model,
        tools=[pause_then_work, probe_step],
        hooks=[guardrails],
        callback_handler=None,
    )
    limit_handler = ToolCallLimitCallbackHandler(
        max_tool_calls=2,
        raise_on_exceeded=False,
        cancel_callback=sdk.cancel,
    )
    collector = WorkerHandoverCollector(tool_call_limit_handler=limit_handler)
    composite_cb = CompositeCallbackHandler(collector, limit_handler)
    invoke_kwargs = {
        "invocation_state": {
            RuntimeGuardrailsPlugin._TURN_DECISION_CONTEXT_KEY: {
                "agent_id": "worker_1",
                "task_id": info.task.task_id,
                "is_delegated_worker": True,
            },
            WORKER_HANDOVER_COLLECTOR_KEY: collector,
        }
    }
    sdk.callback_handler = composite_cb
    paused_interrupt = await sdk.invoke_async("Start delegated work.", **invoke_kwargs)
    assert paused_interrupt.stop_reason == "interrupt"

    session = StrandsInterruptedTurnSession(
        task_id=info.task.task_id,
        strands=strands_parts(sdk),
        invoke_kwargs=invoke_kwargs,
        callback_handler=composite_cb,
        full_prompt="Start delegated work.",
        msg_content=info.task,
        msg_header=info.header,
        msg_meta=info.meta,
        created_at="2027-01-01T00:00:00Z",
        interrupts=[],
        start_notes=TurnStartNotes.read(info.task.task_id, None, 2),
    )
    agent = SimpleNamespace(
        id="worker_1",
        turn_executor=executor,
        task_manager=manager,
        logger=executor.logger,
        apply_task_processing_result=AsyncMock(),
        turn_execution=AgentTurnExecutionState(
            interrupted_turn_sessions={info.task.task_id: session},
            pending_proactive_task_steering={},
        ),
        strands_runtime=AgentStrandsRuntimeState(strands_agent=sdk),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    steering = TaskSteering(
        steering_type=TaskSteeringType.INTERRUPT_RESPONSE,
        target_task_id=info.task.task_id,
    )
    response = [
        {"interruptResponse": {"interruptId": paused_interrupt.interrupts[0].id, "response": "approved"}}
    ]

    with pytest.raises(ToolCallLimitExceeded) as exc_info:
        await _run_resumed_turn(
            agent,
            session,
            steering,
            info,
            response,
            ToolStop(agent_id="worker_1", task_id=info.task.task_id),
        )

    assert paused_calls == []
    failure_text = task_runtime_error_message(exc_info.value, task_id=info.task.task_id)
    assert "Found: approval succeeded and service A fails on retry." in failure_text
    assert "Left: inspect dead-letter queue." in failure_text
    assert len(failure_text) <= WORKER_PAUSED_DETAIL_MAX_CHARS


# ---------------------------------------------------------------------------
# Fix-round regression tests (F1-F7, F13)
# ---------------------------------------------------------------------------


def _make_apply_capable_agent(
    manager: TaskManager,
    *,
    agent_id: str = "worker_1",
    executor: Any = None,
    sdk: Any = None,
    sessions: dict[str, Any] | None = None,
    pending_guidance: dict[str, list[TaskSteering]] | None = None,
) -> Any:
    """Build an agent object wired to real apply_task_processing_result and TaskManager."""

    from custom_agents.task_message_runtime import apply_task_processing_result
    from custom_agents.task_terminalization_runtime import run_complete_task

    agent = SimpleNamespace(
        id=agent_id,
        name="worker",
        team_id="team_1",
        named_agent_type="DevWorker",
        turn_executor=executor,
        task_manager=manager,
        logger=logging.getLogger("test.worker_limit_handover"),
        stores=SimpleNamespace(
            conversation_store=None,
            conversation_compactor=None,
            conversation_artifact_offloader=None,
            conversation_summary_generator=None,
        ),
        turn_execution=AgentTurnExecutionState(
            interrupted_turn_sessions=dict(sessions or {}),
            pending_proactive_task_steering=dict(pending_guidance or {}),
        ),
        strands_runtime=AgentStrandsRuntimeState(strands_agent=sdk),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
        notify_context_after_turn=AsyncMock(),
    )

    async def _complete(task_id: str, timestamp: str) -> None:
        await run_complete_task(
            agent,
            task_id,
            timestamp,
            post_write_event="task_complete_post_write_error",
            custody_moved_event="task_complete_custody_moved",
        )

    async def _apply(task_id: str, task_info: Any, task_result: Any) -> None:
        await apply_task_processing_result(agent, task_id, task_info, task_result)

    agent._complete_task_and_schedule_aar_review = _complete
    agent.apply_task_processing_result = _apply
    return agent


@pytest.mark.asyncio
async def test_fresh_worker_hitting_limit_with_unread_guidance_and_released_hold_sends_pause_once_and_never_requeues(
    tmp_path,
) -> None:
    """F1 (fresh turn): released steering hold + real unread guidance settles before publish; real apply finishes task."""

    from custom_agents.task_steering_runtime import consume_pending_proactive_guidance_message
    from custom_agents.worker_steering_hold import (
        attach_hold_registry_to_task_manager,
        wait_for_steering_hold_before_commit,
    )
    from custom_messages.enums import TaskSteeringStatus, TaskSteeringType

    manager, info, executor, paused_calls = _make_worker_executor(tmp_path)
    task_id = info.task.task_id
    manager.update_main_task_state(task_id, ProgressState.IN_PROGRESS, "2027-01-01T00:00:00Z")

    guidance_item = TaskSteering(
        steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
        target_task_id=task_id,
        guidance_text="Focus on payment retries first and skip billing UI.",
        status=TaskSteeringStatus.ACCEPTED,
    )
    agent = _make_apply_capable_agent(
        manager,
        executor=executor,
        pending_guidance={task_id: [guidance_item]},
    )

    # Simulate an active steering hold that is released by the arriving guidance before commit.
    registry = attach_hold_registry_to_task_manager(agent)
    registry.mark_turn_active(task_id)
    now = datetime.now(timezone.utc)
    registry.apply_hold(
        task_id=task_id,
        steer_id="steer_hold_f1_fresh",
        issued_at=now,
        explicit_deadline=now + timedelta(seconds=30),
    )

    async def _release_hold_soon() -> None:
        await asyncio.sleep(0.02)
        registry.clear_hold(task_id, steer_id="steer_hold_f1_fresh")

    handover_text = (
        "Found: worker reproduced the timeout in retry_worker.py.\n"
        "Done: checked 5 retry cases.\n"
        "Left: patch backoff cap."
    )
    model = _NinetyPercentWorkerModel(max_calls=5, post_warning_texts=[handover_text])
    guardrails = RuntimeGuardrailsPlugin(max_tool_calls=5)
    sdk = Agent(model=model, tools=[probe_step], hooks=[guardrails], callback_handler=None)
    agent.strands_runtime.strands_agent = sdk
    executor.read_settings = lambda: SimpleNamespace(
        id="worker_1",
        name="worker",
        team_id="team_1",
        named_agent_type="DevWorker",
        model_provider="openai",
        model_id="test-model",
        stream=True,
        reasoning_effort=None,
        reasoning_summary=None,
        litellm_api_mode=None,
        litellm_api_base=None,
        otel_enabled=False,
        otel_enable_traces=False,
        supports_image_input=False,
        is_team_lead=False,
        max_waits_per_task=5,
        debug={},
    )
    executor.model = lambda: sdk
    executor.tasks = replace(
        executor.tasks,
        read_runtime_resume_directive=lambda _tid: None,
        read_partial_tool_call_limit=lambda _tid: None,
    )
    executor.effects = replace(
        executor.effects,
        ensure_fresh_strands_agent_for_new_turn=lambda **_kw: None,
        reset_llm_conversation=lambda: None,
        refresh_skills_plugins=lambda: None,
        resolved_max_tool_calls_per_task=lambda: 5,
        wait_for_steering_hold_before_commit=lambda tid, poll_stop=None: wait_for_steering_hold_before_commit(
            agent, tid, poll_stop=poll_stop
        ),
        consume_pending_proactive_guidance_message=lambda tid: consume_pending_proactive_guidance_message(
            agent, tid
        ),
        is_steering_hold_timed_out_locally=lambda _tid: False,
        build_lead_steering_context=AsyncMock(return_value=None),
        build_worker_intent_context=AsyncMock(return_value=None),
        emit_activity_event=lambda **_kw: None,
        resolve_telemetry_context=lambda **_kw: None,
        raise_if_stop_requested=lambda _tid: None,
    )
    executor._take_optional_strands_snapshot = lambda: None
    executor._terminal_reasoning_enabled = lambda: False
    executor._terminal_reasoning_model_diagnostics = lambda: {}
    executor._write_strands_prompt_input_debug_dump = lambda **_kw: None
    executor._write_context_debug_post_turn = AsyncMock()

    from custom_agents.sdk.strands.turn import _TurnState

    turn = _TurnState(msg_content=info.task, msg_header=info.header, msg_meta=info.meta)
    turn.active_task_id = task_id
    turn.work_session = None
    turn.turn_decision_model = StructuredAgentTurnDecision
    turn.turn_decision_tool_name = StructuredAgentTurnDecision.__name__
    turn.context_request = SimpleNamespace(incoming_content=info.task)
    turn.prompt_content = info.task
    turn.assembly = SimpleNamespace(prompt="Investigate flaky deployment.")
    turn.full_prompt = "Investigate flaky deployment."
    turn.tool_stop = ToolStop(agent_id="worker_1", task_id=task_id)

    # Prepare invocation BEFORE the guidance arrives (mimicking guidance arriving mid-turn while held).
    agent.turn_execution.pending_proactive_task_steering.clear()
    await executor._prepare_invocation(turn)
    agent.turn_execution.pending_proactive_task_steering[task_id] = [guidance_item]

    release_task = asyncio.create_task(_release_hold_soon())
    try:
        try:
            await executor._invoke_model(turn)
            paused_result = await executor._complete_turn(turn)
        except ToolCallLimitExceeded as limit_err:
            paused_result = await executor.handle_tool_call_limit_exceeded(
                msg_content=turn.msg_content,
                msg_header=turn.msg_header,
                msg_meta=turn.msg_meta,
                active_task_id=task_id,
                limit_error=limit_err,
                strands_agent=sdk,
                decision_tool_name=turn.turn_decision_tool_name,
                handover_collector=turn.worker_handover_collector,
                turn_work_already_recorded=turn.turn_work_recorded,
                tool_stop=turn.tool_stop,
            )
    finally:
        await release_task
        registry.mark_turn_ended(task_id)

    # Even if a second guidance races in after publish before apply_task_processing_result runs,
    # apply_task_processing_result must NOT requeue an already-published PAUSED response.
    agent.turn_execution.pending_proactive_task_steering[task_id] = [
        TaskSteering(
            steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
            target_task_id=task_id,
            guidance_text="Racing guidance after pause publish.",
            status=TaskSteeringStatus.ACCEPTED,
        )
    ]

    await agent.apply_task_processing_result(task_id, info, paused_result)

    assert len(paused_calls) == 1
    assert "Focus on payment retries first and skip billing UI." in paused_result.answer
    assert "Unread guidance arrived after tool limit (not acted on):" in paused_result.answer
    assert "Found: worker reproduced the timeout in retry_worker.py." in paused_result.answer
    # Task was finalized (completed/archived), never reset to ACCEPTED or requeued.
    assert manager.get_task_info(task_id) is None
    assert task_id not in manager.task_state.task_queue
    archived = [entry for entry in manager.list_archived_tasks() if entry.get("task_id") == task_id]
    assert len(archived) == 1
    assert archived[0].get("status") == ProgressState.COMPLETED.value


@pytest.mark.asyncio
async def test_resumed_worker_hitting_limit_with_unread_guidance_and_released_hold_sends_pause_once_and_never_requeues(
    tmp_path,
) -> None:
    """F1 (resumed turn): resumed turn at limit settles hold + unread guidance before publish and never requeues."""

    from custom_agents.task_steering_runtime import consume_pending_proactive_guidance_message
    from custom_agents.worker_steering_hold import (
        attach_hold_registry_to_task_manager,
        wait_for_steering_hold_before_commit,
    )
    from custom_messages.enums import TaskSteeringStatus, TaskSteeringType

    manager, info, executor, paused_calls = _make_worker_executor(tmp_path)
    task_id = info.task.task_id
    manager.update_main_task_state(task_id, ProgressState.IN_PROGRESS, "2027-01-01T00:00:00Z")

    model = _InterruptThenExceedLimitModel(write_handover_on_trip=True)
    guardrails = RuntimeGuardrailsPlugin(max_tool_calls=2)
    sdk = Agent(
        model=model,
        tools=[pause_then_work, probe_step],
        hooks=[guardrails],
        callback_handler=None,
    )
    limit_handler = ToolCallLimitCallbackHandler(
        max_tool_calls=2,
        raise_on_exceeded=False,
        cancel_callback=sdk.cancel,
    )
    collector = WorkerHandoverCollector(tool_call_limit_handler=limit_handler)
    composite_cb = CompositeCallbackHandler(collector, limit_handler)
    invoke_kwargs = {
        "invocation_state": {
            RuntimeGuardrailsPlugin._TURN_DECISION_CONTEXT_KEY: {
                "agent_id": "worker_1",
                "task_id": task_id,
                "is_delegated_worker": True,
            },
            WORKER_HANDOVER_COLLECTOR_KEY: collector,
        }
    }
    sdk.callback_handler = composite_cb
    paused_interrupt = await sdk.invoke_async("Start delegated work.", **invoke_kwargs)
    assert paused_interrupt.stop_reason == "interrupt"

    session = StrandsInterruptedTurnSession(
        task_id=task_id,
        strands=strands_parts(sdk),
        invoke_kwargs=invoke_kwargs,
        callback_handler=composite_cb,
        full_prompt="Start delegated work.",
        msg_content=info.task,
        msg_header=info.header,
        msg_meta=info.meta,
        created_at="2027-01-01T00:00:00Z",
        interrupts=[],
    )
    guidance_item = TaskSteering(
        steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
        target_task_id=task_id,
        guidance_text="Also inspect the staging queue metrics.",
        status=TaskSteeringStatus.ACCEPTED,
    )
    agent = _make_apply_capable_agent(
        manager,
        executor=executor,
        sdk=sdk,
        sessions={task_id: session},
        pending_guidance={task_id: [guidance_item]},
    )
    executor.effects = replace(
        executor.effects,
        wait_for_steering_hold_before_commit=lambda tid, poll_stop=None: wait_for_steering_hold_before_commit(
            agent, tid, poll_stop=poll_stop
        ),
        consume_pending_proactive_guidance_message=lambda tid: consume_pending_proactive_guidance_message(
            agent, tid
        ),
        raise_if_stop_requested=lambda _tid: None,
    )

    # Start a steering hold that releases shortly after resume hits the limit.
    registry = attach_hold_registry_to_task_manager(agent)
    now = datetime.now(timezone.utc)
    registry.apply_hold(
        task_id=task_id,
        steer_id="steer_hold_f1_resumed",
        issued_at=now,
        explicit_deadline=now + timedelta(seconds=30),
    )

    async def _release_hold_soon() -> None:
        await asyncio.sleep(0.02)
        registry.clear_hold(task_id, steer_id="steer_hold_f1_resumed")

    steering = TaskSteering(
        steering_type=TaskSteeringType.INTERRUPT_RESPONSE,
        target_task_id=task_id,
    )
    response = [
        {"interruptResponse": {"interruptId": paused_interrupt.interrupts[0].id, "response": "approved"}}
    ]
    release_task = asyncio.create_task(_release_hold_soon())
    try:
        paused_result = await _run_resumed_turn(
            agent,
            session,
            steering,
            info,
            response,
            ToolStop(agent_id="worker_1", task_id=task_id),
        )
    finally:
        await release_task

    assert len(paused_calls) == 1
    assert isinstance(paused_result, Task)
    assert "Also inspect the staging queue metrics." in paused_result.answer
    assert "Unread guidance arrived after tool limit (not acted on):" in paused_result.answer
    assert "Found: approval succeeded and service A fails on retry." in paused_result.answer
    # Task was finalized (completed/archived), never reset to ACCEPTED or requeued.
    assert manager.get_task_info(task_id) is None
    assert task_id not in manager.task_state.task_queue
    archived = [entry for entry in manager.list_archived_tasks() if entry.get("task_id") == task_id]
    assert len(archived) == 1
    assert archived[0].get("status") == ProgressState.COMPLETED.value
    assert agent.turn_execution.pending_proactive_task_steering == {}


def test_resumed_hard_stop_tool_limit_with_timeout_words_in_tool_input_is_not_relabelled_as_provider_timeout() -> None:
    """F2: ToolCallLimitExceeded is never relabelled as ProviderTimeoutError even when tool inputs say 'timed out'."""

    from custom_agents.task_steering_runtime import _as_provider_timeout
    from ua_kernel.provider_errors import ProviderTimeoutError

    limit_err = ToolCallLimitExceeded(
        max_tool_calls=5,
        observed_tool_calls=6,
        tool_sequence=["shell"] * 6,
        last_attempted_tool="shell",
        recent_tool_uses=[
            {
                "sequence": 6,
                "name": "shell",
                "toolUseId": "tu_6",
                "input_type": "dict",
                "input_keys": ["command"],
                "input_preview": '{"command": "grep \'timed out\' /var/log/app.log || echo \'status code: 504 gateway timeout\'"}',
            }
        ],
    )
    setattr(
        limit_err,
        "worker_handover",
        "Found: 504 upstream gateway timeout in app.log.\nDone: checked nginx.\nLeft: inspect backend pool.",
    )

    classified = _as_provider_timeout(limit_err)
    assert classified is limit_err
    assert not isinstance(classified, ProviderTimeoutError)
    failure_text = task_runtime_error_message(classified, task_id="child_f2")
    assert "ToolCallLimitExceeded" in failure_text
    assert "Found: 504 upstream gateway timeout in app.log." in failure_text
    assert "Left: inspect backend pool." in failure_text


@pytest.mark.asyncio
async def test_budget_warnings_use_partial_result_and_objective_work_session_limits_not_static_agent_limit() -> None:
    """F3: RuntimeGuardrailsPlugin reads the active per-turn ToolCallLimitCallbackHandler limit and count."""

    from custom_agents.worker_limit_handover import TOOL_CALL_LIMIT_HANDLER_KEY

    # 1. Partial-result turn: static agent limit is 10, but partial_tool_call_limit is 15 (1.5x).
    #    Running 10 calls must NOT warn at 90% (10/15 = 67% < 75%); call 14 (14/15 = 93%) warns with max=15.
    model_partial = _ParallelBatchModel([10, 4])
    guardrails_partial = RuntimeGuardrailsPlugin(max_tool_calls=10)
    sdk_partial = Agent(model=model_partial, tools=[probe_step], hooks=[guardrails_partial], callback_handler=None)
    partial_limit_handler = ToolCallLimitCallbackHandler(
        max_tool_calls=15,
        raise_on_exceeded=False,
        cancel_callback=sdk_partial.cancel,
    )
    partial_collector = WorkerHandoverCollector(tool_call_limit_handler=partial_limit_handler)
    sdk_partial.callback_handler = CompositeCallbackHandler(partial_collector, partial_limit_handler)
    await sdk_partial.invoke_async(
        "Return partial result.",
        invocation_state={
            RuntimeGuardrailsPlugin._TURN_DECISION_CONTEXT_KEY: {
                "agent_id": "worker_1",
                "task_id": "child_partial_f3",
                "is_delegated_worker": True,
            },
            TOOL_CALL_LIMIT_HANDLER_KEY: partial_limit_handler,
            WORKER_HANDOVER_COLLECTOR_KEY: partial_collector,
        },
    )
    assert len(model_partial.seen_budget_warnings) == 1
    w_partial = model_partial.seen_budget_warnings[0]
    assert w_partial["max_tool_calls"] == 15
    assert w_partial["observed_tool_calls"] == 14
    assert w_partial["warning_level"] == 90
    assert w_partial.get("handover_requested") is True

    # 2. Objective work session: static agent limit is 150, but session remaining_tool_calls is 5.
    #    Running 5 calls (batch of 5) must warn at 95% with max=5, NOT stay silent waiting for 113!
    model_obj = _ParallelBatchModel([5])
    guardrails_obj = RuntimeGuardrailsPlugin(max_tool_calls=150)
    sdk_obj = Agent(model=model_obj, tools=[probe_step], hooks=[guardrails_obj], callback_handler=None)
    obj_limit_handler = ToolCallLimitCallbackHandler(
        max_tool_calls=5,
        raise_on_exceeded=False,
        cancel_callback=None,
    )
    sdk_obj.callback_handler = obj_limit_handler
    await sdk_obj.invoke_async(
        "Objective work step.",
        invocation_state={
            RuntimeGuardrailsPlugin._TURN_DECISION_CONTEXT_KEY: {
                "agent_id": "lead_1",
                "task_id": "obj_step_f3",
                "is_delegated_worker": False,
            },
            TOOL_CALL_LIMIT_HANDLER_KEY: obj_limit_handler,
        },
    )
    assert len(model_obj.seen_budget_warnings) == 1
    w_obj = model_obj.seen_budget_warnings[0]
    assert w_obj["max_tool_calls"] == 5
    assert w_obj["observed_tool_calls"] == 5
    assert w_obj["warning_level"] == 95


@pytest.mark.asyncio
async def test_run_tool_script_inner_calls_count_as_one_outer_call_for_budget_warnings() -> None:
    """F3: Inner run_tool_script calls do not trigger budget warnings; the script counts as 1 outer call."""

    from strands.hooks import AfterToolCallEvent

    from custom_agents._ports import TOOL_CALL_SCOPE_PORT
    from custom_agents.worker_limit_handover import TOOL_CALL_LIMIT_HANDLER_KEY
    from custom_tools import tool_script_context

    guardrails = RuntimeGuardrailsPlugin(max_tool_calls=10)
    limit_handler = ToolCallLimitCallbackHandler(max_tool_calls=10, raise_on_exceeded=False)
    collector = WorkerHandoverCollector(tool_call_limit_handler=limit_handler)
    # Model emitted 1 outer run_tool_script call.
    limit_handler(current_tool_use={"toolUseId": "tu_script_1", "name": "run_tool_script", "input": {"script": "..."}})

    invocation_state: dict[str, Any] = {
        RuntimeGuardrailsPlugin._TURN_DECISION_CONTEXT_KEY: {
            "agent_id": "worker_1",
            "task_id": "child_script_f3",
            "is_delegated_worker": True,
        },
        TOOL_CALL_LIMIT_HANDLER_KEY: limit_handler,
        WORKER_HANDOVER_COLLECTOR_KEY: collector,
    }

    was_bound = TOOL_CALL_SCOPE_PORT.is_bound()
    if not was_bound:
        TOOL_CALL_SCOPE_PORT.bind(tool_script_context)
    try:
        # 15 inner tool calls inside run_tool_script must produce ZERO warnings and never arm handover.
        with tool_script_context.tool_script_call({"toolUseId": "tu_script_1", "name": "run_tool_script"}):
            for idx in range(1, 16):
                inner_event = AfterToolCallEvent(
                    agent=SimpleNamespace(),
                    selected_tool=None,
                    tool_use={"toolUseId": f"inner_{idx}", "name": "probe_step", "input": {"step": idx}},
                    invocation_state=invocation_state,
                    result={"toolUseId": f"inner_{idx}", "status": "success", "content": [{"text": "ok"}]},
                )
                guardrails.after_tool_call(inner_event)
                assert len(inner_event.result["content"]) == 1

        # Outer run_tool_script finishes: observed == 1 / 10 (10%) -> still zero warnings!
        outer_event = AfterToolCallEvent(
            agent=SimpleNamespace(),
            selected_tool=None,
            tool_use={"toolUseId": "tu_script_1", "name": "run_tool_script", "input": {"script": "..."}},
            invocation_state=invocation_state,
            result={"toolUseId": "tu_script_1", "status": "success", "content": [{"text": "done"}]},
        )
        guardrails.after_tool_call(outer_event)
        assert len(outer_event.result["content"]) == 1
        assert invocation_state["request_state"][RuntimeGuardrailsPlugin._TOOL_CALL_COUNT_KEY] == 1
        assert collector.handover_requested is False
    finally:
        if not was_bound:
            TOOL_CALL_SCOPE_PORT.reset()


@pytest.mark.asyncio
async def test_changes_first_skipped_calls_count_once_and_trigger_90_percent_handover_warning() -> None:
    """F13: Skipped calls in ChangesFirstToolExecutor count once against the single budget source and trigger 90% handover."""

    from custom_agents.sdk.strands.changes_first import ChangesFirstToolExecutor
    from custom_agents.worker_limit_handover import TOOL_CALL_LIMIT_HANDLER_KEY
    from custom_messages.enums import ChangeRecordKind

    @tool
    def write_record(name: str) -> dict[str, Any]:
        """Record-changing tool that fails so later calls in the same step are skipped."""
        return {"status": "error", "content": [{"text": f"failed to write {name}"}]}

    class _ChangesFirstBatchModel(_BaseScriptedModel):
        def __init__(self) -> None:
            self.step = 0
            self.seen_warnings: list[dict[str, Any]] = []

        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            for msg in reversed(messages or []):
                if not isinstance(msg, dict) or msg.get("role") != "user":
                    continue
                for block in msg.get("content") or []:
                    tr = block.get("toolResult") if isinstance(block, dict) else None
                    if not isinstance(tr, dict):
                        continue
                    for item in tr.get("content") or []:
                        text = item.get("text") if isinstance(item, dict) else None
                        if isinstance(text, str) and "tool_call_budget_pressure" in text:
                            self.seen_warnings.append(json.loads(text))
                break

            self.step += 1
            yield {"messageStart": {"role": "assistant"}}
            if self.step == 1:
                # 1 failing record change + 5 skipped reads = 6 calls total (max=10).
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": "c1", "name": "write_record"}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": '{"name": "a"}'}}}}
                yield {"contentBlockStop": {}}
                for idx in range(2, 7):
                    yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": f"r{idx}", "name": "probe_step"}}}}
                    yield {"contentBlockDelta": {"delta": {"toolUse": {"input": f'{{"step": {idx}}}'}}}}
                    yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "tool_use"}}
                return
            if self.step == 2:
                # 1 failing record change + 2 skipped reads = 3 more calls -> 9 / 10 (90%!).
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": "c7", "name": "write_record"}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": '{"name": "b"}'}}}}
                yield {"contentBlockStop": {}}
                for idx in (8, 9):
                    yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": f"r{idx}", "name": "probe_step"}}}}
                    yield {"contentBlockDelta": {"delta": {"toolUse": {"input": f'{{"step": {idx}}}'}}}}
                    yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "tool_use"}}
                return

            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": "Finished."}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}

    model = _ChangesFirstBatchModel()
    guardrails = RuntimeGuardrailsPlugin(max_tool_calls=10)
    executor = ChangesFirstToolExecutor(
        lambda fn, _args: ChangeRecordKind.FILE if fn == "write_record" else None
    )
    sdk = Agent(
        model=model,
        tools=[write_record, probe_step],
        hooks=[guardrails],
        tool_executor=executor,
        callback_handler=None,
    )
    limit_handler = ToolCallLimitCallbackHandler(
        max_tool_calls=10,
        raise_on_exceeded=False,
        cancel_callback=sdk.cancel,
    )
    collector = WorkerHandoverCollector(tool_call_limit_handler=limit_handler)
    sdk.callback_handler = CompositeCallbackHandler(collector, limit_handler)

    await sdk.invoke_async(
        "Run change batches.",
        invocation_state={
            RuntimeGuardrailsPlugin._TURN_DECISION_CONTEXT_KEY: {
                "agent_id": "worker_1",
                "task_id": "child_cf_f13",
                "is_delegated_worker": True,
            },
            TOOL_CALL_LIMIT_HANDLER_KEY: limit_handler,
            WORKER_HANDOVER_COLLECTOR_KEY: collector,
        },
    )

    assert len(limit_handler.tool_sequence) == 9
    assert len(model.seen_warnings) == 1
    assert model.seen_warnings[0]["observed_tool_calls"] == 9
    assert model.seen_warnings[0]["max_tool_calls"] == 10
    assert model.seen_warnings[0]["warning_level"] == 90
    assert model.seen_warnings[0].get("handover_requested") is True
    assert collector.handover_requested is True


@pytest.mark.asyncio
async def test_turn_work_notes_redacts_sensitive_content_straddling_160_char_cut_with_team_rules(
    tmp_path,
) -> None:
    """F4: Secrets straddling char 160 in tool input and shell output are redacted BEFORE slicing in saved notes."""

    from custom_agents.telemetry_capture import TelemetryCaptureSettings
    from custom_agents.turn_work_notes import tool_calls_from_messages

    manager, info, executor, _paused_calls = _make_worker_executor(tmp_path)
    team_rules = SensitiveContentRules.from_patterns([("team_vault_id", r"VAULT-SECRET-\d{8}")])
    executor.effects = replace(
        executor.effects,
        telemetry_capture_settings=TelemetryCaptureSettings(rules=team_rules),
    )

    # Construct values that straddle character 160 in both tool input and shell output
    # (note the space before each token so word-boundary patterns match the full value).
    aws_key = "AKIAIOSFODNN7EXAMPLE"
    ssn = "123-45-6789"
    team_secret = "VAULT-SECRET-87654321"
    input_pad = "a" * 135
    output_pad = "b" * 145
    messages = [
        {
            "role": "assistant",
            "content": [
                {
                    "toolUse": {
                        "toolUseId": "tu_aws",
                        "name": "shell",
                        "input": {"command": f"echo {input_pad} {aws_key}"},
                    }
                },
                {
                    "toolUse": {
                        "toolUseId": "tu_team",
                        "name": "shell",
                        "input": {"command": f"echo {input_pad} {team_secret}"},
                    }
                },
                {
                    "toolUse": {
                        "toolUseId": "tu_ssn",
                        "name": "shell",
                        "input": {"command": "cat /tmp/out"},
                    }
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "tu_aws",
                        "status": "success",
                        "content": [{"text": f"Exit Code: 0\nOutput:\n{output_pad} {team_secret}\nError:\n"}],
                    }
                },
                {
                    "toolResult": {
                        "toolUseId": "tu_team",
                        "status": "success",
                        "content": [{"text": f"Exit Code: 0\nOutput:\n{output_pad} {aws_key}\nError:\n"}],
                    }
                },
                {
                    "toolResult": {
                        "toolUseId": "tu_ssn",
                        "status": "success",
                        "content": [{"text": f"Exit Code: 0\nOutput:\n{output_pad} {ssn}\nError:\n"}],
                    }
                },
            ],
        },
    ]

    fake_strands = SimpleNamespace(messages=messages)
    saved = await executor._record_turn_work_for_task(
        msg_content=info.task,
        active_task_id=info.task.task_id,
        decision=None,
        decision_tool_name="",
        ended_by=ENDED_BY_TOOL_LIMIT,
        strands_agent=fake_strands,
    )
    assert saved is True

    # Check both the saved turn_work_notes entry AND the resolved worker handover.
    task_after = manager.get_task(info.task.task_id)
    assert task_after is not None
    raw_history = json.dumps([entry.model_dump(mode="json") for entry in task_after.execution_history])
    for leaked in ("AKIA", "IOSFODNN7", "123-45", "6789", "VAULT-SECRET", "87654321"):
        assert leaked not in raw_history

    handover = resolve_worker_limit_handover(
        collector=None,
        task=task_after,
        messages=messages,
        rules=team_rules,
    )
    for leaked in ("AKIA", "IOSFODNN7", "123-45", "6789", "VAULT-SECRET", "87654321"):
        assert leaked not in handover

    # Direct tool_calls_from_messages also applies SensitiveContentRules before slicing.
    direct_calls = tool_calls_from_messages(messages, rules=team_rules)
    direct_dump = json.dumps(direct_calls)
    for leaked in ("AKIA", "IOSFODNN7", "123-45", "6789", "VAULT-SECRET", "87654321"):
        assert leaked not in direct_dump

    # Long redacted prefixes, wide whitespace gaps, or >8 KiB slices ending mid-secret
    # must never pull a cut secret fragment into the 160-char preview.
    from custom_agents.turn_work_notes import _preview

    bearer_plus_sk = f"Authorization: Bearer {'x' * 2170} sk-abcdefghijklmnopqrstuvwxyz123456"
    preview_sk = _preview(bearer_plus_sk, 160, rules=team_rules)
    assert "sk-" not in preview_sk
    assert "abcdef" not in preview_sk
    assert "[REDACTED]" in preview_sk

    bearer_plus_aws = f"Authorization: Bearer {'x' * 2170} {aws_key}"
    preview_aws = _preview(bearer_plus_aws, 160, rules=team_rules)
    assert "AKIA" not in preview_aws
    assert "IOSFOD" not in preview_aws
    assert "[REDACTED]" in preview_aws

    spaced_aws = f"echo{' ' * 5000}{aws_key}"
    preview_spaced = _preview(spaced_aws, 160, rules=team_rules)
    assert "AKIA" not in preview_spaced
    assert "[REDACTED]" in preview_spaced

    boundary_cut_sk = f"Authorization: Bearer {'x' * 8161} sk-abcdefghijklmnopqrstuvwxyz123456"
    preview_boundary_sk = _preview(boundary_cut_sk, 160, rules=team_rules)
    assert "sk-" not in preview_boundary_sk
    assert "abcdef" not in preview_boundary_sk
    assert "[REDACTED]" in preview_boundary_sk

    boundary_cut_aws = f"Authorization: Bearer {'x' * 8161} {aws_key}"
    preview_boundary_aws = _preview(boundary_cut_aws, 160, rules=team_rules)
    assert "AKIA" not in preview_boundary_aws
    assert "[REDACTED]" in preview_boundary_aws

    oversized_bearer_cut_sk = f"Authorization: Bearer {'x' * 65505} sk-abcdefghijklmnopqrstuvwxyz123456"
    preview_oversized_sk = _preview(oversized_bearer_cut_sk, 160, rules=team_rules)
    assert preview_oversized_sk == "Authorization: Bearer"

    oversized_bearer_cut_aws = f"Authorization: Bearer {'x' * 65505} {aws_key}"
    preview_oversized_aws = _preview(oversized_bearer_cut_aws, 160, rules=team_rules)
    assert preview_oversized_aws == "Authorization: Bearer"


def test_fallback_summary_over_40_calls_shows_last_calls_and_trims_oldest_first(tmp_path) -> None:
    """F5: When a turn exceeds 40 calls, fallback summary shows the actual last calls (not 33-40) and trims oldest first."""

    manager = _manager(tmp_path)
    task = Task(
        task_id="child_over_40",
        parent_task_id="lead_root",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Audit 55 modules.",
    )
    manager.add_task(task, MessageHeader(from_agent_id="lead_1"), MessageMeta(), owner_person_id=None)

    messages = []
    for idx in range(1, 56):
        tid = f"tu_{idx}"
        messages.append(
            {
                "role": "assistant",
                "content": [
                    {"toolUse": {"toolUseId": tid, "name": "probe_step", "input": {"step": f"module_{idx:03d}"}}}
                ],
            }
        )
        messages.append(
            {
                "role": "user",
                "content": [
                    {"toolResult": {"toolUseId": tid, "status": "success", "content": [{"text": f"ok_{idx}"}]}}
                ],
            }
        )

    # Save turn_work_notes (which caps tool_calls at MAX_TOOL_CALLS_PER_NOTE=40 with tool_calls_not_shown=15).
    from custom_agents.turn_work_notes import tool_calls_from_messages

    all_calls = tool_calls_from_messages(messages)
    assert len(all_calls) == 55
    details = note_details(tool_calls=all_calls, sent=[], started_wait=False, ended_by=ENDED_BY_TOOL_LIMIT)
    assert len(details["tool_calls"]) == 40
    assert details["tool_calls_not_shown"] == 15
    manager.record_turn_work("child_over_40", details)

    handover = resolve_worker_limit_handover(
        collector=None,
        task=manager.get_task("child_over_40"),
        messages=messages,
        max_chars=1400,
    )
    assert "module_055" in handover
    assert "module_048" in handover
    assert "module_040" not in handover
    assert "module_033" not in handover

    # Tight budget trims oldest first so the very last call (module_055) always survives.
    tight = resolve_worker_limit_handover(
        collector=None,
        task=manager.get_task("child_over_40"),
        messages=messages,
        max_chars=320,
    )
    assert len(tight) <= 320
    assert "module_055" in tight
    assert "module_048" not in tight


def test_one_line_handover_formats_and_last_labelled_handover_survive_later_narration() -> None:
    """F6: One-line handovers (/, comma, space) and multi-line handovers are recognised, and the last labelled handover wins."""

    from custom_agents.worker_limit_handover import WORKER_HANDOVER_INSTRUCTION, extract_structured_handover

    assert "each on its own line" in WORKER_HANDOVER_INSTRUCTION

    for one_line in (
        "Found: leak in pool.py / Done: added repro / Left: patch close()",
        "Found: leak in pool.py/Done: added repro/Left: patch close()",
        "Found: leak in pool.py, Done: added repro, Left: patch close()",
        "Found: leak in pool.py Done: added repro Left: patch close()",
    ):
        assert is_structured_handover(one_line), f"Expected structured handover: {one_line}"
        extracted = extract_structured_handover(f"Quick update before next tool. {one_line}")
        assert extracted is not None
        assert extracted.startswith("Found: leak in pool.py")

    # Worker writes a one-line handover, then ordinary narration on a later call: handover must survive!
    collector = WorkerHandoverCollector()
    collector.mark_handover_requested()
    collector(
        message={
            "role": "assistant",
            "content": [{"text": "Found: bug in parser / Done: verified fix / Left: run tests"}],
        }
    )
    collector(
        message={
            "role": "assistant",
            "content": [{"text": "Running one last grep to be sure."}],
        }
    )
    handover, stray = collector.snapshot()
    assert handover == "Found: bug in parser / Done: verified fix / Left: run tests"
    assert stray == "Running one last grep to be sure."

    # Multiple labelled handovers in one message: keep the LAST labelled handover.
    multi = (
        "Found: first clue\nDone: first check\nLeft: check more\n\n"
        "Updated handover:\nFound: root cause in auth.py\nDone: wrote regression test\nLeft: verify lint"
    )
    extracted_last = extract_structured_handover(multi)
    assert extracted_last is not None
    assert extracted_last.startswith("Found: root cause in auth.py")
    assert "first clue" not in extracted_last

    # A second Found inside the same handover (repeated Found line or mid-line prose)
    # must never drop the first finding or Done section.
    repeated_found_lines = (
        "Found: the crash is in a.py line 10\n"
        "Found: config b.yaml is stale\n"
        "Done: ran tests\n"
        "Left: patch a.py"
    )
    assert extract_structured_handover(repeated_found_lines) == repeated_found_lines

    midline_found_in_done = (
        "Found: bug A in x\n"
        "Done: checked; found: nothing else\n"
        "Left: fix"
    )
    assert extract_structured_handover(midline_found_in_done) == midline_found_in_done

    midline_found_in_left = (
        "Found: 3 broken rows\n"
        "Done: parsed file\n"
        "Left: rerun the import, found: 2 flaky tests to check"
    )
    assert extract_structured_handover(midline_found_in_left) == midline_found_in_left

    # Inline 'left:' or 'done:' inside a finding must not prematurely split before a second Found line.
    left_prose_in_finding = (
        "Found: 3 retries left: none worked\n"
        "Found: config stale\n"
        "Done: ran tests\n"
        "Left: patch"
    )
    assert extract_structured_handover(left_prose_in_finding) == left_prose_in_finding

    done_prose_in_finding = (
        "Found: 3 retries done: none worked\n"
        "Found: config stale\n"
        "Done: ran tests\n"
        "Left: patch"
    )
    assert extract_structured_handover(done_prose_in_finding) == done_prose_in_finding

    # Two handovers where the second handover itself has two Found lines keeps both of its findings.
    multi_with_two_founds = (
        "Found: old guess\nDone: initial scan\nLeft: dig deeper\n\n"
        "Found: crash in a.py\nFound: stale b.yaml\nDone: ran unit tests\nLeft: patch a.py"
    )
    extracted_multi_two = extract_structured_handover(multi_with_two_founds)
    assert extracted_multi_two == (
        "Found: crash in a.py\nFound: stale b.yaml\nDone: ran unit tests\nLeft: patch a.py"
    )


def test_unread_guidance_preserves_found_done_and_left_for_near_limit_handover(tmp_path) -> None:
    """Attaching long unread guidance to a near-limit handover keeps Found, Done, Left, and the guidance note."""

    manager = _manager(tmp_path)
    task = Task(
        task_id="child_guidance_limit",
        parent_task_id="lead_root_guidance_limit",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Audit queue workers.",
    )
    manager.add_task(task, MessageHeader(from_agent_id="lead_1"), MessageMeta(), owner_person_id=None)

    left_marker = "Left: patch worker backoff and verify dead-letter queue [LEFT_MARKER]"
    done_marker = "Done: checked retry scheduler and ran 12 probes."
    long_guidance = "Prioritize the billing worker lock timeout first. " * 10  # 480 chars

    # Case 1: Near-limit handover (~1,374 chars) fits whole without guidance; with long guidance,
    # the guidance note shortens first so Found, Done, Left, and the note all survive.
    found_1374 = "Found: " + ("worker stall evidence " * 56)  # ~1,239 chars -> total ~1,355-1,374 chars
    handover_near_limit = f"{found_1374}\n{done_marker}\n{left_marker}"
    assert 1300 <= len(handover_near_limit) <= 1420

    collector = WorkerHandoverCollector()
    collector.mark_handover_requested()
    collector(message={"role": "assistant", "content": [{"text": handover_near_limit}]})

    without_guidance = resolve_worker_limit_handover(
        collector=collector,
        task=manager.get_task("child_guidance_limit"),
        max_chars=1500,
    )
    assert without_guidance == handover_near_limit

    with_guidance = resolve_worker_limit_handover(
        collector=collector,
        task=manager.get_task("child_guidance_limit"),
        unread_guidance=long_guidance,
        max_chars=1500,
    )
    assert len(with_guidance) <= 1500
    assert with_guidance.startswith("Found: worker stall evidence")
    assert done_marker in with_guidance
    assert left_marker in with_guidance
    assert "Unread guidance arrived after tool limit (not acted on):" in with_guidance
    assert "Prioritize the billing worker lock timeout" in with_guidance

    # Case 2: Handover right at the 1,500-char limit (1,490 chars) + long guidance:
    # Found is shortened while Done, Left, and the unread-guidance note all remain intact.
    found_tight = "Found: " + ("queue stall detail " * 72)
    handover_tight = f"{found_tight}\n{done_marker}\n{left_marker}"
    assert len(handover_tight) >= 1480
    tight_collector = WorkerHandoverCollector()
    tight_collector.mark_handover_requested()
    tight_collector(message={"role": "assistant", "content": [{"text": handover_tight}]})

    tight_resolved = resolve_worker_limit_handover(
        collector=tight_collector,
        task=manager.get_task("child_guidance_limit"),
        unread_guidance=long_guidance,
        max_chars=1500,
    )
    assert len(tight_resolved) <= 1500
    assert tight_resolved.startswith("Found: queue stall detail")
    assert done_marker in tight_resolved
    assert left_marker in tight_resolved
    assert "Unread guidance arrived after tool limit (not acted on):" in tight_resolved
    assert "Prioritize the billing worker lock timeout" in tight_resolved


@pytest.mark.asyncio
async def test_prepare_invocation_wires_turn_limit_for_non_delegated_partial_and_objective_work_turns(
    tmp_path,
) -> None:
    """Real _prepare_invocation passes TOOL_CALL_LIMIT_HANDLER_KEY for partial-limit and Objective work turns."""

    from custom_agents.sdk.strands.turn import _TurnState
    from custom_agents.sdk.strands.turn_tool_stop import invoke_with_tool_stop

    def _wire_lead_executor(sdk: Agent, *, static_limit: int, partial_limit: int | None):
        manager, _info, executor, _paused_calls = _make_worker_executor(tmp_path)
        executor.read_settings = lambda: SimpleNamespace(
            id="lead_1",
            name="Lead",
            team_id="team_1",
            named_agent_type="TeamArchitect",
            model_provider="openai",
            model_id="test-model",
            stream=True,
            reasoning_effort=None,
            reasoning_summary=None,
            litellm_api_mode=None,
            litellm_api_base=None,
            otel_enabled=False,
            otel_enable_traces=False,
            supports_image_input=False,
            is_team_lead=True,
            max_waits_per_task=5,
            debug={},
        )
        executor.model = lambda: sdk
        executor.tasks = replace(
            executor.tasks,
            read_runtime_resume_directive=lambda _tid: None,
            read_partial_tool_call_limit=lambda _tid: partial_limit,
        )
        executor.effects = replace(
            executor.effects,
            ensure_fresh_strands_agent_for_new_turn=lambda **_kw: None,
            reset_llm_conversation=lambda: None,
            refresh_skills_plugins=lambda: None,
            resolved_max_tool_calls_per_task=lambda: static_limit,
            consume_pending_proactive_guidance_message=AsyncMock(return_value=None),
            is_steering_hold_timed_out_locally=lambda _tid: False,
            build_lead_steering_context=AsyncMock(return_value=None),
            build_worker_intent_context=AsyncMock(return_value=None),
            emit_activity_event=lambda **_kw: None,
            resolve_telemetry_context=lambda **_kw: None,
        )
        executor._take_optional_strands_snapshot = lambda: None
        executor._terminal_reasoning_enabled = lambda: False
        executor._terminal_reasoning_model_diagnostics = lambda: {}
        return executor

    # 1. Non-delegated lead turn with partial_tool_call_limit=15 (static agent limit is 10).
    #    No WorkerHandoverCollector is attached; only _prepare_invocation's TOOL_CALL_LIMIT_HANDLER_KEY wires the limit.
    model_partial = _ParallelBatchModel([10, 4])
    sdk_partial = Agent(
        model=model_partial,
        tools=[probe_step],
        hooks=[RuntimeGuardrailsPlugin(max_tool_calls=10)],
        callback_handler=None,
    )
    executor_partial = _wire_lead_executor(sdk_partial, static_limit=10, partial_limit=15)
    partial_task = Task(
        task_id="lead_partial_limit_wiring",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Return best partial result.",
    )
    partial_turn = _TurnState(
        msg_content=partial_task,
        msg_header=MessageHeader(from_agent_id="user", to_routing_path="lead_1"),
        msg_meta=MessageMeta(conversation_id="conv_partial_limit_wiring"),
    )
    partial_turn.active_task_id = partial_task.task_id
    partial_turn.work_coordinator = None
    partial_turn.work_session = None
    partial_turn.turn_decision_model = StructuredAgentTurnDecision
    partial_turn.turn_decision_tool_name = StructuredAgentTurnDecision.__name__
    partial_turn.context_request = SimpleNamespace(incoming_content=partial_task)
    partial_turn.assembly = SimpleNamespace(prompt="Return best partial result.", sections=(), total_tokens=0)
    partial_turn.full_prompt = "Return best partial result."
    executor_partial._append_provider_prompt_suffix = lambda assembly, **_kw: assembly

    await executor_partial._prepare_invocation(partial_turn)
    assert partial_turn.worker_handover_collector is None

    # Run the real model invocation using ONLY what _prepare_invocation wired (no manual key setup).
    partial_invoke_kwargs = {"invocation_state": partial_turn.invoke_kwargs["invocation_state"]}
    await invoke_with_tool_stop(
        sdk_partial,
        partial_turn.full_prompt,
        tool_stop=ToolStop(agent_id="lead_1", task_id=partial_task.task_id),
        invoke_kwargs=partial_invoke_kwargs,
        callback_handler=partial_turn.callback_handler,
        logger=executor_partial.logger,
    )
    assert len(model_partial.seen_budget_warnings) == 1
    assert model_partial.seen_budget_warnings[0]["max_tool_calls"] == 15
    assert model_partial.seen_budget_warnings[0]["observed_tool_calls"] == 14
    assert model_partial.seen_budget_warnings[0]["warning_level"] == 90

    # 2. Non-delegated Objective work session turn with remaining_work_tool_calls=5 (static limit is 150).
    model_obj = _ParallelBatchModel([5])
    sdk_obj = Agent(
        model=model_obj,
        tools=[probe_step],
        hooks=[RuntimeGuardrailsPlugin(max_tool_calls=150)],
        callback_handler=None,
    )
    executor_obj = _wire_lead_executor(sdk_obj, static_limit=150, partial_limit=None)
    obj_task = Task(
        task_id="lead_obj_limit_wiring",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Execute Objective work slice.",
    )
    obj_turn = _TurnState(
        msg_content=obj_task,
        msg_header=MessageHeader(from_agent_id="scheduler", to_routing_path="lead_1"),
        msg_meta=MessageMeta(conversation_id="conv_obj_limit_wiring"),
    )
    obj_turn.active_task_id = obj_task.task_id
    obj_turn.work_session = SimpleNamespace(
        session_id="sess_limit_wiring",
        objective_id="obj_limit_wiring",
    )
    obj_turn.work_coordinator = SimpleNamespace(
        prompt_context=lambda _s: "Objective work slice context.",
        invocation_limits=lambda _s: None,
        remaining_work_tool_calls=lambda _s: 5,
    )
    obj_turn.turn_decision_model = StructuredAgentTurnDecision
    obj_turn.turn_decision_tool_name = StructuredAgentTurnDecision.__name__
    obj_turn.context_request = SimpleNamespace(incoming_content=obj_task)
    obj_turn.assembly = SimpleNamespace(prompt="Execute Objective work slice.", sections=(), total_tokens=0)
    obj_turn.full_prompt = "Execute Objective work slice."
    executor_obj._append_provider_prompt_suffix = lambda assembly, **_kw: assembly

    await executor_obj._prepare_invocation(obj_turn)
    assert obj_turn.worker_handover_collector is None

    obj_invoke_kwargs = {"invocation_state": obj_turn.invoke_kwargs["invocation_state"]}
    await invoke_with_tool_stop(
        sdk_obj,
        obj_turn.full_prompt,
        tool_stop=ToolStop(agent_id="lead_1", task_id=obj_task.task_id),
        invoke_kwargs=obj_invoke_kwargs,
        callback_handler=obj_turn.callback_handler,
        logger=executor_obj.logger,
    )
    assert len(model_obj.seen_budget_warnings) == 1
    assert model_obj.seen_budget_warnings[0]["max_tool_calls"] == 5
    assert model_obj.seen_budget_warnings[0]["observed_tool_calls"] == 5
    assert model_obj.seen_budget_warnings[0]["warning_level"] == 95


@pytest.mark.asyncio
async def test_finalize_objective_work_invocation_wires_checkpoint_handler_for_budget_warnings(
    tmp_path,
) -> None:
    """Real _finalize_objective_work_invocation replaces invocation_state's limit handler for the checkpoint pass."""

    from custom_agents.sdk.strands.turn import _finalize_objective_work_invocation
    from custom_agents.worker_limit_handover import TOOL_CALL_LIMIT_HANDLER_KEY
    from custom_messages.enums import ObjectiveWorkSessionStatus

    @tool
    def record_objective_work_checkpoint(summary: str) -> str:
        """Record a bounded Objective work checkpoint."""
        return f"checkpoint-saved:{summary}"

    class _CheckpointOnlyModel(_BaseScriptedModel):
        def __init__(self) -> None:
            self.step = 0
            self.seen_budget_warnings: list[dict[str, Any]] = []

        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            for msg in reversed(messages or []):
                if not isinstance(msg, dict) or msg.get("role") != "user":
                    continue
                for block in msg.get("content") or []:
                    tr = block.get("toolResult") if isinstance(block, dict) else None
                    if not isinstance(tr, dict):
                        continue
                    for item in tr.get("content") or []:
                        text = item.get("text") if isinstance(item, dict) else None
                        if isinstance(text, str) and "tool_call_budget_pressure" in text:
                            self.seen_budget_warnings.append(json.loads(text))
                break

            self.step += 1
            yield {"messageStart": {"role": "assistant"}}
            if self.step == 1:
                yield {
                    "contentBlockStart": {
                        "start": {
                            "toolUse": {
                                "toolUseId": "tu_ckpt_1",
                                "name": "record_objective_work_checkpoint",
                            }
                        }
                    }
                }
                yield {
                    "contentBlockDelta": {
                        "delta": {"toolUse": {"input": '{"summary": "saved OODA state"}'}}
                    }
                }
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "tool_use"}}
                return
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": "Checkpoint recorded."}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}

    manager = _manager(tmp_path)
    executor = _executor(manager, 5)
    model = _CheckpointOnlyModel()
    sdk = Agent(
        model=model,
        tools=[record_objective_work_checkpoint],
        hooks=[RuntimeGuardrailsPlugin(max_tool_calls=150)],
        callback_handler=None,
    )

    saved_checkpoint = SimpleNamespace(checkpoint_id="ckpt_wiring_1")
    session = SimpleNamespace(
        session_id="sess_ckpt_wiring",
        objective_id="obj_ckpt_wiring",
        owner_agent_id="lead_1",
        checkpoint_id=None,
        status=ObjectiveWorkSessionStatus.YIELD_REQUESTED,
        yield_reason="Tool budget slice reached.",
        budget=SimpleNamespace(checkpoint_reserve_tool_calls=1),
    )

    def _account_invocation(sess, **_kwargs):
        return sess

    coordinator = SimpleNamespace(
        account_invocation=_account_invocation,
        missing_required_skills=lambda _s: [],
        checkpoint_invocation_limits=lambda _s: None,
        objective_work_repository=SimpleNamespace(
            list_checkpoints=lambda _oid, owner_agent_id=None, limit=1: [saved_checkpoint]
        ),
        degraded_checkpoint=lambda _s, reason="": saved_checkpoint,
    )

    # Outer turn carried a much higher limit handler (max=100); the checkpoint-only pass
    # must replace TOOL_CALL_LIMIT_HANDLER_KEY with its own reserve=1 handler so the warning names 1.
    outer_limit_handler = ToolCallLimitCallbackHandler(max_tool_calls=100, raise_on_exceeded=False)
    task_msg = Task(
        task_id="lead_ckpt_limit_wiring",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Run objective work slice.",
    )
    outer_result = SimpleNamespace(stop_reason="end_turn", metrics=None)

    yield_task = await _finalize_objective_work_invocation(
        model=sdk,
        logger=executor.logger,
        coordinator=coordinator,
        runtime=executor.tasks.runtime,
        session=session,
        result=outer_result,
        invocation_started=0.0,
        invoke_kwargs={
            "invocation_state": {
                TOOL_CALL_LIMIT_HANDLER_KEY: outer_limit_handler,
            }
        },
        tool_call_limit_handler=outer_limit_handler,
        msg_content=task_msg,
        active_task_id=task_msg.task_id,
        tool_stop=ToolStop(agent_id="lead_1", task_id=task_msg.task_id),
    )

    assert yield_task is not None
    assert len(model.seen_budget_warnings) == 1
    assert model.seen_budget_warnings[0]["max_tool_calls"] == 1
    assert model.seen_budget_warnings[0]["observed_tool_calls"] == 1
    assert model.seen_budget_warnings[0]["warning_level"] == 95


@pytest.mark.asyncio
async def test_terminal_failure_wire_path_preserves_full_budget_handover_and_left_section(
    tmp_path, monkeypatch
) -> None:
    """F7: fail_task_after_turn_error -> run_fail_task -> send_task_error_response -> build_task_result_body keeps full handover including Left."""

    from custom_agents import protocol1_work
    from custom_agents.strands_agent import UniversalAgent
    from custom_agents.turn_failure_runtime import fail_task_after_turn_error

    manager = _manager(tmp_path)
    worker_task = Task(
        task_id="child_wire_f7",
        parent_task_id="lead_root_f7",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Run full migration audit.",
        errors=["Earlier transient warning before final tool-call limit."],
    )
    manager.add_task(
        worker_task,
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1"),
        MessageMeta(conversation_id="conv_f7"),
        owner_person_id=None,
    )
    info = manager.get_task_info("child_wire_f7")
    assert info is not None
    manager.update_main_task_state("child_wire_f7", ProgressState.IN_PROGRESS, "2027-01-01T00:00:00Z")

    # Build a full-budget handover (~1800 chars total with error prefix) ending in a clear Left marker.
    left_marker = "Left: verify final migration checksum [END_MARKER_F7]"
    found_body = "Found: " + ("detail " * 220)
    full_handover = f"{found_body}\nDone: audited schemas.\n{left_marker}"
    limit_err = ToolCallLimitExceeded(
        max_tool_calls=5,
        observed_tool_calls=6,
        tool_sequence=["shell"] * 6,
        last_attempted_tool="shell",
    )
    setattr(limit_err, "worker_handover", full_handover)

    sent_envelopes: list[Any] = []

    async def fake_send_outbound(_agent, *, message, routing_key, custody_token=None):
        sent_envelopes.append((message, routing_key, custody_token))

    monkeypatch.setattr(protocol1_work, "send_agent_outbound", fake_send_outbound)
    monkeypatch.setattr(
        "custom_agents.strands_agent.send_rejection_claim",
        AsyncMock(),
    )

    worker_agent = SimpleNamespace(
        id="worker_1",
        name="worker",
        team_id="team_1",
        named_agent_type="DevWorker",
        task_manager=manager,
        logger=logging.getLogger("test.f7"),
        named_agent_type_queue_map={"TeamLead": "team_1_TeamLead"},
        stores=SimpleNamespace(
            conversation_store=None,
            conversation_compactor=None,
            conversation_artifact_offloader=None,
            conversation_summary_generator=None,
        ),
        turn_execution=AgentTurnExecutionState(),
        strands_runtime=AgentStrandsRuntimeState(),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(agent_id_by_name={"TeamLead": "lead_1"}),
        notify_context_after_turn=AsyncMock(),
    )

    async def _send_error(task_request, msg_header, msg_meta, error_message, *, custody_token=None):
        await UniversalAgent.send_task_error_response(
            worker_agent,
            task_request,
            msg_header,
            msg_meta,
            error_message,
            custody_token=custody_token,
        )

    worker_agent.send_task_error_response = _send_error

    await fail_task_after_turn_error(worker_agent, "child_wire_f7", info, limit_err)

    assert len(sent_envelopes) == 1
    sent_task = sent_envelopes[0][0].msg_content
    assert isinstance(sent_task, Task)

    # Wire serialization (Protocol 1 task.result body) must preserve the ENTIRE handover including Left!
    wire_body = protocol1_work.build_task_result_body(
        task=sent_task,
        delivery_ref="del_f7",
        conversation_id="conv_f7",
        require_delivery_ref=False,
    )
    assert wire_body["outcome"]["state"] == "failed"
    wire_message = wire_body["outcome"]["failure"]["message"]
    assert len(wire_message) <= WORKER_PAUSED_DETAIL_MAX_CHARS
    assert "Found: detail" in wire_message
    assert "Done: audited schemas." in wire_message
    assert left_marker in wire_message
    # Must NOT have a duplicate timestamped copy prepended in front of the handover!
    assert not wire_message.startswith("2027-")
    assert not wire_message.startswith("Earlier transient warning")

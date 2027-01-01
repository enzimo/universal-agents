"""Tests for delegated worker tool-limit handover (A5)."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import replace
from types import SimpleNamespace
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

        assert collector.observed_tool_calls == expected_calls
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
    assert collector.observed_tool_calls == 14
    assert model.warnings_by_step == {}
    assert collector.handover_requested is False

    # Resume with a fresh invocation_state (no request_state carried over, matching invoke_with_tool_stop).
    resumed = await sdk.invoke_async(
        [{"interruptResponse": {"interruptId": paused.interrupts[0].id, "response": "approved"}}],
        invocation_state=dict(base_state),
    )
    assert resumed.stop_reason == "end_turn"
    assert collector.observed_tool_calls == 18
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



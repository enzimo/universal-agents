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
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_guidance_meta,
    use_gateway_key,
)
from tests.llm_turn_fixtures import turn_executor_for
from tests.task_work_support import strands_parts

LOGGER = logging.getLogger(__name__)
TASK = "task_guidance_durable_wait"
GUIDANCE = "Stop: do not apply the change; cancel it instead."
CANCELLED_PREFIX = "Tool call cancelled because new requester steering arrived"
CALLS: list[str] = []


@pytest.fixture(autouse=True)
def _clear_calls(monkeypatch: pytest.MonkeyPatch):
    CALLS.clear()
    use_gateway_key(monkeypatch)
    yield
    CALLS.clear()
    forget_task_context_keys()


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

    def __init__(self, steps: list[Step], *, structured_decision: Any = None) -> None:
        self.steps = steps
        self.inputs: list[str] = []
        self._structured_decision = structured_decision

    def update_config(self, **config: Any) -> None:
        pass

    def get_config(self) -> dict[str, Any]:
        return {"model_id": "scripted"}

    async def structured_output(self, *args: Any, **kwargs: Any):
        if self._structured_decision is None:
            raise AssertionError("No structured output call expected")
        yield {"output": self._structured_decision}

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.inputs.append(json.dumps(messages, default=str))
        step_index = len(self.inputs)
        assert step_index <= len(self.steps), (
            f"model called {step_index} times, only {len(self.steps)} scripted; last={messages[-1]!r}"
        )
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


def _seed_waiting_access_request(manager: TaskManager, *, request_id: str, task_id: str = TASK) -> None:
    """Persist a real WAITING access-request row so A3 missing-row recovery leaves the wait intact."""

    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        AccessRequestKind,
        AccessRequestStatus,
        AccessRequestV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )
    from storage.access_repository import AccessRepository

    AccessRepository(manager.storage_settings).create_request(
        AccessRequestV1(
            request_id=request_id,
            team_id="team-1",
            kind=AccessRequestKind.ACCESS,
            requester_agent_id="lead",
            requester_agent_type="TeamArchitect",
            person_id="user-1",
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="team-1/TeamArchitect"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
            level=AccessLevel.WRITE,
            reason="Wait for approval",
            task_id=task_id,
            status=AccessRequestStatus.WAITING,
            created_at_utc=datetime.now(timezone.utc),
        )
    )


async def _send_guidance(host: SimpleNamespace, text: str, *, key: str = "steer-1") -> None:
    steering = TaskSteering(
        steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
        target_task_id=TASK,
        conversation_id="conv-1",
        guidance_text=text,
        idempotency_key=key,
    )
    await handle_task_steering_message(
        host,
        steering,
        MessageHeader(from_agent_id="gateway"),
        signed_guidance_meta(
            steering,
            team_id=host.team_id,
            task_id=TASK,
            conversation_id="conv-1",
            person_id="user-1",
        ),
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
    """A3 / F11: mid-turn user guidance arriving while a task waits for approval is delivered to a real
    resumed Strands Agent (with RuntimeSteeringPlugin, AccessDecisionHook, ChangesFirstToolExecutor,
    DurableWaitStopHook, and real apply_change) before any resumed apply_change executes."""

    from access_control.changes import ChangeApproval, ChangeProposalV1
    from access_control.entities import PersonPrincipal
    from access_control.requests import AccessReviewChoice
    from custom_agents import access_request_runtime, access_runtime, change_approvals
    from custom_agents.access_runtime import AccessDecisionHook
    from custom_agents.context_engine.base import AssembledContext
    from custom_agents.default_tools import builtin_tool_catalog
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        GrantLifetime,
        GrantV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )
    from custom_tools.providers.changes import apply_change as real_apply_change
    from custom_tools.runtime_context import pending_durable_wait, set_agent_ref
    from storage.access_repository import AccessRepository
    from tests.broker_access_support import context_signer, context_verify_keys

    binary = Path(__file__).resolve().parents[1] / "target" / "debug" / "ua-cedar-authorizer"
    if not binary.is_file():
        pytest.skip("build ua-cedar-authorizer first (cargo build)")

    owner = PersonPrincipal("user-1", "team-1", ("owner",))
    applied_changes: list[str] = []

    class _RecordingAdapter:
        def describe(self, _agent: Any, change_id: str) -> ChangeProposalV1:
            return ChangeProposalV1(
                change_id=change_id,
                kind="runtime_settings",
                title=f"Apply {change_id}",
                summary=f"Apply {change_id}",
                effect=(f"Apply {change_id}",),
                plan_digest=f"sha256:{change_id}",
            )

        def apply(self, _agent: Any, change_id: str, approval: ChangeApproval) -> dict[str, Any]:
            applied_changes.append(change_id)
            return {"status": "applied", "change_id": change_id}

    monkeypatch.setenv("ACCESS_CONTEXT_VERIFY_KEYS", context_verify_keys())
    monkeypatch.setattr(change_approvals, "change_adapter", lambda _cid: _RecordingAdapter())
    access_runtime._runtime_access.cache_clear()

    manager, host = _runtime_host(tmp_path)
    storage = manager.storage_settings
    repo = AccessRepository(storage)
    signed = context_signer().issue(team_id="team-1", person_id=owner.person_id, person_roles=owner.roles)
    # Give TeamArchitect standard fn:changes access so real AccessDecisionHook allows apply_change.
    repo.create(
        GrantV1(
            grant_id="grant_lead_changes",
            team_id="team-1",
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="team-1/TeamArchitect"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:changes"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.UNTIL_REVOKED,
            for_person_id=owner.person_id,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=owner.person_id),
            created_at_utc=datetime.now(timezone.utc),
        )
    )
    host.is_team_lead = True
    host.access_role = "team_lead"
    host.authorization_config = {"enabled": True, "cedar_binary_path": str(binary)}
    host.instance_root = None
    info = manager.get_task_info(TASK)
    assert info is not None
    info.meta.gateway_context = SimpleNamespace(task_context=signed)

    wakes: list[Any] = []
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", wakes.append)
    catalog = builtin_tool_catalog()

    def _real_strands_agent(model: StepsModel) -> Agent:
        return Agent(
            model=model,
            tools=[real_apply_change],
            callback_handler=None,
            hooks=[RuntimeSteeringPlugin(host), AccessDecisionHook(host), DurableWaitStopHook()],
            tool_executor=ChangesFirstToolExecutor(catalog.record_kind, pauses_turn_of=catalog.pauses_turn),
        )

    # Turn 1: real Strands Agent calls real apply_change -> submits real Inbox request & pauses durably.
    turn1_model = StepsModel([[("apply_change", {"change_id": "chg-1", "reason": "Apply requested change"})]])
    sdk_turn1 = _real_strands_agent(turn1_model)
    host._strands_parts = strands_parts(sdk_turn1)
    host._strands_agent = sdk_turn1

    set_agent_ref(host)
    try:
        with task_work(TASK):
            await invoke_with_tool_stop(
                sdk_turn1,
                "Apply chg-1.",
                tool_stop=ToolStop(agent_id="lead", task_id=TASK),
                invoke_kwargs={},
                callback_handler=lambda **_: None,
                logger=LOGGER,
            )
            wait_req = pending_durable_wait()
    finally:
        set_agent_ref(None)
    assert wait_req is not None
    await durable_wait_runtime.pause_for_durable_wait(
        host, wait_request=wait_req, task=info.task, msg_meta=info.meta
    )
    assert manager.get_task_info(TASK).state == ProgressState.WAITING
    assert applied_changes == []

    # While waiting for approval, the user sends mid-turn guidance to cancel instead of applying.
    await _send_guidance(host, GUIDANCE, key="steer-during-wait")

    # Owner approves the change request -> real access_request_runtime resumes the task onto ACCEPTED.
    decided = access_runtime.runtime_requests(host).decide(
        wait_req.wait_id, owner, AccessReviewChoice.APPROVE, note="Approved if still needed."
    )
    assert await access_request_runtime._resume_waiting_task(host, decided) is True
    assert manager.get_task_info(TASK).state == ProgressState.ACCEPTED
    assert wakes == [host]

    # Turn 2 runs through real LLMTurnExecutor + REAL Strands Agent (with RuntimeSteeringPlugin,
    # AccessDecisionHook, ChangesFirstToolExecutor, DurableWaitStopHook, and real apply_change).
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
    turn2_model = StepsModel(
        [
            [
                (
                    "ModelAgentTurnDecision",
                    {
                        "actions": [
                            {
                                "action_type": "task_response",
                                "task": {"answer": "Skipped apply_change per user guidance."},
                            }
                        ]
                    },
                )
            ]
        ],
        structured_decision=decision,
    )
    sdk_turn2 = _real_strands_agent(turn2_model)
    host._strands_parts = strands_parts(sdk_turn2)
    host._strands_agent = sdk_turn2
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
    set_agent_ref(host)
    try:
        with task_work(TASK):
            result = await executor.process_llm_interaction(info.task, info.header, info.meta)
    finally:
        set_agent_ref(None)

    assert isinstance(result, Task) and result.answer == "Skipped apply_change per user guidance."
    assert len(turn2_model.inputs) == 1
    assert "chg-1" in turn2_model.inputs[0] and "Approved if still needed." in turn2_model.inputs[0]
    assert GUIDANCE in turn2_model.inputs[0]
    assert applied_changes == [], "real apply_change must never have applied chg-1 after user guidance cancelled it"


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
async def test_f1_proactive_guidance_consumed_before_durable_wait_is_not_replayed_after_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F1: proactive guidance read by Turn 1 before committing a durable wait is retired on the
    committed durable-wait boundary and is NOT replayed on resumed turns (in-process or post-restart),
    while guidance read by a turn that crashed before committing any boundary is still preserved."""

    from custom_agents.task_steering_runtime import (
        _saved_proactive_guidance,
        consume_pending_proactive_guidance_message,
    )
    from custom_tools.runtime_context import DurableWaitRequest

    manager, host = _runtime_host(tmp_path)
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", lambda _agent: None)
    await _send_guidance(host, "Use the concise summary format.", key="steer-before-wait")

    # Turn 1 reads the guidance (writes GUIDANCE_APPLIED_EVENT).
    read_turn1 = await consume_pending_proactive_guidance_message(host, TASK)
    assert "Use the concise summary format." in read_turn1

    # Before any durable wait or decision batch commits, a crash recovery still retains the guidance.
    pending_before_commit, _seen = _saved_proactive_guidance(manager.get_task_info(TASK))
    assert "steer-before-wait" in pending_before_commit

    # Turn 1 commits a durable wait (records DURABLE_WAIT_STARTED_EVENT) and pauses cleanly.
    _seed_waiting_access_request(manager, request_id="req-retire-guide")
    info = manager.get_task_info(TASK)
    await durable_wait_runtime.pause_for_durable_wait(
        host,
        wait_request=DurableWaitRequest(
            kind="access_request",
            wait_id="req-retire-guide",
            reason={"kind": "access_request", "access_request_id": "req-retire-guide"},
            tool_name="request_access",
        ),
        task=info.task,
        msg_meta=info.meta,
    )
    assert await paused_wait_resume.resume_from_note(
        host,
        task_id=TASK,
        kind="access_request",
        wait_id="req-retire-guide",
        note="Access granted.",
        history="Access granted.",
        history_details={"event": "access_request_resolved", "request_id": "req-retire-guide"},
    )

    # Fresh in-process Turn 2 clears _consumed_task_steering_ids -> guidance is NOT replayed!
    host._consumed_task_steering_ids.pop(TASK, None)
    assert await consume_pending_proactive_guidance_message(host, TASK) == ""

    # Simulate process restart: reload a brand-new TaskManager from the same SQLite DB -> still NOT replayed!
    restarted_manager = TaskManager(db_path=str(tmp_path / "tasks.db"))
    restarted_manager.set_owner_identity("lead", "Lead", "team-1", "TeamArchitect")
    restarted_manager.restore_runtime_state()
    pending_after_restart, _seen2 = _saved_proactive_guidance(restarted_manager.get_task_info(TASK))
    assert pending_after_restart == {}

    # Also verify timed_wait_started, timed_wait_refused_at_start, and timed_wait_deferred all retire read_by_turn.
    from custom_agents.timed_waits import (
        TIMED_WAIT_DEFERRED_EVENT,
        TIMED_WAIT_REFUSED_AT_START_EVENT,
        TIMED_WAIT_STARTED_EVENT,
    )

    for boundary_event in (
        TIMED_WAIT_STARTED_EVENT,
        TIMED_WAIT_REFUSED_AT_START_EVENT,
        TIMED_WAIT_DEFERRED_EVENT,
    ):
        key = f"steer-{boundary_event}"
        await _send_guidance(host, f"Guidance for {boundary_event}", key=key)
        assert f"Guidance for {boundary_event}" in await consume_pending_proactive_guidance_message(host, TASK)
        manager.append_history_entry(TASK, f"Committed {boundary_event}", details={"event": boundary_event})
        pending_now, _ = _saved_proactive_guidance(manager.get_task_info(TASK))
        assert key not in pending_now


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "step_calls",
    [
        [
            ("report", {"label": "before-wait"}),
            ("staged_apply_change", {"change_id": "chg-c44", "action": "wait"}),
        ],
        [
            ("staged_apply_change", {"change_id": "chg-c50-a", "action": "wait"}),
            ("staged_apply_change", {"change_id": "chg-c50-b", "action": "wait"}),
        ],
    ],
    ids=["ordinary_then_waiting", "two_waiting_calls"],
)
async def test_c44_guidance_cancelling_earlier_call_skips_waiting_call_in_same_step(
    tmp_path: Path, step_calls: list[tuple[str, dict[str, Any]]]
) -> None:
    """C44 / C50: whether guidance cancels an ordinary call before a waiting call OR cancels the
    first of two waiting calls in the same step, the subsequent waiting call is skipped (not run)
    so the turn does NOT pause before the model reads the guidance on the next model step."""

    from custom_agents.tool_step_results import NOT_RUN_GUIDANCE_TEXT
    from custom_tools.runtime_context import pending_durable_wait

    _manager, host = _runtime_host(tmp_path)
    await _send_guidance(host, GUIDANCE, key="steer-two-call-step")

    model = StepsModel(
        [
            step_calls,
            "Read guidance and skipped waiting.",
        ]
    )
    sdk_agent = _strands_agent(host, model)

    with task_work(TASK):
        result = await invoke_with_tool_stop(
            sdk_agent,
            "Run step with waiting call.",
            tool_stop=ToolStop(agent_id="lead", task_id=TASK),
            invoke_kwargs={},
            callback_handler=lambda **_: None,
            logger=LOGGER,
        )
        wait_req = pending_durable_wait()

    assert wait_req is None, "waiting call must NOT start after guidance cancelled an earlier call in the step"
    assert CALLS == [], "neither the cancelled call nor the skipped waiting call may execute"
    assert len(model.inputs) == 2
    assert CANCELLED_PREFIX in model.inputs[1]
    assert GUIDANCE in model.inputs[1]
    assert NOT_RUN_GUIDANCE_TEXT in model.inputs[1]
    assert "Read guidance and skipped waiting." in str(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("with_start_notes", [True, False], ids=["with_start_notes", "without_start_notes"])
async def test_c51_deferred_timed_wait_writes_boundary_event_and_retires_guidance_with_or_without_start_notes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_start_notes: bool
) -> None:
    """C51(a): deferring a timed wait behind an existing blocker writes TIMED_WAIT_DEFERRED_EVENT
    and retires consumed proactive guidance whether the turn had start_notes or not."""

    from custom_agents.task_runtime_state import TurnStartNotes
    from custom_agents.task_steering_runtime import (
        _saved_proactive_guidance,
        consume_pending_proactive_guidance_message,
    )
    from custom_agents.timed_waits import TIMED_WAIT_DEFERRED_EVENT
    from custom_tools.runtime_context import DurableWaitRequest

    manager, host = _runtime_host(tmp_path)
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", lambda _a: None)

    # Seed an existing access_request blocker so pause_for_durable_wait(timed_wait) takes the defer branch.
    _seed_waiting_access_request(manager, request_id="req-existing")
    manager.task_state.human_interaction_blockers[TASK] = {
        "kind": "access_request",
        "wait_id": "req-existing",
        "access_request_id": "req-existing",
    }
    manager._persist_runtime_state()

    # Turn consumes proactive guidance before attempting a timed wait.
    await _send_guidance(host, "Defer cleanly without replaying this guidance.", key="steer-defer")
    assert "Defer cleanly" in await consume_pending_proactive_guidance_message(host, TASK)

    start_notes = None
    if with_start_notes:
        manager.append_runtime_resume_directive(TASK, "Earlier resume note.")
        start_notes = TurnStartNotes(TASK, resume_directive="Earlier resume note.")

    info = manager.get_task_info(TASK)
    await durable_wait_runtime.pause_for_durable_wait(
        host,
        wait_request=DurableWaitRequest(
            kind="timed_wait",
            wait_id="tw-defer-c51",
            reason={"kind": "timed_wait", "wait_id": "tw-defer-c51", "duration_seconds": 300, "reason": "Wait"},
            tool_name="wait",
        ),
        task=info.task,
        msg_meta=info.meta,
        start_notes=start_notes,
    )

    updated = manager.get_task_info(TASK)
    assert updated is not None and updated.state == ProgressState.WAITING
    assert any(
        isinstance(entry.details, dict) and entry.details.get("event") == TIMED_WAIT_DEFERRED_EVENT
        for entry in updated.task.execution_history
    ), "TIMED_WAIT_DEFERRED_EVENT must be written regardless of start_notes"
    pending_after, _ = _saved_proactive_guidance(updated)
    assert "steer-defer" not in pending_after
    host._consumed_task_steering_ids.pop(TASK, None)
    assert await consume_pending_proactive_guidance_message(host, TASK) == ""


@pytest.mark.asyncio
async def test_f12_concurrent_sibling_guidance_consumption_writes_single_applied_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F12: two concurrent sibling tool calls calling consume_pending_proactive_guidance_message
    race safely: exactly one receives the guidance and exactly one GUIDANCE_APPLIED_EVENT is written."""

    import asyncio

    from custom_agents import task_steering_runtime
    from custom_agents.task_steering_runtime import (
        GUIDANCE_APPLIED_EVENT,
        consume_pending_proactive_guidance_message,
    )

    manager, host = _runtime_host(tmp_path)
    await _send_guidance(host, "Stop sibling tools now.", key="steer-concurrent")

    original_guidance_block = task_steering_runtime._guidance_block

    async def slow_guidance_block(agent: Any, task_id: str, guidance: list[TaskSteering], openable: frozenset[str]) -> str:
        await asyncio.sleep(0.02)
        return await original_guidance_block(agent, task_id, guidance, openable)

    monkeypatch.setattr(task_steering_runtime, "_guidance_block", slow_guidance_block)

    res1, res2 = await asyncio.gather(
        consume_pending_proactive_guidance_message(host, TASK),
        consume_pending_proactive_guidance_message(host, TASK),
    )
    non_empty = [r for r in (res1, res2) if r]
    assert len(non_empty) == 1
    assert "Stop sibling tools now." in non_empty[0]

    info = manager.get_task_info(TASK)
    assert info is not None
    applied_events = [
        e for e in info.task.execution_history
        if isinstance(e.details, dict)
        and e.details.get("event") == GUIDANCE_APPLIED_EVENT
        and e.details.get("dedupe_key") == "steer-concurrent"
    ]
    assert len(applied_events) == 1

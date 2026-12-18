"""Phase 4 Step 5 (A3): Worker safe-point hold, task.account, local-only timeout continuation, and steering_seen receipts.

Covers acceptance criterion A3 plus settled critiques C02, C04, C05, C09, C13, C27, C28:
1. Hold arriving during an active model call emits ONLY task.account(immediate) (never premature idle
   safe_point), then pauses at the post-call pre-commit safe point, emits task.account(safe_point),
   and re-invokes on guidance without committing the pre-guidance decision (A3, C28).
2. In-flight tool finishes untouched while a subsequent outward tool is cancelled BEFORE
   AccessDecisionHook (real Cedar one-time grant stays unspent!), and cross-thread release wakes the
   safe-point wait so the outward tool then runs and consumes the grant (A3, C09).
3. CG-1 extension refresh extends local deadline without duplicating accounts; late CG-1 refresh
   arriving AFTER guidance/release is rejected as 'stale_hold' (in memory and after restart rebuild)
   and never re-holds the worker (A3, CG-1, C04, C27).
4. Local hold deadline expiry wakes queued held tasks automatically, records 'Hold ended without word'
   (STEERING_HOLD_TIMED_OUT_LOCALLY_EVENT), injects the notice into the turn prompt, allows local
   read-only tools, and continues holding outward actions until release/guidance (A3, C13).
5. Worker restart recovery (_transition_recovered_tasks) rebuilds active holds and closed sessions
   from history so next_ready_task skips held tasks until released, and task terminalization prunes
   every per-task entry from WorkerHoldRegistry (A3, C05, C28).
6. C02: Worker with mid_turn_steering disabled still accepts and delivers session guidance (including
   via RuntimeSteeringPlugin), and a worker waiting on its own question receives person_as_is as
   guidance without answering its own waiting question.
7. End-to-end task.progress(steering_seen=...) receipt -> team_services custody/steering ingestion
   -> updates reached count and emits signed ledger.fact(steering_seen) (A3).
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections import deque
from dataclasses import fields
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, cast
from unittest.mock import AsyncMock

import pytest
from strands.hooks import (
    AfterToolCallEvent,
    BeforeModelCallEvent,
    BeforeToolCallEvent,
    HookRegistry,
)

from access_catalog.catalog import load_catalog
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService
from access_control.entities import PersonPrincipal
from custom_agents.access_runtime import AccessDecisionHook
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.protocol1_control_work import (
    STEERING_HOLD_APPLIED_EVENT,
    STEERING_RELEASE_APPLIED_EVENT,
    DecodedTaskSteer,
    apply_protocol1_task_steer,
    register_task_steering_hooks,
)
from custom_agents.protocol1_work import AgentProtocol1WorkBridge
from custom_agents.runtime_recovery import _transition_recovered_tasks
from custom_agents.sdk.strands.turn import LLMTurnExecutor
from custom_agents.sdk.strands.turn_ports import (
    TurnRuntimeEffects,
    TurnRuntimeSettings,
    TurnTaskOperations,
)
from custom_agents.structured_llm_messages import (
    StructuredAgentTurnDecision,
    StructuredTaskPayload,
    TaskResponseAction,
)
from custom_agents.task_operation_runtime import TaskOperationRuntime
from custom_agents.task_queue_safety import next_ready_task
from custom_agents.task_steering_runtime import (
    RuntimeSteeringPlugin,
    _discard_task_steering_memory,
    consume_pending_proactive_guidance_message,
    register_protocol1_steering_hooks,
)
from custom_agents.thread_records import (
    DEFAULT_THREAD_TOPOLOGY,
    TaskThreadRecordRow,
    ThreadRecordChanges,
)
from custom_agents.worker_steering_hold import (
    HOLD_ENDED_WITHOUT_WORD_NOTE,
    STEERING_HOLD_TIMED_OUT_LOCALLY_EVENT,
    WorkerHoldRegistry,
    WorkerSteeringHoldPlugin,
    attach_hold_registry_to_task_manager,
    get_worker_hold_registry,
    wait_for_steering_hold_before_commit,
)
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    GrantLifetime,
    GrantStatus,
    GrantV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import RuntimeSnapshotV3
from custom_messages.contracts.task_v1 import Task, TaskHistoryEntry
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    TaskHistoryImportance,
    TaskHistoryType,
)
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver, verify_frame
from custom_tools.runtime_context import task_work
from custom_tools.tool_stop import ToolStop
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from storage.access_repository import AccessRepository
from storage.config import (
    SqliteStorageSettings,
    StorageSettings,
    resolve_storage_settings,
)
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission
from storage.runtime_state_repository import create_runtime_state_repository
from storage.team_custody_repository import TeamCustodyRepository
from tests import message_contract_support as fixtures
from tests import test_runtime_owner_boundaries as _turn_boundary_helpers
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_task_token,
    use_broker_authority_verifier,
)
from tests.test_protocol1_durable_receiver import INSTALLATION, TEAM
from tests.test_protocol1_trust_kernel import example_identity


class _MutableClock:
    def __init__(self, start: Optional[datetime] = None) -> None:
        self.now = start or datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> datetime:
        self.now = self.now + timedelta(seconds=seconds)
        return self.now


class _SpyBridge:
    def __init__(self, clock: Any = None) -> None:
        self._clock = clock
        self.accounts: list[dict[str, Any]] = []
        self.progress: list[dict[str, Any]] = []

    async def send_task_account(self, **kwargs: Any) -> Any:
        self.accounts.append(dict(kwargs))
        return SimpleNamespace(published=True)

    async def send_task_progress(self, **kwargs: Any) -> Any:
        self.progress.append(dict(kwargs))
        return SimpleNamespace(published=True)


class _MiniTaskManager:
    def __init__(self, task_infos: dict[str, Any]) -> None:
        self._tasks = dict(task_infos)
        self.operations_runtime = TaskOperationRuntime()
        self.task_state = SimpleNamespace(
            task_queue=deque(task_infos.keys()),
            human_interaction_blockers={},
        )
        self._terminal_callbacks: list[Any] = []
        self.logger = logging.getLogger("test.a3.tm")

    def get_task_info(self, task_id: str) -> Any:
        return self._tasks.get(task_id)

    def get_locally_executable_task_infos(self) -> list[Any]:
        return list(self._tasks.values())

    def is_locally_executable_task(self, task_id: str) -> bool:
        return task_id in self._tasks

    def is_runnable_state(self, state: ProgressState) -> bool:
        return state in {ProgressState.ACCEPTED, ProgressState.IN_PROGRESS, ProgressState.RETRYING}

    def is_blocked_state(self, state: ProgressState) -> bool:
        return state in {ProgressState.WAITING, ProgressState.PAUSED}

    def is_executing_state(self, state: ProgressState) -> bool:
        return state in {ProgressState.IN_PROGRESS, ProgressState.RETRYING}

    def is_terminal_state(self, state: ProgressState) -> bool:
        return state in {ProgressState.COMPLETED, ProgressState.CANCELLED, ProgressState.FAILED}

    def can_start_new_task(self) -> bool:
        return True

    def get_pending_recoverable_pause(self, _task_id: str) -> Any:
        return None

    @property
    def runtime_operations_coordinator(self) -> Any:
        return SimpleNamespace(get_active_runtime_lease=lambda _task_id: None)

    @property
    def plan_coordinator(self) -> Any:
        return SimpleNamespace(
            is_plan_execution_root_active=lambda _task_id: False,
            is_final_review_pending=lambda _task_id: False,
        )

    @property
    def runtime_snapshot_coordinator(self) -> Any:
        return SimpleNamespace(_persist_runtime_state=lambda *_a, **_k: None)

    def has_pending_subtasks(self, _task_id: str) -> bool:
        return False

    def is_waiting_on_task_query(self, _task_id: str) -> bool:
        return False

    def enqueue_task(self, task_id: str) -> None:
        if task_id not in self.task_state.task_queue:
            self.task_state.task_queue.append(task_id)

    def check_queue_backlog_warning(self) -> None:
        return None

    def add_task_terminal_callback(self, cb: Any) -> None:
        if cb not in self._terminal_callbacks:
            self._terminal_callbacks.append(cb)

    def mark_terminal(self, task_id: str, state: ProgressState = ProgressState.COMPLETED) -> None:
        info = self._tasks.get(task_id)
        if info is not None:
            info.state = state
        ts = datetime.now(timezone.utc).isoformat()
        for cb in list(self._terminal_callbacks):
            cb(task_id, state, ts)

    def append_history_entry(
        self,
        task_id: str,
        summary: str,
        *,
        entry_type: TaskHistoryType = TaskHistoryType.TASK_EVENT,
        importance: TaskHistoryImportance = TaskHistoryImportance.NORMAL,
        details: Optional[dict[str, Any]] = None,
        timestamp: Optional[str] = None,
    ) -> Optional[TaskHistoryEntry]:
        info = self._tasks.get(task_id)
        if info is None:
            return None
        entry = TaskHistoryEntry(
            entry_type=entry_type,
            importance=importance,
            summary=summary,
            details=dict(details or {}),
            timestamp=timestamp or datetime.now(timezone.utc).isoformat(),
        )
        info.task.execution_history.append(entry)
        return entry


def _make_subtask_info(
    task_id: str = "sub_1",
    *,
    parent_task_id: Optional[str] = "root_1",
    state: ProgressState = ProgressState.ACCEPTED,
    custody_token: int = 2,
    problem: str = "Draft Q4 analysis",
) -> Any:
    task = Task(
        task_id=task_id,
        parent_task_id=parent_task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement=problem,
        task_state=[(state, "2026-12-06T12:00:00Z")],
    )
    return SimpleNamespace(
        task=task,
        state=state,
        header=MessageHeader(
            from_agent_id="lead_1",
            to_agent_id="worker_1",
            response_routing_key="lead_1",
        ),
        meta=MessageMeta(conversation_id="conv_1"),
        custody_token=custody_token,
        awaiting_custody=False,
    )


def _make_worker_agent(
    task_infos: dict[str, Any],
    *,
    clock: Any = None,
    mid_turn_enabled: bool = True,
) -> tuple[Any, _SpyBridge, _MiniTaskManager]:
    tm = _MiniTaskManager(task_infos)
    bridge = _SpyBridge(clock=clock)
    agent = SimpleNamespace(
        id="worker_1",
        name="Researcher-1",
        team_id=TEAM,
        is_team_lead=False,
        named_agent_type="Researcher",
        task_manager=tm,
        protocol1=AgentProtocol1Collaborators(work_bridge=bridge),
        turn_execution=AgentTurnExecutionState(
            pending_proactive_task_steering={},
            processed_task_steering_ids=set(),
            consumed_task_steering_ids={},
            interrupted_turn_sessions={},
            pending_interrupt_responses={},
        ),
        _guidance_pass_on_failures={},
        mid_turn_steering={"enabled": mid_turn_enabled, "apply_proactive_guidance_before_tools": True},
        paused=False,
        should_exit=asyncio.Event(),
        pending_work=AgentPendingWorkState(
            requested=False,
            task=None,
        ),
        logger=logging.getLogger("test.a3.worker"),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    return agent, bridge, tm


def _find_cedar_binary() -> Optional[Path]:
    root = Path(__file__).resolve().parents[1]
    candidates = [
        root / "target" / "debug" / "ua-cedar-authorizer",
        root.parent / "universal-agents" / "target" / "debug" / "ua-cedar-authorizer",
        root.parent / "ua-scratch" / "release-target" / "debug" / "ua-cedar-authorizer",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


@pytest.mark.asyncio
async def test_a3_hold_during_active_model_call_emits_only_immediate_then_pauses_at_safe_point_and_reinvokes_on_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A3 + C28: Mid-model-call hold sends immediate only, pauses before commit with safe_point, and re-invokes on guidance."""

    monkeypatch.setattr("custom_agents.pending_work_runtime.schedule_pending_work", lambda _a: None)
    sub_info = _make_subtask_info("sub_mid", state=ProgressState.IN_PROGRESS)
    worker, bridge, tm = _make_worker_agent({"sub_mid": sub_info})
    registry = attach_hold_registry_to_task_manager(worker)

    model_entered = asyncio.Event()
    release_model_call_1 = asyncio.Event()
    prompts: list[str] = []
    committed: list[dict[str, Any]] = []

    decision_1 = StructuredAgentTurnDecision(
        actions=[
            TaskResponseAction(
                task=StructuredTaskPayload(
                    task_type=MessageMetaType.RESPONSE,
                    answer="Stale answer before steering",
                )
            )
        ]
    )
    decision_2 = StructuredAgentTurnDecision(
        actions=[
            TaskResponseAction(
                task=StructuredTaskPayload(
                    task_type=MessageMetaType.RESPONSE,
                    answer="Updated Q4 US answer after steering",
                )
            )
        ]
    )

    async def invoke(prompt: str, **_kwargs: Any) -> Any:
        prompts.append(prompt)
        if len(prompts) == 1:
            model_entered.set()
            await release_model_call_1.wait()
            return SimpleNamespace(structured_output=decision_1)
        return SimpleNamespace(structured_output=decision_2)

    async def publish_result(**kwargs: Any) -> Task:
        committed.append(kwargs)
        return Task(
            task_id="sub_mid",
            parent_task_id="root_1",
            task_type=MessageMetaType.RESPONSE,
            answer=str(kwargs["decision"].actions[0].task.answer),
        )

    _unexpected: Any = getattr(_turn_boundary_helpers, "unexpected")
    _bind_async: Any = getattr(_turn_boundary_helpers, "bind_async_operations")
    effects: dict[str, Any] = {item.name: _unexpected(item.name) for item in fields(TurnRuntimeEffects)}
    effects.update(
        refresh_runtime_llm_selection=lambda: None,
        history_task_id_for_content=lambda content: content.task_id,
        set_active_execution_context=lambda tid: ToolStop(agent_id="worker_1", task_id=tid),
        select_turn_model=lambda _tid: None,
        clear_active_execution_context=lambda: None,
        ensure_fresh_strands_agent_for_new_turn=lambda **_kw: False,
        reset_llm_conversation=lambda: None,
        refresh_skills_plugins=lambda: None,
        resolved_max_tool_calls_per_task=lambda: None,
        consume_pending_proactive_guidance_message=lambda tid: consume_pending_proactive_guidance_message(worker, tid),
        raise_if_stop_requested=lambda _tid: None,
        transform_result=lambda _c, res: res,
        record_tool_result_budget_events=lambda **_kw: None,
        record_model_invocation_success=lambda **_kw: None,
        turn_decision_from_structured_output=lambda output: output,
        execute_turn_decision_outbox=publish_result,
        emit_activity_event=lambda **_kw: None,
        mark_steering_turn_active=lambda tid: registry.mark_turn_active(tid) if tid else None,
        mark_steering_turn_ended=lambda tid: registry.mark_turn_ended(tid) if tid else None,
        is_steering_hold_timed_out_locally=lambda tid: registry.is_timed_out_locally(tid) if tid else False,
        wait_for_steering_hold_before_commit=lambda tid, **kw: wait_for_steering_hold_before_commit(
            worker, tid, poll_stop=kw.get("poll_stop")
        ),
        build_lead_steering_context=AsyncMock(return_value=None),
        build_worker_intent_context=AsyncMock(return_value=None),
        refresh_shared_work_count=AsyncMock(return_value=None),
        emit_telemetry_turn=lambda _rec: None,
        resolve_telemetry_context=lambda **_kw: None,
        telemetry_capture_settings=None,
    )
    tasks_ops: dict[str, Any] = {item.name: _unexpected(item.name) for item in fields(TurnTaskOperations)}
    tasks_ops.update(
        runtime=tm.operations_runtime,
        objective_work_coordinator=None,
        is_isolated_recovery_task=lambda _tid: False,
        is_plan_step_task=lambda _tid: False,
        read_runtime_resume_directive=lambda _tid: None,
        read_partial_tool_call_limit=lambda _tid: None,
    )
    settings = TurnRuntimeSettings(
        id="worker_1",
        name="Researcher-1",
        team_id=TEAM,
        named_agent_type="Researcher",
        model_provider="openai",
        model_id="test",
        system_prompt="",
        context_engine={"strands_state_snapshots": {"enabled": False}},
        debug={},
        inner_loop_context={},
        instance_config_path=None,
        workspace_dir=None,
        instance_root=None,
        is_team_lead=False,
        llm_override_path=None,
        litellm_api_base=None,
        litellm_api_mode="chat_completions",
        reasoning_effort=None,
        reasoning_summary=None,
        stream=False,
        supports_image_input=False,
        otel_enabled=False,
        otel_enable_traces=False,
    )
    from custom_agents.context_engine import AssembledContext

    context = SimpleNamespace(
        assemble=lambda request: AssembledContext(
            sections=[],
            prompt=request.incoming_message_json,
            char_count=len(request.incoming_message_json),
            estimated_tokens=10,
            source_lengths=[],
        ),
        estimate_tokens=lambda text: len(text) // 4,
        post_invocation=lambda **_kw: None,
    )
    executor = LLMTurnExecutor(
        settings=lambda: settings,
        model=lambda: cast(Any, SimpleNamespace(invoke_async=invoke, messages=[])),
        context=lambda: cast(Any, context),
        debug_dump=lambda: None,
        logger=logging.getLogger("test.a3.turn"),
        tasks=TurnTaskOperations(**tasks_ops),
        effects=TurnRuntimeEffects(**_bind_async(TurnRuntimeEffects, effects)),
    )

    register_protocol1_steering_hooks()
    turn_task = asyncio.create_task(
        executor.process_llm_interaction(sub_info.task, sub_info.header, sub_info.meta)
    )
    await asyncio.wait_for(model_entered.wait(), timeout=2.0)
    assert registry.is_turn_active("sub_mid") is True

    # Hold arrives mid-model-call -> ONLY immediate account is sent (no false idle safe_point!).
    now = datetime.now(timezone.utc)
    hold_res = await apply_protocol1_task_steer(
        worker,
        task_info=sub_info,
        decoded=DecodedTaskSteer(
            task_id="sub_mid",
            steer_id="hold:ps_mid:sub_mid",
            person_steering_id="ps_mid",
            action_type="hold",
            guidance_source=None,
            guidance_text=None,
            attachments=(),
            replied_message=None,
            sender_agent_id=None,
            sender_runtime="team-services-1",
            sender_is_team_services=True,
            sender_is_lead=False,
            expires_at=now + timedelta(seconds=60),
            issued_at=now,
        ),
        blob_store=None,
    )
    assert hold_res == "hold_recorded"
    assert [a["stage_type"] for a in bridge.accounts] == ["immediate"]

    # Model call 1 finishes, but pre-commit hold wait emits safe_point and pauses WITHOUT committing!
    release_model_call_1.set()
    for _ in range(40):
        if len(bridge.accounts) >= 2:
            break
        await asyncio.sleep(0.02)
    assert [a["stage_type"] for a in bridge.accounts] == ["immediate", "safe_point"]
    assert committed == []
    assert not turn_task.done()

    # Lead sends guidance -> unblocks safe-point wait, re-invokes model with steering, and commits updated answer!
    guid_res = await apply_protocol1_task_steer(
        worker,
        task_info=sub_info,
        decoded=DecodedTaskSteer(
            task_id="sub_mid",
            steer_id="decide:ps_mid:sub_mid",
            person_steering_id="ps_mid",
            action_type="guidance",
            guidance_source="lead",
            guidance_text="Switch strictly to Q4 US revenue.",
            attachments=(),
            replied_message=None,
            sender_agent_id="lead_1",
            sender_runtime="lead-host-1",
            sender_is_team_services=False,
            sender_is_lead=True,
            expires_at=now + timedelta(seconds=300),
            issued_at=now + timedelta(seconds=5),
        ),
        blob_store=None,
    )
    assert guid_res == "guidance_applied"
    assert bridge.progress[-1]["steering_seen"] == "decide:ps_mid:sub_mid"

    final_response = await asyncio.wait_for(turn_task, timeout=2.0)
    assert isinstance(final_response, Task)
    assert len(prompts) == 2
    assert "Switch strictly to Q4 US revenue." in prompts[1]
    assert len(committed) == 1
    assert final_response.answer == "Updated Q4 US answer after steering"
    assert registry.is_turn_active("sub_mid") is False


@pytest.mark.asyncio
async def test_a3_in_flight_tool_finishes_and_outward_tool_held_before_access_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A3 + C09: In-flight tool finishes untouched; held outward tool cancels BEFORE AccessDecisionHook (zero one-time grants spent); cross-thread release unblocks."""

    monkeypatch.setattr("custom_agents.pending_work_runtime.schedule_pending_work", lambda _a: None)
    forget_task_context_keys()
    use_broker_authority_verifier()
    storage = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}}
    )
    owner = PersonPrincipal("user-1", TEAM, ("admin",))
    repo = AccessRepository(storage)
    cedar_bin = _find_cedar_binary()
    service: Optional[AccessService] = None
    if cedar_bin is not None:
        service = AccessService(
            store=repo,
            catalog=load_catalog(None),
            cedar=CedarAccessClient(binary=str(cedar_bin)),
            team_id=TEAM,
        )
    try:
        # Issue ONE-TIME write grant for fn:publishing to worker + person in real SQLite AccessRepository.
        now_dt = datetime.now(timezone.utc)
        now_iso = format_timestamp(now_dt)
        owner_subject = SubjectRefV1(kind=SubjectKind.USER, id=owner.person_id)
        one_time_grant = GrantV1(
            grant_id="grant_once_pub",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:publishing"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            uses_remaining=1,
            for_person_id=owner.person_id,
            task_id="req_cedar",
            granted_by=owner_subject,
            created_at_utc=now_iso,
            reason="One-time publish grant for test",
        )
        repo.create(one_time_grant)
        person_grant = GrantV1(
            grant_id="grant_person_pub",
            team_id=TEAM,
            subject=owner_subject,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:publishing"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.UNTIL_REVOKED,
            granted_by=owner_subject,
            created_at_utc=now_iso,
            reason="Person holds publishing",
        )
        repo.create(person_grant)

        if service is None:
            # When ua-cedar-authorizer binary is absent, wire AccessDecisionHook's decision helper
            # to consume the real SQLite one-time grant whenever AccessDecisionHook actually runs.
            import custom_agents.access_runtime as access_rt

            def _stub_decide_call_outcome(
                _agent: Any,
                function: str,
                _arguments: Any = None,
                **_kw: Any,
            ) -> Any:
                if function == "publish_single_page_site":
                    repo.consume_all(["grant_once_pub"], at=datetime.now(timezone.utc))
                return None

            monkeypatch.setattr(access_rt, "_decide_call_outcome", _stub_decide_call_outcome)

        signed_ctx = signed_task_token(
            owner.person_id,
            team_id=TEAM,
            roles=("admin",),
            root_task_id="root_cedar",
            request_id="req_cedar",
        )
        sub_info = _make_subtask_info("sub_cedar", parent_task_id="root_cedar", state=ProgressState.IN_PROGRESS)
        sub_info.meta = SimpleNamespace(
            gateway_context=SimpleNamespace(task_context=signed_ctx),
            conversation_id="conv_cedar",
        )
        tm = _MiniTaskManager({"sub_cedar": sub_info})
        tm.storage_settings = storage  # type: ignore[attr-defined]
        tm.current_task_id = "sub_cedar"  # type: ignore[attr-defined]
        tm.add_task_release_callback = lambda _cb: None  # type: ignore[attr-defined]
        bridge = _SpyBridge()
        worker = SimpleNamespace(
            id="agent-WebResearchAgent",
            named_agent_type="WebResearchAgent",
            team_id=TEAM,
            is_team_lead=False,
            access_role="worker",
            authorization_config=(
                {"enabled": True, "cedar_binary_path": str(cedar_bin)}
                if cedar_bin is not None
                else {"enabled": True}
            ),
            task_manager=tm,
            instance_root=None,
            protocol1=AgentProtocol1Collaborators(work_bridge=bridge),
            turn_execution=AgentTurnExecutionState(
                pending_proactive_task_steering={},
                processed_task_steering_ids=set(),
            ),
            worker_pool_state=AgentWorkerPoolState(),
            runtime_housekeeping=AgentRuntimeHousekeepingState(),
        )

        hooks = HookRegistry()
        hold_plugin = WorkerSteeringHoldPlugin(worker)
        access_hook = AccessDecisionHook(worker)
        hold_plugin.register_hooks(hooks)
        access_hook.register_hooks(hooks)
        registry = get_worker_hold_registry(worker)
        registry.mark_turn_active("sub_cedar")

        dummy_strands: Any = SimpleNamespace()
        register_protocol1_steering_hooks()
        with task_work("sub_cedar"):
            # 1. Start an in-flight local read tool (file_read).
            read_ev = BeforeToolCallEvent(
                agent=dummy_strands,
                selected_tool=cast(Any, SimpleNamespace(tool_name="file_read")),
                tool_use={"toolUseId": "tu_r1", "name": "file_read", "input": {"path": "draft.md"}},
                invocation_state={},
            )
            await hooks.invoke_callbacks_async(read_ev)
            assert not read_ev.cancel_tool
            assert registry.tools_in_progress("sub_cedar") == ["file_read"]

            # 2. Hold arrives while file_read is in flight -> immediate account lists fn:files; no safe_point yet!
            await apply_protocol1_task_steer(
                worker,
                task_info=sub_info,
                decoded=DecodedTaskSteer(
                    task_id="sub_cedar",
                    steer_id="hold:ps_c1:sub_cedar",
                    person_steering_id="ps_c1",
                    action_type="hold",
                    guidance_source=None,
                    guidance_text=None,
                    attachments=(),
                    replied_message=None,
                    sender_agent_id=None,
                    sender_runtime="team-services-1",
                    sender_is_team_services=True,
                    sender_is_lead=False,
                    expires_at=now_dt + timedelta(seconds=60),
                    issued_at=now_dt,
                ),
                blob_store=None,
            )
            assert [a["stage_type"] for a in bridge.accounts] == ["immediate"]
            assert bridge.accounts[0]["tools_in_progress"] == ["fn:files"]

            # In-flight file_read completes untouched.
            await hooks.invoke_callbacks_async(
                AfterToolCallEvent(
                    agent=dummy_strands,
                    selected_tool=cast(Any, SimpleNamespace(tool_name="file_read")),
                    tool_use={"toolUseId": "tu_r1", "name": "file_read", "input": {}},
                    invocation_state={},
                    result={"toolUseId": "tu_r1", "status": "success", "content": []},
                )
            )
            assert registry.tools_in_progress("sub_cedar") == []

            # 3. Model attempts outward publish_single_page_site -> cancelled BEFORE AccessDecisionHook!
            #    The one-time grant MUST remain ACTIVE (unspent)!
            pub_held = BeforeToolCallEvent(
                agent=dummy_strands,
                selected_tool=cast(Any, SimpleNamespace(tool_name="publish_single_page_site")),
                tool_use={"toolUseId": "tu_pub1", "name": "publish_single_page_site", "input": {"title": "Draft"}},
                invocation_state={},
            )
            await hooks.invoke_callbacks_async(pub_held)
            assert pub_held.cancel_tool
            assert json.loads(str(pub_held.cancel_tool))["status"] == "held_for_steering"
            stored_grant = repo.get("grant_once_pub")
            assert stored_grant is not None and stored_grant.status is GrantStatus.ACTIVE
            assert stored_grant.uses_remaining == 1

            # 4. BeforeModelCallEvent emits safe_point and waits until released from another thread (C09).
            def _release_later() -> None:
                time.sleep(0.06)
                registry.clear_hold("sub_cedar", person_steering_id="ps_c1")

            t = threading.Thread(target=_release_later)
            t.start()
            await asyncio.wait_for(
                hooks.invoke_callbacks_async(BeforeModelCallEvent(agent=dummy_strands)),
                timeout=2.0,
            )
            t.join(timeout=2.0)
            assert [a["stage_type"] for a in bridge.accounts] == ["immediate", "safe_point"]

            # 5. After release, publish_single_page_site reaches AccessDecisionHook and spends the one-time grant!
            pub_after = BeforeToolCallEvent(
                agent=dummy_strands,
                selected_tool=cast(Any, SimpleNamespace(tool_name="publish_single_page_site")),
                tool_use={"toolUseId": "tu_pub2", "name": "publish_single_page_site", "input": {"title": "Final"}},
                invocation_state={},
            )
            await hooks.invoke_callbacks_async(pub_after)
            assert not pub_after.cancel_tool
            spent_grant = repo.get("grant_once_pub")
            assert spent_grant is not None and spent_grant.uses_remaining == 0
    finally:
        if service is not None:
            service.cedar.close()
        forget_task_context_keys()


@pytest.mark.asyncio
async def test_a3_cg1_refresh_and_c27_stale_refresh_hold_rejected_in_memory_and_after_restart(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A3 + CG-1 + C04 + C27: Refresh extends without duplicating accounts; late refresh after guidance/release never re-holds."""

    caplog.set_level("INFO")
    monkeypatch.setattr("custom_agents.pending_work_runtime.schedule_pending_work", lambda _a: None)
    clock = _MutableClock()
    sub_info = _make_subtask_info("sub_c27")
    worker, bridge, _tm = _make_worker_agent({"sub_c27": sub_info}, clock=clock)
    registry = attach_hold_registry_to_task_manager(worker)
    register_protocol1_steering_hooks()

    # Direct registry probe from C27: apply_hold(P) -> clear_hold(P) -> apply_hold(P, new steer_id).
    probe_reg = WorkerHoldRegistry(clock=clock)
    s_a, new_a = probe_reg.apply_hold(
        task_id="t_probe",
        steer_id="hold_a",
        person_steering_id="ps_probe",
        issued_at=clock.now,
        expires_at=clock.now + timedelta(seconds=60),
    )
    assert s_a is not None and new_a is True
    probe_reg.clear_hold("t_probe", person_steering_id="ps_probe")
    s_b, new_b = probe_reg.apply_hold(
        task_id="t_probe",
        steer_id="hold_ext_b",
        person_steering_id="ps_probe",
        issued_at=clock.now + timedelta(seconds=5),
        expires_at=clock.now + timedelta(seconds=120),
    )
    assert s_b is None and new_b is False
    assert probe_reg.is_actively_held("t_probe") is False
    assert probe_reg.should_hold_outward_actions("t_probe") is False

    # Full handler sequence: hold(P) -> refresh(P) -> guidance(P) -> late refresh(P, new steer_id).
    r1 = await apply_protocol1_task_steer(
        worker,
        task_info=sub_info,
        decoded=DecodedTaskSteer(
            task_id="sub_c27",
            steer_id="hold:ps_1:sub_c27",
            person_steering_id="ps_1",
            action_type="hold",
            guidance_source=None,
            guidance_text=None,
            attachments=(),
            replied_message=None,
            sender_agent_id=None,
            sender_runtime="team-services-1",
            sender_is_team_services=True,
            sender_is_lead=False,
            expires_at=clock.now + timedelta(seconds=60),
            issued_at=clock.now,
        ),
        blob_store=None,
    )
    assert r1 == "hold_recorded"
    assert [a["stage_type"] for a in bridge.accounts] == ["immediate", "safe_point"]

    # CG-1 extension refresh emits zero duplicate accounts.
    bridge.accounts.clear()
    r_ext = await apply_protocol1_task_steer(
        worker,
        task_info=sub_info,
        decoded=DecodedTaskSteer(
            task_id="sub_c27",
            steer_id="hold_ext_1:ps_1:sub_c27",
            person_steering_id="ps_1",
            action_type="hold",
            guidance_source=None,
            guidance_text=None,
            attachments=(),
            replied_message=None,
            sender_agent_id=None,
            sender_runtime="team-services-1",
            sender_is_team_services=True,
            sender_is_lead=False,
            expires_at=clock.now + timedelta(seconds=180),
            issued_at=clock.now + timedelta(seconds=10),
        ),
        blob_store=None,
    )
    assert r_ext == "hold_refreshed"
    assert bridge.accounts == []

    # Guidance decides ps_1 and clears the hold.
    r_guid = await apply_protocol1_task_steer(
        worker,
        task_info=sub_info,
        decoded=DecodedTaskSteer(
            task_id="sub_c27",
            steer_id="decide:ps_1:sub_c27",
            person_steering_id="ps_1",
            action_type="guidance",
            guidance_source="lead",
            guidance_text="Proceed with US only.",
            attachments=(),
            replied_message=None,
            sender_agent_id="lead_1",
            sender_runtime="lead-host-1",
            sender_is_team_services=False,
            sender_is_lead=True,
            expires_at=clock.now + timedelta(seconds=300),
            issued_at=clock.now + timedelta(seconds=20),
        ),
        blob_store=None,
    )
    assert r_guid == "guidance_applied"
    assert registry.is_actively_held("sub_c27") is False

    # Late CG-1 refresh hold arrives AFTER guidance -> MUST be ignored as 'stale_hold'!
    bridge.accounts.clear()
    r_stale = await apply_protocol1_task_steer(
        worker,
        task_info=sub_info,
        decoded=DecodedTaskSteer(
            task_id="sub_c27",
            steer_id="hold_ext_late:ps_1:sub_c27",
            person_steering_id="ps_1",
            action_type="hold",
            guidance_source=None,
            guidance_text=None,
            attachments=(),
            replied_message=None,
            sender_agent_id=None,
            sender_runtime="team-services-1",
            sender_is_team_services=True,
            sender_is_lead=False,
            expires_at=clock.now + timedelta(seconds=240),
            issued_at=clock.now + timedelta(seconds=15),
        ),
        blob_store=None,
    )
    assert r_stale == "stale_hold"
    assert bridge.accounts == []
    assert registry.is_actively_held("sub_c27") is False
    assert registry.should_hold_outward_actions("sub_c27") is False
    assert "worker_steering_stale_hold" in caplog.text

    # Simulated restart: fresh registry rebuilt from persisted history ALSO rejects late refresh hold!
    worker.turn_execution.worker_hold_registry = WorkerHoldRegistry(clock=clock)
    rebuilt = get_worker_hold_registry(worker).rebuild_holds_from_history(
        task_id="sub_c27", history=sub_info.task.execution_history
    )
    assert rebuilt == []
    r_stale_after_restart = await apply_protocol1_task_steer(
        worker,
        task_info=sub_info,
        decoded=DecodedTaskSteer(
            task_id="sub_c27",
            steer_id="hold_ext_late_2:ps_1:sub_c27",
            person_steering_id="ps_1",
            action_type="hold",
            guidance_source=None,
            guidance_text=None,
            attachments=(),
            replied_message=None,
            sender_agent_id=None,
            sender_runtime="team-services-1",
            sender_is_team_services=True,
            sender_is_lead=False,
            expires_at=clock.now + timedelta(seconds=240),
            issued_at=clock.now + timedelta(seconds=15),
        ),
        blob_store=None,
    )
    assert r_stale_after_restart == "stale_hold"
    assert get_worker_hold_registry(worker).should_hold_outward_actions("sub_c27") is False


@pytest.mark.asyncio
async def test_a3_local_timeout_wakes_queued_task_records_note_and_holds_outward_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A3 + C13: Local hold expiry wakes queued task, writes HOLD_ENDED_WITHOUT_WORD_NOTE, allows read-only, holds outward."""

    wakes: list[str] = []
    monkeypatch.setattr(
        "custom_agents.pending_work_runtime.schedule_pending_work",
        lambda a: wakes.append(str(getattr(a, "id", "-"))),
    )
    sub_info = _make_subtask_info("sub_to")
    worker, _bridge, tm = _make_worker_agent({"sub_to": sub_info})
    worker.steering_hold_margin_seconds = 1
    attach_hold_registry_to_task_manager(worker)
    register_protocol1_steering_hooks()

    now = datetime.now(timezone.utc)
    # Apply a very short real-time hold (0.05s + 0.05s = ~0.1s via explicit deadline after hold)
    reg = get_worker_hold_registry(worker)
    await apply_protocol1_task_steer(
        worker,
        task_info=sub_info,
        decoded=DecodedTaskSteer(
            task_id="sub_to",
            steer_id="hold:ps_to:sub_to",
            person_steering_id="ps_to",
            action_type="hold",
            guidance_source=None,
            guidance_text=None,
            attachments=(),
            replied_message=None,
            sender_agent_id=None,
            sender_runtime="team-services-1",
            sender_is_team_services=True,
            sender_is_lead=False,
            expires_at=now + timedelta(seconds=1),
            issued_at=now,
        ),
        blob_store=None,
    )
    # Shorten deadline slightly for fast deterministic wakeup test while proving timer fires.
    sess = reg.active_sessions("sub_to")[0]
    sess.local_deadline = datetime.now(timezone.utc) + timedelta(milliseconds=80)
    from custom_agents.worker_steering_hold import schedule_hold_deadline_wakeup

    schedule_hold_deadline_wakeup(worker, task_id="sub_to", deadline=sess.local_deadline)

    # While actively held, next_ready_task skips the queued held task!
    assert next_ready_task(tm) is None

    # Wait for local hold deadline timer to expire and fire schedule_pending_work!
    for _ in range(40):
        if wakes and not reg.is_actively_held("sub_to"):
            break
        await asyncio.sleep(0.02)
    assert wakes, "Queued held task should auto-wake on local deadline expiry"
    assert reg.is_actively_held("sub_to") is False
    assert reg.is_timed_out_locally("sub_to") is True
    assert next_ready_task(tm) == "sub_to"

    # Now inside the turn after local timeout: BeforeModelCallEvent records HOLD_ENDED_WITHOUT_WORD_NOTE,
    # local read tools run, and outward tools stay held with HOLD_ENDED_WITHOUT_WORD_NOTE!
    hooks = HookRegistry()
    WorkerSteeringHoldPlugin(worker).register_hooks(hooks)
    dummy_strands: Any = SimpleNamespace()
    with task_work("sub_to"):
        await hooks.invoke_callbacks_async(BeforeModelCallEvent(agent=dummy_strands))
        timeout_events = [
            e
            for e in sub_info.task.execution_history
            if (e.details or {}).get("event") == STEERING_HOLD_TIMED_OUT_LOCALLY_EVENT
        ]
        assert len(timeout_events) == 1
        assert HOLD_ENDED_WITHOUT_WORD_NOTE in timeout_events[0].summary

        read_ev = BeforeToolCallEvent(
            agent=dummy_strands,
            selected_tool=cast(Any, SimpleNamespace(tool_name="file_read")),
            tool_use={"toolUseId": "tu_r_to", "name": "file_read", "input": {"path": "x.txt"}},
            invocation_state={},
        )
        await hooks.invoke_callbacks_async(read_ev)
        assert not read_ev.cancel_tool

        write_ev = BeforeToolCallEvent(
            agent=dummy_strands,
            selected_tool=cast(Any, SimpleNamespace(tool_name="file_write")),
            tool_use={"toolUseId": "tu_w_to", "name": "file_write", "input": {"path": "x.txt"}},
            invocation_state={},
        )
        await hooks.invoke_callbacks_async(write_ev)
        assert write_ev.cancel_tool
        assert HOLD_ENDED_WITHOUT_WORD_NOTE in json.loads(str(write_ev.cancel_tool))["reason"]


@pytest.mark.asyncio
async def test_a3_worker_restart_recovery_rebuilds_holds_and_c28_terminalization_prunes_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A3 + C05 + C28: _transition_recovered_tasks rebuilds holds + closed sessions; terminalization prunes all per-task state."""

    monkeypatch.setattr("custom_agents.pending_work_runtime.schedule_pending_work", lambda _a: None)
    monkeypatch.setattr("custom_agents.runtime_recovery.tell_task_about_its_restarts", lambda *_a, **_kw: asyncio.sleep(0))

    now = datetime.now(timezone.utc)
    sub_info = _make_subtask_info("sub_rec", state=ProgressState.ACCEPTED)
    sub_info.task.execution_history = [
        # Closed session ps_old (hold + release).
        TaskHistoryEntry(
            entry_type=TaskHistoryType.TASK_EVENT,
            importance=TaskHistoryImportance.HIGH,
            summary="Hold ps_old",
            details={
                "event": STEERING_HOLD_APPLIED_EVENT,
                "steer_id": "hold:ps_old:sub_rec",
                "person_steering_id": "ps_old",
                "frame_issued_at": format_timestamp(now - timedelta(seconds=30)),
                "frame_expires_at": format_timestamp(now + timedelta(seconds=60)),
                "deadline_utc": format_timestamp(now + timedelta(seconds=90)),
            },
        ),
        TaskHistoryEntry(
            entry_type=TaskHistoryType.TASK_EVENT,
            importance=TaskHistoryImportance.HIGH,
            summary="Release ps_old",
            details={
                "event": STEERING_RELEASE_APPLIED_EVENT,
                "steer_id": "rel:ps_old:sub_rec",
                "person_steering_id": "ps_old",
            },
        ),
        # Open session ps_live (still actively held across restart!).
        TaskHistoryEntry(
            entry_type=TaskHistoryType.TASK_EVENT,
            importance=TaskHistoryImportance.HIGH,
            summary="Hold ps_live",
            details={
                "event": STEERING_HOLD_APPLIED_EVENT,
                "steer_id": "hold:ps_live:sub_rec",
                "person_steering_id": "ps_live",
                "frame_issued_at": format_timestamp(now),
                "frame_expires_at": format_timestamp(now + timedelta(seconds=120)),
                "deadline_utc": format_timestamp(now + timedelta(seconds=150)),
            },
        ),
    ]
    worker, _bridge, tm = _make_worker_agent({"sub_rec": sub_info})
    register_protocol1_steering_hooks()

    await _transition_recovered_tasks(worker, task_ids=["sub_rec"])

    reg = get_worker_hold_registry(worker)
    assert reg.is_actively_held("sub_rec") is True
    assert reg.is_session_closed("sub_rec", "ps_old") is True
    # Recovered held task is skipped by queue scheduler until released!
    assert next_ready_task(tm) is None

    # Release ps_live -> task becomes runnable and records sequence/steering_seen.
    await apply_protocol1_task_steer(
        worker,
        task_info=sub_info,
        decoded=DecodedTaskSteer(
            task_id="sub_rec",
            steer_id="rel:ps_live:sub_rec",
            person_steering_id="ps_live",
            action_type="release",
            guidance_source=None,
            guidance_text=None,
            attachments=(),
            replied_message=None,
            sender_agent_id=None,
            sender_runtime="team-services-1",
            sender_is_team_services=True,
            sender_is_lead=False,
            expires_at=now + timedelta(seconds=300),
            issued_at=now + timedelta(seconds=5),
        ),
        blob_store=None,
    )
    assert next_ready_task(tm) == "sub_rec"
    assert reg.last_steering_seen("sub_rec") == "rel:ps_live:sub_rec"

    # C28: Terminalization prunes EVERY per-task structure from WorkerHoldRegistry!
    reg.mark_stopped("sub_rec")
    tm.mark_terminal("sub_rec", ProgressState.COMPLETED)
    _discard_task_steering_memory(worker, task_id="sub_rec", reason="terminal_completed")

    assert "sub_rec" not in reg._sessions
    assert "sub_rec" not in reg._closed_sessions
    assert "sub_rec" not in reg._stopped_tasks
    assert "sub_rec" not in reg._account_sequences
    assert "sub_rec" not in reg._progress_sequences
    assert "sub_rec" not in reg._last_steering_seen


@pytest.mark.asyncio
async def test_a3_c02_mid_turn_off_and_waiting_question_not_answered_by_person_steering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A3 + C02: Subtask with mid_turn_steering=False and an open waiting question takes person_as_is as guidance, never answering its own question."""

    monkeypatch.setattr("custom_agents.pending_work_runtime.schedule_pending_work", lambda _a: None)
    sub_info = _make_subtask_info("sub_c02", state=ProgressState.WAITING)
    # Simulate worker waiting on its own question.
    sub_info.task.execution_history.append(
        TaskHistoryEntry(
            entry_type=TaskHistoryType.TASK_EVENT,
            importance=TaskHistoryImportance.HIGH,
            summary="Asked requester a clarifying question",
            details={
                "event": "task_steering_interrupt_requested",
                "waits_on_requester": True,
                "interrupt_id": "int_worker_q1",
            },
        )
    )
    worker, _bridge, _tm = _make_worker_agent({"sub_c02": sub_info}, mid_turn_enabled=False)

    person_hook_called: list[str] = []

    async def _spy_person_guidance(_agent: Any, *, task_info: Any, decoded: Any, keep_files: Any) -> str:
        _ = (task_info, keep_files)
        person_hook_called.append(decoded.steer_id)
        return "answer_taken"

    from custom_agents.task_steering_runtime import (
        _record_guidance_history,
        _saved_proactive_guidance,
        mid_turn_steering_enabled,
    )

    register_task_steering_hooks(
        record_guidance_history=_record_guidance_history,
        saved_proactive_guidance=_saved_proactive_guidance,
        mid_turn_steering_enabled=mid_turn_steering_enabled,
        person_guidance=_spy_person_guidance,
    )
    try:
        now = datetime.now(timezone.utc)
        await apply_protocol1_task_steer(
            worker,
            task_info=sub_info,
            decoded=DecodedTaskSteer(
                task_id="sub_c02",
                steer_id="hold:ps_c02:sub_c02",
                person_steering_id="ps_c02",
                action_type="hold",
                guidance_source=None,
                guidance_text=None,
                attachments=(),
                replied_message=None,
                sender_agent_id=None,
                sender_runtime="team-services-1",
                sender_is_team_services=True,
                sender_is_lead=False,
                expires_at=now + timedelta(seconds=60),
                issued_at=now,
            ),
            blob_store=None,
        )
        res = await apply_protocol1_task_steer(
            worker,
            task_info=sub_info,
            decoded=DecodedTaskSteer(
                task_id="sub_c02",
                steer_id="decide:ps_c02:sub_c02",
                person_steering_id="ps_c02",
                action_type="guidance",
                guidance_source="person_as_is",
                guidance_text="Actually drop EMEA from this table.",
                attachments=(),
                replied_message=None,
                sender_agent_id=None,
                sender_runtime="team-services-1",
                sender_is_team_services=True,
                sender_is_lead=False,
                expires_at=now + timedelta(seconds=300),
                issued_at=now + timedelta(seconds=5),
            ),
            blob_store=None,
        )
        assert res == "guidance_applied"
        assert person_hook_called == []
        assert get_worker_hold_registry(worker).is_actively_held("sub_c02") is False

        # RuntimeSteeringPlugin delivers queued session guidance even with mid_turn_steering disabled!
        hooks = HookRegistry()
        RuntimeSteeringPlugin(worker).register_hooks(hooks)
        dummy_strands: Any = SimpleNamespace()
        with task_work("sub_c02"):
            ev = BeforeToolCallEvent(
                agent=dummy_strands,
                selected_tool=cast(Any, SimpleNamespace(tool_name="file_read")),
                tool_use={"toolUseId": "tu_c02", "name": "file_read", "input": {"path": "x.md"}},
                invocation_state={},
            )
            await hooks.invoke_callbacks_async(ev)
            assert ev.cancel_tool
            assert "Actually drop EMEA from this table." in str(ev.cancel_tool)
    finally:
        register_protocol1_steering_hooks()


@pytest.mark.asyncio
async def test_a3_steering_seen_progress_receipt_updates_team_services_and_emits_ledger_fact(
    tmp_path: Path,
) -> None:
    """A3: Signed task.progress(steering_seen=...) from worker -> team_services updates reached and emits ledger.fact(steering_seen)."""

    from team_services.steering_decisions import SteeringDecisionService
    from team_services.tasks import TaskOperations
    from tests import test_phase4_steering_decide_and_intent as _decide_helpers
    from tests import test_phase4_steering_hold_service as _hold_helpers

    _build_service_stack: Any = getattr(_decide_helpers, "_build_service_stack")
    _lead_frame: Any = getattr(_decide_helpers, "_lead_frame")
    _seed_request_with_subtasks: Any = getattr(_decide_helpers, "_seed_request_with_subtasks")
    _setup_env: Any = getattr(_hold_helpers, "_setup_env")
    _verify: Any = getattr(_hold_helpers, "_verify")

    ts_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "ts.db")))
    env = _setup_env(ts_settings, tmp_path)
    clock = env["clock"]
    now_iso = format_timestamp(clock.now)
    custody: TeamCustodyRepository = env["custody_repo"]

    # Seed root_1 (held by lead_1) + sub_1 (claimed by researcher-2).
    _seed_request_with_subtasks(
        custody,
        person_ref=env["alice_ref"],
        now=clock.now,
        root_id="root_1",
        conversation_id="conv_1",
        subtasks=(("sub_1", "researcher-2", "Researcher"),),
    )
    sub_row = custody.get(TEAM, "sub_1")
    assert sub_row is not None and sub_row.custody_token >= 1

    stack = _build_service_stack(env)
    steering_decisions = SteeringDecisionService(
        team_id=TEAM,
        repository=custody,
        custody_service=stack["custody"],
        person_steering=stack["steering"],
        team_view=stack["view"],
        clock=lambda: clock.now,
    )
    ops = TaskOperations(
        team_id=TEAM,
        custody_repository=custody,
        custody_service=stack["custody"],
        stopper=env["stopper"],
        people=env["people"],
        steering=stack["steering"],
        steering_decisions=steering_decisions,
        team_view=cast(Any, stack["view"]),
        clock=lambda: clock.now,
    )

    steer_reply = await ops.handle(
        _verify(
            env,
            "tasks.steer",
            {"steer_id": "ps_seen_1", "task_id": "root_1", "text": "Prioritize US Q4"},
            person_ref=env["alice_ref"],
            command_id="ps_seen_1",
        )
    )
    assert steer_reply["outcome"] == "ok"
    assert steer_reply["holds_sent"] == 1

    stack["js"].published.clear()
    dec_reply = await ops.handle(
        _lead_frame(
            kind="steering.decide",
            body={
                "request_id": "dec_seen_1",
                "person_steering_id": "ps_seen_1",
                "root_task_id": "root_1",
                "decision": {
                    "type": "decided",
                    "actions": [
                        {
                            "task_id": "sub_1",
                            "action": {"type": "guidance", "source": "lead", "text": "Use US Q4 figures."},
                        }
                    ],
                },
            },
            token_root_task_id="root_1",
            person_ref=env["alice_ref"],
        )
    )
    assert dec_reply["outcome"] == "ok"
    dispatched_steer_id = next(
        frame["body"]["steer_id"]
        for _subj, frame in reversed(stack["js"].published)
        if frame.get("kind") == "task.steer"
        and frame["body"].get("task_id") == "sub_1"
        and frame["body"]["action"]["type"] == "guidance"
    )

    # Worker signs and emits task.progress(steering_seen=dispatched_steer_id).
    store = fixtures.trust_store()
    store.partition_count = 8
    ts_id = example_identity("team-services-1", "test-services-key-1", 2)
    worker_id = example_identity(
        "worker-host-1", "test-worker-key-1", 3, sessions={"researcher-2": "s-researcher-2-1"}
    )
    w_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "worker.db")))
    w_runtime_repo = create_runtime_state_repository(storage_settings=w_settings)
    w_runtime_repo.save_task_runtime(
        owner_agent_id="researcher-2",
        owner_agent_name="researcher-2",
        team_id=TEAM,
        owner_named_agent_type="Researcher",
        runtime_state_json=RuntimeSnapshotV3(schema_version=3).model_dump_json(),
        expect_existing=False,
        thread_changes=ThreadRecordChanges(
            upsert_records=(
                TaskThreadRecordRow(
                    team_id=TEAM,
                    owner_agent_id="researcher-2",
                    task_id="sub_1",
                    requester_target="agent",
                    requester_id="lead_1",
                    requester_role="lead",
                    person_ref=env["alice_ref"],
                    delivery_ref=None,
                    delivery_edge=None,
                    root_task_id="root_1",
                    parent_task_id="root_1",
                    origin="delegation",
                    authority_token_id=None,
                    authority_bound_type=None,
                    authority_bound_id=None,
                    authority_schedule_id=None,
                    topology=DEFAULT_THREAD_TOPOLOGY,
                    intent_version=0,
                    conversation_id="conv_1",
                    status="open",
                    created_at=now_iso,
                    updated_at=now_iso,
                ),
            )
        ),
    )

    class _RecordingJS:
        def __init__(self) -> None:
            self.published: list[tuple[str, dict[str, Any]]] = []

        async def publish(self, subject: str, payload: bytes, **_kw: Any) -> Any:
            self.published.append((subject, json.loads(payload.decode("utf-8"))))
            return SimpleNamespace(stream="UA1_TEST", seq=len(self.published))

    w_js = _RecordingJS()
    w_outbox = Protocol1DurableOutbox(
        Protocol1DurableOutboxRepository(w_settings),
        w_js,
        owner_scope="agent:researcher-2",
        identity_provider=lambda: worker_id,
        clock=lambda: clock.now,
    )
    async def _noop_task_req(_req: Any, _adm: Any) -> Any:
        return None

    w_bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="researcher-2",
        outbox=w_outbox,
        replay_ledger=Protocol1ReplayLedger(w_settings, receiver_scope="agent:researcher-2"),
        identity_provider=lambda: worker_id,
        on_task_request=_noop_task_req,
        runtime_state_store=w_runtime_repo,
        agent_role="worker",
        clock=clock,
    )
    prog_pub = await w_bridge.send_task_progress(
        task_id="sub_1",
        custody_token=sub_row.custody_token,
        sequence=1,
        state="working",
        reply_target="agent",
        reply_id="lead_1",
        summary="Steering guidance received",
        steering_seen=dispatched_steer_id,
    )
    assert prog_pub.published is True
    copy_subject, copy_frame = w_js.published[0]
    assert ".work.team" in copy_subject
    verified_copy = verify_frame(
        json.dumps(copy_frame).encode("utf-8"),
        trust=store,
        receiver=Receiver(INSTALLATION, TEAM, "team_services", TEAM, ts_id.runtime),
        arrived_on=copy_subject,
        now=clock.now,
        replay=lambda _k: None,
    )

    # Team services ingests the verified task.progress copy through TeamCustodyService -> emits ledger.fact(steering_seen)!
    from protocol1_durable.durable_receiver import DurableDelivery

    stack["js"].published.clear()
    await stack["custody"].handle_task_progress_copy(
        DurableDelivery(
            verified=verified_copy,
            admission=ReplayAdmission(
                receiver_scope=f"team_services:{TEAM}",
                installation=INSTALLATION,
                runtime=worker_id.runtime,
                membership_epoch=3,
                message_id=str(verified_copy.frame.message_id),
                kind="task.progress",
                frame_digest="digest_prog_1",
                idempotency_key=str(verified_copy.frame.idempotency_key),
                admitted_at_utc=clock.now,
                keep_until_utc=clock.now + timedelta(days=1),
            ),
            message=cast(Any, SimpleNamespace()),
            stored_at=clock.now,
            arrived_on=copy_subject,
        )
    )

    facts = [
        frame["body"]["fact"]
        for _subj, frame in stack["js"].published
        if frame.get("kind") == "ledger.fact"
    ]
    assert any(
        f.get("type") == "steering_seen" and f.get("steer_id") == dispatched_steer_id
        for f in facts
    )
    prog_reply = await ops.handle(
        _verify(
            env,
            "tasks.progress",
            {"request_id": "prog_seen_1", "conversation_id": "conv_1"},
            person_ref=env["alice_ref"],
            command_id="prog_seen_1",
        )
    )
    assert prog_reply["steering"] == {
        "state": "passed_on",
        "held": 0,
        "reached": 1,
        "total": 1,
    }


@pytest.mark.asyncio
async def test_a3_c29_stop_during_commit_hold_cancels_without_committing_and_c30_commit_window_hold_flushes_safe_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C29 + C30: Stop during commit-time hold cancels before outbox even if runtime_housekeeping.stop_reasons_by_task_id is empty; hold during commit stays turn-active and flushes safe_point after commit."""

    from custom_agents.context_engine import AssembledContext
    from custom_agents.strands_agent import UniversalAgent
    from custom_agents.worker_steering_hold import mark_turn_ended_and_flush_safe_point

    monkeypatch.setattr("custom_agents.pending_work_runtime.schedule_pending_work", lambda _a: None)
    register_protocol1_steering_hooks()

    def _build_executor(
        worker: Any,
        tm: _MiniTaskManager,
        registry: WorkerHoldRegistry,
        *,
        invoke_fn: Any,
        publish_fn: Any,
    ) -> LLMTurnExecutor:
        _unexpected: Any = getattr(_turn_boundary_helpers, "unexpected")
        _bind_async: Any = getattr(_turn_boundary_helpers, "bind_async_operations")
        effects: dict[str, Any] = {item.name: _unexpected(item.name) for item in fields(TurnRuntimeEffects)}
        effects.update(
            refresh_runtime_llm_selection=lambda: None,
            history_task_id_for_content=lambda content: content.task_id,
            set_active_execution_context=lambda tid: ToolStop(agent_id="worker_1", task_id=tid),
            select_turn_model=lambda _tid: None,
            clear_active_execution_context=lambda: None,
            ensure_fresh_strands_agent_for_new_turn=lambda **_kw: False,
            reset_llm_conversation=lambda: None,
            refresh_skills_plugins=lambda: None,
            resolved_max_tool_calls_per_task=lambda: None,
            consume_pending_proactive_guidance_message=lambda tid: consume_pending_proactive_guidance_message(worker, tid),
            raise_if_stop_requested=lambda tid: UniversalAgent._raise_if_stop_requested(worker, tid),
            transform_result=lambda _c, res: res,
            record_tool_result_budget_events=lambda **_kw: None,
            record_model_invocation_success=lambda **_kw: None,
            turn_decision_from_structured_output=lambda output: output,
            execute_turn_decision_outbox=publish_fn,
            emit_activity_event=lambda **_kw: None,
            mark_steering_turn_active=lambda tid: registry.mark_turn_active(tid) if tid else None,
            mark_steering_turn_ended=lambda tid: mark_turn_ended_and_flush_safe_point(worker, tid),
            is_steering_hold_timed_out_locally=lambda tid: registry.is_timed_out_locally(tid) if tid else False,
            wait_for_steering_hold_before_commit=lambda tid, **kw: wait_for_steering_hold_before_commit(
                worker, tid, poll_stop=kw.get("poll_stop")
            ),
            build_lead_steering_context=AsyncMock(return_value=None),
            build_worker_intent_context=AsyncMock(return_value=None),
            refresh_shared_work_count=AsyncMock(return_value=None),
            emit_telemetry_turn=lambda _rec: None,
            resolve_telemetry_context=lambda **_kw: None,
            telemetry_capture_settings=None,
        )
        tasks_ops: dict[str, Any] = {item.name: _unexpected(item.name) for item in fields(TurnTaskOperations)}
        tasks_ops.update(
            runtime=tm.operations_runtime,
            objective_work_coordinator=None,
            is_isolated_recovery_task=lambda _tid: False,
            is_plan_step_task=lambda _tid: False,
            read_runtime_resume_directive=lambda _tid: None,
            read_partial_tool_call_limit=lambda _tid: None,
        )
        settings = TurnRuntimeSettings(
            id="worker_1",
            name="Researcher-1",
            team_id=TEAM,
            named_agent_type="Researcher",
            model_provider="openai",
            model_id="test",
            system_prompt="",
            context_engine={"strands_state_snapshots": {"enabled": False}},
            debug={},
            inner_loop_context={},
            instance_config_path=None,
            workspace_dir=None,
            instance_root=None,
            is_team_lead=False,
            llm_override_path=None,
            litellm_api_base=None,
            litellm_api_mode="chat_completions",
            reasoning_effort=None,
            reasoning_summary=None,
            stream=False,
            supports_image_input=False,
            otel_enabled=False,
            otel_enable_traces=False,
        )
        context = SimpleNamespace(
            assemble=lambda request: AssembledContext(
                sections=[],
                prompt=request.incoming_message_json,
                char_count=len(request.incoming_message_json),
                estimated_tokens=10,
                source_lengths=[],
            ),
            estimate_tokens=lambda text: len(text) // 4,
            post_invocation=lambda **_kw: None,
        )
        return LLMTurnExecutor(
            settings=lambda: settings,
            model=lambda: cast(Any, SimpleNamespace(invoke_async=invoke_fn, messages=[])),
            context=lambda: cast(Any, context),
            debug_dump=lambda: None,
            logger=logging.getLogger("test.a3.c29"),
            tasks=TurnTaskOperations(**tasks_ops),
            effects=TurnRuntimeEffects(**_bind_async(TurnRuntimeEffects, effects)),
        )

    decision = StructuredAgentTurnDecision(
        actions=[
            TaskResponseAction(
                task=StructuredTaskPayload(
                    task_type=MessageMetaType.RESPONSE,
                    answer="Stale pre-stop answer",
                )
            )
        ]
    )

    # --- Part 1 (C29): Stop arrives during commit-time hold wait BEFORE runtime_housekeeping.stop_reasons_by_task_id is set ---
    sub_c29 = _make_subtask_info("sub_c29", state=ProgressState.IN_PROGRESS)
    worker1, bridge1, tm1 = _make_worker_agent({"sub_c29": sub_c29})
    worker1.runtime_housekeeping.stop_reasons_by_task_id = {}  # Real raise_if_stop_requested sees NO stop reason yet!
    reg1 = attach_hold_registry_to_task_manager(worker1)
    committed1: list[dict[str, Any]] = []
    model_entered = asyncio.Event()
    release_model = asyncio.Event()

    async def _invoke1(_prompt: str, **_kw: Any) -> Any:
        model_entered.set()
        await release_model.wait()
        return SimpleNamespace(structured_output=decision)

    async def _publish1(**kw: Any) -> Task:
        committed1.append(kw)
        return Task(task_id="sub_c29", task_type=MessageMetaType.RESPONSE, answer="should not commit")

    exec1 = _build_executor(worker1, tm1, reg1, invoke_fn=_invoke1, publish_fn=_publish1)
    turn_task = asyncio.create_task(
        exec1.process_llm_interaction(sub_c29.task, sub_c29.header, sub_c29.meta)
    )
    await asyncio.wait_for(model_entered.wait(), timeout=2.0)
    now = datetime.now(timezone.utc)
    await apply_protocol1_task_steer(
        worker1,
        task_info=sub_c29,
        decoded=DecodedTaskSteer(
            task_id="sub_c29",
            steer_id="hold:ps_c29:sub_c29",
            person_steering_id="ps_c29",
            action_type="hold",
            guidance_source=None,
            guidance_text=None,
            attachments=(),
            replied_message=None,
            sender_agent_id=None,
            sender_runtime="team-services-1",
            sender_is_team_services=True,
            sender_is_lead=False,
            expires_at=now + timedelta(seconds=60),
            issued_at=now,
        ),
        blob_store=None,
    )
    release_model.set()
    for _ in range(40):
        if len(bridge1.accounts) >= 2:
            break
        await asyncio.sleep(0.02)
    assert [a["stage_type"] for a in bridge1.accounts] == ["immediate", "safe_point"]

    # Simulate control plane calling mark_stopped BEFORE stop_task_execution writes runtime_housekeeping.stop_reasons_by_task_id!
    reg1.mark_stopped("sub_c29")
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(turn_task, timeout=2.0)
    assert committed1 == [], "C29: stopped task must NEVER call execute_turn_decision_outbox"
    assert reg1.is_turn_active("sub_c29") is False

    # --- Part 2 (C30): Hold arrives during _complete_turn decision commit -> active until commit ends, then flushes safe_point ---
    sub_c30 = _make_subtask_info("sub_c30", state=ProgressState.IN_PROGRESS)
    worker2, bridge2, tm2 = _make_worker_agent({"sub_c30": sub_c30})
    worker2.runtime_housekeeping.stop_reasons_by_task_id = {}
    reg2 = attach_hold_registry_to_task_manager(worker2)
    commit_entered = asyncio.Event()
    release_commit = asyncio.Event()

    async def _invoke2(_prompt: str, **_kw: Any) -> Any:
        return SimpleNamespace(structured_output=decision)

    async def _publish2(**_kw: Any) -> Task:
        commit_entered.set()
        await release_commit.wait()
        return Task(task_id="sub_c30", task_type=MessageMetaType.RESPONSE, answer="committed")

    exec2 = _build_executor(worker2, tm2, reg2, invoke_fn=_invoke2, publish_fn=_publish2)
    turn_task2 = asyncio.create_task(
        exec2.process_llm_interaction(sub_c30.task, sub_c30.header, sub_c30.meta)
    )
    await asyncio.wait_for(commit_entered.wait(), timeout=2.0)
    assert reg2.is_turn_active("sub_c30") is True

    # Hold arrives mid-commit -> ONLY immediate account is sent (NOT premature 'idle between turns' safe_point!).
    await apply_protocol1_task_steer(
        worker2,
        task_info=sub_c30,
        decoded=DecodedTaskSteer(
            task_id="sub_c30",
            steer_id="hold:ps_c30:sub_c30",
            person_steering_id="ps_c30",
            action_type="hold",
            guidance_source=None,
            guidance_text=None,
            attachments=(),
            replied_message=None,
            sender_agent_id=None,
            sender_runtime="team-services-1",
            sender_is_team_services=True,
            sender_is_lead=False,
            expires_at=now + timedelta(seconds=60),
            issued_at=now,
        ),
        blob_store=None,
    )
    assert [a["stage_type"] for a in bridge2.accounts] == ["immediate"]

    # Commit finishes -> turn ends -> trailing safe_point account flushes automatically!
    release_commit.set()
    await asyncio.wait_for(turn_task2, timeout=2.0)
    for _ in range(40):
        if len(bridge2.accounts) >= 2:
            break
        await asyncio.sleep(0.02)
    assert [a["stage_type"] for a in bridge2.accounts] == ["immediate", "safe_point"]
    assert "Turn finished committing" in bridge2.accounts[1]["note"]


@pytest.mark.asyncio
@pytest.mark.parametrize("awaiting_custody", [False, True], ids=["confirmed", "awaiting_custody"])
async def test_c33_handle_task_stop_preserves_stop_reason_and_single_reply_for_commit_held_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    awaiting_custody: bool,
) -> None:
    """C33: Real handle_task_stop -> stop_task_execution + handle_interrupted_turn -> cancel_task_tree_locally
    on a turn waiting at the steering-hold commit barrier preserves the stop's own reason, never duplicates
    replies (and sends zero premature replies on awaiting_custody), executes zero outbox commits, and leaves
    no unconsumed entry in agent.runtime_housekeeping.stop_reasons_by_task_id."""

    from dataclasses import fields

    from custom_agents.control_runtime import (
        cancel_task_tree_locally,
        handle_interrupted_turn,
    )
    from custom_agents.protocol1_control_work import (
        DecodedTaskStop,
        Protocol1ControlCoordinator,
    )
    from custom_agents.sdk.strands.turn import LLMTurnExecutor
    from custom_agents.sdk.strands.turn_ports import (
        TurnRuntimeEffects,
        TurnRuntimeSettings,
        TurnTaskOperations,
    )
    from custom_agents.strands_agent import UniversalAgent
    from custom_agents.task_manager import TaskManager
    from custom_agents.worker_steering_hold import (
        attach_hold_registry_to_task_manager,
        mark_turn_ended_and_flush_safe_point,
        wait_for_steering_hold_before_commit,
    )
    from custom_transport.protocol1.host_runtime import TEAM_SERVICES_ROLE

    now = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
    clock = _MutableClock(now)
    bridge = _SpyBridge(clock=clock)
    tm = TaskManager(
        storage_settings=StorageSettings(
            backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / f"c33_{awaiting_custody}.db"))
        )
    )
    tm.set_owner_identity("worker_1", "Researcher-1", TEAM, "Researcher")
    assert tm.add_task(
        Task(
            task_id="sub_c33",
            parent_task_id="root_c33",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Do research",
        ),
        MessageHeader(from_agent_id="lead_1", to_agent_id="worker_1"),
        MessageMeta(msg_correlation_id="corr_c33", root_task_id="root_c33"),
        owner_person_id="person_1",
        protocol1_custody=True,
        awaiting_custody=awaiting_custody,
        protocol1_root_task_id="root_c33",
        protocol1_origin="delegation",
    )
    tm.update_main_task_state("sub_c33", ProgressState.IN_PROGRESS, format_timestamp(now))
    sub_info = tm.get_task_info("sub_c33")
    assert sub_info is not None

    cancel_replies: list[dict[str, Any]] = []
    cancel_invocations: list[dict[str, Any]] = []

    async def _record_cancel_reply(_agent: Any, task: Any, _hdr: Any, _meta: Any, reason: str, **_kw: Any) -> None:
        cancel_replies.append({"task_id": task.task_id, "reason": reason})

    monkeypatch.setattr("custom_agents.control_runtime.send_task_cancel_response", _record_cancel_reply)

    worker = SimpleNamespace(
        id="worker_1",
        name="Researcher-1",
        team_id=TEAM,
        is_team_lead=False,
        mid_turn_steering={"enabled": True},
        task_manager=tm,
        protocol1=AgentProtocol1Collaborators(work_bridge=bridge),
        turn_execution=AgentTurnExecutionState(
            pending_proactive_task_steering={},
            processed_task_steering_ids=set(),
            interrupted_turn_sessions={},
            pending_interrupt_responses={},
            running_turns={},
        ),
        runtime_housekeeping=AgentRuntimeHousekeepingState(
            stop_reasons_by_task_id={},
            stop_reply_owner_counts={},
        ),
        _active_task_works={},
        logger=logging.getLogger("test.c33"),
        worker_pool_state=AgentWorkerPoolState(),
    )

    import contextvars

    orig_cancel_tree = cancel_task_tree_locally
    orig_handle_interrupted = handle_interrupted_turn
    in_interrupted_turn: contextvars.ContextVar[bool] = contextvars.ContextVar(
        "in_interrupted_turn", default=False
    )

    async def _tracked_interrupted_turn(*args: Any, **kwargs: Any) -> Any:
        token = in_interrupted_turn.set(True)
        try:
            return await orig_handle_interrupted(*args, **kwargs)
        finally:
            in_interrupted_turn.reset(token)

    async def _cancel_tree_locally(target_agent: Any, **kwargs: Any) -> Any:
        if in_interrupted_turn.get():
            cancel_invocations.append(
                {
                    "reason": kwargs["reason"],
                    "send_response": kwargs.get("send_response", True),
                }
            )
        return await orig_cancel_tree(target_agent, **kwargs)

    monkeypatch.setattr("custom_agents.control_runtime.cancel_task_tree_locally", _cancel_tree_locally)
    worker.finalize_conversation_turn = AsyncMock(return_value=None)
    worker._discard_task_steering_memory = lambda **_kw: False
    worker.refresh_self_agent_state = AsyncMock(return_value=None)

    registry = attach_hold_registry_to_task_manager(worker)
    registry.apply_hold(
        task_id="sub_c33",
        steer_id="hold:ps_c33:sub_c33",
        person_steering_id="ps_c33",
        issued_at=now,
        expires_at=now + timedelta(seconds=60),
    )

    outbox_calls: list[Any] = []
    entered_commit_wait = asyncio.Event()

    async def _wait_hook(tid: Optional[str], **kw: Any) -> str:
        entered_commit_wait.set()
        return await wait_for_steering_hold_before_commit(worker, tid, poll_stop=kw.get("poll_stop"))

    from custom_agents.context_engine import AssembledContext

    _bind_async = getattr(_turn_boundary_helpers, "bind_async_operations")
    decision_c33 = StructuredAgentTurnDecision(
        actions=[
            TaskResponseAction(
                task=StructuredTaskPayload(
                    task_type=MessageMetaType.RESPONSE,
                    answer="Should not commit",
                )
            )
        ]
    )

    async def _invoke(_prompt: Any, **_kw: Any) -> Any:
        return SimpleNamespace(structured_output=decision_c33, message={"content": [{"text": "done"}]})

    async def _publish_outbox(**_kw: Any) -> Task:
        outbox_calls.append(True)
        return Task(task_id="sub_c33", task_type=MessageMetaType.RESPONSE, answer="should_not_commit")

    def _unexpected(name: str):
        def _fail(*_a: Any, **_kw: Any) -> Any:
            raise AssertionError(f"Unexpected call to {name}")
        return _fail

    effects: dict[str, Any] = {item.name: _unexpected(item.name) for item in fields(TurnRuntimeEffects)}
    effects.update(
        refresh_runtime_llm_selection=lambda: None,
        history_task_id_for_content=lambda c: getattr(c, "task_id", None),
        set_active_execution_context=lambda tid: ToolStop(agent_id="worker_1", task_id=tid),
        create_context_engine=lambda: None,
        select_turn_model=lambda _tid: None,
        clear_active_execution_context=lambda: None,
        ensure_fresh_strands_agent_for_new_turn=lambda **_kw: False,
        reset_llm_conversation=lambda: None,
        refresh_skills_plugins=lambda: None,
        resolved_max_tool_calls_per_task=lambda: None,
        consume_pending_proactive_guidance_message=AsyncMock(return_value=None),
        raise_if_stop_requested=lambda tid: UniversalAgent._raise_if_stop_requested(worker, tid),
        transform_result=lambda _c, res: res,
        record_tool_result_budget_events=lambda **_kw: None,
        record_model_invocation_success=lambda **_kw: None,
        turn_decision_from_structured_output=lambda output: output,
        execute_turn_decision_outbox=_publish_outbox,
        emit_activity_event=lambda **_kw: None,
        mark_steering_turn_active=lambda tid: registry.mark_turn_active(tid) if tid else None,
        mark_steering_turn_ended=lambda tid: mark_turn_ended_and_flush_safe_point(worker, tid),
        is_steering_hold_timed_out_locally=lambda tid: registry.is_timed_out_locally(tid) if tid else False,
        wait_for_steering_hold_before_commit=_wait_hook,
        build_lead_steering_context=AsyncMock(return_value=None),
        build_worker_intent_context=AsyncMock(return_value=None),
        refresh_shared_work_count=AsyncMock(return_value=None),
        emit_telemetry_turn=lambda _rec: None,
        resolve_telemetry_context=lambda **_kw: None,
        telemetry_capture_settings=None,
    )
    tasks_ops: dict[str, Any] = {item.name: _unexpected(item.name) for item in fields(TurnTaskOperations)}
    tasks_ops.update(
        runtime=tm.operations_runtime,
        objective_work_coordinator=None,
        is_isolated_recovery_task=lambda _tid: False,
        is_plan_step_task=lambda _tid: False,
        read_runtime_resume_directive=lambda _tid: None,
        read_partial_tool_call_limit=lambda _tid: None,
    )
    settings = TurnRuntimeSettings(
        id="worker_1",
        name="Researcher-1",
        team_id=TEAM,
        named_agent_type="Researcher",
        model_provider="openai",
        model_id="test",
        system_prompt="",
        context_engine={"strands_state_snapshots": {"enabled": False}},
        debug={},
        inner_loop_context={},
        instance_config_path=None,
        workspace_dir=None,
        instance_root=None,
        is_team_lead=False,
        llm_override_path=None,
        litellm_api_base=None,
        litellm_api_mode="chat_completions",
        reasoning_effort=None,
        reasoning_summary=None,
        stream=False,
        supports_image_input=False,
        otel_enabled=False,
        otel_enable_traces=False,
    )
    context_c33 = SimpleNamespace(
        assemble=lambda request: AssembledContext(
            sections=[],
            prompt=request.incoming_message_json,
            char_count=len(request.incoming_message_json),
            estimated_tokens=10,
            source_lengths=[],
        ),
        estimate_tokens=lambda text: len(text) // 4,
        post_invocation=lambda **_kw: None,
    )
    executor = LLMTurnExecutor(
        settings=lambda: settings,
        model=lambda: cast(Any, SimpleNamespace(invoke_async=_invoke, messages=[])),
        context=lambda: cast(Any, context_c33),
        debug_dump=lambda: None,
        logger=worker.logger,
        tasks=TurnTaskOperations(**tasks_ops),
        effects=TurnRuntimeEffects(**_bind_async(TurnRuntimeEffects, effects)),
    )

    async def _run_turn_host() -> None:
        try:
            await executor.process_llm_interaction(sub_info.task, sub_info.header, sub_info.meta)
        except asyncio.CancelledError:
            await _tracked_interrupted_turn(worker, task_id="sub_c33", task_info=sub_info)

    turn_host_task = asyncio.create_task(_run_turn_host())
    await asyncio.wait_for(entered_commit_wait.wait(), timeout=2.0)

    coord = Protocol1ControlCoordinator(agent_id="worker_1", logger=worker.logger)
    decoded_stop = DecodedTaskStop(
        task_id="sub_c33",
        stop_id="stop_c33",
        reason="Lead pivoted away from this subtask.",
        cascade_to_subtasks=True,
        sender_agent_id=None,
        sender_runtime="team-services-1",
        sender_is_team_services=True,
        sender_is_lead=False,
        expires_at=now + timedelta(minutes=5),
    )
    verified_stop = SimpleNamespace(
        frame=SimpleNamespace(issuer=SimpleNamespace(runtime="team-services-1", agent=None)),
        certificate=SimpleNamespace(roles=(TEAM_SERVICES_ROLE,)),
        authority=None,
        session=None,
    )
    stop_outcome = await coord.handle_task_stop(
        decoded_stop,
        verified_stop,  # type: ignore[arg-type]
        agent=worker,
        team_custody_repo=None,
        team_id=TEAM,
    )
    await asyncio.wait_for(turn_host_task, timeout=2.0)

    assert outbox_calls == [], "Stopped turn must NEVER commit its turn decision outbox"
    assert stop_outcome == ("stopped_unconfirmed" if awaiting_custody else "stopped")
    # Every cancellation path carried the stop's real reason (never generic fallback).
    assert cancel_invocations, "Expected handle_interrupted_turn to cancel locally"
    assert all(c["reason"] == "Lead pivoted away from this subtask." for c in cancel_invocations)
    assert all(c["send_response"] is False for c in cancel_invocations), (
        "handle_interrupted_turn must suppress its own reply because stop_reason was pre-recorded"
    )
    if awaiting_custody:
        assert cancel_replies == [], "awaiting_custody stop must never emit a premature reply"
    else:
        assert cancel_replies == [{"task_id": "sub_c33", "reason": "Lead pivoted away from this subtask."}]
    assert "sub_c33" not in worker.runtime_housekeeping.stop_reasons_by_task_id


@pytest.mark.asyncio
@pytest.mark.parametrize("awaiting_custody", [False, True], ids=["confirmed", "awaiting_custody"])
async def test_c38_slow_unwinding_turn_past_stop_grace_keeps_stop_reason_and_never_duplicates_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    awaiting_custody: bool,
) -> None:
    """C38: When a running turn registered in turn_execution.running_turns outlasts ACTIVE_STOP_GRACE_SECONDS,
    handle_task_stop's finally block preserves runtime_housekeeping.stop_reasons_by_task_id until handle_interrupted_turn
    consumes it — yielding exactly 1 cancel reply with the real reason (0 on awaiting_custody)."""

    from custom_agents.control_runtime import handle_interrupted_turn
    from custom_agents.protocol1_control_work import (
        DecodedTaskStop,
        Protocol1ControlCoordinator,
    )
    from custom_agents.task_manager import TaskManager
    from ua_kernel.ports.turn_context import TaskWork
    from custom_tools.tool_stop import ToolStop
    from custom_transport.protocol1.host_runtime import TEAM_SERVICES_ROLE

    monkeypatch.setattr("custom_agents.control_runtime.ACTIVE_STOP_GRACE_SECONDS", 0.05)

    now = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
    tm = TaskManager(
        storage_settings=StorageSettings(
            backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / f"c38_{awaiting_custody}.db"))
        )
    )
    tm.set_owner_identity("worker_1", "Researcher-1", TEAM, "Researcher")
    assert tm.add_task(
        Task(
            task_id="sub_c38",
            parent_task_id="root_c38",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Long running work",
        ),
        MessageHeader(from_agent_id="lead_1", to_agent_id="worker_1"),
        MessageMeta(msg_correlation_id="corr_c38", root_task_id="root_c38"),
        owner_person_id="person_1",
        protocol1_custody=True,
        awaiting_custody=awaiting_custody,
        protocol1_root_task_id="root_c38",
        protocol1_origin="delegation",
    )
    tm.update_main_task_state("sub_c38", ProgressState.IN_PROGRESS, format_timestamp(now))
    sub_info = tm.get_task_info("sub_c38")
    assert sub_info is not None

    cancel_replies: list[dict[str, Any]] = []

    async def _record_cancel_reply(_agent: Any, task: Any, _hdr: Any, _meta: Any, reason: str, **_kw: Any) -> None:
        cancel_replies.append({"task_id": task.task_id, "reason": reason})

    monkeypatch.setattr("custom_agents.control_runtime.send_task_cancel_response", _record_cancel_reply)

    worker = SimpleNamespace(
        id="worker_1",
        name="Researcher-1",
        team_id=TEAM,
        is_team_lead=False,
        mid_turn_steering={"enabled": True},
        task_manager=tm,
        protocol1=AgentProtocol1Collaborators(work_bridge=_SpyBridge(clock=_MutableClock(now))),
        turn_execution=AgentTurnExecutionState(
            pending_proactive_task_steering={},
            processed_task_steering_ids=set(),
            interrupted_turn_sessions={},
            pending_interrupt_responses={},
            running_turns={},
        ),
        runtime_housekeeping=AgentRuntimeHousekeepingState(
            stop_reasons_by_task_id={},
            stop_reply_owner_counts={},
        ),
        logger=logging.getLogger("test.c38"),
        worker_pool_state=AgentWorkerPoolState(),
    )
    worker.finalize_conversation_turn = AsyncMock(return_value=None)
    worker._discard_task_steering_memory = lambda **_kw: False
    worker.refresh_self_agent_state = AsyncMock(return_value=None)

    turn_started = asyncio.Event()
    allow_unwind = asyncio.Event()
    stop_reason_text = "Lead stopped obsolete branch after pivot."

    async def _slow_turn_body() -> None:
        turn_started.set()
        try:
            await asyncio.sleep(30.0)
        except asyncio.CancelledError:
            # Outlast ACTIVE_STOP_GRACE_SECONDS (0.05s) while unwinding tools before re-raising.
            await allow_unwind.wait()
            raise

    async def _turn_host() -> None:
        inner = asyncio.create_task(_slow_turn_body())
        worker.turn_execution.running_turns["sub_c38"] = TaskWork(
            task_id="sub_c38",
            turn_owner=inner,
            tool_stop=ToolStop(agent_id="worker_1", task_id="sub_c38"),
        )
        try:
            await inner
        except asyncio.CancelledError:
            await handle_interrupted_turn(worker, task_id="sub_c38", task_info=sub_info)
        finally:
            worker.turn_execution.running_turns.pop("sub_c38", None)

    host_task = asyncio.create_task(_turn_host())
    await asyncio.wait_for(turn_started.wait(), timeout=2.0)

    coord = Protocol1ControlCoordinator(agent_id="worker_1", logger=worker.logger)
    decoded_stop = DecodedTaskStop(
        task_id="sub_c38",
        stop_id="stop_c38",
        reason=stop_reason_text,
        cascade_to_subtasks=True,
        sender_agent_id=None,
        sender_runtime="team-services-1",
        sender_is_team_services=True,
        sender_is_lead=False,
        expires_at=now + timedelta(minutes=5),
    )
    verified_stop = SimpleNamespace(
        frame=SimpleNamespace(issuer=SimpleNamespace(runtime="team-services-1", agent=None)),
        certificate=SimpleNamespace(roles=(TEAM_SERVICES_ROLE,)),
        authority=None,
        session=None,
    )
    # handle_task_stop times out after 0.05s grace while inner turn is still blocked on allow_unwind.
    outcome = await coord.handle_task_stop(
        decoded_stop,
        verified_stop,  # type: ignore[arg-type]
        agent=worker,
        team_custody_repo=None,
        team_id=TEAM,
    )
    assert outcome == ("stopped_unconfirmed" if awaiting_custody else "stopped")
    # C38: Stop reason MUST still be preserved while the slow turn is unwinding!
    assert worker.runtime_housekeeping.stop_reasons_by_task_id.get("sub_c38") == stop_reason_text

    # Now let the slow turn finish unwinding into handle_interrupted_turn.
    allow_unwind.set()
    await asyncio.wait_for(host_task, timeout=2.0)

    assert "sub_c38" not in worker.runtime_housekeeping.stop_reasons_by_task_id
    if awaiting_custody:
        assert cancel_replies == [], "awaiting_custody must emit ZERO premature cancel replies even past grace"
    else:
        assert cancel_replies == [{"task_id": "sub_c38", "reason": stop_reason_text}]


@pytest.mark.asyncio
async def test_f1_hold_stays_open_during_async_attachment_verification_with_mid_turn_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F1: apply_protocol1_task_steer keeps the worker held until attachments, history, and pending guidance are persisted."""

    sub_info = _make_subtask_info("sub_f1", state=ProgressState.IN_PROGRESS)
    worker, _bridge, _tm = _make_worker_agent({"sub_f1": sub_info}, mid_turn_enabled=False)
    reg = get_worker_hold_registry(worker)
    now = datetime.now(timezone.utc)

    # Hold the worker first.
    await apply_protocol1_task_steer(
        worker,
        task_info=sub_info,
        decoded=DecodedTaskSteer(
            task_id="sub_f1",
            steer_id="hold:ps_f1:sub_f1",
            person_steering_id="ps_f1",
            action_type="hold",
            guidance_source=None,
            guidance_text=None,
            attachments=(),
            replied_message=None,
            sender_agent_id=None,
            sender_runtime="team-services-1",
            sender_is_team_services=True,
            sender_is_lead=False,
            expires_at=now + timedelta(seconds=60),
            issued_at=now,
        ),
        blob_store=None,
    )
    assert reg.is_actively_held("sub_f1") is True

    att_entered = asyncio.Event()
    release_att = asyncio.Event()

    async def _slow_keep_attachments(*_args: Any, **_kwargs: Any) -> list[Any]:
        att_entered.set()
        await release_att.wait()
        return []

    monkeypatch.setattr(
        "custom_agents.protocol1_control_work.verify_and_keep_protocol1_steer_attachments",
        _slow_keep_attachments,
    )

    waiter_task = asyncio.create_task(wait_for_steering_hold_before_commit(worker, "sub_f1"))
    steer_task = asyncio.create_task(
        apply_protocol1_task_steer(
            worker,
            task_info=sub_info,
            decoded=DecodedTaskSteer(
                task_id="sub_f1",
                steer_id="decide:ps_f1:sub_f1",
                person_steering_id="ps_f1",
                action_type="guidance",
                guidance_source="lead",
                guidance_text="Switch to US market only.",
                attachments=({"attachment_id": "att_1", "sha256": "abc"},),
                replied_message=None,
                sender_agent_id="lead_1",
                sender_runtime="team-services-1",
                sender_is_team_services=True,
                sender_is_lead=False,
                expires_at=now + timedelta(seconds=60),
                issued_at=now,
            ),
            blob_store=None,
        )
    )

    await asyncio.wait_for(att_entered.wait(), timeout=2.0)
    await asyncio.sleep(0.05)
    # While async attachment verification is in flight, hold MUST remain open so waiter does NOT wake early!
    assert reg.is_actively_held("sub_f1") is True
    assert not waiter_task.done()

    # Release attachment verification -> guidance persists and queues BEFORE hold clears and wakes waiter!
    release_att.set()
    outcome = await asyncio.wait_for(steer_task, timeout=2.0)
    assert outcome == "guidance_applied"
    wait_result = await asyncio.wait_for(waiter_task, timeout=2.0)
    assert wait_result == "released"
    assert reg.is_actively_held("sub_f1") is False
    pending = worker.turn_execution.pending_proactive_task_steering.get("sub_f1") or []
    assert len(pending) == 1 and pending[0].steering_id == "decide:ps_f1:sub_f1"


@pytest.mark.asyncio
async def test_f8_tool_interrupt_pause_clears_tools_in_progress_so_hold_emits_safe_point() -> None:
    """F8: mark_turn_ended clears paused/interrupted _tools_in_progress so a subsequent hold emits safe_point."""

    sub_info = _make_subtask_info("sub_f8", state=ProgressState.WAITING)
    worker, bridge, _tm = _make_worker_agent({"sub_f8": sub_info})
    reg = get_worker_hold_registry(worker)
    now = datetime.now(timezone.utc)

    # Simulate a tool call starting and pausing via ToolInterruptEvent (so AfterToolCallEvent never runs).
    reg.mark_turn_active("sub_f8")
    reg.begin_tool("sub_f8", "call_interrupt_1", "request_access", outward=False)
    assert reg.tools_in_progress("sub_f8") == ["request_access"]

    # Turn ends when Strands returns a paused interrupt result.
    reg.mark_turn_ended("sub_f8")
    assert reg.tools_in_progress("sub_f8") == []

    # Now task.steer(hold) arrives on the paused worker -> MUST emit BOTH immediate and safe_point accounts!
    await apply_protocol1_task_steer(
        worker,
        task_info=sub_info,
        decoded=DecodedTaskSteer(
            task_id="sub_f8",
            steer_id="hold:ps_f8:sub_f8",
            person_steering_id="ps_f8",
            action_type="hold",
            guidance_source=None,
            guidance_text=None,
            attachments=(),
            replied_message=None,
            sender_agent_id=None,
            sender_runtime="team-services-1",
            sender_is_team_services=True,
            sender_is_lead=False,
            expires_at=now + timedelta(seconds=60),
            issued_at=now,
        ),
        blob_store=None,
    )
    stages = [acct["stage_type"] for acct in bridge.accounts]
    assert stages == ["immediate", "safe_point"]


@pytest.mark.asyncio
async def test_f9_immediate_account_reports_inflight_outward_tools_as_outcome_unknown() -> None:
    """F9: In-flight outward tool calls appear in immediate task.account.held_actions with state='outcome_unknown'."""

    sub_info = _make_subtask_info("sub_f9", state=ProgressState.IN_PROGRESS)
    worker, bridge, _tm = _make_worker_agent({"sub_f9": sub_info})
    reg = get_worker_hold_registry(worker)
    now = datetime.now(timezone.utc)

    reg.mark_turn_active("sub_f9")
    reg.begin_tool("sub_f9", "call_local_1", "read_file", outward=False)
    reg.begin_tool("sub_f9", "call_outward_1", "send_email", outward=True)

    await apply_protocol1_task_steer(
        worker,
        task_info=sub_info,
        decoded=DecodedTaskSteer(
            task_id="sub_f9",
            steer_id="hold:ps_f9:sub_f9",
            person_steering_id="ps_f9",
            action_type="hold",
            guidance_source=None,
            guidance_text=None,
            attachments=(),
            replied_message=None,
            sender_agent_id=None,
            sender_runtime="team-services-1",
            sender_is_team_services=True,
            sender_is_lead=False,
            expires_at=now + timedelta(seconds=60),
            issued_at=now,
        ),
        blob_store=None,
    )
    immediate = next(acct for acct in bridge.accounts if acct["stage_type"] == "immediate")
    held_actions = immediate["held_actions"]
    assert len(held_actions) == 1
    assert held_actions[0]["action_id"] == "call_outward_1"
    assert held_actions[0]["action_type"] == "send_email"
    assert held_actions[0]["state"] == "outcome_unknown"
    assert "send_email" in held_actions[0]["summary"]

"""Phase 4 Step 5 (CP6): Unit tests for WorkerHoldRegistry, WorkerSteeringHoldPlugin, and protocol1_control_work hold/C02 routing."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Optional, cast

import pytest
from pydantic import BaseModel
from strands.hooks import (
    AfterToolCallEvent,
    BeforeModelCallEvent,
    BeforeToolCallEvent,
    HookRegistry,
)
from strands.tools.structured_output.structured_output_tool import StructuredOutputTool

from custom_agents.access_runtime import ACCESS_HOOK_ORDER
from custom_agents.agent_runtime_state import (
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
)
from custom_agents.worker_steering_hold import (
    HOLD_ENDED_WITHOUT_WORD_NOTE,
    STEERING_HOLD_TIMED_OUT_LOCALLY_EVENT,
    WorkerHoldRegistry,
    WorkerSteeringHoldPlugin,
    compute_local_hold_deadline,
    get_worker_hold_registry,
    is_outward_or_non_local_tool,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskHistoryEntry, TaskSteering
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    TaskHistoryImportance,
    TaskHistoryType,
)
from custom_messages.wire.encoding import format_timestamp
from custom_tools.runtime_context import task_work
from default_values import MAX_STEERING_HOLD_SECONDS
from protocol1_durable.durable_receiver import DeliveryRefused


class _DummyOutput(BaseModel):
    answer: str


class _MutableClock:
    def __init__(self, start: Optional[datetime] = None) -> None:
        self.now = start or datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> datetime:
        self.now = self.now + timedelta(seconds=seconds)
        return self.now


class _FakeTaskManager:
    def __init__(self, task_infos: dict[str, Any]) -> None:
        self._tasks = dict(task_infos)

    def get_task_info(self, task_id: str) -> Any:
        return self._tasks.get(task_id)

    def append_history_entry(
        self,
        task_id: str,
        summary: str,
        *,
        entry_type: TaskHistoryType = TaskHistoryType.TASK_EVENT,
        importance: TaskHistoryImportance = TaskHistoryImportance.NORMAL,
        details: Optional[dict[str, Any]] = None,
    ) -> Optional[TaskHistoryEntry]:
        info = self._tasks.get(task_id)
        if info is None:
            return None
        entry = TaskHistoryEntry(
            entry_type=entry_type,
            importance=importance,
            summary=summary,
            details=dict(details or {}),
        )
        info.task.execution_history.append(entry)
        return entry


class _SpyBridge:
    def __init__(self) -> None:
        self.accounts: list[dict[str, Any]] = []
        self.progress: list[dict[str, Any]] = []

    async def send_task_account(self, **kwargs: Any) -> Any:
        self.accounts.append(dict(kwargs))
        return SimpleNamespace(published=True)

    async def send_task_progress(self, **kwargs: Any) -> Any:
        self.progress.append(dict(kwargs))
        return SimpleNamespace(published=True)


def _make_task_info(
    *,
    task_id: str,
    parent_task_id: Optional[str],
    requester_agent: Optional[str] = "lead_1",
    custody_token: int = 1,
) -> Any:
    task = Task(
        task_id=task_id,
        parent_task_id=parent_task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Analyze Q4 numbers",
        task_state=[(ProgressState.IN_PROGRESS, "2026-12-06T12:00:00Z")],
    )
    response_key = requester_agent if requester_agent else "edge:edge-1"
    header = MessageHeader(
        from_agent_id=requester_agent or "gateway",
        to_agent_id="worker_1" if parent_task_id else "lead_1",
        response_routing_key=response_key,
    )
    return SimpleNamespace(
        task=task,
        state=ProgressState.IN_PROGRESS,
        header=header,
        meta=MessageMeta(conversation_id="conv_1"),
        custody_token=custody_token,
    )


def test_compute_local_hold_deadline_c13() -> None:
    """C13: Honor team frame.expires_at + margin when within bounds, else fall back to hold_seconds + margin."""

    t0 = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)
    # Normal operator-shortened 20s team hold -> expires_at + 10s margin = t0 + 30s.
    d1 = compute_local_hold_deadline(
        issued_at=t0,
        expires_at=t0 + timedelta(seconds=20),
        steering_hold_seconds=300,
        steering_hold_margin_seconds=10,
    )
    assert d1 == t0 + timedelta(seconds=30)

    # Missing expires_at -> fallback issued_at + hold_seconds + margin.
    d2 = compute_local_hold_deadline(
        issued_at=t0,
        expires_at=None,
        steering_hold_seconds=120,
        steering_hold_margin_seconds=15,
    )
    assert d2 == t0 + timedelta(seconds=135)

    # Non-positive or wildly overlong expires_at -> fallback.
    d3 = compute_local_hold_deadline(
        issued_at=t0,
        expires_at=t0 - timedelta(seconds=5),
        steering_hold_seconds=60,
        steering_hold_margin_seconds=10,
    )
    assert d3 == t0 + timedelta(seconds=70)

    d4 = compute_local_hold_deadline(
        issued_at=t0,
        expires_at=t0 + timedelta(seconds=MAX_STEERING_HOLD_SECONDS + 300),
        steering_hold_seconds=90,
        steering_hold_margin_seconds=5,
    )
    assert d4 == t0 + timedelta(seconds=95)


def test_registry_multi_session_and_cg1_extension_refresh_c04() -> None:
    """C04: Sessions key on person_steering_id; CG-1 refresh extends deadline without duplicating accounts."""

    clock = _MutableClock()
    reg = WorkerHoldRegistry(clock=clock)

    s1, is_new1 = reg.apply_hold(
        task_id="sub_1",
        steer_id="hold:ps_1:sub_1",
        person_steering_id="ps_1",
        issued_at=clock.now,
        expires_at=clock.now + timedelta(seconds=60),
        steering_hold_margin_seconds=15,
    )
    assert is_new1 is True
    assert s1 is not None
    assert s1.local_deadline == clock.now + timedelta(seconds=75)
    reg.mark_immediate_account_sent("sub_1", s1.session_key)
    reg.mark_safe_point_account_sent("sub_1", s1.session_key)

    # CG-1 extension refresh for ps_1 with a new steer_id: NOT a new hold, accounts stay sent!
    s1_ext, is_new_ext = reg.apply_hold(
        task_id="sub_1",
        steer_id="hold_ext:ps_1:sub_1",
        person_steering_id="ps_1",
        issued_at=clock.now + timedelta(seconds=30),
        expires_at=clock.now + timedelta(seconds=180),
        steering_hold_margin_seconds=15,
    )
    assert is_new_ext is False
    assert s1_ext is s1
    assert s1.local_deadline == clock.now + timedelta(seconds=195)
    assert s1.hold_steer_ids == ["hold:ps_1:sub_1", "hold_ext:ps_1:sub_1"]
    assert reg.sessions_needing_immediate_account("sub_1") == []
    assert reg.sessions_needing_safe_point_account("sub_1") == []

    # Second overlapping session ps_2 stays independent.
    s2, is_new2 = reg.apply_hold(
        task_id="sub_1",
        steer_id="hold:ps_2:sub_1",
        person_steering_id="ps_2",
        issued_at=clock.now + timedelta(seconds=40),
        expires_at=clock.now + timedelta(seconds=100),
        steering_hold_margin_seconds=15,
    )
    assert is_new2 is True
    assert len(reg.active_sessions("sub_1")) == 2

    # Clearing ps_1 leaves ps_2 actively held.
    cleared = reg.clear_hold("sub_1", person_steering_id="ps_1")
    assert [c.session_key for c in cleared] == ["ps_1"]
    assert reg.is_actively_held("sub_1") is True
    assert [s.session_key for s in reg.active_sessions("sub_1")] == ["ps_2"]

    # Legacy/direct release without person_steering_id clears all remaining holds.
    cleared_all = reg.clear_hold("sub_1", clear_all_if_unspecified=True)
    assert [c.session_key for c in cleared_all] == ["ps_2"]
    assert reg.is_actively_held("sub_1") is False


def test_registry_rebuild_from_history_c05() -> None:
    """C05: Worker restarts reconstruct active and locally-timed-out holds from task execution history."""

    clock = _MutableClock()
    t0 = clock.now
    history = [
        TaskHistoryEntry(
            entry_type=TaskHistoryType.TASK_EVENT,
            importance=TaskHistoryImportance.HIGH,
            summary="Hold 1 applied",
            details={
                "event": STEERING_HOLD_APPLIED_EVENT,
                "steer_id": "hold:ps_1:sub_1",
                "person_steering_id": "ps_1",
                "frame_issued_at": format_timestamp(t0),
                "frame_expires_at": format_timestamp(t0 + timedelta(seconds=60)),
                "deadline_utc": format_timestamp(t0 + timedelta(seconds=75)),
            },
        ),
        TaskHistoryEntry(
            entry_type=TaskHistoryType.TASK_EVENT,
            importance=TaskHistoryImportance.HIGH,
            summary="Hold 2 applied",
            details={
                "event": STEERING_HOLD_APPLIED_EVENT,
                "steer_id": "hold:ps_2:sub_1",
                "person_steering_id": "ps_2",
                "frame_issued_at": format_timestamp(t0),
                "frame_expires_at": format_timestamp(t0 + timedelta(seconds=120)),
                "deadline_utc": format_timestamp(t0 + timedelta(seconds=135)),
            },
        ),
        # ps_1 was cleared by guidance.
        TaskHistoryEntry(
            entry_type=TaskHistoryType.TASK_EVENT,
            importance=TaskHistoryImportance.HIGH,
            summary="Guidance applied for ps_1",
            details={
                "event": "task_steering_proactive_guidance_accepted",
                "steering_id": "decide:ps_1:sub_1",
                "steering": {
                    "steering_id": "decide:ps_1:sub_1",
                    "person_steering_id": "ps_1",
                },
            },
        ),
    ]

    reg = WorkerHoldRegistry(clock=clock)
    rebuilt = reg.rebuild_holds_from_history(task_id="sub_1", history=history)
    assert [s.session_key for s in rebuilt] == ["ps_2"]
    assert rebuilt[0].local_deadline == t0 + timedelta(seconds=135)
    assert rebuilt[0].immediate_account_sent is True
    assert reg.is_actively_held("sub_1") is True

    # Advancing past ps_2 deadline transitions rebuilt hold to local-only timeout!
    clock.advance(200)
    assert reg.is_actively_held("sub_1") is False
    assert reg.is_timed_out_locally("sub_1") is True
    assert reg.should_hold_outward_actions("sub_1") is True

    # Rebuilding with a recorded STEERING_HOLD_TIMED_OUT_LOCALLY_EVENT marks timeout already notified.
    history_with_timeout = [
        *history,
        TaskHistoryEntry(
            entry_type=TaskHistoryType.TASK_EVENT,
            importance=TaskHistoryImportance.HIGH,
            summary="Local timeout recorded",
            details={
                "event": STEERING_HOLD_TIMED_OUT_LOCALLY_EVENT,
                "steer_id": "hold:ps_2:sub_1",
                "person_steering_id": "ps_2",
            },
        ),
    ]
    reg2 = WorkerHoldRegistry(clock=clock)
    rebuilt2 = reg2.rebuild_holds_from_history(task_id="sub_1", history=history_with_timeout)
    assert len(rebuilt2) == 1
    assert rebuilt2[0].timed_out_locally is True
    assert rebuilt2[0].timeout_notified is True
    assert reg2.consume_unnotified_local_timeouts("sub_1") == []


@pytest.mark.asyncio
async def test_registry_cross_thread_wakeups_and_timeout_c09() -> None:
    """C09: Cross-thread release/stop wakeups never miss; local timeout returns 'timed_out' and keeps outward actions held."""

    reg = WorkerHoldRegistry()
    now = datetime.now(timezone.utc)
    reg.apply_hold(
        task_id="sub_wake",
        steer_id="hold:ps_1:sub_wake",
        person_steering_id="ps_1",
        issued_at=now,
        expires_at=now + timedelta(seconds=30),
        steering_hold_margin_seconds=5,
    )

    def _release_from_other_thread() -> None:
        time.sleep(0.05)
        reg.clear_hold("sub_wake", person_steering_id="ps_1")

    t = threading.Thread(target=_release_from_other_thread)
    t.start()
    outcome = await asyncio.wait_for(reg.wait_while_held("sub_wake"), timeout=2.0)
    t.join(timeout=2.0)
    assert outcome == "released"

    # Stop wakes wait_while_held immediately too.
    reg.apply_hold(
        task_id="sub_stop",
        steer_id="hold:ps_2:sub_stop",
        person_steering_id="ps_2",
        issued_at=now,
        expires_at=now + timedelta(seconds=30),
        steering_hold_margin_seconds=5,
    )

    def _stop_from_other_thread() -> None:
        time.sleep(0.05)
        reg.mark_stopped("sub_stop")

    t2 = threading.Thread(target=_stop_from_other_thread)
    t2.start()
    outcome2 = await asyncio.wait_for(reg.wait_while_held("sub_stop"), timeout=2.0)
    t2.join(timeout=2.0)
    assert outcome2 == "stopped"

    # Sync waiter woken from another thread.
    reg.apply_hold(
        task_id="sub_sync",
        steer_id="hold:ps_3:sub_sync",
        person_steering_id="ps_3",
        issued_at=now,
        expires_at=now + timedelta(seconds=30),
        steering_hold_margin_seconds=5,
    )
    sync_result: list[str] = []

    def _sync_waiter() -> None:
        sync_result.append(reg.wait_while_held_sync("sub_sync"))

    t3 = threading.Thread(target=_sync_waiter)
    t3.start()
    await asyncio.sleep(0.05)
    reg.clear_hold("sub_sync", person_steering_id="ps_3")
    t3.join(timeout=2.0)
    assert sync_result == ["released"]

    # Local timeout with fake clock returns 'timed_out' while keeping outward actions held.
    clock = _MutableClock()
    reg_to = WorkerHoldRegistry(clock=clock)
    reg_to.apply_hold(
        task_id="sub_to",
        steer_id="hold:ps_4:sub_to",
        person_steering_id="ps_4",
        issued_at=clock.now,
        expires_at=clock.now + timedelta(seconds=10),
        steering_hold_margin_seconds=5,
    )

    async def _advance_soon() -> None:
        await asyncio.sleep(0.05)
        clock.advance(20)

    adv_task = asyncio.create_task(_advance_soon())
    outcome_to = await asyncio.wait_for(
        reg_to.wait_while_held("sub_to", max_poll_interval=0.02),
        timeout=2.0,
    )
    await adv_task
    assert outcome_to == "timed_out"
    assert reg_to.is_actively_held("sub_to") is False
    assert reg_to.is_timed_out_locally("sub_to") is True
    assert reg_to.should_hold_outward_actions("sub_to") is True


def test_is_outward_or_non_local_tool_catalog_backed() -> None:
    """Catalog-backed classifier distinguishes local read-only tools from outward/state-changing tools."""

    agent = SimpleNamespace(id="worker_1")
    structured = StructuredOutputTool(_DummyOutput)
    assert is_outward_or_non_local_tool(agent, "_DummyOutput", {}, selected_tool=structured) is False

    # Local read-only function tools -> False.
    for local_tool in ("file_read", "knowledge_search", "calculator", "web_artifact_inspect"):
        assert is_outward_or_non_local_tool(agent, local_tool, {}) is False, local_tool
    assert is_outward_or_non_local_tool(agent, "call_tool", {"name": "file_read", "inputs": {}}) is False

    # Outward, state-changing, code, web, script, wait, and unregistered tools -> True.
    for outward_tool in (
        "file_write",
        "shell",
        "searxng",
        "exa_search",
        "run_tool_script",
        "wait",
        "set_up_tools",
        "unregistered_mcp_send_email",
    ):
        assert is_outward_or_non_local_tool(agent, outward_tool, {}) is True, outward_tool
    assert is_outward_or_non_local_tool(agent, "call_tool", {"name": "file_write", "inputs": {}}) is True
    assert is_outward_or_non_local_tool(agent, "call_tool", {"name": "call_tool"}) is True


@pytest.mark.asyncio
async def test_worker_steering_hold_plugin_pre_access_ordering_and_local_timeout() -> None:
    """WorkerSteeringHoldPlugin cancels outward tools BEFORE AccessDecisionHook (zero spent grants) and blocks at safe point."""

    clock = _MutableClock()
    agent = SimpleNamespace(
        id="worker_1",
        turn_execution=AgentTurnExecutionState(),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    reg = WorkerHoldRegistry(clock=clock)
    agent.turn_execution.worker_hold_registry = reg

    safe_points: list[tuple[str, list[str]]] = []
    timeouts: list[tuple[str, list[str]]] = []
    access_checked: list[str] = []

    async def _on_safe_point(task_id: str, sessions: list[Any]) -> None:
        safe_points.append((task_id, [s.initial_steer_id for s in sessions]))

    async def _on_timeout(task_id: str, sessions: list[Any]) -> None:
        timeouts.append((task_id, [s.initial_steer_id for s in sessions]))

    async def _spy_access_hook(event: BeforeToolCallEvent) -> None:
        if event.cancel_tool:
            return
        access_checked.append(str(event.tool_use.get("name")))

    plugin = WorkerSteeringHoldPlugin(
        agent,
        on_safe_point=_on_safe_point,
        on_local_timeout=_on_timeout,
    )
    hooks = HookRegistry()
    plugin.register_hooks(hooks)
    hooks.add_callback(BeforeToolCallEvent, _spy_access_hook, order=ACCESS_HOOK_ORDER)

    reg.apply_hold(
        task_id="sub_1",
        steer_id="hold:ps_1:sub_1",
        person_steering_id="ps_1",
        issued_at=clock.now,
        expires_at=clock.now + timedelta(seconds=20),
        steering_hold_margin_seconds=10,
    )

    dummy_strands: Any = SimpleNamespace()
    with task_work("sub_1"):
        # 1. Outward tool is cancelled BEFORE AccessDecisionHook -> zero one-time grants spent!
        write_ev = BeforeToolCallEvent(
            agent=dummy_strands,
            selected_tool=cast(Any, SimpleNamespace(tool_name="file_write")),
            tool_use={"toolUseId": "tu_write_1", "name": "file_write", "input": {"path": "a.txt"}},
            invocation_state={},
        )
        await hooks.invoke_callbacks_async(write_ev)
        assert write_ev.cancel_tool
        assert json.loads(str(write_ev.cancel_tool))["status"] == "held_for_steering"
        assert access_checked == []
        assert len(reg.held_actions("sub_1")) == 1

        # 2. Local read-only tool passes through and tracks in-flight tool until AfterToolCallEvent.
        read_ev = BeforeToolCallEvent(
            agent=dummy_strands,
            selected_tool=cast(Any, SimpleNamespace(tool_name="file_read")),
            tool_use={"toolUseId": "tu_read_1", "name": "file_read", "input": {"path": "a.txt"}},
            invocation_state={},
        )
        await hooks.invoke_callbacks_async(read_ev)
        assert not read_ev.cancel_tool
        assert access_checked == ["file_read"]
        assert reg.tools_in_progress("sub_1") == ["file_read"]

        after_read_ev = AfterToolCallEvent(
            agent=dummy_strands,
            selected_tool=cast(Any, SimpleNamespace(tool_name="file_read")),
            tool_use={"toolUseId": "tu_read_1", "name": "file_read", "input": {}},
            invocation_state={},
            result={"toolUseId": "tu_read_1", "status": "success", "content": []},
        )
        await hooks.invoke_callbacks_async(after_read_ev)
        assert reg.tools_in_progress("sub_1") == []

        # 3. BeforeModelCallEvent emits safe_point and waits until local timeout fires!
        async def _expire_soon() -> None:
            await asyncio.sleep(0.05)
            clock.advance(40)

        exp_task = asyncio.create_task(_expire_soon())
        model_ev = BeforeModelCallEvent(agent=dummy_strands)
        await asyncio.wait_for(hooks.invoke_callbacks_async(model_ev), timeout=2.0)
        await exp_task
        assert safe_points == [("sub_1", ["hold:ps_1:sub_1"])]
        assert timeouts == [("sub_1", ["hold:ps_1:sub_1"])]

        # 4. After local timeout: outward tool is STILL held with HOLD_ENDED_WITHOUT_WORD_NOTE (zero grants spent)!
        write_after_to = BeforeToolCallEvent(
            agent=dummy_strands,
            selected_tool=cast(Any, SimpleNamespace(tool_name="file_write")),
            tool_use={"toolUseId": "tu_write_2", "name": "file_write", "input": {"path": "b.txt"}},
            invocation_state={},
        )
        await hooks.invoke_callbacks_async(write_after_to)
        payload = json.loads(str(write_after_to.cancel_tool))
        assert payload["status"] == "held_after_steering_timeout"
        assert HOLD_ENDED_WITHOUT_WORD_NOTE in payload["reason"]
        assert access_checked == ["file_read"]


@pytest.mark.asyncio
async def test_apply_protocol1_task_steer_hold_refresh_release_and_c02_subtask_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CP6 + C02 + C04 + C07: Hold accounts, CG-1 no-duplicate-account refresh, C02 worker guidance, steering_seen receipts."""

    scheduled_wakes: list[str] = []
    monkeypatch.setattr(
        "custom_agents.pending_work_runtime.schedule_pending_work",
        lambda a: scheduled_wakes.append(str(getattr(a, "id", "-"))),
    )

    sub_info = _make_task_info(task_id="sub_1", parent_task_id="root_1", requester_agent="lead_1", custody_token=3)
    root_info = _make_task_info(task_id="root_1", parent_task_id=None, requester_agent=None, custody_token=2)
    tm = _FakeTaskManager({"sub_1": sub_info, "root_1": root_info})
    bridge = _SpyBridge()
    agent = SimpleNamespace(
        id="worker_1",
        team_id="team-1",
        task_manager=tm,
        protocol1=AgentProtocol1Collaborators(work_bridge=bridge),
        turn_execution=AgentTurnExecutionState(
            pending_proactive_task_steering={},
            processed_task_steering_ids=set(),
        ),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )

    recorded_guidance: list[TaskSteering] = []
    person_guidance_calls: list[str] = []

    async def _rec_guidance(_agent: Any, task_id: str, steering: TaskSteering, *, applied: bool = False) -> bool:
        recorded_guidance.append(steering)
        tm.append_history_entry(
            task_id,
            f"Guidance recorded: {steering.guidance_text}",
            details={
                "event": "task_steering_proactive_guidance_accepted",
                "steering_id": steering.steering_id,
                "dedupe_key": steering.steering_id,
                "steering": steering.model_dump(mode="json"),
            },
        )
        return True

    def _saved_guidance(task_info: Any, batch_exists: Any = None) -> tuple[dict[str, Any], set[str]]:
        _ = batch_exists
        keys = {
            str((e.details or {}).get("steering_id"))
            for e in task_info.task.execution_history
            if (e.details or {}).get("event") == "task_steering_proactive_guidance_accepted"
        }
        return {}, keys

    async def _person_guidance(_agent: Any, *, task_info: Any, decoded: Any, keep_files: Any) -> str:
        _ = keep_files
        person_guidance_calls.append(f"{task_info.task.task_id}:{decoded.steer_id}")
        return "guidance_applied"

    # Intentionally turn mid-turn steering OFF to prove C02 still accepts session guidance on subtasks!
    from custom_agents._ports import PROTOCOL1_TASK_STEERING_PORT

    prev_steering_impl = PROTOCOL1_TASK_STEERING_PORT._impl
    PROTOCOL1_TASK_STEERING_PORT._impl = SimpleNamespace(
        record_guidance_history=_rec_guidance,
        saved_proactive_guidance=_saved_guidance,
        mid_turn_steering_enabled=lambda _a: False,
        apply_person_task_steer=_person_guidance,
    )
    try:
        t0 = datetime.now(timezone.utc)
        # 1. Idle subtask hold emits immediate AND safe_point accounts!
        res1 = await apply_protocol1_task_steer(
            agent,
            task_info=sub_info,
            decoded=DecodedTaskSteer(
                task_id="sub_1",
                steer_id="hold:ps_1:sub_1",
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
                expires_at=t0 + timedelta(seconds=60),
                issued_at=t0,
            ),
            blob_store=None,
        )
        assert res1 == "hold_recorded"
        assert [a["stage_type"] for a in bridge.accounts] == ["immediate", "safe_point"]
        hold_entries = [
            e for e in sub_info.task.execution_history
            if (e.details or {}).get("event") == STEERING_HOLD_APPLIED_EVENT
        ]
        assert len(hold_entries) == 1
        assert hold_entries[0].details["frame_issued_at"] == format_timestamp(t0)
        assert hold_entries[0].details["frame_expires_at"] == format_timestamp(t0 + timedelta(seconds=60))
        assert hold_entries[0].details["deadline_utc"]

        # 2. CG-1 refresh hold (same person_steering_id, new steer_id) emits ZERO duplicate accounts (C04)!
        bridge.accounts.clear()
        res_ext = await apply_protocol1_task_steer(
            agent,
            task_info=sub_info,
            decoded=DecodedTaskSteer(
                task_id="sub_1",
                steer_id="hold_ext:ps_1:sub_1",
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
                expires_at=t0 + timedelta(seconds=180),
                issued_at=t0 + timedelta(seconds=30),
            ),
            blob_store=None,
        )
        assert res_ext == "hold_refreshed"
        assert bridge.accounts == []

        # 3. C02: Subtask receives person_as_is from team_services while mid_turn_steering is OFF!
        #    MUST clear hold FIRST, NEVER call person_guidance hook, queue guidance, and emit steering_seen!
        res_guid = await apply_protocol1_task_steer(
            agent,
            task_info=sub_info,
            decoded=DecodedTaskSteer(
                task_id="sub_1",
                steer_id="decide:ps_1:sub_1",
                person_steering_id="ps_1",
                action_type="guidance",
                guidance_source="person_as_is",
                guidance_text="Switch to US Q4 numbers only.",
                attachments=(),
                replied_message=None,
                sender_agent_id=None,
                sender_runtime="team-services-1",
                sender_is_team_services=True,
                sender_is_lead=False,
                expires_at=t0 + timedelta(seconds=300),
                issued_at=t0 + timedelta(seconds=40),
            ),
            blob_store=None,
        )
        assert res_guid == "guidance_applied"
        assert person_guidance_calls == []
        assert get_worker_hold_registry(agent).is_actively_held("sub_1") is False
        assert recorded_guidance[-1].person_steering_id == "ps_1"
        assert recorded_guidance[-1].guidance_source == "person_as_is"
        assert bridge.progress[-1]["steering_seen"] == "decide:ps_1:sub_1"
        assert bridge.progress[-1]["custody_token"] == 3

        # 4. Active-turn hold emits immediate ONLY (no premature safe_point while turn is active).
        reg = get_worker_hold_registry(agent)
        reg.mark_turn_active("sub_1")
        reg.begin_tool("sub_1", "call_1", "file_read")
        bridge.accounts.clear()
        res_active_hold = await apply_protocol1_task_steer(
            agent,
            task_info=sub_info,
            decoded=DecodedTaskSteer(
                task_id="sub_1",
                steer_id="hold:ps_2:sub_1",
                person_steering_id="ps_2",
                action_type="hold",
                guidance_source=None,
                guidance_text=None,
                attachments=(),
                replied_message=None,
                sender_agent_id=None,
                sender_runtime="team-services-1",
                sender_is_team_services=True,
                sender_is_lead=False,
                expires_at=t0 + timedelta(seconds=120),
                issued_at=t0 + timedelta(seconds=60),
            ),
            blob_store=None,
        )
        assert res_active_hold == "hold_recorded"
        assert [a["stage_type"] for a in bridge.accounts] == ["immediate"]
        assert bridge.accounts[0]["tools_in_progress"] == ["fn:files"]

        # 5. Release clears hold and emits steering_seen receipt.
        bridge.progress.clear()
        res_rel = await apply_protocol1_task_steer(
            agent,
            task_info=sub_info,
            decoded=DecodedTaskSteer(
                task_id="sub_1",
                steer_id="rel:ps_2:sub_1",
                person_steering_id="ps_2",
                action_type="release",
                guidance_source=None,
                guidance_text=None,
                attachments=(),
                replied_message=None,
                sender_agent_id=None,
                sender_runtime="team-services-1",
                sender_is_team_services=True,
                sender_is_lead=False,
                expires_at=t0 + timedelta(seconds=300),
                issued_at=t0 + timedelta(seconds=65),
            ),
            blob_store=None,
        )
        assert res_rel == "release_recorded"
        assert reg.is_actively_held("sub_1") is False
        assert bridge.progress[-1]["steering_seen"] == "rel:ps_2:sub_1"
        assert len(scheduled_wakes) == 2
        assert any(
            (e.details or {}).get("event") == STEERING_RELEASE_APPLIED_EVENT
            for e in sub_info.task.execution_history
        )

        # 6. C02 + C07: Root task person_as_is DOES route to person_guidance and emits steering_seen!
        bridge.progress.clear()
        res_root = await apply_protocol1_task_steer(
            agent,
            task_info=root_info,
            decoded=DecodedTaskSteer(
                task_id="root_1",
                steer_id="steer:ps_root:root_1",
                person_steering_id="ps_root",
                action_type="guidance",
                guidance_source="person_as_is",
                guidance_text="Actually prioritize EMEA.",
                attachments=(),
                replied_message=None,
                sender_agent_id=None,
                sender_runtime="team-services-1",
                sender_is_team_services=True,
                sender_is_lead=False,
                expires_at=t0 + timedelta(seconds=300),
                issued_at=t0 + timedelta(seconds=70),
            ),
            blob_store=None,
        )
        assert res_root == "guidance_applied"
        assert person_guidance_calls == ["root_1:steer:ps_root:root_1"]
        assert bridge.progress[-1]["steering_seen"] == "steer:ps_root:root_1"

        # 7. Plain non-session subtask guidance with mid-turn steering OFF is still refused!
        with pytest.raises(DeliveryRefused) as exc_info:
            await apply_protocol1_task_steer(
                agent,
                task_info=sub_info,
                decoded=DecodedTaskSteer(
                    task_id="sub_1",
                    steer_id="plain_lead_1",
                    person_steering_id=None,
                    action_type="guidance",
                    guidance_source="lead",
                    guidance_text="Ad-hoc lead note",
                    attachments=(),
                    replied_message=None,
                    sender_agent_id="lead_1",
                    sender_runtime="lead-host-1",
                    sender_is_team_services=False,
                    sender_is_lead=True,
                    expires_at=t0 + timedelta(seconds=300),
                    issued_at=t0 + timedelta(seconds=80),
                ),
                blob_store=None,
            )
        assert exc_info.value.reason == "task_closed"

        # 8. C02 + C05: Subtask guidance clears hold FIRST even when refused (empty text) and persists release.
        reg.apply_hold(
            task_id="sub_1",
            steer_id="hold:ps_empty:sub_1",
            person_steering_id="ps_empty",
            issued_at=t0 + timedelta(seconds=90),
            expires_at=t0 + timedelta(seconds=200),
            steering_hold_margin_seconds=10,
        )
        assert reg.is_actively_held("sub_1") is True
        with pytest.raises(DeliveryRefused) as empty_exc:
            await apply_protocol1_task_steer(
                agent,
                task_info=sub_info,
                decoded=DecodedTaskSteer(
                    task_id="sub_1",
                    steer_id="decide:ps_empty:sub_1",
                    person_steering_id="ps_empty",
                    action_type="guidance",
                    guidance_source="person_as_is",
                    guidance_text="   ",
                    attachments=(),
                    replied_message=None,
                    sender_agent_id=None,
                    sender_runtime="team-services-1",
                    sender_is_team_services=True,
                    sender_is_lead=False,
                    expires_at=t0 + timedelta(seconds=300),
                    issued_at=t0 + timedelta(seconds=95),
                ),
                blob_store=None,
            )
        assert empty_exc.value.reason == "task_unknown"
        assert reg.is_actively_held("sub_1") is False
        assert any(
            (e.details or {}).get("event") == STEERING_RELEASE_APPLIED_EVENT
            and (e.details or {}).get("person_steering_id") == "ps_empty"
            for e in sub_info.task.execution_history
        )
    finally:
        PROTOCOL1_TASK_STEERING_PORT._impl = prev_steering_impl


@pytest.mark.asyncio
async def test_handle_task_stop_wakes_held_worker_immediately_c09() -> None:
    """C09: Protocol1ControlCoordinator.handle_task_stop marks task stopped on WorkerHoldRegistry before stop_task_execution."""

    from custom_agents.protocol1_control_work import (
        DecodedTaskStop,
        Protocol1ControlCoordinator,
    )

    sub_info = _make_task_info(task_id="sub_stop_1", parent_task_id="root_1", requester_agent="lead_1")
    tm = _FakeTaskManager({"sub_stop_1": sub_info})
    tm.is_terminal_state = lambda state: state in {ProgressState.COMPLETED, ProgressState.CANCELLED, ProgressState.FAILED}  # type: ignore[attr-defined]
    tm.get_task_from_db = lambda _tid: None  # type: ignore[attr-defined]
    agent = SimpleNamespace(
        id="worker_1",
        team_id="team-1",
        task_manager=tm,
        turn_execution=AgentTurnExecutionState(),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )

    reg = get_worker_hold_registry(agent)
    now = datetime.now(timezone.utc)
    reg.apply_hold(
        task_id="sub_stop_1",
        steer_id="hold:ps_stop:sub_stop_1",
        person_steering_id="ps_stop",
        issued_at=now,
        expires_at=now + timedelta(seconds=60),
        steering_hold_margin_seconds=10,
    )
    wait_task = asyncio.create_task(reg.wait_while_held("sub_stop_1"))
    await asyncio.sleep(0.02)
    assert not wait_task.done()

    stopped_seen_inside_executor: list[bool] = []

    async def _fake_stop_executor(*_args: Any, **_kwargs: Any) -> None:
        stopped_seen_inside_executor.append(reg.is_stopped("sub_stop_1"))

    coord = Protocol1ControlCoordinator(agent_id="worker_1")
    verified_stub = SimpleNamespace(
        certificate=SimpleNamespace(roles=("team_services",)),
        session=None,
        authority=None,
        frame=SimpleNamespace(issuer=SimpleNamespace(agent=None, runtime="team-services-1")),
    )
    from custom_agents._ports import PROTOCOL1_TASK_STOP_PORT

    prev_stop_impl = PROTOCOL1_TASK_STOP_PORT._impl
    PROTOCOL1_TASK_STOP_PORT._impl = SimpleNamespace(stop_task_execution=_fake_stop_executor)
    try:
        outcome = await coord.handle_task_stop(
            DecodedTaskStop(
                task_id="sub_stop_1",
                stop_id="stop_1",
                reason="Lead cancelled subtask",
                cascade_to_subtasks=True,
                sender_agent_id=None,
                sender_runtime="team-services-1",
                sender_is_team_services=True,
                sender_is_lead=False,
                expires_at=now + timedelta(seconds=60),
            ),
            verified_stub,  # type: ignore[arg-type]
            agent=agent,
            team_custody_repo=None,
            team_id="team-1",
        )
        assert outcome == "stopped"
        assert stopped_seen_inside_executor == [True]
        assert await asyncio.wait_for(wait_task, timeout=2.0) == "stopped"
    finally:
        PROTOCOL1_TASK_STOP_PORT._impl = prev_stop_impl

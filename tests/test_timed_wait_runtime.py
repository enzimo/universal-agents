"""Runtime tests for durable timed waits: A2 pause/resume, A3 restart recovery, C01/C05/C06/C08 invariants."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from strands import Agent
from strands.models import Model

from custom_agents.default_tools import builtin_tool_catalog
from custom_agents import (
    durable_wait_runtime,
    paused_wait_resume,
    runtime_recovery,
    scheduled_runtime,
    task_steering_runtime,
    timed_wait_runtime,
    timed_waits as timed_waits_rules,
)
from custom_agents.pool_intake import may_take_pool_task
from custom_agents.schedule_store import ScheduleStore
from custom_agents.sdk.strands.changes_first import (
    DURABLE_WAIT_END_TURN_TEXT,
    ChangesFirstToolExecutor,
    DurableWaitStopHook,
)
from custom_agents.strands_parts import StrandsParts
from custom_agents.task_human_interaction_blockers import (
    get_human_interaction_blocker,
    record_human_interaction_blocker,
)
from custom_agents.task_manager import TaskManager
from custom_agents.timed_wait_runtime import (
    finish_timed_wait,
    resume_due_timed_waits,
    seconds_until_next_resume,
    stage_timed_wait,
)
from custom_agents.timed_waits import (
    TIMED_WAIT_ENDED_EVENT,
    TIMED_WAIT_KIND,
    TIMED_WAIT_STARTED_EVENT,
    WAIT_TOOL_NAME,
    WaitLedger,
    timed_wait_record,
)
from custom_messages.contracts.access_v2 import TaskContextV1
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    ScheduleManagementClass,
)
from custom_tools.providers.timed_waits import wait
from custom_tools.runtime_context import DurableWaitPaused, set_agent_ref, task_work
from custom_tools.tool_stop import ToolStop
from runtime_settings.timed_waits import TimedWaitLimits
from tests.broker_access_support import (
    TEST_TEAM,
    forget_task_context_keys,
    use_scheduler_key,
)

BASE_TIME = datetime(2026, 11, 26, 12, 0, 0, tzinfo=timezone.utc)
AGENT_ID = "agent-worker-tw"
TASK_ID = "task-timed-wait-1"


class _ScriptedWaitModel(Model):
    """Drives a real Strands Agent through scripted tool-call steps, then echoes tool results in text."""

    def __init__(self, steps: list[list[tuple[str, str, dict[str, Any]]]]) -> None:
        self.steps = steps
        self.step = 0
        self.observed_tool_results: list[dict[str, Any]] = []

    def update_config(self, **config: Any) -> None:
        pass

    def get_config(self) -> dict[str, Any]:
        return {"model_id": "scripted-timed-wait"}

    async def structured_output(self, *args: Any, **kwargs: Any):
        raise AssertionError("No structured_output call expected")
        yield

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.step += 1
        for msg in messages or ():
            if msg.get("role") != "user":
                continue
            for block in msg.get("content") or ():
                result = block.get("toolResult")
                if isinstance(result, dict):
                    for part in result.get("content") or ():
                        text = part.get("text")
                        if isinstance(text, str):
                            try:
                                parsed = json.loads(text)
                                if isinstance(parsed, dict) and parsed not in self.observed_tool_results:
                                    self.observed_tool_results.append(parsed)
                            except json.JSONDecodeError:
                                pass
        yield {"messageStart": {"role": "assistant"}}
        if self.step <= len(self.steps):
            for call_id, name, tool_input in self.steps[self.step - 1]:
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": call_id, "name": name}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(tool_input)}}}}
                yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            return
        summary = json.dumps(self.observed_tool_results, sort_keys=True)
        yield {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": f"finished:{summary}"}}}
        yield {"contentBlockStop": {"contentBlockIndex": 0}}
        yield {"messageStop": {"stopReason": "end_turn"}}


class _FakeWake:
    def __init__(self) -> None:
        self.count = 0

    def set(self) -> None:
        self.count += 1


class _EmptyInbox:
    capacity = 16

    def __len__(self) -> int:
        return 0

    async def stored_team_id(self) -> str | None:
        return None

    async def clear(self) -> None:
        return None

    async def restore(self) -> bool:
        return False


def _make_strands_agent(model: Model, *, tools: list[Any] | None = None) -> Agent:
    """Build a real Strands Agent wired with ChangesFirstToolExecutor and DurableWaitStopHook."""
    catalog = builtin_tool_catalog()
    return Agent(
        model=model,
        tools=list(tools) if tools is not None else [wait],
        tool_executor=ChangesFirstToolExecutor(catalog.record_kind, pauses_turn_of=catalog.pauses_turn),
        hooks=[DurableWaitStopHook()],
        callback_handler=None,
    )


def _make_runtime_agent(
    db_path: Path,
    *,
    task_id: str = TASK_ID,
    meta: MessageMeta | None = None,
    schedule_store: Any = None,
    add_initial_task: bool = True,
) -> SimpleNamespace:
    manager = TaskManager(db_path=str(db_path))
    manager.set_owner_identity(AGENT_ID, "Worker", TEST_TEAM, "Worker")
    if add_initial_task:
        assert manager.add_task(
            Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="redeploy check"),
            MessageHeader(from_agent_id="scheduler"),
            meta or MessageMeta(),
            owner_person_id=None,
        )
        assert manager.get_next_task_to_process() == task_id
        manager.update_main_task_state(task_id, ProgressState.IN_PROGRESS, BASE_TIME.isoformat())

    exit_event = asyncio.Event()
    wake = _FakeWake()
    fake_store = schedule_store or SimpleNamespace(get_earliest_fire_time=lambda **_k: None)
    agent = SimpleNamespace(
        id=AGENT_ID,
        name="Worker",
        team_id=TEST_TEAM,
        named_agent_type="Worker",
        is_team_lead=False,
        task_manager=manager,
        timed_wait_limits=TimedWaitLimits(),
        authorization_config={"enabled": True},
        tools=[wait],
        _processed_task_steering_ids=set(),
        _pending_proactive_task_steering={},
        _scheduler_wake=wake,
        _schedule_store=fake_store,
        _worker_ready=True,
        _pool_draining=False,
        _provider_cooldown_until=None,
        paused=False,
        is_executing=False,
        same_role_runtime_takeover_enabled=False,
        deferred_inbox=_EmptyInbox(),
        get_exit_event=lambda: exit_event,
        subtask_watchdog_interval_seconds=60.0,
        _agent_id_by_name={},
        named_agent_type_queue_map={},
        team_comms=SimpleNamespace(send_message=AsyncMock()),
        _set_active_execution_context=lambda tid: ToolStop(agent_id=AGENT_ID, task_id=tid),
        _clear_active_execution_context=lambda: None,
        _refresh_self_agent_state=AsyncMock(),
        _recover_stalled_subtasks=AsyncMock(),
        _logger=logging.getLogger("test.timed_wait_runtime"),
    )
    return agent


async def _run_real_scheduler_pass(agent: Any, monkeypatch: pytest.MonkeyPatch) -> float | None:
    """Invoke scheduled_runtime._scheduler_pass with unrelated housekeeping stubbed out."""

    monkeypatch.setattr(scheduled_runtime, "observe_liveness", lambda _a: None)
    monkeypatch.setattr(scheduled_runtime, "check_queue_pressure", AsyncMock())
    monkeypatch.setattr(scheduled_runtime, "resume_decided_access_waits", AsyncMock(return_value=0))
    monkeypatch.setattr(scheduled_runtime, "resume_ended_setup_runs", AsyncMock(return_value=0))
    monkeypatch.setattr(scheduled_runtime, "process_pending_handbacks", AsyncMock())
    monkeypatch.setattr(scheduled_runtime, "take_over_orphaned_work", AsyncMock())
    monkeypatch.setattr(scheduled_runtime, "prune_departed_agent_rows_when_due", AsyncMock())
    monkeypatch.setattr(scheduled_runtime, "report_stuck_tasks_if_due", AsyncMock(), raising=False)
    monkeypatch.setattr(scheduled_runtime, "_run_scheduler_claim_cycle", AsyncMock(return_value=None), raising=False)
    monkeypatch.setattr(
        "custom_agents.agent_instantiation_service.renew_runtime_launch",
        lambda _a: None,
    )
    monkeypatch.setattr(scheduled_runtime, "_prune_expired_schedules_if_due", AsyncMock(), raising=False)
    monkeypatch.setattr(scheduled_runtime, "_schedule_claim_scope", AsyncMock(return_value=(False, False)), raising=False)
    monkeypatch.setattr(scheduled_runtime, "_report_stuck_work_if_due", AsyncMock(), raising=False)
    monkeypatch.setattr(scheduled_runtime, "_emit_scheduled_telemetry_if_due", AsyncMock(), raising=False)
    monkeypatch.setattr(scheduled_runtime, "check_stuck_work", AsyncMock(), raising=False)
    if not hasattr(agent, "_worker_launch"):
        agent._worker_launch = None
    if not hasattr(agent, "is_heartbeat_enabled"):
        agent.is_heartbeat_enabled = False
    return await scheduled_runtime._scheduler_pass(agent, {}, AsyncMock())


async def _invoke_and_pause(
    agent: Any,
    strands_agent: Agent,
    *,
    task_id: str = TASK_ID,
    prompt: Any = "Wait 10 minutes for redeploy, then report time.",
    parts: StrandsParts | None = None,
) -> tuple[Any, StrandsParts]:
    """Run the real Strands Agent and commit any pending durable wait via durable_wait_runtime."""

    use_parts = parts or StrandsParts(agent=strands_agent, loaded=SimpleNamespace(), sync=None)  # type: ignore[arg-type]
    task_info = agent.task_manager.get_task_info(task_id)
    set_agent_ref(agent)
    try:
        with task_work(task_id, can_pause=True) as work:
            work.strands = use_parts
            result = await strands_agent.invoke_async(prompt)
            if work.pending_wait is not None:
                paused = await durable_wait_runtime.pause_for_durable_wait(
                    agent,
                    task=task_info.task,
                    msg_meta=task_info.meta,
                    wait_request=work.pending_wait,
                )
                assert isinstance(paused, DurableWaitPaused)
    finally:
        set_agent_ref(None)
    return result, use_parts


# -- A2: real Strands agent + real wait tool + real scheduler pass ---------------------------


@pytest.mark.asyncio
async def test_a2_wait_pauses_frees_slot_and_resumes_through_scheduler_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now_box = [BASE_TIME]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_box[0])
    woken: list[Any] = []
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", woken.append)

    agent = _make_runtime_agent(tmp_path / "manager.db")
    model = _ScriptedWaitModel([[("tu-wait-1", "wait", {"minutes": 10, "reason": "Portainer redeploy"})]])
    strands_agent = _make_strands_agent(model)

    # 1. Model calls real wait(10, ...): hook exits turn cleanly without a second model call,
    # frees worker slot, wakes scheduler, keeps zero sticky Strands state, sends no NATS msg.
    result, _parts = await _invoke_and_pause(agent, strands_agent)
    assert result.stop_reason == "end_turn"
    assert model.step == 1
    assert agent.team_comms.send_message.await_count == 0
    assert agent._scheduler_wake.count == 1

    mgr = agent.task_manager
    task_info = mgr.get_task_info(TASK_ID)
    assert task_info is not None
    assert task_info.state == ProgressState.WAITING
    assert mgr.task_state.current_in_progress_task_id is None
    assert may_take_pool_task(agent) is True

    blocker = get_human_interaction_blocker(mgr, TASK_ID)
    assert blocker is not None
    assert blocker["kind"] == TIMED_WAIT_KIND
    assert str(blocker["wait_id"]).startswith("timed_wait_")
    assert blocker["minutes"] == 10
    assert blocker["reason"] == "Portainer redeploy"
    assert blocker["resume_at"] == (BASE_TIME + timedelta(minutes=10)).isoformat()

    # Idle sleep caps to the remaining wait time when closer than watchdog/max sleep.
    now_box[0] = BASE_TIME + timedelta(minutes=9, seconds=55)
    sleep_s = await scheduled_runtime._idle_sleep_seconds(agent, can_claim_scheduled_work=False)
    assert 4.0 <= sleep_s <= 6.0

    # 2. Scheduler pass before due does nothing.
    now_box[0] = BASE_TIME + timedelta(minutes=9, seconds=59)
    assert await resume_due_timed_waits(agent) == 0
    assert mgr.get_task_info(TASK_ID).state == ProgressState.WAITING
    assert list(mgr.task_state.task_queue) == []

    # 3. Scheduler pass after due resumes atomically via resume_from_note.
    now_box[0] = BASE_TIME + timedelta(minutes=10, seconds=6)
    await _run_real_scheduler_pass(agent, monkeypatch)
    assert woken == [agent]
    assert get_human_interaction_blocker(mgr, TASK_ID) is None
    assert mgr.get_task_info(TASK_ID).state == ProgressState.ACCEPTED
    assert list(mgr.task_state.task_queue) == [TASK_ID]
    assert await seconds_until_next_resume(agent) is None

    note = mgr.read_runtime_resume_directive(TASK_ID) or ""
    assert "10-minute wait (Portainer redeploy) ended" in note
    assert "after 10.1 minutes" in note
    assert now_box[0].isoformat() in note
    assert DURABLE_WAIT_END_TURN_TEXT not in note

    # Both started and ended entries are in task history (and no sentinel text leaked).
    history = mgr.get_task_info(TASK_ID).task.execution_history
    events = [entry.details.get("event") for entry in history if entry.details]
    assert TIMED_WAIT_STARTED_EVENT in events
    assert TIMED_WAIT_ENDED_EVENT in events
    assert all(DURABLE_WAIT_END_TURN_TEXT not in (entry.summary or "") for entry in history)


# -- A3: simulated restart (no live session) -------------------------------------------------


@pytest.mark.asyncio
async def test_a3_restart_keeps_future_wait_and_resumes_due_wait_from_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now_box = [BASE_TIME]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_box[0])
    woken: list[Any] = []
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", woken.append)

    db_path = tmp_path / "manager.db"
    before = _make_runtime_agent(db_path, task_id="task-future")
    before.task_manager.add_task(
        Task(task_id="task-already-due", task_type=MessageMetaType.REQUEST, problem_statement="due during downtime"),
        MessageHeader(from_agent_id="scheduler"),
        MessageMeta(),
        owner_person_id=None,
    )
    before.task_manager.update_main_task_state("task-future", ProgressState.WAITING, BASE_TIME.isoformat())
    before.task_manager.update_main_task_state("task-already-due", ProgressState.WAITING, BASE_TIME.isoformat())

    future_rec = timed_wait_record(
        wait_id="wait-future",
        tool=WAIT_TOOL_NAME,
        tool_use_id="tu-future",
        minutes=10,
        reason="Portainer redeploy",
        requested_at=BASE_TIME.isoformat(),
        resume_at=(BASE_TIME + timedelta(minutes=10)).isoformat(),
    )
    due_rec = timed_wait_record(
        wait_id="wait-due",
        tool=WAIT_TOOL_NAME,
        tool_use_id="tu-due",
        minutes=2,
        reason="short cooldown",
        requested_at=BASE_TIME.isoformat(),
        resume_at=(BASE_TIME + timedelta(minutes=2)).isoformat(),
    )
    record_human_interaction_blocker(before.task_manager, "task-future", future_rec)
    record_human_interaction_blocker(before.task_manager, "task-already-due", due_rec)

    # Simulate restart at +5m: brand-new TaskManager on same SQLite.
    now_box[0] = BASE_TIME + timedelta(minutes=5)
    restarted_mgr = TaskManager(db_path=str(db_path))
    restarted_mgr.set_owner_identity(AGENT_ID, "Worker", TEST_TEAM, "Worker")
    restarted_mgr.restore_runtime_state()
    after = _make_runtime_agent(db_path, add_initial_task=False)
    after.task_manager = restarted_mgr

    await runtime_recovery.recover_runtime_after_restart(after)

    # task-already-due was resumed from a note during startup recovery (wake=False).
    assert restarted_mgr.get_task_info("task-already-due").state == ProgressState.ACCEPTED
    assert "task-already-due" in restarted_mgr.task_state.task_queue
    assert get_human_interaction_blocker(restarted_mgr, "task-already-due") is None
    due_note = restarted_mgr.read_runtime_resume_directive("task-already-due") or ""
    assert "2-minute wait (short cooldown) ended" in due_note

    # task-future stays WAITING (NOT re-queued early).
    assert restarted_mgr.get_task_info("task-future").state == ProgressState.WAITING
    assert "task-future" not in restarted_mgr.task_state.task_queue
    assert get_human_interaction_blocker(restarted_mgr, "task-future") is not None

    # Scheduler pass before +10m still leaves task-future WAITING.
    now_box[0] = BASE_TIME + timedelta(minutes=9)
    assert await resume_due_timed_waits(after) == 0
    assert restarted_mgr.get_task_info("task-future").state == ProgressState.WAITING

    # Clock passes +10m: scheduler pass resumes task-future from a note at front of queue.
    now_box[0] = BASE_TIME + timedelta(minutes=10, seconds=5)
    assert await resume_due_timed_waits(after) == 1
    assert restarted_mgr.get_task_info("task-future").state == ProgressState.ACCEPTED
    assert restarted_mgr.task_state.task_queue[0] == "task-future"
    assert get_human_interaction_blocker(restarted_mgr, "task-future") is None
    assert woken == [after]
    future_note = restarted_mgr.read_runtime_resume_directive("task-future") or ""
    assert "10-minute wait (Portainer redeploy) ended" in future_note
    ended_entries = [
        entry.details
        for entry in restarted_mgr.get_task_info("task-future").task.execution_history
        if entry.details and entry.details.get("event") == TIMED_WAIT_ENDED_EVENT
    ]
    assert len(ended_entries) == 1
    assert ended_entries[0]["how"] == "note"


# -- C05: two waits in one step run sequentially and skip the second cleanly ----------------


@pytest.mark.asyncio
async def test_c05_two_waits_in_one_step_skips_second_and_runs_next_wait_on_fresh_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ChangesFirstToolExecutor runs pausing tools first and skips remaining calls once pending_wait is set."""
    now_box = [BASE_TIME]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_box[0])
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", lambda _a: None)

    agent = _make_runtime_agent(tmp_path / "manager.db")
    model1 = _ScriptedWaitModel(
        [
            [
                ("tu-w1", "wait", {"minutes": 5, "reason": "first step"}),
                ("tu-w2", "wait", {"minutes": 10, "reason": "second step"}),
            ]
        ]
    )
    res1, _parts = await _invoke_and_pause(agent, _make_strands_agent(model1))
    assert res1.stop_reason == "end_turn"
    assert model1.step == 1

    # Only first wait started (12:00 -> 12:05, 5m charged); second was skipped with 0 charge.
    mgr = agent.task_manager
    b1 = get_human_interaction_blocker(mgr, TASK_ID)
    assert b1 is not None and b1["minutes"] == 5
    assert b1["resume_at"] == (BASE_TIME + timedelta(minutes=5)).isoformat()
    assert WaitLedger.from_history(mgr.get_task_info(TASK_ID)).total_minutes == 5

    # Advance to 12:05 -> first wait ends; fresh turn runs second wait starting 12:05 -> 12:15.
    now_box[0] = BASE_TIME + timedelta(minutes=5)
    assert await resume_due_timed_waits(agent) == 1
    assert mgr.get_next_task_to_process() == TASK_ID
    mgr.update_main_task_state(TASK_ID, ProgressState.IN_PROGRESS, now_box[0].isoformat())

    model2 = _ScriptedWaitModel([[("tu-w2-fresh", "wait", {"minutes": 10, "reason": "second step"})]])
    res2, _parts2 = await _invoke_and_pause(agent, _make_strands_agent(model2))
    assert res2.stop_reason == "end_turn"
    assert model2.step == 1

    b2 = get_human_interaction_blocker(mgr, TASK_ID)
    assert b2 is not None and b2["minutes"] == 10
    assert b2["requested_at"] == (BASE_TIME + timedelta(minutes=5)).isoformat()
    assert b2["resume_at"] == (BASE_TIME + timedelta(minutes=15)).isoformat()
    assert WaitLedger.from_history(mgr.get_task_info(TASK_ID)).total_minutes == 15

    # At 12:10 second wait is NOT due; at 12:15 it resumes cleanly.
    now_box[0] = BASE_TIME + timedelta(minutes=10)
    assert await resume_due_timed_waits(agent) == 0

    now_box[0] = BASE_TIME + timedelta(minutes=15)
    assert await resume_due_timed_waits(agent) == 1
    assert get_human_interaction_blocker(mgr, TASK_ID) is None
    assert mgr.get_task_info(TASK_ID).state == ProgressState.ACCEPTED


# -- C06: start-time refusal commits atomically via requeue_task_with_note -------------------


@pytest.mark.asyncio
async def test_c06_stage_timed_wait_refuses_without_charging_and_requeues_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from access_control.identity import ENV_SCHEDULER_SIGNING_KEY, ISSUER_SCHEDULER, ContextSigner

    use_scheduler_key(monkeypatch)
    now_box = [datetime.now(timezone.utc).replace(second=0, microsecond=0)]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_box[0])
    woken: list[Any] = []
    monkeypatch.setattr(timed_wait_runtime, "schedule_pending_work", woken.append)
    try:
        db_path = tmp_path / "team.db"
        store = ScheduleStore(db_path=str(db_path))
        next_fire = now_box[0] + timedelta(minutes=11)
        store.add(
            ScheduledMessage(
                schedule_id="sched-tight",
                management_class=ScheduleManagementClass.USER,
                payload=Task(task_id="t-tight", task_type=MessageMetaType.REQUEST, problem_statement="tight"),
                interval_ms=11 * 60 * 1000,
                repeat_count=None,
                next_fire_at=next_fire.isoformat(),
                enabled=True,
            )
        )
        signer = ContextSigner.from_value(ISSUER_SCHEDULER, os.environ[ENV_SCHEDULER_SIGNING_KEY])
        signed = signer.sign(
            TaskContextV1(
                context_id="ctx-tight",
                issuer=ISSUER_SCHEDULER,
                team_id=TEST_TEAM,
                person_id="alice",
                person_roles=("member",),
                schedule_id="sched-tight",
                issued_at_utc=now_box[0],
                expires_at_utc=now_box[0] + timedelta(hours=1),
            )
        )
        meta = MessageMeta(gateway_context=GatewayContext(task_context=signed))
        agent = _make_runtime_agent(db_path, meta=meta, schedule_store=store)

        # Tool runs at t+0 (10m fits before next_fire at t+11m) and requests durable wait.
        model = _ScriptedWaitModel([[("tu-tight", "wait", {"minutes": 10, "reason": "tight fit"})]])
        strands_agent = _make_strands_agent(model)
        set_agent_ref(agent)
        try:
            with task_work(TASK_ID, can_pause=True) as work:
                result = await strands_agent.invoke_async("wait 10m")
                assert result.stop_reason == "end_turn"
                assert work.pending_wait is not None
                # Clock advances 2 minutes before pause_for_durable_wait runs -> t+12m >= t+11m -> refused at start!
                now_box[0] = now_box[0] + timedelta(minutes=2)
                task_info = agent.task_manager.get_task_info(TASK_ID)
                paused = await durable_wait_runtime.pause_for_durable_wait(
                    agent,
                    task=task_info.task,
                    msg_meta=task_info.meta,
                    wait_request=work.pending_wait,
                )
                assert isinstance(paused, DurableWaitPaused)
        finally:
            set_agent_ref(None)

        # Nothing charged, no blocker left, task atomically re-queued at front with refusal directive.
        mgr = agent.task_manager
        assert WaitLedger.from_history(mgr.get_task_info(TASK_ID)).total_minutes == 0
        assert get_human_interaction_blocker(mgr, TASK_ID) is None
        assert mgr.get_task_info(TASK_ID).state == ProgressState.ACCEPTED
        assert list(mgr.task_state.task_queue) == [TASK_ID]
        assert woken == [agent]
        directive = mgr.read_runtime_resume_directive(TASK_ID) or ""
        assert "refused" in directive.lower()
        assert "next run" in directive.lower()
    finally:
        forget_task_context_keys()


# -- C01: early due-check race between blocker save and ProgressState.WAITING ----------------


@pytest.mark.asyncio
async def test_c01_due_wait_between_stage_and_waiting_resumes_immediately_after_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C01: a due check firing while IN_PROGRESS leaves the blocker intact; finish_timed_wait resumes once WAITING commits."""
    now_box = [BASE_TIME]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_box[0])
    woken: list[Any] = []
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", woken.append)

    agent = _make_runtime_agent(tmp_path / "manager.db")
    mgr = agent.task_manager
    reason = {
        "kind": TIMED_WAIT_KIND,
        "wait_id": "wait-race",
        "tool": WAIT_TOOL_NAME,
        "tool_use_id": "tu-race",
        "minutes": 1,
        "reason": "short race",
    }

    # 1. Stage writes charge + blocker while task is still IN_PROGRESS.
    decision = await stage_timed_wait(
        agent, task_id=TASK_ID, wait_id="wait-race", reason=reason, msg_meta=MessageMeta()
    )
    assert decision.action == "record"
    assert mgr.get_task_info(TASK_ID).state == ProgressState.IN_PROGRESS
    assert get_human_interaction_blocker(mgr, TASK_ID) is not None

    # 2. Clock jumps past resume_at BEFORE ProgressState.WAITING commits.
    #    Scheduler pass sees IN_PROGRESS and refuses to consume the blocker.
    now_box[0] = BASE_TIME + timedelta(minutes=2)
    assert await resume_due_timed_waits(agent) == 0
    assert mgr.get_task_info(TASK_ID).state == ProgressState.IN_PROGRESS
    assert get_human_interaction_blocker(mgr, TASK_ID) is not None

    # 3. Now WAITING commits, and finish_timed_wait notices the wait is already due and resumes immediately!
    mgr.update_main_task_state(TASK_ID, ProgressState.WAITING, now_box[0].isoformat())
    assert await finish_timed_wait(agent, decision) is True
    assert mgr.get_task_info(TASK_ID).state == ProgressState.ACCEPTED
    assert list(mgr.task_state.task_queue) == [TASK_ID]
    assert get_human_interaction_blocker(mgr, TASK_ID) is None
    assert woken == [agent]
    ended = [
        e.details
        for e in mgr.get_task_info(TASK_ID).task.execution_history
        if (e.details or {}).get("event") == TIMED_WAIT_ENDED_EVENT
    ]
    assert len(ended) == 1


@pytest.mark.asyncio
async def test_c09_second_wait_on_fresh_turn_with_existing_blocker_returns_to_waiting_without_orphaning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C09: a task woken while holding an earlier wait record that calls wait() again returns to WAITING on the earlier record."""
    from tests.test_runtime_owner_boundaries import build_turn_owner

    now_box = [BASE_TIME]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_box[0])
    agent = _make_runtime_agent(tmp_path / "c09_defer.db")
    mgr = agent.task_manager

    # First 10-minute wait is already saved on disk.
    model1 = _ScriptedWaitModel([[("tu-first", "wait", {"minutes": 10, "reason": "first deploy"})]])
    await _invoke_and_pause(agent, _make_strands_agent(model1))
    first_blocker = get_human_interaction_blocker(mgr, TASK_ID)
    assert first_blocker is not None and first_blocker["minutes"] == 10

    # Two minutes later another wake-up runs a fresh turn (setting IN_PROGRESS) without removing the blocker.
    now_box[0] = BASE_TIME + timedelta(minutes=2)
    mgr.update_main_task_state(TASK_ID, ProgressState.IN_PROGRESS, now_box[0].isoformat())

    model2 = _ScriptedWaitModel([[("tu-second", "wait", {"minutes": 3, "reason": "second deploy"})]])
    strands2 = _make_strands_agent(model2)

    async def invoke_second(prompt: str, **_kwargs: Any) -> Any:
        set_agent_ref(agent)
        try:
            return await strands2.invoke_async(prompt)
        finally:
            set_agent_ref(None)

    executor, _ = build_turn_owner(
        invoke=invoke_second,
        guidance=deque(["", ""]),
        committed=[],
        cleared=[],
        task_operations={
            "read_runtime_resume_directive": mgr.read_runtime_resume_directive,
            "read_partial_tool_call_limit": mgr.read_partial_tool_call_limit,
            "release_turn_start_notes": mgr.release_turn_start_notes,
            "record_turn_work": mgr.record_turn_work,
        },
    )

    async def pause_op(*, task: Task, msg_meta: MessageMeta, wait_request: Any, start_notes: Any = None) -> Any:
        return await durable_wait_runtime.pause_for_durable_wait(
            agent, task=task, msg_meta=msg_meta, wait_request=wait_request, start_notes=start_notes
        )

    executor.effects = dataclasses.replace(executor.effects, pause_for_durable_wait=pause_op)
    info = mgr.get_task_info(TASK_ID)
    assert info is not None
    with task_work(TASK_ID, can_pause=True):
        out = await executor.process_llm_interaction(info.task, info.header, info.meta)

    assert isinstance(out, DurableWaitPaused)
    assert out.wait_id == first_blocker["wait_id"]
    # Task is back in WAITING on the earlier record, NOT stuck IN_PROGRESS, and not double-charged!
    assert mgr.get_task_info(TASK_ID).state == ProgressState.WAITING
    assert mgr.task_state.current_in_progress_task_id is None
    assert get_human_interaction_blocker(mgr, TASK_ID)["wait_id"] == first_blocker["wait_id"]
    assert WaitLedger.from_history(mgr.get_task_info(TASK_ID)).total_minutes == 10


@pytest.mark.asyncio
async def test_c09_refused_wait_whose_requeue_fails_raises_instead_of_returning_paused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C09: if a start-time refused wait cannot re-queue a still-running task, raise instead of returning DurableWaitPaused."""
    from custom_agents import timed_wait_runtime as twr
    from custom_tools.runtime_context import DurableWaitRequest

    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: BASE_TIME)
    agent = _make_runtime_agent(tmp_path / "c09_refuse_fail.db")
    mgr = agent.task_manager
    monkeypatch.setattr(twr, "requeue_task_with_note", lambda *_a, **_k: False)

    # Invalid minutes (0) triggers start-time refusal without charging.
    req = DurableWaitRequest(
        kind=TIMED_WAIT_KIND,
        wait_id="wait-refuse-fail",
        reason={"kind": TIMED_WAIT_KIND, "wait_id": "wait-refuse-fail", "minutes": 0, "reason": "bad"},
        tool_name=WAIT_TOOL_NAME,
        tool_use_id="tu-bad",
    )
    info = mgr.get_task_info(TASK_ID)
    assert info is not None
    with pytest.raises(RuntimeError, match="Could not re-queue task"):
        await durable_wait_runtime.pause_for_durable_wait(agent, task=info.task, msg_meta=info.meta, wait_request=req)


@pytest.mark.asyncio
async def test_c12_task_query_turn_refuses_waiting_tool_via_prepare_invocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C12: LLMTurnExecutor._prepare_invocation sets can_pause=False for TaskQuery turns so wait() is refused."""
    from custom_messages.contracts.task_v1 import TaskQuery
    from tests.test_runtime_owner_boundaries import build_turn_owner

    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: BASE_TIME)
    agent = _make_runtime_agent(tmp_path / "c12_query.db")
    mgr = agent.task_manager
    model = _ScriptedWaitModel([[("tu-query-wait", "wait", {"minutes": 5, "reason": "query turn"})]])
    strands_agent = _make_strands_agent(model)

    async def invoke_query(prompt: str, **_kwargs: Any) -> Any:
        set_agent_ref(agent)
        try:
            await strands_agent.invoke_async(prompt)
            return turn_result
        finally:
            set_agent_ref(None)

    executor, turn_result = build_turn_owner(
        invoke=invoke_query,
        guidance=deque(["", ""]),
        committed=[],
        cleared=[],
        task_operations={
            "read_runtime_resume_directive": mgr.read_runtime_resume_directive,
            "read_partial_tool_call_limit": mgr.read_partial_tool_call_limit,
            "release_turn_start_notes": mgr.release_turn_start_notes,
            "record_turn_work": mgr.record_turn_work,
        },
    )

    async def answer_query(**_kwargs: Any) -> TaskQuery:
        return TaskQuery(query_type=MessageMetaType.RESPONSE, message="answered", parent_task_id=TASK_ID)

    executor.effects = dataclasses.replace(
        executor.effects,
        execute_turn_decision_outbox=answer_query,
        history_task_id_for_content=lambda content: getattr(content, "task_id", None) or content.parent_task_id,
    )
    query = TaskQuery(query_type=MessageMetaType.REQUEST, message="Status?", parent_task_id=TASK_ID)
    with task_work(TASK_ID, can_pause=True) as work:
        out = await executor.process_llm_interaction(query, MessageHeader(from_agent_id="lead"), MessageMeta())
        assert work.can_pause is False
        assert work.pending_wait is None

    assert isinstance(out, TaskQuery)
    assert any(r.get("status") == "refused" and "cannot pause" in r.get("reason", "").lower() for r in model.observed_tool_results)
    assert WaitLedger.from_history(mgr.get_task_info(TASK_ID)).total_minutes == 0


# -- Anomaly isolation and backoff -----------------------------------------------------------


@pytest.mark.asyncio
async def test_executing_state_anomaly_and_per_task_failure_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    now_box = [BASE_TIME + timedelta(minutes=10)]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_box[0])
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", lambda _a: None)

    agent = _make_runtime_agent(tmp_path / "manager.db", task_id="task-exec")
    record_human_interaction_blocker(
        agent.task_manager,
        "task-exec",
        timed_wait_record(
            wait_id="wait-exec",
            tool=WAIT_TOOL_NAME,
            tool_use_id="tu-exec",
            minutes=5,
            reason="anomaly",
            requested_at=BASE_TIME.isoformat(),
            resume_at=(BASE_TIME + timedelta(minutes=5)).isoformat(),
        ),
    )

    for tid, wid in (("task-bad", "wait-bad"), ("task-good", "wait-good")):
        agent.task_manager.add_task(
            Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement=tid),
            MessageHeader(from_agent_id="scheduler"),
            MessageMeta(),
            owner_person_id=None,
        )
        agent.task_manager.update_main_task_state(tid, ProgressState.WAITING, BASE_TIME.isoformat())
        record_human_interaction_blocker(
            agent.task_manager,
            tid,
            timed_wait_record(
                wait_id=wid,
                tool=WAIT_TOOL_NAME,
                tool_use_id=f"tu-{tid}",
                minutes=5,
                reason=tid,
                requested_at=BASE_TIME.isoformat(),
                resume_at=(BASE_TIME + timedelta(minutes=5)).isoformat(),
            ),
        )

    orig_resume = timed_wait_runtime._resume_task_from_note

    async def flaky_resume(a: Any, *, task_id: str, blocker: dict[str, Any], now: datetime, wake: bool) -> bool:
        if task_id == "task-bad":
            raise RuntimeError("transient sqlite error")
        return await orig_resume(a, task_id=task_id, blocker=blocker, now=now, wake=wake)

    monkeypatch.setattr(timed_wait_runtime, "_resume_task_from_note", flaky_resume)

    with caplog.at_level(logging.WARNING):
        resumed = await resume_due_timed_waits(agent)

    assert resumed == 1
    assert agent.task_manager.get_task_info("task-exec").state == ProgressState.IN_PROGRESS
    assert agent.task_manager.get_task_info("task-bad").state == ProgressState.WAITING
    assert agent.task_manager.get_task_info("task-good").state == ProgressState.ACCEPTED
    assert "event=timed_wait_executing_with_blocker" in caplog.text
    assert "event=timed_wait_resume_failed" in caplog.text


@pytest.mark.asyncio
async def test_c19_unresumable_overdue_wait_backs_off_idle_sleep_and_warns_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    due_at = BASE_TIME + timedelta(minutes=5)
    now_box = [due_at]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_box[0])

    agent = _make_runtime_agent(tmp_path / "manager.db", task_id="task-exec")
    record_human_interaction_blocker(
        agent.task_manager,
        "task-exec",
        timed_wait_record(
            wait_id="wait-exec",
            tool=WAIT_TOOL_NAME,
            tool_use_id="tu-exec",
            minutes=5,
            reason="anomaly",
            requested_at=BASE_TIME.isoformat(),
            resume_at=due_at.isoformat(),
        ),
    )

    sleeps: list[float] = []
    with caplog.at_level(logging.DEBUG, logger="custom_agents.timed_wait_runtime"):
        for overdue_seconds in (0, 20, 60, 180, 10800):
            now_box[0] = due_at + timedelta(seconds=overdue_seconds)
            assert await resume_due_timed_waits(agent) == 0
            sleeps.append(await scheduled_runtime._idle_sleep_seconds(agent, can_claim_scheduled_work=False))

    assert sleeps == [1.0, 10.0, 30.0, 60.0, 60.0]

    warnings = [
        rec
        for rec in caplog.records
        if rec.levelno == logging.WARNING and "event=timed_wait_executing_with_blocker" in rec.getMessage()
    ]
    debugs = [
        rec
        for rec in caplog.records
        if rec.levelno == logging.DEBUG and "event=timed_wait_executing_with_blocker" in rec.getMessage()
    ]
    assert len(warnings) == 1
    assert len(debugs) == 4

    # An overdue unresumable wait must not mask a healthy upcoming wait that comes due sooner.
    agent.task_manager.add_task(
        Task(task_id="task-upcoming", task_type=MessageMetaType.REQUEST, problem_statement="healthy wait"),
        MessageHeader(from_agent_id="scheduler"),
        MessageMeta(),
        owner_person_id=None,
    )
    agent.task_manager.update_main_task_state("task-upcoming", ProgressState.WAITING, now_box[0].isoformat())
    record_human_interaction_blocker(
        agent.task_manager,
        "task-upcoming",
        timed_wait_record(
            wait_id="wait-up",
            tool=WAIT_TOOL_NAME,
            tool_use_id="tu-up",
            minutes=1,
            reason="healthy",
            requested_at=now_box[0].isoformat(),
            resume_at=(now_box[0] + timedelta(seconds=5)).isoformat(),
        ),
    )
    assert await scheduled_runtime._idle_sleep_seconds(agent, can_claim_scheduled_work=False) == pytest.approx(5.0)


@pytest.mark.asyncio
async def test_c19_repeated_resume_failure_warns_once_and_prunes_after_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    due_at = BASE_TIME + timedelta(minutes=5)
    now_box = [due_at + timedelta(seconds=10)]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_box[0])
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", lambda _a: None)

    agent = _make_runtime_agent(tmp_path / "manager.db", task_id="task-flaky")
    agent.task_manager.update_main_task_state("task-flaky", ProgressState.WAITING, BASE_TIME.isoformat())
    record_human_interaction_blocker(
        agent.task_manager,
        "task-flaky",
        timed_wait_record(
            wait_id="wait-flaky",
            tool=WAIT_TOOL_NAME,
            tool_use_id="tu-flaky",
            minutes=5,
            reason="transient error",
            requested_at=BASE_TIME.isoformat(),
            resume_at=due_at.isoformat(),
        ),
    )

    fail = [True]
    orig_resume = timed_wait_runtime._resume_task_from_note

    async def sometimes_fails(a: Any, *, task_id: str, blocker: dict[str, Any], now: datetime, wake: bool) -> bool:
        if fail[0]:
            raise RuntimeError("sqlite busy")
        return await orig_resume(a, task_id=task_id, blocker=blocker, now=now, wake=wake)

    monkeypatch.setattr(timed_wait_runtime, "_resume_task_from_note", sometimes_fails)

    with caplog.at_level(logging.DEBUG, logger="custom_agents.timed_wait_runtime"):
        assert await resume_due_timed_waits(agent) == 0
        now_box[0] = due_at + timedelta(seconds=40)
        assert await resume_due_timed_waits(agent) == 0
        assert await seconds_until_next_resume(agent) == pytest.approx(20.0)

        fail[0] = False
        assert await resume_due_timed_waits(agent) == 1

    warnings = [
        rec
        for rec in caplog.records
        if rec.levelno == logging.WARNING and "event=timed_wait_resume_failed" in rec.getMessage()
    ]
    debugs = [
        rec
        for rec in caplog.records
        if rec.levelno == logging.DEBUG and "event=timed_wait_resume_failed" in rec.getMessage()
    ]
    assert len(warnings) == 1
    assert len(debugs) == 1
    assert not getattr(agent, "_timed_wait_warned", set())


# -- A6: runtime work summary and stop/cancel cleanup ---------------------------------------


@pytest.mark.asyncio
async def test_a6_runtime_work_summary_describes_timed_wait_blocker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from custom_agents.manager_control_runtime import _runtime_work_root_summary

    now_box = [BASE_TIME + timedelta(minutes=2)]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_box[0])

    agent = _make_runtime_agent(tmp_path / "manager.db")
    agent.task_manager.update_main_task_state(TASK_ID, ProgressState.WAITING, BASE_TIME.isoformat())
    record_human_interaction_blocker(
        agent.task_manager,
        TASK_ID,
        timed_wait_record(
            wait_id="wait-sum",
            tool=WAIT_TOOL_NAME,
            tool_use_id="tu-sum",
            minutes=10,
            reason="Portainer redeploy",
            requested_at=BASE_TIME.isoformat(),
            resume_at=(BASE_TIME + timedelta(minutes=10)).isoformat(),
        ),
    )
    root = agent.task_manager.get_task_info(TASK_ID)
    running = await _runtime_work_root_summary(agent, root)
    assert running.blocker == "Waiting until 2026-11-26 12:10:00 UTC (10-minute wait: Portainer redeploy)."

    # After the timer ends while waiting for the scheduler pass / recovery.
    now_box[0] = BASE_TIME + timedelta(minutes=50)
    overdue_summary = await _runtime_work_root_summary(agent, root)
    assert (
        overdue_summary.blocker
        == "The 10-minute wait (Portainer redeploy) ended at 2026-11-26 12:10:00 UTC; "
        "waiting for the agent to resume the task."
    )


@pytest.mark.asyncio
async def test_a6_stopping_a_waiting_task_clears_blocker_and_never_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now_box = [BASE_TIME]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_box[0])
    woken: list[Any] = []
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", woken.append)

    agent = _make_runtime_agent(tmp_path / "manager.db")
    task_steering_runtime._register_terminal_task_steering_cleanup(agent)
    model = _ScriptedWaitModel([[("tu-stop", "wait", {"minutes": 10, "reason": "Portainer redeploy"})]])

    result, _parts = await _invoke_and_pause(agent, _make_strands_agent(model))
    assert result.stop_reason == "end_turn"
    assert get_human_interaction_blocker(agent.task_manager, TASK_ID) is not None

    # Stop/cancel the waiting task: terminal cleanup removes the blocker.
    now_box[0] = BASE_TIME + timedelta(minutes=2)
    cancelled = await agent.task_manager.operations_runtime.run(
        agent.task_manager.cancel_task,
        TASK_ID,
        "Stopped by person during timed wait.",
        now_box[0].isoformat(),
    )
    assert cancelled is True
    assert get_human_interaction_blocker(agent.task_manager, TASK_ID) is None

    # Past the original resume time, nothing resumes or schedules a wake.
    now_box[0] = BASE_TIME + timedelta(minutes=15)
    assert await resume_due_timed_waits(agent) == 0
    assert await seconds_until_next_resume(agent) is None
    assert woken == []
    assert TASK_ID not in agent.task_manager.task_state.task_queue


@pytest.mark.asyncio
async def test_crash_between_record_and_waiting_recovers_waits_and_delivers_note_to_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Charge and blocker persist before WAITING; a crash in that window recovers to WAITING,
    waits until due, resumes from a durable note, and delivers that note to the next model turn."""

    from tests.test_runtime_owner_boundaries import build_turn_owner

    now_box = [BASE_TIME]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_box[0])
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", lambda _a: None)

    db_path = tmp_path / "manager.db"
    agent = _make_runtime_agent(db_path)
    model = _ScriptedWaitModel([[("tu-crash", "wait", {"minutes": 10, "reason": "Portainer redeploy"})]])

    # Simulate process crash right before ProgressState.WAITING is saved.
    orig_update = agent.task_manager.update_main_task_state

    def crash_on_waiting(task_id: str, new_state: ProgressState, *args: Any, **kwargs: Any) -> bool:
        if new_state == ProgressState.WAITING:
            raise RuntimeError("simulated crash before WAITING")
        return orig_update(task_id, new_state, *args, **kwargs)

    monkeypatch.setattr(agent.task_manager, "update_main_task_state", crash_on_waiting)
    with pytest.raises(RuntimeError, match="simulated crash before WAITING"):
        await _invoke_and_pause(agent, _make_strands_agent(model))

    # Reload from SQLite in a fresh process: state is still IN_PROGRESS, but charge and blocker are durable.
    restarted_mgr = TaskManager(db_path=str(db_path))
    restarted_mgr.set_owner_identity(AGENT_ID, "Worker", TEST_TEAM, "Worker")
    restarted_mgr.restore_runtime_state()
    pre_recovery = restarted_mgr.get_task_info(TASK_ID)
    assert pre_recovery is not None
    assert pre_recovery.state == ProgressState.IN_PROGRESS
    assert WaitLedger.from_history(pre_recovery).total_minutes == 10
    saved_blocker = get_human_interaction_blocker(restarted_mgr, TASK_ID)
    assert saved_blocker is not None and saved_blocker["kind"] == TIMED_WAIT_KIND

    # Restart 2 minutes later (even past a short executing-task grace period): recovery moves it to WAITING.
    now_box[0] = BASE_TIME + timedelta(minutes=2)
    restarted = _make_runtime_agent(db_path, add_initial_task=False)
    restarted.task_manager = restarted_mgr
    restarted._recovery_retry_deadline_seconds = lambda: 1.0
    await runtime_recovery.recover_runtime_after_restart(restarted)

    assert restarted_mgr.get_task_info(TASK_ID).state == ProgressState.WAITING
    assert list(restarted_mgr.task_state.task_queue) == []
    assert get_human_interaction_blocker(restarted_mgr, TASK_ID) is not None

    # When the 10-minute wait ends, resume_due_timed_waits queues the task at front with its durable note.
    now_box[0] = BASE_TIME + timedelta(minutes=10, seconds=5)
    assert await resume_due_timed_waits(restarted) == 1
    assert restarted_mgr.get_task_info(TASK_ID).state == ProgressState.ACCEPTED
    assert list(restarted_mgr.task_state.task_queue) == [TASK_ID]
    assert get_human_interaction_blocker(restarted_mgr, TASK_ID) is None
    expected_note = timed_waits_rules.resume_note(saved_blocker, now=now_box[0])
    assert restarted_mgr.read_runtime_resume_directive(TASK_ID) == expected_note

    # Drain the queue and run the real turn owner to prove the saved note reaches the model prompt.
    assert restarted_mgr.get_next_task_to_process() == TASK_ID
    captured_prompts: list[str] = []

    async def capture_model_call(prompt: str, **_kwargs: Any) -> Any:
        captured_prompts.append(prompt)
        return turn_result

    executor, turn_result = build_turn_owner(
        invoke=capture_model_call,
        guidance=deque(["", ""]),
        committed=[],
        cleared=[],
        task_operations={
            "read_runtime_resume_directive": restarted_mgr.read_runtime_resume_directive,
            "read_partial_tool_call_limit": restarted_mgr.read_partial_tool_call_limit,
            "release_turn_start_notes": restarted_mgr.release_turn_start_notes,
        },
    )

    async def record_decision(*, incoming_content: Task, start_notes: Any = None, **_kwargs: Any) -> Task:
        assert restarted_mgr.create_turn_action_batch(incoming_content.task_id, [], release_notes=start_notes)
        return Task(task_id=incoming_content.task_id, task_type=MessageMetaType.RESPONSE, answer="done")

    executor.effects = dataclasses.replace(executor.effects, execute_turn_decision_outbox=record_decision)
    resumed_info = restarted_mgr.get_task_info(TASK_ID)
    assert resumed_info is not None
    response = await executor.process_llm_interaction(resumed_info.task, resumed_info.header, resumed_info.meta)

    assert response.answer == "done"
    assert len(captured_prompts) == 1
    assert expected_note in captured_prompts[0]
    assert "10-minute wait (Portainer redeploy) ended" in captured_prompts[0]
    assert restarted_mgr.read_runtime_resume_directive(TASK_ID) is None


@pytest.mark.asyncio
async def test_retried_resume_from_note_adds_only_one_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retrying a failed note-based resume at a later time keeps exactly one resume directive."""

    now_box = [BASE_TIME + timedelta(minutes=10, seconds=5)]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_box[0])
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", lambda _a: None)

    agent = _make_runtime_agent(tmp_path / "manager.db")
    agent.task_manager.update_main_task_state(TASK_ID, ProgressState.WAITING, BASE_TIME.isoformat())
    rec = timed_wait_record(
        wait_id="wait-retry",
        tool=WAIT_TOOL_NAME,
        tool_use_id="tu-retry",
        minutes=10,
        reason="Portainer redeploy",
        requested_at=BASE_TIME.isoformat(),
        resume_at=(BASE_TIME + timedelta(minutes=10)).isoformat(),
    )
    record_human_interaction_blocker(agent.task_manager, TASK_ID, rec)

    orig_persist = agent.task_manager._persist_runtime_state
    fail_once = [True]

    def flaky_persist(*args: Any, **kwargs: Any) -> None:
        if fail_once[0]:
            fail_once[0] = False
            raise RuntimeError("transient sqlite failure")
        orig_persist(*args, **kwargs)

    monkeypatch.setattr(agent.task_manager, "_persist_runtime_state", flaky_persist)
    assert await resume_due_timed_waits(agent) == 0
    assert get_human_interaction_blocker(agent.task_manager, TASK_ID) is not None
    assert agent.task_manager.read_runtime_resume_directive(TASK_ID) is None
    assert list(agent.task_manager.task_state.task_queue) == []

    now_box[0] = BASE_TIME + timedelta(minutes=12, seconds=5)
    assert await resume_due_timed_waits(agent) == 1
    assert get_human_interaction_blocker(agent.task_manager, TASK_ID) is None
    assert list(agent.task_manager.task_state.task_queue) == [TASK_ID]

    directive = agent.task_manager.read_runtime_resume_directive(TASK_ID) or ""
    assert directive == timed_waits_rules.resume_note(rec, now=now_box[0])
    assert directive.count("Portainer redeploy") == 1


@pytest.mark.asyncio
async def test_b2_charge_and_blocker_saved_in_one_write_and_failure_rolls_back_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#208 / B2 / C03: charge and blocker persist in one DB write; a failed write rolls back cleanly so a re-run charges once."""

    now_box = [BASE_TIME]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_box[0])
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", lambda _a: None)

    db_path = tmp_path / "manager.db"
    agent = _make_runtime_agent(db_path)
    manager = agent.task_manager
    before_snapshot = manager._export_runtime_state()

    persist_calls: list[int] = []
    history_calls: list[int] = []
    orig_persist = manager._persist_runtime_state
    orig_persist_history = manager.runtime_snapshot_coordinator.persist_task_history
    fail_once = [True]

    def counting_persist(*args: Any, **kwargs: Any) -> None:
        persist_calls.append(1)
        if fail_once[0]:
            fail_once[0] = False
            raise RuntimeError("simulated power loss during single write")
        orig_persist(*args, **kwargs)

    def counting_history(*args: Any, **kwargs: Any) -> bool:
        history_calls.append(1)
        return orig_persist_history(*args, **kwargs)

    monkeypatch.setattr(manager, "_persist_runtime_state", counting_persist)
    monkeypatch.setattr(manager.runtime_snapshot_coordinator, "persist_task_history", counting_history)

    reason = {
        "kind": TIMED_WAIT_KIND,
        "wait_id": "wait-first-attempt",
        "tool": WAIT_TOOL_NAME,
        "tool_use_id": "tu-1",
        "minutes": 10,
        "reason": "Portainer redeploy",
    }
    with pytest.raises(RuntimeError, match="simulated power loss during single write"):
        await stage_timed_wait(
            agent, task_id=TASK_ID, wait_id="wait-first-attempt", reason=reason, msg_meta=MessageMeta()
        )

    assert len(persist_calls) == 1
    assert history_calls == []
    assert manager._export_runtime_state() == before_snapshot
    assert WaitLedger.from_history(manager.get_task_info(TASK_ID)).total_minutes == 0
    assert get_human_interaction_blocker(manager, TASK_ID) is None

    reloaded = TaskManager(db_path=str(db_path))
    reloaded.set_owner_identity(AGENT_ID, "Worker", TEST_TEAM, "Worker")
    reloaded.restore_runtime_state()
    assert WaitLedger.from_history(reloaded.get_task_info(TASK_ID)).total_minutes == 0
    assert get_human_interaction_blocker(reloaded, TASK_ID) is None

    persist_calls.clear()
    reason_retry = {**reason, "wait_id": "wait-after-restart", "tool_use_id": "tu-2"}
    decision = await stage_timed_wait(
        agent, task_id=TASK_ID, wait_id="wait-after-restart", reason=reason_retry, msg_meta=MessageMeta()
    )
    assert decision.action == "record"
    assert len(persist_calls) == 1
    assert history_calls == []
    assert WaitLedger.from_history(manager.get_task_info(TASK_ID)).total_minutes == 10
    saved_blocker = get_human_interaction_blocker(manager, TASK_ID)
    assert saved_blocker is not None and saved_blocker["wait_id"] == "wait-after-restart"

    reloaded_after = TaskManager(db_path=str(db_path))
    reloaded_after.set_owner_identity(AGENT_ID, "Worker", TEST_TEAM, "Worker")
    reloaded_after.restore_runtime_state()
    assert WaitLedger.from_history(reloaded_after.get_task_info(TASK_ID)).total_minutes == 10
    reloaded_blocker = get_human_interaction_blocker(reloaded_after, TASK_ID)
    assert reloaded_blocker is not None and reloaded_blocker["wait_id"] == "wait-after-restart"


@pytest.mark.asyncio
async def test_b2_custody_loss_during_stage_timed_wait_guards_rollback_and_skips_wake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C03: TaskCustodyTakenOver returns skip without start log/wake; RuntimeCustodyLost does not restore into emptied state."""

    from storage.runtime_custody import CustodyStore, RuntimeCustodyLost

    now_box = [BASE_TIME]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_box[0])
    reason = {
        "kind": TIMED_WAIT_KIND,
        "wait_id": "wait-custody",
        "tool": WAIT_TOOL_NAME,
        "tool_use_id": "tu-c",
        "minutes": 5,
        "reason": "wait for build",
    }

    # Case A: TaskCustodyTakenOver drops just this task and returns normally.
    agent_a = _make_runtime_agent(tmp_path / "taken.db")
    wake_a = asyncio.Event()
    agent_a._scheduler_wake = wake_a

    def taken_over(*_args: Any, **_kwargs: Any) -> None:
        agent_a.task_manager._forget_task(TASK_ID)

    monkeypatch.setattr(agent_a.task_manager, "_persist_runtime_state", taken_over)
    with caplog.at_level(logging.INFO):
        decision_a = await stage_timed_wait(
            agent_a, task_id=TASK_ID, wait_id="wait-custody", reason=reason, msg_meta=MessageMeta()
        )
        assert await finish_timed_wait(agent_a, decision_a) is False
    assert decision_a.action == "skip"
    assert not wake_a.is_set()
    assert "event=timed_wait_started" not in caplog.text
    assert get_human_interaction_blocker(agent_a.task_manager, TASK_ID) is None

    # Case B: RuntimeCustodyLost empties the whole state and raises; rollback must not re-populate emptied state.
    agent_b = _make_runtime_agent(tmp_path / "lost.db")

    def whole_row_lost(*_args: Any, **_kwargs: Any) -> None:
        lost = RuntimeCustodyLost(AGENT_ID, CustodyStore.TASK_RUNTIME)
        agent_b.task_manager.runtime_snapshot_coordinator._release_lost_custody(lost)
        raise lost

    monkeypatch.setattr(agent_b.task_manager, "_persist_runtime_state", whole_row_lost)
    with pytest.raises(RuntimeCustodyLost):
        await stage_timed_wait(
            agent_b, task_id=TASK_ID, wait_id="wait-custody", reason=reason, msg_meta=MessageMeta()
        )
    assert agent_b.task_manager.task_state.tasks == {}
    assert agent_b.task_manager.task_state.human_interaction_blockers == {}


# -- C06 & C08: TurnExecutor durable-wait handling (no retry after wait, no sentinel leak) --


@pytest.mark.asyncio
async def test_c06_exception_after_pending_wait_skips_retry_and_commits_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C06: if invoke raises after pending_durable_wait is set, TurnExecutor does not retry and commits the pause."""
    from custom_tools.runtime_context import request_durable_wait
    from tests.test_runtime_owner_boundaries import build_turn_owner

    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: BASE_TIME)
    agent = _make_runtime_agent(tmp_path / "c06_retry.db")
    mgr = agent.task_manager
    invoke_calls = 0

    async def failing_after_wait(_prompt: str, **_kwargs: Any) -> Any:
        nonlocal invoke_calls
        invoke_calls += 1
        request_durable_wait(
            kind=TIMED_WAIT_KIND,
            wait_id="wait-exc-1",
            reason={
                "kind": TIMED_WAIT_KIND,
                "wait_id": "wait-exc-1",
                "tool": WAIT_TOOL_NAME,
                "tool_use_id": "tu-exc",
                "minutes": 5,
                "reason": "after tool pause",
            },
            tool_name=WAIT_TOOL_NAME,
            tool_use_id="tu-exc",
        )
        raise RuntimeError("transient post-tool sdk error")

    executor, _turn_result = build_turn_owner(
        invoke=failing_after_wait,
        guidance=deque(["", ""]),
        committed=[],
        cleared=[],
        task_operations={
            "read_runtime_resume_directive": mgr.read_runtime_resume_directive,
            "read_partial_tool_call_limit": mgr.read_partial_tool_call_limit,
            "release_turn_start_notes": mgr.release_turn_start_notes,
            "record_turn_work": mgr.record_turn_work,
        },
    )

    async def pause_op(*, task: Task, msg_meta: MessageMeta, wait_request: Any, start_notes: Any = None) -> Any:
        return await durable_wait_runtime.pause_for_durable_wait(
            agent, task=task, msg_meta=msg_meta, wait_request=wait_request, start_notes=start_notes
        )

    executor.effects = dataclasses.replace(executor.effects, pause_for_durable_wait=pause_op)
    info = mgr.get_task_info(TASK_ID)
    assert info is not None
    with task_work(TASK_ID, can_pause=True):
        out = await executor.process_llm_interaction(info.task, info.header, info.meta)

    assert invoke_calls == 1
    assert isinstance(out, DurableWaitPaused)
    assert out.wait_id == "wait-exc-1"
    assert mgr.get_task_info(TASK_ID).state == ProgressState.WAITING
    assert get_human_interaction_blocker(mgr, TASK_ID)["wait_id"] == "wait-exc-1"


@pytest.mark.asyncio
async def test_c08_turn_work_before_wait_excludes_durable_wait_sentinel_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C08: DURABLE_WAIT_END_TURN_TEXT never leaks into saved turn_work_before_wait history or resume notes."""
    from custom_tools.runtime_context import request_durable_wait
    from tests.test_runtime_owner_boundaries import build_turn_owner

    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: BASE_TIME)
    agent = _make_runtime_agent(tmp_path / "c08_sentinel.db")
    mgr = agent.task_manager
    strands_messages = [
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "tu-1", "name": "wait", "input": {"minutes": 5}}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "tu-1", "content": [{"text": '{"status": "waiting"}'}]}}]},
        {"role": "assistant", "content": [{"text": DURABLE_WAIT_END_TURN_TEXT}]},
    ]

    async def pausing_invoke(_prompt: str, **_kwargs: Any) -> Any:
        request_durable_wait(
            kind=TIMED_WAIT_KIND,
            wait_id="wait-c08",
            reason={
                "kind": TIMED_WAIT_KIND,
                "wait_id": "wait-c08",
                "tool": WAIT_TOOL_NAME,
                "tool_use_id": "tu-1",
                "minutes": 5,
                "reason": "check sentinel",
            },
            tool_name=WAIT_TOOL_NAME,
            tool_use_id="tu-1",
        )
        return SimpleNamespace(stop_reason="end_turn", message=strands_messages[-1], structured_output=None)

    executor, _turn_result = build_turn_owner(
        invoke=pausing_invoke,
        guidance=deque(["", ""]),
        committed=[],
        cleared=[],
        task_operations={
            "read_runtime_resume_directive": mgr.read_runtime_resume_directive,
            "read_partial_tool_call_limit": mgr.read_partial_tool_call_limit,
            "release_turn_start_notes": mgr.release_turn_start_notes,
            "record_turn_work": mgr.record_turn_work,
        },
    )
    executor.model = lambda: SimpleNamespace(
        messages=strands_messages,
        invoke_async=pausing_invoke,
        callback_handler=None,
    )

    async def pause_op(*, task: Task, msg_meta: MessageMeta, wait_request: Any, start_notes: Any = None) -> Any:
        return await durable_wait_runtime.pause_for_durable_wait(
            agent, task=task, msg_meta=msg_meta, wait_request=wait_request, start_notes=start_notes
        )

    executor.effects = dataclasses.replace(executor.effects, pause_for_durable_wait=pause_op)
    info = mgr.get_task_info(TASK_ID)
    assert info is not None
    with task_work(TASK_ID, can_pause=True):
        out = await executor.process_llm_interaction(info.task, info.header, info.meta)

    assert isinstance(out, DurableWaitPaused)
    saved_note = mgr.read_runtime_resume_directive(TASK_ID) or ""
    assert DURABLE_WAIT_END_TURN_TEXT not in saved_note
    history = mgr.get_task_info(TASK_ID).task.execution_history
    assert any((e.details or {}).get("event") == "turn_work_before_wait" for e in history)
    for entry in history:
        assert DURABLE_WAIT_END_TURN_TEXT not in (entry.summary or "")
        assert DURABLE_WAIT_END_TURN_TEXT not in json.dumps(entry.details or {})


# -- Power-cut durability: the pause is flushed to disk once, after it is saved --------------


def _saved_pause(db_path: Path, task_id: str) -> dict[str, Any]:
    """Read what another process would see in the runtime store right now."""

    from storage.runtime_state_repository import SqliteRuntimeStateRepository

    rows = SqliteRuntimeStateRepository(str(db_path)).load_task_runtime_by_owner(AGENT_ID)
    payload = json.loads(rows[0].runtime_state_json)
    saved_task = next(item for item in payload["tasks"] if item["task"]["task_id"] == task_id)
    events = [(entry.get("details") or {}).get("event") for entry in saved_task["task"]["execution_history"]]
    return {
        "state": saved_task["state"],
        "blocker_kind": (payload["human_interaction_blockers"].get(task_id) or {}).get("kind"),
        "charged": TIMED_WAIT_STARTED_EVENT in events,
    }


@pytest.mark.asyncio
async def test_timed_wait_pause_is_flushed_to_disk_once_after_waiting_and_its_record_are_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lead decision: the saved pause survives a power cut; the flush runs once, after charge, record and WAITING commit."""

    from storage import runtime_state_repository, sqlite_connection

    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: BASE_TIME)
    db_path = tmp_path / "manager.db"
    agent = _make_runtime_agent(db_path)
    flushes: list[tuple[dict[str, Any], str | None]] = []

    def recording_flush(path: str) -> str | None:
        flushes.append((_saved_pause(db_path, TASK_ID), sqlite_connection.sync_sqlite_commits_to_disk(path)))
        return flushes[-1][1]

    monkeypatch.setattr(runtime_state_repository, "sync_sqlite_commits_to_disk", recording_flush)
    model = _ScriptedWaitModel([[("tu-wait-1", "wait", {"minutes": 10, "reason": "Portainer redeploy"})]])
    result, _parts = await _invoke_and_pause(agent, _make_strands_agent(model))

    assert result.stop_reason == "end_turn"
    assert len(flushes) == 1
    saved_at_flush, synced_file = flushes[0]
    assert saved_at_flush == {"state": ProgressState.WAITING.value, "blocker_kind": TIMED_WAIT_KIND, "charged": True}
    assert synced_file == f"{db_path}-wal"


@pytest.mark.asyncio
async def test_failed_pause_flush_is_logged_and_keeps_the_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A failed flush is logged with identifiers; the wait stays saved and the scheduler is still woken."""

    from storage import runtime_state_repository

    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: BASE_TIME)
    agent = _make_runtime_agent(tmp_path / "manager.db")

    def failing_flush(_path: str) -> str | None:
        raise OSError("disk gone")

    monkeypatch.setattr(runtime_state_repository, "sync_sqlite_commits_to_disk", failing_flush)
    model = _ScriptedWaitModel([[("tu-wait-1", "wait", {"minutes": 10, "reason": "Portainer redeploy"})]])
    with caplog.at_level(logging.WARNING):
        result, _parts = await _invoke_and_pause(agent, _make_strands_agent(model))

    assert result.stop_reason == "end_turn"
    assert f"event=task_pause_flush_failed agent_id={AGENT_ID} task_id={TASK_ID} error_type=OSError" in caplog.text
    assert agent.task_manager.get_task_info(TASK_ID).state == ProgressState.WAITING
    assert get_human_interaction_blocker(agent.task_manager, TASK_ID)["kind"] == TIMED_WAIT_KIND
    assert agent._scheduler_wake.count == 1


@pytest.mark.asyncio
async def test_c16_requeued_accepted_task_holding_timed_wait_blocker_resumes_once_when_due(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C16: a task holding a timed-wait blocker in ACCEPTED (e.g. re-queued while waiting) resumes once when due."""

    now_box = [BASE_TIME]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_box[0])
    woken: list[Any] = []
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", woken.append)

    agent = _make_runtime_agent(tmp_path / "manager.db")
    mgr = agent.task_manager
    mgr.update_main_task_state(TASK_ID, ProgressState.WAITING, BASE_TIME.isoformat())
    rec = timed_wait_record(
        wait_id="wait-c16",
        tool=WAIT_TOOL_NAME,
        tool_use_id="tu-c16",
        minutes=5,
        reason="service warmup",
        requested_at=BASE_TIME.isoformat(),
        resume_at=(BASE_TIME + timedelta(minutes=5)).isoformat(),
    )
    record_human_interaction_blocker(mgr, TASK_ID, rec)
    # Task transitioned to ACCEPTED (e.g. late guidance / deferred completion) while blocker stays intact.
    mgr.update_main_task_state(TASK_ID, ProgressState.ACCEPTED, BASE_TIME.isoformat())
    assert list(mgr.task_state.task_queue) == []

    now_box[0] = BASE_TIME + timedelta(minutes=5, seconds=1)
    assert await resume_due_timed_waits(agent) == 1

    assert get_human_interaction_blocker(mgr, TASK_ID) is None
    assert mgr.get_task_info(TASK_ID).state == ProgressState.ACCEPTED
    assert list(mgr.task_state.task_queue) == [TASK_ID]
    note = mgr.read_runtime_resume_directive(TASK_ID) or ""
    assert "5-minute wait (service warmup) ended" in note
    assert woken == [agent]
    # Second pass is a no-op once blocker is cleared.
    assert await resume_due_timed_waits(agent) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("minutes_offset", [-5, 30])
async def test_a2_timed_wait_missing_wait_id_fails_task_once_clears_blocker_and_stops_retrying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, minutes_offset: int
) -> None:
    """A2: a pre-PR252 timed-wait blocker without wait_id fails closed cleanly (due or future) and stops retrying."""

    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: BASE_TIME)
    agent = _make_runtime_agent(tmp_path / "manager.db")
    agent._send_task_error_response = AsyncMock()
    mgr = agent.task_manager
    mgr.update_main_task_state(TASK_ID, ProgressState.WAITING, BASE_TIME.isoformat())
    legacy_blocker = {
        "kind": TIMED_WAIT_KIND,
        "tool": WAIT_TOOL_NAME,
        "minutes": 5,
        "reason": "old version wait",
        "requested_at": (BASE_TIME - timedelta(minutes=10)).isoformat(),
        "resume_at": (BASE_TIME + timedelta(minutes=minutes_offset)).isoformat(),
    }
    record_human_interaction_blocker(mgr, TASK_ID, legacy_blocker)
    assert timed_waits_rules.timer_running(legacy_blocker, BASE_TIME) is False
    assert await seconds_until_next_resume(agent, now=BASE_TIME) is None

    with caplog.at_level(logging.WARNING):
        resumed = await resume_due_timed_waits(agent, now=BASE_TIME)

    assert resumed == 0
    assert get_human_interaction_blocker(mgr, TASK_ID) is None
    assert mgr.get_task_info(TASK_ID) is None
    archived = mgr.get_task_from_db(TASK_ID)
    assert archived is not None and archived["status"] == ProgressState.FAILED
    assert any(timed_wait_runtime.UNREADABLE_TIMED_WAIT_MESSAGE in err for err in archived["main_task"].errors)
    agent._send_task_error_response.assert_awaited_once()
    assert agent._send_task_error_response.await_args.args[3] == timed_wait_runtime.UNREADABLE_TIMED_WAIT_MESSAGE

    warnings = [r for r in caplog.records if "event=timed_wait_unreadable_failed" in r.getMessage()]
    assert len(warnings) == 1
    assert "reason=missing_wait_id" in warnings[0].getMessage()

    # Second pass sees no blocker and logs nothing.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert await resume_due_timed_waits(agent, now=BASE_TIME + timedelta(minutes=1)) == 0
    assert caplog.records == []
    assert agent._send_task_error_response.await_count == 1


@pytest.mark.asyncio
async def test_a2_timed_wait_missing_wait_id_ordinary_db_error_still_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A2: an ordinary DB error while failing a missing-wait_id timed wait keeps the blocker and retries."""

    import sqlite3

    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: BASE_TIME)
    agent = _make_runtime_agent(tmp_path / "manager.db")
    agent._send_task_error_response = AsyncMock()
    mgr = agent.task_manager
    mgr.update_main_task_state(TASK_ID, ProgressState.WAITING, BASE_TIME.isoformat())
    record_human_interaction_blocker(
        mgr,
        TASK_ID,
        {
            "kind": TIMED_WAIT_KIND,
            "tool": WAIT_TOOL_NAME,
            "minutes": 5,
            "reason": "old version wait",
            "requested_at": (BASE_TIME - timedelta(minutes=10)).isoformat(),
            "resume_at": (BASE_TIME - timedelta(minutes=5)).isoformat(),
        },
    )

    orig_fail = mgr.fail_task
    attempts = 0

    def _flaky_fail(task_id: str, error_msg: str, timestamp: str, **kwargs: Any) -> bool:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise sqlite3.OperationalError("database is locked")
        return orig_fail(task_id, error_msg, timestamp, **kwargs)

    monkeypatch.setattr(mgr, "fail_task", _flaky_fail)

    with caplog.at_level(logging.WARNING):
        assert await resume_due_timed_waits(agent, now=BASE_TIME) == 0
    assert "event=timed_wait_resume_failed" in caplog.text
    assert get_human_interaction_blocker(mgr, TASK_ID) is not None
    assert mgr.get_task_info(TASK_ID).state == ProgressState.WAITING
    agent._send_task_error_response.assert_not_awaited()
    assert await seconds_until_next_resume(agent, now=BASE_TIME) is None

    # Pass 2 succeeds once the DB recovers.
    assert await resume_due_timed_waits(agent, now=BASE_TIME + timedelta(seconds=30)) == 0
    assert get_human_interaction_blocker(mgr, TASK_ID) is None
    assert mgr.get_task_from_db(TASK_ID)["status"] == ProgressState.FAILED
    agent._send_task_error_response.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("failing_hook", ["_emit_activity", "review_objective_after_task_terminal"])
async def test_c02_c14_timed_wait_missing_wait_id_post_write_error_still_notifies_and_clears_blocker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failing_hook: str,
) -> None:
    """C02/C14: fail_task raising after FAILED was saved still clears blocker, notifies once, and logs one warning."""

    import sqlite3

    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: BASE_TIME)
    agent = _make_runtime_agent(tmp_path / "manager.db")
    agent._send_task_error_response = AsyncMock()
    mgr = agent.task_manager
    mgr.update_main_task_state(TASK_ID, ProgressState.WAITING, BASE_TIME.isoformat())
    record_human_interaction_blocker(
        mgr,
        TASK_ID,
        {
            "kind": TIMED_WAIT_KIND,
            "tool": WAIT_TOOL_NAME,
            "minutes": 5,
            "reason": "old version wait",
            "requested_at": (BASE_TIME - timedelta(minutes=10)).isoformat(),
            "resume_at": (BASE_TIME + timedelta(minutes=15)).isoformat(),
        },
    )

    orig = getattr(mgr, failing_hook)
    raised = [False]

    def _fail_once(*args: Any, **kwargs: Any) -> Any:
        if not raised[0]:
            raised[0] = True
            raise sqlite3.OperationalError(f"sqlite busy in {failing_hook}")
        return orig(*args, **kwargs)

    monkeypatch.setattr(mgr, failing_hook, _fail_once)

    with caplog.at_level(logging.WARNING):
        for step in range(4):
            assert await resume_due_timed_waits(agent, now=BASE_TIME + timedelta(seconds=step * 30)) == 0

    assert raised[0] is True
    assert get_human_interaction_blocker(mgr, TASK_ID) is None
    assert paused_wait_resume.saved_as_failed(mgr, TASK_ID) is True
    agent._send_task_error_response.assert_awaited_once()
    assert agent._send_task_error_response.await_args.args[3] == timed_wait_runtime.UNREADABLE_TIMED_WAIT_MESSAGE
    assert "event=unreadable_wait_fail_post_write_error" in caplog.text
    assert "event=timed_wait_resume_failed" not in caplog.text
    unreadable_warnings = [r for r in caplog.records if "event=timed_wait_unreadable_failed" in r.getMessage()]
    assert len(unreadable_warnings) == 1


@pytest.mark.asyncio
async def test_c02_c14_timed_wait_missing_wait_id_stops_pending_subtask_and_handles_custody_lost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C02/C14: failing a missing-wait_id timed wait stops its pending subtask once, and custody loss sends no reply."""

    from custom_agents.orphaned_subtasks import register_parent_end_stops

    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: BASE_TIME)

    # 1. Parent waiting on missing-wait_id timer with a pending subtask stops the subtask via task-terminal callback.
    agent = _make_runtime_agent(tmp_path / "subtask.db")
    agent._send_task_error_response = AsyncMock()
    agent._owned_tasks = set()
    agent._should_exit = asyncio.Event()
    stopped_subtasks: list[tuple[str, str]] = []

    async def _record_stop(*, parent_task_id: str, subtask_info: Any, reason: str) -> None:
        stopped_subtasks.append((parent_task_id, subtask_info.task.task_id))

    agent._request_subtask_stop = _record_stop
    register_parent_end_stops(agent)

    mgr = agent.task_manager
    mgr.add_subtask(
        TASK_ID,
        Task(task_id="child-subtask-1", parent_task_id=TASK_ID, task_type=MessageMetaType.REQUEST, problem_statement="sub"),
        MessageHeader(from_agent_id=AGENT_ID, to_routing_path=f"{TEST_TEAM}_Other"),
        MessageMeta(to_named_agent_type="Other"),
    )
    mgr.update_main_task_state(TASK_ID, ProgressState.WAITING, BASE_TIME.isoformat())
    record_human_interaction_blocker(
        mgr,
        TASK_ID,
        {
            "kind": TIMED_WAIT_KIND,
            "tool": WAIT_TOOL_NAME,
            "minutes": 5,
            "reason": "old version wait",
            "requested_at": (BASE_TIME - timedelta(minutes=10)).isoformat(),
            "resume_at": (BASE_TIME - timedelta(minutes=5)).isoformat(),
        },
    )

    assert await resume_due_timed_waits(agent, now=BASE_TIME) == 0
    await asyncio.sleep(0)
    for owned in list(agent._owned_tasks):
        await owned
    assert mgr.is_execution_cancelled("child-subtask-1") is True
    assert stopped_subtasks == [(TASK_ID, "child-subtask-1")]
    agent._send_task_error_response.assert_awaited_once()

    # 2. Real custody takeover (RuntimeCustodyLost on TASK_RUNTIME): no message, new owner keeps task and blocker.
    db_path = tmp_path / "custody.db"
    old_agent = _make_runtime_agent(db_path)
    old_agent._send_task_error_response = AsyncMock()
    old_mgr = old_agent.task_manager
    old_mgr.update_main_task_state(TASK_ID, ProgressState.WAITING, BASE_TIME.isoformat())
    legacy_blocker = {
        "kind": TIMED_WAIT_KIND,
        "tool": WAIT_TOOL_NAME,
        "minutes": 5,
        "reason": "old version wait",
        "requested_at": (BASE_TIME - timedelta(minutes=10)).isoformat(),
        "resume_at": (BASE_TIME + timedelta(minutes=15)).isoformat(),
    }
    record_human_interaction_blocker(old_mgr, TASK_ID, legacy_blocker)

    new_owner = TaskManager(db_path=str(db_path))
    new_owner.set_owner_identity("agent-worker-replacement", "Worker", TEST_TEAM, "Worker")
    assert new_owner.restore_runtime_state_for_owner_ids([AGENT_ID])

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert await resume_due_timed_waits(old_agent, now=BASE_TIME) == 0

    old_agent._send_task_error_response.assert_not_awaited()
    assert "event=unreadable_wait_custody_moved" in caplog.text
    assert "event=timed_wait_unreadable_failed" not in caplog.text
    assert new_owner.get_task_info(TASK_ID) is not None
    assert new_owner.get_task_info(TASK_ID).state == ProgressState.WAITING
    assert get_human_interaction_blocker(new_owner, TASK_ID) == legacy_blocker


@pytest.mark.asyncio
@pytest.mark.parametrize("error_stage", ["tracking_write", "post_callback_emit"])
async def test_c15_timed_wait_missing_wait_id_stops_pending_subtask_exactly_once_on_fail_task_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error_stage: str,
) -> None:
    """C15: whether fail_task raises before or after task-ended callbacks, the pending subtask gets one stop."""

    import sqlite3
    from custom_agents import task_manager as task_manager_mod
    from custom_agents.orphaned_subtasks import PARENT_ENDED_REASON, register_parent_end_stops

    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: BASE_TIME)
    agent = _make_runtime_agent(tmp_path / f"c15_{error_stage}.db")
    agent._send_task_error_response = AsyncMock()
    agent._owned_tasks = set()
    agent._should_exit = asyncio.Event()
    stopped_subtasks: list[tuple[str, str, str]] = []

    async def _record_stop(*, parent_task_id: str, subtask_info: Any, reason: str) -> None:
        stopped_subtasks.append((parent_task_id, subtask_info.task.task_id, reason))

    agent._request_subtask_stop = _record_stop
    register_parent_end_stops(agent)

    mgr = agent.task_manager
    mgr.add_subtask(
        TASK_ID,
        Task(task_id="child-subtask-c15", parent_task_id=TASK_ID, task_type=MessageMetaType.REQUEST, problem_statement="sub"),
        MessageHeader(from_agent_id=AGENT_ID, to_routing_path=f"{TEST_TEAM}_Other"),
        MessageMeta(to_named_agent_type="Other"),
    )
    mgr.update_main_task_state(TASK_ID, ProgressState.WAITING, BASE_TIME.isoformat())
    record_human_interaction_blocker(
        mgr,
        TASK_ID,
        {
            "kind": TIMED_WAIT_KIND,
            "tool": WAIT_TOOL_NAME,
            "minutes": 5,
            "reason": "old version wait",
            "requested_at": (BASE_TIME - timedelta(minutes=10)).isoformat(),
            "resume_at": (BASE_TIME - timedelta(minutes=5)).isoformat(),
        },
    )

    if error_stage == "tracking_write":
        # Raises after FAILED state is persisted, BEFORE terminal callbacks run.
        orig_tracking = task_manager_mod.apply_task_state_tracking
        raised_once = [False]

        def _fail_tracking_once(manager_arg: Any, task_info: Any, new_state: Any, timestamp: str) -> None:
            if not raised_once[0] and task_info.task.task_id == TASK_ID and new_state == ProgressState.FAILED:
                raised_once[0] = True
                raise sqlite3.OperationalError("database is locked during tracking write")
            orig_tracking(manager_arg, task_info, new_state, timestamp)

        monkeypatch.setattr(task_manager_mod, "apply_task_state_tracking", _fail_tracking_once)
    else:
        # Raises AFTER terminal callbacks already stopped and cancelled the subtask.
        orig_emit = mgr._emit_activity
        raised_once = [False]

        def _fail_emit_once(*args: Any, **kwargs: Any) -> Any:
            if not raised_once[0]:
                raised_once[0] = True
                raise sqlite3.OperationalError("database is locked during activity emit")
            return orig_emit(*args, **kwargs)

        monkeypatch.setattr(mgr, "_emit_activity", _fail_emit_once)

    with caplog.at_level(logging.WARNING):
        assert await resume_due_timed_waits(agent, now=BASE_TIME) == 0
    await asyncio.sleep(0)
    for owned in list(agent._owned_tasks):
        await owned

    info = mgr.get_task_info(TASK_ID)
    archived = mgr.get_task_from_db(TASK_ID)
    assert (info is not None and info.state == ProgressState.FAILED) or (
        archived is not None and archived["status"] == ProgressState.FAILED
    )
    assert get_human_interaction_blocker(mgr, TASK_ID) is None
    assert mgr.is_execution_cancelled("child-subtask-c15") is True
    assert stopped_subtasks == [(TASK_ID, "child-subtask-c15", PARENT_ENDED_REASON)]
    agent._send_task_error_response.assert_awaited_once()
    assert agent._send_task_error_response.await_args.args[3] == timed_wait_runtime.UNREADABLE_TIMED_WAIT_MESSAGE
    assert "event=unreadable_wait_fail_post_write_error" in caplog.text

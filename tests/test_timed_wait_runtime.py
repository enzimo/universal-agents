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
    timed_waits as timed_waits_rules,
)
from custom_agents.pool_intake import may_take_pool_task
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
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
)
from custom_tools.providers.timed_waits import wait
from custom_tools.runtime_context import DurableWaitPaused, set_agent_ref, task_work
from custom_tools.tool_stop import ToolStop
from runtime_settings.timed_waits import TimedWaitLimits
from tests.broker_access_support import (
    TEST_TEAM,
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


# -- C06: start-time refusal commits atomically via requeue_task_with_note -------------------


# -- C01: early due-check race between blocker save and ProgressState.WAITING ----------------


# -- Anomaly isolation and backoff -----------------------------------------------------------


# -- A6: runtime work summary and stop/cancel cleanup ---------------------------------------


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


# -- C06 & C08: TurnExecutor durable-wait handling (no retry after wait, no sentinel leak) --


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

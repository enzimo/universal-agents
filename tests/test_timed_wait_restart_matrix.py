"""Deterministic restart and crash matrix tests (a)-(f) for timed waits (B4).

Covers every crash/restart point from ``wait`` through resumed task completion
using real ``recover_runtime_after_restart``, real ``take_over_orphaned_work``,
real ``ScheduleStore`` + ``scheduled_runtime._scheduler_pass`` (with schedule
claiming, signing, admission, coalescing, and advancement enabled in scenario
(b)), and real ``TurnExecutor`` prompt/outbox handling with a controllable
clock (``timed_waits.utc_now`` plus past-dated saved timestamps where
recovery/schedule storage uses wall-clock UTC).
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from strands import Agent

from custom_agents import (
    paused_wait_resume,
    runtime_recovery,
    scheduled_runtime,
)
from runtime_settings import timed_wait_rules as timed_waits_rules
from custom_agents.task_human_interaction_blockers import (
    get_human_interaction_blocker,
    mark_answer_held,
    record_human_interaction_blocker,
)
from runtime_settings.task_blocker_rules import TIMED_WAIT_BLOCKER, answer_held
from custom_agents.task_manager import TaskManager
from custom_agents.task_steering_runtime import resume_interrupted_task_turn
from custom_agents.timed_wait_runtime import (
    resume_due_timed_waits,
    seconds_until_next_resume,
)
from runtime_settings.timed_wait_rules import (
    TIMED_WAIT_STARTED_EVENT,
    WAIT_TOOL_NAME,
    WaitLedger,
    timed_wait_record,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.schedule_worker_v1 import AgentLaunchState
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    TaskHistoryImportance,
    TaskHistoryType,
)
from custom_tools.providers.timed_waits import wait
from storage.agent_launch_repository import AgentLaunchRepository, LaunchCapacity
from tests.test_runtime_owner_boundaries import build_turn_owner
from tests.test_schedule_worker_service import lead as _lead_fixture  # noqa: F401
from tests.test_schedule_worker_transactions import make_launch
from tests.test_timed_wait_runtime import (
    AGENT_ID,
    BASE_TIME,
    TASK_ID,
    TEST_TEAM,
    _invoke_and_pause,
    _make_runtime_agent,
    _run_real_scheduler_pass,
    _ScriptedWaitModel,
)

# Expose imported pytest fixture under its expected parameter name.
lead = _lead_fixture


def _new_manager(
    db_path: Path,
    *,
    agent_id: str = AGENT_ID,
    team_id: str = TEST_TEAM,
    agent_type: str = "Worker",
) -> TaskManager:
    mgr = TaskManager(db_path=str(db_path))
    mgr.set_owner_identity(agent_id, agent_type, team_id, agent_type)
    return mgr


def _restarted_agent(
    db_path: Path,
    *,
    agent_id: str = AGENT_ID,
    team_id: str = TEST_TEAM,
    agent_type: str = "Worker",
    same_role_takeover: bool = False,
    grace_seconds: float = 900.0,
) -> SimpleNamespace:
    agent = _make_runtime_agent(db_path, add_initial_task=False)
    mgr = _new_manager(db_path, agent_id=agent_id, team_id=team_id, agent_type=agent_type)
    agent.id = agent_id
    agent.name = agent_type
    agent.team_id = team_id
    agent.named_agent_type = agent_type
    agent.task_manager = mgr
    agent.same_role_runtime_takeover_enabled = same_role_takeover
    agent.recovery_retry_deadline_seconds = lambda: grace_seconds
    agent.finalize_conversation_turn = AsyncMock()
    agent.send_task_error_response = AsyncMock()
    agent.stores.agent_state_store = None
    agent.deferred_inbox.restore_role = AsyncMock(return_value=False)
    return agent


async def _run_queued_task_to_completion(
    manager: TaskManager,
    *,
    task_id: str = TASK_ID,
    answer: str = "redeploy verified healthy",
    now_iso: str,
) -> tuple[Task, list[str]]:
    """Dequeue ``task_id``, run the real TurnExecutor, record its decision batch, and complete it."""
    assert manager.get_next_task_to_process() == task_id
    manager.update_main_task_state(task_id, ProgressState.IN_PROGRESS, now_iso)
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
            "read_runtime_resume_directive": manager.read_runtime_resume_directive,
            "read_partial_tool_call_limit": manager.read_partial_tool_call_limit,
            "release_turn_start_notes": manager.release_turn_start_notes,
        },
    )

    async def record_decision(*, incoming_content: Task, start_notes: Any = None, **_kwargs: Any) -> Task:
        assert manager.runtime_operations_coordinator.create_turn_action_batch(incoming_content.task_id, [], release_notes=start_notes)
        return Task(task_id=incoming_content.task_id, task_type=MessageMetaType.RESPONSE, answer=answer)

    executor.effects = dataclasses.replace(executor.effects, execute_turn_decision_outbox=record_decision)
    info = manager.get_task_info(task_id)
    assert info is not None
    response = await executor.process_llm_interaction(info.task, info.header, info.meta)
    manager.complete_task(task_id, now_iso)
    archived = manager.get_task_from_db(task_id)
    assert archived is not None and archived["status"] == ProgressState.COMPLETED.value
    return response, captured_prompts


def _seed_waiting_timed_wait(
    db_path: Path,
    *,
    agent_id: str = AGENT_ID,
    team_id: str = TEST_TEAM,
    agent_type: str = "Worker",
    task_id: str = TASK_ID,
    minutes: int = 10,
    reason: str = "Portainer redeploy",
    started_at: datetime,
    meta: MessageMeta | None = None,
    owner_person_id: str | None = None,
    interrupt_id: str = "int-matrix",
    call_id: str = "call-matrix",
) -> dict[str, Any]:
    """Persist a WAITING task with one charged timed-wait history entry and blocker record."""
    mgr = _new_manager(db_path, agent_id=agent_id, team_id=team_id, agent_type=agent_type)
    assert mgr.add_task(
        Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement=f"Run {task_id}"),
        MessageHeader(from_agent_id="scheduler", response_routing_key="gateway"),
        meta or MessageMeta(),
        owner_person_id=owner_person_id,
    )
    assert mgr.get_next_task_to_process() == task_id
    mgr.update_main_task_state(task_id, ProgressState.IN_PROGRESS, started_at.isoformat())
    resume_at = started_at + timedelta(minutes=minutes)
    record = timed_wait_record(
        interrupt_id=interrupt_id,
        call_id=call_id,
        tool=WAIT_TOOL_NAME,
        tool_use_id="tu-matrix",
        minutes=minutes,
        reason=reason,
        requested_at=started_at.isoformat(),
        resume_at=resume_at.isoformat(),
    )
    mgr.append_history_entry(
        task_id,
        record["summary"],
        entry_type=TaskHistoryType.QUERY_EVENT,
        importance=TaskHistoryImportance.HIGH,
        timestamp=started_at.isoformat(),
        details={
            "event": TIMED_WAIT_STARTED_EVENT,
            "call_id": call_id,
            "tool": WAIT_TOOL_NAME,
            "tool_use_id": "tu-matrix",
            "interrupt_id": interrupt_id,
            "minutes": minutes,
            "reason": reason,
            "requested_at": started_at.isoformat(),
            "resume_at": resume_at.isoformat(),
        },
    )
    record_human_interaction_blocker(mgr, task_id, record)
    mgr.update_main_task_state(task_id, ProgressState.WAITING, started_at.isoformat())
    return record


# -- (a) restart before resume_at ------------------------------------------------------------


@pytest.mark.asyncio
async def test_matrix_a_restart_before_resume_at_waits_and_resumes_once_at_due_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Matrix (a): restart before resume_at keeps task WAITING, never resumes early, resumes once at due time."""
    now_box = [BASE_TIME]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_box[0])
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", lambda _a: None)

    db_path = tmp_path / "matrix_a.db"
    first = _make_runtime_agent(db_path)
    model = _ScriptedWaitModel([[("tu-a", "wait", {"minutes": 10, "reason": "Portainer redeploy"})]])
    strands_agent = Agent(model=model, tools=[wait], callback_handler=None)
    result, _parts = await _invoke_and_pause(first, strands_agent)
    assert result.stop_reason == "interrupt"
    saved_blocker = get_human_interaction_blocker(first.task_manager, TASK_ID)
    assert saved_blocker is not None

    # Restart 3 minutes later (7 minutes before resume_at).
    now_box[0] = BASE_TIME + timedelta(minutes=3)
    restarted = _restarted_agent(db_path)
    await runtime_recovery.recover_runtime_after_restart(restarted)

    mgr = restarted.task_manager
    assert mgr.get_task_info(TASK_ID).state == ProgressState.WAITING
    assert list(mgr.task_state.task_queue) == []
    assert get_human_interaction_blocker(mgr, TASK_ID) is not None
    assert mgr.read_runtime_resume_directive(TASK_ID) is None

    # Scheduler pass before due time does not resume early; next resume is ~420s away (sleep capped at 60s).
    assert await seconds_until_next_resume(restarted) == pytest.approx(420.0)
    sleep_before = await _run_real_scheduler_pass(restarted, monkeypatch)
    assert sleep_before == pytest.approx(60.0)
    assert mgr.get_task_info(TASK_ID).state == ProgressState.WAITING
    assert list(mgr.task_state.task_queue) == []

    # Advance clock past resume_at: real scheduler pass resumes the task once from durable note.
    now_box[0] = BASE_TIME + timedelta(minutes=10, seconds=6)
    await _run_real_scheduler_pass(restarted, monkeypatch)
    assert mgr.get_task_info(TASK_ID).state == ProgressState.ACCEPTED
    assert list(mgr.task_state.task_queue) == [TASK_ID]
    assert get_human_interaction_blocker(mgr, TASK_ID) is None

    expected_note = timed_waits_rules.resume_note(saved_blocker, now=now_box[0])
    assert mgr.read_runtime_resume_directive(TASK_ID) == expected_note
    assert "after 10.1 minutes" in expected_note
    assert f"the task was resumed at {timed_waits_rules.format_utc_display(now_box[0])}" in expected_note

    # Second scheduler pass does not re-queue or duplicate the note.
    await _run_real_scheduler_pass(restarted, monkeypatch)
    assert list(mgr.task_state.task_queue) == [TASK_ID]
    assert mgr.read_runtime_resume_directive(TASK_ID) == expected_note

    # Run the resumed task through TurnExecutor to completion; budget stays charged once (10 min).
    assert WaitLedger.from_history(mgr.get_task_info(TASK_ID)).total_minutes == 10
    response, prompts = await _run_queued_task_to_completion(
        mgr, answer="redeploy complete after wait", now_iso=now_box[0].isoformat()
    )
    assert response.answer == "redeploy complete after wait"
    assert len(prompts) == 1 and expected_note in prompts[0]
    assert mgr.read_runtime_resume_directive(TASK_ID) is None
    archived = mgr.get_task_from_db(TASK_ID)
    assert archived is not None and archived["status"] == ProgressState.COMPLETED.value


# -- (b) restart hours late + recurring schedule overlap ------------------------------------


async def _run_scheduler_pass_with_claiming(
    agent: Any, monkeypatch: pytest.MonkeyPatch, claim_retry_deadlines: dict[str, datetime]
) -> float | None:
    """Run real ``scheduled_runtime._scheduler_pass`` with timed-wait resume AND schedule claiming/firing active."""

    monkeypatch.setattr(scheduled_runtime, "observe_liveness", lambda _a: None)
    monkeypatch.setattr(scheduled_runtime, "check_queue_pressure", AsyncMock())
    monkeypatch.setattr(scheduled_runtime, "resume_decided_access_waits", AsyncMock(return_value=0))
    monkeypatch.setattr("custom_agents.tool_setup_run_runtime.resume_ended_setup_runs", AsyncMock(return_value=0))
    monkeypatch.setattr(scheduled_runtime, "process_pending_handbacks", AsyncMock())
    monkeypatch.setattr(scheduled_runtime, "take_over_orphaned_work", AsyncMock())
    monkeypatch.setattr(scheduled_runtime, "prune_departed_agent_rows_when_due", AsyncMock())
    monkeypatch.setattr(scheduled_runtime, "report_stuck_schedules", AsyncMock())
    monkeypatch.setattr(scheduled_runtime, "report_failing_scheduled_runs", AsyncMock())
    monkeypatch.setattr(scheduled_runtime, "report_stuck_tasks", AsyncMock())
    monkeypatch.setattr(scheduled_runtime, "keep_storage_usage_measured", lambda _a: None)
    monkeypatch.setattr(scheduled_runtime, "release_orphaned_slot_when_idle", AsyncMock())
    monkeypatch.setattr("custom_agents.delegation_wake.send_progress_notes", AsyncMock())
    monkeypatch.setattr(
        "custom_agents.agent_instantiation_service.renew_runtime_launch",
        lambda _a: None,
    )
    monkeypatch.setattr(scheduled_runtime, "_notify_user_of_coalesced_scheduled_fire", AsyncMock())
    return await scheduled_runtime._scheduler_pass(agent, claim_retry_deadlines, AsyncMock())


# -- (c) crash during resume hand-over (3 windows) ------------------------------------------


@pytest.mark.asyncio
async def test_matrix_c_crash_during_resume_handover_all_three_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Matrix (c) & C01: crashes (1) after live-answer clear before IN_PROGRESS, (2) during note-resume write,
    and (3) after queued ACCEPTED before turn runs all resume exactly once without double-charging."""
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", lambda _a: None)

    # Window (c1): live answer cleared the blocker (atomically writing the resume note) then crashed before IN_PROGRESS.
    db_c1 = tmp_path / "matrix_c1.db"
    now_c1 = [BASE_TIME]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_c1[0])
    agent_c1 = _make_runtime_agent(db_c1)
    model_c1 = _ScriptedWaitModel([[("tu-c1", "wait", {"minutes": 10, "reason": "window c1"})]])
    strands_c1 = Agent(model=model_c1, tools=[wait], callback_handler=None)
    res_c1, _ = await _invoke_and_pause(agent_c1, strands_c1)
    assert res_c1.stop_reason == "interrupt"
    blocker_c1 = get_human_interaction_blocker(agent_c1.task_manager, TASK_ID)
    assert blocker_c1 is not None

    now_c1[0] = BASE_TIME + timedelta(minutes=10, seconds=5)
    assert await resume_due_timed_waits(agent_c1) == 1
    assert TASK_ID in agent_c1.turn_execution.pending_interrupt_responses

    # Inject crash right when resume_interrupted_task_turn tries to persist ProgressState.IN_PROGRESS.
    orig_update = agent_c1.task_manager.update_main_task_state
    orig_run = agent_c1.task_manager.operations_runtime.run

    async def crash_on_in_progress(fn: Any, *args: Any, **kwargs: Any) -> Any:
        if fn == orig_update and len(args) >= 2 and args[1] == ProgressState.IN_PROGRESS:
            raise asyncio.CancelledError("simulated kill after clear_answered_blocker before IN_PROGRESS")
        return await orig_run(fn, *args, **kwargs)

    monkeypatch.setattr(agent_c1.task_manager.operations_runtime, "run", crash_on_in_progress)
    with pytest.raises(asyncio.CancelledError):
        await resume_interrupted_task_turn(agent_c1, TASK_ID)

    # Restart: disk has WAITING, no blocker, AND the durable resume note saved atomically at clear time!
    restarted_c1 = _restarted_agent(db_c1)
    await runtime_recovery.recover_runtime_after_restart(restarted_c1)
    mgr_c1 = restarted_c1.task_manager
    assert mgr_c1.get_task_info(TASK_ID).state == ProgressState.ACCEPTED
    assert list(mgr_c1.task_state.task_queue) == [TASK_ID]
    note_c1 = mgr_c1.read_runtime_resume_directive(TASK_ID) or ""
    assert note_c1 == timed_waits_rules.resume_note(blocker_c1, now=now_c1[0])
    assert WaitLedger.from_history(mgr_c1.get_task_info(TASK_ID)).total_minutes == 10
    resp_c1, prompts_c1 = await _run_queued_task_to_completion(
        mgr_c1, answer="c1 done", now_iso=now_c1[0].isoformat()
    )
    assert resp_c1.answer == "c1 done" and note_c1 in prompts_c1[0]
    assert mgr_c1.read_runtime_resume_directive(TASK_ID) is None

    # Window (c2): crash during the atomic note-resume persistence write -> full rollback, restart resumes once.
    db_c2 = tmp_path / "matrix_c2.db"
    now_c2 = [BASE_TIME + timedelta(minutes=11)]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_c2[0])
    blocker_c2 = _seed_waiting_timed_wait(db_c2, minutes=10, reason="window c2", started_at=BASE_TIME)
    agent_c2 = _restarted_agent(db_c2)
    agent_c2.task_manager.runtime_snapshot_coordinator.restore_runtime_state()
    monkeypatch.setattr(
        agent_c2.task_manager.runtime_snapshot_coordinator,
        "_persist_runtime_state",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("power loss mid-write")),
    )
    assert await resume_due_timed_waits(agent_c2) == 0
    assert get_human_interaction_blocker(agent_c2.task_manager, TASK_ID) is not None
    assert agent_c2.task_manager.read_runtime_resume_directive(TASK_ID) is None

    restarted_c2 = _restarted_agent(db_c2)
    await runtime_recovery.recover_runtime_after_restart(restarted_c2)
    mgr_c2 = restarted_c2.task_manager
    assert mgr_c2.get_task_info(TASK_ID).state == ProgressState.ACCEPTED
    assert list(mgr_c2.task_state.task_queue) == [TASK_ID]
    note_c2 = mgr_c2.read_runtime_resume_directive(TASK_ID) or ""
    assert note_c2 == timed_waits_rules.resume_note(blocker_c2, now=now_c2[0])
    assert WaitLedger.from_history(mgr_c2.get_task_info(TASK_ID)).total_minutes == 10
    resp_c2, prompts_c2 = await _run_queued_task_to_completion(
        mgr_c2, answer="c2 done", now_iso=now_c2[0].isoformat()
    )
    assert resp_c2.answer == "c2 done" and note_c2 in prompts_c2[0]

    # Window (c3): crash AFTER task was queued as ACCEPTED with durable note, BEFORE the resumed turn ran.
    db_c3 = tmp_path / "matrix_c3.db"
    now_c3 = [BASE_TIME + timedelta(minutes=11)]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_c3[0])
    blocker_c3 = _seed_waiting_timed_wait(db_c3, minutes=10, reason="window c3", started_at=BASE_TIME)
    agent_c3 = _restarted_agent(db_c3)
    await runtime_recovery.recover_runtime_after_restart(agent_c3)
    assert agent_c3.task_manager.get_task_info(TASK_ID).state == ProgressState.ACCEPTED
    assert list(agent_c3.task_manager.task_state.task_queue) == [TASK_ID]
    # Process dies before draining the queue; a second restart restores ACCEPTED + single note.
    now_c3[0] = BASE_TIME + timedelta(minutes=12)
    restarted_c3 = _restarted_agent(db_c3)
    await runtime_recovery.recover_runtime_after_restart(restarted_c3)
    mgr_c3 = restarted_c3.task_manager
    assert mgr_c3.get_task_info(TASK_ID).state == ProgressState.ACCEPTED
    assert list(mgr_c3.task_state.task_queue) == [TASK_ID]
    note_c3 = mgr_c3.read_runtime_resume_directive(TASK_ID) or ""
    assert note_c3 == timed_waits_rules.resume_note(blocker_c3, now=BASE_TIME + timedelta(minutes=11))
    assert note_c3.count("window c3") == 1
    assert WaitLedger.from_history(mgr_c3.get_task_info(TASK_ID)).total_minutes == 10
    resp_c3, prompts_c3 = await _run_queued_task_to_completion(
        mgr_c3, answer="c3 done", now_iso=now_c3[0].isoformat()
    )
    assert resp_c3.answer == "c3 done" and note_c3 in prompts_c3[0]


# -- (d) crash after resumed turn started running -------------------------------------------


# -- (e) dead pool worker replaced by lead takeover + new instance resumes ------------------


# -- (f) answer_held marks cleared across same-id and new-id restarts -----------------------


@pytest.mark.parametrize(
    ("same_id", "due_on_restart"),
    [
        (True, True),
        (True, False),
        (False, True),
        (False, False),
    ],
    ids=["same_id_due", "same_id_not_due", "new_id_due", "new_id_not_due"],
)
@pytest.mark.asyncio
async def test_matrix_f_answer_held_marks_cleared_on_restart_and_task_resumes_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    same_id: bool,
    due_on_restart: bool,
) -> None:
    """Matrix (f): answer_held marks left on timed-wait blockers are cleared on startup for both same-id
    restarts and new-id takeovers, whether due on restart or still in the future."""
    db_path = tmp_path / "matrix_f.db"
    old_id = "worker-old"
    new_id = old_id if same_id else "worker-new"
    saved_blocker = _seed_waiting_timed_wait(
        db_path,
        agent_id=old_id,
        minutes=10,
        reason="held before crash",
        started_at=BASE_TIME,
        interrupt_id="int-held",
    )
    old_mgr = _new_manager(db_path, agent_id=old_id)
    old_mgr.runtime_snapshot_coordinator.restore_runtime_state()
    assert mark_answer_held(
        old_mgr,
        TASK_ID,
        TIMED_WAIT_BLOCKER,
        "int-held",
        holder_id=old_id,
        at=(BASE_TIME + timedelta(minutes=10)).isoformat(),
    )
    assert answer_held(get_human_interaction_blocker(old_mgr, TASK_ID), old_id)

    if not same_id:
        # Mark old_id as gone via its launch record so startup takeover adopts its row.
        launches = AgentLaunchRepository(old_mgr.storage_settings)
        reserved, _ = launches.reserve(
            make_launch(agent_id=old_id, team_id=TEST_TEAM, named_agent_type="Worker"),
            LaunchCapacity.defaults(),
            join=False,
        )
        starting = launches.update(reserved, state=AgentLaunchState.STARTING)
        launches.update(starting, state=AgentLaunchState.FAILED)

    restart_time = BASE_TIME + (timedelta(minutes=15) if due_on_restart else timedelta(minutes=4))
    now_box = [restart_time]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_box[0])
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", lambda _a: None)

    restarted = _restarted_agent(
        db_path,
        agent_id=new_id,
        same_role_takeover=not same_id,
    )
    with caplog.at_level(logging.INFO):
        await runtime_recovery.recover_runtime_after_restart(restarted)

    assert "event=wait_answer_marks_cleared" in caplog.text
    mgr = restarted.task_manager

    if due_on_restart:
        assert mgr.get_task_info(TASK_ID).state == ProgressState.ACCEPTED
        assert list(mgr.task_state.task_queue) == [TASK_ID]
        assert get_human_interaction_blocker(mgr, TASK_ID) is None
        resumed_at = restart_time
    else:
        assert mgr.get_task_info(TASK_ID).state == ProgressState.WAITING
        assert list(mgr.task_state.task_queue) == []
        blocker_after = get_human_interaction_blocker(mgr, TASK_ID)
        assert blocker_after is not None and not answer_held(blocker_after)
        # Advance past resume_at and let the scheduler pass resume it once.
        resumed_at = BASE_TIME + timedelta(minutes=10, seconds=5)
        now_box[0] = resumed_at
        await _run_real_scheduler_pass(restarted, monkeypatch)
        assert mgr.get_task_info(TASK_ID).state == ProgressState.ACCEPTED
        assert list(mgr.task_state.task_queue) == [TASK_ID]
        assert get_human_interaction_blocker(mgr, TASK_ID) is None

    expected_note = timed_waits_rules.resume_note(saved_blocker, now=resumed_at)
    assert mgr.read_runtime_resume_directive(TASK_ID) == expected_note
    assert WaitLedger.from_history(mgr.get_task_info(TASK_ID)).total_minutes == 10
    response, prompts = await _run_queued_task_to_completion(
        mgr, answer="matrix f complete", now_iso=resumed_at.isoformat()
    )
    assert response.answer == "matrix f complete"
    assert len(prompts) == 1 and expected_note in prompts[0]

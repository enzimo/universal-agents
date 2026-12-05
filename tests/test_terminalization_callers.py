"""Caller-side, startup-recovery, and scheduler-sweep tests for task terminalization (A1, A2, C01-C05)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from custom_agents import (
    control_runtime,
    lease_loss_wind_down,
    runtime_recovery,
    task_terminalization_runtime,
    turn_failure_runtime,
)
from custom_agents.strands_agent import UniversalAgent
from custom_agents.task_manager import TaskManager
from custom_agents.task_manager_objectives import ObjectiveSaveFailed
from custom_agents.task_manager_terminalization import MIN_SPACED_RETRY_INTERVAL_SECONDS
from custom_agents.task_records import ReportedWorkIdentity
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import AfterActionReport, Task
from custom_messages.enums import (
    MessageMetaType,
    PlanStatus,
    ProgressState,
)
from tests.test_terminalization_engine import _inject_single_fault


def _utc(offset_seconds: float = 0.0) -> str:
    base = datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc)
    return (base + timedelta(seconds=offset_seconds)).isoformat()


def _manager(tmp_path: Path, name: str = "callers", owner_id: str = "agent-1") -> TaskManager:
    mgr = TaskManager(db_path=str(tmp_path / f"{name}.db"))
    mgr.set_owner_identity(owner_id, "Manager", "team", "TeamArchitect")
    return mgr


def _add_requested_task(mgr: TaskManager, task_id: str, *, response_requested: bool = True) -> Any:
    assert mgr.add_task(
        Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement=f"Goal {task_id}"),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(
            conversation_id=f"conv-{task_id}",
            is_response_requested=response_requested,
        ),
        owner_person_id=None,
    )
    info = mgr.get_task_info(task_id)
    assert info is not None
    return info


def _fake_agent(mgr: TaskManager, *, agent_id: str = "agent-1") -> Any:
    return SimpleNamespace(
        id=agent_id,
        name="Manager",
        team_id="team",
        named_agent_type="TeamArchitect",
        task_manager=mgr,
        deferred_inbox=SimpleNamespace(
            restore=AsyncMock(return_value=0),
            clear=AsyncMock(),
            stored_team_id=AsyncMock(return_value=None),
        ),
        same_role_runtime_takeover_enabled=False,
        main_lane_busy=False,
        is_executing=False,
        _logger=logging.getLogger(f"test.{agent_id}"),
        _conversation_store=None,
        _conversation_compactor=None,
        _conversation_artifact_offloader=None,
        _conversation_summary_generator=None,
        _finalize_conversation_turn=AsyncMock(),
        _notify_context_after_turn=AsyncMock(),
        _send_task_error_response=AsyncMock(),
        _schedule_after_action_report_batch_review=AsyncMock(),
        _pending_work_task=None,
        _continue_pending_work=AsyncMock(),
        _recovery_retry_deadline_seconds=lambda: None,
        _parse_iso_timestamp=lambda raw: datetime.fromisoformat(raw) if raw else None,
        _should_exit=SimpleNamespace(is_set=lambda: False),
        paused=False,
    )


def _setup_objective_for_task(mgr: TaskManager, task_id: str) -> None:
    objective = mgr.create_objective(
        task_id=task_id,
        title=f"Objective {task_id}",
        desired_outcome="Finish cleanly",
        why="Caller fault-injection test",
    )
    if objective.current_plan_id:
        plan = mgr.get_plan(objective.current_plan_id)
        assert plan is not None
        plan.status = PlanStatus.COMPLETED
        mgr.plan_repository.save_plan(plan)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault_site",
    [
        "history",
        "activity",
        "recovery_merge",
        "plan_step_merge",
        "objective_finish",
        "objective_review",
        "archive",
    ],
)
async def test_a1_caller_fault_at_every_effect_archives_and_tells_requester_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    fault_site: str,
) -> None:
    """A1: a single fault at every write in fail_task still archives and notifies requester once."""
    mgr = _manager(tmp_path, f"a1_caller_{fault_site}")
    task_id = f"task-{fault_site}"
    task_info = _add_requested_task(mgr, task_id, response_requested=True)
    if fault_site == "objective_review":
        _setup_objective_for_task(mgr, task_id)
    mgr.get_next_task_to_process()
    agent = _fake_agent(mgr)

    hits = _inject_single_fault(mgr, monkeypatch, fault_site, task_id)
    with caplog.at_level(logging.WARNING):
        await turn_failure_runtime.fail_task_after_turn_error(
            agent, task_id, task_info, RuntimeError("turn exploded")
        )

    assert hits["n"] >= 1
    assert mgr.get_task_info(task_id) is None
    archived = mgr.get_task_from_db(task_id)
    assert archived is not None
    assert archived["status"] == ProgressState.FAILED
    assert agent._send_task_error_response.await_count == 1
    assert "event=turn_failure_post_write_error" in caplog.text


@pytest.mark.asyncio
async def test_a1_archive_fails_both_immediate_passes_then_scheduler_sweep_archives_without_second_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A1 + C04: when archive fails during immediate passes, scheduler sweep archives with no duplicate reply."""
    mgr = _manager(tmp_path, "a1_archive_sweep")
    task_id = "task-archive-outage"
    task_info = _add_requested_task(mgr, task_id, response_requested=True)
    mgr.get_next_task_to_process()
    agent = _fake_agent(mgr)

    orig_save = mgr.task_archive_repository.save_completed_task
    calls = {"n": 0}

    def fail_twice(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] <= 2:
            raise RuntimeError("archive db busy")
        return orig_save(*args, **kwargs)

    monkeypatch.setattr(mgr.task_archive_repository, "save_completed_task", fail_twice)
    await turn_failure_runtime.fail_task_after_turn_error(
        agent, task_id, task_info, RuntimeError("turn exploded")
    )

    assert calls["n"] == 2
    assert agent._send_task_error_response.await_count == 1
    assert mgr.get_task_info(task_id) is not None
    record = mgr.execution_state.terminalization_records[task_id]
    assert record.requester_notified is True

    # Scheduler idle sleep cap should be set while a pending record exists.
    delay = await task_terminalization_runtime.seconds_until_next_terminalization_retry(agent)
    assert delay is not None and 1.0 <= delay <= MIN_SPACED_RETRY_INTERVAL_SECONDS

    # Advance past MIN_SPACED_RETRY_INTERVAL_SECONDS and run the scheduler sweep.
    future_ts = (
        datetime.now(timezone.utc) + timedelta(seconds=MIN_SPACED_RETRY_INTERVAL_SECONDS + 5)
    ).isoformat()
    results = await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent,
        future_ts,
        spaced_pass=True,
        notify_failed_requesters=False,
        wake=True,
    )
    assert len(results) == 1
    assert results[0].archived is True
    assert mgr.get_task_info(task_id) is None
    assert mgr.get_task_from_db(task_id)["status"] == ProgressState.FAILED
    assert agent._send_task_error_response.await_count == 1
    assert await task_terminalization_runtime.seconds_until_next_terminalization_retry(agent) is None


@pytest.mark.asyncio
async def test_c04_restart_after_reply_sent_and_archive_failed_sends_no_second_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C04: reply sent + archive fails + restart -> startup archives and does not notify again."""
    mgr1 = _manager(tmp_path, "c04_notified", owner_id="agent-1")
    task_id = "task-notified-before-crash"
    task_info = _add_requested_task(mgr1, task_id, response_requested=True)
    mgr1.get_next_task_to_process()
    agent1 = _fake_agent(mgr1, agent_id="agent-1")

    monkeypatch.setattr(
        mgr1.task_archive_repository,
        "save_completed_task",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("archive offline")),
    )
    await turn_failure_runtime.fail_task_after_turn_error(
        agent1, task_id, task_info, RuntimeError("boom")
    )
    assert agent1._send_task_error_response.await_count == 1
    assert mgr1.execution_state.terminalization_records[task_id].requester_notified is True

    # Restart into a fresh TaskManager restoring agent-1's state.
    mgr2 = _manager(tmp_path, "c04_notified", owner_id="agent-1")
    agent2 = _fake_agent(mgr2, agent_id="agent-1")
    await runtime_recovery.recover_runtime_after_restart(agent2)

    assert mgr2.get_task_info(task_id) is None
    assert mgr2.get_task_from_db(task_id)["status"] == ProgressState.FAILED
    assert agent2._send_task_error_response.await_count == 0


@pytest.mark.asyncio
async def test_c04_crash_before_reply_notifies_once_across_startup_and_second_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C04 + A1: crash before caller replies -> startup notifies once; second crash before archive does not double-notify."""
    mgr1 = _manager(tmp_path, "c04_crash_before_reply", owner_id="agent-1")
    task_id = "task-crash-mid-fail"
    _add_requested_task(mgr1, task_id, response_requested=True)
    mgr1.get_next_task_to_process()

    # Simulate process crashing inside fail_task after FAILED + record persisted, before caller notified or archived.
    monkeypatch.setattr(
        mgr1.task_archive_repository,
        "save_completed_task",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("archive down")),
    )
    with pytest.raises(RuntimeError, match="archive down"):
        mgr1.fail_task(task_id, "crash before reply", _utc(0))
    assert mgr1.execution_state.terminalization_records[task_id].requester_notified is False

    # First restart: archive STILL down, but startup notifies the requester once and persists requester_notified=True.
    mgr2 = _manager(tmp_path, "c04_crash_before_reply", owner_id="agent-1")
    monkeypatch.setattr(
        mgr2.task_archive_repository,
        "save_completed_task",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("archive still down")),
    )
    agent2 = _fake_agent(mgr2, agent_id="agent-1")
    await runtime_recovery.recover_runtime_after_restart(agent2)

    assert agent2._send_task_error_response.await_count == 1
    assert mgr2.get_task_info(task_id) is not None
    assert mgr2.execution_state.terminalization_records[task_id].requester_notified is True

    # Second restart: archive works now; startup archives with zero additional notifications.
    mgr3 = _manager(tmp_path, "c04_crash_before_reply", owner_id="agent-1")
    agent3 = _fake_agent(mgr3, agent_id="agent-1")
    await runtime_recovery.recover_runtime_after_restart(agent3)

    assert mgr3.get_task_info(task_id) is None
    assert mgr3.get_task_from_db(task_id)["status"] == ProgressState.FAILED
    assert agent3._send_task_error_response.await_count == 0


@pytest.mark.asyncio
async def test_c01_live_parent_with_completed_and_failed_delegated_subtasks_untouched_across_restart_and_sweep(
    tmp_path: Path,
) -> None:
    """C01: delegated subtasks in terminal states stay in memory untouched across startup recovery and scheduler sweep."""
    mgr1 = _manager(tmp_path, "c01_subtasks", owner_id="agent-1")
    _add_requested_task(mgr1, "parent-live", response_requested=True)
    mgr1.get_next_task_to_process()
    mgr1.add_subtask(
        "parent-live",
        Task(task_id="sub-done", parent_task_id="parent-live", task_type=MessageMetaType.REQUEST, problem_statement="A"),
        MessageHeader(from_agent_id="agent-1"),
        MessageMeta(is_response_requested=True),
    )
    mgr1.add_subtask(
        "parent-live",
        Task(task_id="sub-fail", parent_task_id="parent-live", task_type=MessageMetaType.REQUEST, problem_statement="B"),
        MessageHeader(from_agent_id="agent-1"),
        MessageMeta(is_response_requested=True),
    )
    mgr1.add_subtask(
        "parent-live",
        Task(task_id="sub-pending", parent_task_id="parent-live", task_type=MessageMetaType.REQUEST, problem_statement="C"),
        MessageHeader(from_agent_id="agent-1"),
        MessageMeta(is_response_requested=True),
    )
    mgr1.update_main_task_state("sub-done", ProgressState.COMPLETED, _utc(1))
    mgr1.update_main_task_state("sub-fail", ProgressState.FAILED, _utc(2))
    mgr1.update_main_task_state("parent-live", ProgressState.WAITING, _utc(3))
    assert mgr1.execution_state.terminalization_records == {}

    # Restart and run startup recovery + scheduler sweep.
    mgr2 = _manager(tmp_path, "c01_subtasks", owner_id="agent-1")
    agent2 = _fake_agent(mgr2, agent_id="agent-1")
    await runtime_recovery.recover_runtime_after_restart(agent2)
    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent2, _utc(60), spaced_pass=True, notify_failed_requesters=False, wake=True
    )

    assert mgr2.get_task_info("parent-live") is not None
    assert mgr2.get_task_info("sub-done") is not None
    assert mgr2.get_task_info("sub-fail") is not None
    assert mgr2.get_task_info("sub-done").state == ProgressState.COMPLETED
    assert mgr2.get_task_info("sub-fail").state == ProgressState.FAILED
    assert mgr2.task_state.subtask_to_parent_map["sub-done"] == "parent-live"
    assert mgr2.task_state.subtask_to_parent_map["sub-fail"] == "parent-live"
    assert mgr2.get_task_from_db("sub-done") is None
    assert mgr2.get_task_from_db("sub-fail") is None
    assert agent2._send_task_error_response.await_count == 0


@pytest.mark.asyncio
async def test_c03_complete_task_caller_schedules_aar_batch_once_on_history_or_archive_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C03: AAR review batch is scheduled exactly once even when history or archive faults."""
    # Case 1: history raises once -> Pass 2 archives and returns batch -> scheduled once.
    mgr1 = _manager(tmp_path, "c03_history")
    _add_requested_task(mgr1, "t-aar-1", response_requested=True)
    mgr1.get_next_task_to_process()
    mgr1.record_after_action_report(
        AfterActionReport(
            report_id="aar-1",
            source_task_id="t-aar-1-child",
            parent_task_id="t-aar-1",
            source_agent_id="specialist-1",
            source_agent_name="Researcher",
            source_named_agent_type="WebResearchAgent",
            summary="Hit tool friction",
        ),
        identity=ReportedWorkIdentity(person_id=None),
        timestamp=_utc(1),
    )
    agent1 = _fake_agent(mgr1)
    hits = _inject_single_fault(mgr1, monkeypatch, "history", "t-aar-1")

    await UniversalAgent._complete_task_and_schedule_aar_review(agent1, "t-aar-1", _utc(2))
    assert hits["n"] == 2
    assert mgr1.get_task_info("t-aar-1") is None
    assert agent1._schedule_after_action_report_batch_review.await_count == 1

    # Case 2: archive fails on Pass 1 + Pass 2 -> scheduled 0 times during call, then once by sweep.
    mgr2 = _manager(tmp_path, "c03_archive")
    _add_requested_task(mgr2, "t-aar-2", response_requested=True)
    mgr2.get_next_task_to_process()
    mgr2.record_after_action_report(
        AfterActionReport(
            report_id="aar-2",
            source_task_id="t-aar-2-child",
            parent_task_id="t-aar-2",
            source_agent_id="specialist-1",
            source_agent_name="Researcher",
            source_named_agent_type="WebResearchAgent",
            summary="Hit tool friction",
        ),
        identity=ReportedWorkIdentity(person_id=None),
        timestamp=_utc(1),
    )
    agent2 = _fake_agent(mgr2)
    orig_save = mgr2.task_archive_repository.save_completed_task
    calls = {"n": 0}

    def fail_archive_twice(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] <= 2:
            raise RuntimeError("archive down")
        return orig_save(*args, **kwargs)

    monkeypatch.setattr(mgr2.task_archive_repository, "save_completed_task", fail_archive_twice)
    await UniversalAgent._complete_task_and_schedule_aar_review(agent2, "t-aar-2", _utc(2))
    assert agent2._schedule_after_action_report_batch_review.await_count == 0
    assert mgr2.get_task_info("t-aar-2") is not None

    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent2,
        _utc(MIN_SPACED_RETRY_INTERVAL_SECONDS + 10),
        spaced_pass=True,
        notify_failed_requesters=False,
        wake=False,
    )
    assert mgr2.get_task_info("t-aar-2") is None
    assert agent2._schedule_after_action_report_batch_review.await_count == 1


def test_c05_sync_objective_continuation_fail_sites_archive_without_masking_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C05: both synchronous fail_task sites in ObjectiveCoordinator finish/archive on one-time history fault."""
    mgr = _manager(tmp_path, "c05_objectives")
    _add_requested_task(mgr, "src-task", response_requested=False)
    objective = mgr.create_objective(
        task_id="src-task",
        title="Long objective",
        desired_outcome="Complete work",
        why="Test C05",
    )

    orig_append = mgr.append_history_entry

    # Site 1: _ensure_objective_continuation_plan returns False, history raises once in fail_task.
    hits_1 = {"n": 0}

    def fail_history_once_1(task_id: str, summary: str, **kwargs: Any) -> Any:
        if summary.startswith("Task failed:") and hits_1["n"] == 0:
            hits_1["n"] += 1
            raise RuntimeError("history down site 1")
        return orig_append(task_id, summary, **kwargs)

    monkeypatch.setattr(mgr, "append_history_entry", fail_history_once_1)
    monkeypatch.setattr(
        mgr.objective_coordinator,
        "_ensure_objective_continuation_plan",
        lambda *a, **k: False,
    )
    before_ids = set(mgr.task_state.tasks.keys())
    res = mgr.objective_coordinator.start_objective_task(
        objective.objective_id,
        source_task_id="src-task",
        work_brief="Next slice",
    )
    assert res is None
    assert hits_1["n"] == 1
    assert set(mgr.task_state.tasks.keys()) == before_ids

    # Site 2: _record_objective_continuation_start raises ObjectiveSaveFailed, history raises once in fail_task.
    monkeypatch.undo()
    hits_2 = {"n": 0}

    def fail_history_once_2(task_id: str, summary: str, **kwargs: Any) -> Any:
        if summary.startswith("Task failed:") and hits_2["n"] == 0:
            hits_2["n"] += 1
            raise RuntimeError("history down site 2")
        return orig_append(task_id, summary, **kwargs)

    monkeypatch.setattr(mgr, "append_history_entry", fail_history_once_2)
    monkeypatch.setattr(
        mgr.objective_coordinator,
        "_record_objective_continuation_start",
        lambda *a, **k: (_ for _ in ()).throw(ObjectiveSaveFailed("objective store busy")),
    )
    with pytest.raises(ObjectiveSaveFailed, match="objective store busy"):
        mgr.objective_coordinator.start_objective_task(
            objective.objective_id,
            source_task_id="src-task",
            work_brief="Next slice 2",
        )
    assert hits_2["n"] == 1
    assert set(mgr.task_state.tasks.keys()) == before_ids


@pytest.mark.asyncio
async def test_cancel_and_recovery_and_wind_down_callers_archive_on_single_history_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cancel_task (control_runtime), stale recovery, and wind-down deadline fail all finish on a single fault."""
    # 1. control_runtime._terminalize_cancelled_graph
    mgr_cancel = _manager(tmp_path, "caller_cancel")
    cancel_info = _add_requested_task(mgr_cancel, "t-cancel", response_requested=True)
    agent_cancel = _fake_agent(mgr_cancel)
    _inject_single_fault(mgr_cancel, monkeypatch, "history", "t-cancel")
    count = await control_runtime._terminalize_cancelled_graph(
        agent_cancel,
        root_task_id="t-cancel",
        graph=[cancel_info],
        reason="user stopped",
        timestamp=_utc(1),
    )
    assert count == 1
    assert mgr_cancel.get_task_info("t-cancel") is None
    assert mgr_cancel.get_task_from_db("t-cancel")["status"] == ProgressState.CANCELLED

    # 2. runtime_recovery.fail_recovered_executing_task
    mgr_rec = _manager(tmp_path, "caller_recovery")
    rec_info = _add_requested_task(mgr_rec, "t-stale", response_requested=True)
    mgr_rec.get_next_task_to_process()
    agent_rec = _fake_agent(mgr_rec)
    _inject_single_fault(mgr_rec, monkeypatch, "history", "t-stale")
    await runtime_recovery.fail_recovered_executing_task(
        agent_rec,
        rec_info,
        now_ts=_utc(2),
        reason="stale execution snapshot",
        snapshot_age_seconds=999.0,
    )
    assert mgr_rec.get_task_info("t-stale") is None
    assert mgr_rec.get_task_from_db("t-stale")["status"] == ProgressState.FAILED
    assert agent_rec._send_task_error_response.await_count == 1

    # 3. lease_loss_wind_down._fail_waiting_task
    mgr_wd = _manager(tmp_path, "caller_wind_down")
    wd_info = _add_requested_task(mgr_wd, "t-wd", response_requested=True)
    mgr_wd.get_next_task_to_process()
    mgr_wd.update_main_task_state("t-wd", ProgressState.WAITING, _utc(0))
    agent_wd = _fake_agent(mgr_wd)
    _inject_single_fault(mgr_wd, monkeypatch, "history", "t-wd")
    start_dt = datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc)
    wd_state = SimpleNamespace(
        deadline=start_dt + timedelta(minutes=10),
        evidence=SimpleNamespace(lease_lost_at_utc=start_dt, launch_id="launch-1"),
    )
    await lease_loss_wind_down._fail_waiting_task(agent_wd, wd_state, wd_info)
    assert mgr_wd.get_task_info("t-wd") is None
    assert mgr_wd.get_task_from_db("t-wd")["status"] == ProgressState.FAILED
    assert agent_wd._send_task_error_response.await_count == 1


@pytest.mark.asyncio
async def test_f2_stop_between_fail_and_requester_reply_still_notifies_once_after_restart(
    tmp_path: Path,
) -> None:
    """F2: process stop between run_fail_task and _send_task_error_response keeps the record durable so restart replies once and archives."""
    db_name = "f2_stop_before_reply"
    mgr1 = _manager(tmp_path, db_name, owner_id="agent-1")
    task_id = "task-kill-before-reply"
    task_info = _add_requested_task(mgr1, task_id, response_requested=True)
    mgr1.get_next_task_to_process()
    agent1 = _fake_agent(mgr1, agent_id="agent-1")

    class _SimulatedProcessKill(BaseException):
        pass

    async def kill_during_reply(*_args: Any, **_kwargs: Any) -> None:
        raise _SimulatedProcessKill("SIGKILL before sending reply")

    agent1._send_task_error_response = AsyncMock(side_effect=kill_during_reply)

    with pytest.raises(_SimulatedProcessKill):
        await turn_failure_runtime.fail_task_after_turn_error(
            agent1, task_id, task_info, RuntimeError("turn exploded")
        )

    # Task must NOT have been archived before the reply succeeded.
    assert mgr1.get_task_info(task_id) is not None
    assert mgr1.get_task_from_db(task_id) is None
    assert mgr1.execution_state.terminalization_records[task_id].requester_notified is False

    # Restart 1: startup sends the failure reply once and archives the task.
    mgr2 = _manager(tmp_path, db_name, owner_id="agent-1")
    agent2 = _fake_agent(mgr2, agent_id="agent-1")
    await runtime_recovery.recover_runtime_after_restart(agent2)

    assert agent2._send_task_error_response.await_count == 1
    assert mgr2.get_task_info(task_id) is None
    assert mgr2.get_task_from_db(task_id)["status"] == ProgressState.FAILED

    # Restart 2: already archived, zero additional replies.
    mgr3 = _manager(tmp_path, db_name, owner_id="agent-1")
    agent3 = _fake_agent(mgr3, agent_id="agent-1")
    await runtime_recovery.recover_runtime_after_restart(agent3)
    assert agent3._send_task_error_response.await_count == 0


@pytest.mark.asyncio
async def test_f2_startup_send_error_keeps_record_and_retries_on_restart_and_spaced_pass(
    tmp_path: Path,
) -> None:
    """F2: send_error failing during startup keeps the task unarchived so the next restart or spaced pass delivers it once."""
    db_name = "f2_startup_send_error"
    mgr1 = _manager(tmp_path, db_name, owner_id="agent-1")
    task_id = "task-startup-send-err"
    _add_requested_task(mgr1, task_id, response_requested=True)
    mgr1.get_next_task_to_process()
    assert mgr1.fail_task(task_id, "boom", _utc(0), defer_archive_until_notified=True) is True
    assert mgr1.get_task_info(task_id) is not None
    assert mgr1.get_task_from_db(task_id) is None

    # Restart 1: NATS is down during startup -> send_error raises -> task stays unarchived with record intact.
    mgr2 = _manager(tmp_path, db_name, owner_id="agent-1")
    agent2 = _fake_agent(mgr2, agent_id="agent-1")
    agent2._send_task_error_response = AsyncMock(side_effect=RuntimeError("NATS disconnected"))
    await runtime_recovery.recover_runtime_after_restart(agent2)

    assert mgr2.get_task_info(task_id) is not None
    assert mgr2.get_task_from_db(task_id) is None
    assert mgr2.execution_state.terminalization_records[task_id].requester_notified is False

    # Case A: Restart 2 (NATS recovered) delivers the reply once and archives the task.
    mgr3 = _manager(tmp_path, db_name, owner_id="agent-1")
    agent3 = _fake_agent(mgr3, agent_id="agent-1")
    await runtime_recovery.recover_runtime_after_restart(agent3)

    assert agent3._send_task_error_response.await_count == 1
    assert mgr3.get_task_info(task_id) is None
    assert mgr3.get_task_from_db(task_id)["status"] == ProgressState.FAILED

    # Case B: In-process spaced scheduler pass recovers after a startup send_error without needing another restart.
    db_name_b = "f2_spaced_send_recovery"
    mgr_b1 = _manager(tmp_path, db_name_b, owner_id="agent-1")
    tid_b = "task-spaced-send-err"
    _add_requested_task(mgr_b1, tid_b, response_requested=True)
    mgr_b1.get_next_task_to_process()
    assert mgr_b1.fail_task(tid_b, "boom b", _utc(0), defer_archive_until_notified=True) is True

    agent_b = _fake_agent(mgr_b1, agent_id="agent-1")
    calls = {"n": 0}

    async def flaky_send(*_args: Any, **_kwargs: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("NATS temporarily down")

    agent_b._send_task_error_response = AsyncMock(side_effect=flaky_send)
    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent_b, _utc(5), spaced_pass=False, notify_failed_requesters=True, wake=False
    )
    assert mgr_b1.get_task_info(tid_b) is not None

    # Spaced pass after 35s succeeds, sends once, and archives.
    res = await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent_b, _utc(40), spaced_pass=True, notify_failed_requesters=True, wake=False
    )
    assert len(res) == 1 and res[0].archived is True
    assert calls["n"] == 2
    assert mgr_b1.get_task_info(tid_b) is None
    assert mgr_b1.get_task_from_db(tid_b)["status"] == ProgressState.FAILED


@pytest.mark.asyncio
async def test_f4_worker_with_pending_terminalization_holds_work_takeover_sees_it_and_wind_down_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F4: pending terminalization counts as held work, is visible to orphaned-work takeover, and finishes before wind-down exit."""
    from custom_agents.orphaned_work_takeover import _unfinished_tasks
    from custom_agents.strands_team import worker_holds_work

    mgr = TaskManager(db_path=str(tmp_path / "f4_worker.db"))
    mgr.set_owner_identity("worker-1", "Worker", "team", "Researcher")
    task_id = "w-task"
    info = _add_requested_task(mgr, task_id, response_requested=True)
    mgr.get_next_task_to_process()
    agent = _fake_agent(mgr, agent_id="worker-1")
    agent.named_agent_type = "Researcher"
    agent.deferred_inbox = []

    orig_save = mgr.task_archive_repository.save_completed_task
    archive_down = {"value": True}

    def flaky_archive(*args: Any, **kwargs: Any) -> Any:
        if archive_down["value"]:
            raise RuntimeError("archive offline")
        return orig_save(*args, **kwargs)

    monkeypatch.setattr(mgr.task_archive_repository, "save_completed_task", flaky_archive)
    await turn_failure_runtime.fail_task_after_turn_error(agent, task_id, info, RuntimeError("boom"))

    assert mgr.get_task_info(task_id).state == ProgressState.FAILED
    assert task_id in mgr.execution_state.terminalization_records
    # Worker idle/drain exit check sees held work.
    assert await worker_holds_work(agent) is True
    # Orphaned-work takeover sees the dead owner's row as unfinished work.
    rows = mgr.runtime_state_store.load_task_runtime_by_owner("worker-1")
    assert [r.task_id for row in rows for r in _unfinished_tasks(row)] == [task_id]

    # Archive recovers; lease-loss wind-down runs its final finishing pass before exit_agent().
    archive_down["value"] = False
    exited = {"called": False}

    async def fake_exit() -> None:
        assert mgr.get_task_info(task_id) is None
        assert mgr.get_task_from_db(task_id)["status"] == ProgressState.FAILED
        exited["called"] = True

    agent.exit_agent = fake_exit
    monkeypatch.setattr(lease_loss_wind_down, "_leave_shared_queue", AsyncMock())
    monkeypatch.setattr(lease_loss_wind_down, "_hand_back_deferred_requests", AsyncMock())
    monkeypatch.setattr(lease_loss_wind_down, "_wait_for_resumable_tasks", AsyncMock())
    wd_state = SimpleNamespace(
        resumable_task_ids=set(),
        evidence=SimpleNamespace(launch_id="launch-f4"),
    )
    await lease_loss_wind_down._run_wind_down(agent, wd_state)
    assert exited["called"] is True
    assert agent._send_task_error_response.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_state", [ProgressState.FAILED, ProgressState.COMPLETED])
async def test_f5_team_change_restart_skips_terminal_tasks_without_second_reply_or_discard_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, terminal_state: ProgressState
) -> None:
    """F5: team-change restart skips already-terminal tasks and lets startup sweep archive them cleanly."""
    db_path = str(tmp_path / f"f5_{terminal_state.value}.db")
    mgr1 = TaskManager(db_path=db_path)
    mgr1.set_owner_identity("agent-1", "Manager", "team-old", "TeamArchitect")
    task_id = f"t-{terminal_state.value}"
    info = _add_requested_task(mgr1, task_id, response_requested=True)
    mgr1.get_next_task_to_process()
    agent1 = _fake_agent(mgr1, agent_id="agent-1")
    agent1.team_id = "team-old"

    monkeypatch.setattr(
        mgr1.task_archive_repository,
        "save_completed_task",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("archive offline")),
    )
    if terminal_state == ProgressState.FAILED:
        await turn_failure_runtime.fail_task_after_turn_error(agent1, task_id, info, RuntimeError("boom"))
        assert agent1._send_task_error_response.await_count == 1
        assert mgr1.execution_state.terminalization_records[task_id].requester_notified is True
    else:
        with pytest.raises(RuntimeError, match="archive offline"):
            mgr1.complete_task(task_id, _utc(0))

    # Restart under team-new.
    mgr2 = TaskManager(db_path=db_path)
    mgr2.set_owner_identity("agent-1", "Manager", "team-new", "TeamArchitect")
    agent2 = _fake_agent(mgr2, agent_id="agent-1")
    agent2.team_id = "team-new"
    await runtime_recovery.recover_runtime_after_restart(agent2)

    assert agent2._send_task_error_response.await_count == 0
    assert mgr2.get_task_info(task_id) is None
    archived = mgr2.get_task_from_db(task_id)
    assert archived is not None
    assert archived["status"] == terminal_state
    discard_hist = [
        e.summary
        for e in archived["main_task"].execution_history
        if "Discarded after restart" in e.summary
    ]
    assert discard_hist == []


@pytest.mark.asyncio
async def test_f6_startup_recovery_finishes_terminal_children_before_waking_waiting_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F6: startup recovery finishes unarchived plan-step and recovery children before re-queuing WAITING roots."""
    from custom_messages.enums import ExecutionPlanItemStatus, PlanActionType

    # Case 1: completed plan step 1 with step 2 pending + restart before PLAN_STEP_MERGE.
    db1 = str(tmp_path / "f6_plan_step.db")
    mgr1 = TaskManager(db_path=db1)
    mgr1.set_owner_identity("agent-1", "Manager", "team", "TeamArchitect")
    _add_requested_task(mgr1, "root-p6", response_requested=True)
    plan = mgr1.activate_plan_execution(
        "root-p6",
        steps=[{"title": "Step 1", "objective": "First"}, {"title": "Step 2", "objective": "Second"}],
        final_review=False,
    )
    assert plan is not None
    step1 = plan.plan_steps[0].current_step_task_id
    assert step1 is not None
    mgr1.update_main_task_state("root-p6", ProgressState.WAITING, _utc(0))
    monkeypatch.setattr(
        mgr1,
        "merge_plan_step_result_and_continue",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("crash before plan merge")),
    )
    with pytest.raises(RuntimeError, match="crash before plan merge"):
        mgr1.complete_task(step1, _utc(1))

    mgr1_restarted = TaskManager(db_path=db1)
    mgr1_restarted.set_owner_identity("agent-1", "Manager", "team", "TeamArchitect")
    agent1 = _fake_agent(mgr1_restarted, agent_id="agent-1")
    await runtime_recovery.recover_runtime_after_restart(agent1)

    assert mgr1_restarted.get_task_info(step1) is None
    updated_plan = mgr1_restarted.get_plan(plan.plan_id)
    assert updated_plan is not None
    step2 = updated_plan.plan_steps[1].current_step_task_id
    assert step2 is not None
    assert updated_plan.plan_steps[1].status == ExecutionPlanItemStatus.IN_PROGRESS
    assert mgr1_restarted.get_task_info("root-p6").state == ProgressState.WAITING
    assert "root-p6" not in mgr1_restarted.task_state.task_queue
    assert step2 in mgr1_restarted.task_state.task_queue

    # Case 2: completed isolated recovery task + restart before RECOVERY_MERGE.
    db2 = str(tmp_path / "f6_recovery.db")
    mgr2 = TaskManager(db_path=db2)
    mgr2.set_owner_identity("agent-1", "Manager", "team", "TeamArchitect")
    _add_requested_task(mgr2, "orig-p6", response_requested=True)
    mgr2.set_task_plan("orig-p6", "Original plan")
    ri = mgr2.start_isolated_recovery_task(
        "orig-p6",
        failure_type="tool_error",
        failure_summary="boom",
        recovery_brief="Recover",
        header=MessageHeader(from_agent_id="gateway"),
        meta=MessageMeta(conversation_id="rc6"),
    )
    assert ri is not None
    rid = ri.task.task_id
    mgr2.update_main_task_state("orig-p6", ProgressState.WAITING, _utc(0))
    monkeypatch.setattr(
        mgr2,
        "merge_recovery_result_and_resume_original",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("crash before recovery merge")),
    )
    with pytest.raises(RuntimeError, match="crash before recovery merge"):
        mgr2.complete_task(rid, _utc(1))

    mgr2_restarted = TaskManager(db_path=db2)
    mgr2_restarted.set_owner_identity("agent-1", "Manager", "team", "TeamArchitect")
    agent2 = _fake_agent(mgr2_restarted, agent_id="agent-1")
    await runtime_recovery.recover_runtime_after_restart(agent2)

    assert mgr2_restarted.get_task_info(rid) is None
    orig_plan = mgr2_restarted.get_plan(mgr2_restarted.get_task_plan_id("orig-p6"))
    assert orig_plan is not None
    ready_actions = [
        a for a in orig_plan.plan_actions if a.action_type == PlanActionType.RECOVERY_RESULT_READY
    ]
    assert len(ready_actions) == 1
    assert ready_actions[0].details.get("merge_status") == "merged_resumed"
    resume_actions = [
        a for a in orig_plan.plan_actions if a.action_type == PlanActionType.RESUME_TASK
    ]
    assert len(resume_actions) == 1
    assert mgr2_restarted.get_task_info("orig-p6").state == ProgressState.PARTIAL
    assert "orig-p6" in mgr2_restarted.task_state.task_queue


@pytest.mark.asyncio
async def test_f8_async_retry_does_not_swallow_custody_loss_and_per_task_takeover_reports_custody_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F8: Pass-2 retry preserves RuntimeCustodyLost, and per-task takeover during fail_task returns custody_lost=True with 0 replies."""
    from storage.runtime_custody import CustodyStore, RuntimeCustodyLost

    # Part 1: Pass 2 raises RuntimeCustodyLost(TASK_RUNTIME) -> custody_lost=True; DEFERRED_MESSAGES -> re-raises.
    mgr = _manager(tmp_path, "f8_retry_custody")
    _add_requested_task(mgr, "t-custody", response_requested=True)
    mgr.get_next_task_to_process()
    assert mgr.fail_task("t-custody", "boom", _utc(0), defer_archive_until_notified=True) is True
    agent = _fake_agent(mgr)

    def raise_task_custody(*_a: Any, **_kw: Any) -> Any:
        mgr.task_state.tasks.pop("t-custody", None)
        raise RuntimeCustodyLost("agent-1", CustodyStore.TASK_RUNTIME)

    monkeypatch.setattr(mgr, "finish_task_terminalization", raise_task_custody)
    outcome = await task_terminalization_runtime.terminalized_despite_error(
        agent,
        mgr,
        "t-custody",
        RuntimeError("history write failed"),
        state=ProgressState.FAILED,
        post_write_event="post",
        custody_moved_event="moved",
    )
    assert outcome.custody_lost is True
    assert outcome.terminalized is False

    mgr_def = _manager(tmp_path, "f8_retry_deferred")
    _add_requested_task(mgr_def, "t-def", response_requested=True)
    mgr_def.get_next_task_to_process()
    assert mgr_def.fail_task("t-def", "boom", _utc(0), defer_archive_until_notified=True) is True
    agent_def = _fake_agent(mgr_def)
    monkeypatch.setattr(
        mgr_def,
        "finish_task_terminalization",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            RuntimeCustodyLost("agent-1", CustodyStore.DEFERRED_MESSAGES)
        ),
    )
    with pytest.raises(RuntimeCustodyLost):
        await task_terminalization_runtime.terminalized_despite_error(
            agent_def,
            mgr_def,
            "t-def",
            RuntimeError("history write failed"),
            state=ProgressState.FAILED,
            post_write_event="post",
            custody_moved_event="moved",
        )

    # Part 2: Real two-manager per-task takeover during fail_task (probe_release_fail.py).
    db_path = str(tmp_path / "f8_takeover.db")
    mgr_a = TaskManager(db_path=db_path)
    mgr_a.set_owner_identity("worker_a", "worker_a", "team", "Worker")
    mgr_b = TaskManager(db_path=db_path)
    mgr_b.set_owner_identity("worker_b", "worker_b", "team", "Worker")

    assert mgr_a.add_task(
        Task(task_id="taken", parent_task_id="parent", task_type=MessageMetaType.REQUEST, problem_statement="w"),
        MessageHeader(from_agent_id="requester"),
        MessageMeta(is_response_requested=True),
        owner_person_id=None,
    )
    assert mgr_a.add_task(
        Task(task_id="kept", parent_task_id="parent", task_type=MessageMetaType.REQUEST, problem_statement="w"),
        MessageHeader(from_agent_id="requester"),
        MessageMeta(is_response_requested=True),
        owner_person_id=None,
    )
    assert mgr_b.add_task(
        Task(task_id="taken", parent_task_id="parent", task_type=MessageMetaType.REQUEST, problem_statement="w"),
        MessageHeader(from_agent_id="requester"),
        MessageMeta(is_response_requested=True),
        owner_person_id=None,
        custody_takeover_from="worker_a",
    )

    taken_info = mgr_a.get_task_info("taken")
    assert taken_info is not None
    agent_a = _fake_agent(mgr_a, agent_id="worker_a")
    agent_a._custody_release = None
    await turn_failure_runtime.fail_task_after_turn_error(
        agent_a, "taken", taken_info, RuntimeError("late turn failure")
    )
    assert agent_a._send_task_error_response.await_count == 0
    assert mgr_a.get_task_info("taken") is None
    assert mgr_a.get_task_from_db("taken") is None
    assert "taken" not in mgr_a.execution_state.terminalization_records


@pytest.mark.asyncio
async def test_f11_unreadable_wait_reads_requester_notified_before_archiving_and_startup_notifies_context_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F11: unreadable-wait reads requester_notified before archive (no duplicate reply); startup calls _notify_context_after_turn once."""
    from custom_agents import paused_wait_resume
    from custom_agents.task_human_interaction_blockers import record_human_interaction_blocker

    # Part 1: probe_dup_notify_unreadable_wait.py
    mgr = _manager(tmp_path, "f11_unreadable")
    tid = "task-f11-wait"
    _add_requested_task(mgr, tid, response_requested=True)
    mgr.get_next_task_to_process()
    mgr.update_main_task_state(tid, ProgressState.WAITING, _utc(0))
    record_human_interaction_blocker(
        mgr, tid, {"kind": "timed_wait", "resume_at": "2026-01-01T00:00:00+00:00"}
    )
    agent = _fake_agent(mgr)

    real_save = mgr.task_archive_repository.save_completed_task
    fail_archive = {"value": True}

    def flaky_save(*args: Any, **kwargs: Any) -> Any:
        if fail_archive["value"]:
            raise RuntimeError("archive db busy")
        return real_save(*args, **kwargs)

    monkeypatch.setattr(mgr.task_archive_repository, "save_completed_task", flaky_save)
    with pytest.raises(RuntimeError, match="archive db busy"):
        mgr.fail_task(tid, "boom", _utc(1))

    # Startup sweep notifies once and records requester_notified=True while archive is still down.
    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent, _utc(2), spaced_pass=False, notify_failed_requesters=True, wake=False
    )
    assert agent._send_task_error_response.await_count == 1
    assert mgr.execution_state.terminalization_records[tid].requester_notified is True

    # Archive recovers; unreadable-wait path re-enters -> archives WITHOUT sending a second reply.
    fail_archive["value"] = False
    ok = await paused_wait_resume.fail_unreadable_wait_task(
        agent, task_id=tid, message="wait record unreadable", log_event="f11_unreadable"
    )
    assert ok is True
    assert mgr.get_task_info(tid) is None
    assert mgr.get_task_from_db(tid)["status"] == ProgressState.FAILED
    assert agent._send_task_error_response.await_count == 1

    # Part 2: startup recovery does not call _notify_context_after_turn twice when _finalize_conversation_turn calls it.
    mgr2 = _manager(tmp_path, "f11_ctx")
    tid2 = "task-f11-ctx"
    _add_requested_task(mgr2, tid2, response_requested=True)
    mgr2.get_next_task_to_process()
    assert mgr2.fail_task(tid2, "boom", _utc(0), defer_archive_until_notified=True) is True
    agent2 = _fake_agent(mgr2)
    ctx_calls = {"n": 0}

    async def notify_ctx(**_kwargs: Any) -> None:
        ctx_calls["n"] += 1

    async def finalize_turn(task_info: Any, *, task_status: str) -> None:
        await agent2._notify_context_after_turn(task_info=task_info, task_status=task_status)

    agent2._notify_context_after_turn = AsyncMock(side_effect=notify_ctx)
    agent2._finalize_conversation_turn = AsyncMock(side_effect=finalize_turn)

    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent2, _utc(5), spaced_pass=False, notify_failed_requesters=True, wake=False
    )
    assert ctx_calls["n"] == 1
    assert agent2._send_task_error_response.await_count == 1
    assert mgr2.get_task_from_db(tid2)["status"] == ProgressState.FAILED


@pytest.mark.asyncio
async def test_c17_spaced_failure_send_retries_finalize_turn_and_context_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C17: spaced failure-reply retries (and restarts) never re-run conversation finalization or _notify_context_after_turn."""
    # Part 1: Caller finalizes + notifies context once, then send fails on caller + 2 spaced passes and succeeds on 3rd.
    mgr = _manager(tmp_path, "c17_spaced_once")
    tid = "task-c17-spaced"
    info = _add_requested_task(mgr, tid, response_requested=True)
    mgr.get_next_task_to_process()
    agent = _fake_agent(mgr)

    counts = {"finalize": 0, "notify_ctx": 0, "send": 0}

    async def fake_finalize_runtime(**_kwargs: Any) -> None:
        counts["finalize"] += 1

    async def fake_notify_ctx(**_kwargs: Any) -> None:
        counts["notify_ctx"] += 1

    async def fake_agent_finalize(task_info: Any, *, task_status: str) -> None:
        counts["finalize"] += 1
        await agent._notify_context_after_turn(task_info=task_info, task_status=task_status)

    async def flaky_send(*_args: Any, **_kwargs: Any) -> None:
        counts["send"] += 1
        if counts["send"] <= 3:
            raise RuntimeError("NATS disconnected")

    monkeypatch.setattr(turn_failure_runtime, "finalize_conversation_turn", fake_finalize_runtime)
    agent._notify_context_after_turn = AsyncMock(side_effect=fake_notify_ctx)
    agent._finalize_conversation_turn = AsyncMock(side_effect=fake_agent_finalize)
    agent._send_task_error_response = AsyncMock(side_effect=flaky_send)

    with pytest.raises(RuntimeError, match="NATS disconnected"):
        await turn_failure_runtime.fail_task_after_turn_error(
            agent, tid, info, RuntimeError("turn failed")
        )
    assert counts == {"finalize": 1, "notify_ctx": 1, "send": 1}
    assert mgr.get_task_info(tid) is not None
    rec = mgr.execution_state.terminalization_records[tid]
    assert rec.turn_finalized is True
    assert rec.requester_notified is False

    # Move anchor to deterministic base so spaced passes at +40s, +80s, +120s are each eligible.
    rec.first_failed_at = _utc(0)
    mgr._persist_runtime_state()

    # Spaced pass 1 (+40s): send fails again; finalize/notify_ctx must NOT re-run.
    res1 = await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent, _utc(40), spaced_pass=True, notify_failed_requesters=True, wake=False
    )
    assert len(res1) == 1 and res1[0].archived is False
    assert counts == {"finalize": 1, "notify_ctx": 1, "send": 2}

    # Spaced pass 2 (+80s): send fails again; finalize/notify_ctx must NOT re-run.
    res2 = await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent, _utc(80), spaced_pass=True, notify_failed_requesters=True, wake=False
    )
    assert len(res2) == 1 and res2[0].archived is False
    assert counts == {"finalize": 1, "notify_ctx": 1, "send": 3}

    # Spaced pass 3 (+120s): send succeeds and archives; finalize/notify_ctx still 1 in total.
    res3 = await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent, _utc(120), spaced_pass=True, notify_failed_requesters=True, wake=False
    )
    assert len(res3) == 1 and res3[0].archived is True
    assert counts == {"finalize": 1, "notify_ctx": 1, "send": 4}
    assert mgr.get_task_info(tid) is None
    assert mgr.get_task_from_db(tid)["status"] == ProgressState.FAILED

    # Part 2: Crash before finalize -> startup finalizes once and persists turn_finalized=True;
    # subsequent spaced retries and another restart skip finalize and only retry the send.
    db_name = "c17_restart_once"
    mgr_a = _manager(tmp_path, db_name)
    tid2 = "task-c17-restart"
    _add_requested_task(mgr_a, tid2, response_requested=True)
    mgr_a.get_next_task_to_process()
    assert mgr_a.fail_task(tid2, "crash before finalize", _utc(0), defer_archive_until_notified=True) is True
    assert mgr_a.execution_state.terminalization_records[tid2].turn_finalized is False

    mgr_b = _manager(tmp_path, db_name)
    assert mgr_b.restore_runtime_state() is not None
    agent_b = _fake_agent(mgr_b)
    b_counts = {"finalize": 0, "notify_ctx": 0, "send": 0}

    async def b_notify_ctx(**_kwargs: Any) -> None:
        b_counts["notify_ctx"] += 1

    async def b_finalize(task_info: Any, *, task_status: str) -> None:
        b_counts["finalize"] += 1
        await agent_b._notify_context_after_turn(task_info=task_info, task_status=task_status)

    async def b_flaky_send(*_args: Any, **_kwargs: Any) -> None:
        b_counts["send"] += 1
        raise RuntimeError("NATS still down")

    agent_b._notify_context_after_turn = AsyncMock(side_effect=b_notify_ctx)
    agent_b._finalize_conversation_turn = AsyncMock(side_effect=b_finalize)
    agent_b._send_task_error_response = AsyncMock(side_effect=b_flaky_send)

    # Startup pass finalizes once and fails send.
    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent_b, _utc(5), spaced_pass=False, notify_failed_requesters=True, wake=False
    )
    assert b_counts == {"finalize": 1, "notify_ctx": 1, "send": 1}
    assert mgr_b.execution_state.terminalization_records[tid2].turn_finalized is True

    # Spaced pass retries only the send.
    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent_b, _utc(45), spaced_pass=True, notify_failed_requesters=True, wake=False
    )
    assert b_counts == {"finalize": 1, "notify_ctx": 1, "send": 2}

    # Restart after NATS recovers: skips finalize (already persisted) and delivers reply once.
    mgr_c = _manager(tmp_path, db_name)
    agent_c = _fake_agent(mgr_c)
    await runtime_recovery.recover_runtime_after_restart(agent_c)
    assert agent_c._finalize_conversation_turn.await_count == 0
    assert agent_c._notify_context_after_turn.await_count == 0
    assert agent_c._send_task_error_response.await_count == 1
    assert mgr_c.get_task_info(tid2) is None
    assert mgr_c.get_task_from_db(tid2)["status"] == ProgressState.FAILED

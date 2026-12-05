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

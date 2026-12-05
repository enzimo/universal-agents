"""Caller-side, startup-recovery, wind-down, and scheduler-sweep tests for task terminalization."""

from __future__ import annotations

import asyncio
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
    orphaned_work_takeover,
    runtime_recovery,
    scheduled_runtime,
    subtask_watchdog_runtime,
    task_steering_runtime,
    task_terminalization_runtime,
    timed_wait_runtime,
    turn_failure_runtime,
)
from custom_agents.custody_loss import CustodyRelease
from custom_agents.strands_agent import UniversalAgent
from custom_agents.task_manager import TaskManager
from custom_agents.task_manager_terminalization import MIN_SPACED_RETRY_INTERVAL_SECONDS
from custom_agents.task_records import ReportedWorkIdentity
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import AfterActionReport, Task, TaskSteering
from custom_messages.contracts.worker_handback_v1 import WIND_DOWN_LEASE_LOST
from custom_messages.enums import (
    MessageMetaType,
    PlanStatus,
    ProgressState,
    TaskSteeringStatus,
    TaskSteeringType,
)
from storage.runtime_custody import CustodyStore, RuntimeCustodyLost
from tests.test_terminalization_engine import _inject_single_fault


def _utc(offset_seconds: float = 0.0) -> str:
    base = datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc)
    return (base + timedelta(seconds=offset_seconds)).isoformat()


def _manager(tmp_path: Path, name: str = "callers", owner_id: str = "agent-1") -> TaskManager:
    mgr = TaskManager(db_path=str(tmp_path / f"{name}.db"))
    mgr.set_owner_identity(owner_id, "Manager", "team", "TeamArchitect")
    return mgr


def _add_requested_task(
    mgr: TaskManager,
    task_id: str,
    *,
    response_requested: bool = True,
    custody_token: int | None = None,
) -> Any:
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
    if custody_token is not None:
        info.custody_token = custody_token
        mgr._persist_runtime_state()
    return info


def _fake_agent(mgr: TaskManager, *, agent_id: str = "agent-1") -> Any:
    return SimpleNamespace(
        id=agent_id,
        name="Manager",
        team_id="team",
        named_agent_type="TeamArchitect",
        is_team_lead=True,
        task_manager=mgr,
        deferred_inbox=SimpleNamespace(
            restore=AsyncMock(return_value=0),
            clear=AsyncMock(),
            stored_team_id=AsyncMock(return_value=None),
            messages=[],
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
        _processed_task_steering_ids=set(),
        _pending_interrupt_responses={},
        paused=False,
        subtask_watchdog_interval_seconds=60.0,
        _schedule_store=SimpleNamespace(get_earliest_fire_time=lambda **_kw: None),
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
        "tracking_persist",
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
    """A1: a single fault at every write in fail_task still archives and notifies requester once with custody_token."""
    mgr = _manager(tmp_path, f"a1_caller_{fault_site}")
    task_id = f"task-{fault_site}"
    task_info = _add_requested_task(mgr, task_id, response_requested=True, custody_token=7)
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
    assert agent._send_task_error_response.await_args.kwargs.get("custody_token") == 7
    assert "event=turn_failure_post_write_error" in caplog.text


@pytest.mark.asyncio
async def test_a1_archive_fails_both_immediate_passes_then_scheduler_sweep_archives_without_second_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A1: when archive fails during immediate passes, scheduler sweep archives with no duplicate reply."""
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
    rec = mgr.execution_state.terminalization_records[task_id]
    assert rec.requester_notified is True
    assert rec.turn_finalized is True

    # Next spaced sweep runs after the 30s interval and archives without sending a second reply.
    later = (datetime.now(timezone.utc) + timedelta(seconds=MIN_SPACED_RETRY_INTERVAL_SECONDS + 5)).isoformat()
    results = await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent, later, spaced_pass=True, notify_failed_requesters=True, wake=False
    )
    assert len(results) == 1 and results[0].archived is True
    assert mgr.get_task_info(task_id) is None
    assert mgr.get_task_from_db(task_id)["status"] == ProgressState.FAILED
    assert agent._send_task_error_response.await_count == 1


@pytest.mark.asyncio
async def test_restart_after_reply_sent_and_archive_failed_sends_no_second_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Restarting after requester_notified was persisted archives on startup with zero duplicate replies."""
    db_path = str(tmp_path / "restart_after_reply.db")
    mgr1 = TaskManager(db_path=db_path)
    mgr1.set_owner_identity("agent-1", "Manager", "team", "TeamArchitect")
    task_info = _add_requested_task(mgr1, "t-notified", response_requested=True)
    mgr1.get_next_task_to_process()
    agent1 = _fake_agent(mgr1)

    monkeypatch.setattr(
        mgr1.task_archive_repository,
        "save_completed_task",
        lambda **_kw: (_ for _ in ()).throw(RuntimeError("archive offline")),
    )
    await turn_failure_runtime.fail_task_after_turn_error(
        agent1, "t-notified", task_info, RuntimeError("boom")
    )
    assert agent1._send_task_error_response.await_count == 1
    assert mgr1.execution_state.terminalization_records["t-notified"].requester_notified is True

    # Restart on a fresh TaskManager with working archive storage.
    mgr2 = TaskManager(db_path=db_path)
    mgr2.set_owner_identity("agent-1", "Manager", "team", "TeamArchitect")
    agent2 = _fake_agent(mgr2)
    await runtime_recovery.recover_runtime_after_restart(agent2)

    assert agent2._send_task_error_response.await_count == 0
    assert agent2._finalize_conversation_turn.await_count == 0
    assert mgr2.get_task_info("t-notified") is None
    assert mgr2.get_task_from_db("t-notified")["status"] == ProgressState.FAILED


@pytest.mark.asyncio
async def test_crash_before_reply_notifies_once_with_custody_token_across_startup_and_second_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Crash between fail_task and reply: startup notifies once forwarding custody_token; second restart does not resend."""
    db_path = str(tmp_path / "crash_before_reply.db")
    mgr1 = TaskManager(db_path=db_path)
    mgr1.set_owner_identity("agent-1", "Manager", "team", "TeamArchitect")
    _add_requested_task(mgr1, "t-unnotified", response_requested=True, custody_token=19)
    mgr1.get_next_task_to_process()
    assert mgr1.fail_task(
        "t-unnotified", "boom before reply", _utc(0), defer_archive_until_notified=True
    ) is True
    assert mgr1.get_task_info("t-unnotified") is not None

    # Restart 1: reply succeeds, but archive fails -> requester_notified persisted as True.
    mgr2 = TaskManager(db_path=db_path)
    mgr2.set_owner_identity("agent-1", "Manager", "team", "TeamArchitect")
    monkeypatch.setattr(
        mgr2.task_archive_repository,
        "save_completed_task",
        lambda **_kw: (_ for _ in ()).throw(RuntimeError("archive offline")),
    )
    agent2 = _fake_agent(mgr2)
    await runtime_recovery.recover_runtime_after_restart(agent2)

    assert agent2._send_task_error_response.await_count == 1
    assert agent2._send_task_error_response.await_args.kwargs.get("custody_token") == 19
    assert agent2._finalize_conversation_turn.await_count == 1
    assert mgr2.get_task_info("t-unnotified") is not None
    assert mgr2.execution_state.terminalization_records["t-unnotified"].requester_notified is True

    # Restart 2: archive now succeeds, and requester is NOT notified a second time.
    mgr3 = TaskManager(db_path=db_path)
    mgr3.set_owner_identity("agent-1", "Manager", "team", "TeamArchitect")
    agent3 = _fake_agent(mgr3)
    await runtime_recovery.recover_runtime_after_restart(agent3)

    assert agent3._send_task_error_response.await_count == 0
    assert agent3._finalize_conversation_turn.await_count == 0
    assert mgr3.get_task_info("t-unnotified") is None
    assert mgr3.get_task_from_db("t-unnotified")["status"] == ProgressState.FAILED


@pytest.mark.asyncio
async def test_live_parent_with_completed_and_failed_delegated_subtasks_untouched_across_restart_and_sweep(
    tmp_path: Path,
) -> None:
    """Terminal delegated subtasks without TaskTerminalizationRecord stay untouched on startup and sweep."""
    db_path = str(tmp_path / "delegated_subtasks.db")
    mgr1 = TaskManager(db_path=db_path)
    mgr1.set_owner_identity("agent-1", "Manager", "team", "TeamArchitect")
    _add_requested_task(mgr1, "parent-1")
    mgr1.add_subtask(
        "parent-1",
        Task(task_id="sub-ok", task_type=MessageMetaType.REQUEST, problem_statement="Sub 1"),
        MessageHeader(from_agent_id="agent-1"),
        MessageMeta(conversation_id="conv-parent-1"),
    )
    mgr1.add_subtask(
        "parent-1",
        Task(task_id="sub-err", task_type=MessageMetaType.REQUEST, problem_statement="Sub 2"),
        MessageHeader(from_agent_id="agent-1"),
        MessageMeta(conversation_id="conv-parent-1"),
    )
    mgr1.update_main_task_state("sub-ok", ProgressState.COMPLETED, _utc(1))
    mgr1.update_main_task_state("sub-err", ProgressState.FAILED, _utc(2))
    mgr1.update_main_task_state("parent-1", ProgressState.WAITING, _utc(3))

    mgr2 = TaskManager(db_path=db_path)
    mgr2.set_owner_identity("agent-1", "Manager", "team", "TeamArchitect")
    agent2 = _fake_agent(mgr2)
    await runtime_recovery.recover_runtime_after_restart(agent2)
    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent2, _utc(60), spaced_pass=True, notify_failed_requesters=True, wake=False
    )

    assert mgr2.get_task_info("sub-ok") is not None
    assert mgr2.get_task_info("sub-err") is not None
    assert mgr2.get_task_from_db("sub-ok") is None
    assert mgr2.get_task_from_db("sub-err") is None
    assert agent2._send_task_error_response.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("fault_site", ["history", "archive"])
async def test_complete_task_caller_schedules_aar_batch_once_on_history_or_archive_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault_site: str,
) -> None:
    """_complete_task_and_schedule_aar_review recovers from a single fault and schedules AAR batches once."""
    mgr = _manager(tmp_path, f"complete_aar_{fault_site}")
    _add_requested_task(mgr, "t-aar")
    mgr.get_next_task_to_process()
    mgr.record_after_action_report(
        AfterActionReport(
            report_id="aar-caller-1",
            source_task_id="sub-1",
            parent_task_id="t-aar",
            source_agent_id="worker-1",
            source_agent_name="Worker",
            source_named_agent_type="Researcher",
            summary="Done",
        ),
        identity=ReportedWorkIdentity(person_id=None),
        timestamp=_utc(1),
    )
    agent = _fake_agent(mgr)
    hits = _inject_single_fault(mgr, monkeypatch, fault_site, "t-aar")

    await UniversalAgent._complete_task_and_schedule_aar_review(agent, "t-aar", _utc(5))

    assert hits["n"] == 2
    assert mgr.get_task_info("t-aar") is None
    assert mgr.get_task_from_db("t-aar")["status"] == ProgressState.COMPLETED
    assert agent._schedule_after_action_report_batch_review.await_count == 1


@pytest.mark.asyncio
async def test_cancel_and_recovery_and_wind_down_callers_archive_on_single_history_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """control_runtime, runtime_recovery.fail_recovered_executing_task, and lease_loss_wind_down all archive on fault."""
    # 1. control_runtime._terminalize_cancelled_graph
    mgr_cancel = _manager(tmp_path, "cancel_caller")
    info_c = _add_requested_task(mgr_cancel, "t-cancel")
    agent_c = _fake_agent(mgr_cancel)
    _inject_single_fault(mgr_cancel, monkeypatch, "history", "t-cancel")
    cancelled = await control_runtime._terminalize_cancelled_graph(
        agent_c,
        root_task_id="t-cancel",
        graph=[info_c],
        reason="user stop",
        timestamp=_utc(0),
    )
    assert cancelled == 1
    assert mgr_cancel.get_task_info("t-cancel") is None
    assert mgr_cancel.get_task_from_db("t-cancel")["status"] == ProgressState.CANCELLED

    # 2. runtime_recovery.fail_recovered_executing_task
    mgr_rec = _manager(tmp_path, "recovery_caller")
    info_r = _add_requested_task(mgr_rec, "t-rec", custody_token=11)
    mgr_rec.get_next_task_to_process()
    agent_r = _fake_agent(mgr_rec)
    _inject_single_fault(mgr_rec, monkeypatch, "history", "t-rec")
    await runtime_recovery.fail_recovered_executing_task(
        agent_r, info_r, now_ts=_utc(1), reason="stale snapshot", snapshot_age_seconds=900.0
    )
    assert mgr_rec.get_task_info("t-rec") is None
    assert mgr_rec.get_task_from_db("t-rec")["status"] == ProgressState.FAILED
    assert agent_r._send_task_error_response.await_count == 1
    assert agent_r._send_task_error_response.await_args.kwargs.get("custody_token") == 11

    # 3. lease_loss_wind_down._fail_waiting_task
    mgr_wd = _manager(tmp_path, "wind_down_caller")
    info_w = _add_requested_task(mgr_wd, "t-wd", custody_token=13)
    mgr_wd.update_main_task_state("t-wd", ProgressState.WAITING, _utc(0))
    agent_wd = _fake_agent(mgr_wd)
    _inject_single_fault(mgr_wd, monkeypatch, "history", "t-wd")
    monkeypatch.setattr(lease_loss_wind_down, "discard_task_steering_state", AsyncMock())
    state = lease_loss_wind_down.LeaseLossWindDown(
        evidence=SimpleNamespace(
            cause=WIND_DOWN_LEASE_LOST,
            lease_lost_at_utc=datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc),
            launch_id="launch-1",
        ),
        deadline=datetime(2026, 12, 5, 12, 5, 0, tzinfo=timezone.utc),
        exit_on_complete=True,
    )
    await lease_loss_wind_down._fail_waiting_task(agent_wd, state, info_w)
    assert mgr_wd.get_task_info("t-wd") is None
    assert mgr_wd.get_task_from_db("t-wd")["status"] == ProgressState.FAILED
    assert agent_wd._send_task_error_response.await_count == 1
    assert agent_wd._send_task_error_response.await_args.kwargs.get("custody_token") == 13


@pytest.mark.asyncio
async def test_subtask_watchdog_and_task_steering_callers_archive_on_post_write_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """subtask_watchdog_runtime and task_steering_runtime (pre-notified) recover and archive on post-write fault."""
    # 1. subtask_watchdog_runtime._fail_subtask_and_reconcile_parent
    mgr_wd = _manager(tmp_path, "watchdog_caller")
    parent_info = _add_requested_task(mgr_wd, "p-1", custody_token=23)
    mgr_wd.add_subtask(
        "p-1",
        Task(task_id="sub-1", task_type=MessageMetaType.REQUEST, problem_statement="Sub"),
        MessageHeader(from_agent_id="agent-1"),
        MessageMeta(conversation_id="conv-p-1"),
    )
    sub_info = mgr_wd.get_task_info("sub-1")
    assert sub_info is not None
    mgr_wd.update_main_task_state("p-1", ProgressState.WAITING, _utc(0))
    agent_wd = _fake_agent(mgr_wd)
    _inject_single_fault(mgr_wd, monkeypatch, "history", "p-1")
    await subtask_watchdog_runtime._fail_subtask_and_reconcile_parent(
        agent_wd,
        parent_task_id="p-1",
        subtask_info=sub_info,
        error_message="Worker timed out",
        resume_parent=False,
        from_runtime_mailbox=True,
    )
    assert mgr_wd.get_task_info("p-1") is None
    assert mgr_wd.get_task_from_db("p-1")["status"] == ProgressState.FAILED
    assert agent_wd._send_task_error_response.await_count == 1
    assert agent_wd._send_task_error_response.await_args.kwargs.get("custody_token") == 23

    # 2. task_steering_runtime REJECTED worker interruption status (sends error reply first, then fails)
    mgr_st = _manager(tmp_path, "steering_caller")
    _add_requested_task(mgr_st, "t-steer")
    mgr_st.get_next_task_to_process()
    agent_st = _fake_agent(mgr_st)
    agent_st._interrupted_turn_sessions = {
        "t-steer": SimpleNamespace(
            steering_id="st-1",
            msg_header=MessageHeader(from_agent_id="lead-1"),
        )
    }
    _inject_single_fault(mgr_st, monkeypatch, "history", "t-steer")
    monkeypatch.setattr(task_steering_runtime, "discard_task_steering_state", AsyncMock())
    steering = TaskSteering(
        steering_id="st-1",
        target_task_id="t-steer",
        steering_type=TaskSteeringType.STATUS,
        status=TaskSteeringStatus.REJECTED,
        status_reason="Parent no longer waiting",
    )
    await task_steering_runtime.handle_task_steering_message(
        agent_st,
        steering,
        MessageHeader(from_agent_id="lead-1"),
        MessageMeta(conversation_id="conv-t-steer"),
    )
    assert mgr_st.get_task_info("t-steer") is None
    assert mgr_st.get_task_from_db("t-steer")["status"] == ProgressState.FAILED
    assert agent_st._send_task_error_response.await_count == 1
    assert parent_info.task.task_id == "p-1"


@pytest.mark.asyncio
async def test_startup_send_error_keeps_record_and_retries_on_restart_and_spaced_pass(
    tmp_path: Path,
) -> None:
    """When requester reply fails during startup sweep, task stays unarchived and retries on spaced pass."""
    db_path = str(tmp_path / "send_error_retry.db")
    mgr = TaskManager(db_path=db_path)
    mgr.set_owner_identity("agent-1", "Manager", "team", "TeamArchitect")
    _add_requested_task(mgr, "t-send-err", response_requested=True)
    mgr.get_next_task_to_process()
    assert mgr.fail_task(
        "t-send-err", "boom", _utc(0), defer_archive_until_notified=True
    ) is True

    agent = _fake_agent(mgr)
    attempts = {"n": 0}

    async def flaky_send(*_args: Any, **_kwargs: Any) -> None:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("NATS disconnected")

    agent._send_task_error_response = AsyncMock(side_effect=flaky_send)

    # First startup sweep fails to send -> task stays in memory unarchived, turn_finalized=True, requester_notified=False.
    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent, _utc(5), spaced_pass=False, notify_failed_requesters=True, wake=False
    )
    assert attempts["n"] == 1
    assert mgr.get_task_info("t-send-err") is not None
    rec = mgr.execution_state.terminalization_records["t-send-err"]
    assert rec.requester_notified is False
    assert rec.turn_finalized is True
    assert agent._finalize_conversation_turn.await_count == 1

    # Spaced pass after 30s succeeds -> notifies once (no second turn finalization) and archives.
    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent, _utc(MIN_SPACED_RETRY_INTERVAL_SECONDS + 10), spaced_pass=True, notify_failed_requesters=True, wake=False
    )
    assert attempts["n"] == 2
    assert agent._finalize_conversation_turn.await_count == 1
    assert mgr.get_task_info("t-send-err") is None
    assert mgr.get_task_from_db("t-send-err")["status"] == ProgressState.FAILED


@pytest.mark.asyncio
async def test_worker_with_pending_terminalization_holds_work_takeover_sees_it_and_wind_down_finishes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dead worker with a pending terminalization record is seen by orphaned_work_takeover, and wind-down finishes it."""
    db_path = str(tmp_path / "worker_takeover_winddown.db")
    mgr = TaskManager(db_path=db_path)
    mgr.set_owner_identity("worker-1", "Worker", "team", "Researcher")
    _add_requested_task(mgr, "t-pending", response_requested=True)
    mgr.get_next_task_to_process()
    assert mgr.fail_task(
        "t-pending", "boom", _utc(0), defer_archive_until_notified=True
    ) is True

    assert mgr.has_unfinished_local_tasks() is True
    rows = mgr.runtime_state_store.load_task_runtime_by_owner("worker-1")
    unfinished = orphaned_work_takeover._unfinished_tasks(rows[0])
    assert [r.task_id for r in unfinished] == ["t-pending"]

    # Wind-down finishes pending terminalizations before exiting.
    agent = _fake_agent(mgr, agent_id="worker-1")
    agent.named_agent_type = "Researcher"
    agent.is_team_lead = False
    state = lease_loss_wind_down.LeaseLossWindDown(
        evidence=SimpleNamespace(
            cause=WIND_DOWN_LEASE_LOST,
            lease_lost_at_utc=datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc),
            launch_id="launch-1",
        ),
        deadline=datetime(2026, 12, 5, 12, 5, 0, tzinfo=timezone.utc),
        exit_on_complete=True,
    )
    await lease_loss_wind_down._finish_pending_terminalizations_before_exit(agent, state)
    assert agent._send_task_error_response.await_count == 1
    assert mgr.get_task_info("t-pending") is None
    assert mgr.get_task_from_db("t-pending")["status"] == ProgressState.FAILED
    assert mgr.has_unfinished_local_tasks() is False


@pytest.mark.asyncio
async def test_team_change_restart_skips_terminal_tasks_without_second_reply_or_discard_history(
    tmp_path: Path,
) -> None:
    """discard_runtime_state_for_team_change skips already-terminal tasks; startup sweep archives them cleanly."""
    db_path = str(tmp_path / "team_change.db")
    mgr1 = TaskManager(db_path=db_path)
    mgr1.set_owner_identity("agent-1", "Manager", "team-old", "TeamArchitect")
    _add_requested_task(mgr1, "t-already-failed", response_requested=True)
    _add_requested_task(mgr1, "t-active", response_requested=True)
    mgr1.get_next_task_to_process()
    assert mgr1.fail_task(
        "t-already-failed", "original error", _utc(0),
        defer_archive_until_notified=True, requester_notified=True, turn_finalized=True,
    ) is True

    mgr2 = TaskManager(db_path=db_path)
    mgr2.set_owner_identity("agent-1", "Manager", "team-new", "TeamArchitect")
    agent2 = _fake_agent(mgr2)
    agent2.team_id = "team-new"
    await runtime_recovery.recover_runtime_after_restart(agent2)

    # Only t-active gets the team-change discard reply; t-already-failed was already notified.
    assert agent2._send_task_error_response.await_count == 1
    sent_task = agent2._send_task_error_response.await_args.args[0]
    assert sent_task.task_id == "t-active"
    assert mgr2.get_task_info("t-already-failed") is None
    assert mgr2.get_task_info("t-active") is None
    archived_failed = mgr2.get_task_from_db("t-already-failed")
    assert archived_failed is not None
    assert archived_failed["status"] == ProgressState.FAILED
    assert not any(
        "team_id changed" in (e.summary or "")
        for e in archived_failed["main_task"].execution_history
    )


@pytest.mark.asyncio
async def test_startup_recovery_finishes_terminal_children_before_waking_waiting_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup sweep finishes unarchived terminal plan-step child BEFORE checking WAITING root."""
    db_path = str(tmp_path / "startup_waiting_root.db")
    mgr1 = TaskManager(db_path=db_path)
    mgr1.set_owner_identity("agent-1", "Manager", "team", "TeamArchitect")
    _add_requested_task(mgr1, "root-1")
    mgr1.get_next_task_to_process()
    plan = mgr1.activate_plan_execution(
        "root-1",
        steps=[
            {"title": "Step 1", "objective": "First"},
            {"title": "Step 2", "objective": "Second"},
        ],
        final_review=False,
    )
    assert plan is not None
    step1 = plan.plan_steps[0].current_step_task_id
    assert step1 is not None
    mgr1.update_main_task_state("root-1", ProgressState.WAITING, _utc(0))
    mgr1.get_next_task_to_process()
    # Fail archive during complete_task on step1 so step1 stays unarchived on disk while root-1 is WAITING.
    monkeypatch.setattr(
        mgr1.task_archive_repository,
        "save_completed_task",
        lambda **_kw: (_ for _ in ()).throw(RuntimeError("archive offline")),
    )
    with pytest.raises(RuntimeError, match="archive offline"):
        mgr1.complete_task(step1, _utc(2))
    assert mgr1.get_task_info("root-1").state == ProgressState.WAITING
    assert mgr1.get_task_info(step1) is not None

    # Restart: startup recovery finishes step1 (which launched step2) and leaves root-1 WAITING on step2.
    mgr2 = TaskManager(db_path=db_path)
    mgr2.set_owner_identity("agent-1", "Manager", "team", "TeamArchitect")
    agent2 = _fake_agent(mgr2)
    await runtime_recovery.recover_runtime_after_restart(agent2)

    assert mgr2.get_task_info(step1) is None
    assert mgr2.get_task_from_db(step1)["status"] == ProgressState.COMPLETED
    assert mgr2.get_task_info("root-1").state == ProgressState.WAITING
    assert mgr2.has_pending_plan_or_recovery_children("root-1") is True


@pytest.mark.asyncio
async def test_async_retry_does_not_swallow_custody_loss_and_per_task_takeover_reports_custody_lost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RuntimeCustodyLost during fail_task or Pass-2 retry returns custody_lost=True and sends no reply."""
    mgr = _manager(tmp_path, "custody_loss")
    task_info = _add_requested_task(mgr, "t-lost", response_requested=True)
    mgr.get_next_task_to_process()
    agent = _fake_agent(mgr)
    agent._custody_release = CustodyRelease(interrupt_turn=AsyncMock())

    # Simulate custody lost during fail_task (row taken over by another agent).
    def lose_custody(*_args: Any, **_kwargs: Any) -> Any:
        mgr.task_state.tasks.pop("t-lost", None)
        agent._custody_release.released_task_ids.add("t-lost")
        raise RuntimeCustodyLost("taken over", store=CustodyStore.TASK_RUNTIME, lost_task_ids=("t-lost",))

    monkeypatch.setattr(mgr, "fail_task", lose_custody)
    await turn_failure_runtime.fail_task_after_turn_error(
        agent, "t-lost", task_info, RuntimeError("boom")
    )
    assert agent._send_task_error_response.await_count == 0

    # Per-task takeover where task vanished without error -> run_fail_task reports custody_lost=True.
    mgr2 = _manager(tmp_path, "per_task_takeover")
    agent2 = _fake_agent(mgr2)
    outcome = await task_terminalization_runtime.run_fail_task(
        agent2,
        "t-already-gone",
        "boom",
        _utc(0),
        post_write_event="test_post_write",
        custody_moved_event="test_custody_moved",
    )
    assert outcome.terminalized is False
    assert outcome.custody_lost is True


@pytest.mark.asyncio
async def test_failure_reply_in_flight_blocks_concurrent_sweep_from_duplicate_reply(
    tmp_path: Path,
) -> None:
    """While a live caller is inside failure_reply_in_flight, periodic sweeps skip sending a duplicate reply."""
    mgr = _manager(tmp_path, "in_flight_guard")
    _add_requested_task(mgr, "t-inflight", response_requested=True)
    mgr.get_next_task_to_process()
    assert mgr.fail_task(
        "t-inflight", "boom", _utc(0), defer_archive_until_notified=True
    ) is True
    agent = _fake_agent(mgr)

    with task_terminalization_runtime.failure_reply_in_flight(agent, "t-inflight"):
        await task_terminalization_runtime.finish_unarchived_terminal_tasks(
            agent, _utc(60), spaced_pass=True, notify_failed_requesters=True, wake=False
        )
    assert agent._send_task_error_response.await_count == 0
    assert mgr.get_task_info("t-inflight") is not None


@pytest.mark.asyncio
async def test_timed_wait_wind_down_defers_archive_until_reply_then_archives(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fail_timed_wait_outlasting_deadline + _send_wind_down_error_response defers archive until notified."""
    mgr = _manager(tmp_path, "timed_wait_wd")
    task_info = _add_requested_task(mgr, "t-tw", response_requested=True, custody_token=31)
    mgr.update_main_task_state("t-tw", ProgressState.WAITING, _utc(0))
    mgr.task_state.human_interaction_blockers["t-tw"] = {
        "kind": "timed_wait",
        "wait_id": "w-1",
        "resume_at": _utc(3600),
        "requested_at": _utc(0),
    }
    agent = _fake_agent(mgr)
    monkeypatch.setattr(
        timed_wait_runtime.timed_waits_rules,
        "utc_now",
        lambda: datetime(2026, 12, 5, 12, 1, 0, tzinfo=timezone.utc),
    )

    outcome = await timed_wait_runtime.fail_timed_wait_outlasting_deadline(
        agent,
        "t-tw",
        deadline=datetime(2026, 12, 5, 12, 5, 0, tzinfo=timezone.utc),
        message_for_blocker=lambda _b: "Wait outlasts deadline",
        discard_steering=AsyncMock(),
    )
    assert outcome is not None
    # Deferred until wind-down sends the error response.
    assert mgr.get_task_info("t-tw") is not None

    state = lease_loss_wind_down.LeaseLossWindDown(
        evidence=SimpleNamespace(
            cause="lease_expired",
            lease_lost_at_utc=datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc),
            launch_id="launch-tw",
        ),
        deadline=datetime(2026, 12, 5, 12, 5, 0, tzinfo=timezone.utc),
        exit_on_complete=True,
    )
    await lease_loss_wind_down._send_wind_down_error_response(
        agent, state, task_info, outcome.message, custody_token=31
    )
    assert agent._send_task_error_response.await_count == 1
    assert agent._send_task_error_response.await_args.kwargs.get("custody_token") == 31
    assert mgr.get_task_info("t-tw") is None
    assert mgr.get_task_from_db("t-tw")["status"] == ProgressState.FAILED


@pytest.mark.asyncio
async def test_idle_sleep_seconds_caps_to_pending_terminalization_retry_delay(
    tmp_path: Path,
) -> None:
    """scheduled_runtime._idle_sleep_seconds caps idle sleep when a terminalization record awaits retry."""
    mgr = _manager(tmp_path, "idle_sleep_cap")
    _add_requested_task(mgr, "t-cap", response_requested=True)
    mgr.get_next_task_to_process()
    assert mgr.fail_task(
        "t-cap", "boom", datetime.now(timezone.utc).isoformat(), defer_archive_until_notified=True
    ) is True
    agent = _fake_agent(mgr)
    agent.is_team_lead = False

    sleep_secs = await scheduled_runtime._idle_sleep_seconds(agent, can_claim_scheduled_work=False)
    assert sleep_secs <= MIN_SPACED_RETRY_INTERVAL_SECONDS


@pytest.mark.asyncio
async def test_c11_concurrent_sweeps_send_failure_reply_once_and_archive(
    tmp_path: Path,
) -> None:
    """C11: two finish_unarchived_terminal_tasks sweeps racing with a slow send reply once and archive."""
    mgr = _manager(tmp_path, "c11_concurrent_sweeps")
    _add_requested_task(mgr, "t-race", response_requested=True, custody_token=4)
    mgr.get_next_task_to_process()
    assert mgr.fail_task(
        "t-race",
        "boom during drain",
        _utc(0),
        defer_archive_until_notified=True,
    ) is True
    assert mgr.get_task_info("t-race") is not None

    sends: list[tuple[str, int | None]] = []

    async def _slow_send(
        task: Any,
        _header: Any,
        _meta: Any,
        _reason: str,
        *,
        custody_token: int | None = None,
    ) -> None:
        await asyncio.sleep(0.05)
        sends.append((task.task_id, custody_token))

    agent = _fake_agent(mgr)
    agent._send_task_error_response = AsyncMock(side_effect=_slow_send)

    await asyncio.gather(
        task_terminalization_runtime.finish_unarchived_terminal_tasks(
            agent,
            _utc(40),
            spaced_pass=True,
            notify_failed_requesters=True,
        ),
        task_terminalization_runtime.finish_unarchived_terminal_tasks(
            agent,
            _utc(40),
            spaced_pass=False,
            notify_failed_requesters=True,
        ),
    )

    assert sends == [("t-race", 4)]
    assert mgr.get_task_info("t-race") is None
    assert "t-race" not in mgr.execution_state.terminalization_records
    archived = mgr.get_task_from_db("t-race")
    assert archived is not None
    assert archived["status"] == ProgressState.FAILED


@pytest.mark.asyncio
async def test_c11_second_sweep_skips_candidate_already_notified_after_collection(
    tmp_path: Path,
) -> None:
    """C11: if sweep 1 finishes notifying t2 while sweep 2 awaits t1, sweep 2 skips t2 on re-check."""
    mgr = _manager(tmp_path, "c11_post_collection_recheck")
    _add_requested_task(mgr, "t-first", response_requested=True, custody_token=1)
    _add_requested_task(mgr, "t-second", response_requested=True, custody_token=2)
    assert mgr.fail_task("t-first", "err 1", _utc(0), defer_archive_until_notified=True) is True
    assert mgr.fail_task("t-second", "err 2", _utc(0), defer_archive_until_notified=True) is True

    sends: list[str] = []
    t1_started = asyncio.Event()
    allow_t1_finish = asyncio.Event()

    async def _staged_send(
        task: Any,
        _header: Any,
        _meta: Any,
        _reason: str,
        *,
        custody_token: int | None = None,
    ) -> None:
        _ = custody_token
        if task.task_id == "t-first":
            t1_started.set()
            await allow_t1_finish.wait()
        sends.append(task.task_id)

    agent = _fake_agent(mgr)
    agent._send_task_error_response = AsyncMock(side_effect=_staged_send)

    sweep1 = asyncio.create_task(
        task_terminalization_runtime.finish_unarchived_terminal_tasks(
            agent,
            _utc(40),
            spaced_pass=True,
            notify_failed_requesters=True,
        )
    )
    await t1_started.wait()
    # While sweep1 is blocked on t-first (after collecting both t-first and t-second),
    # sweep2 runs: it skips in-flight t-first, sends and archives t-second cleanly.
    await task_terminalization_runtime.finish_unarchived_terminal_tasks(
        agent,
        _utc(40),
        spaced_pass=False,
        notify_failed_requesters=True,
    )
    assert sends == ["t-second"]
    assert mgr.get_task_info("t-second") is None

    # Now sweep1 finishes t-first and moves on to t-second in its already-collected list:
    # it must re-check state and NOT notify t-second a second time.
    allow_t1_finish.set()
    await sweep1

    assert sends == ["t-second", "t-first"]
    assert mgr.get_task_info("t-first") is None
    assert mgr.get_task_info("t-second") is None
    assert mgr.execution_state.terminalization_records == {}

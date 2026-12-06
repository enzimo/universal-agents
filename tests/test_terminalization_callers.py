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
    lease_loss_wind_down,
    runtime_recovery,
    task_terminalization_runtime,
    turn_failure_runtime,
)
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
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

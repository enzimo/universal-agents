"""Fault-injection, partial-run/restart, and bounded-retry tests for TaskManagerTerminalizationMixin."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
from typing import Any

import pytest

from custom_agents.runtime_snapshot_codec import (
    SnapshotSource,
    capture_runtime_snapshot,
    extract_remaining_snapshot,
    merge_adopted_workflow_state,
    restore_snapshot_state,
    shallow_clone_workflow_state,
)
from custom_agents.task_manager import TaskManager
from custom_agents.task_manager_objectives import ObjectiveSaveFailed
from custom_agents.task_manager_terminalization import (
    MAX_SPACED_TERMINALIZATION_ATTEMPTS,
    MIN_FORCE_ARCHIVE_AGE_SECONDS,
    MIN_SPACED_RETRY_INTERVAL_SECONDS,
    run_fail_task_sync,
    saved_as_terminal,
)
from custom_agents.task_state_transitions import entry_written_by_this_task
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import (
    RuntimeSnapshotV3,
    TaskTerminalizationRecord,
    TerminalEffect,
)
from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE
from custom_messages.contracts.task_v1 import (
    BUBBLED_ENTRY_ID_KEY,
    Task,
    TaskHistoryEntry,
)
from custom_messages.enums import (
    ExecutionPlanItemStatus,
    MessageMetaType,
    ObjectiveEventType,
    PlanStatus,
    ProgressState,
    TaskActivityType,
    TaskHistorySource,
    TaskHistoryType,
)
from storage.runtime_custody import CustodyStore, RuntimeCustodyLost


def _utc(offset_seconds: float = 0.0) -> str:
    base = datetime(2026, 12, 5, 10, 0, 0, tzinfo=timezone.utc)
    return (base + timedelta(seconds=offset_seconds)).isoformat()


def _manager(tmp_path: Path, name: str = "engine") -> TaskManager:
    mgr = TaskManager(db_path=str(tmp_path / f"{name}.db"))
    mgr.set_owner_identity("agent-1", "Manager", "team", TEAM_ARCHITECT_AGENT_TYPE)
    return mgr


def _add_root(
    mgr: TaskManager,
    task_id: str,
    *,
    is_response_requested: bool = False,
    owner_person_id: str | None = None,
) -> None:
    assert mgr.add_task(
        Task(
            task_id=task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement=f"Goal {task_id}",
        ),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(
            conversation_id=f"conv-{task_id}",
            is_response_requested=is_response_requested,
        ),
        owner_person_id=owner_person_id,
    )


def _setup_task_with_objective(mgr: TaskManager, task_id: str) -> str:
    _add_root(mgr, task_id)
    objective = mgr.objective_coordinator.create_objective(
        task_id=task_id,
        title=f"Objective for {task_id}",
        desired_outcome="Finish cleanly",
        why="Test terminalization",
    )
    if objective.current_plan_id:
        plan = mgr.plan_coordinator.get_plan(objective.current_plan_id)
        assert plan is not None
        plan.status = PlanStatus.COMPLETED
        mgr.plan_repository.save_plan(plan)
    return objective.objective_id


def _inject_single_fault(
    mgr: TaskManager,
    monkeypatch: pytest.MonkeyPatch,
    fault_site: str,
    task_id: str,
) -> dict[str, int]:
    """Inject a single one-shot exception at ``fault_site`` and return a call counter."""
    hits = {"n": 0}

    if fault_site == "tracking_persist":
        orig = mgr.runtime_snapshot_coordinator._persist_runtime_state

        def fail_once(*args: Any, **kwargs: Any) -> Any:
            hits["n"] += 1
            if hits["n"] == 1:
                raise RuntimeError("transient tracking persist error")
            return orig(*args, **kwargs)

        monkeypatch.setattr(mgr.runtime_snapshot_coordinator, "_persist_runtime_state", fail_once)
        return hits

    if fault_site == "history":
        orig = mgr.append_history_entry

        def fail_once(tid: str, summary: str, *args: Any, **kwargs: Any) -> Any:
            if tid == task_id and summary.startswith(
                ("Task failed:", "Task cancelled:", "Task completed")
            ):
                hits["n"] += 1
                if hits["n"] == 1:
                    raise RuntimeError("transient history error")
            return orig(tid, summary, *args, **kwargs)

        monkeypatch.setattr(mgr, "append_history_entry", fail_once)
        return hits

    if fault_site == "activity":
        orig = mgr._emit_activity

        def fail_once(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("task_id") == task_id and kwargs.get("activity_type") in {
                TaskActivityType.FAILED,
                TaskActivityType.CANCELLED,
                TaskActivityType.COMPLETED,
            }:
                hits["n"] += 1
                if hits["n"] == 1:
                    raise RuntimeError("transient activity error")
            return orig(*args, **kwargs)

        monkeypatch.setattr(mgr, "_emit_activity", fail_once)
        return hits

    if fault_site == "recovery_merge":
        orig = mgr.plan_coordinator.merge_recovery_result_and_resume_original

        def fail_once(*args: Any, **kwargs: Any) -> Any:
            hits["n"] += 1
            if hits["n"] == 1:
                raise RuntimeError("transient recovery merge error")
            return orig(*args, **kwargs)

        monkeypatch.setattr(mgr.plan_coordinator, "merge_recovery_result_and_resume_original", fail_once)
        return hits

    if fault_site == "plan_step_merge":
        orig = mgr.plan_coordinator.merge_plan_step_result_and_continue

        def fail_once(*args: Any, **kwargs: Any) -> Any:
            hits["n"] += 1
            if hits["n"] == 1:
                raise RuntimeError("transient plan step merge error")
            return orig(*args, **kwargs)

        monkeypatch.setattr(mgr.plan_coordinator, "merge_plan_step_result_and_continue", fail_once)
        return hits

    if fault_site == "objective_finish":
        orig = mgr.objective_work_coordinator.finish_for_task

        def fail_once(*args: Any, **kwargs: Any) -> Any:
            hits["n"] += 1
            if hits["n"] == 1:
                raise RuntimeError("transient objective finish error")
            return orig(*args, **kwargs)

        monkeypatch.setattr(mgr.objective_work_coordinator, "finish_for_task", fail_once)
        return hits

    if fault_site == "objective_review":
        orig = mgr.objective_coordinator._commit_change

        def fail_once(objective_id: str, apply_fn: Any, *args: Any, **kwargs: Any) -> Any:
            if getattr(apply_fn, "__name__", "") == "apply_review":
                hits["n"] += 1
                if hits["n"] == 1:
                    raise ObjectiveSaveFailed(objective_id)
            return orig(objective_id, apply_fn, *args, **kwargs)

        monkeypatch.setattr(mgr.objective_coordinator, "_commit_change", fail_once)
        return hits

    if fault_site == "aar_window":
        orig = mgr.after_action_report_coordinator.begin_after_action_report_completion_window

        def fail_once(*args: Any, **kwargs: Any) -> Any:
            hits["n"] += 1
            if hits["n"] == 1:
                raise RuntimeError("transient aar window error")
            return orig(*args, **kwargs)

        monkeypatch.setattr(mgr.after_action_report_coordinator, "begin_after_action_report_completion_window", fail_once)
        return hits

    if fault_site == "archive":
        orig = mgr.task_archive_repository.save_completed_task

        def fail_once(*args: Any, **kwargs: Any) -> Any:
            hits["n"] += 1
            if hits["n"] == 1:
                raise RuntimeError("transient archive error")
            return orig(*args, **kwargs)

        monkeypatch.setattr(mgr.task_archive_repository, "save_completed_task", fail_once)
        return hits

    raise ValueError(f"Unknown fault_site {fault_site!r}")


@pytest.mark.parametrize(
    ("terminal_state", "fault_site"),
    [
        (ProgressState.FAILED, "tracking_persist"),
        (ProgressState.FAILED, "history"),
        (ProgressState.FAILED, "activity"),
        (ProgressState.FAILED, "recovery_merge"),
        (ProgressState.FAILED, "plan_step_merge"),
        (ProgressState.FAILED, "objective_finish"),
        (ProgressState.FAILED, "objective_review"),
        (ProgressState.FAILED, "archive"),
        (ProgressState.CANCELLED, "tracking_persist"),
        (ProgressState.CANCELLED, "history"),
        (ProgressState.CANCELLED, "activity"),
        (ProgressState.CANCELLED, "objective_finish"),
        (ProgressState.CANCELLED, "objective_review"),
        (ProgressState.CANCELLED, "archive"),
        (ProgressState.COMPLETED, "tracking_persist"),
        (ProgressState.COMPLETED, "history"),
        (ProgressState.COMPLETED, "activity"),
        (ProgressState.COMPLETED, "recovery_merge"),
        (ProgressState.COMPLETED, "plan_step_merge"),
        (ProgressState.COMPLETED, "objective_finish"),
        (ProgressState.COMPLETED, "objective_review"),
        (ProgressState.COMPLETED, "aar_window"),
        (ProgressState.COMPLETED, "archive"),
    ],
)
def test_a1_single_fault_at_every_effect_recovers_and_applies_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    terminal_state: ProgressState,
    fault_site: str,
) -> None:
    """A1/C05: any one-shot failure across FAILED/CANCELLED/COMPLETED finishes cleanly on retry with zero duplicates."""
    mgr = _manager(tmp_path, f"a1_{terminal_state.value}_{fault_site}")
    task_id = f"task-{terminal_state.value}-{fault_site}"
    objective_id = _setup_task_with_objective(mgr, task_id)
    ts = _utc()

    emitted_terminal_activities: list[TaskActivityType] = []
    emitted_obj_activities: list[str] = []
    orig_emit = mgr._emit_activity

    def track_emit(*args: Any, **kwargs: Any) -> Any:
        result = orig_emit(*args, **kwargs)
        atype = kwargs.get("activity_type")
        if kwargs.get("task_id") == task_id:
            if atype in {
                TaskActivityType.FAILED,
                TaskActivityType.CANCELLED,
                TaskActivityType.COMPLETED,
            }:
                emitted_terminal_activities.append(atype)
            elif atype == TaskActivityType.OBJECTIVE_UPDATED:
                emitted_obj_activities.append(task_id)
        return result

    monkeypatch.setattr(mgr, "_emit_activity", track_emit)
    orig_obj_ops = mgr.objective_coordinator.operations
    mgr.objective_coordinator.operations = replace(orig_obj_ops, emit_activity=track_emit)

    hits = _inject_single_fault(mgr, monkeypatch, fault_site, task_id)

    with caplog.at_level(logging.ERROR):
        with pytest.raises((RuntimeError, ObjectiveSaveFailed)):
            if terminal_state == ProgressState.FAILED:
                mgr.fail_task(task_id, "boom", ts)
            elif terminal_state == ProgressState.CANCELLED:
                mgr.cancel_task(task_id, "stopped", ts)
            else:
                mgr.complete_task(task_id, ts)

    assert hits["n"] == 1
    assert mgr.get_task_info(task_id) is not None
    assert mgr.get_task_info(task_id).state == terminal_state
    assert task_id in mgr.execution_state.terminalization_records
    if fault_site != "tracking_persist":
        assert f"event=terminal_effect_failed effect={fault_site}" in caplog.text

    # Pass 2 finishes only what failed and archives the task.
    res = mgr.finish_task_terminalization(task_id, timestamp=_utc(5))
    assert res is not None
    assert res.archived is True
    assert res.failed_effects == ()
    assert mgr.get_task_info(task_id) is None
    assert task_id not in mgr.execution_state.terminalization_records

    archived = mgr.get_task_from_db(task_id)
    assert archived is not None
    assert archived["status"] == terminal_state
    archived_task = archived["main_task"]

    # Exactly one terminal history entry written by this task.
    expected_prefix = {
        ProgressState.FAILED: "Task failed: boom",
        ProgressState.CANCELLED: "Task cancelled: stopped",
        ProgressState.COMPLETED: "Task completed successfully.",
    }[terminal_state]
    terminal_history = [
        e
        for e in archived_task.execution_history
        if entry_written_by_this_task(e) and e.summary == expected_prefix
    ]
    assert len(terminal_history) == 1

    # Exactly one terminal activity emitted.
    assert len(emitted_terminal_activities) == 1

    # Exactly one objective review recorded on the stored Objective.
    stored_obj = mgr.objective_coordinator.get_objective(objective_id)
    assert stored_obj is not None
    reviews = [
        e
        for e in stored_obj.event_log
        if e.event_type == ObjectiveEventType.REVIEW_COMPLETED
        and (e.task_id == task_id or (e.details or {}).get("terminal_task_id") == task_id)
    ]
    assert len(reviews) == 1
    if terminal_state in {ProgressState.FAILED, ProgressState.CANCELLED}:
        assert emitted_obj_activities == [task_id]


def test_c09_complete_task_objective_review_save_failed_then_retry_opens_one_aar_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C09: ObjectiveSaveFailed once during complete_task review retries cleanly with 1 review event and 1 AAR window."""
    from custom_agents.task_records import ReportedWorkIdentity
    from custom_messages.contracts.task_v1 import AfterActionReport

    mgr = _manager(tmp_path, "c09_review_aar")
    task_id = "t-complete-obj-aar"
    objective_id = _setup_task_with_objective(mgr, task_id)
    ts = _utc(0)

    recorded = mgr.after_action_report_coordinator.record_after_action_report(
        AfterActionReport(
            report_id="aar-c09-1",
            source_task_id="t-complete-obj-aar-child",
            parent_task_id=task_id,
            source_agent_id="specialist-1",
            source_agent_name="Researcher",
            source_named_agent_type="WebResearchAgent",
            summary="Completed research",
        ),
        identity=ReportedWorkIdentity(person_id=None),
        timestamp=ts,
    )
    assert recorded is not None and recorded.batch is not None
    batch = recorded.batch

    hits = _inject_single_fault(mgr, monkeypatch, "objective_review", task_id)
    with pytest.raises(ObjectiveSaveFailed):
        mgr.complete_task(task_id, ts)

    assert hits["n"] == 1
    # Task stays in memory unarchived until the review succeeds on Pass 2.
    assert mgr.get_task_info(task_id) is not None
    assert mgr.get_task_info(task_id).state == ProgressState.COMPLETED
    assert mgr.get_task_from_db(task_id) is None
    assert task_id in mgr.execution_state.terminalization_records
    assert TerminalEffect.OBJECTIVE_REVIEW not in (
        mgr.execution_state.terminalization_records[task_id].completed_effects
    )

    res = mgr.finish_task_terminalization(task_id, timestamp=_utc(5), spaced_pass=False)
    assert res is not None
    assert res.archived is True
    assert res.failed_effects == ()
    assert len(res.aar_batches) == 1
    assert res.aar_batches[0].batch_id == batch.batch_id
    assert res.aar_batches[0].accept_until is not None
    assert res.aar_batches[0].scheduled_review_at is not None

    assert mgr.get_task_info(task_id) is None
    archived = mgr.get_task_from_db(task_id)
    assert archived is not None
    assert archived["status"] == ProgressState.COMPLETED

    stored_obj = mgr.objective_coordinator.get_objective(objective_id)
    assert stored_obj is not None
    reviews = [
        e
        for e in stored_obj.event_log
        if e.event_type == ObjectiveEventType.REVIEW_COMPLETED
        and (e.task_id == task_id or (e.details or {}).get("terminal_task_id") == task_id)
    ]
    assert len(reviews) == 1

    open_batches = mgr.after_action_report_repository.list_open_batches_for_task(
        task_id, owner_agent_id="agent-1"
    )
    assert len(open_batches) == 1
    assert open_batches[0].batch_id == batch.batch_id
    assert open_batches[0].accept_until == _utc(30)
    assert open_batches[0].scheduled_review_at == _utc(35)


def test_a2_restart_between_effects_never_duplicates_retry_history_or_activity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A2: simulated crash/restart between effects finishes remaining work without duplicating prior effects."""
    db_path = str(tmp_path / "restart.db")
    mgr1 = TaskManager(db_path=db_path)
    mgr1.set_owner_identity("agent-1", "Manager", "team", TEAM_ARCHITECT_AGENT_TYPE)
    _add_root(mgr1, "root-restart")
    plan = mgr1.plan_coordinator.activate_plan_execution(
        "root-restart",
        steps=[{"title": "Step A", "objective": "Run once"}],
        final_review=False,
    )
    assert plan is not None
    step_id = plan.plan_steps[0].current_step_task_id
    assert step_id is not None

    # Inject a bubbled subtask history entry with the same failure summary to prove
    # entry_written_by_this_task prevents a bubbled entry from spoofing history dedup.
    step_info = mgr1.get_task_info(step_id)
    assert step_info is not None
    step_info.task.execution_history.append(
        TaskHistoryEntry(
            entry_id="bubbled-1",
            source=TaskHistorySource.SYSTEM,
            entry_type=TaskHistoryType.ERROR_EVENT,
            summary="Task failed: step crash",
            related_task_id="child-subtask",
            details={BUBBLED_ENTRY_ID_KEY: "child-entry-1"},
        )
    )

    activities: list[str] = []
    orig_emit = mgr1._emit_activity

    def record_emit(*args: Any, **kwargs: Any) -> Any:
        if (
            kwargs.get("task_id") == step_id
            and kwargs.get("activity_type") == TaskActivityType.FAILED
        ):
            activities.append("mgr1")
        return orig_emit(*args, **kwargs)

    monkeypatch.setattr(mgr1, "_emit_activity", record_emit)
    monkeypatch.setattr(
        mgr1.task_archive_repository,
        "save_completed_task",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("crash before archive")),
    )
    with pytest.raises(RuntimeError, match="crash before archive"):
        mgr1.fail_task(step_id, "step crash", _utc())
    assert len(activities) == 1
    assert (
        TerminalEffect.ACTIVITY
        in mgr1.execution_state.terminalization_records[step_id].completed_effects
    )
    assert (
        TerminalEffect.PLAN_STEP_MERGE
        in mgr1.execution_state.terminalization_records[step_id].completed_effects
    )

    # Process restarts into mgr2 on the same SQLite DB.
    mgr2 = TaskManager(db_path=db_path)
    mgr2.set_owner_identity("agent-1", "Manager", "team", TEAM_ARCHITECT_AGENT_TYPE)
    assert mgr2.runtime_snapshot_coordinator.restore_runtime_state() is not None

    orig_emit2 = mgr2._emit_activity

    def record_emit2(*args: Any, **kwargs: Any) -> Any:
        if (
            kwargs.get("task_id") == step_id
            and kwargs.get("activity_type") == TaskActivityType.FAILED
        ):
            activities.append("mgr2")
        return orig_emit2(*args, **kwargs)

    monkeypatch.setattr(mgr2, "_emit_activity", record_emit2)
    results = mgr2.finish_pending_terminalizations(now_ts=_utc(5), spaced_pass=False)
    assert len(results) == 1
    assert results[0].task_id == step_id
    assert results[0].archived is True
    assert mgr2.get_task_info(step_id) is None
    assert activities == ["mgr1"]

    retry_links = [
        tid
        for tid, lnk in mgr2.plan_state.plan_step_task_links.items()
        if lnk.plan_id == plan.plan_id and tid != step_id
    ]
    assert len(retry_links) == 1

    archived = mgr2.get_task_from_db(step_id)
    assert archived is not None
    own_failed_history = [
        e
        for e in archived["main_task"].execution_history
        if entry_written_by_this_task(e)
        and e.entry_type == TaskHistoryType.ERROR_EVENT
        and e.summary == "Task failed: step crash"
    ]
    assert len(own_failed_history) == 1


def test_finish_pending_terminalizations_ignores_terminal_delegated_subtasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restart and scheduler sweeps touch only tasks with a TaskTerminalizationRecord, never delegated subtasks."""
    db_path = str(tmp_path / "delegated_subtasks.db")
    mgr1 = TaskManager(db_path=db_path)
    mgr1.set_owner_identity("agent-1", "Manager", "team", TEAM_ARCHITECT_AGENT_TYPE)
    _add_root(mgr1, "parent-live")
    assert mgr1.add_subtask(
        "parent-live",
        Task(
            task_id="sub-done",
            parent_task_id="parent-live",
            task_type=MessageMetaType.REQUEST,
            problem_statement="d",
        ),
        MessageHeader(from_agent_id="agent-1"),
        MessageMeta(conversation_id="conv-sub-done"),
    )
    assert mgr1.add_subtask(
        "parent-live",
        Task(
            task_id="sub-fail",
            parent_task_id="parent-live",
            task_type=MessageMetaType.REQUEST,
            problem_statement="f",
        ),
        MessageHeader(from_agent_id="agent-1"),
        MessageMeta(conversation_id="conv-sub-fail"),
    )
    ts = _utc()
    mgr1.update_main_task_state("sub-done", ProgressState.COMPLETED, ts)
    mgr1.update_main_task_state("sub-fail", ProgressState.FAILED, ts)

    _add_root(mgr1, "main-unarchived")
    monkeypatch.setattr(
        mgr1.task_archive_repository,
        "save_completed_task",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("archive down")),
    )
    with pytest.raises(RuntimeError, match="archive down"):
        mgr1.fail_task("main-unarchived", "main boom", ts)

    mgr2 = TaskManager(db_path=db_path)
    mgr2.set_owner_identity("agent-1", "Manager", "team", TEAM_ARCHITECT_AGENT_TYPE)
    assert mgr2.runtime_snapshot_coordinator.restore_runtime_state() is not None
    assert set(mgr2.execution_state.terminalization_records) == {"main-unarchived"}

    res = mgr2.finish_pending_terminalizations(now_ts=_utc(60), spaced_pass=False)
    assert [r.task_id for r in res] == ["main-unarchived"]
    assert res[0].archived is True
    assert mgr2.finish_pending_terminalizations(now_ts=_utc(120), spaced_pass=True) == []

    assert mgr2.get_task_info("parent-live") is not None
    assert mgr2.get_task_info("sub-done") is not None
    assert mgr2.get_task_info("sub-done").state == ProgressState.COMPLETED
    assert mgr2.get_task_info("sub-fail") is not None
    assert mgr2.get_task_info("sub-fail").state == ProgressState.FAILED
    assert mgr2.get_task_from_db("sub-done") is None
    assert mgr2.get_task_from_db("sub-fail") is None


def test_spaced_retries_fail_twice_then_succeed_without_forced_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Immediate Pass 1/2 do not increment failed_attempts; spaced retries succeed once transient outage clears."""
    mgr = _manager(tmp_path, "spaced_recover")
    _add_root(mgr, "t-transient")
    calls = {"n": 0}
    orig_finish = mgr.objective_work_coordinator.finish_for_task

    def fail_four_times(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] <= 4:
            raise RuntimeError("transient db outage")
        return orig_finish(*args, **kwargs)

    monkeypatch.setattr(mgr.objective_work_coordinator, "finish_for_task", fail_four_times)

    with pytest.raises(RuntimeError, match="transient db outage"):
        mgr.fail_task("t-transient", "boom", _utc(0))
    rec = mgr.execution_state.terminalization_records["t-transient"]
    assert rec.failed_attempts == 0

    r2 = mgr.finish_task_terminalization("t-transient", timestamp=_utc(2), spaced_pass=False)
    assert r2 is not None and r2.archived is False
    assert rec.failed_attempts == 0

    assert mgr.finish_pending_terminalizations(now_ts=_utc(10), spaced_pass=True) == []
    assert calls["n"] == 2

    res_s1 = mgr.finish_pending_terminalizations(now_ts=_utc(30), spaced_pass=True)
    assert len(res_s1) == 1 and res_s1[0].archived is False
    assert rec.failed_attempts == 1

    res_s2 = mgr.finish_pending_terminalizations(now_ts=_utc(60), spaced_pass=True)
    assert len(res_s2) == 1 and res_s2[0].archived is False
    assert rec.failed_attempts == 2

    with caplog.at_level(logging.WARNING):
        res_s3 = mgr.finish_pending_terminalizations(now_ts=_utc(90), spaced_pass=True)
    assert len(res_s3) == 1 and res_s3[0].archived is True
    assert mgr.get_task_info("t-transient") is None
    assert mgr.get_task_from_db("t-transient")["status"] == ProgressState.FAILED
    assert "event=terminal_archive_forced_after_effect_failures" not in caplog.text


def test_forced_archive_after_bound_unsticks_waiting_parents_and_respects_user_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Persistent non-archive failure forces archive after 5 spaced passes & 5 min, unsticking waiting parents."""
    mgr = _manager(tmp_path, "forced_parents")

    _add_root(mgr, "root-plan")
    plan = mgr.plan_coordinator.activate_plan_execution(
        "root-plan",
        steps=[{"title": "Broken merge step", "objective": "Fail merge"}],
        final_review=False,
    )
    assert plan is not None
    step_id = plan.plan_steps[0].current_step_task_id
    assert step_id is not None
    mgr.update_main_task_state("root-plan", ProgressState.WAITING, _utc(0))

    _add_root(mgr, "orig-recov")
    mgr.set_task_plan("orig-recov", "Original plan")
    mgr.update_main_task_state("orig-recov", ProgressState.WAITING, _utc(0))
    ri = mgr.plan_coordinator.start_isolated_recovery_task(
        "orig-recov",
        failure_type="context_pressure",
        failure_summary="full",
        recovery_brief="recover",
        header=MessageHeader(from_agent_id="gateway"),
        meta=MessageMeta(conversation_id="rc"),
    )
    assert ri is not None
    recov_id = ri.task.task_id

    _add_root(mgr, "orig-user-query")
    mgr.set_task_plan("orig-user-query", "User query plan")
    mgr.update_main_task_state("orig-user-query", ProgressState.WAITING, _utc(0))
    ri_q = mgr.plan_coordinator.start_isolated_recovery_task(
        "orig-user-query",
        failure_type="context_pressure",
        failure_summary="full",
        recovery_brief="recover",
        header=MessageHeader(from_agent_id="gateway"),
        meta=MessageMeta(conversation_id="rc-q"),
    )
    assert ri_q is not None
    recov_q_id = ri_q.task.task_id
    monkeypatch.setattr(
        mgr,
        "is_waiting_on_task_query",
        lambda tid: tid == "orig-user-query",
    )

    monkeypatch.setattr(
        mgr.plan_coordinator,
        "merge_plan_step_result_and_continue",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("plan db permanently broken")),
    )
    monkeypatch.setattr(
        mgr.plan_coordinator,
        "merge_recovery_result_and_resume_original",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("recovery db permanently broken")),
    )

    for tid in (step_id, recov_id, recov_q_id):
        with pytest.raises(RuntimeError):
            mgr.fail_task(tid, "child failed", _utc(0))

    for i in range(1, MAX_SPACED_TERMINALIZATION_ATTEMPTS + 1):
        offset = i * MIN_SPACED_RETRY_INTERVAL_SECONDS
        res = mgr.finish_pending_terminalizations(now_ts=_utc(offset), spaced_pass=True)
        assert len(res) == 3
        assert all(not r.archived for r in res)

    with caplog.at_level(logging.WARNING):
        res_final = mgr.finish_pending_terminalizations(
            now_ts=_utc(MIN_FORCE_ARCHIVE_AGE_SECONDS), spaced_pass=True
        )
    assert len(res_final) == 3
    assert all(r.archived for r in res_final)
    assert all(mgr.get_task_info(tid) is None for tid in (step_id, recov_id, recov_q_id))
    assert all(
        mgr.get_task_from_db(tid)["status"] == ProgressState.FAILED
        for tid in (step_id, recov_id, recov_q_id)
    )
    assert "event=terminal_archive_forced_after_effect_failures" in caplog.text
    assert "event=forced_archive_resumed_waiting_parent" in caplog.text

    assert mgr.get_task_info("root-plan").state == ProgressState.PARTIAL
    assert "root-plan" in mgr.task_state.task_queue
    assert mgr.get_task_info("orig-recov").state == ProgressState.PARTIAL
    assert "orig-recov" in mgr.task_state.task_queue
    assert mgr.get_task_info("orig-user-query").state == ProgressState.WAITING
    assert "orig-user-query" not in mgr.task_state.task_queue


def test_aar_completion_window_returned_on_retry_and_scheduled_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When history fails once in complete_task, Pass 2 still returns the unscheduled AAR batch once."""
    from custom_agents.task_records import ReportedWorkIdentity
    from custom_messages.contracts.task_v1 import AfterActionReport

    mgr = _manager(tmp_path, "aar_retry")
    _add_root(mgr, "t-aar")
    ts = _utc(0)
    recorded = mgr.after_action_report_coordinator.record_after_action_report(
        AfterActionReport(
            report_id="aar-1",
            source_task_id="t-aar-child",
            parent_task_id="t-aar",
            source_agent_id="specialist-1",
            source_agent_name="Researcher",
            source_named_agent_type="WebResearchAgent",
            summary="Good run",
        ),
        identity=ReportedWorkIdentity(person_id=None),
        timestamp=ts,
    )
    assert recorded is not None and recorded.batch is not None
    batch = recorded.batch

    _inject_single_fault(mgr, monkeypatch, "history", "t-aar")
    with pytest.raises(RuntimeError, match="transient history error"):
        mgr.complete_task("t-aar", ts)
    assert mgr.get_task_info("t-aar") is not None

    res = mgr.finish_task_terminalization("t-aar", timestamp=_utc(5))
    assert res is not None
    assert res.archived is True
    assert len(res.aar_batches) == 1
    assert res.aar_batches[0].batch_id == batch.batch_id

    mgr.after_action_report_coordinator.mark_after_action_report_batch_scheduled(
        batch.batch_id,
        scheduled_message_id="sched-msg-1",
        scheduled_review_task_id="review-task-1",
        timestamp=_utc(6),
    )
    assert mgr.after_action_report_coordinator.begin_after_action_report_completion_window("t-aar", timestamp=_utc(7)) == []


def test_mark_terminal_requester_notified_and_turn_finalized_persist_until_archived(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """requester_notified and turn_finalized are no-ops once archived and persist across restart while unarchived."""
    db_path = str(tmp_path / "flags_persist.db")
    mgr1 = TaskManager(db_path=db_path)
    mgr1.set_owner_identity("agent-1", "Manager", "team", TEAM_ARCHITECT_AGENT_TYPE)
    _add_root(mgr1, "t-ok")
    _add_root(mgr1, "t-unarchived", is_response_requested=True)
    ts = _utc(0)

    assert mgr1.fail_task("t-ok", "done", ts) is True
    mgr1.mark_terminal_requester_notified("t-ok")
    mgr1.mark_terminal_turn_finalized("t-ok")
    assert "t-ok" not in mgr1.execution_state.terminalization_records

    # defer_archive_until_notified holds archive until requester_notified is recorded.
    assert mgr1.fail_task("t-unarchived", "still here", ts, defer_archive_until_notified=True) is True
    assert mgr1.get_task_info("t-unarchived") is not None
    assert mgr1.execution_state.terminalization_records["t-unarchived"].requester_notified is False
    assert mgr1.execution_state.terminalization_records["t-unarchived"].turn_finalized is False

    mgr1.mark_terminal_turn_finalized("t-unarchived")
    mgr1.mark_terminal_requester_notified("t-unarchived")

    mgr2 = TaskManager(db_path=db_path)
    mgr2.set_owner_identity("agent-1", "Manager", "team", TEAM_ARCHITECT_AGENT_TYPE)
    assert mgr2.runtime_snapshot_coordinator.restore_runtime_state() is not None
    rec2 = mgr2.execution_state.terminalization_records["t-unarchived"]
    assert rec2.turn_finalized is True
    assert rec2.requester_notified is True

    res = mgr2.finish_pending_terminalizations(
        now_ts=_utc(10), spaced_pass=False, defer_archive_until_notified=True
    )
    assert len(res) == 1 and res[0].archived is True
    assert mgr2.get_task_info("t-unarchived") is None


def test_c06_rolled_back_and_refused_transitions_leave_no_record_and_sweep_drops_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C06: rolled-back or refused transitions pop the record immediately; sweep drops mismatched records."""
    mgr = _manager(tmp_path, "c06_rollback")
    _add_root(mgr, "t-rollback")
    _add_root(mgr, "t-refused")
    _add_root(mgr, "t-running")
    ts = _utc(0)

    # 1. Fail append_history_entry inside _save_task_state_change (before FAILED commits).
    orig_append = mgr.append_history_entry
    raised = {"done": False}

    def fail_state_change_once(tid: str, summary: str, *args: Any, **kwargs: Any) -> Any:
        if tid == "t-rollback" and not raised["done"]:
            raised["done"] = True
            raise RuntimeError("history write failed before FAILED committed")
        return orig_append(tid, summary, *args, **kwargs)

    monkeypatch.setattr(mgr, "append_history_entry", fail_state_change_once)
    with pytest.raises(RuntimeError, match="history write failed before FAILED committed"):
        mgr.fail_task("t-rollback", "should rollback", ts)

    assert mgr.get_task_info("t-rollback").state == ProgressState.ACCEPTED
    assert "t-rollback" not in mgr.execution_state.terminalization_records
    saved_rows = mgr.runtime_state_store.load_task_runtime_by_owner("agent-1")
    saved = RuntimeSnapshotV3.model_validate_json(saved_rows[0].runtime_state_json)
    assert "t-rollback" not in saved.terminalization_records

    # 2. Refused transition (can_transition_task_state returns False) leaves no record in memory or store.
    orig_can = mgr.can_transition_task_state
    monkeypatch.setattr(
        mgr,
        "can_transition_task_state",
        lambda tid, state: False if tid == "t-refused" else orig_can(tid, state),
    )
    assert mgr.fail_task("t-refused", "refused", ts) is False
    assert mgr.get_task_info("t-refused").state == ProgressState.ACCEPTED
    assert "t-refused" not in mgr.execution_state.terminalization_records

    # 3. Sweep-side guard: a mismatched record for an IN_PROGRESS task is dropped and logged without touching the task.
    mgr.update_main_task_state("t-running", ProgressState.IN_PROGRESS, ts)
    mgr.execution_state.terminalization_records["t-running"] = TaskTerminalizationRecord(
        task_id="t-running",
        terminal_state=ProgressState.FAILED,
        reason="stale",
        timestamp=ts,
    )
    with caplog.at_level(logging.WARNING):
        res = mgr.finish_pending_terminalizations(now_ts=_utc(5), spaced_pass=False)
    assert res == []
    assert "t-running" not in mgr.execution_state.terminalization_records
    assert mgr.get_task_info("t-running").state == ProgressState.IN_PROGRESS
    assert "event=terminalization_record_state_mismatch" in caplog.text


def test_c07_archive_effect_skips_duplicate_row_after_takeover_under_new_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C07 + C10: takeover skips duplicate archive insert by lineage archive_id and saved_as_terminal stays True."""
    db_path = str(tmp_path / "c07_takeover_archive.db")
    mgr1 = TaskManager(db_path=db_path)
    mgr1.set_owner_identity("agent-1", "Manager 1", "team-c07", TEAM_ARCHITECT_AGENT_TYPE)
    _add_root(mgr1, "t-dup-archive")

    class _CrashAfterArchiveInsert(BaseException):
        pass

    monkeypatch.setattr(
        mgr1,
        "remove_task",
        lambda _tid: (_ for _ in ()).throw(_CrashAfterArchiveInsert("crashed before remove_task")),
    )
    with pytest.raises(_CrashAfterArchiveInsert):
        mgr1.fail_task("t-dup-archive", "boom", _utc(0))

    # Archive row already exists under agent-1, while snapshot still holds the unremoved task and record.
    assert (
        mgr1.task_archive_repository.get_archived_task_by_archive_id("agent-1::t-dup-archive")
        is not None
    )
    rows_before = mgr1.task_archive_repository.list_archived_tasks(
        limit=10, status=None, owner_agent_id=None, include_all_agents=True
    )
    assert len(rows_before) == 1
    assert rows_before[0].owner_agent_id == "agent-1"

    # Simulate another agent (agent-2 in the same team) adopting agent-1's snapshot and running the sweep.
    mgr2 = TaskManager(db_path=db_path)
    mgr2.set_owner_identity("agent-2", "Manager 2", "team-c07", TEAM_ARCHITECT_AGENT_TYPE)
    saved_rows = mgr1.runtime_state_store.load_task_runtime_by_owner("agent-1")
    snap = RuntimeSnapshotV3.model_validate_json(saved_rows[0].runtime_state_json)
    assert snap.terminalization_records["t-dup-archive"].archive_id == "agent-1::t-dup-archive"
    adopted = restore_snapshot_state(
        [SnapshotSource(snapshot=snap, owner_agent_id="agent-1", updated_at=_utc(0))],
        cancelled=set(),
        plans_enabled=True,
        objectives_enabled=True,
        logger=logging.getLogger("test.c07"),
    )
    merge_adopted_workflow_state(
        mgr2.runtime_snapshot_coordinator.state,
        adopted,
        plans_enabled=True,
        objectives_enabled=True,
    )

    with caplog.at_level(logging.INFO):
        results = mgr2.finish_pending_terminalizations(now_ts=_utc(10), spaced_pass=False)
    assert len(results) == 1 and results[0].archived is True
    assert mgr2.get_task_info("t-dup-archive") is None
    assert "t-dup-archive" not in mgr2.execution_state.terminalization_records
    assert "event=task_archive_already_present" in caplog.text

    rows_after = mgr2.task_archive_repository.list_archived_tasks(
        limit=10, status=None, owner_agent_id=None, include_all_agents=True
    )
    assert len(rows_after) == 1
    assert rows_after[0].owner_agent_id == "agent-1"
    # Adopter that skipped duplicate insert still sees the task as saved terminal via its lineage row.
    assert saved_as_terminal(mgr2, "t-dup-archive", ProgressState.FAILED) is True
    assert saved_as_terminal(mgr2, "t-dup-archive", ProgressState.COMPLETED) is False


def test_c10_lead_and_worker_both_archive_their_own_copy_of_delegated_task(
    tmp_path: Path,
) -> None:
    """C10: lead archiving its copy of delegated task S must not suppress worker's own archive row."""
    db_path = str(tmp_path / "c10_cross_agent_archive.db")
    lead = TaskManager(db_path=db_path)
    lead.set_owner_identity("lead-1", "Team Lead", "team-c10", TEAM_ARCHITECT_AGENT_TYPE)
    worker = TaskManager(db_path=db_path)
    worker.set_owner_identity("worker-1", "Worker", "team-c10", "Researcher")

    _add_root(lead, "S")
    _add_root(worker, "S")

    assert lead.cancel_task("S", "Stopped by user", _utc(0), review_objective=False) is True
    assert worker.cancel_task("S", "Stopped by user", _utc(1), review_objective=False) is True

    rows = lead.task_archive_repository.list_archived_tasks(
        limit=10, status=None, owner_agent_id=None, include_all_agents=True
    )
    assert {(r.owner_agent_id, r.task_id) for r in rows} == {("lead-1", "S"), ("worker-1", "S")}
    assert lead.get_task_from_db("S") is not None
    assert worker.get_task_from_db("S") is not None
    assert saved_as_terminal(lead, "S", ProgressState.CANCELLED) is True
    assert saved_as_terminal(worker, "S", ProgressState.CANCELLED) is True


def test_c10_takeover_before_archive_persists_new_archive_id_for_subsequent_takeover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C10: if agent-1 crashes before archive and agent-2 crashes after archive, agent-3 skips duplicate insert."""
    db_path = str(tmp_path / "c10_three_hop.db")
    mgr1 = TaskManager(db_path=db_path)
    mgr1.set_owner_identity("agent-1", "Manager 1", "team-c10", TEAM_ARCHITECT_AGENT_TYPE)
    _add_root(mgr1, "t-3hop")

    # agent-1 crashes during archive insert (no row written yet).
    monkeypatch.setattr(
        mgr1.task_archive_repository,
        "save_completed_task",
        lambda **_kw: (_ for _ in ()).throw(RuntimeError("archive offline")),
    )
    with pytest.raises(RuntimeError, match="archive offline"):
        mgr1.fail_task("t-3hop", "boom", _utc(0))

    # agent-2 adopts from agent-1, updates record.archive_id to agent-2::t-3hop, inserts row,
    # then crashes before remove_task.
    mgr2 = TaskManager(db_path=db_path)
    mgr2.set_owner_identity("agent-2", "Manager 2", "team-c10", TEAM_ARCHITECT_AGENT_TYPE)
    snap1 = RuntimeSnapshotV3.model_validate_json(
        mgr1.runtime_state_store.load_task_runtime_by_owner("agent-1")[0].runtime_state_json
    )
    adopted1 = restore_snapshot_state(
        [SnapshotSource(snapshot=snap1, owner_agent_id="agent-1", updated_at=_utc(0))],
        cancelled=set(),
        plans_enabled=True,
        objectives_enabled=True,
        logger=logging.getLogger("test.c10.hop1"),
    )
    merge_adopted_workflow_state(
        mgr2.runtime_snapshot_coordinator.state, adopted1, plans_enabled=True, objectives_enabled=True
    )

    class _CrashAfterSecondInsert(BaseException):
        pass

    monkeypatch.setattr(
        mgr2,
        "remove_task",
        lambda _tid: (_ for _ in ()).throw(_CrashAfterSecondInsert("crash before remove")),
    )
    with pytest.raises(_CrashAfterSecondInsert):
        mgr2.finish_pending_terminalizations(now_ts=_utc(5), spaced_pass=False)

    # agent-3 adopts from agent-2 and sees agent-2::t-3hop already archived -> skips insert.
    mgr3 = TaskManager(db_path=db_path)
    mgr3.set_owner_identity("agent-3", "Manager 3", "team-c10", TEAM_ARCHITECT_AGENT_TYPE)
    snap2 = RuntimeSnapshotV3.model_validate_json(
        mgr2.runtime_state_store.load_task_runtime_by_owner("agent-2")[0].runtime_state_json
    )
    assert snap2.terminalization_records["t-3hop"].archive_id == "agent-2::t-3hop"
    adopted2 = restore_snapshot_state(
        [SnapshotSource(snapshot=snap2, owner_agent_id="agent-2", updated_at=_utc(5))],
        cancelled=set(),
        plans_enabled=True,
        objectives_enabled=True,
        logger=logging.getLogger("test.c10.hop2"),
    )
    merge_adopted_workflow_state(
        mgr3.runtime_snapshot_coordinator.state, adopted2, plans_enabled=True, objectives_enabled=True
    )
    results = mgr3.finish_pending_terminalizations(now_ts=_utc(10), spaced_pass=False)
    assert len(results) == 1 and results[0].archived is True
    rows = mgr3.task_archive_repository.list_archived_tasks(
        limit=10, status=None, owner_agent_id=None, include_all_agents=True
    )
    assert len(rows) == 1
    assert rows[0].owner_agent_id == "agent-2"
    assert saved_as_terminal(mgr3, "t-3hop", ProgressState.FAILED) is True


def test_c05_partial_adoption_preserves_pending_terminalization_record_and_archives_on_next_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C05: extract_remaining_snapshot and shallow_clone_workflow_state carry pending records through partial adoption."""
    db_path = str(tmp_path / "c05_partial_adoption.db")
    mgr1 = TaskManager(db_path=db_path)
    mgr1.set_owner_identity("agent-1", "Manager 1", "team", TEAM_ARCHITECT_AGENT_TYPE)
    _add_root(mgr1, "t-adopted-live")
    _add_root(mgr1, "t-pending-fail")

    monkeypatch.setattr(
        mgr1.task_archive_repository,
        "save_completed_task",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("archive down")),
    )
    with pytest.raises(RuntimeError, match="archive down"):
        mgr1.fail_task("t-pending-fail", "boom", _utc(0))

    cloned = shallow_clone_workflow_state(mgr1.runtime_snapshot_coordinator.state)
    assert "t-pending-fail" in cloned.execution_state.terminalization_records
    assert cloned.execution_state.terminalization_records is not (
        mgr1.runtime_snapshot_coordinator.state.execution_state.terminalization_records
    )

    snapshot = capture_runtime_snapshot(
        mgr1.runtime_snapshot_coordinator.state,
        plans_enabled=True,
        objectives_enabled=True,
    )
    remaining = extract_remaining_snapshot(
        snapshot,
        removed_task_ids={"t-adopted-live"},
        plans_enabled=True,
        objectives_enabled=True,
    )
    assert remaining is not None
    assert [t.task_id for t in remaining.tasks] == ["t-pending-fail"]
    assert set(remaining.terminalization_records) == {"t-pending-fail"}

    # Restore remaining snapshot into a fresh manager and run the sweep -> archives cleanly.
    mgr2 = TaskManager(db_path=db_path)
    mgr2.set_owner_identity("agent-2", "Manager 2", "team", TEAM_ARCHITECT_AGENT_TYPE)
    restored = restore_snapshot_state(
        [SnapshotSource(snapshot=remaining, owner_agent_id="agent-1", updated_at=_utc(0))],
        cancelled=set(),
        plans_enabled=True,
        objectives_enabled=True,
        logger=logging.getLogger("test.c05"),
    )
    merge_adopted_workflow_state(
        mgr2.runtime_snapshot_coordinator.state,
        restored,
        plans_enabled=True,
        objectives_enabled=True,
    )

    results = mgr2.finish_pending_terminalizations(now_ts=_utc(10), spaced_pass=False)
    assert len(results) == 1
    assert results[0].task_id == "t-pending-fail"
    assert results[0].archived is True
    assert mgr2.get_task_info("t-pending-fail") is None
    assert mgr2.get_task_from_db("t-pending-fail")["status"] == ProgressState.FAILED


def test_forced_archive_clears_plan_step_so_woken_root_stays_unstuck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Forced archive of a plan step marks the step blocked, clears active execution, and keeps root unstuck."""
    from custom_agents.task_manager_plans import plan_execution_active

    mgr = _manager(tmp_path, "force_plan_clear")
    _add_root(mgr, "root")
    plan = mgr.plan_coordinator.activate_plan_execution(
        "root",
        steps=[{"title": "S", "objective": "o"}],
        final_review=False,
    )
    assert plan is not None
    step = plan.plan_steps[0].current_step_task_id
    assert step is not None
    mgr.update_main_task_state("root", ProgressState.WAITING, _utc(0))

    monkeypatch.setattr(
        mgr.plan_coordinator,
        "merge_plan_step_result_and_continue",
        lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("deterministic bug in merge")),
    )
    with pytest.raises(ValueError, match="deterministic bug in merge"):
        mgr.fail_task(step, "child failed", _utc(0))

    for i in range(1, MAX_SPACED_TERMINALIZATION_ATTEMPTS + 1):
        mgr.finish_pending_terminalizations(
            now_ts=_utc(i * MIN_SPACED_RETRY_INTERVAL_SECONDS), spaced_pass=True
        )
    res = mgr.finish_pending_terminalizations(
        now_ts=_utc(MIN_FORCE_ARCHIVE_AGE_SECONDS), spaced_pass=True
    )
    assert [r.archived for r in res] == [True]
    assert mgr.get_task_info(step) is None
    assert mgr.get_task_info("root").state == ProgressState.PARTIAL
    assert "root" in mgr.task_state.task_queue

    stored_plan = mgr.plan_coordinator.get_plan(plan.plan_id)
    assert stored_plan is not None
    assert stored_plan.plan_steps[0].status == ExecutionPlanItemStatus.BLOCKED
    assert stored_plan.plan_steps[0].failure_type == "forced_archive_after_merge_failures"
    assert stored_plan.plan_steps[0].current_step_task_id is None
    assert stored_plan.active_execution_task_id is None
    assert mgr.plan_coordinator.is_plan_execution_root_active("root") is False

    mgr.update_main_task_state("root", ProgressState.IN_PROGRESS, _utc(400))
    projected = mgr.runtime_operations_coordinator.project_task_state_after_batch(
        "root", batch_id=None, reason="turn ended", timestamp=_utc(410)
    )
    assert projected != ProgressState.WAITING

    stored_plan.plan_steps[0].status = ExecutionPlanItemStatus.IN_PROGRESS
    stored_plan.plan_steps[0].current_step_task_id = step
    stored_plan.active_execution_task_id = "root"
    assert plan_execution_active(stored_plan, "root", active_task_ids={"root"}) is False


def test_forced_archive_does_not_unstick_parent_with_blocker_subtask_or_prior_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Forced archive leaves parents untouched when they wait on a human blocker, a pending subtask, or were already resumed."""
    from custom_agents.task_human_interaction_blockers import record_human_interaction_blocker

    mgr = _manager(tmp_path, "parent_guards")

    _add_root(mgr, "root-blocker")
    plan_b = mgr.plan_coordinator.activate_plan_execution(
        "root-blocker", steps=[{"title": "B", "objective": "b"}], final_review=False
    )
    assert plan_b is not None
    step_b = plan_b.plan_steps[0].current_step_task_id
    assert step_b is not None
    mgr.update_main_task_state("root-blocker", ProgressState.WAITING, _utc(0))
    record_human_interaction_blocker(
        mgr, "root-blocker", {"kind": "timed_wait", "wait_id": "w1", "resume_at": _utc(3600)}
    )

    _add_root(mgr, "root-subtask")
    plan_s = mgr.plan_coordinator.activate_plan_execution(
        "root-subtask", steps=[{"title": "S", "objective": "s"}], final_review=False
    )
    assert plan_s is not None
    step_s = plan_s.plan_steps[0].current_step_task_id
    assert step_s is not None
    mgr.add_subtask(
        "root-subtask",
        Task(
            task_id="sub-live",
            parent_task_id="root-subtask",
            task_type=MessageMetaType.REQUEST,
            problem_statement="sub",
        ),
        MessageHeader(from_agent_id="agent-1"),
        MessageMeta(is_response_requested=True),
    )
    mgr.update_main_task_state("root-subtask", ProgressState.WAITING, _utc(0))

    _add_root(mgr, "root-resumed")
    plan_r = mgr.plan_coordinator.activate_plan_execution(
        "root-resumed", steps=[{"title": "R", "objective": "r"}], final_review=False
    )
    assert plan_r is not None
    step_r = plan_r.plan_steps[0].current_step_task_id
    assert step_r is not None
    mgr.update_main_task_state("root-resumed", ProgressState.WAITING, _utc(0))
    mgr.append_history_entry(
        "root-resumed",
        "Already resumed earlier.",
        details={"event": "forced_archive_resumed_waiting_parent", "child_task_id": step_r},
        timestamp=_utc(1),
    )

    monkeypatch.setattr(
        mgr.plan_coordinator,
        "merge_plan_step_result_and_continue",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("merge broken")),
    )
    for sid in (step_b, step_s, step_r):
        with pytest.raises(RuntimeError, match="merge broken"):
            mgr.fail_task(sid, "boom", _utc(0))
    for i in range(1, MAX_SPACED_TERMINALIZATION_ATTEMPTS + 1):
        mgr.finish_pending_terminalizations(
            now_ts=_utc(i * MIN_SPACED_RETRY_INTERVAL_SECONDS), spaced_pass=True
        )
    res = mgr.finish_pending_terminalizations(
        now_ts=_utc(MIN_FORCE_ARCHIVE_AGE_SECONDS), spaced_pass=True
    )
    assert len(res) == 3 and all(r.archived for r in res)

    for parent_id in ("root-blocker", "root-subtask", "root-resumed"):
        assert mgr.get_task_info(parent_id).state == ProgressState.WAITING
        assert parent_id not in mgr.task_state.task_queue
    assert mgr.task_state.human_interaction_blockers.get("root-blocker") is not None


@pytest.mark.parametrize(
    "stop_after",
    [
        "history",
        "activity",
        "plan_step_merge",
        "objective_finish",
        "objective_review",
        "archive_before_remove",
    ],
)
def test_restart_after_each_effect_never_duplicates_and_pins_activity_persist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop_after: str
) -> None:
    """Hard stop right after each effect + restart produces zero duplicate history, retry, review, or activity."""
    db_path = str(tmp_path / f"restart_{stop_after}.db")
    mgr1 = TaskManager(db_path=db_path)
    mgr1.set_owner_identity("agent-1", "Manager", "team", TEAM_ARCHITECT_AGENT_TYPE)
    _add_root(mgr1, "root")
    objective = mgr1.objective_coordinator.create_objective(
        task_id="root",
        title="Obj",
        desired_outcome="Done",
        why="Test hard stop",
    )
    plan = mgr1.plan_coordinator.activate_plan_execution(
        "root",
        steps=[{"title": "Step 1", "objective": "Run"}],
        final_review=False,
    )
    assert plan is not None
    step1 = plan.plan_steps[0].current_step_task_id
    assert step1 is not None
    mgr1.update_main_task_state("root", ProgressState.WAITING, _utc(0))

    class _HardStop(BaseException):
        pass

    emitted_events: list[dict[str, Any]] = []
    orig_emit = mgr1._emit_activity

    def spy_emit(*args: Any, **kwargs: Any) -> Any:
        if (
            kwargs.get("task_id") == step1
            and kwargs.get("activity_type") == TaskActivityType.FAILED
        ):
            emitted_events.append(dict(kwargs))
        return orig_emit(*args, **kwargs)

    monkeypatch.setattr(mgr1, "_emit_activity", spy_emit)

    if stop_after == "history":
        monkeypatch.setattr(
            mgr1,
            "_run_activity_effect",
            lambda *_a, **_kw: (_ for _ in ()).throw(_HardStop("stopped after history")),
        )
    elif stop_after == "activity":
        monkeypatch.setattr(
            mgr1.plan_coordinator,
            "merge_recovery_result_and_resume_original",
            lambda *_a, **_kw: (_ for _ in ()).throw(_HardStop("stopped after activity")),
        )
    elif stop_after == "plan_step_merge":
        monkeypatch.setattr(
            mgr1.objective_work_coordinator,
            "finish_for_task",
            lambda *_a, **_kw: (_ for _ in ()).throw(_HardStop("stopped after plan_step_merge")),
        )
    elif stop_after == "objective_finish":
        monkeypatch.setattr(
            mgr1.objective_coordinator,
            "review_objective_after_task_terminal",
            lambda *_a, **_kw: (_ for _ in ()).throw(_HardStop("stopped after objective_finish")),
        )
    elif stop_after == "objective_review":
        monkeypatch.setattr(
            mgr1.task_archive_repository,
            "save_completed_task",
            lambda *_a, **_kw: (_ for _ in ()).throw(_HardStop("stopped after objective_review")),
        )
    elif stop_after == "archive_before_remove":
        monkeypatch.setattr(
            mgr1,
            "remove_task",
            lambda *_a, **_kw: (_ for _ in ()).throw(_HardStop("stopped after archive write")),
        )

    with pytest.raises(_HardStop):
        mgr1.fail_task(step1, "boom", _utc(1))

    mgr2 = TaskManager(db_path=db_path)
    mgr2.set_owner_identity("agent-1", "Manager", "team", TEAM_ARCHITECT_AGENT_TYPE)
    orig_emit2 = mgr2._emit_activity

    def spy_emit2(*args: Any, **kwargs: Any) -> Any:
        if (
            kwargs.get("task_id") == step1
            and kwargs.get("activity_type") == TaskActivityType.FAILED
        ):
            emitted_events.append(dict(kwargs))
        return orig_emit2(*args, **kwargs)

    monkeypatch.setattr(mgr2, "_emit_activity", spy_emit2)
    assert mgr2.runtime_snapshot_coordinator.restore_runtime_state() is not None
    mgr2.finish_pending_terminalizations(now_ts=_utc(10), spaced_pass=False)

    assert mgr2.get_task_info(step1) is None
    archived = mgr2.get_task_from_db(step1)
    assert archived is not None
    assert archived["status"] == ProgressState.FAILED

    failed_hist = [
        e for e in archived["main_task"].execution_history if e.summary == "Task failed: boom"
    ]
    assert len(failed_hist) == 1
    assert len(emitted_events) == 1
    assert emitted_events[0].get("activity_event_id") == f"activity_terminal_agent-1::{step1}_failed"

    retry_links = [tid for tid in mgr2.plan_state.plan_step_task_links if tid != step1]
    assert len(retry_links) == 1
    stored_plan = mgr2.plan_coordinator.get_plan(plan.plan_id)
    assert stored_plan is not None
    assert len(stored_plan.plan_steps[0].step_task_ids) == 2
    stored_obj = mgr2.objective_coordinator.get_objective(objective.objective_id)
    assert stored_obj is not None
    reviews = [
        e
        for e in stored_obj.event_log
        if e.event_type == ObjectiveEventType.REVIEW_COMPLETED
        and (e.task_id == step1 or (e.details or {}).get("terminal_task_id") == step1)
    ]
    assert len(reviews) == 1


def test_forced_archive_bound_pins_attempt_count_and_spaced_pass_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pins both halves of the forced-archive bound: >=5 spaced passes AND spaced_pass=True only."""
    mgr = _manager(tmp_path, "bound_pin")
    _add_root(mgr, "t-single-spaced")
    _add_root(mgr, "t-immediate-after-bound")

    monkeypatch.setattr(
        mgr.objective_work_coordinator,
        "finish_for_task",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("persistent outage")),
    )
    for tid in ("t-single-spaced", "t-immediate-after-bound"):
        with pytest.raises(RuntimeError, match="persistent outage"):
            mgr.fail_task(tid, "boom", _utc(0))

    res_one = mgr.finish_task_terminalization(
        "t-single-spaced", timestamp=_utc(MIN_FORCE_ARCHIVE_AGE_SECONDS), spaced_pass=True
    )
    assert res_one is not None and res_one.archived is False
    assert mgr.execution_state.terminalization_records["t-single-spaced"].failed_attempts == 1
    assert mgr.get_task_info("t-single-spaced") is not None

    for i in range(1, MAX_SPACED_TERMINALIZATION_ATTEMPTS + 1):
        r = mgr.finish_task_terminalization(
            "t-immediate-after-bound",
            timestamp=_utc(i * MIN_SPACED_RETRY_INTERVAL_SECONDS),
            spaced_pass=True,
        )
        assert r is not None and r.archived is False
    assert (
        mgr.execution_state.terminalization_records["t-immediate-after-bound"].failed_attempts
        == MAX_SPACED_TERMINALIZATION_ATTEMPTS
    )

    res_immediate = mgr.finish_task_terminalization(
        "t-immediate-after-bound",
        timestamp=_utc(MIN_FORCE_ARCHIVE_AGE_SECONDS + 10),
        spaced_pass=False,
    )
    assert res_immediate is not None and res_immediate.archived is False
    assert mgr.get_task_info("t-immediate-after-bound") is not None

    res_spaced = mgr.finish_task_terminalization(
        "t-immediate-after-bound",
        timestamp=_utc(MIN_FORCE_ARCHIVE_AGE_SECONDS + 20),
        spaced_pass=True,
    )
    assert res_spaced is not None and res_spaced.archived is True
    assert mgr.get_task_info("t-immediate-after-bound") is None


def test_run_fail_task_sync_retries_post_transition_error_and_propagates_custody_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_fail_task_sync finishes and archives after a one-shot post-transition error and never masks custody loss."""
    mgr = _manager(tmp_path, "sync_helper")
    _add_root(mgr, "t-sync-retry")
    _add_root(mgr, "t-sync-custody")
    ts = _utc(0)

    _inject_single_fault(mgr, monkeypatch, "archive", "t-sync-retry")
    outcome = run_fail_task_sync(
        mgr,
        "t-sync-retry",
        "sync failure",
        ts,
        post_write_event="test_sync_post_write",
    )
    assert outcome.terminalized is True
    assert outcome.archived is True
    assert mgr.get_task_info("t-sync-retry") is None
    assert mgr.get_task_from_db("t-sync-retry")["status"] == ProgressState.FAILED

    monkeypatch.setattr(
        mgr.task_archive_repository,
        "save_completed_task",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            RuntimeCustodyLost("custody lost", store=CustodyStore.TASK_RUNTIME)
        ),
    )
    with pytest.raises(RuntimeCustodyLost):
        run_fail_task_sync(
            mgr,
            "t-sync-custody",
            "custody boom",
            ts,
            post_write_event="test_sync_custody",
        )

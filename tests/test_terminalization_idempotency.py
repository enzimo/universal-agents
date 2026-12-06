"""Store-level idempotency and archive reliability tests for task terminalization."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import logging
from pathlib import Path

import pytest

from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, written_by_this_task
from custom_messages.enums import (
    ExecutionPlanItemStatus,
    MessageMetaType,
    ObjectiveEventType,
    ObjectiveHorizon,
    PlanActionType,
    PlanStatus,
    PlanStepFailurePolicy,
    ProgressState,
    TaskActivityType,
    TaskHistoryType,
)
from storage.runtime_custody import CustodyStore, RuntimeCustodyLost


def _iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _manager(tmp_path: Path, name: str = "idemp") -> TaskManager:
    mgr = TaskManager(db_path=str(tmp_path / f"{name}.db"))
    mgr.set_owner_identity("agent-1", "Manager", "team", "TeamArchitect")
    return mgr


def _add_root(mgr: TaskManager, task_id: str) -> None:
    assert mgr.add_task(
        Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement=f"Goal {task_id}"),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(conversation_id=f"conv-{task_id}"),
        owner_person_id=None,
    )


def test_plan_step_retry_idempotent_across_failure_before_enqueue_and_final_persist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retry merge deduplicates history/actions and never queues a 2nd retry task."""
    mgr = _manager(tmp_path, "retry_persist")
    _add_root(mgr, "root-1")
    plan = mgr.activate_plan_execution(
        "root-1",
        steps=[{"title": "Step A", "objective": "Run A"}],
        final_review=False,
    )
    assert plan is not None
    step_1 = plan.plan_steps[0].current_step_task_id
    assert step_1 is not None
    ts = _iso()
    mgr.get_task_info(step_1).update_state(ProgressState.FAILED, ts)

    # Fault 1: fail right before _enqueue_plan_step_task (when moving root to WAITING).
    orig_ops = mgr.plan_coordinator.operations
    calls = {"wait": 0}

    def fail_waiting_once(task_id, state, timestamp, *args, **kwargs):
        if task_id == "root-1" and state == ProgressState.WAITING:
            calls["wait"] += 1
            if calls["wait"] == 1:
                raise RuntimeError("transient error before retry enqueue")
        return orig_ops.update_main_task_state(task_id, state, timestamp, *args, **kwargs)

    monkeypatch.setattr(
        mgr.plan_coordinator,
        "operations",
        replace(orig_ops, update_main_task_state=fail_waiting_once),
    )
    with pytest.raises(RuntimeError, match="transient error before retry enqueue"):
        mgr.merge_plan_step_result_and_continue(step_1, ProgressState.FAILED, ts)
    # Link must still be active so the retry can re-enter and enqueue the retry task.
    assert mgr.plan_state.plan_step_task_links[step_1].completed_at is None

    # Fault 2: let _enqueue_plan_step_task succeed (creating retry task and bumping attempt_count
    # to max_attempts), then fail on the final persist_runtime_state that commits link.completed_at.
    link_commit_failed = {"done": False}

    def fail_final_commit(*args, **kwargs):
        link = mgr.plan_state.plan_step_task_links.get(step_1)
        if link is not None and link.completed_at is not None and not link_commit_failed["done"]:
            link_commit_failed["done"] = True
            raise RuntimeError("transient error committing link")
        return orig_ops.persist_runtime_state(*args, **kwargs)

    monkeypatch.setattr(
        mgr.plan_coordinator,
        "operations",
        replace(orig_ops, persist_runtime_state=fail_final_commit),
    )
    with pytest.raises(RuntimeError, match="transient error committing link"):
        mgr.merge_plan_step_result_and_continue(step_1, ProgressState.FAILED, ts)
    # Rollback kept link uncompleted so a retry can seal it cleanly.
    assert mgr.plan_state.plan_step_task_links[step_1].completed_at is None
    assert mgr.plan_state.plan_step_task_links[step_1].status == "active"

    # Third call completes cleanly without duplicating the retry task or regressing step status.
    result = mgr.merge_plan_step_result_and_continue(step_1, ProgressState.FAILED, ts)
    assert result is not None
    assert result["failure_policy"] == PlanStepFailurePolicy.RETRY_STEP.value
    assert result["next_step_enqueued"] is True
    assert mgr.plan_state.plan_step_task_links[step_1].completed_at == ts

    retry_links = [
        tid for tid, lnk in mgr.plan_state.plan_step_task_links.items()
        if lnk.plan_id == plan.plan_id and tid != step_1
    ]
    assert len(retry_links) == 1
    latest_plan = mgr.get_plan(plan.plan_id)
    assert latest_plan is not None
    assert latest_plan.plan_steps[0].status == ExecutionPlanItemStatus.IN_PROGRESS
    assert latest_plan.plan_steps[0].current_step_task_id == retry_links[0]
    assert [
        a for a in latest_plan.plan_actions
        if a.action_type == PlanActionType.RECORD_FAILURE and a.related_task_id == step_1
    ]
    assert len([
        a for a in latest_plan.plan_actions
        if a.action_type == PlanActionType.RECORD_FAILURE and a.related_task_id == step_1
    ]) == 1
    assert len([
        a for a in latest_plan.plan_actions
        if a.action_type == PlanActionType.PLAN_STEP_COMPLETED and a.related_task_id == step_1
    ]) == 1
    assert len([
        a for a in latest_plan.plan_actions
        if a.action_type == PlanActionType.USER_NOTICE and a.related_task_id == step_1
    ]) == 1
    root_history = [
        e for e in mgr.get_task_info("root-1").task.execution_history
        if written_by_this_task(e)
        and e.entry_type == TaskHistoryType.PLAN_EVENT
        and e.related_task_id == step_1
        and (e.details or {}).get("action") == "plan_step_result_merged"
    ]
    assert len(root_history) == 1


def test_plan_step_completed_and_isolated_recovery_do_not_duplicate_followup_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """COMPLETED next-step and START_ISOLATED_RECOVERY follow-ups are each created at most once."""
    mgr = _manager(tmp_path, "next_and_recov")
    _add_root(mgr, "root-2")
    plan = mgr.activate_plan_execution(
        "root-2",
        steps=[
            {"title": "Step 1", "objective": "First"},
            {"title": "Step 2", "objective": "Second"},
        ],
        final_review=False,
    )
    assert plan is not None
    step_1 = plan.plan_steps[0].current_step_task_id
    assert step_1 is not None
    ts = _iso()
    mgr.get_task_info(step_1).update_state(ProgressState.COMPLETED, ts)

    # Fail once on final link persist after step 2 has been enqueued.
    orig_ops = mgr.plan_coordinator.operations
    failed_once = {"done": False}

    def fail_once(*args, **kwargs):
        link = mgr.plan_state.plan_step_task_links.get(step_1)
        if link is not None and link.completed_at is not None and not failed_once["done"]:
            failed_once["done"] = True
            raise RuntimeError("persist failed after step 2 enqueue")
        return orig_ops.persist_runtime_state(*args, **kwargs)

    monkeypatch.setattr(
        mgr.plan_coordinator, "operations", replace(orig_ops, persist_runtime_state=fail_once)
    )
    with pytest.raises(RuntimeError, match="persist failed after step 2 enqueue"):
        mgr.merge_plan_step_result_and_continue(step_1, ProgressState.COMPLETED, ts)

    res = mgr.merge_plan_step_result_and_continue(step_1, ProgressState.COMPLETED, ts)
    assert res is not None
    assert res["next_step_enqueued"] is True
    step_2_links = [
        tid for tid, lnk in mgr.plan_state.plan_step_task_links.items()
        if lnk.plan_id == plan.plan_id and tid != step_1
    ]
    assert len(step_2_links) == 1
    step_2 = step_2_links[0]

    # Now fail step 2 with context_pressure -> START_ISOLATED_RECOVERY, and fail final commit once.
    step_2_info = mgr.get_task_info(step_2)
    assert step_2_info is not None
    step_2_info.task.errors = ["context window exceeded"]
    step_2_info.update_state(ProgressState.FAILED, ts)
    failed_recov = {"done": False}

    def fail_recov_commit(*args, **kwargs):
        link = mgr.plan_state.plan_step_task_links.get(step_2)
        if link is not None and link.completed_at is not None and not failed_recov["done"]:
            failed_recov["done"] = True
            raise RuntimeError("persist failed after recovery start")
        return orig_ops.persist_runtime_state(*args, **kwargs)

    monkeypatch.setattr(
        mgr.plan_coordinator, "operations", replace(orig_ops, persist_runtime_state=fail_recov_commit)
    )
    with pytest.raises(RuntimeError, match="persist failed after recovery start"):
        mgr.merge_plan_step_result_and_continue(step_2, ProgressState.FAILED, ts)

    res_2 = mgr.merge_plan_step_result_and_continue(step_2, ProgressState.FAILED, ts)
    assert res_2 is not None
    assert res_2["recovery_task_started"] is True
    assert len(mgr.plan_state.recovery_links) == 1


def test_review_objective_after_task_terminal_deduplicates_on_open_objective(tmp_path: Path) -> None:
    """Re-running objective review for the same task records one review and one OBJECTIVE_UPDATED activity."""
    mgr = _manager(tmp_path, "obj_dedup")
    _add_root(mgr, "obj-task-1")
    objective = mgr.create_objective(
        task_id="obj-task-1",
        title="Open Objective",
        desired_outcome="Ship release",
        why="Verify review dedup",
    )
    _add_root(mgr, "standing-task-1")
    standing = mgr.create_objective(
        task_id="standing-task-1",
        title="Standing Objective",
        desired_outcome="Stay healthy",
        why="Continuous monitoring",
        horizon=ObjectiveHorizon.STANDING,
    )
    ts = _iso()
    mgr.update_main_task_state("obj-task-1", ProgressState.FAILED, ts)
    # Mark the linked plan terminal so _review_closing_objective runs (sets BLOCKED + emits OBJECTIVE_UPDATED).
    if objective.current_plan_id:
        linked_plan = mgr.get_plan(objective.current_plan_id)
        assert linked_plan is not None
        linked_plan.status = PlanStatus.FAILED
        mgr.plan_repository.save_plan(linked_plan)
    mgr.update_main_task_state("standing-task-1", ProgressState.FAILED, ts)

    emitted: list[str] = []
    orig_obj_ops = mgr.objective_coordinator.operations

    def capture_emit(*args, **kwargs):
        if kwargs.get("activity_type") == TaskActivityType.OBJECTIVE_UPDATED:
            emitted.append(kwargs.get("task_id", ""))
        return orig_obj_ops.emit_activity(*args, **kwargs)

    mgr.objective_coordinator.operations = replace(orig_obj_ops, emit_activity=capture_emit)
    for _ in range(2):
        mgr.review_objective_after_task_terminal(
            "obj-task-1", ProgressState.FAILED, objective_id=objective.objective_id, timestamp=ts, summary="err"
        )
        mgr.review_objective_after_task_terminal(
            "standing-task-1", ProgressState.FAILED, objective_id=standing.objective_id, timestamp=ts, summary="err"
        )

    for obj_id, tid in ((objective.objective_id, "obj-task-1"), (standing.objective_id, "standing-task-1")):
        stored = mgr.get_objective(obj_id)
        assert stored is not None
        completed_reviews = [
            e for e in stored.event_log
            if e.event_type == ObjectiveEventType.REVIEW_COMPLETED
            and (e.task_id == tid or (e.details or {}).get("terminal_task_id") == tid)
        ]
        assert len(completed_reviews) == 1
    assert emitted == ["obj-task-1"]


def test_save_completed_task_isolates_plan_sync_propagates_archive_error_and_handles_post_forget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """_save_completed_task never lets plan sync block archiving, propagates archive write errors, and handles post-forget persist."""
    mgr = _manager(tmp_path, "archive_rel")
    _add_root(mgr, "t-sync-err")
    _add_root(mgr, "t-arch-err")
    _add_root(mgr, "t-post-err")
    _add_root(mgr, "t-custody")

    # 1. Plan sync error does not block archiving.
    monkeypatch.setattr(mgr, "_sync_plan_from_task", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("plan db down")))
    with caplog.at_level(logging.WARNING):
        mgr._save_completed_task("t-sync-err", ProgressState.FAILED)
    assert mgr.get_task_info("t-sync-err") is None
    assert mgr.get_task_from_db("t-sync-err") is not None
    assert "event=plan_sync_before_archive_failed" in caplog.text

    monkeypatch.undo()

    # 2. Archive write error propagates and leaves the task in memory for retry.
    orig_save = mgr.task_archive_repository.save_completed_task
    calls = {"n": 0}

    def fail_archive_once(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("archive db busy")
        return orig_save(*args, **kwargs)

    monkeypatch.setattr(mgr.task_archive_repository, "save_completed_task", fail_archive_once)
    with pytest.raises(RuntimeError, match="archive db busy"):
        mgr._save_completed_task("t-arch-err", ProgressState.FAILED)
    assert mgr.get_task_info("t-arch-err") is not None

    mgr._save_completed_task("t-arch-err", ProgressState.FAILED)
    assert mgr.get_task_info("t-arch-err") is None
    assert mgr.get_task_from_db("t-arch-err") is not None

    # 3. Non-custody post-archive snapshot persist error logs warning after task is archived & removed.
    orig_persist = mgr._persist_runtime_state
    monkeypatch.setattr(
        mgr, "_persist_runtime_state", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("snapshot busy"))
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        mgr._save_completed_task("t-post-err", ProgressState.FAILED)
    assert mgr.get_task_info("t-post-err") is None
    assert mgr.get_task_from_db("t-post-err") is not None
    assert "event=post_archive_snapshot_persist_failed" in caplog.text

    # 4. RuntimeCustodyLost during post-archive remove_task still propagates.
    monkeypatch.setattr(
        mgr,
        "_persist_runtime_state",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            RuntimeCustodyLost("custody lost", store=CustodyStore.TASK_RUNTIME)
        ),
    )
    with pytest.raises(RuntimeCustodyLost):
        mgr._save_completed_task("t-custody", ProgressState.FAILED)
    monkeypatch.setattr(mgr, "_persist_runtime_state", orig_persist)


def test_c10_plan_step_completed_rerun_does_not_demote_running_root(tmp_path: Path) -> None:
    """C10 Probe 1: re-running a completed plan-step merge after root started running never demotes or re-queues root."""
    mgr = _manager(tmp_path, "c10_step_done")
    _add_root(mgr, "root")
    plan = mgr.activate_plan_execution(
        "root", steps=[{"title": "A", "objective": "a"}], final_review=False
    )
    assert plan is not None
    step = plan.plan_steps[0].current_step_task_id
    assert step is not None
    ts = _iso()
    mgr.get_task_info(step).update_state(ProgressState.COMPLETED, ts)

    pc = mgr.plan_coordinator
    orig = pc._commit_plan_step_link
    calls = {"n": 0}

    def flaky(link, status, t):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("persist down")
        return orig(link, status, t)

    pc._commit_plan_step_link = flaky
    with pytest.raises(RuntimeError, match="persist down"):
        mgr.merge_plan_step_result_and_continue(step, ProgressState.COMPLETED, ts)

    # Root is picked up by the run loop and moves to IN_PROGRESS.
    mgr.task_state.task_queue.remove("root")
    mgr.update_main_task_state("root", ProgressState.IN_PROGRESS, _iso())
    assert mgr.get_task_info("root").state == ProgressState.IN_PROGRESS

    res = mgr.merge_plan_step_result_and_continue(step, ProgressState.COMPLETED, _iso())
    assert res is not None
    assert res["root_resumed"] is True
    assert mgr.get_task_info("root").state == ProgressState.IN_PROGRESS
    assert "root" not in mgr.task_state.task_queue
    latest = mgr.get_plan(plan.plan_id)
    assert latest is not None
    assert len([
        a for a in latest.plan_actions
        if a.action_type == PlanActionType.RESUME_TASK and a.related_task_id == step
    ]) == 1

"""Store-level idempotency and archive reliability tests for task terminalization."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import (
    TaskTerminalizationRecord,
    TerminalEffect,
)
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


def test_plan_step_retry_recovers_from_split_write_between_add_task_and_save_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C06: stop between add_task (snapshot) and save_plan in _enqueue_plan_step_task never queues a 2nd retry."""
    mgr = _manager(tmp_path, "retry_split")
    _add_root(mgr, "root-split")
    plan = mgr.activate_plan_execution(
        "root-split",
        steps=[{"title": "Split Step", "objective": "Run split"}],
        final_review=False,
    )
    assert plan is not None
    step_1 = plan.plan_steps[0].current_step_task_id
    assert step_1 is not None
    ts = _iso()
    mgr.get_task_info(step_1).update_state(ProgressState.FAILED, ts)

    orig_save_plan = mgr.plan_repository.save_plan
    split_triggered = {"done": False}

    def fail_on_retry_plan_save(plan_record):
        # Trigger once right when _enqueue_plan_step_task saves the newly added retry task id.
        if (
            not split_triggered["done"]
            and len(plan_record.plan_steps[0].step_task_ids) >= 2
        ):
            split_triggered["done"] = True
            raise RuntimeError("crash between add_task and save_plan")
        return orig_save_plan(plan_record)

    monkeypatch.setattr(mgr.plan_repository, "save_plan", fail_on_retry_plan_save)

    with pytest.raises(RuntimeError, match="Failed to persist plan"):
        mgr.merge_plan_step_result_and_continue(step_1, ProgressState.FAILED, ts)

    # Snapshot already has the retry link, but the stored plan record does not yet list it.
    retry_links_before = [
        tid for tid, lnk in mgr.plan_state.plan_step_task_links.items()
        if lnk.plan_id == plan.plan_id and tid != step_1
    ]
    assert len(retry_links_before) == 1
    retry_task_id = retry_links_before[0]
    stored_before = mgr.get_plan(plan.plan_id)
    assert stored_before is not None
    assert retry_task_id not in stored_before.plan_steps[0].step_task_ids

    # Re-run: detects the snapshot link first, syncs the plan record, and creates NO 2nd retry task.
    res = mgr.merge_plan_step_result_and_continue(step_1, ProgressState.FAILED, ts)
    assert res is not None
    assert res["next_step_enqueued"] is True
    retry_links_after = [
        tid for tid, lnk in mgr.plan_state.plan_step_task_links.items()
        if lnk.plan_id == plan.plan_id and tid != step_1
    ]
    assert retry_links_after == [retry_task_id]
    stored_after = mgr.get_plan(plan.plan_id)
    assert stored_after is not None
    assert stored_after.plan_steps[0].status == ExecutionPlanItemStatus.IN_PROGRESS
    assert stored_after.plan_steps[0].current_step_task_id == retry_task_id
    assert retry_task_id in stored_after.plan_steps[0].step_task_ids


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


def test_recovery_merge_resumes_original_after_split_write_between_partial_and_enqueue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C06: stop after original moves WAITING -> PARTIAL and before enqueue_task still resumes original once."""
    mgr = _manager(tmp_path, "recov_split")
    _add_root(mgr, "orig-1")
    mgr.set_task_plan("orig-1", "Original plan")
    ts = _iso()
    mgr.update_main_task_state("orig-1", ProgressState.WAITING, ts)

    recov_info = mgr.start_isolated_recovery_task(
        "orig-1",
        failure_type="context_pressure",
        failure_summary="Context full",
        recovery_brief="Recover safely",
        header=MessageHeader(from_agent_id="gateway"),
        meta=MessageMeta(conversation_id="recov-conv"),
    )
    assert recov_info is not None
    recov_id = recov_info.task.task_id
    recov_info.update_state(ProgressState.FAILED, ts)

    orig_ops = mgr.plan_coordinator.operations
    enqueue_calls = {"n": 0}

    def fail_enqueue_once(task_id, *, front=False):
        if task_id == "orig-1":
            enqueue_calls["n"] += 1
            if enqueue_calls["n"] == 1:
                raise RuntimeError("crash between PARTIAL and enqueue_task")
        return orig_ops.enqueue_task(task_id, front=front)

    monkeypatch.setattr(
        mgr.plan_coordinator, "operations", replace(orig_ops, enqueue_task=fail_enqueue_once)
    )
    with pytest.raises(RuntimeError, match="crash between PARTIAL and enqueue_task"):
        mgr.merge_recovery_result_and_resume_original(recov_id, ProgressState.FAILED, ts)

    # Original is now PARTIAL, not yet in queue, and link is still pending.
    assert mgr.get_task_info("orig-1").state == ProgressState.PARTIAL
    assert "orig-1" not in mgr.task_state.task_queue
    assert mgr.plan_state.recovery_links[recov_id].merged_at is None

    # Re-run recovers the resume decision from RECOVERY_RESULT_READY, queues orig-1, and deduplicates history/actions.
    result = mgr.merge_recovery_result_and_resume_original(recov_id, ProgressState.FAILED, ts)
    assert result is not None
    assert result["resumed"] is True
    assert result["merge_status"] == "resumed"
    assert "orig-1" in mgr.task_state.task_queue
    assert mgr.plan_state.recovery_links[recov_id].merged_at == ts

    plan = mgr.get_plan(mgr.get_task_plan_id("orig-1"))
    assert plan is not None
    assert len([
        a for a in plan.plan_actions
        if a.action_type == PlanActionType.RECOVERY_RESULT_READY and a.recovery_task_id == recov_id
    ]) == 1
    assert len([
        a for a in plan.plan_actions
        if a.action_type == PlanActionType.RESUME_TASK and a.recovery_task_id == recov_id
    ]) == 1
    orig_history = [
        e for e in mgr.get_task_info("orig-1").task.execution_history
        if written_by_this_task(e)
        and e.entry_type == TaskHistoryType.PLAN_EVENT
        and (e.details or {}).get("recovery_task_id") == recov_id
    ]
    assert len(orig_history) == 1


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


def test_update_main_task_state_marks_tracking_only_for_existing_terminalization_record(
    tmp_path: Path,
) -> None:
    """C01/C08: update_main_task_state marks TRACKING_AND_CALLBACKS only when a matching record exists."""
    mgr = _manager(tmp_path, "tracking_mark")
    _add_root(mgr, "main-1")
    assert mgr.add_subtask(
        "main-1",
        Task(task_id="sub-1", parent_task_id="main-1", task_type=MessageMetaType.REQUEST, problem_statement="sub"),
        MessageHeader(from_agent_id="agent-1"),
        MessageMeta(conversation_id="conv-sub"),
    )
    ts = _iso()

    # Delegated subtask transitioning to FAILED without a record must NOT create one.
    assert mgr.update_main_task_state("sub-1", ProgressState.FAILED, ts) is True
    assert "sub-1" not in mgr.execution_state.terminalization_records

    # Task with an existing matching record gets TerminalEffect.TRACKING_AND_CALLBACKS recorded.
    mgr.execution_state.terminalization_records["main-1"] = TaskTerminalizationRecord(
        task_id="main-1",
        terminal_state=ProgressState.FAILED,
        reason="boom",
        timestamp=ts,
    )
    assert mgr.update_main_task_state("main-1", ProgressState.FAILED, ts) is True
    record = mgr.execution_state.terminalization_records["main-1"]
    assert record.completed_effects == [TerminalEffect.TRACKING_AND_CALLBACKS]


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


def test_c10_plan_step_replan_and_recovery_fallback_reruns_do_not_demote_running_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C10: RESUME_ROOT_FOR_REPLAN and START_ISOLATED_RECOVERY fallback never demote a running root on re-run."""
    # Variant 1: RESUME_ROOT_FOR_REPLAN (max attempts already reached -> no retry).
    mgr1 = _manager(tmp_path, "c10_replan")
    _add_root(mgr1, "root-replan")
    plan1 = mgr1.activate_plan_execution(
        "root-replan",
        steps=[{"title": "Replan step", "objective": "fail and replan"}],
        final_review=False,
    )
    assert plan1 is not None
    plan1.plan_steps[0].max_attempts = 1
    mgr1.plan_repository.save_plan(plan1)
    step1 = plan1.plan_steps[0].current_step_task_id
    assert step1 is not None
    ts = _iso()
    mgr1.get_task_info(step1).task.errors = ["permission denied"]
    mgr1.get_task_info(step1).update_state(ProgressState.FAILED, ts)

    pc1 = mgr1.plan_coordinator
    orig1 = pc1._commit_plan_step_link
    c1 = {"n": 0}

    def flaky1(link, status, t):
        c1["n"] += 1
        if c1["n"] == 1:
            raise RuntimeError("persist down replan")
        return orig1(link, status, t)

    pc1._commit_plan_step_link = flaky1
    with pytest.raises(RuntimeError, match="persist down replan"):
        mgr1.merge_plan_step_result_and_continue(step1, ProgressState.FAILED, ts)

    mgr1.task_state.task_queue.remove("root-replan")
    mgr1.update_main_task_state("root-replan", ProgressState.IN_PROGRESS, _iso())
    res1 = mgr1.merge_plan_step_result_and_continue(step1, ProgressState.FAILED, _iso())
    assert res1 is not None
    assert res1["failure_policy"] == PlanStepFailurePolicy.RESUME_ROOT_FOR_REPLAN.value
    assert res1["root_resumed"] is True
    assert mgr1.get_task_info("root-replan").state == ProgressState.IN_PROGRESS
    assert "root-replan" not in mgr1.task_state.task_queue

    # Variant 2: START_ISOLATED_RECOVERY falls back to resuming root on pass 1; pass 2 must not start recovery or demote root.
    mgr2 = _manager(tmp_path, "c10_fallback")
    _add_root(mgr2, "root-fb")
    plan2 = mgr2.activate_plan_execution(
        "root-fb",
        steps=[{"title": "Fallback step", "objective": "context failure"}],
        final_review=False,
    )
    assert plan2 is not None
    step2 = plan2.plan_steps[0].current_step_task_id
    assert step2 is not None
    mgr2.get_task_info(step2).task.errors = ["context window exceeded"]
    mgr2.get_task_info(step2).update_state(ProgressState.FAILED, ts)

    start_calls = {"n": 0}
    orig_start = mgr2.plan_coordinator._start_isolated_recovery_for_plan_step_failure

    def fail_recovery_start_first(*args, **kwargs):
        start_calls["n"] += 1
        if start_calls["n"] == 1:
            return None
        return orig_start(*args, **kwargs)

    monkeypatch.setattr(
        mgr2.plan_coordinator, "_start_isolated_recovery_for_plan_step_failure", fail_recovery_start_first
    )
    pc2 = mgr2.plan_coordinator
    orig2 = pc2._commit_plan_step_link
    c2 = {"n": 0}

    def flaky2(link, status, t):
        c2["n"] += 1
        if c2["n"] == 1:
            raise RuntimeError("persist down fallback")
        return orig2(link, status, t)

    pc2._commit_plan_step_link = flaky2
    with pytest.raises(RuntimeError, match="persist down fallback"):
        mgr2.merge_plan_step_result_and_continue(step2, ProgressState.FAILED, ts)

    mgr2.task_state.task_queue.remove("root-fb")
    mgr2.update_main_task_state("root-fb", ProgressState.IN_PROGRESS, _iso())
    res2 = mgr2.merge_plan_step_result_and_continue(step2, ProgressState.FAILED, _iso())
    assert res2 is not None
    assert res2["recovery_task_started"] is False
    assert res2["root_resumed"] is True
    assert start_calls["n"] == 1
    assert mgr2.plan_state.recovery_links == {}
    assert mgr2.get_task_info("root-fb").state == ProgressState.IN_PROGRESS
    assert "root-fb" not in mgr2.task_state.task_queue


def test_c10_checkpointed_plan_root_rerun_does_not_demote_running_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C10: _resume_checkpointed_plan_root (yield path) never demotes a running root on re-run."""
    from types import SimpleNamespace

    mgr = _manager(tmp_path, "c10_ckpt")
    _add_root(mgr, "root-ckpt")
    plan = mgr.activate_plan_execution(
        "root-ckpt",
        steps=[
            {"title": "Step 1", "objective": "Yield"},
            {"title": "Step 2", "objective": "Later"},
        ],
        final_review=False,
    )
    assert plan is not None
    step1 = plan.plan_steps[0].current_step_task_id
    assert step1 is not None
    ts = _iso()
    mgr.get_task_info(step1).task.errors = ["objective_work_session_yield"]
    mgr.get_task_info(step1).update_state(ProgressState.COMPLETED, ts)
    monkeypatch.setattr(
        mgr.objective_work_coordinator,
        "session_for_task",
        lambda tid: SimpleNamespace(checkpoint_id="ckpt-1") if tid == "root-ckpt" else None,
    )

    pc = mgr.plan_coordinator
    orig = pc._commit_plan_step_link
    calls = {"n": 0}

    def flaky(link, status, t):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("persist down yield")
        return orig(link, status, t)

    pc._commit_plan_step_link = flaky
    with pytest.raises(RuntimeError, match="persist down yield"):
        mgr.merge_plan_step_result_and_continue(step1, ProgressState.COMPLETED, ts)

    mgr.task_state.task_queue.remove("root-ckpt")
    mgr.update_main_task_state("root-ckpt", ProgressState.IN_PROGRESS, _iso())
    res = mgr.merge_plan_step_result_and_continue(step1, ProgressState.COMPLETED, _iso())
    assert res is not None
    assert res["resumed_root"] is True
    assert mgr.get_task_info("root-ckpt").state == ProgressState.IN_PROGRESS
    assert "root-ckpt" not in mgr.task_state.task_queue


@pytest.mark.parametrize("fault_point", ["commit_link", "update_resume_status"])
def test_c10_recovery_rerun_does_not_resume_original_that_waits_again(
    tmp_path: Path, fault_point: str
) -> None:
    """C10 Probe 2: re-running a recovery merge after original ran and waited again leaves original WAITING."""
    mgr = _manager(tmp_path, f"c10_recov_{fault_point}")
    _add_root(mgr, "orig")
    mgr.set_task_plan("orig", "Original plan")
    ts = _iso()
    mgr.update_main_task_state("orig", ProgressState.WAITING, ts)
    ri = mgr.start_isolated_recovery_task(
        "orig",
        failure_type="context_pressure",
        failure_summary="x",
        recovery_brief="r",
        header=MessageHeader(from_agent_id="gateway"),
        meta=MessageMeta(conversation_id="rc"),
    )
    assert ri is not None
    rid = ri.task.task_id
    ri.update_state(ProgressState.COMPLETED, ts)

    pc = mgr.plan_coordinator
    calls = {"n": 0}
    if fault_point == "commit_link":
        orig_fn = pc._commit_recovery_link

        def flaky(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("persist down")
            return orig_fn(*args, **kwargs)

        pc._commit_recovery_link = flaky
    else:
        orig_fn = pc._update_plan_action_status

        def flaky(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("resume status save down")
            return orig_fn(*args, **kwargs)

        pc._update_plan_action_status = flaky

    with pytest.raises(RuntimeError):
        mgr.merge_recovery_result_and_resume_original(rid, ProgressState.COMPLETED, ts)

    # Original runs, then waits again on something unrelated (e.g. delegated subtasks).
    mgr.task_state.task_queue.remove("orig")
    mgr.update_main_task_state("orig", ProgressState.IN_PROGRESS, _iso())
    mgr.update_main_task_state("orig", ProgressState.WAITING, _iso())

    res = mgr.merge_recovery_result_and_resume_original(rid, ProgressState.COMPLETED, _iso())
    assert res is not None
    assert res["resumed"] is True
    assert mgr.get_task_info("orig").state == ProgressState.WAITING
    assert "orig" not in mgr.task_state.task_queue


def test_yield_merge_rerun_with_active_resume_preserves_new_active_execution(
    tmp_path, monkeypatch
):
    """C12: re-running a yield merge with an ACTIVE RESUME_TASK must not clear a newer active_execution_task_id."""
    mgr = _manager(tmp_path, "c12_ckpt_active_clear")
    _add_root(mgr, "root-ckpt")
    plan = mgr.activate_plan_execution(
        "root-ckpt",
        steps=[{"title": "Step 1", "objective": "Yield"}, {"title": "Step 2", "objective": "Later"}],
        final_review=False,
    )
    step1 = plan.plan_steps[0].current_step_task_id
    assert step1 is not None
    ts = _iso()
    mgr.get_task_info(step1).task.errors = ["objective_work_session_yield"]
    mgr.get_task_info(step1).update_state(ProgressState.COMPLETED, ts)
    monkeypatch.setattr(
        mgr.objective_work_coordinator,
        "session_for_task",
        lambda tid: SimpleNamespace(checkpoint_id="ckpt-1") if tid == "root-ckpt" else None,
    )

    pc = mgr.plan_coordinator
    orig = pc._update_plan_action_status
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("status save down")
        return orig(*args, **kwargs)

    pc._update_plan_action_status = flaky
    with pytest.raises(RuntimeError, match="status save down"):
        mgr.merge_plan_step_result_and_continue(step1, ProgressState.COMPLETED, ts)

    # Root runs and establishes a new execution window on the plan.
    mgr.task_state.task_queue.remove("root-ckpt")
    mgr.update_main_task_state("root-ckpt", ProgressState.IN_PROGRESS, _iso())
    updated_plan = mgr.get_plan(plan.plan_id)
    assert updated_plan is not None
    updated_plan.active_execution_task_id = "root-ckpt"
    assert pc._save_plan(updated_plan)

    res = mgr.merge_plan_step_result_and_continue(step1, ProgressState.COMPLETED, _iso())
    assert res is not None
    assert res["resumed_root"] is True
    assert mgr.get_plan(plan.plan_id).active_execution_task_id == "root-ckpt"


def test_yield_merge_rerun_does_not_reset_restarted_plan_step(tmp_path, monkeypatch):
    """C12: re-running a yield merge after the next work session restarted the step keeps it IN_PROGRESS."""
    mgr = _manager(tmp_path, "c12_ckpt_restarted_step")
    _add_root(mgr, "root-ckpt")
    plan = mgr.activate_plan_execution(
        "root-ckpt",
        steps=[{"title": "Step 1", "objective": "Yield"}, {"title": "Step 2", "objective": "Later"}],
        final_review=False,
    )
    step1 = plan.plan_steps[0].current_step_task_id
    assert step1 is not None
    ts = _iso()
    mgr.get_task_info(step1).task.errors = ["objective_work_session_yield"]
    mgr.get_task_info(step1).update_state(ProgressState.COMPLETED, ts)
    monkeypatch.setattr(
        mgr.objective_work_coordinator,
        "session_for_task",
        lambda tid: SimpleNamespace(checkpoint_id="ckpt-1") if tid == "root-ckpt" else None,
    )
    monkeypatch.setattr(mgr.objective_work_coordinator, "admits_plan_step", lambda *a, **k: True)

    pc = mgr.plan_coordinator
    orig = pc._commit_plan_step_link
    calls = {"n": 0}

    def flaky(link, status, t):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("persist down yield")
        return orig(link, status, t)

    pc._commit_plan_step_link = flaky
    with pytest.raises(RuntimeError, match="persist down yield"):
        mgr.merge_plan_step_result_and_continue(step1, ProgressState.COMPLETED, ts)

    mgr.task_state.task_queue.remove("root-ckpt")
    mgr.update_main_task_state("root-ckpt", ProgressState.IN_PROGRESS, _iso())
    new_info = mgr._enqueue_next_plan_step_task(
        mgr.get_plan(plan.plan_id), root_task_info=mgr.get_task_info("root-ckpt"), timestamp=_iso()
    )
    assert new_info is not None
    new_step_task = new_info.task.task_id

    res = mgr.merge_plan_step_result_and_continue(step1, ProgressState.COMPLETED, _iso())
    assert res is not None
    step_after = mgr.get_plan(plan.plan_id).plan_steps[0]
    assert step_after.status == ExecutionPlanItemStatus.IN_PROGRESS
    assert step_after.current_step_task_id == new_step_task


def test_f1_orphan_retry_link_on_add_task_snapshot_fault_does_not_strand_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F1: a snapshot-save fault inside add_task rolls back the retry link so Pass 2 creates a real retry task."""
    db_path = str(tmp_path / "f1_orphan_retry.db")
    mgr = TaskManager(db_path=db_path)
    mgr.set_owner_identity("agent-1", "Manager", "team", "TeamArchitect")
    _add_root(mgr, "root")
    plan = mgr.activate_plan_execution(
        "root",
        steps=[{"title": "Step A", "objective": "Do A"}],
        final_review=False,
    )
    assert plan is not None
    step1 = plan.plan_steps[0].current_step_task_id
    assert step1 is not None
    mgr.update_main_task_state("root", ProgressState.WAITING, _iso())

    orig_add = mgr.add_task
    store = mgr.runtime_state_store
    orig_save = store.save_task_runtime
    armed = {"value": True}

    def add_task_with_snapshot_fault(task, *args, **kwargs):
        if armed["value"] and task.task_id != step1:
            armed["value"] = False

            def fail_save_once(*s_args, **s_kwargs):
                store.save_task_runtime = orig_save
                raise RuntimeError("snapshot write failed (sqlite busy)")

            store.save_task_runtime = fail_save_once
        return orig_add(task, *args, **kwargs)

    mgr.add_task = add_task_with_snapshot_fault
    mgr.plan_coordinator.operations = replace(
        mgr.plan_coordinator.operations, add_task=add_task_with_snapshot_fault
    )

    with pytest.raises(RuntimeError, match="snapshot write failed"):
        mgr.fail_task(step1, "boom", _iso())

    # Pass 1 rolled back the orphan link and mappings when add_task raised.
    extra_links = [tid for tid in mgr.plan_state.plan_step_task_links if tid != step1]
    assert extra_links == []

    # Pass 2 creates a real retry task, updates the plan, and archives step1.
    res = mgr.finish_task_terminalization(step1, timestamp=_iso(), spaced_pass=False)
    assert res is not None and res.archived is True
    updated_plan = mgr.get_plan(plan.plan_id)
    assert updated_plan is not None
    step = updated_plan.plan_steps[0]
    assert step.status == ExecutionPlanItemStatus.IN_PROGRESS
    assert step.current_step_task_id is not None and step.current_step_task_id != step1
    retry_id = step.current_step_task_id
    assert mgr.get_task_info(retry_id) is not None
    assert retry_id in mgr.task_state.task_queue
    assert mgr.get_task_info("root").state == ProgressState.WAITING

    # Survives restart cleanly with the real retry task intact and queued.
    mgr2 = TaskManager(db_path=db_path)
    mgr2.set_owner_identity("agent-1", "Manager", "team", "TeamArchitect")
    assert mgr2.restore_runtime_state() is not None
    assert mgr2.get_task_info(retry_id) is not None
    assert retry_id in mgr2.task_state.task_queue
    assert mgr2.get_task_info("root").state == ProgressState.WAITING


@pytest.mark.parametrize("variant", ["next_step", "recovery"])
def test_f1_orphan_followup_variants_next_step_and_isolated_recovery(
    tmp_path: Path, variant: str
) -> None:
    """F1: snapshot-save fault inside follow-up add_task works cleanly for next-step (COMPLETED) and isolated recovery."""
    db_path = str(tmp_path / f"f1_{variant}.db")
    mgr = TaskManager(db_path=db_path)
    mgr.set_owner_identity("agent-1", "Manager", "team", "TeamArchitect")
    _add_root(mgr, "root")
    plan = mgr.activate_plan_execution(
        "root",
        steps=[{"title": "A", "objective": "a"}, {"title": "B", "objective": "b"}],
        final_review=False,
    )
    assert plan is not None
    tid = plan.plan_steps[0].current_step_task_id
    assert tid is not None
    mgr.update_main_task_state("root", ProgressState.WAITING, _iso())
    if variant == "recovery":
        mgr.get_task_info(tid).task.errors = ["context window exceeded"]

    store = mgr.runtime_state_store
    orig_save = store.save_task_runtime
    orig_add = mgr.add_task
    armed = {"value": True}

    def add_spy(task, *args, **kwargs):
        if armed["value"] and task.task_id != tid:
            armed["value"] = False

            def fail_save_once(*s_args, **s_kwargs):
                store.save_task_runtime = orig_save
                raise RuntimeError("snapshot write failed")

            store.save_task_runtime = fail_save_once
        return orig_add(task, *args, **kwargs)

    mgr.add_task = add_spy
    mgr.plan_coordinator.operations = replace(mgr.plan_coordinator.operations, add_task=add_spy)

    with pytest.raises(RuntimeError, match="snapshot write failed"):
        if variant == "next_step":
            mgr.complete_task(tid, _iso())
        else:
            mgr.fail_task(tid, "boom", _iso())

    res = mgr.finish_task_terminalization(tid, timestamp=_iso(), spaced_pass=False)
    assert res is not None and res.archived is True
    updated_plan = mgr.get_plan(plan.plan_id)
    assert updated_plan is not None
    assert mgr.get_task_info("root").state == ProgressState.WAITING

    if variant == "next_step":
        step_b = updated_plan.plan_steps[1]
        assert step_b.status == ExecutionPlanItemStatus.IN_PROGRESS
        assert step_b.current_step_task_id is not None
        assert mgr.get_task_info(step_b.current_step_task_id) is not None
        assert step_b.current_step_task_id in mgr.task_state.task_queue
    else:
        assert len(mgr.plan_state.recovery_links) == 1
        rec_id = next(iter(mgr.plan_state.recovery_links))
        assert mgr.get_task_info(rec_id) is not None
        assert rec_id in mgr.task_state.task_queue


def test_f1_dangling_followup_links_are_dropped_not_adopted(tmp_path: Path) -> None:
    """F1: even if a phantom link exists in plan_state with no active or archived task, merge drops it and creates a real task."""
    from custom_messages.contracts.runtime_snapshot_v3 import PlanStepTaskLink

    mgr = _manager(tmp_path, "f1_dangling")
    _add_root(mgr, "root")
    plan = mgr.activate_plan_execution(
        "root",
        steps=[{"title": "Step A", "objective": "Do A"}],
        final_review=False,
    )
    assert plan is not None
    step1 = plan.plan_steps[0].current_step_task_id
    assert step1 is not None
    mgr.update_main_task_state("root", ProgressState.WAITING, _iso())

    # Inject a dangling link pointing to a task that does not exist anywhere.
    phantom_id = "plan_step_task_phantom"
    mgr.plan_state.plan_step_task_links[phantom_id] = PlanStepTaskLink(
        root_task_id="root",
        plan_id=plan.plan_id,
        step_id=plan.plan_steps[0].step_id,
        step_task_id=phantom_id,
        created_at="2099-01-01T00:00:00+00:00",
    )
    mgr.plan_state.task_to_plan_id[phantom_id] = plan.plan_id

    assert mgr.fail_task(step1, "boom", _iso()) is True
    assert phantom_id not in mgr.plan_state.plan_step_task_links
    updated_plan = mgr.get_plan(plan.plan_id)
    assert updated_plan is not None
    retry_id = updated_plan.plan_steps[0].current_step_task_id
    assert retry_id is not None and retry_id not in {step1, phantom_id}
    assert mgr.get_task_info(retry_id) is not None
    assert retry_id in mgr.task_state.task_queue


def test_f3_recovery_merge_writes_guidance_history_when_outbox_and_checkpoint_entries_exist(
    tmp_path: Path,
) -> None:
    """F3: outbox 'Started isolated recovery' and checkpoint entries never suppress recovery guidance on original task."""
    from custom_messages.enums import TaskHistoryImportance, TaskHistoryType

    mgr = _manager(tmp_path, "f3_recovery_history")
    _add_root(mgr, "orig-1")
    mgr.set_task_plan("orig-1", "Original plan")
    ts = _iso()
    ri = mgr.start_isolated_recovery_task(
        "orig-1",
        failure_type="tool_error",
        failure_summary="boom",
        recovery_brief="Recover cleanly",
        header=MessageHeader(from_agent_id="gateway"),
        meta=MessageMeta(conversation_id="rc"),
    )
    assert ri is not None
    rid = ri.task.task_id

    # Entries written by turn_action_outbox_runtime and scheduled_runtime BEFORE merge runs:
    mgr.append_history_entry(
        "orig-1",
        f"Started isolated recovery task {rid} for runtime action batch b1.",
        entry_type=TaskHistoryType.PLAN_EVENT,
        importance=TaskHistoryImportance.CRITICAL,
        related_task_id=rid,
        tracks_to_plan=True,
        details={
            "event": "turn_action_isolated_recovery_started",
            "batch_id": "b1",
            "action_id": "a1",
            "recovery_task_id": rid,
        },
    )
    mgr.append_history_entry(
        "orig-1",
        f"Isolated recovery checkpoint skipped because recovery task {rid} is already terminal.",
        entry_type=TaskHistoryType.PLAN_EVENT,
        importance=TaskHistoryImportance.NORMAL,
        related_task_id=rid,
        tracks_to_plan=True,
        details={"recovery_task_id": rid, "event": "isolated_recovery_checkpoint_skipped"},
    )
    mgr.update_main_task_state("orig-1", ProgressState.WAITING, ts)
    ri.update_state(ProgressState.COMPLETED, ts)

    res1 = mgr.merge_recovery_result_and_resume_original(rid, ProgressState.COMPLETED, ts)
    assert res1 is not None and res1["resumed"] is True
    guidance_entries = [
        e
        for e in mgr.get_task_info("orig-1").task.execution_history
        if (e.details or {}).get("action") == "recovery_result_merged"
    ]
    assert len(guidance_entries) == 1
    assert guidance_entries[0].summary.startswith("Isolated recovery completed. Recovery guidance:")

    # Simulate crash before link commit and re-run merge: still exactly 1 guidance entry.
    mgr.plan_state.recovery_links[rid].merged_at = None
    mgr.merge_recovery_result_and_resume_original(rid, ProgressState.COMPLETED, ts)
    guidance_entries_after = [
        e
        for e in mgr.get_task_info("orig-1").task.execution_history
        if (e.details or {}).get("action") == "recovery_result_merged"
    ]
    assert len(guidance_entries_after) == 1


def test_f7_plan_save_fault_in_retry_and_recovery_is_caught_by_engine_and_repaired_on_pass_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F7: plan_repository.save_plan fault inside _enqueue_plan_step_task or record_plan_action raises into engine and repairs on Pass 2."""
    # Part 1: RETRY_STEP save_plan fault inside _enqueue_plan_step_task (max_attempts=2 must not be exceeded).
    mgr = _manager(tmp_path, "f7_retry_save")
    _add_root(mgr, "root")
    plan = mgr.activate_plan_execution(
        "root",
        steps=[{"title": "Flaky step", "objective": "Try twice", "max_attempts": 2}],
        final_review=False,
    )
    assert plan is not None
    step1 = plan.plan_steps[0].current_step_task_id
    assert step1 is not None
    mgr.update_main_task_state("root", ProgressState.WAITING, _iso())

    orig_save = mgr.plan_repository.save_plan
    faulted = {"done": False}

    def fail_retry_plan_save(plan_record):
        if not faulted["done"] and len(plan_record.plan_steps[0].step_task_ids) >= 2:
            faulted["done"] = True
            raise RuntimeError("plan store write failed")
        return orig_save(plan_record)

    monkeypatch.setattr(mgr.plan_repository, "save_plan", fail_retry_plan_save)

    with pytest.raises(RuntimeError, match="Failed to persist plan"):
        mgr.fail_task(step1, "boom 1", _iso())
    assert faulted["done"] is True
    # Engine caught the failure and kept step1 unarchived for Pass 2.
    assert mgr.get_task_info(step1) is not None
    assert step1 in mgr.execution_state.terminalization_records

    # Pass 2 syncs the existing retry task into the stored plan and archives step1.
    res = mgr.finish_task_terminalization(step1, timestamp=_iso(), spaced_pass=False)
    assert res is not None and res.archived is True
    stored = mgr.get_plan(plan.plan_id)
    assert stored is not None
    step = stored.plan_steps[0]
    assert step.status == ExecutionPlanItemStatus.IN_PROGRESS
    assert step.attempt_count == 2
    assert len(step.step_task_ids) == 2
    retry_id = step.current_step_task_id
    assert retry_id is not None and retry_id != step1
    started_actions = [
        a
        for a in stored.plan_actions
        if a.action_type == PlanActionType.PLAN_STEP_STARTED and a.related_task_id == retry_id
    ]
    assert len(started_actions) == 1

    # Failing the retry task (attempt 2 of max_attempts=2) must NOT create a 3rd retry!
    assert mgr.fail_task(retry_id, "boom 2", _iso()) is True
    final_plan = mgr.get_plan(plan.plan_id)
    assert final_plan is not None
    assert final_plan.plan_steps[0].attempt_count == 2
    assert len(final_plan.plan_steps[0].step_task_ids) == 2

    # Part 2: plan_repository.save_plan fault inside record_plan_action during start_isolated_recovery_task.
    mgr_rec = _manager(tmp_path, "f7_rec_save")
    _add_root(mgr_rec, "root-rec")
    plan_rec = mgr_rec.activate_plan_execution(
        "root-rec",
        steps=[{"title": "Recoverable", "objective": "Context overflow"}],
        final_review=False,
    )
    assert plan_rec is not None
    step_rec = plan_rec.plan_steps[0].current_step_task_id
    assert step_rec is not None
    mgr_rec.get_task_info(step_rec).task.errors = ["context window exceeded"]
    mgr_rec.update_main_task_state("root-rec", ProgressState.WAITING, _iso())

    orig_save_rec = mgr_rec.plan_repository.save_plan
    rec_faulted = {"done": False}

    def fail_recovery_action_save(plan_record):
        if not rec_faulted["done"] and any(
            a.action_type == PlanActionType.START_ISOLATED_RECOVERY
            for a in plan_record.plan_actions
        ):
            rec_faulted["done"] = True
            raise RuntimeError("plan store busy on recovery action")
        return orig_save_rec(plan_record)

    monkeypatch.setattr(mgr_rec.plan_repository, "save_plan", fail_recovery_action_save)
    with pytest.raises(RuntimeError, match="Failed to persist plan"):
        mgr_rec.fail_task(step_rec, "context full", _iso())
    assert rec_faulted["done"] is True
    assert mgr_rec.get_task_info(step_rec) is not None

    res_rec = mgr_rec.finish_task_terminalization(step_rec, timestamp=_iso(), spaced_pass=False)
    assert res_rec is not None and res_rec.archived is True
    stored_rec = mgr_rec.get_plan(plan_rec.plan_id)
    assert stored_rec is not None
    rec_actions = [
        a for a in stored_rec.plan_actions if a.action_type == PlanActionType.START_ISOLATED_RECOVERY
    ]
    assert len(rec_actions) == 1
    assert len(mgr_rec.plan_state.recovery_links) == 1


def test_c18_record_plan_action_non_terminalization_caller_returns_none_on_save_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C18: a plan_repository.save_plan fault in a non-terminalization caller logs and returns None without raising."""
    mgr = _manager(tmp_path, "c18_record_action_non_raising")
    _add_root(mgr, "root-pause")
    mgr.set_task_plan("root-pause", "Pause plan")

    emitted: list[dict[str, object]] = []
    orig_emit = mgr._emit_activity

    def capture_emit(*args: object, **kwargs: object) -> object:
        emitted.append({"args": args, "kwargs": kwargs})
        return orig_emit(*args, **kwargs)

    monkeypatch.setattr(mgr, "_emit_activity", capture_emit)
    monkeypatch.setattr(
        mgr.plan_repository,
        "save_plan",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("plan store write failed")),
    )

    action = mgr.record_plan_action(
        "root-pause",
        PlanActionType.PAUSE_TASK,
        "Paused for requester guidance",
        reason="needs clarification",
    )
    assert action is None
    assert emitted == []

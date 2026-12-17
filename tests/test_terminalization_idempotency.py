"""Store-level idempotency tests for plan, recovery, objective, and task terminalization effects."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from custom_agents.task_manager import TaskManager
from custom_agents.task_manager_objectives import ObjectiveSaveFailed
from custom_agents.task_manager_plans import plan_execution_active
from custom_agents.task_state_transitions import entry_written_by_this_task
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE
from custom_messages.contracts.runtime_snapshot_v3 import (
    PlanStepTaskLink,
    TaskTerminalizationRecord,
    TerminalEffect,
)
from custom_messages.contracts.task_v1 import BUBBLED_ENTRY_ID_KEY, Task, TaskAnswer, TaskHistoryEntry
from custom_messages.enums import (
    MessageMetaType,
    ObjectiveEventType,
    PlanActionType,
    PlanStepFailurePolicy,
    ProgressState,
    TaskActivityStage,
    TaskActivityType,
    TaskHistoryType,
)
from storage.runtime_custody import CustodyStore, RuntimeCustodyLost


_BASE_TS = datetime.now(timezone.utc) + timedelta(minutes=5)


@pytest.fixture(autouse=True)
def _refresh_base_ts() -> None:
    """Keep synthetic test timestamps ahead of wall-clock link creation even in long suite runs."""
    global _BASE_TS
    _BASE_TS = datetime.now(timezone.utc) + timedelta(minutes=5)


def _ts(minute: int = 0) -> str:
    return (_BASE_TS + timedelta(minutes=minute)).isoformat()


def _make_manager(tmp_path: Path, *, name: str = "test_idempotency") -> TaskManager:
    manager = TaskManager(
        db_path=str(tmp_path / "tasks.db"),
        logger=logging.getLogger(name),
    )
    manager.set_owner_identity(
        agent_id="lead-1",
        agent_name="TeamLead",
        team_id="team-1",
        named_agent_type=TEAM_ARCHITECT_AGENT_TYPE,
    )
    return manager


def _add_root_task(
    manager: TaskManager,
    task_id: str = "root-1",
    *,
    state: ProgressState = ProgressState.IN_PROGRESS,
) -> Task:
    task = Task(
        task_id=task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Execute multi-step plan",
    )
    assert manager.add_task(
        task,
        MessageHeader(message_id=f"msg-{task_id}", timestamp=_ts(0)),
        MessageMeta(msg_correlation_id=f"corr-{task_id}"),
        owner_person_id="person-1",
    )
    if state != ProgressState.NOT_STARTED:
        manager.update_main_task_state(task_id, state, _ts(1))
    return task


def _start_plan_with_steps(
    manager: TaskManager,
    root_task_id: str,
    steps: list[dict[str, Any]],
) -> tuple[str, str, str]:
    normalized_steps = [
        {
            "title": step["title"],
            "objective": step.get("objective") or f"Complete {step['title']}",
        }
        for step in steps
    ]
    plan = manager.plan_coordinator.activate_plan_execution(
        root_task_id,
        steps=normalized_steps,
        final_review=False,
    )
    assert plan is not None
    # Apply optional per-step max_attempts overrides from test specs.
    changed = False
    for plan_step, spec in zip(plan.plan_steps, steps):
        if "max_attempts" in spec:
            plan_step.max_attempts = spec["max_attempts"]
            changed = True
    if changed:
        assert manager.plan_coordinator._save_plan(plan)
    step_links = [
        link
        for link in manager.plan_state.plan_step_task_links.values()
        if link.root_task_id == root_task_id
    ]
    assert len(step_links) == 1
    return plan.plan_id, step_links[0].step_id, step_links[0].step_task_id


def _count_plan_actions(
    manager: TaskManager,
    plan_id: str,
    action_type: PlanActionType,
    *,
    related_task_id: str | None = None,
    recovery_task_id: str | None = None,
) -> int:
    plan = manager.plan_coordinator.get_plan(plan_id)
    assert plan is not None
    return sum(
        1
        for action in plan.plan_actions
        if action.action_type == action_type
        and (related_task_id is None or action.related_task_id == related_task_id)
        and (recovery_task_id is None or action.recovery_task_id == recovery_task_id)
    )


def test_plan_step_retry_idempotent_across_split_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _make_manager(tmp_path)
    _add_root_task(manager, "root-retry")
    plan_id, step1_id, step1_task_id = _start_plan_with_steps(
        manager,
        "root-retry",
        [{"title": "Fetch data", "max_attempts": 3}],
    )
    step_info = manager.get_task_info(step1_task_id)
    assert step_info is not None
    step_info.task.errors = ["transient timeout"]

    # Inject a failure right when _commit_plan_step_link persists runtime state,
    # after the retry task and plan actions were already saved.
    real_persist = manager.runtime_snapshot_coordinator._persist_runtime_state
    link = manager.plan_state.plan_step_task_links[step1_task_id]

    def fail_final_persist(*args, **kwargs):
        if link.completed_at is not None:
            raise RuntimeError("disk busy on link commit")
        return real_persist(*args, **kwargs)

    monkeypatch.setattr(manager.runtime_snapshot_coordinator, "_persist_runtime_state", fail_final_persist)
    with pytest.raises(RuntimeError, match="disk busy on link commit"):
        manager.plan_coordinator.merge_plan_step_result_and_continue(step1_task_id, ProgressState.FAILED, _ts(3))

    # Link was rolled back to active/uncompleted so retry pass runs again.
    assert link.completed_at is None
    assert link.status == "active"

    # Re-run with persistence restored: must reuse the already-created retry task and actions.
    monkeypatch.setattr(manager.runtime_snapshot_coordinator, "_persist_runtime_state", real_persist)
    result = manager.plan_coordinator.merge_plan_step_result_and_continue(step1_task_id, ProgressState.FAILED, _ts(4))
    assert result is not None
    assert result["next_step_enqueued"] is True
    assert link.completed_at == _ts(4)

    # Calling a third time is a clean no-op.
    assert manager.plan_coordinator.merge_plan_step_result_and_continue(step1_task_id, ProgressState.FAILED, _ts(5)) is None

    step_tasks_for_step1 = [
        item.step_task_id
        for item in manager.plan_state.plan_step_task_links.values()
        if item.step_id == step1_id
    ]
    assert len(step_tasks_for_step1) == 2  # original + exactly one retry
    assert _count_plan_actions(manager, plan_id, PlanActionType.PLAN_STEP_COMPLETED, related_task_id=step1_task_id) == 1
    assert _count_plan_actions(manager, plan_id, PlanActionType.RECORD_FAILURE, related_task_id=step1_task_id) == 1
    assert _count_plan_actions(manager, plan_id, PlanActionType.USER_NOTICE, related_task_id=step1_task_id) == 1
    retry_task_id = [tid for tid in step_tasks_for_step1 if tid != step1_task_id][0]
    assert _count_plan_actions(manager, plan_id, PlanActionType.PLAN_STEP_STARTED, related_task_id=retry_task_id) == 1

    root_info = manager.get_task_info("root-retry")
    assert root_info is not None
    merged_history = [
        e for e in root_info.task.execution_history
        if (e.details or {}).get("action") == "plan_step_result_merged" and e.related_task_id == step1_task_id
    ]
    assert len(merged_history) == 1


def test_plan_step_completed_and_isolated_recovery_do_not_duplicate_followups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _make_manager(tmp_path)
    _add_root_task(manager, "root-two")
    plan_id, _step1_id, step1_task_id = _start_plan_with_steps(
        manager,
        "root-two",
        [
            {"title": "Step 1", "max_attempts": 1},
            {"title": "Step 2", "max_attempts": 1},
        ],
    )
    plan_obj = manager.plan_coordinator.get_plan(plan_id)
    assert plan_obj is not None
    step2_id = plan_obj.plan_steps[1].step_id

    s1 = manager.get_task_info(step1_task_id)
    assert s1 is not None
    s1.task.answer = TaskAnswer(answer="step 1 done")

    # Fail link commit after step-2 was enqueued.
    real_persist = manager.runtime_snapshot_coordinator._persist_runtime_state
    link1 = manager.plan_state.plan_step_task_links[step1_task_id]

    def fail_link1_commit(*args, **kwargs):
        if link1.completed_at is not None:
            raise RuntimeError("link commit failed")
        return real_persist(*args, **kwargs)

    monkeypatch.setattr(manager.runtime_snapshot_coordinator, "_persist_runtime_state", fail_link1_commit)
    with pytest.raises(RuntimeError, match="link commit failed"):
        manager.plan_coordinator.merge_plan_step_result_and_continue(step1_task_id, ProgressState.COMPLETED, _ts(3))

    monkeypatch.setattr(manager.runtime_snapshot_coordinator, "_persist_runtime_state", real_persist)
    res1 = manager.plan_coordinator.merge_plan_step_result_and_continue(step1_task_id, ProgressState.COMPLETED, _ts(4))
    assert res1 is not None and res1["next_step_enqueued"] is True

    step2_links = [
        item for item in manager.plan_state.plan_step_task_links.values() if item.step_id == step2_id
    ]
    assert len(step2_links) == 1
    step2_task_id = step2_links[0].step_task_id

    # Now fail step-2 with a repeated tool-error / dependency failure that selects START_ISOLATED_RECOVERY,
    # failing link commit on first pass.
    s2 = manager.get_task_info(step2_task_id)
    assert s2 is not None
    s2.task.errors = ["context window limit exceeded during tool execution"]
    monkeypatch.setattr(
        manager.plan_coordinator,
        "_resolve_plan_step_failure_policy",
        lambda **kwargs: PlanStepFailurePolicy.START_ISOLATED_RECOVERY,
    )
    link2 = manager.plan_state.plan_step_task_links[step2_task_id]

    def fail_link2_commit(*args, **kwargs):
        if link2.completed_at is not None:
            raise RuntimeError("link commit failed")
        return real_persist(*args, **kwargs)

    monkeypatch.setattr(manager.runtime_snapshot_coordinator, "_persist_runtime_state", fail_link2_commit)
    with pytest.raises(RuntimeError, match="link commit failed"):
        manager.plan_coordinator.merge_plan_step_result_and_continue(step2_task_id, ProgressState.FAILED, _ts(5))

    monkeypatch.setattr(manager.runtime_snapshot_coordinator, "_persist_runtime_state", real_persist)
    res2 = manager.plan_coordinator.merge_plan_step_result_and_continue(step2_task_id, ProgressState.FAILED, _ts(6))
    assert res2 is not None and res2["recovery_task_started"] is True
    assert len(manager.plan_state.recovery_links) == 1
    recovery_task_id = next(iter(manager.plan_state.recovery_links))
    assert _count_plan_actions(
        manager, plan_id, PlanActionType.START_ISOLATED_RECOVERY, recovery_task_id=recovery_task_id
    ) == 1


def test_orphan_followup_links_cleaned_on_add_task_error_and_dangling_links_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _make_manager(tmp_path)
    _add_root_task(manager, "root-orphan")
    plan_id, step1_id, step1_task_id = _start_plan_with_steps(
        manager,
        "root-orphan",
        [{"title": "Step 1", "max_attempts": 3}],
    )
    step_info = manager.get_task_info(step1_task_id)
    assert step_info is not None
    step_info.task.errors = ["transient timeout"]

    real_add_task = manager.add_task

    def exploding_add_task(*args, **kwargs):
        raise RuntimeError("snapshot write failed inside add_task")

    monkeypatch.setattr(manager, "add_task", exploding_add_task)
    # Re-bind operations port to use patched add_task.
    object.__setattr__(manager.plan_coordinator.operations, "add_task", exploding_add_task)
    with pytest.raises(RuntimeError, match="snapshot write failed"):
        manager.plan_coordinator.merge_plan_step_result_and_continue(step1_task_id, ProgressState.FAILED, _ts(3))

    # No orphan retry link should remain in plan_step_task_links.
    assert list(manager.plan_state.plan_step_task_links) == [step1_task_id]

    # Also plant a dangling link whose task does not exist in memory or archive:
    # the next retry pass must drop the dangling link and create a real retry task.
    orig_link = manager.plan_state.plan_step_task_links[step1_task_id]
    manager.plan_state.plan_step_task_links["ghost-retry"] = PlanStepTaskLink(
        root_task_id="root-orphan",
        plan_id=plan_id,
        step_id=step1_id,
        step_task_id="ghost-retry",
        created_at=orig_link.created_at,
    )
    manager.plan_state.task_to_plan_id["ghost-retry"] = plan_id

    object.__setattr__(manager.plan_coordinator.operations, "add_task", real_add_task)
    monkeypatch.setattr(manager, "add_task", real_add_task)
    result = manager.plan_coordinator.merge_plan_step_result_and_continue(step1_task_id, ProgressState.FAILED, _ts(4))
    assert result is not None and result["next_step_enqueued"] is True
    assert "ghost-retry" not in manager.plan_state.plan_step_task_links
    assert "ghost-retry" not in manager.plan_state.task_to_plan_id
    real_retries = [
        tid for tid in manager.plan_state.plan_step_task_links if tid != step1_task_id
    ]
    assert len(real_retries) == 1
    assert manager.get_task_info(real_retries[0]) is not None


def test_recovery_merge_resumes_once_and_writes_guidance_with_existing_plan_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _make_manager(tmp_path)
    _add_root_task(manager, "root-rec", state=ProgressState.WAITING)
    plan = manager.plan_coordinator._sync_plan_from_task("root-rec", create=True)
    assert plan is not None
    rec_info = manager.plan_coordinator.start_isolated_recovery_task(
        "root-rec",
        failure_type="tool_loop",
        failure_summary="stuck loop",
        recovery_brief="diagnose loop",
        header=MessageHeader(message_id="msg-rec", timestamp=_ts(2)),
        meta=MessageMeta(msg_correlation_id="corr-rec"),
    )
    assert rec_info is not None
    recovery_task_id = rec_info.task.task_id
    rec_info.task.answer = TaskAnswer(answer="use alternative tool")

    # Plant a bubbled subtask entry with matching details to prove entry_written_by_this_task ignores it.
    root_info = manager.get_task_info("root-rec")
    assert root_info is not None
    root_info.task.execution_history.append(
        TaskHistoryEntry(
            entry_type=TaskHistoryType.SUBTASK_EVENT,
            summary="spoofed child entry",
            details={
                "action": "recovery_result_merged",
                "recovery_task_id": recovery_task_id,
                BUBBLED_ENTRY_ID_KEY: "child-entry-1",
            },
        )
    )

    # Fault right after root moves to PARTIAL, before enqueue_task runs.
    real_enqueue = manager.enqueue_task
    enqueue_calls = {"n": 0}

    def fail_first_enqueue(task_id: str, front: bool = False):
        enqueue_calls["n"] += 1
        if enqueue_calls["n"] == 1:
            raise RuntimeError("enqueue interrupted")
        return real_enqueue(task_id, front=front)

    object.__setattr__(manager.plan_coordinator.operations, "enqueue_task", fail_first_enqueue)
    with pytest.raises(RuntimeError, match="enqueue interrupted"):
        manager.plan_coordinator.merge_recovery_result_and_resume_original(
            recovery_task_id, ProgressState.COMPLETED, _ts(5)
        )

    assert root_info.state == ProgressState.PARTIAL
    assert "root-rec" not in manager.task_state.task_queue
    assert manager.plan_state.recovery_links[recovery_task_id].merged_at is None

    # Pass 2 completes the ACTIVE RESUME_TASK action and enqueues root once.
    object.__setattr__(manager.plan_coordinator.operations, "enqueue_task", real_enqueue)
    res = manager.plan_coordinator.merge_recovery_result_and_resume_original(
        recovery_task_id, ProgressState.COMPLETED, _ts(6)
    )
    assert res is not None and res["resumed"] is True
    assert "root-rec" in manager.task_state.task_queue
    assert _count_plan_actions(
        manager, plan.plan_id, PlanActionType.RECOVERY_RESULT_READY, recovery_task_id=recovery_task_id
    ) == 1
    assert _count_plan_actions(
        manager, plan.plan_id, PlanActionType.RESUME_TASK, recovery_task_id=recovery_task_id
    ) == 1

    # Exactly one own recovery_result_merged history entry was written (bubbled one ignored).
    own_recovery_entries = [
        e for e in root_info.task.execution_history
        if entry_written_by_this_task(e)
        and (e.details or {}).get("action") == "recovery_result_merged"
        and (e.details or {}).get("recovery_task_id") == recovery_task_id
    ]
    assert len(own_recovery_entries) == 1


def test_recovery_merge_rerun_does_not_wake_original_waiting_on_new_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _make_manager(tmp_path)
    _add_root_task(manager, "root-rewait", state=ProgressState.WAITING)
    plan = manager.plan_coordinator._sync_plan_from_task("root-rewait", create=True)
    assert plan is not None
    rec_info = manager.plan_coordinator.start_isolated_recovery_task(
        "root-rewait",
        failure_type="tool_loop",
        failure_summary="stuck loop",
        recovery_brief="diagnose loop",
        header=MessageHeader(message_id="msg-rec2", timestamp=_ts(2)),
        meta=MessageMeta(msg_correlation_id="corr-rec2"),
    )
    assert rec_info is not None
    recovery_task_id = rec_info.task.task_id
    rec_info.task.answer = TaskAnswer(answer="use alternative tool")

    # Fail final link commit after root was resumed.
    real_persist = manager.runtime_snapshot_coordinator._persist_runtime_state
    rlink = manager.plan_state.recovery_links[recovery_task_id]

    def fail_link_commit(*args, **kwargs):
        if rlink.merged_at is not None:
            raise RuntimeError("link commit failed")
        return real_persist(*args, **kwargs)

    monkeypatch.setattr(manager.runtime_snapshot_coordinator, "_persist_runtime_state", fail_link_commit)
    with pytest.raises(RuntimeError, match="link commit failed"):
        manager.plan_coordinator.merge_recovery_result_and_resume_original(
            recovery_task_id, ProgressState.COMPLETED, _ts(5)
        )

    # Original runs and transitions to WAITING on a new wait before pass 2 runs.
    monkeypatch.setattr(manager.runtime_snapshot_coordinator, "_persist_runtime_state", real_persist)
    manager.task_state.task_queue.clear()
    manager.update_main_task_state("root-rewait", ProgressState.IN_PROGRESS, _ts(6))
    manager.update_main_task_state("root-rewait", ProgressState.WAITING, _ts(7))

    res = manager.plan_coordinator.merge_recovery_result_and_resume_original(
        recovery_task_id, ProgressState.COMPLETED, _ts(8)
    )
    assert res is not None
    assert manager.get_task_info("root-rewait").state == ProgressState.WAITING
    assert "root-rewait" not in manager.task_state.task_queue
    assert _count_plan_actions(
        manager, plan.plan_id, PlanActionType.RESUME_TASK, recovery_task_id=recovery_task_id
    ) == 1


def test_completed_plan_step_rerun_does_not_demote_running_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _make_manager(tmp_path)
    _add_root_task(manager, "root-run")
    plan_id, _step1_id, step1_task_id = _start_plan_with_steps(
        manager,
        "root-run",
        [{"title": "Only step"}],
    )
    s1 = manager.get_task_info(step1_task_id)
    assert s1 is not None
    s1.task.answer = TaskAnswer(answer="all done")

    # Fail the final link commit after root was resumed to PARTIAL + enqueued.
    real_persist = manager.runtime_snapshot_coordinator._persist_runtime_state

    def fail_once(*args, **kwargs):
        raise RuntimeError("link commit failed")

    monkeypatch.setattr(manager.runtime_snapshot_coordinator, "_persist_runtime_state", fail_once)
    with pytest.raises(RuntimeError, match="link commit failed"):
        manager.plan_coordinator.merge_plan_step_result_and_continue(step1_task_id, ProgressState.COMPLETED, _ts(3))

    monkeypatch.setattr(manager.runtime_snapshot_coordinator, "_persist_runtime_state", real_persist)
    # Simulate root already picked up and running IN_PROGRESS before retry pass runs.
    manager.task_state.task_queue.clear()
    manager.update_main_task_state("root-run", ProgressState.IN_PROGRESS, _ts(4))

    res = manager.plan_coordinator.merge_plan_step_result_and_continue(step1_task_id, ProgressState.COMPLETED, _ts(5))
    assert res is not None
    assert manager.get_task_info("root-run").state == ProgressState.IN_PROGRESS
    assert "root-run" not in manager.task_state.task_queue
    assert _count_plan_actions(
        manager, plan_id, PlanActionType.RESUME_TASK, related_task_id=step1_task_id
    ) == 1


def test_plan_execution_active_treats_missing_step_task_as_stalled(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path)
    _add_root_task(manager, "root-stalled")
    plan_id, _step1_id, step1_task_id = _start_plan_with_steps(
        manager,
        "root-stalled",
        [{"title": "Step 1"}],
    )
    plan = manager.plan_coordinator.get_plan(plan_id)
    assert plan is not None
    assert plan_execution_active(plan, "root-stalled", active_task_ids=manager.task_state.tasks) is True
    assert manager.plan_coordinator.is_plan_execution_root_active("root-stalled") is True

    # If the step task vanished from active tasks (e.g. forced archive), execution is no longer active.
    assert plan_execution_active(plan, "root-stalled", active_task_ids={"root-stalled"}) is False
    manager.remove_task(step1_task_id)
    assert manager.plan_coordinator.is_plan_execution_root_active("root-stalled") is False


def test_review_objective_after_task_terminal_deduplicates_and_reraises_save_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _make_manager(tmp_path)
    task = _add_root_task(manager, "obj-task")
    objective = manager.objective_coordinator.create_objective(
        title="Ship reliably",
        desired_outcome="Done",
        why="Reliability",
        task_id=task.task_id,
    )
    assert objective is not None

    first = manager.objective_coordinator.review_objective_after_task_terminal(
        task.task_id,
        ProgressState.FAILED,
        objective_id=objective.objective_id,
        timestamp=_ts(10),
        summary="failed once",
    )
    assert first is not None
    review_events_after_first = [
        e for e in first.event_log if e.event_type == ObjectiveEventType.REVIEW_COMPLETED
    ]
    assert len(review_events_after_first) == 1

    # Second call for the same task_id must be a store-level no-op even on an open Objective.
    second = manager.objective_coordinator.review_objective_after_task_terminal(
        task.task_id,
        ProgressState.FAILED,
        objective_id=objective.objective_id,
        timestamp=_ts(11),
        summary="failed again",
    )
    assert second is not None
    review_events_after_second = [
        e for e in second.event_log if e.event_type == ObjectiveEventType.REVIEW_COMPLETED
    ]
    assert len(review_events_after_second) == 1

    # A second task on the same objective raises ObjectiveSaveFailed when persistence fails.
    task2 = _add_root_task(manager, "obj-task-2")
    manager.objective_coordinator.link_incoming_task_to_objective(
        task2.task_id, objective.objective_id
    )

    def broken_commit(*args, **kwargs):
        raise ObjectiveSaveFailed(objective.objective_id)

    monkeypatch.setattr(manager.objective_coordinator, "_commit_change", broken_commit)
    with pytest.raises(ObjectiveSaveFailed):
        manager.objective_coordinator.review_objective_after_task_terminal(
            task2.task_id,
            ProgressState.FAILED,
            objective_id=objective.objective_id,
            timestamp=_ts(12),
            summary="save failed",
        )


def test_task_manager_tracking_activity_event_id_and_unfinished_checks(tmp_path: Path) -> None:
    emitted: list[dict[str, Any]] = []
    manager = _make_manager(tmp_path, name="test_tm_helpers")
    manager.set_activity_emitter(lambda **kwargs: emitted.append(kwargs))
    _add_root_task(manager, "t-track", state=ProgressState.IN_PROGRESS)
    manager.execution_state.terminalization_records["t-track"] = TaskTerminalizationRecord(
        task_id="t-track",
        terminal_state=ProgressState.FAILED,
        reason="err",
    )
    manager.update_main_task_state("t-track", ProgressState.FAILED, _ts(2))
    assert TerminalEffect.TRACKING_AND_CALLBACKS in (
        manager.execution_state.terminalization_records["t-track"].completed_effects
    )

    # Terminal task with a pending terminalization record still counts as unfinished local work.
    assert manager.has_unfinished_local_tasks() is True
    manager.execution_state.terminalization_records.pop("t-track")
    assert manager.has_unfinished_local_tasks() is False

    # activity_event_id is forwarded only when provided.
    manager._emit_activity(
        activity_type=TaskActivityType.FAILED,
        stage=TaskActivityStage.FAILED,
        summary="Failed",
        task_id="t-track",
        activity_event_id="term:t-track:failed",
    )
    manager._emit_activity(
        activity_type=TaskActivityType.FAILED,
        stage=TaskActivityStage.FAILED,
        summary="Failed without id",
        task_id="t-track",
    )
    assert emitted[-2]["activity_event_id"] == "term:t-track:failed"
    assert "activity_event_id" not in emitted[-1]

    # has_pending_plan_or_recovery_children detects active unmerged step/recovery children.
    _add_root_task(manager, "root-children")
    assert manager.plan_coordinator.has_pending_plan_or_recovery_children("root-children") is False
    _, _, step_task_id = _start_plan_with_steps(
        manager, "root-children", [{"title": "Child step"}]
    )
    assert manager.plan_coordinator.has_pending_plan_or_recovery_children("root-children") is True
    manager.plan_state.plan_step_task_links[step_task_id].completed_at = _ts(9)
    assert manager.plan_coordinator.has_pending_plan_or_recovery_children("root-children") is False


def test_entry_written_by_this_task_and_non_terminalization_record_plan_action_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    own = TaskHistoryEntry(
        entry_type=TaskHistoryType.PLAN_EVENT,
        summary="own",
        details={"event": "plan_merged"},
    )
    bubbled_flag = TaskHistoryEntry(
        entry_type=TaskHistoryType.PLAN_EVENT,
        summary="bubbled",
        details={"event": "plan_merged", BUBBLED_ENTRY_ID_KEY: "e1"},
    )
    subtask_event = TaskHistoryEntry(
        entry_type=TaskHistoryType.SUBTASK_EVENT,
        summary="subtask",
        details={"event": "plan_merged"},
    )
    assert entry_written_by_this_task(own) is True
    assert entry_written_by_this_task(own, events="plan_merged") is True
    assert entry_written_by_this_task(own, events="other") is False
    assert entry_written_by_this_task(bubbled_flag) is False
    assert entry_written_by_this_task(subtask_event) is False

    # Non-terminalization callers of record_plan_action still get None on plan save fault.
    manager = _make_manager(tmp_path)
    _add_root_task(manager, "root-rpa")
    manager.plan_coordinator._sync_plan_from_task("root-rpa", create=True)
    monkeypatch.setattr(
        manager.plan_repository,
        "save_plan",
        lambda _plan: (_ for _ in ()).throw(RuntimeError("db error")),
    )
    assert (
        manager.plan_coordinator.record_plan_action(
            "root-rpa",
            PlanActionType.USER_NOTICE,
            "notice",
        )
        is None
    )


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _manager_named(tmp_path: Path, name: str) -> TaskManager:
    mgr = TaskManager(db_path=str(tmp_path / f"{name}.db"))
    mgr.set_owner_identity("agent-1", "Manager", "team", TEAM_ARCHITECT_AGENT_TYPE)
    return mgr


def _add_plain_root(mgr: TaskManager, task_id: str) -> None:
    assert mgr.add_task(
        Task(
            task_id=task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement=f"Goal {task_id}",
        ),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(conversation_id=f"conv-{task_id}"),
        owner_person_id=None,
    )


def test_save_completed_task_isolates_plan_sync_propagates_archive_error_and_handles_post_forget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """_save_completed_task never lets plan sync block archiving, propagates archive write errors, and handles post-forget persist."""
    mgr = _manager_named(tmp_path, "archive_rel")
    _add_plain_root(mgr, "t-sync-err")
    _add_plain_root(mgr, "t-arch-err")
    _add_plain_root(mgr, "t-post-err")
    _add_plain_root(mgr, "t-custody")

    # 1. Plan sync error does not block archiving.
    monkeypatch.setattr(
        mgr.plan_coordinator,
        "_sync_plan_from_task",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("plan db down")),
    )
    with caplog.at_level(logging.WARNING):
        mgr._save_completed_task("t-sync-err", ProgressState.FAILED)
    assert mgr.get_task_info("t-sync-err") is None
    assert mgr.get_task_from_db("t-sync-err") is not None
    assert "event=plan_sync_before_archive_failed" in caplog.text

    monkeypatch.undo()

    # 2. Archive write error propagates and leaves the task in memory for retry.
    orig_save = mgr.task_archive_repository.save_completed_task
    calls = {"n": 0}

    def fail_archive_once(*args: Any, **kwargs: Any) -> Any:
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
    orig_persist = mgr.runtime_snapshot_coordinator._persist_runtime_state
    monkeypatch.setattr(
        mgr.runtime_snapshot_coordinator,
        "_persist_runtime_state",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("snapshot busy")),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        mgr._save_completed_task("t-post-err", ProgressState.FAILED)
    assert mgr.get_task_info("t-post-err") is None
    assert mgr.get_task_from_db("t-post-err") is not None
    assert "event=post_archive_snapshot_persist_failed" in caplog.text

    # 4. RuntimeCustodyLost during post-archive remove_task still propagates.
    monkeypatch.setattr(
        mgr.runtime_snapshot_coordinator,
        "_persist_runtime_state",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            RuntimeCustodyLost("custody lost", store=CustodyStore.TASK_RUNTIME)
        ),
    )
    with pytest.raises(RuntimeCustodyLost):
        mgr._save_completed_task("t-custody", ProgressState.FAILED)
    monkeypatch.setattr(mgr.runtime_snapshot_coordinator, "_persist_runtime_state", orig_persist)

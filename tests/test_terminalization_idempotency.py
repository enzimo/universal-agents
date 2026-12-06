"""Store-level idempotency tests for plan, recovery, objective, and task terminalization effects."""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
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
    ExecutionPlanItemStatus,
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
    plan = manager.get_plan(plan_id)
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
        manager.merge_plan_step_result_and_continue(step1_task_id, ProgressState.FAILED, _ts(3))

    # Link was rolled back to active/uncompleted so retry pass runs again.
    assert link.completed_at is None
    assert link.status == "active"

    # Re-run with persistence restored: must reuse the already-created retry task and actions.
    monkeypatch.setattr(manager.runtime_snapshot_coordinator, "_persist_runtime_state", real_persist)
    result = manager.merge_plan_step_result_and_continue(step1_task_id, ProgressState.FAILED, _ts(4))
    assert result is not None
    assert result["next_step_enqueued"] is True
    assert link.completed_at == _ts(4)

    # Calling a third time is a clean no-op.
    assert manager.merge_plan_step_result_and_continue(step1_task_id, ProgressState.FAILED, _ts(5)) is None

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


def test_plan_step_retry_recovers_from_split_write_between_add_task_and_save_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _make_manager(tmp_path)
    _add_root_task(manager, "root-split")
    plan_id, step1_id, step1_task_id = _start_plan_with_steps(
        manager,
        "root-split",
        [{"title": "Fetch data", "max_attempts": 3}],
    )
    step_info = manager.get_task_info(step1_task_id)
    assert step_info is not None
    step_info.task.errors = ["transient timeout failure"]

    real_save_plan = manager.plan_coordinator._save_plan
    failed_once = {"done": False}

    def fail_on_retry_enqueue_save(plan):
        step = next(s for s in plan.plan_steps if s.step_id == step1_id)
        if (
            not failed_once["done"]
            and step.status == ExecutionPlanItemStatus.IN_PROGRESS
            and step.current_step_task_id
            and step.current_step_task_id != step1_task_id
        ):
            failed_once["done"] = True
            return False
        return real_save_plan(plan)

    monkeypatch.setattr(manager.plan_coordinator, "_save_plan", fail_on_retry_enqueue_save)
    with pytest.raises(RuntimeError, match="enqueue_plan_step_task"):
        manager.merge_plan_step_result_and_continue(step1_task_id, ProgressState.FAILED, _ts(3))

    # The retry task already exists in memory/snapshot, though the plan didn't save it yet.
    step_links = [
        item for item in manager.plan_state.plan_step_task_links.values() if item.step_id == step1_id
    ]
    assert len(step_links) == 2
    retry_task_id = [item.step_task_id for item in step_links if item.step_task_id != step1_task_id][0]

    monkeypatch.setattr(manager.plan_coordinator, "_save_plan", real_save_plan)
    result = manager.merge_plan_step_result_and_continue(step1_task_id, ProgressState.FAILED, _ts(4))
    assert result is not None
    assert result["next_step_enqueued"] is True

    # Must sync the existing retry task into the plan instead of spawning a third task.
    step_links_after = [
        item for item in manager.plan_state.plan_step_task_links.values() if item.step_id == step1_id
    ]
    assert len(step_links_after) == 2
    plan = manager.get_plan(plan_id)
    assert plan is not None
    step = next(s for s in plan.plan_steps if s.step_id == step1_id)
    assert retry_task_id in step.step_task_ids
    assert _count_plan_actions(manager, plan_id, PlanActionType.PLAN_STEP_STARTED, related_task_id=retry_task_id) == 1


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
    plan_obj = manager.get_plan(plan_id)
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
        manager.merge_plan_step_result_and_continue(step1_task_id, ProgressState.COMPLETED, _ts(3))

    monkeypatch.setattr(manager.runtime_snapshot_coordinator, "_persist_runtime_state", real_persist)
    res1 = manager.merge_plan_step_result_and_continue(step1_task_id, ProgressState.COMPLETED, _ts(4))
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
        manager.merge_plan_step_result_and_continue(step2_task_id, ProgressState.FAILED, _ts(5))

    monkeypatch.setattr(manager.runtime_snapshot_coordinator, "_persist_runtime_state", real_persist)
    res2 = manager.merge_plan_step_result_and_continue(step2_task_id, ProgressState.FAILED, _ts(6))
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
        manager.merge_plan_step_result_and_continue(step1_task_id, ProgressState.FAILED, _ts(3))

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
    result = manager.merge_plan_step_result_and_continue(step1_task_id, ProgressState.FAILED, _ts(4))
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
        manager.merge_recovery_result_and_resume_original(
            recovery_task_id, ProgressState.COMPLETED, _ts(5)
        )

    assert root_info.state == ProgressState.PARTIAL
    assert "root-rec" not in manager.task_state.task_queue
    assert manager.plan_state.recovery_links[recovery_task_id].merged_at is None

    # Pass 2 completes the ACTIVE RESUME_TASK action and enqueues root once.
    object.__setattr__(manager.plan_coordinator.operations, "enqueue_task", real_enqueue)
    res = manager.merge_recovery_result_and_resume_original(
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
        manager.merge_recovery_result_and_resume_original(
            recovery_task_id, ProgressState.COMPLETED, _ts(5)
        )

    # Original runs and transitions to WAITING on a new wait before pass 2 runs.
    monkeypatch.setattr(manager.runtime_snapshot_coordinator, "_persist_runtime_state", real_persist)
    manager.task_state.task_queue.clear()
    manager.update_main_task_state("root-rewait", ProgressState.IN_PROGRESS, _ts(6))
    manager.update_main_task_state("root-rewait", ProgressState.WAITING, _ts(7))

    res = manager.merge_recovery_result_and_resume_original(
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
        manager.merge_plan_step_result_and_continue(step1_task_id, ProgressState.COMPLETED, _ts(3))

    monkeypatch.setattr(manager.runtime_snapshot_coordinator, "_persist_runtime_state", real_persist)
    # Simulate root already picked up and running IN_PROGRESS before retry pass runs.
    manager.task_state.task_queue.clear()
    manager.update_main_task_state("root-run", ProgressState.IN_PROGRESS, _ts(4))

    res = manager.merge_plan_step_result_and_continue(step1_task_id, ProgressState.COMPLETED, _ts(5))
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
    plan = manager.get_plan(plan_id)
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

    first = manager.review_objective_after_task_terminal(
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
    second = manager.review_objective_after_task_terminal(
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
        manager.review_objective_after_task_terminal(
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


def test_c10_plan_step_replan_and_recovery_fallback_reruns_do_not_demote_running_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RESUME_ROOT_FOR_REPLAN and START_ISOLATED_RECOVERY fallback never demote a running root on re-run."""
    # Variant 1: RESUME_ROOT_FOR_REPLAN (max attempts already reached -> no retry).
    mgr1 = _manager_named(tmp_path, "c10_replan")
    _add_plain_root(mgr1, "root-replan")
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
    ts = _iso_now()
    mgr1.get_task_info(step1).task.errors = ["permission denied"]
    mgr1.get_task_info(step1).update_state(ProgressState.FAILED, ts)

    pc1 = mgr1.plan_coordinator
    orig1 = pc1._commit_plan_step_link
    c1 = {"n": 0}

    def flaky1(link: Any, status: Any, t: Any) -> Any:
        c1["n"] += 1
        if c1["n"] == 1:
            raise RuntimeError("persist down replan")
        return orig1(link, status, t)

    pc1._commit_plan_step_link = flaky1
    with pytest.raises(RuntimeError, match="persist down replan"):
        mgr1.merge_plan_step_result_and_continue(step1, ProgressState.FAILED, ts)

    mgr1.task_state.task_queue.remove("root-replan")
    mgr1.update_main_task_state("root-replan", ProgressState.IN_PROGRESS, _iso_now())
    res1 = mgr1.merge_plan_step_result_and_continue(step1, ProgressState.FAILED, _iso_now())
    assert res1 is not None
    assert res1["failure_policy"] == PlanStepFailurePolicy.RESUME_ROOT_FOR_REPLAN.value
    assert res1["root_resumed"] is True
    assert mgr1.get_task_info("root-replan").state == ProgressState.IN_PROGRESS
    assert "root-replan" not in mgr1.task_state.task_queue

    # Variant 2: START_ISOLATED_RECOVERY falls back to resuming root on pass 1; pass 2 must not start recovery or demote root.
    mgr2 = _manager_named(tmp_path, "c10_fallback")
    _add_plain_root(mgr2, "root-fb")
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

    def fail_recovery_start_first(*args: Any, **kwargs: Any) -> Any:
        start_calls["n"] += 1
        if start_calls["n"] == 1:
            return None
        return orig_start(*args, **kwargs)

    monkeypatch.setattr(
        mgr2.plan_coordinator,
        "_start_isolated_recovery_for_plan_step_failure",
        fail_recovery_start_first,
    )
    pc2 = mgr2.plan_coordinator
    orig2 = pc2._commit_plan_step_link
    c2 = {"n": 0}

    def flaky2(link: Any, status: Any, t: Any) -> Any:
        c2["n"] += 1
        if c2["n"] == 1:
            raise RuntimeError("persist down fallback")
        return orig2(link, status, t)

    pc2._commit_plan_step_link = flaky2
    with pytest.raises(RuntimeError, match="persist down fallback"):
        mgr2.merge_plan_step_result_and_continue(step2, ProgressState.FAILED, ts)

    mgr2.task_state.task_queue.remove("root-fb")
    mgr2.update_main_task_state("root-fb", ProgressState.IN_PROGRESS, _iso_now())
    res2 = mgr2.merge_plan_step_result_and_continue(step2, ProgressState.FAILED, _iso_now())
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
    """_resume_checkpointed_plan_root (yield path) never demotes a running root on re-run."""
    mgr = _manager_named(tmp_path, "c10_ckpt")
    _add_plain_root(mgr, "root-ckpt")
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
    ts = _iso_now()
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

    def flaky(link: Any, status: Any, t: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("persist down yield")
        return orig(link, status, t)

    pc._commit_plan_step_link = flaky
    with pytest.raises(RuntimeError, match="persist down yield"):
        mgr.merge_plan_step_result_and_continue(step1, ProgressState.COMPLETED, ts)

    mgr.task_state.task_queue.remove("root-ckpt")
    mgr.update_main_task_state("root-ckpt", ProgressState.IN_PROGRESS, _iso_now())
    res = mgr.merge_plan_step_result_and_continue(step1, ProgressState.COMPLETED, _iso_now())
    assert res is not None
    assert res["resumed_root"] is True
    assert mgr.get_task_info("root-ckpt").state == ProgressState.IN_PROGRESS
    assert "root-ckpt" not in mgr.task_state.task_queue


def test_yield_merge_rerun_with_active_resume_preserves_new_active_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Re-running a yield merge with an ACTIVE RESUME_TASK must not clear a newer active_execution_task_id."""
    mgr = _manager_named(tmp_path, "c12_ckpt_active_clear")
    _add_plain_root(mgr, "root-ckpt")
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
    ts = _iso_now()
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

    def flaky(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("status save down")
        return orig(*args, **kwargs)

    pc._update_plan_action_status = flaky
    with pytest.raises(RuntimeError, match="status save down"):
        mgr.merge_plan_step_result_and_continue(step1, ProgressState.COMPLETED, ts)

    mgr.task_state.task_queue.remove("root-ckpt")
    mgr.update_main_task_state("root-ckpt", ProgressState.IN_PROGRESS, _iso_now())
    updated_plan = mgr.get_plan(plan.plan_id)
    assert updated_plan is not None
    updated_plan.active_execution_task_id = "root-ckpt"
    assert pc._save_plan(updated_plan)

    res = mgr.merge_plan_step_result_and_continue(step1, ProgressState.COMPLETED, _iso_now())
    assert res is not None
    assert res["resumed_root"] is True
    assert mgr.get_plan(plan.plan_id).active_execution_task_id == "root-ckpt"


def test_yield_merge_rerun_does_not_reset_restarted_plan_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Re-running a yield merge after the next work session restarted the step keeps it IN_PROGRESS."""
    mgr = _manager_named(tmp_path, "c12_ckpt_restarted_step")
    _add_plain_root(mgr, "root-ckpt")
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
    ts = _iso_now()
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

    def flaky(link: Any, status: Any, t: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("persist down yield")
        return orig(link, status, t)

    pc._commit_plan_step_link = flaky
    with pytest.raises(RuntimeError, match="persist down yield"):
        mgr.merge_plan_step_result_and_continue(step1, ProgressState.COMPLETED, ts)

    mgr.task_state.task_queue.remove("root-ckpt")
    mgr.update_main_task_state("root-ckpt", ProgressState.IN_PROGRESS, _iso_now())
    new_info = mgr._enqueue_next_plan_step_task(
        mgr.get_plan(plan.plan_id),
        root_task_info=mgr.get_task_info("root-ckpt"),
        timestamp=_iso_now(),
    )
    assert new_info is not None
    new_step_task = new_info.task.task_id

    res = mgr.merge_plan_step_result_and_continue(step1, ProgressState.COMPLETED, _iso_now())
    assert res is not None
    step_after = mgr.get_plan(plan.plan_id).plan_steps[0]
    assert step_after.status == ExecutionPlanItemStatus.IN_PROGRESS
    assert step_after.current_step_task_id == new_step_task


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
        mgr,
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
    orig_persist = mgr._persist_runtime_state
    monkeypatch.setattr(
        mgr,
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
        mgr,
        "_persist_runtime_state",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            RuntimeCustodyLost("custody lost", store=CustodyStore.TASK_RUNTIME)
        ),
    )
    with pytest.raises(RuntimeCustodyLost):
        mgr._save_completed_task("t-custody", ProgressState.FAILED)
    monkeypatch.setattr(mgr, "_persist_runtime_state", orig_persist)


def test_f1_orphan_retry_link_on_add_task_snapshot_fault_does_not_strand_root(
    tmp_path: Path,
) -> None:
    """A snapshot-save fault inside add_task rolls back the retry link so Pass 2 creates a real retry task."""
    db_path = str(tmp_path / "f1_orphan_retry.db")
    mgr = TaskManager(db_path=db_path)
    mgr.set_owner_identity("agent-1", "Manager", "team", TEAM_ARCHITECT_AGENT_TYPE)
    _add_plain_root(mgr, "root")
    plan = mgr.activate_plan_execution(
        "root",
        steps=[{"title": "Step A", "objective": "Do A"}],
        final_review=False,
    )
    assert plan is not None
    step1 = plan.plan_steps[0].current_step_task_id
    assert step1 is not None
    mgr.update_main_task_state("root", ProgressState.WAITING, _iso_now())

    orig_add = mgr.add_task
    store = mgr.runtime_state_store
    orig_save = store.save_task_runtime
    armed = {"value": True}

    def add_task_with_snapshot_fault(task: Any, *args: Any, **kwargs: Any) -> Any:
        if armed["value"] and task.task_id != step1:
            armed["value"] = False

            def fail_save_once(*s_args: Any, **s_kwargs: Any) -> Any:
                store.save_task_runtime = orig_save
                raise RuntimeError("snapshot write failed (sqlite busy)")

            store.save_task_runtime = fail_save_once
        return orig_add(task, *args, **kwargs)

    mgr.add_task = add_task_with_snapshot_fault
    mgr.plan_coordinator.operations = replace(
        mgr.plan_coordinator.operations, add_task=add_task_with_snapshot_fault
    )

    with pytest.raises(RuntimeError, match="snapshot write failed"):
        mgr.fail_task(step1, "boom", _iso_now())

    # Pass 1 rolled back the orphan link and mappings when add_task raised.
    extra_links = [tid for tid in mgr.plan_state.plan_step_task_links if tid != step1]
    assert extra_links == []

    # Pass 2 creates a real retry task, updates the plan, and archives step1.
    res = mgr.finish_task_terminalization(step1, timestamp=_iso_now(), spaced_pass=False)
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
    mgr2.set_owner_identity("agent-1", "Manager", "team", TEAM_ARCHITECT_AGENT_TYPE)
    assert mgr2.restore_runtime_state() is not None
    assert mgr2.get_task_info(retry_id) is not None
    assert retry_id in mgr2.task_state.task_queue
    assert mgr2.get_task_info("root").state == ProgressState.WAITING


@pytest.mark.parametrize("variant", ["next_step", "recovery"])
def test_f1_orphan_followup_variants_next_step_and_isolated_recovery(
    tmp_path: Path, variant: str
) -> None:
    """Snapshot-save fault inside follow-up add_task works cleanly for next-step (COMPLETED) and isolated recovery."""
    db_path = str(tmp_path / f"f1_{variant}.db")
    mgr = TaskManager(db_path=db_path)
    mgr.set_owner_identity("agent-1", "Manager", "team", TEAM_ARCHITECT_AGENT_TYPE)
    _add_plain_root(mgr, "root")
    plan = mgr.activate_plan_execution(
        "root",
        steps=[{"title": "A", "objective": "a"}, {"title": "B", "objective": "b"}],
        final_review=False,
    )
    assert plan is not None
    tid = plan.plan_steps[0].current_step_task_id
    assert tid is not None
    mgr.update_main_task_state("root", ProgressState.WAITING, _iso_now())
    if variant == "recovery":
        mgr.get_task_info(tid).task.errors = ["context window exceeded"]

    store = mgr.runtime_state_store
    orig_save = store.save_task_runtime
    orig_add = mgr.add_task
    armed = {"value": True}

    def add_spy(task: Any, *args: Any, **kwargs: Any) -> Any:
        if armed["value"] and task.task_id != tid:
            armed["value"] = False

            def fail_save_once(*s_args: Any, **s_kwargs: Any) -> Any:
                store.save_task_runtime = orig_save
                raise RuntimeError("snapshot write failed")

            store.save_task_runtime = fail_save_once
        return orig_add(task, *args, **kwargs)

    mgr.add_task = add_spy
    mgr.plan_coordinator.operations = replace(mgr.plan_coordinator.operations, add_task=add_spy)

    with pytest.raises(RuntimeError, match="snapshot write failed"):
        if variant == "next_step":
            mgr.complete_task(tid, _iso_now())
        else:
            mgr.fail_task(tid, "boom", _iso_now())

    res = mgr.finish_task_terminalization(tid, timestamp=_iso_now(), spaced_pass=False)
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


def test_f7_plan_save_fault_in_retry_and_recovery_is_caught_by_engine_and_repaired_on_pass_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """plan_repository.save_plan fault inside _enqueue_plan_step_task or record_plan_action raises into engine and repairs on Pass 2."""
    # Part 1: RETRY_STEP save_plan fault inside _enqueue_plan_step_task (max_attempts=2 must not be exceeded).
    mgr = _manager_named(tmp_path, "f7_retry_save")
    _add_plain_root(mgr, "root")
    plan = mgr.activate_plan_execution(
        "root",
        steps=[{"title": "Flaky step", "objective": "Try twice", "max_attempts": 2}],
        final_review=False,
    )
    assert plan is not None
    step1 = plan.plan_steps[0].current_step_task_id
    assert step1 is not None
    mgr.update_main_task_state("root", ProgressState.WAITING, _iso_now())

    orig_save = mgr.plan_repository.save_plan
    faulted = {"done": False}

    def fail_retry_plan_save(plan_record: Any) -> Any:
        if not faulted["done"] and len(plan_record.plan_steps[0].step_task_ids) >= 2:
            faulted["done"] = True
            raise RuntimeError("plan store write failed")
        return orig_save(plan_record)

    monkeypatch.setattr(mgr.plan_repository, "save_plan", fail_retry_plan_save)

    with pytest.raises(RuntimeError, match="Failed to persist plan"):
        mgr.fail_task(step1, "boom 1", _iso_now())
    assert faulted["done"] is True
    assert mgr.get_task_info(step1) is not None
    assert step1 in mgr.execution_state.terminalization_records

    # Pass 2 syncs the existing retry task into the stored plan and archives step1.
    res = mgr.finish_task_terminalization(step1, timestamp=_iso_now(), spaced_pass=False)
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

    # Failing the retry task (attempt 2 of max_attempts=2) must NOT create a 3rd retry.
    assert mgr.fail_task(retry_id, "boom 2", _iso_now()) is True
    final_plan = mgr.get_plan(plan.plan_id)
    assert final_plan is not None
    assert final_plan.plan_steps[0].attempt_count == 2
    assert len(final_plan.plan_steps[0].step_task_ids) == 2

    # Part 2: plan_repository.save_plan fault inside record_plan_action during start_isolated_recovery_task.
    mgr_rec = _manager_named(tmp_path, "f7_rec_save")
    _add_plain_root(mgr_rec, "root-rec")
    plan_rec = mgr_rec.activate_plan_execution(
        "root-rec",
        steps=[{"title": "Recoverable", "objective": "Context overflow"}],
        final_review=False,
    )
    assert plan_rec is not None
    step_rec = plan_rec.plan_steps[0].current_step_task_id
    assert step_rec is not None
    mgr_rec.get_task_info(step_rec).task.errors = ["context window exceeded"]
    mgr_rec.update_main_task_state("root-rec", ProgressState.WAITING, _iso_now())

    orig_save_rec = mgr_rec.plan_repository.save_plan
    rec_faulted = {"done": False}

    def fail_recovery_action_save(plan_record: Any) -> Any:
        if not rec_faulted["done"] and any(
            a.action_type == PlanActionType.START_ISOLATED_RECOVERY
            for a in plan_record.plan_actions
        ):
            rec_faulted["done"] = True
            raise RuntimeError("plan store busy on recovery action")
        return orig_save_rec(plan_record)

    monkeypatch.setattr(mgr_rec.plan_repository, "save_plan", fail_recovery_action_save)
    with pytest.raises(RuntimeError, match="Failed to persist plan"):
        mgr_rec.fail_task(step_rec, "context full", _iso_now())
    assert rec_faulted["done"] is True
    assert mgr_rec.get_task_info(step_rec) is not None

    res_rec = mgr_rec.finish_task_terminalization(step_rec, timestamp=_iso_now(), spaced_pass=False)
    assert res_rec is not None and res_rec.archived is True
    stored_rec = mgr_rec.get_plan(plan_rec.plan_id)
    assert stored_rec is not None
    rec_actions = [
        a for a in stored_rec.plan_actions if a.action_type == PlanActionType.START_ISOLATED_RECOVERY
    ]
    assert len(rec_actions) == 1
    assert len(mgr_rec.plan_state.recovery_links) == 1

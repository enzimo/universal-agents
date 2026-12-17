from __future__ import annotations

import logging
from pathlib import Path

import pytest

from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import ExecutionPlanItemStatus, MessageMetaType, ObjectiveCompletionPolicy, ObjectiveCriterionStatus, ObjectiveEventType, ObjectiveHorizon, ObjectiveStatus, PlanStatus
from storage.config import resolve_storage_settings
from storage.objective_repository import ObjectiveView
from storage.sqlite_connection import connect_sqlite


def _task_manager(tmp_path: Path, manager_type: type[TaskManager] = TaskManager) -> TaskManager:
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": "runtime/task_history.db"}},
        base_dir=str(tmp_path),
    )
    manager = manager_type(
        db_path=settings.sqlite_path,
        logger=logging.getLogger("test_objective_primitive"),
        storage_settings=settings,
    )
    manager.set_owner_identity(
        agent_id="manager_agent",
        agent_name="Manager",
        team_id="team_1",
        named_agent_type="TeamArchitect",
    )
    return manager


def _reconciliation_archive(db_path: str) -> list[tuple] | None:
    """The owner-scope archive's rows, or None when the table does not exist.

    A new database has none until something is archived; one an earlier release
    created already has the table (scripts/run_tests.sh upgrade).
    """

    with connect_sqlite(db_path) as conn:
        if not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='durable_owner_scope_reconciliation_archive'"
        ).fetchone():
            return None
        return conn.execute("SELECT * FROM durable_owner_scope_reconciliation_archive ORDER BY archive_id").fetchall()


def _add_root_task(manager: TaskManager, task_id: str = "task_root") -> Task:
    task = Task(
        task_id=task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Track a demand that may outlive a single task.",
    )
    assert manager.add_task(
        task,
        MessageHeader(from_agent_id="user", agent_signature=""),
        MessageMeta(from_agent_name="user", conversation_id="conversation_1"),
        owner_person_id=None,
    )
    return task


def test_create_objective_promotes_task_and_creates_initial_plan(tmp_path: Path) -> None:
    manager = _task_manager(tmp_path)
    task = _add_root_task(manager)

    objective = manager.objective_coordinator.create_objective(
        task_id=task.task_id,
        title="Maintain weekly research coverage",
        desired_outcome="A durable stream of research updates is maintained.",
        why="The demand is recurring and cannot be represented by one task result.",
        horizon=ObjectiveHorizon.RECURRING,
        success_criteria=["The recurring review stays active."],
    )

    assert objective is not None
    assert objective.current_plan_id is not None
    assert manager.plan_coordinator.get_task_plan_id(task.task_id) == objective.current_plan_id
    assert manager.objective_coordinator.get_task_objective_id(task.task_id) == objective.objective_id
    assert manager.objective_coordinator.get_objective(objective.objective_id).related_task_ids == [task.task_id]
    assert task.execution_history[-1].objective_id == objective.objective_id
    plan = manager.plan_coordinator.get_plan(objective.current_plan_id)
    assert plan is not None
    assert plan.objective_id == objective.objective_id
    assert plan.root_task_id == task.task_id
    # The task works for no person, so this is a team Objective.
    assert manager.objective_coordinator.list_objectives(view=ObjectiveView(person_id=None))[0].objective_id == objective.objective_id


def test_replacement_manager_adopts_durable_objective_and_plan_scope(
    tmp_path: Path,
) -> None:
    original = _task_manager(tmp_path)
    task = _add_root_task(original)
    objective = original.objective_coordinator.create_objective(
        task_id=task.task_id,
        title="Survive manager replacement",
        desired_outcome="The replacement manager continues the durable work.",
        why="Process ids are not durable ownership identities.",
        horizon=ObjectiveHorizon.LONG_HORIZON,
    )
    assert objective is not None
    assert objective.current_plan_id is not None

    settings = original.storage_settings
    replacement = TaskManager(
        db_path=settings.sqlite_path,
        logger=logging.getLogger("test_objective_replacement_manager"),
        storage_settings=settings,
    )
    replacement.set_owner_identity(
        agent_id="manager_replacement",
        agent_name="Replacement Manager",
        team_id="team_1",
        named_agent_type="TeamArchitect",
    )

    restored_objective = replacement.objective_coordinator.get_objective(objective.objective_id)
    restored_plan = replacement.plan_coordinator.get_plan(objective.current_plan_id)
    assert replacement.durable_manager_scope_id() == (
        "manager_scope:team_1:TeamArchitect"
    )
    assert restored_objective is not None
    assert restored_objective.owner_agent_id == replacement.durable_manager_scope_id()
    assert restored_plan is not None
    assert restored_plan.owner_agent_id == replacement.durable_manager_scope_id()


def test_objective_completion_policies_are_enforced(tmp_path: Path) -> None:
    manager = _task_manager(tmp_path)
    task = _add_root_task(manager)
    objective = manager.objective_coordinator.create_objective(
        task_id=task.task_id,
        title="Confirm before closing",
        desired_outcome="The user confirms the objective is complete.",
        why="The manager cannot know the final acceptance condition alone.",
        horizon=ObjectiveHorizon.FINITE,
        completion_policy=ObjectiveCompletionPolicy.USER_CONFIRMS,
        success_criteria=[{"criterion_id": "criterion_1", "description": "User confirms acceptance."}],
    )
    assert objective is not None

    with pytest.raises(ValueError):
        manager.objective_coordinator.update_objective_status(objective.objective_id, ObjectiveStatus.SATISFIED)

    objective = manager.objective_coordinator.update_objective_progress(
        objective.objective_id,
        criterion_updates=[
            {
                "criterion_id": "criterion_1",
                "status": ObjectiveCriterionStatus.MET,
                "evidence_summary": "The user accepted the result.",
            }
        ],
    )
    assert objective is not None
    assert objective.success_criteria[0].status == ObjectiveCriterionStatus.MET

    objective = manager.objective_coordinator.update_objective_status(
        objective.objective_id,
        ObjectiveStatus.SATISFIED,
        user_confirmation_summary="User confirmed the objective is met.",
        satisfied_by_task_id=task.task_id,
    )
    assert objective is not None
    assert objective.status == ObjectiveStatus.SATISFIED
    assert objective.satisfied_by_task_id == task.task_id
    assert objective.user_confirmation_summary == "User confirmed the objective is met."
    plan = manager.plan_coordinator.get_plan(objective.current_plan_id)
    assert plan is not None
    assert plan.status == PlanStatus.COMPLETED


@pytest.mark.parametrize(
    ("held_status", "conclusion"),
    [(ObjectiveStatus.PAUSED, "objective_paused"), (ObjectiveStatus.DELETING, "objective_deletion_pending")],
)
@pytest.mark.parametrize("task_ends", ["completed", "failed"])
def test_a_task_ending_keeps_a_persons_pause_or_pending_deletion(
    tmp_path: Path, held_status: ObjectiveStatus, conclusion: str, task_ends: str
) -> None:
    """A task that was running when the person paused (or started deleting) its Objective ends.

    The review used to set the Objective active (task completed) or blocked
    (task failed) because its active Plan was checked first, leaving its
    schedules and work policy off and Resume no longer offered.
    """
    manager = _task_manager(tmp_path)
    task = _add_root_task(manager)
    objective = manager.objective_coordinator.create_objective(
        task_id=task.task_id,
        title="Keep the person's control",
        desired_outcome="A pause or deletion outlasts the task that was running.",
        why="The person decides when the Objective runs again.",
        horizon=ObjectiveHorizon.FINITE,
    )
    assert objective is not None
    manager.objective_coordinator.update_objective_status(objective.objective_id, held_status, summary="Set by the person.")
    events_before = len(manager.objective_coordinator.get_objective(objective.objective_id).event_log)

    if task_ends == "completed":
        manager.complete_task(task.task_id, "2026-05-23T10:00:00+00:00")
    else:
        manager.fail_task(task.task_id, "verification failed", "2026-05-23T10:00:00+00:00")

    refreshed = manager.objective_coordinator.get_objective(objective.objective_id)
    assert refreshed.status == held_status
    assert manager.plan_coordinator.get_plan(objective.current_plan_id).status == PlanStatus.ACTIVE
    new_events = refreshed.event_log[events_before:]
    assert [event.event_type for event in new_events] == [
        ObjectiveEventType.REVIEW_REQUESTED,
        ObjectiveEventType.REVIEW_COMPLETED,
    ]
    assert new_events[-1].details["conclusion"] == conclusion
    assert new_events[-1].details["active_plan_ids"] == [objective.current_plan_id]


def test_terminal_linked_task_blocks_objective_waiting_for_user_confirmation(tmp_path: Path) -> None:
    manager = _task_manager(tmp_path)
    task = _add_root_task(manager)
    objective = manager.objective_coordinator.create_objective(
        task_id=task.task_id,
        title="Wait for user acceptance",
        desired_outcome="The user confirms the work is acceptable.",
        why="The task result alone is not enough evidence.",
        horizon=ObjectiveHorizon.FINITE,
        completion_policy=ObjectiveCompletionPolicy.USER_CONFIRMS,
    )
    assert objective is not None
    assert objective.current_plan_id is not None
    assert manager.plan_coordinator.update_plan_status(
        objective.current_plan_id,
        PlanStatus.COMPLETED,
        summary="The execution Plan is complete and awaits user acceptance.",
        task_id=task.task_id,
    ) is not None

    manager.complete_task(task.task_id, "2026-05-23T10:00:00+00:00")

    refreshed = manager.objective_coordinator.get_objective(objective.objective_id)
    assert refreshed is not None
    assert refreshed.status == ObjectiveStatus.BLOCKED
    assert refreshed.satisfied_by_task_id is None
    review_events = [event for event in refreshed.event_log if event.event_type == ObjectiveEventType.REVIEW_COMPLETED]
    assert review_events[-1].details["conclusion"] == "awaiting_user_confirmation"


def test_failed_first_task_can_be_replaced_without_losing_objective_plan(tmp_path: Path) -> None:
    manager = _task_manager(tmp_path)
    first_task = _add_root_task(manager)
    objective = manager.objective_coordinator.create_objective(
        task_id=first_task.task_id,
        title="Deliver a durable outcome",
        desired_outcome="Work continues across replaceable execution Tasks.",
        why="The Objective and Plan must survive individual Task failures.",
        horizon=ObjectiveHorizon.LONG_HORIZON,
    )
    assert objective is not None
    assert objective.current_plan_id is not None
    plan_id = objective.current_plan_id
    plan_item = manager.upsert_execution_plan_item(
        first_task.task_id,
        title="Verify durable continuation",
        rationale="A replacement Task must inherit this unfinished Plan item.",
        status=ExecutionPlanItemStatus.PLANNED,
    )
    assert plan_item is not None

    manager.fail_task(
        first_task.task_id,
        "The first execution attempt failed.",
        "2026-05-23T10:00:00+00:00",
    )

    blocked = manager.objective_coordinator.get_objective(objective.objective_id)
    surviving_plan = manager.plan_coordinator.get_plan(plan_id)
    assert blocked is not None
    assert blocked.status == ObjectiveStatus.BLOCKED
    assert surviving_plan is not None
    assert surviving_plan.status == PlanStatus.ACTIVE
    assert surviving_plan.plan_items[0].step_id == plan_item.step_id

    controller = _add_root_task(manager, task_id="task_controller")
    continuation = manager.objective_coordinator.start_objective_task(
        objective.objective_id,
        source_task_id=controller.task_id,
        work_brief="Resume the unfinished verification work.",
        current_focus="Verify replacement execution",
    )

    assert continuation is not None
    continuation_task_id = continuation.task.task_id
    assert manager.plan_coordinator.get_task_plan_id(continuation_task_id) == plan_id
    digest = manager.get_execution_digest(continuation_task_id)
    assert digest is not None
    assert digest.plan_items[0].step_id == plan_item.step_id
    assert manager.objective_coordinator.get_objective(objective.objective_id).status == ObjectiveStatus.ACTIVE
    assert manager.plan_coordinator.begin_final_review_if_needed(continuation_task_id) is None

    repository_only_manager = _task_manager(tmp_path)
    assert repository_only_manager.plan_coordinator.get_task_plan_id(continuation_task_id) == plan_id

    manager.upsert_execution_plan_item(
        continuation_task_id,
        title=plan_item.title,
        rationale=plan_item.rationale,
        step_id=plan_item.step_id,
        status=ExecutionPlanItemStatus.COMPLETED,
        resolution_summary="Replacement execution verified the durable Plan.",
    )
    assert manager.plan_coordinator.update_plan_status(
        plan_id,
        PlanStatus.COMPLETED,
        summary="All Objective Plan work is complete.",
        task_id=continuation_task_id,
    ) is not None
    manager.complete_task(continuation_task_id, "2026-05-23T10:05:00+00:00")

    completed = manager.objective_coordinator.get_objective(objective.objective_id)
    assert completed is not None
    assert completed.status == ObjectiveStatus.SATISFIED
    assert completed.satisfied_by_task_id == continuation_task_id

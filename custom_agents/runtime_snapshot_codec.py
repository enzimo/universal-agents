"""Map validated persistence contracts into owned runtime state.

Decoding belongs to the versioned contract. This module owns recovery policy:
cancellation wins, a task another agent holds is not adopted, duplicate source
tasks keep the first owner and a task's records come only from the snapshot
whose task record was kept, abandoned dispatch attempts become retryable, and
source order defines queue order.
Neither operation performs I/O or reaches through an agent/manager facade.
"""

from collections import Counter, deque
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
import logging
from typing import Any

from custom_agents.task_records import TaskInfo
from custom_agents.task_runtime_state import (
    TASK_SCOPED_FIELDS,
    ExecutionRuntimeState,
    ObjectiveRuntimeState,
    PlanRuntimeState,
    TaskRuntimeState,
    TaskScopedField,
    WorkflowRuntimeState,
)
from custom_messages.contracts.runtime_snapshot_v3 import (
    TERMINALIZED_TASK_STATES,
    RuntimeSnapshotV3,
    TaskSnapshotRecord,
    TaskTerminalizationRecord,
)

_logger = logging.getLogger(__name__)


# Why recovery left a saved task out (logged as ``reason``).
CANCELLED = "cancelled"
DUPLICATE = "duplicate"
HELD_BY_ANOTHER_AGENT = "held_by_another_agent"
FINISHED_BY_ANOTHER_AGENT = "finished_by_another_agent"
# Archived by the snapshot's own owner (it stopped between archiving and saving).
ALREADY_FINISHED = "already_finished"
PARENT_LEFT_OUT = "parent_left_out"
NOT_IN_ADOPTION_BATCH = "not_in_adoption_batch"


@dataclass(frozen=True)
class SnapshotSource:
    owner_agent_id: str
    updated_at: str | None
    snapshot: RuntimeSnapshotV3


@dataclass(frozen=True)
class LeftOutDelegation:
    """A delegated task recovery left out with its parent; its worker should stop.

    Another agent holds or finished the parent and runs it with delegations of
    its own; this one would answer a requester that is gone
    (``orphaned_subtasks.stop_left_out_delegations``).
    """

    parent_task_id: str
    task_info: TaskInfo


def capture_task(task: TaskInfo) -> TaskSnapshotRecord:
    raw_window = getattr(task, "custody_window", None)
    return TaskSnapshotRecord(
        task_id=task.task.task_id, state=task.state,
        task=task.task, header=task.header, meta=task.meta,
        owner_person_id=task.owner_person_id,
        protocol1_custody=bool(getattr(task, "protocol1_custody", False)),
        protocol1_root_task_id=getattr(task, "protocol1_root_task_id", None),
        protocol1_origin=getattr(task, "protocol1_origin", None),
        awaiting_custody=bool(getattr(task, "awaiting_custody", False)),
        awaiting_custody_since=getattr(task, "awaiting_custody_since", None),
        custody_token=getattr(task, "custody_token", None),
        custody_sequence=int(getattr(task, "custody_sequence", 0) or 0),
        custody_window=dict(raw_window) if isinstance(raw_window, Mapping) else None,
        takeover_from_agent_id=getattr(task, "takeover_from_agent_id", None),
        fail_stale_on_custody_confirmed=bool(getattr(task, "fail_stale_on_custody_confirmed", False)),
        received_request_attachments=(
            list(task.received_request_attachments)
            if getattr(task, "received_request_attachments", None) is not None
            else None
        ),
    )


def _capture_terminalization_records(
    tasks: Mapping[str, TaskInfo],
    records: Mapping[str, TaskTerminalizationRecord],
    logger: logging.Logger,
) -> dict[str, TaskTerminalizationRecord]:
    captured: dict[str, TaskTerminalizationRecord] = {}
    for task_id, record in records.items():
        info = tasks.get(task_id)
        if info is not None and info.state == record.terminal_state:
            captured[task_id] = record
            continue
        actual_state = info.state.value if info is not None else None
        logger.warning(
            "Skipped terminalization record during snapshot capture whose task is not in its recorded terminal state. "
            "event=terminalization_record_state_mismatch phase=capture task_id=%s record_state=%s task_state=%s",
            task_id,
            record.terminal_state.value,
            actual_state,
            extra={
                "event": "terminalization_record_state_mismatch",
                "phase": "capture",
                "task_id": task_id,
                "record_state": record.terminal_state.value,
                "task_state": actual_state,
            },
        )
    return captured


def capture_runtime_snapshot(
    state: WorkflowRuntimeState,
    *,
    plans_enabled: bool,
    objectives_enabled: bool,
    logger: logging.Logger | None = None,
) -> RuntimeSnapshotV3:
    task, plan, objective, execution = (
        state.task_state, state.plan_state, state.objective_state, state.execution_state,
    )
    return RuntimeSnapshotV3(
        schema_version=3,
        tasks=[capture_task(info) for info in task.tasks.values()],
        task_queue=list(task.task_queue),
        subtask_to_parent_map=task.subtask_to_parent_map,
        task_queries=task.task_to_taskquery_list,
        turn_action_batches=execution.turn_action_batches,
        turn_action_outbox=execution.turn_action_outbox,
        runtime_leases=execution.runtime_leases,
        runtime_mailbox_events=execution.runtime_mailbox_events,
        task_state_projection_records=execution.task_state_projection_records,
        terminalization_records=_capture_terminalization_records(
            task.tasks, execution.terminalization_records, logger or _logger
        ),
        task_to_plan_id=plan.task_to_plan_id if plans_enabled else {},
        task_to_objective_id=objective.task_to_objective_id if objectives_enabled else {},
        plan_to_objective_id=objective.plan_to_objective_id if objectives_enabled else {},
        recovery_links=plan.recovery_links if plans_enabled else {},
        plan_step_task_links=plan.plan_step_task_links if plans_enabled else {},
        recoverable_pause_records=task.recoverable_pause_records,
        partial_tool_call_limit_overrides=task.partial_tool_call_limit_overrides,
        runtime_resume_directives=task.runtime_resume_directives,
        human_interaction_blockers=task.human_interaction_blockers,
        final_review_attempt_counts=plan.final_review_attempt_counts if plans_enabled else {},
        final_review_pending_task_ids=sorted(plan.final_review_pending_task_ids) if plans_enabled else [],
        current_in_progress_task_id=task.current_in_progress_task_id,
        waiting_top_level_task_ids=sorted(task.waiting_top_level_task_ids),
    )


def _restore_tasks(
    sources: Sequence[SnapshotSource], excluded: dict[str, str], logger: logging.Logger,
    left_out: list[LeftOutDelegation],
) -> tuple[dict[str, TaskInfo], dict[str, int]]:
    """Restore task records; return them and, per task, the source index kept.

    ``excluded`` maps task ids recovery must not adopt to the reason
    (cancelled, or held or finished by another agent). Records of tasks the
    snapshot delegated are left out with their parent.
    """
    tasks: dict[str, TaskInfo] = {}
    kept_from: dict[str, int] = {}
    for index, source in enumerate(sources):
        for item in source.snapshot.tasks:
            reason = excluded.get(item.task_id) or (DUPLICATE if item.task_id in tasks else None)
            if reason is not None:
                if reason == NOT_IN_ADOPTION_BATCH:
                    logger.debug(
                        "Snapshot task left in source row for later adoption",
                        extra={"task_id": item.task_id, "source_owner_agent_id": source.owner_agent_id,
                               "reason": reason},
                    )
                elif item.state in TERMINALIZED_TASK_STATES or item.task_id in source.snapshot.terminalization_records:
                    logger.warning(
                        "Unarchived terminal snapshot task excluded by recovery policy. "
                        "event=unarchived_terminal_task_excluded_on_restore task_id=%s "
                        "source_owner_agent_id=%s state=%s has_record=%s reason=%s",
                        item.task_id,
                        source.owner_agent_id,
                        item.state.value,
                        item.task_id in source.snapshot.terminalization_records,
                        reason,
                        extra={"task_id": item.task_id, "source_owner_agent_id": source.owner_agent_id,
                               "reason": reason, "state": item.state.value,
                               "has_record": item.task_id in source.snapshot.terminalization_records},
                    )
                else:
                    logger.warning(
                        "Snapshot task excluded by recovery policy",
                        extra={"task_id": item.task_id, "source_owner_agent_id": source.owner_agent_id,
                               "reason": reason},
                    )
                continue
            tasks[item.task_id] = TaskInfo.from_snapshot(
                task=item.task, header=item.header, meta=item.meta, state=item.state,
                owner_person_id=item.owner_person_id,
                restored_runtime_updated_at=source.updated_at,
                protocol1_custody=item.protocol1_custody,
                protocol1_root_task_id=item.protocol1_root_task_id,
                protocol1_origin=item.protocol1_origin,
                awaiting_custody=item.awaiting_custody,
                awaiting_custody_since=item.awaiting_custody_since,
                custody_token=item.custody_token,
                custody_sequence=item.custody_sequence,
                custody_window=item.custody_window,
                takeover_from_agent_id=item.takeover_from_agent_id,
                fail_stale_on_custody_confirmed=item.fail_stale_on_custody_confirmed,
                received_request_attachments=item.received_request_attachments,
            )
            kept_from[item.task_id] = index
    _leave_out_orphaned_delegations(sources, tasks, kept_from, logger, left_out)
    return tasks, kept_from


def _leave_out_orphaned_delegations(
    sources: Sequence[SnapshotSource], tasks: dict[str, TaskInfo], kept_from: dict[str, int],
    logger: logging.Logger, left_out: list[LeftOutDelegation],
) -> None:
    """Leave out records of delegated tasks whose parent is not restored, transitively.

    A snapshot keeps a record of each task its owner delegated
    (``subtask_to_parent_map``). Without its parent the record would lose its
    parent link and look like a task the restoring agent runs itself: it would
    claim the task's custody (or conflict with the worker that holds it and
    fail the recovery) and never run it (found 2026-10-17).
    """
    changed = True
    while changed:
        changed = False
        for index, source in enumerate(sources):
            for child, parent in source.snapshot.subtask_to_parent_map.items():
                if kept_from.get(child) != index or parent in tasks:
                    continue
                left_out.append(LeftOutDelegation(parent_task_id=parent, task_info=tasks.pop(child)))
                del kept_from[child]
                changed = True
                if child in source.snapshot.terminalization_records:
                    logger.warning(
                        "Delegated subtask with pending terminalization record left out with excluded parent. "
                        "event=terminalization_record_dropped_parent_left_out task_id=%s "
                        "source_owner_agent_id=%s parent_task_id=%s",
                        child,
                        source.owner_agent_id,
                        parent,
                        extra={"task_id": child, "source_owner_agent_id": source.owner_agent_id,
                               "reason": PARENT_LEFT_OUT, "parent_task_id": parent},
                    )
                else:
                    logger.warning(
                        "Snapshot task excluded by recovery policy",
                        extra={"task_id": child, "source_owner_agent_id": source.owner_agent_id,
                               "reason": PARENT_LEFT_OUT, "parent_task_id": parent},
                    )


def _from_source(kept_from: dict[str, int], index: int) -> set[str]:
    return {task_id for task_id, origin in kept_from.items() if origin == index}


def _restore_task_relations(
    state: TaskRuntimeState, sources: Sequence[SnapshotSource], kept_from: dict[str, int],
) -> None:
    """Rebuild task structure from the snapshot whose task record was kept."""
    tasks = state.tasks
    for index, source in enumerate(sources):
        mine = _from_source(kept_from, index)
        snapshot = source.snapshot
        state.subtask_to_parent_map.update({
            child: parent for child, parent in snapshot.subtask_to_parent_map.items()
            if child in mine and parent in tasks
        })
        state.waiting_top_level_task_ids.update(
            task_id for task_id in snapshot.waiting_top_level_task_ids
            if task_id in mine and tasks[task_id].task.parent_task_id is None
        )
    for child, parent in state.subtask_to_parent_map.items():
        state.task_to_subtask_list.setdefault(parent, []).append(tasks[child])
    state.task_queue = deque(dict.fromkeys(
        task_id for index, source in enumerate(sources) for task_id in source.snapshot.task_queue
        if kept_from.get(task_id) == index and task_id not in state.subtask_to_parent_map
    ))


# Recovery policy applied to an entry its task kept: return the value to
# restore, or None to leave it out. Ownership itself is decided only by
# TASK_SCOPED_FIELDS.
RestorePolicy = Callable[[object, object, WorkflowRuntimeState], object | None]


def _non_empty(_key: object, value: object, _state: WorkflowRuntimeState) -> object | None:
    return value or None


def _stripped_note(_key: object, value: object, _state: WorkflowRuntimeState) -> object | None:
    return str(value).strip() or None


def _copied(_key: object, value: object, _state: WorkflowRuntimeState) -> object | None:
    return dict(value) if isinstance(value, dict) else list(value) if isinstance(value, list) else value


def _outbox_with_batch(_key: object, value: object, state: WorkflowRuntimeState) -> object | None:
    return value if getattr(value, "batch_id", None) in state.execution_state.turn_action_batches else None


# Mailbox event statuses recovery restores: deferred and processing events are
# still to be handled; received ones record an event handled when it arrived
# and are kept with the tree.
REPLAYABLE_EVENT_STATUSES = frozenset({"received", "deferred", "processing"})


def _replayable_event(_key: object, value: object, _state: WorkflowRuntimeState) -> object | None:
    return value if getattr(value, "status", None) in REPLAYABLE_EVENT_STATUSES else None


_RESTORE_POLICY: dict[str, RestorePolicy] = {
    "task_to_taskquery_list": _copied,
    "runtime_resume_directives": _stripped_note,
    "human_interaction_blockers": _copied,
    "task_to_plan_id": _non_empty,
    "task_to_objective_id": _non_empty,
    "plan_to_objective_id": _non_empty,
    "turn_action_outbox": _outbox_with_batch,
    "runtime_mailbox_events": _replayable_event,
}


def _saved_entries(scoped: TaskScopedField, snapshot: RuntimeSnapshotV3) -> Iterable[tuple[object, object]]:
    saved = getattr(snapshot, scoped.snapshot_name or scoped.name)
    if isinstance(saved, dict):
        return list(saved.items())
    return [(member, None) for member in saved]


def _put(collection: object, key: object, value: object) -> None:
    if isinstance(collection, dict):
        collection[key] = value
    elif isinstance(collection, set):
        collection.add(key)


def _restore_entries(
    scoped: TaskScopedField, workflow: WorkflowRuntimeState, snapshot: RuntimeSnapshotV3,
    *, held: set[str], mine: set[str], deferred_batch: set[str] = frozenset(),  # type: ignore[assignment]
) -> int:
    """Copy one source's entries of one field that a task restored from it owns; return how many were dropped."""
    collection = scoped.collection(workflow)
    policy = _RESTORE_POLICY.get(scoped.name)
    dropped = 0
    for key, value in _saved_entries(scoped, snapshot):
        if not scoped.is_kept(key, value, workflow, held=held, active=mine):
            if not (deferred_batch and scoped.is_kept(key, value, workflow, held=held, active=mine | deferred_batch)):
                dropped += 1
            continue
        restored = policy(key, value, workflow) if policy is not None else value
        # A set's saved members carry no value (None): keep them anyway. Before
        # 2026-10-18 they were dropped, so a final review queued before a
        # restart was no longer marked pending (final_review_pending_task_ids).
        if restored is not None or isinstance(collection, set):
            _put(collection, key, restored)
    return dropped


def _restore_scoped_records(
    workflow: WorkflowRuntimeState, sources: Sequence[SnapshotSource], kept_from: dict[str, int],
    *, enabled_states: set[str], logger: logging.Logger,
    deferred_batch: set[str] | frozenset[str] = frozenset(),
) -> None:
    """Copy each task-scoped entry from the snapshot whose task record was kept.

    A takeover merges several snapshots that may each hold entries for one
    task id; only the snapshot that supplied the task record decides, and the
    keep rule is the one remove_task uses. Entries no restored task owns are
    dropped and counted, one warning per source (excluding entries belonging
    to tasks intentionally left in the source row for later adoption, C40).
    """
    origins = [
        ({item.task_id for item in source.snapshot.tasks}, _from_source(kept_from, index))
        for index, source in enumerate(sources)
    ]
    dropped: list[Counter[str]] = [Counter() for _ in sources]
    for scoped in TASK_SCOPED_FIELDS:
        if scoped.state not in enabled_states:
            continue
        for index, source in enumerate(sources):
            held, mine = origins[index]
            dropped[index][scoped.name] += _restore_entries(
                scoped, workflow, source.snapshot, held=held, mine=mine, deferred_batch=set(deferred_batch),
            )
    _warn_dropped_orphans(sources, dropped, logger)


def _warn_dropped_orphans(
    sources: Sequence[SnapshotSource], dropped: list[Counter[str]], logger: logging.Logger,
) -> None:
    for source, counts in zip(sources, dropped):
        counts = +counts  # only fields that dropped something
        if not counts:
            continue
        total = sum(counts.values())
        by_field = dict(sorted(counts.items()))
        logger.warning(
            "Dropped saved task records whose task was not restored from this snapshot. "
            "event=runtime_snapshot_orphans_dropped source_owner_agent_id=%s total=%s counts=%s",
            source.owner_agent_id, total, by_field,
            extra={"event": "runtime_snapshot_orphans_dropped", "source_owner_agent_id": source.owner_agent_id,
                   "dropped_total": total, "dropped_counts": by_field},
        )


def _link_plans_from_task_links(state: PlanRuntimeState, tasks: dict[str, TaskInfo]) -> None:
    for link in state.recovery_links.values():
        if link.recovery_task_id in tasks:
            state.task_to_plan_id[link.recovery_task_id] = link.original_plan_id
        if link.original_task_id in tasks:
            state.task_to_plan_id.setdefault(link.original_task_id, link.original_plan_id)
    for step_link in state.plan_step_task_links.values():
        if step_link.step_task_id in tasks:
            state.task_to_plan_id[step_link.step_task_id] = step_link.plan_id
        if step_link.root_task_id in tasks:
            state.task_to_plan_id.setdefault(step_link.root_task_id, step_link.plan_id)


def _drop_mismatched_terminalization_records(
    workflow: WorkflowRuntimeState, logger: logging.Logger
) -> None:
    """Drop terminalization records whose task is not in the recorded terminal state."""
    records = workflow.execution_state.terminalization_records
    for task_id in list(records):
        record = records[task_id]
        task_info = workflow.task_state.tasks.get(task_id)
        if task_info is not None and task_info.state == record.terminal_state:
            continue
        records.pop(task_id, None)
        actual_state = task_info.state.value if task_info is not None else None
        logger.warning(
            "Dropped terminalization record whose task is not in its recorded terminal state. "
            "event=terminalization_record_state_mismatch task_id=%s record_state=%s task_state=%s",
            task_id,
            record.terminal_state.value,
            actual_state,
            extra={
                "event": "terminalization_record_state_mismatch",
                "task_id": task_id,
                "record_state": record.terminal_state.value,
                "task_state": actual_state,
            },
        )


def _recover_interrupted_operations(state: ExecutionRuntimeState, logger: logging.Logger) -> None:
    for key, record in state.turn_action_outbox.items():
        if record.status != "dispatching":
            continue
        state.turn_action_outbox[key] = record.model_copy(update={
            "status": "retry_scheduled", "recoverability": "automatic_retry",
            "last_error": record.last_error or "Recovered from stale dispatching state after runtime restart.",
        })
        logger.warning("Recovering interrupted outbox dispatch", extra={"action_id": key, "task_id": record.source_task_id})
    for key, event in state.runtime_mailbox_events.items():
        if event.status != "processing":
            continue
        state.runtime_mailbox_events[key] = event.model_copy(update={
            "status": "deferred",
            "last_error": event.last_error or "Recovered from in-progress mailbox processing after restart.",
        })
        logger.warning("Recovering interrupted mailbox processing", extra={"event_id": key, "task_id": event.root_task_id})


def restore_snapshot_state(
    sources: Sequence[SnapshotSource], *, cancelled: set[str], plans_enabled: bool,
    objectives_enabled: bool, logger: logging.Logger, taken_elsewhere: Mapping[str, str] | None = None,
    left_out_delegations: list[LeftOutDelegation] | None = None,
) -> WorkflowRuntimeState:
    """Merge snapshots into one owner's state.

    ``taken_elsewhere`` maps tasks another agent of the team holds or already
    finished (``storage.task_custody_repository``) to the reason; like
    cancelled tasks they are not adopted. Delegated tasks left out with their
    parent are appended to ``left_out_delegations`` when given.
    """
    excluded = dict(taken_elsewhere or {})
    excluded.update({task_id: CANCELLED for task_id in cancelled})
    left_out = left_out_delegations if left_out_delegations is not None else []
    tasks, kept_from = _restore_tasks(sources, excluded, logger, left_out)
    workflow = WorkflowRuntimeState(
        TaskRuntimeState(tasks=tasks), PlanRuntimeState(), ObjectiveRuntimeState(), ExecutionRuntimeState(),
    )
    _restore_task_relations(workflow.task_state, sources, kept_from)
    enabled_states = {"task_state", "execution_state"}
    if plans_enabled:
        enabled_states.add("plan_state")
    if objectives_enabled:
        enabled_states.add("objective_state")
    deferred_batch = frozenset(tid for tid, reason in excluded.items() if reason == NOT_IN_ADOPTION_BATCH)
    _restore_scoped_records(
        workflow, sources, kept_from, enabled_states=enabled_states, logger=logger, deferred_batch=deferred_batch,
    )
    _drop_mismatched_terminalization_records(workflow, logger)
    for task_id in tasks:
        workflow.task_state.task_to_taskquery_list.setdefault(task_id, [])
    if plans_enabled:
        _link_plans_from_task_links(workflow.plan_state, tasks)
    _recover_interrupted_operations(workflow.execution_state, logger)
    return workflow


def shallow_clone_workflow_state(state: WorkflowRuntimeState) -> WorkflowRuntimeState:
    """Shallow-copy all mutable containers in ``state`` without copying or mutating live ``TaskInfo`` objects."""

    ts, ps, os_, es = state.task_state, state.plan_state, state.objective_state, state.execution_state
    return WorkflowRuntimeState(
        task_state=TaskRuntimeState(
            tasks=dict(ts.tasks),
            subtask_to_parent_map=dict(ts.subtask_to_parent_map),
            task_to_subtask_list={k: list(v) for k, v in ts.task_to_subtask_list.items()},
            task_to_taskquery_list={k: list(v) for k, v in ts.task_to_taskquery_list.items()},
            task_queue=deque(ts.task_queue),
            current_in_progress_task_id=ts.current_in_progress_task_id,
            waiting_top_level_task_ids=set(ts.waiting_top_level_task_ids),
            recoverable_pause_records=dict(ts.recoverable_pause_records),
            partial_tool_call_limit_overrides=dict(ts.partial_tool_call_limit_overrides),
            runtime_resume_directives=dict(ts.runtime_resume_directives),
            human_interaction_blockers=dict(ts.human_interaction_blockers),
        ),
        plan_state=PlanRuntimeState(
            task_to_plan_id=dict(ps.task_to_plan_id),
            recovery_links=dict(ps.recovery_links),
            plan_step_task_links=dict(ps.plan_step_task_links),
            final_review_attempt_counts=dict(ps.final_review_attempt_counts),
            final_review_pending_task_ids=set(ps.final_review_pending_task_ids),
        ),
        objective_state=ObjectiveRuntimeState(
            task_to_objective_id=dict(os_.task_to_objective_id),
            plan_to_objective_id=dict(os_.plan_to_objective_id),
        ),
        execution_state=ExecutionRuntimeState(
            turn_action_batches=dict(es.turn_action_batches),
            turn_action_outbox=dict(es.turn_action_outbox),
            runtime_leases=dict(es.runtime_leases),
            runtime_mailbox_events=dict(es.runtime_mailbox_events),
            task_state_projection_records=dict(es.task_state_projection_records),
            terminalization_records=dict(es.terminalization_records),
        ),
    )


def merge_adopted_workflow_state(
    target: WorkflowRuntimeState,
    adopted: WorkflowRuntimeState,
    *,
    plans_enabled: bool,
    objectives_enabled: bool,
) -> list[str]:
    """Incrementally merge ``adopted`` into live ``target`` without replacing existing tasks or queue state (C31)."""

    added_ids: list[str] = []
    for task_id, info in adopted.task_state.tasks.items():
        if task_id in target.task_state.tasks:
            continue
        target.task_state.tasks[task_id] = info
        added_ids.append(task_id)
    if not added_ids:
        return []

    added_set = set(added_ids)
    for child, parent in adopted.task_state.subtask_to_parent_map.items():
        if child in added_set and parent in target.task_state.tasks:
            target.task_state.subtask_to_parent_map[child] = parent
            subs = target.task_state.task_to_subtask_list.setdefault(parent, [])
            if all(existing.task.task_id != child for existing in subs):
                subs.append(target.task_state.tasks[child])
    target.task_state.waiting_top_level_task_ids.update(
        task_id for task_id in adopted.task_state.waiting_top_level_task_ids if task_id in added_set
    )
    existing_queue = set(target.task_state.task_queue)
    for task_id in adopted.task_state.task_queue:
        if (
            task_id in added_set
            and task_id not in existing_queue
            and task_id != target.task_state.current_in_progress_task_id
            and task_id not in target.task_state.subtask_to_parent_map
        ):
            target.task_state.task_queue.append(task_id)
            existing_queue.add(task_id)

    enabled_states = {"task_state", "execution_state"}
    if plans_enabled:
        enabled_states.add("plan_state")
    if objectives_enabled:
        enabled_states.add("objective_state")
    for scoped in TASK_SCOPED_FIELDS:
        if scoped.state not in enabled_states:
            continue
        target_coll = scoped.collection(target)
        src_coll = scoped.collection(adopted)
        if isinstance(target_coll, dict):
            for key, value in src_coll.items():
                target_coll.setdefault(key, value)
        elif isinstance(target_coll, set):
            target_coll.update(src_coll)

    for task_id in added_ids:
        target.task_state.task_to_taskquery_list.setdefault(task_id, [])
    return added_ids


def extract_remaining_snapshot(
    snapshot: RuntimeSnapshotV3,
    *,
    removed_task_ids: Collection[str],
    plans_enabled: bool,
    objectives_enabled: bool,
) -> RuntimeSnapshotV3 | None:
    """Return a copy of ``snapshot`` with ``removed_task_ids`` (and orphaned descendants) removed, or ``None`` if empty."""

    removed = set(removed_task_ids)
    changed = True
    while changed:
        changed = False
        for child, parent in snapshot.subtask_to_parent_map.items():
            if parent in removed and child not in removed:
                removed.add(child)
                changed = True

    kept_tasks = [item for item in snapshot.tasks if item.task_id not in removed]
    if not kept_tasks:
        return None

    held = {item.task_id for item in snapshot.tasks}
    active = {item.task_id for item in kept_tasks}
    helper_workflow = WorkflowRuntimeState(
        TaskRuntimeState(),
        PlanRuntimeState(task_to_plan_id={k: v for k, v in snapshot.task_to_plan_id.items() if k in active}),
        ObjectiveRuntimeState(),
        ExecutionRuntimeState(),
    )
    enabled_states = {"task_state", "execution_state"}
    if plans_enabled:
        enabled_states.add("plan_state")
    if objectives_enabled:
        enabled_states.add("objective_state")

    filtered: dict[str, Any] = {}
    for scoped in TASK_SCOPED_FIELDS:
        field_name = scoped.snapshot_name or scoped.name
        raw = getattr(snapshot, field_name)
        if scoped.state not in enabled_states:
            filtered[field_name] = {} if isinstance(raw, dict) else []
            continue
        if isinstance(raw, dict):
            filtered[field_name] = {
                k: v for k, v in raw.items() if scoped.is_kept(k, v, helper_workflow, held=held, active=active)
            }
        else:
            filtered[field_name] = [
                member for member in raw if scoped.is_kept(member, None, helper_workflow, held=held, active=active)
            ]

    subtask_map = {
        child: parent
        for child, parent in snapshot.subtask_to_parent_map.items()
        if child in active and parent in active
    }
    return RuntimeSnapshotV3(
        schema_version=snapshot.schema_version,
        tasks=kept_tasks,
        task_queue=[tid for tid in snapshot.task_queue if tid in active and tid not in subtask_map],
        subtask_to_parent_map=subtask_map,
        task_queries=filtered["task_queries"],
        turn_action_batches=filtered["turn_action_batches"],
        turn_action_outbox=filtered["turn_action_outbox"],
        runtime_leases=filtered["runtime_leases"],
        runtime_mailbox_events=filtered["runtime_mailbox_events"],
        task_state_projection_records=filtered["task_state_projection_records"],
        terminalization_records=filtered["terminalization_records"],
        task_to_plan_id=filtered["task_to_plan_id"],
        task_to_objective_id=filtered["task_to_objective_id"],
        plan_to_objective_id=filtered["plan_to_objective_id"],
        recovery_links=filtered["recovery_links"],
        plan_step_task_links=filtered["plan_step_task_links"],
        recoverable_pause_records=filtered["recoverable_pause_records"],
        partial_tool_call_limit_overrides=filtered["partial_tool_call_limit_overrides"],
        runtime_resume_directives=filtered["runtime_resume_directives"],
        human_interaction_blockers=filtered["human_interaction_blockers"],
        final_review_attempt_counts=filtered["final_review_attempt_counts"],
        final_review_pending_task_ids=filtered["final_review_pending_task_ids"],
        current_in_progress_task_id=(
            snapshot.current_in_progress_task_id if snapshot.current_in_progress_task_id in active else None
        ),
        waiting_top_level_task_ids=[
            tid for tid in snapshot.waiting_top_level_task_ids if tid in active
        ],
    )

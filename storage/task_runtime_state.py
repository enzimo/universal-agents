"""Explicit mutable state owned by task and workflow components.

``TASK_SCOPED_FIELDS`` (end of this module) is the one owner of task-scoped
records: it names, for every task-scoped field, the tasks each entry belongs
to. ``TaskManager.remove_task`` forgets a removed task's entries through it
(``forget_task_records``) and restore (``runtime_snapshot_codec``) keeps a
saved entry through the same rule, so removal and restore cannot drift apart.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass, field, fields, replace
from enum import StrEnum
from typing import Any, Dict, List, Optional

from custom_messages.contracts.runtime_snapshot_v3 import PlanStepTaskLink, RecoverablePauseRecord, RecoveryTaskLink, RuntimeMailboxEventRecord, TaskRuntimeLeaseRecord, TaskStateProjectionRecord, TaskTerminalizationRecord, TurnActionBatchRecord, TurnActionOutboxRecord
from custom_messages.enums import ProgressState, is_subtask_terminal_state
from storage.task_records import TaskInfo
from custom_messages.contracts.task_v1 import TaskQuery


@dataclass
class TaskRuntimeState:
    tasks: Dict[str, TaskInfo] = field(default_factory=dict)
    subtask_to_parent_map: Dict[str, str] = field(default_factory=dict)
    task_to_subtask_list: Dict[str, List[TaskInfo]] = field(default_factory=dict)
    task_to_taskquery_list: Dict[str, List[TaskQuery]] = field(default_factory=dict)
    task_queue: deque[str] = field(default_factory=deque)
    current_in_progress_task_id: Optional[str] = None
    waiting_top_level_task_ids: set[str] = field(default_factory=set)
    recoverable_pause_records: Dict[str, RecoverablePauseRecord] = field(
        default_factory=dict
    )
    partial_tool_call_limit_overrides: Dict[str, int] = field(default_factory=dict)
    runtime_resume_directives: Dict[str, str] = field(default_factory=dict)
    human_interaction_blockers: Dict[str, Dict[str, Any]] = field(default_factory=dict)


def is_task_finished_in_state(
    task_state: Optional[TaskRuntimeState],
    task_id: str,
    state: Any,
    *,
    is_terminal_state: Callable[[Any], bool],
) -> bool:
    """Whether ``task_id`` has reached a finished state in ``task_state``.

    Delegated subtask records tracked in ``task_state.subtask_to_parent_map``
    finish in ``SUBTASK_TERMINAL_STATES`` (including ``ProgressState.PARTIAL``),
    while local root/runnable tasks keep ``ProgressState.PARTIAL`` non-terminal.
    """
    subtask_map = getattr(task_state, "subtask_to_parent_map", None)
    if subtask_map is not None and task_id in subtask_map:
        return is_subtask_terminal_state(state)
    return bool(is_terminal_state(state))


def is_task_finished_for_manager(
    manager: Any,
    task_id: str,
    state: Any,
) -> bool:
    """Apply the single delegated-vs-local terminal rule for ``task_id`` on ``manager``."""
    return is_task_finished_in_state(
        manager.task_state,
        task_id,
        state,
        is_terminal_state=manager.is_terminal_state,
    )


def partial_task_note(task_manager: Any, task: Any) -> Optional[str]:
    """Return 'Finished partially. ...' when ``task`` forwards a PARTIAL subtask, else None."""
    sub_id = getattr(getattr(task, "answer", None), "forwarded_from_task_id", None)
    if not sub_id or task_manager is None:
        return None
    get_info = getattr(task_manager, "get_task_info", None)
    sub_info = get_info(sub_id) if callable(get_info) else None
    if sub_info is None or getattr(sub_info, "state", None) != ProgressState.PARTIAL:
        return None
    missing = "; ".join(str(item).strip() for item in (getattr(task, "errors", None) or ()) if str(item).strip())
    return f"Finished partially. Missing: {missing}" if missing else "Finished partially."



@dataclass(frozen=True)
class TurnStartNotes:
    """What a turn read for itself at its start: its next-turn note and partial tool-call limit.

    They are released when the turn's decision is recorded: in the same task
    lane step and the same snapshot save as the decision's outbox batch
    (``create_turn_action_batch``), or, for a result saved outside the outbox
    (a budget pause, a work-session yield), when the turn returns. A turn that
    pauses for an approval hands them to its interrupted session, and the
    resumed turn's batch releases them. A cancel, failover or failure before
    the decision is recorded keeps them for the task's next turn.

    Why at the decision and not later: a repeated delegation is not
    deduplicated across turns. Each turn's batch gets a new id, a delegation's
    idempotency key falls back to the batch id and action index, and receivers
    deduplicate only by task id or message id. A note kept after its decision
    was recorded would make a later turn act on it again.
    """

    task_id: str
    resume_directive: Optional[str] = None
    partial_tool_call_limit: Optional[int] = None
    trailing_resume_directives: tuple[str, ...] = ()

    @classmethod
    def read(
        cls, task_id: Optional[str], resume_directive: Optional[str], partial_tool_call_limit: Optional[int]
    ) -> Optional["TurnStartNotes"]:
        """What a turn read for its task, or None when it read nothing to release."""
        if not task_id or (not resume_directive and partial_tool_call_limit is None):
            return None
        return cls(task_id, resume_directive, partial_tool_call_limit)

    @classmethod
    def with_live_wait_directive(
        cls,
        existing: Optional["TurnStartNotes"],
        task_id: str,
        directive: str,
    ) -> Optional["TurnStartNotes"]:
        """Record the single latest live-resumed wait note for this turn (replacing any earlier one)."""
        text = str(directive or "").strip()
        if not text:
            return existing
        if existing is None:
            return cls(task_id=task_id, trailing_resume_directives=(text,))
        return replace(existing, trailing_resume_directives=(text,))

    @classmethod
    def append_trailing_directive(
        cls,
        existing: Optional["TurnStartNotes"],
        task_id: str,
        directive: str,
    ) -> Optional["TurnStartNotes"]:
        """Append a live-resumed directive for this turn, preserving existing entries without duplicates."""
        text = str(directive or "").strip()
        if not text:
            return existing
        if existing is None:
            return cls(task_id=task_id, trailing_resume_directives=(text,))
        if text in existing.trailing_resume_directives:
            return existing
        return replace(
            existing,
            trailing_resume_directives=(*existing.trailing_resume_directives, text),
        )


def snapshot_runtime_resume_directive(
    state: TaskRuntimeState, task_id: str
) -> tuple[bool, Optional[str]]:
    """Capture ``task_id``'s current resume-directive slot before an atomic mutation."""
    return (task_id in state.runtime_resume_directives, state.runtime_resume_directives.get(task_id))


def restore_runtime_resume_directive(
    state: TaskRuntimeState, task_id: str, snapshot: tuple[bool, Optional[str]]
) -> None:
    """Restore ``task_id``'s resume-directive slot after a rolled-back mutation."""
    had_value, previous = snapshot
    if had_value and previous is not None:
        state.runtime_resume_directives[task_id] = previous
    else:
        state.runtime_resume_directives.pop(task_id, None)


def add_runtime_resume_directive(
    state: TaskRuntimeState, task_id: str, directive: str
) -> bool:
    """Append ``directive`` to ``task_id``'s resume note with whole-block deduplication.

    Returns True when the stored note changed. Lives beside
    ``release_turn_start_notes`` so single-write persistence paths share one
    in-memory rule with ``TaskManager.append_runtime_resume_directive``.
    """
    text = str(directive or "").strip()
    earlier = state.runtime_resume_directives.get(task_id, "").strip()
    # Match the entire note between the separators, including all of its
    # paragraphs, rather than dropping a prefix, suffix or substring.
    if not text or f"\n\n{text}\n\n" in f"\n\n{earlier}\n\n":
        return False
    state.runtime_resume_directives[task_id] = f"{earlier}\n\n{text}" if earlier else text
    return True


def _remove_whole_directive_block(current: str, block: str) -> tuple[bool, Optional[str]]:
    """Remove one exact whole block from ``current``; returns ``(removed, remaining_or_none)``."""
    if current == block:
        return True, None
    if current.endswith(f"\n\n{block}"):
        return True, current[: -(len(block) + 2)]
    if current.startswith(f"{block}\n\n"):
        return True, current[len(block) + 2 :]
    middle = f"\n\n{block}\n\n"
    if middle in current:
        return True, current.replace(middle, "\n\n", 1)
    return False, current


def drop_resume_directive_blocks(
    state: TaskRuntimeState,
    task_id: str,
    blocks: tuple[str, ...],
) -> bool:
    """Remove exact whole directive blocks from ``task_id``'s stored resume note without persisting."""
    if not blocks:
        return False
    current = state.runtime_resume_directives.get(task_id)
    if current is None:
        return False
    return _release_trailing_directives(state, task_id, current, blocks)


def _release_trailing_directives(
    state: TaskRuntimeState,
    task_id: str,
    current: Optional[str],
    blocks: tuple[str, ...],
) -> bool:
    """Remove any trailing live-turn directives still present in ``task_id``'s stored note."""
    changed = False
    for block in blocks:
        if not block or current is None:
            continue
        removed, remaining = _remove_whole_directive_block(current, block)
        if not removed:
            continue
        changed = True
        current = remaining
        if remaining is None:
            state.runtime_resume_directives.pop(task_id, None)
        else:
            state.runtime_resume_directives[task_id] = remaining
    return changed


def release_turn_start_notes(
    state: TaskRuntimeState, notes: TurnStartNotes, logger: logging.Logger
) -> bool:
    """Remove what a turn read, keeping what was added since; True when the state changed.

    Notes are only ever added after the existing text
    (``TaskManager.append_runtime_resume_directive``), so the note a turn read
    is the start of the stored note. Blocks in ``trailing_resume_directives``
    were saved for a live resumed turn (such as a timed wait that finished on
    that turn) and are removed as exact whole blocks. A partial limit is removed
    only if no newer one replaced it.
    """
    changed = False
    applied = notes.resume_directive
    current = state.runtime_resume_directives.get(notes.task_id)
    if applied and current is not None:
        if current == applied:
            del state.runtime_resume_directives[notes.task_id]
            current = None
            changed = True
        elif current.startswith(f"{applied}\n\n"):
            current = current[len(applied) + 2 :]
            state.runtime_resume_directives[notes.task_id] = current
            changed = True
        else:
            logger.warning(
                "The note for a task's next turn changed during the turn in an unexpected way; "
                "it is kept for the next turn. event=resume_note_kept_after_turn task_id=%s",
                notes.task_id,
            )
    if notes.trailing_resume_directives and _release_trailing_directives(
        state, notes.task_id, current, notes.trailing_resume_directives
    ):
        changed = True
    limit = notes.partial_tool_call_limit
    if limit is not None and state.partial_tool_call_limit_overrides.get(notes.task_id) == limit:
        del state.partial_tool_call_limit_overrides[notes.task_id]
        changed = True
    return changed

@dataclass
class PlanRuntimeState:
    task_to_plan_id: Dict[str, str] = field(default_factory=dict)
    recovery_links: Dict[str, RecoveryTaskLink] = field(default_factory=dict)
    plan_step_task_links: Dict[str, PlanStepTaskLink] = field(default_factory=dict)
    final_review_attempt_counts: Dict[str, int] = field(default_factory=dict)
    final_review_pending_task_ids: set[str] = field(default_factory=set)


@dataclass
class ObjectiveRuntimeState:
    task_to_objective_id: Dict[str, str] = field(default_factory=dict)
    plan_to_objective_id: Dict[str, str] = field(default_factory=dict)


@dataclass
class ExecutionRuntimeState:
    turn_action_batches: Dict[str, TurnActionBatchRecord] = field(default_factory=dict)
    turn_action_outbox: Dict[str, TurnActionOutboxRecord] = field(default_factory=dict)
    runtime_leases: Dict[str, TaskRuntimeLeaseRecord] = field(default_factory=dict)
    runtime_mailbox_events: Dict[str, RuntimeMailboxEventRecord] = field(
        default_factory=dict
    )
    task_state_projection_records: Dict[str, TaskStateProjectionRecord] = field(
        default_factory=dict
    )
    terminalization_records: Dict[str, TaskTerminalizationRecord] = field(
        default_factory=dict
    )


@dataclass
class RuntimeOwnerIdentity:
    owner_agent_id: Optional[str] = None
    owner_agent_name: Optional[str] = None
    team_id: Optional[str] = None
    owner_named_agent_type: Optional[str] = None


DEFAULT_ARCHIVED_LINEAGE_CACHE_SIZE = 1024

_CALLBACK_LOGGER = logging.getLogger(__name__)


@dataclass(slots=True, repr=False)
class TaskLifecycleCallbackRegistry:
    """In-process task lifecycle callbacks owned by a TaskManager instance (C11)."""

    # Called once after a task is archived to completed_tasks and before it is
    # removed from memory (``add_task_archive_callback``).
    _archive_callbacks: list[Callable[[str, str], None]] = field(default_factory=list)
    # Called once when protocol 1 custody first confirms for a task
    # (``add_task_custody_confirmed_callback``).
    _custody_confirmed_callbacks: list[Callable[[str], None]] = field(default_factory=list)
    # Called for successful terminal transitions.
    _terminal_callbacks: list[Callable[[str, ProgressState, str], None]] = field(default_factory=list)
    # Called for a task another agent took over, before it is dropped
    # (``add_task_release_callback``).
    _release_callbacks: list[Callable[[str, Optional[str]], None]] = field(default_factory=list)

    def add_archive_callback(self, callback: Callable[[str, str], None]) -> None:
        if callback not in self._archive_callbacks:
            self._archive_callbacks.append(callback)

    def clear_archive_callbacks(self) -> None:
        self._archive_callbacks.clear()

    def run_archive_callbacks(
        self, task_id: str, status: str, *, logger: logging.Logger | None = None
    ) -> None:
        active_logger = logger or _CALLBACK_LOGGER
        for callback in tuple(self._archive_callbacks):
            try:
                callback(task_id, status)
            except Exception:
                # The archive row is already committed; finished-task recovery catches missed callbacks.
                active_logger.exception(
                    "Task archive callback failed. event=task_archive_callback_failed task_id=%s status=%s",
                    task_id,
                    status,
                )

    def add_custody_confirmed_callback(self, callback: Callable[[str], None]) -> None:
        if callback not in self._custody_confirmed_callbacks:
            self._custody_confirmed_callbacks.append(callback)

    def clear_custody_confirmed_callbacks(self) -> None:
        self._custody_confirmed_callbacks.clear()

    def run_custody_confirmed_callbacks(
        self, task_id: str, *, logger: logging.Logger | None = None
    ) -> None:
        active_logger = logger or _CALLBACK_LOGGER
        for callback in tuple(self._custody_confirmed_callbacks):
            try:
                callback(task_id)
            except Exception:
                # Custody is already confirmed and persisted; periodic recovery will retry.
                active_logger.exception(
                    "Task custody-confirmed callback failed. event=task_custody_confirmed_callback_failed task_id=%s",
                    task_id,
                )

    def add_terminal_callback(self, callback: Callable[[str, ProgressState, str], None]) -> None:
        if callback not in self._terminal_callbacks:
            self._terminal_callbacks.append(callback)

    def clear_terminal_callbacks(self) -> None:
        self._terminal_callbacks.clear()

    def run_terminal_callbacks(
        self, task_id: str, state: ProgressState, timestamp: str, *, logger: logging.Logger | None = None
    ) -> None:
        active_logger = logger or _CALLBACK_LOGGER
        state_label = state.value if hasattr(state, "value") else state
        for callback in tuple(self._terminal_callbacks):
            try:
                callback(task_id, state, timestamp)
            except Exception:
                active_logger.exception(
                    "Task terminal callback failed. event=task_terminal_callback_failed task_id=%s state=%s",
                    task_id,
                    state_label,
                )

    def add_release_callback(self, callback: Callable[[str, Optional[str]], None]) -> None:
        if callback not in self._release_callbacks:
            self._release_callbacks.append(callback)

    def clear_release_callbacks(self) -> None:
        self._release_callbacks.clear()

    def run_release_callbacks(
        self,
        task_id: str,
        reason: str | None,
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        active_logger = logger or _CALLBACK_LOGGER
        for callback in tuple(self._release_callbacks):
            try:
                callback(task_id, reason)
            except Exception:
                # The task is still dropped: its new holder runs it.
                active_logger.exception(
                    "Task release callback failed. event=task_release_callback_failed task_id=%s reason=%s",
                    task_id,
                    reason,
                )


@dataclass(slots=True, repr=False)
class ArchivedLineageCache:
    """Bounded in-process cache of archive row ids for skipped duplicate archives (not persisted)."""

    maxsize: int = DEFAULT_ARCHIVED_LINEAGE_CACHE_SIZE
    _entries: dict[str, str] = field(default_factory=dict)

    def remember(self, task_id: str, archive_id: str) -> None:
        """Record ``archive_id`` for ``task_id`` and evict the oldest entry past ``maxsize``."""
        self._entries.pop(task_id, None)
        self._entries[task_id] = archive_id
        while len(self._entries) > self.maxsize:
            self._entries.pop(next(iter(self._entries)))

    def lookup(self, task_id: str) -> str | None:
        """Return the remembered ``archive_id`` for ``task_id``, if any."""
        archive_id = self._entries.get(task_id)
        return archive_id if isinstance(archive_id, str) and archive_id else None

    def __len__(self) -> int:
        return len(self._entries)


@dataclass(frozen=True)
class WorkflowRuntimeState:
    """The snapshot owner coordinates these records as one persistence unit."""

    task_state: TaskRuntimeState
    plan_state: PlanRuntimeState
    objective_state: ObjectiveRuntimeState
    execution_state: ExecutionRuntimeState

    def checkpoint(self) -> WorkflowRuntimeState:
        """Save field references before decoding replaces whole state collections."""
        return WorkflowRuntimeState(
            replace(self.task_state),
            replace(self.plan_state),
            replace(self.objective_state),
            replace(self.execution_state),
        )

    def restore(self, checkpoint: WorkflowRuntimeState) -> None:
        """Restore only these declared records, never arbitrary host attributes."""
        for name in ("task_state", "plan_state", "objective_state", "execution_state"):
            target, source = getattr(self, name), getattr(checkpoint, name)
            for item in fields(source):
                setattr(target, item.name, getattr(source, item.name))


# -- task-scoped records --------------------------------------------------------
#
# Why one table (2026-10-17): remove_task used to clear only some task-keyed
# maps. Resume notes, pause records, tool-call overrides, blockers and Plan and
# Objective links of finished tasks stayed in memory and in every later
# snapshot, growing with each finished task until a restart's restore dropped
# them. A takeover could also attach one snapshot's leftover note to the same
# task restored from another snapshot. Removal and restore each had their own
# idea of which entries belong to a task; this table is now the only one.


class KeepRule(StrEnum):
    """When an entry that names several tasks stays."""

    # Links between two tasks (a recovery task and the task it recovers, a
    # PlanStep task and its root) stay while either side is still active.
    WHILE_ANY = "while_any"
    # Records of one running task tree (leases, deferred mailbox events) go as
    # soon as any task they name leaves.
    WHILE_ALL = "while_all"


# (key, value, whole state) -> the ids of the tasks the entry belongs to.
EntryOwners = Callable[[Any, Any, "WorkflowRuntimeState"], tuple[Optional[str], ...]]


def _key_owner(key: Any, _value: Any, _state: "WorkflowRuntimeState") -> tuple[Optional[str], ...]:
    return (key,)


def _record_owners(*attributes: str) -> EntryOwners:
    def owners(_key: Any, record: Any, _state: "WorkflowRuntimeState") -> tuple[Optional[str], ...]:
        return tuple(getattr(record, attribute, None) for attribute in attributes)

    return owners


def _plan_owners(plan_id: Any, _value: Any, state: "WorkflowRuntimeState") -> tuple[Optional[str], ...]:
    # A plan -> Objective entry is a cache of a fact the Objective record also
    # holds; it is needed only while a task linked to that plan is active.
    return tuple(task_id for task_id, linked in state.plan_state.task_to_plan_id.items() if linked == plan_id)


@dataclass(frozen=True)
class TaskScopedField:
    """One task-scoped field and the tasks each of its entries belongs to."""

    state: str
    name: str
    owners: EntryOwners
    keep: KeepRule = KeepRule.WHILE_ANY
    # The RuntimeSnapshotV3 field holding the saved entries, when named differently.
    snapshot_name: Optional[str] = None

    def collection(self, workflow: "WorkflowRuntimeState") -> Any:
        return getattr(getattr(workflow, self.state), self.name)

    def entries(self, collection: Any) -> Iterator[tuple[Any, Any]]:
        """(key, value) pairs; a set of task ids has its members as keys."""
        if isinstance(collection, dict):
            yield from list(collection.items())
        else:
            yield from ((member, None) for member in list(collection))

    def is_kept(
        self,
        key: Any,
        value: Any,
        workflow: "WorkflowRuntimeState",
        *,
        held: Collection[str],
        active: Collection[str],
    ) -> bool:
        """Apply the keep rule to the entry's tasks among those the owner holds.

        ``held`` is every task the owner holds (before a removal, or in the
        saved snapshot); tasks outside it (another agent's) do not decide.
        """
        owners = [owner for owner in self.owners(key, value, workflow) if owner and owner in held]
        if not owners:
            return False
        if self.keep is KeepRule.WHILE_ALL:
            return all(owner in active for owner in owners)
        return any(owner in active for owner in owners)


# Order matters for restore: plan links before the plan -> Objective cache,
# and turn-action batches before their outbox records.
TASK_SCOPED_FIELDS: tuple[TaskScopedField, ...] = (
    TaskScopedField("task_state", "task_to_taskquery_list", _key_owner, snapshot_name="task_queries"),
    TaskScopedField("task_state", "recoverable_pause_records", _record_owners("task_id")),
    TaskScopedField("task_state", "partial_tool_call_limit_overrides", _key_owner),
    TaskScopedField("task_state", "runtime_resume_directives", _key_owner),
    TaskScopedField("task_state", "human_interaction_blockers", _key_owner),
    TaskScopedField("plan_state", "task_to_plan_id", _key_owner),
    TaskScopedField("plan_state", "recovery_links", _record_owners("original_task_id", "recovery_task_id")),
    TaskScopedField("plan_state", "plan_step_task_links", _record_owners("root_task_id", "step_task_id")),
    TaskScopedField("plan_state", "final_review_attempt_counts", _key_owner),
    TaskScopedField("plan_state", "final_review_pending_task_ids", _key_owner),
    TaskScopedField("objective_state", "task_to_objective_id", _key_owner),
    TaskScopedField("objective_state", "plan_to_objective_id", _plan_owners),
    TaskScopedField("execution_state", "turn_action_batches", _record_owners("source_task_id")),
    TaskScopedField("execution_state", "turn_action_outbox", _record_owners("source_task_id")),
    TaskScopedField(
        "execution_state", "runtime_leases", _record_owners("root_task_id", "source_task_id"),
        keep=KeepRule.WHILE_ALL,
    ),
    TaskScopedField(
        "execution_state", "runtime_mailbox_events",
        _record_owners("root_task_id", "local_task_id", "related_task_id"), keep=KeepRule.WHILE_ALL,
    ),
    TaskScopedField("execution_state", "task_state_projection_records", _record_owners("task_id")),
    TaskScopedField("execution_state", "terminalization_records", _record_owners("task_id")),
)

# The task records themselves and their structure, kept by remove_task and
# runtime_snapshot_codec._restore_task_relations directly: these say which
# tasks exist and how they relate, rather than belonging to one task.
TASK_STRUCTURE_FIELDS: frozenset[tuple[str, str]] = frozenset({
    ("task_state", "tasks"),
    ("task_state", "subtask_to_parent_map"),
    ("task_state", "task_to_subtask_list"),
    ("task_state", "task_queue"),
    ("task_state", "current_in_progress_task_id"),
    ("task_state", "waiting_top_level_task_ids"),
})


def forget_task_records(workflow: WorkflowRuntimeState, task_id: str) -> dict[str, int]:
    """Drop the task-scoped entries that no longer belong to an active task.

    Call before the task leaves ``task_state.tasks``. Only entries naming
    ``task_id`` are decided. Returns how many entries each field dropped.
    """
    held = set(workflow.task_state.tasks) | {task_id}
    active = held - {task_id}
    doomed: list[tuple[TaskScopedField, Any]] = []
    for scoped in TASK_SCOPED_FIELDS:
        collection = scoped.collection(workflow)
        for key, value in scoped.entries(collection):
            if task_id not in scoped.owners(key, value, workflow):
                continue
            if not scoped.is_kept(key, value, workflow, held=held, active=active):
                doomed.append((scoped, key))
    # Decide everything before deleting: the plan -> Objective cache reads the
    # task's plan link to find its owners.
    dropped: dict[str, int] = {}
    for scoped, key in doomed:
        collection = scoped.collection(workflow)
        if isinstance(collection, dict):
            collection.pop(key, None)
        else:
            collection.discard(key)
        dropped[scoped.name] = dropped.get(scoped.name, 0) + 1
    return dropped


def cache_task_objective(
    task_state: TaskRuntimeState, objective_state: ObjectiveRuntimeState, task_id: str, objective_id: str,
) -> None:
    """Remember a task's Objective only while this agent holds the task.

    Writers that walk an Objective's or plan's related tasks see finished tasks
    too; caching those recreated links forget_task_records had dropped.
    """
    if task_id in task_state.tasks:
        objective_state.task_to_objective_id[task_id] = objective_id


def cache_plan_objective(
    plan_state: PlanRuntimeState, objective_state: ObjectiveRuntimeState, plan_id: str, objective_id: str,
) -> None:
    """Remember a plan's Objective only while a task this agent holds follows the plan."""
    if plan_id in plan_state.task_to_plan_id.values():
        objective_state.plan_to_objective_id[plan_id] = objective_id

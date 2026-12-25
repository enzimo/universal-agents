"""Objective lifecycle coordination for TaskManager."""

from __future__ import annotations

from storage.task_manager_ports import ObjectiveChange, ObjectiveCoordinatorOperations
from storage.task_runtime_state import RuntimeOwnerIdentity
from storage.task_runtime_state import ObjectiveRuntimeState
from storage.task_runtime_state import PlanRuntimeState
from storage.task_runtime_state import TaskRuntimeState
from storage.task_runtime_state import cache_plan_objective, cache_task_objective
import contextlib
import hashlib
import json
import logging
from storage.change_ledger import ChangeRefused
from storage.durable_owner_scope_repository import DurableOwnerScopeRepository
from storage.objective_changes import (
    ObjectiveWriter,
    planned_objective_plan_step_dates_update,
)
from storage.objective_repository import ObjectiveRepository, ObjectiveView
from storage.objective_work_repository import ObjectiveWorkRepository
from custom_agents.task_manager_plans import PlanCoordinator, advance_step_timestamp

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence

from storage.task_records import TaskInfo
from custom_agents.task_manager_terminalization import run_fail_task_sync
from custom_messages.contracts.common_v1 import (
    CALENDAR_DATE_PATTERN,
    format_decimal_string,
    require_record_id,
    validate_calendar_date,
    validate_date_range,
    validate_finite_number,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import ExecutionPlanItem, Task
from custom_messages.enums import (
    ChangeRefusal,
    MessageMetaType,
    ObjectiveCompletionPolicy,
    ObjectiveCriterionStatus,
    ObjectiveEventType,
    ObjectiveHorizon,
    ObjectiveMeasurementDirection,
    ObjectiveNeedState,
    ObjectivePriority,
    ObjectiveProposalState,
    ObjectiveStatus,
    PlanStatus,
    ProgressState,
    RequesterType,
    TaskActivityStage,
    TaskActivityType,
    TaskHistoryImportance,
    TaskHistorySource,
    TaskHistoryType,
)
from custom_messages.records.objectives import (
    MAX_OBJECTIVE_MEASUREMENT_POINTS,
    MAX_OBJECTIVE_MEASUREMENTS,
    MAX_OBJECTIVE_NEEDS,
    MAX_OBJECTIVE_PROPOSALS,
    ObjectiveEventRecord,
    ObjectiveHeartbeatLink,
    ObjectiveMeasurementPoint,
    ObjectiveMeasurementRecord,
    ObjectiveNeedRecord,
    ObjectiveProposalOption,
    ObjectiveProposalRecord,
    ObjectiveRecord,
    ObjectiveScheduleLink,
    ObjectiveSuccessCriterion,
)
from custom_messages.records.plans import PlanRecord, PlanStepRecord
from id_generation import new_id

class _UnsetSentinel(Enum):
    UNSET = "UNSET"


_UNSET: Any = _UnsetSentinel.UNSET


class ObjectiveSaveFailed(RuntimeError):
    """An Objective change was not written to the store.

    Raised by ``ObjectiveCoordinator`` writes for changes that a tool
    call or a person's command asked for, so the reply says the change was
    not saved instead of returning the changed record as if it were.
    """

    def __init__(self, objective_id: str) -> None:
        super().__init__(
            f"The change to Objective {objective_id} was not saved. "
            "Try again later; if it keeps failing, tell the person."
        )
        self.objective_id = objective_id


class ObjectiveReadFailed(RuntimeError):
    """A required Objective read failed during a safety check (such as need cycle detection, F6)."""


def _deterministic_tracking_id(
    prefix: str,
    *,
    writer: Optional[ObjectiveWriter],
    objective_id: str,
    content: Dict[str, Any],
    existing_ids: set[str],
) -> str:
    """Derive a stable ID from request identity and content when the caller omitted one (F3).

    Identical retries by the same request after a person's ``use_change`` approval produce the
    exact same ID, field keys, and planned digest. If the derived ID is already present on the
    stored record (a distinct deliberate duplicate after an earlier commit), falls back to a
    fresh ID so uniqueness is preserved.
    """
    writer_scope = ""
    if writer is not None:
        writer_scope = (
            f"{writer.team_id}:{writer.writer.kind.value}:"
            f"{writer.writer.request_id or writer.writer.effective_coordination_id}:"
            f"{writer.writer.person_id}"
        )
    canonical = json.dumps(
        {"prefix": prefix, "writer": writer_scope, "objective_id": objective_id, "content": content},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    candidate = f"{prefix}_{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:16]}"
    if candidate not in existing_ids:
        return candidate
    return new_id(prefix)


class ObjectiveTrackingRefused(ValueError):
    """An Objective tracking mutation was refused by validation or domain rules.

    Subclasses ``ValueError`` for callers expecting input refusals, while
    staying distinct from Pydantic ``ValidationError`` and other store/load
    errors so ``_commit_change`` keeps wrapping unexpected failures in
    ``ObjectiveSaveFailed``.
    """


# Statuses a person set that a task-end review keeps, with the review's
# conclusion. Before this, a task that ended while its Objective was paused or
# being deleted set the Objective active or blocked again, with its schedules
# and work policy still off and Resume no longer offered.
_HELD_REVIEW_CONCLUSIONS = {
    ObjectiveStatus.PAUSED: "objective_paused",
    ObjectiveStatus.DELETING: "objective_deletion_pending",
}


@dataclass
class _TaskEndReview:
    """One task-end review: what was read before the store transaction, and what it concluded."""

    task_id: str
    terminal_state: str
    timestamp: str
    summary: Optional[str]
    active_task_ids: List[str]
    active_plan_ids: List[str]
    conclusion: str = ""
    decision_summary: str = ""
    # The review decided the Objective's status (its last linked work ended).
    decided_status: bool = False


class ObjectiveCoordinator:
    """Manager-owned Objective creation, linking, progress, and lifecycle."""

    def __init__(
        self,
        *,
        operations: ObjectiveCoordinatorOperations,
        identity: RuntimeOwnerIdentity,
        objective_state: ObjectiveRuntimeState,
        plan_state: PlanRuntimeState,
        task_state: TaskRuntimeState,
        logger: logging.Logger,
        durable_owner_scope_repository: DurableOwnerScopeRepository,
        objective_repository: ObjectiveRepository,
        objective_work_repository: ObjectiveWorkRepository | None,
        plan_coordinator: PlanCoordinator,
    ) -> None:
        self.operations = operations
        self.identity = identity
        self.objective_state = objective_state
        self.plan_state = plan_state
        self.task_state = task_state
        self._logger = logger
        self.durable_owner_scope_repository = durable_owner_scope_repository
        self.objective_repository = objective_repository
        self.objective_work_repository = objective_work_repository
        self.plan_coordinator = plan_coordinator


    @staticmethod
    def _objective_terminal_statuses() -> set[ObjectiveStatus]:
        return {
            ObjectiveStatus.SATISFIED,
            ObjectiveStatus.FAILED,
            ObjectiveStatus.CANCELLED,
            ObjectiveStatus.ABANDONED,
            ObjectiveStatus.DELETED,
        }

    @staticmethod
    def _plan_terminal_statuses() -> set[PlanStatus]:
        return {
            PlanStatus.COMPLETED,
            PlanStatus.FAILED,
            PlanStatus.CANCELLED,
            PlanStatus.ABANDONED,
        }

    def _stamp(self, objective: ObjectiveRecord) -> None:
        """The team lead's fields and the write time, set on every record this coordinator writes."""
        objective.owner_agent_name = objective.owner_agent_name or self.identity.owner_agent_name
        objective.team_id = objective.team_id or self.identity.team_id
        objective.owner_named_agent_type = objective.owner_named_agent_type or self.identity.owner_named_agent_type
        objective.updated_at = datetime.now(timezone.utc).isoformat()

    def _remember_links(self, objective: ObjectiveRecord) -> None:
        """Point the plan and task lookups at a stored Objective (only after the write)."""
        # Only links of tasks and plans this agent holds: the Objective lists
        # finished ones too (task_runtime_state.TASK_SCOPED_FIELDS).
        for plan_id in [objective.current_plan_id, *objective.plan_ids]:
            if plan_id:
                cache_plan_objective(self.plan_state, self.objective_state, plan_id, objective.objective_id)
        for task_id in objective.related_task_ids + objective.recovery_task_ids:
            if task_id:
                cache_task_objective(self.task_state, self.objective_state, task_id, objective.objective_id)

    def _save_failed(self, objective_id: str, exc: BaseException) -> ObjectiveSaveFailed:
        self._logger.error(
            "An Objective change was not saved. event=objective_save_failed objective_id=%s error=%s",
            objective_id,
            exc,
        )
        return ObjectiveSaveFailed(objective_id)

    def _insert_objective(
        self, objective: ObjectiveRecord, *, writer: Optional[ObjectiveWriter] = None
    ) -> None:
        """Store a new Objective, or raise ``ObjectiveSaveFailed``."""
        if not self.operations.objectives_enabled():
            self._logger.error(
                "An Objective change was not saved because Objectives are off. "
                "event=objective_save_failed objective_id=%s reason=objectives_disabled",
                objective.objective_id,
            )
            raise ObjectiveSaveFailed(objective.objective_id)
        objective.owner_agent_id = self.operations.durable_manager_scope_id()
        self._stamp(objective)
        try:
            self.objective_repository.insert_objective(objective, writer=writer)
        except ChangeRefused:
            raise
        except Exception as exc:
            raise self._save_failed(objective.objective_id, exc) from exc
        self._remember_links(objective)

    def _commit_change(
        self,
        objective_id: Optional[str],
        change: ObjectiveChange,
        *,
        expected_version: Optional[str] = None,
        writer: Optional[ObjectiveWriter] = None,
    ) -> Optional[ObjectiveRecord]:
        """Apply ``change`` to the stored Objective in one store transaction.

        Returns the record after the change (unchanged when ``change`` returns
        False), or None when there is no such Objective. A failed write raises
        ``ObjectiveSaveFailed``. With ``expected_version`` (an agent's edit)
        the store raises ``ChangeRefused`` (``changed_since_read``) when the
        Objective changed since the agent read it; that passes through to the
        caller, which reports it. ``change`` runs inside the transaction, so
        it only edits the record: it reports a refusal through its own state,
        never by writing anything else.
        """
        if not objective_id or not self.operations.objectives_enabled() or not self.identity.owner_agent_id:
            return None
        scope = self.operations.durable_manager_scope_id()
        if not scope:
            return None

        def stamped(objective: ObjectiveRecord) -> bool:
            if not change(objective):
                return False
            self._stamp(objective)
            return True

        try:
            objective = self.objective_repository.change_objective(
                objective_id,
                owner_agent_id=scope,
                change=stamped,
                expected_version=expected_version,
                writer=writer,
            )
        except (ChangeRefused, ObjectiveTrackingRefused):
            raise
        except Exception as exc:
            raise self._save_failed(objective_id, exc) from exc
        if objective is not None:
            self._remember_links(objective)
        return objective

    def change_objective(
        self,
        objective_id: str,
        change: ObjectiveChange,
        *,
        step: Optional[str] = None,
        expected_version: Optional[str] = None,
        writer: Optional[ObjectiveWriter] = None,
    ) -> Optional[ObjectiveRecord]:
        """Change the stored Objective in one store transaction; the way to change one from outside this class.

        Why: a copy of the record kept and saved later would erase whatever
        was stored in between (a work-policy event, a progress update, a
        schedule or task link), also from another team lead process. The
        store applies ``change`` to the stored row inside its write
        transaction (``ObjectiveRepository.change_objective``), so nothing a
        change does not touch is ever written back from an older copy.
        Callers still run this inside a task operation, so their own steps
        happen in order.

        ``change`` edits the record in place and returns False when there is
        nothing to save. Returns the record after the change, or None when the
        Objective does not exist. Without ``step`` a failed save raises
        ``ObjectiveSaveFailed``. With ``step`` (trusted bookkeeping nobody
        waits on: a task starting, ending or gaining a subtask, a plan
        following its task, a work session recording progress) the failure is
        logged with the step and None is returned: their own records are
        stored elsewhere, so only the Objective's copy of the change is lost.
        Bookkeeping passes no ``expected_version``, so it is never refused.
        """
        if step is None:
            return self._commit_change(objective_id, change, expected_version=expected_version, writer=writer)
        try:
            return self._commit_change(objective_id, change, expected_version=expected_version, writer=writer)
        except ObjectiveSaveFailed:
            self._log_skipped(objective_id, step)
            return None

    def _log_skipped(self, objective_id: Optional[str], step: str) -> None:
        self._logger.warning(
            "Went on without the Objective change. event=objective_save_skipped objective_id=%s step=%s",
            objective_id,
            step,
        )

    def _append_objective_event(
        self,
        objective: ObjectiveRecord,
        event_type: ObjectiveEventType,
        summary: str,
        *,
        task_id: Optional[str] = None,
        plan_id: Optional[str] = None,
        schedule_id: Optional[str] = None,
        heartbeat_item_id: Optional[str] = None,
        user_visible: bool = False,
        details: Optional[Dict[str, Any]] = None,
        timestamp: Optional[str] = None,
    ) -> ObjectiveEventRecord:
        event = ObjectiveEventRecord(
            event_type=event_type,
            summary=summary.strip(),
            task_id=task_id,
            plan_id=plan_id,
            schedule_id=schedule_id,
            heartbeat_item_id=heartbeat_item_id,
            user_visible=user_visible,
            details=details or {},
            created_at=timestamp or datetime.now(timezone.utc).isoformat(),
        )
        objective.event_log.append(event)
        if len(objective.event_log) > 200:
            objective.event_log = objective.event_log[-200:]
        return event

    def _get_objective_record(self, objective_id: Optional[str]) -> Optional[ObjectiveRecord]:
        if not objective_id or not self.operations.objectives_enabled() or not self.identity.owner_agent_id:
            return None
        try:
            return self.objective_repository.get_objective(
                objective_id,
                owner_agent_id=self.operations.durable_manager_scope_id(),
            )
        except Exception as exc:
            self._logger.error("Failed to load objective %s: %s", objective_id, exc)
            return None

    def _read_objective_record_strict(self, objective_id: str) -> Optional[ObjectiveRecord]:
        """Read one Objective without swallowing storage errors (returns None only when confirmed missing, F6)."""
        if not objective_id or not self.operations.objectives_enabled() or not self.identity.owner_agent_id:
            return None
        try:
            return self.objective_repository.get_objective(
                objective_id,
                owner_agent_id=self.operations.durable_manager_scope_id(),
            )
        except Exception as exc:
            self._logger.error("Failed to read objective %s during safety check: %s", objective_id, exc)
            raise ObjectiveReadFailed(
                f"Could not verify Objective dependencies because Objective '{objective_id}' could not be read. "
                "Try again shortly."
            ) from exc

    def _get_objective_for_plan_id(self, plan_id: Optional[str]) -> Optional[ObjectiveRecord]:
        if not plan_id or not self.operations.objectives_enabled() or not self.identity.owner_agent_id:
            return None
        objective_id = self.objective_state.plan_to_objective_id.get(plan_id)
        if objective_id:
            objective = self._get_objective_record(objective_id)
            if objective is not None:
                return objective
        try:
            objective = self.objective_repository.get_objective_by_plan(
                plan_id,
                owner_agent_id=self.operations.durable_manager_scope_id(),
            )
        except Exception as exc:
            self._logger.error("Failed to load objective for plan %s: %s", plan_id, exc)
            return None
        if objective is not None:
            cache_plan_objective(self.plan_state, self.objective_state, plan_id, objective.objective_id)
        return objective

    def _get_task_objective_id_from_context(self, task_id: Optional[str]) -> Optional[str]:
        """The task's Objective from its links, else from searching Objective records."""
        if not task_id or not self.operations.objectives_enabled():
            return None
        return self._objective_id_from_task_links(task_id) or self._objective_id_from_records(task_id)

    def _parent_of(self, task_id: str, task_info: Optional[TaskInfo]) -> Optional[str]:
        parent_task_id = task_info.task.parent_task_id if task_info is not None else None
        return parent_task_id or self.task_state.subtask_to_parent_map.get(task_id)

    def _objective_id_from_task_links(self, task_id: Optional[str]) -> Optional[str]:
        """The task's Objective from links this agent holds: its own, its parent's or its plan's.

        Never searches Objective records by task id text; that is
        ``_objective_id_from_records``.
        """
        if not task_id or not self.operations.objectives_enabled():
            return None
        existing_objective_id = self.objective_state.task_to_objective_id.get(task_id)
        if existing_objective_id:
            return existing_objective_id
        task_info = self.operations.get_task_info(task_id)
        objective_id = getattr(task_info.meta, "objective_id", None) if task_info else None
        parent_task_id = self._parent_of(task_id, task_info)
        if not objective_id and parent_task_id:
            objective_id = self._objective_id_from_task_links(parent_task_id)
        if not objective_id:
            objective_id = self._objective_id_from_plan_link(task_id)
        if objective_id:
            cache_task_objective(self.task_state, self.objective_state, task_id, objective_id)
        return objective_id

    def _objective_id_from_plan_link(self, task_id: str) -> Optional[str]:
        plan_id = self.plan_state.task_to_plan_id.get(task_id)
        if not plan_id:
            return None
        objective_id = self.objective_state.plan_to_objective_id.get(plan_id)
        if objective_id:
            return objective_id
        objective = self._get_objective_for_plan_id(plan_id)
        return objective.objective_id if objective is not None else None

    def _objective_id_from_records(self, task_id: str) -> Optional[str]:
        """Search Objective records for the task (its parent first) and remember the links."""
        parent_task_id = self._parent_of(task_id, self.operations.get_task_info(task_id))
        objective_id = self._objective_id_from_records(parent_task_id) if parent_task_id else None
        if not objective_id and self.identity.owner_agent_id:
            objective_id = self._search_objective_by_task(task_id)
        if objective_id:
            cache_task_objective(self.task_state, self.objective_state, task_id, objective_id)
        return objective_id

    def _search_objective_by_task(self, task_id: str) -> Optional[str]:
        try:
            objective = self.objective_repository.get_objective_by_task(
                task_id,
                owner_agent_id=self.operations.durable_manager_scope_id(),
            )
        except Exception as exc:
            self._logger.error("Failed to load objective for task %s: %s", task_id, exc)
            return None
        if objective is None:
            return None
        for objective_plan_id in [objective.current_plan_id, *objective.plan_ids]:
            if objective_plan_id:
                cache_plan_objective(self.plan_state, self.objective_state, objective_plan_id, objective.objective_id)
        return objective.objective_id

    def _get_task_objective_record(self, task_id: Optional[str]) -> Optional[ObjectiveRecord]:
        return self._get_objective_record(self._get_task_objective_id_from_context(task_id))

    def _objective_activity_context(
        self,
        task_id: Optional[str],
        plan_id: Optional[str] = None,
    ) -> Dict[str, Optional[str]]:
        objective = self._get_task_objective_record(task_id)
        if objective is None:
            objective = self._get_objective_for_plan_id(plan_id)
        if objective is None:
            return {"objective_id": None, "objective_title": None}
        return {"objective_id": objective.objective_id, "objective_title": objective.title}

    @staticmethod
    def _coerce_objective_status(status: ObjectiveStatus | str) -> ObjectiveStatus:
        return status if isinstance(status, ObjectiveStatus) else ObjectiveStatus(str(status))

    @staticmethod
    def _coerce_objective_horizon(horizon: ObjectiveHorizon | str) -> ObjectiveHorizon:
        return horizon if isinstance(horizon, ObjectiveHorizon) else ObjectiveHorizon(str(horizon))

    @staticmethod
    def _coerce_objective_priority(priority: ObjectivePriority | str) -> ObjectivePriority:
        return priority if isinstance(priority, ObjectivePriority) else ObjectivePriority(str(priority))

    @staticmethod
    def _coerce_objective_completion_policy(
        completion_policy: ObjectiveCompletionPolicy | str,
    ) -> ObjectiveCompletionPolicy:
        return (
            completion_policy
            if isinstance(completion_policy, ObjectiveCompletionPolicy)
            else ObjectiveCompletionPolicy(str(completion_policy))
        )

    @staticmethod
    def _coerce_objective_criterion_status(
        status: ObjectiveCriterionStatus | str,
    ) -> ObjectiveCriterionStatus:
        return status if isinstance(status, ObjectiveCriterionStatus) else ObjectiveCriterionStatus(str(status))

    @staticmethod
    def _build_objective_success_criteria(
        success_criteria: Optional[List[Any]],
    ) -> List[ObjectiveSuccessCriterion]:
        criteria: List[ObjectiveSuccessCriterion] = []
        for raw_criterion in success_criteria or []:
            if isinstance(raw_criterion, ObjectiveSuccessCriterion):
                criteria.append(raw_criterion)
            elif isinstance(raw_criterion, dict):
                criteria.append(ObjectiveSuccessCriterion.model_validate(raw_criterion))
            elif str(raw_criterion or "").strip():
                criteria.append(ObjectiveSuccessCriterion(description=str(raw_criterion).strip()))
        return criteria

    @staticmethod
    def _coerce_objective_creation_mode(creation_mode: str) -> str:
        normalized = str(creation_mode or "promote_task").strip().lower()
        aliases = {
            "promote": "promote_task",
            "promote_current_task": "promote_task",
            "promote_task": "promote_task",
            "spawn": "spawn_task",
            "spawn_new_task": "spawn_task",
            "spawn_task": "spawn_task",
            "create_workstream": "spawn_task",
        }
        if normalized not in aliases:
            raise ValueError("Objective creation_mode must be promote_task or spawn_task.")
        return aliases[normalized]

    @staticmethod
    def _initial_objective_plan_summary(
        *,
        title: str,
        desired_outcome: str,
        why: str,
        creation_mode: str,
    ) -> str:
        mode_summary = (
            "The source task has been promoted into durable Objective work."
            if creation_mode == "promote_task"
            else "This is a separate Objective workstream spawned from another task."
        )
        return "\n".join(
            [
                f"Objective: {title.strip()}",
                f"Desired outcome: {desired_outcome.strip()}",
                f"Rationale: {why.strip()}",
                f"Creation mode: {creation_mode}. {mode_summary}",
                "Next step: refine this plan and activate runtime plan-step execution when staged execution is needed.",
            ]
        )

    def _ensure_initial_objective_plan(
        self,
        *,
        task_id: str,
        title: str,
        desired_outcome: str,
        why: str,
        creation_mode: str,
        current_focus: Optional[str],
    ) -> Optional[str]:
        existing_plan_id = self.operations.get_task_plan_id(task_id)
        if existing_plan_id:
            existing_plan = self.operations.get_plan(existing_plan_id)
            if existing_plan is not None and existing_plan.objective_id:
                # One Plan belongs to one Objective. Even an administrator
                # must not turn a team Plan into their personal Plan by
                # promoting a task that already shares it.
                self._logger.warning(
                    "Cannot promote a task whose Plan already belongs to an Objective. "
                    "event=objective_creation_plan_already_owned task_id=%s plan_id=%s objective_id=%s",
                    task_id, existing_plan_id, existing_plan.objective_id,
                )
                raise ValueError(
                    "This task's Plan already belongs to an Objective. "
                    "Use creation_mode='spawn_task' to create separate Objective work."
                )
            self.operations.sync_plan_from_task(task_id, create=True)
            return existing_plan_id

        plan_summary = self._initial_objective_plan_summary(
            title=title,
            desired_outcome=desired_outcome,
            why=why,
            creation_mode=creation_mode,
        )
        digest = self.operations.set_task_plan(
            task_id,
            plan_summary,
            goal_summary=desired_outcome.strip(),
            current_focus=(current_focus or "Initial Objective planning").strip(),
            rationale=why.strip(),
            source=TaskHistorySource.SYSTEM,
            log_history=True,
        )
        if digest is None:
            return None
        return self.operations.get_task_plan_id(task_id)

    def _build_spawned_objective_task(
        self,
        *,
        source_task_info: TaskInfo,
        objective_id: str,
        title: str,
        desired_outcome: str,
        why: str,
        root_conversation_id: Optional[str],
    ) -> Optional[TaskInfo]:
        task_id = new_id("objective_task")
        problem_statement = "\n".join(
            [
                f"Objective workstream: {title.strip()}",
                f"Desired outcome: {desired_outcome.strip()}",
                f"Why this exists: {why.strip()}",
                "",
                "This task is the root task for a durable Objective created from another task.",
                "Refine the plan, execute near-term work, and use runtime plan-step execution when staged work is needed.",
            ]
        )
        task = Task(
            task_id=task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement=problem_statement,
        )
        header: MessageHeader = source_task_info.header.model_copy(deep=True)
        header.from_agent_id = self.identity.owner_agent_id or header.from_agent_id
        header.to_routing_path = self.identity.owner_agent_id or header.to_routing_path
        header.response_routing_key = self.identity.owner_agent_id or header.response_routing_key

        meta: MessageMeta = source_task_info.meta.model_copy(deep=True)
        meta.msg_correlation_id = f"objective_corr_{task_id}"
        meta.conversation_id = root_conversation_id or new_id("obj_conv")
        meta.followup_to_task_id = None
        meta.is_response_requested = False
        meta.to_agent_name = self.identity.owner_agent_name
        meta.to_named_agent_type = self.identity.owner_named_agent_type
        # The Objective row does not exist until its initial Plan is ready. Link
        # the accepted Task immediately afterward to avoid treating expected
        # creation-ordering as an unknown-Objective anomaly.
        meta.objective_id = None
        meta.requester_type = meta.requester_type or RequesterType.AGENT_REQUESTER

        # The Objective's root task works for its source task's person.
        if not self.operations.add_task(
            task, header, meta, owner_person_id=source_task_info.owner_person_id
        ):
            return None
        objective_task_info = self.operations.get_task_info(task_id)
        if objective_task_info is None:
            return None
        objective_task_info.meta.objective_id = objective_id
        self.operations.append_history_entry(
            task_id,
            f"Created Objective root task for `{objective_id}`: {title.strip()}",
            source=TaskHistorySource.SYSTEM,
            entry_type=TaskHistoryType.TASK_EVENT,
            importance=TaskHistoryImportance.HIGH,
            related_task_id=source_task_info.task.task_id,
            tracks_to_plan=False,
            details={
                "action": "create_objective_root_task",
                "objective_id": objective_id,
                "created_by_task_id": source_task_info.task.task_id,
                "creation_mode": "spawn_task",
            },
        )
        return objective_task_info

    def get_objective(self, objective_id: str) -> Optional[ObjectiveRecord]:
        return self._get_objective_record(objective_id)

    def get_user_owned_objective(
        self,
        objective_id: str,
        *,
        owner_canonical_user_id: str,
        team_id: str,
        adopt_live_custody: bool = True,
    ) -> Optional[ObjectiveRecord]:
        """Resolve human ownership independently of the current manager process."""

        objective = self.objective_repository.get_objective_for_user(
            objective_id,
            owner_canonical_user_id=owner_canonical_user_id,
            team_id=team_id,
        )
        if objective is None or not adopt_live_custody:
            return objective
        durable_owner = self.operations.durable_manager_scope_id()
        if objective.owner_agent_id == durable_owner:
            return objective
        if not durable_owner or not self.identity.owner_named_agent_type:
            raise RuntimeError(
                "Objective recovery requires initialized TeamArchitect custody."
            )
        self.durable_owner_scope_repository.adopt_user_owned_objective(
            objective_id=objective.objective_id,
            owner_canonical_user_id=owner_canonical_user_id,
            team_id=team_id,
            named_agent_type=self.identity.owner_named_agent_type,
            durable_owner_agent_id=durable_owner,
            include_objective_work=self.objective_work_repository is not None,
        )
        return self.objective_repository.get_objective(
            objective.objective_id,
            owner_agent_id=durable_owner,
        )

    def list_user_owned_objectives(
        self,
        *,
        owner_canonical_user_id: str,
        team_id: str,
        limit: int = 100,
        include_closed: bool = False,
    ) -> List[ObjectiveRecord]:
        return self.objective_repository.list_objectives_for_user(
            owner_canonical_user_id=owner_canonical_user_id,
            team_id=team_id,
            limit=limit,
            include_closed=include_closed,
        )

    def get_task_objective_id(self, task_id: str) -> Optional[str]:
        return self._get_task_objective_id_from_context(task_id)

    def objective_id_for_task_end(self, task_id: str) -> Optional[str]:
        """The Objective a task works for, read from its links before it is archived.

        The terminal paths call this before archiving, because archiving
        forgets the task's links (task_runtime_state.forget_task_records), and
        pass the id to ``review_objective_after_task_terminal``. It never
        searches Objective records by task id text.
        """
        return self._objective_id_from_task_links(task_id)

    def link_incoming_task_to_objective(
        self,
        task_id: str,
        objective_id: str,
    ) -> Optional[ObjectiveRecord]:
        """Link a newly accepted manager Task to an Objective and its active Plan."""
        objective = self._get_objective_record(objective_id)
        if objective is None:
            self._logger.warning(
                "Ignoring unknown Objective linkage on incoming task. task_id=%s objective_id=%s",
                task_id,
                objective_id,
            )
            return None

        self.objective_state.task_to_objective_id[task_id] = objective.objective_id

        def link_task(stored: ObjectiveRecord) -> bool:
            if task_id in stored.related_task_ids:
                return False
            stored.related_task_ids.append(task_id)
            self._append_objective_event(
                stored,
                ObjectiveEventType.TASK_LINKED,
                f"Linked incoming task {task_id} to objective.",
                task_id=task_id,
                user_visible=False,
            )
            return True

        # Merged into the stored record: an agent's edit made meanwhile stays.
        objective = self.change_objective(objective.objective_id, link_task, step="incoming_task_linked") or objective

        current_plan = self.operations.get_plan(objective.current_plan_id) if objective.current_plan_id else None
        if current_plan is None or current_plan.status != PlanStatus.ACTIVE:
            return objective
        if self.plan_coordinator.link_task_to_plan(
            task_id,
            current_plan.plan_id,
            hydrate=True,
        ) is None:
            self._logger.warning(
                "Failed to link Objective task to its current Plan. task_id=%s objective_id=%s plan_id=%s",
                task_id,
                objective.objective_id,
                current_plan.plan_id,
            )
        return objective

    def get_plan_objective_id(self, plan_id: str) -> Optional[str]:
        objective_id = self.objective_state.plan_to_objective_id.get(plan_id)
        if objective_id:
            return objective_id
        objective = self._get_objective_for_plan_id(plan_id)
        return objective.objective_id if objective else None

    def list_objectives(
        self,
        *,
        view: ObjectiveView,
        limit: int = 20,
        statuses: Optional[List[str]] = None,
        horizons: Optional[List[str]] = None,
        include_closed: bool = False,
    ):
        """The Objectives one task may see (``view``), newest first."""
        if not self.operations.objectives_enabled() or not self.identity.owner_agent_id:
            return []
        try:
            return self.objective_repository.list_objectives(
                limit=limit,
                owner_agent_id=self.operations.durable_manager_scope_id(),
                statuses=statuses,
                horizons=horizons,
                include_closed=include_closed,
                view=view,
            )
        except Exception as exc:
            self._logger.error("Failed to list objectives: %s", exc)
            return []

    def link_schedule_to_objective(
        self,
        objective_id: str,
        schedule_id: str,
        *,
        managed_by_objective: bool = True,
        user_visible: bool = False,
        reason: Optional[str] = None,
    ) -> Optional[ObjectiveRecord]:
        def link(objective: ObjectiveRecord) -> bool:
            existing = next((item for item in objective.schedule_links if item.schedule_id == schedule_id), None)
            if existing is not None:
                if existing.managed_by_objective == managed_by_objective:
                    return False
                existing.managed_by_objective = managed_by_objective
                return True
            objective.schedule_links.append(
                ObjectiveScheduleLink(
                    schedule_id=schedule_id,
                    managed_by_objective=managed_by_objective,
                )
            )
            self._append_objective_event(
                objective,
                ObjectiveEventType.SCHEDULE_LINKED,
                f"Linked schedule {schedule_id} to objective.",
                schedule_id=schedule_id,
                user_visible=user_visible,
                details={"reason": reason} if reason else {},
            )
            return True

        objective = self._commit_change(objective_id, link)
        if objective is None:
            self._logger.warning("Cannot link schedule %s to unknown objective %s.", schedule_id, objective_id)
        return objective

    def link_heartbeat_to_objective(
        self,
        objective_id: str,
        heartbeat_item_id: str,
        *,
        managed_by_objective: bool = True,
        user_visible: bool = False,
        reason: Optional[str] = None,
    ) -> Optional[ObjectiveRecord]:
        def link(objective: ObjectiveRecord) -> bool:
            existing = next(
                (item for item in objective.heartbeat_links if item.heartbeat_item_id == heartbeat_item_id),
                None,
            )
            if existing is not None:
                if existing.managed_by_objective == managed_by_objective:
                    return False
                existing.managed_by_objective = managed_by_objective
                return True
            objective.heartbeat_links.append(
                ObjectiveHeartbeatLink(
                    heartbeat_item_id=heartbeat_item_id,
                    managed_by_objective=managed_by_objective,
                )
            )
            self._append_objective_event(
                objective,
                ObjectiveEventType.HEARTBEAT_LINKED,
                f"Linked heartbeat item {heartbeat_item_id} to objective.",
                heartbeat_item_id=heartbeat_item_id,
                user_visible=user_visible,
                details={"reason": reason} if reason else {},
            )
            return True

        objective = self._commit_change(objective_id, link)
        if objective is None:
            self._logger.warning(
                "Cannot link heartbeat item %s to unknown objective %s.",
                heartbeat_item_id,
                objective_id,
            )
        return objective

    def create_objective(
        self,
        *,
        title: str,
        desired_outcome: str,
        why: str,
        task_id: Optional[str] = None,
        creation_mode: str = "promote_task",
        horizon: ObjectiveHorizon | str = ObjectiveHorizon.FINITE,
        priority: ObjectivePriority | str = ObjectivePriority.NORMAL,
        completion_policy: ObjectiveCompletionPolicy | str = ObjectiveCompletionPolicy.MANAGER_DECIDES,
        success_criteria: Optional[List[Any]] = None,
        constraints: Optional[List[str]] = None,
        non_goals: Optional[List[str]] = None,
        requires_user_confirmation: bool = False,
        current_focus: Optional[str] = None,
        progress_summary: Optional[str] = None,
        target_date: Optional[str] = None,
        root_conversation_id: Optional[str] = None,
        user_visible: bool = True,
        writer: Optional[ObjectiveWriter] = None,
    ) -> Optional[ObjectiveRecord]:
        if not self.operations.objectives_enabled():
            self._logger.info("Ignoring objective creation because objectives are manager-only.")
            return None
        if not title or not title.strip():
            raise ValueError("Objective title is required.")
        if not desired_outcome or not desired_outcome.strip():
            raise ValueError("Objective desired_outcome is required.")
        if not why or not why.strip():
            raise ValueError("Objective why is required.")
        validated_target_date = (
            validate_calendar_date(target_date, field_name="target_date")
            if target_date not in (None, "")
            else None
        )
        mode = self._coerce_objective_creation_mode(creation_mode)
        if not task_id:
            raise ValueError("Objective creation requires a source task_id.")

        task_info: Optional[TaskInfo] = self.operations.get_task_info(task_id) if task_id else None
        if task_info is None:
            self._logger.warning("Cannot create objective from unknown or archived task %s.", task_id)
            return None

        requested_root_conversation_id = root_conversation_id
        objective_id = self.operations.new_objective_id()
        objective_task_id = task_id
        objective_task_info = task_info
        if root_conversation_id is None:
            root_conversation_id = getattr(task_info.meta, "conversation_id", None)
        if mode == "spawn_task":
            objective_task_info = self._build_spawned_objective_task(
                source_task_info=task_info,
                objective_id=objective_id,
                title=title,
                desired_outcome=desired_outcome,
                why=why,
                root_conversation_id=requested_root_conversation_id,
            )
            if objective_task_info is None:
                return None
            objective_task_id = objective_task_info.task.task_id
            root_conversation_id = getattr(objective_task_info.meta, "conversation_id", root_conversation_id)

        plan_id = self._ensure_initial_objective_plan(
            task_id=objective_task_id,
            title=title,
            desired_outcome=desired_outcome,
            why=why,
            creation_mode=mode,
            current_focus=current_focus,
        )
        if not plan_id:
            self._logger.warning(
                "Cannot create objective from task %s because an initial plan could not be created.",
                objective_task_id,
            )
            return None
        now_ts = datetime.now(timezone.utc).isoformat()
        policy = self._coerce_objective_completion_policy(completion_policy)
        if policy == ObjectiveCompletionPolicy.USER_CONFIRMS:
            requires_user_confirmation = True

        objective = ObjectiveRecord(
            objective_id=objective_id,
            title=title.strip(),
            desired_outcome=desired_outcome.strip(),
            why=why.strip(),
            status=ObjectiveStatus.ACTIVE,
            horizon=self._coerce_objective_horizon(horizon),
            priority=self._coerce_objective_priority(priority),
            completion_policy=policy,
            success_criteria=self._build_objective_success_criteria(success_criteria),
            constraints=[str(item).strip() for item in (constraints or []) if str(item).strip()],
            non_goals=[str(item).strip() for item in (non_goals or []) if str(item).strip()],
            progress_summary=progress_summary.strip() if progress_summary else None,
            current_focus=current_focus.strip() if current_focus else None,
            target_date=validated_target_date,
            owner_agent_id=self.operations.durable_manager_scope_id(),
            owner_agent_name=self.identity.owner_agent_name,
            # The source task's person, recorded at admission (TaskInfo).
            owner_canonical_user_id=task_info.owner_person_id,
            team_id=self.identity.team_id,
            owner_named_agent_type=self.identity.owner_named_agent_type,
            root_conversation_id=root_conversation_id,
            created_by_task_id=task_id,
            promoted_from_task_id=task_id if mode == "promote_task" else None,
            current_plan_id=plan_id,
            plan_ids=[plan_id],
            related_task_ids=[objective_task_id],
            requires_user_confirmation=requires_user_confirmation,
            created_at=now_ts,
            updated_at=now_ts,
        )
        self._append_objective_event(
            objective,
            ObjectiveEventType.CREATED,
            f"Created objective: {objective.title}",
            task_id=task_id,
            plan_id=plan_id,
            user_visible=user_visible,
            details={"creation_mode": mode, "created_by_task_id": task_id, "objective_task_id": objective_task_id},
        )
        if mode == "promote_task":
            self._append_objective_event(
                objective,
                ObjectiveEventType.PROMOTED_FROM_TASK,
                f"Promoted task {task_id} to objective.",
                task_id=task_id,
                plan_id=plan_id,
                user_visible=user_visible,
            )
        else:
            self._append_objective_event(
                objective,
                ObjectiveEventType.TASK_LINKED,
                f"Created Objective root task {objective_task_id} from source task {task_id}.",
                task_id=objective_task_id,
                plan_id=plan_id,
                user_visible=user_visible,
                details={"created_by_task_id": task_id, "creation_mode": mode},
            )
        self._append_objective_event(
            objective,
            ObjectiveEventType.PLAN_LINKED,
            f"Linked initial plan {plan_id} to objective.",
            task_id=objective_task_id,
            plan_id=plan_id,
            user_visible=False,
            details={"creation_mode": mode},
        )
        self.objective_state.task_to_objective_id[objective_task_id] = objective.objective_id
        self.objective_state.plan_to_objective_id[plan_id] = objective.objective_id

        self._insert_objective(objective, writer=writer)
        plan: Optional[PlanRecord] = self.operations.get_plan(plan_id)
        if plan is not None:
            plan.objective_id = objective.objective_id
            plan.objective_title = objective.title
            if objective_task_id not in plan.related_task_ids:
                plan.related_task_ids.append(objective_task_id)
            self.operations.save_plan(plan)
        history_summary = (
            f"Promoted task to objective `{objective.objective_id}`: {objective.title}"
            if mode == "promote_task"
            else f"Spawned objective `{objective.objective_id}` with root task `{objective_task_id}`: {objective.title}"
        )
        self.operations.append_history_entry(
            task_id,
            history_summary,
            source=TaskHistorySource.SYSTEM,
            entry_type=TaskHistoryType.TASK_EVENT,
            importance=TaskHistoryImportance.HIGH,
            related_task_id=objective_task_id,
            tracks_to_plan=False,
            details={
                "action": "create_objective",
                "creation_mode": mode,
                "objective_id": objective.objective_id,
                "objective_task_id": objective_task_id,
                "plan_id": plan_id,
                "title": objective.title,
                "horizon": objective.horizon.value,
                "priority": objective.priority.value,
            },
        )
        self.operations.emit_activity(
            activity_type=TaskActivityType.OBJECTIVE_UPDATED,
            stage=TaskActivityStage.PLANNING,
            task_id=objective_task_id,
            summary=f"Objective created: {objective.title}",
            detail=objective.desired_outcome,
            user_visible=user_visible,
            details=objective.model_dump(mode="json"),
        )
        self.operations.persist_runtime_state()
        return objective

    def _build_objective_continuation_task(
        self,
        objective: ObjectiveRecord,
        source_task_info: TaskInfo,
        *,
        work_brief: str,
        root_conversation_id: Optional[str],
    ) -> Optional[TaskInfo]:
        task_id = new_id("objective_task")
        task = Task(
            task_id=task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="\n".join(
                [
                    f"Continue Objective: {objective.title}",
                    f"Desired outcome: {objective.desired_outcome}",
                    "",
                    "Current work brief:",
                    work_brief,
                    "",
                    "This is a replaceable execution Task. Advance the Objective's durable Plan and preserve remaining work for later Tasks.",
                ]
            ),
        )
        header = source_task_info.header.model_copy(deep=True)
        header.from_agent_id = self.identity.owner_agent_id or header.from_agent_id
        header.to_routing_path = self.identity.owner_agent_id or header.to_routing_path
        header.response_routing_key = self.identity.owner_agent_id or header.response_routing_key
        meta = source_task_info.meta.model_copy(deep=True)
        meta.msg_correlation_id = f"objective_corr_{task_id}"
        meta.conversation_id = root_conversation_id or objective.root_conversation_id or new_id("obj_conv")
        meta.followup_to_task_id = None
        meta.is_response_requested = False
        meta.to_agent_name = self.identity.owner_agent_name
        meta.to_named_agent_type = self.identity.owner_named_agent_type
        meta.objective_id = objective.objective_id
        meta.requester_type = RequesterType.AGENT_REQUESTER
        if not self.operations.add_task(
            task, header, meta, owner_person_id=source_task_info.owner_person_id
        ):
            return None
        return self.operations.get_task_info(task_id)

    def _ensure_objective_continuation_plan(
        self,
        objective: ObjectiveRecord,
        task_id: str,
        *,
        work_brief: str,
        current_focus: Optional[str],
    ) -> bool:
        current_plan = self.operations.get_plan(objective.current_plan_id) if objective.current_plan_id else None
        if current_plan is not None and current_plan.status not in self._plan_terminal_statuses():
            return True
        plan_summary = "\n".join(
            [
                f"Objective continuation plan: {objective.title}",
                f"Desired outcome: {objective.desired_outcome}",
                f"Current work: {work_brief}",
            ]
        )
        return self.operations.set_task_plan(
            task_id,
            plan_summary,
            goal_summary=objective.desired_outcome,
            current_focus=current_focus or objective.current_focus or "Objective continuation",
            rationale="The prior Plan attempt is terminal; this Task begins a new Objective Plan attempt.",
            source=TaskHistorySource.SYSTEM,
        ) is not None

    def _record_objective_continuation_start(
        self,
        objective_id: str,
        *,
        source_task_id: str,
        continuation_task_id: str,
        work_brief: str,
        current_focus: Optional[str],
        user_visible: bool,
    ) -> None:
        """Record a continuation Task on the stored Objective, or raise ``ObjectiveSaveFailed``."""

        def start(stored: ObjectiveRecord) -> bool:
            previous_status = stored.status
            stored.status = ObjectiveStatus.ACTIVE
            if current_focus is not None:
                stored.current_focus = current_focus.strip() or stored.current_focus
            stored.progress_summary = f"Started continuation Task {continuation_task_id}."
            self._append_objective_event(
                stored,
                ObjectiveEventType.PROGRESS_UPDATED,
                "Started a new Task to continue Objective work.",
                task_id=continuation_task_id,
                plan_id=stored.current_plan_id,
                user_visible=user_visible,
                details={
                    "source_task_id": source_task_id,
                    "previous_status": previous_status.value,
                    "work_brief": work_brief,
                },
            )
            return True

        objective = self._commit_change(objective_id, start)
        if objective is None:
            # Deleted since the continuation began: nothing can record it.
            raise ObjectiveSaveFailed(objective_id)
        self.operations.append_history_entry(
            source_task_id,
            f"Started continuation Task for Objective `{objective.objective_id}`.",
            source=TaskHistorySource.SYSTEM,
            entry_type=TaskHistoryType.TASK_EVENT,
            importance=TaskHistoryImportance.HIGH,
            related_task_id=continuation_task_id,
            tracks_to_plan=False,
            details={
                "action": "start_objective_task",
                "objective_id": objective.objective_id,
                "plan_id": objective.current_plan_id,
            },
        )
        self.operations.persist_runtime_state()

    def start_objective_task(
        self,
        objective_id: str,
        *,
        source_task_id: str,
        work_brief: str,
        current_focus: Optional[str] = None,
        root_conversation_id: Optional[str] = None,
        user_visible: bool = True,
    ) -> Optional[TaskInfo]:
        """Queue a fresh replaceable Task that advances an Objective's current Plan."""
        if not work_brief or not work_brief.strip():
            raise ValueError("Objective continuation work_brief is required.")
        objective = self._get_objective_record(objective_id)
        source_task_info = self.operations.get_task_info(source_task_id)
        if objective is None or source_task_info is None:
            return None
        if objective.status in self._objective_terminal_statuses():
            raise ValueError("Cannot start work for a terminal Objective.")
        if objective.status == ObjectiveStatus.PAUSED:
            raise ValueError("Resume the Objective before starting a continuation Task.")

        normalized_work_brief = work_brief.strip()
        task_info = self._build_objective_continuation_task(
            objective,
            source_task_info,
            work_brief=normalized_work_brief,
            root_conversation_id=root_conversation_id,
        )
        if task_info is None:
            return None
        task_id = task_info.task.task_id
        if not self._ensure_objective_continuation_plan(
            objective,
            task_id,
            work_brief=normalized_work_brief,
            current_focus=current_focus,
        ):
            run_fail_task_sync(
                self.operations,
                task_id,
                "Failed to create a durable Plan for Objective continuation.",
                datetime.now(timezone.utc).isoformat(),
                post_write_event="objective_continuation_plan_fail_post_write_error",
            )
            return None
        try:
            self._record_objective_continuation_start(
                objective.objective_id,
                source_task_id=source_task_id,
                continuation_task_id=task_id,
                work_brief=normalized_work_brief,
                current_focus=current_focus,
                user_visible=user_visible,
            )
        except ObjectiveSaveFailed:
            # An Objective that does not show its continuation would not
            # review or pause it, so the new task stops before it runs.
            run_fail_task_sync(
                self.operations,
                task_id,
                "The Objective could not record this continuation Task.",
                datetime.now(timezone.utc).isoformat(),
                post_write_event="objective_continuation_start_fail_post_write_error",
            )
            raise
        return task_info

    def update_objective_progress(
        self,
        objective_id: str,
        *,
        progress_summary: Optional[str] = None,
        current_focus: Optional[str] = None,
        criterion_updates: Optional[List[Dict[str, Any]]] = None,
        task_id: Optional[str] = None,
        plan_id: Optional[str] = None,
        user_visible: bool = True,
        expected_version: Optional[str] = None,
        writer: Optional[ObjectiveWriter] = None,
    ) -> Optional[ObjectiveRecord]:
        """Record progress and criterion updates on the stored Objective.

        ``expected_version`` is the version the agent read (``objective_version``);
        the store refuses the update with ``changed_since_read`` when the
        Objective changed since. A closed Objective records nothing.
        """
        outcome = {"closed": False, "changed": False}

        def progress(objective: ObjectiveRecord) -> bool:
            if objective.status in self._objective_terminal_statuses():
                outcome["closed"] = True
                return False
            if not self._apply_progress_fields(objective, progress_summary, current_focus, criterion_updates):
                return False
            self._append_objective_event(
                objective,
                ObjectiveEventType.PROGRESS_UPDATED,
                "Updated objective progress.",
                task_id=task_id,
                plan_id=plan_id or objective.current_plan_id,
                user_visible=user_visible,
                details={
                    "progress_summary": objective.progress_summary,
                    "current_focus": objective.current_focus,
                    "criterion_updates": criterion_updates or [],
                },
            )
            outcome["changed"] = True
            return True

        objective = self._commit_change(
            objective_id, progress, expected_version=expected_version, writer=writer
        )
        if objective is None:
            return None
        if outcome["closed"]:
            self._logger.warning("Ignoring progress update for terminal objective %s.", objective_id)
        if not outcome["changed"]:
            return objective
        self.operations.emit_activity(
            activity_type=TaskActivityType.OBJECTIVE_UPDATED,
            stage=TaskActivityStage.RUNNING,
            task_id=task_id or (objective.related_task_ids[-1] if objective.related_task_ids else None),
            summary=f"Objective progress updated: {objective.title}",
            detail=objective.progress_summary,
            user_visible=user_visible,
            details=objective.model_dump(mode="json"),
        )
        return objective

    def _apply_progress_fields(
        self,
        objective: ObjectiveRecord,
        progress_summary: Optional[str],
        current_focus: Optional[str],
        criterion_updates: Optional[List[Dict[str, Any]]],
    ) -> bool:
        """Set the progress, focus and criterion updates on a stored record; False when nothing changed."""
        changed = False
        if progress_summary is not None and progress_summary != objective.progress_summary:
            objective.progress_summary = progress_summary.strip() or None
            changed = True
        if current_focus is not None and current_focus != objective.current_focus:
            objective.current_focus = current_focus.strip() or None
            changed = True

        criteria_by_id = {criterion.criterion_id: criterion for criterion in objective.success_criteria}
        for raw_update in criterion_updates or []:
            if isinstance(raw_update, dict) and self._apply_criterion_update(objective, criteria_by_id, raw_update):
                changed = True
        return changed

    def _apply_criterion_update(
        self,
        objective: ObjectiveRecord,
        criteria_by_id: Dict[str, ObjectiveSuccessCriterion],
        raw_update: Dict[str, Any],
    ) -> bool:
        """One criterion update: a known criterion by id, or a new one by description; False when nothing changed."""
        criterion = criteria_by_id.get(str(raw_update.get("criterion_id") or ""))
        changed = False
        if criterion is None:
            description = str(raw_update.get("description") or "").strip()
            if not description:
                return False
            criterion = ObjectiveSuccessCriterion(description=description)
            objective.success_criteria.append(criterion)
            criteria_by_id[criterion.criterion_id] = criterion
            changed = True
        if raw_update.get("status") is not None:
            criterion.status = self._coerce_objective_criterion_status(raw_update["status"])
            changed = True
        if "evidence_summary" in raw_update:
            evidence_summary = raw_update.get("evidence_summary")
            criterion.evidence_summary = str(evidence_summary).strip() if evidence_summary else None
            changed = True
        if changed:
            criterion.updated_at = datetime.now(timezone.utc).isoformat()
        return changed

    def _transition_current_plan_for_objective_status(
        self,
        objective: ObjectiveRecord,
        target_status: ObjectiveStatus,
        *,
        summary: Optional[str],
        task_id: Optional[str],
        timestamp: str,
    ) -> None:
        terminal_plan_status = {
            ObjectiveStatus.SATISFIED: PlanStatus.COMPLETED,
            ObjectiveStatus.FAILED: PlanStatus.FAILED,
            ObjectiveStatus.CANCELLED: PlanStatus.CANCELLED,
            ObjectiveStatus.ABANDONED: PlanStatus.ABANDONED,
            ObjectiveStatus.DELETED: PlanStatus.ABANDONED,
        }.get(target_status)
        if terminal_plan_status is None or not objective.current_plan_id:
            return
        current_plan = self.operations.get_plan(objective.current_plan_id)
        if current_plan is None or current_plan.status in self._plan_terminal_statuses():
            return
        self.plan_coordinator.update_plan_status(
            current_plan.plan_id,
            terminal_plan_status,
            summary=summary or f"Objective transitioned to {target_status.value}.",
            task_id=task_id,
            timestamp=timestamp,
        )

    def update_objective_status(
        self,
        objective_id: str,
        status: ObjectiveStatus | str,
        *,
        summary: Optional[str] = None,
        user_confirmation_summary: Optional[str] = None,
        satisfied_by_task_id: Optional[str] = None,
        task_id: Optional[str] = None,
        plan_id: Optional[str] = None,
        user_visible: bool = True,
        deletion_operation_id: Optional[str] = None,
        expected_version: Optional[str] = None,
        writer: Optional[ObjectiveWriter] = None,
    ) -> Optional[ObjectiveRecord]:
        """Set an Objective's lifecycle status on its stored record, in one store transaction.

        A request that changes nothing (a second pause, a retried deletion
        step) records no event and saves nothing. Entering ``deleting``
        records ``deletion_operation_id`` and the request time in the same
        write as the status, so a deletion never exists without them.
        ``expected_version`` is the version an agent read; a person's
        controls and trusted steps pass none.
        """
        target_status = self._coerce_objective_status(status)
        now_ts = datetime.now(timezone.utc).isoformat()
        outcome: Dict[str, Any] = {"refusal": None, "previous": None}

        def set_status(objective: ObjectiveRecord) -> bool:
            # Status is runtime bookkeeping, so it is outside the definition
            # version. Check the person's deletion on the locked row instead
            # of trusting the tool's earlier read from another connection.
            if expected_version is not None and objective.status in {ObjectiveStatus.DELETING, ObjectiveStatus.DELETED}:
                state = "was deleted" if objective.status == ObjectiveStatus.DELETED else "is being deleted"
                outcome["refusal"] = f"Objective {objective_id} {state} by its person, so it can no longer change."
                return False
            refusal = self._satisfaction_refusal(objective, target_status, user_confirmation_summary)
            if refusal:
                outcome["refusal"] = refusal
                return False
            previous_status = objective.status
            before = objective.model_dump(mode="json")
            self._apply_objective_status_fields(
                objective,
                target_status,
                summary=summary,
                user_confirmation_summary=user_confirmation_summary,
                satisfied_by_task_id=satisfied_by_task_id,
                task_id=task_id,
                plan_id=plan_id,
                deletion_operation_id=deletion_operation_id,
                timestamp=now_ts,
            )
            if previous_status == target_status and objective.model_dump(mode="json") == before:
                return False
            if previous_status != target_status:
                self._append_objective_event(
                    objective,
                    ObjectiveEventType.STATUS_CHANGED,
                    f"Objective status changed from {previous_status.value} to {target_status.value}.",
                    task_id=task_id or satisfied_by_task_id,
                    plan_id=plan_id or objective.current_plan_id,
                    user_visible=user_visible,
                    details={
                        "previous_status": previous_status.value,
                        "new_status": target_status.value,
                        "summary": summary,
                    },
                    timestamp=now_ts,
                )
            outcome["previous"] = previous_status
            return True

        # Saved before its Plan closes, so a failed save leaves both unchanged.
        objective = self._commit_change(
            objective_id, set_status, expected_version=expected_version, writer=writer
        )
        if objective is None:
            return None
        if outcome["refusal"]:
            raise ValueError(outcome["refusal"])
        # A terminal status closes a Plan left open, also when nothing else
        # changed (the step does nothing when it is closed).
        self._transition_current_plan_for_objective_status(
            objective,
            target_status,
            summary=summary,
            task_id=task_id or satisfied_by_task_id,
            timestamp=now_ts,
        )
        previous_status = outcome["previous"]
        if previous_status is not None:
            self.operations.emit_activity(
                activity_type=TaskActivityType.OBJECTIVE_UPDATED,
                stage=TaskActivityStage.COMPLETED if target_status == ObjectiveStatus.SATISFIED else TaskActivityStage.RUNNING,
                task_id=task_id or satisfied_by_task_id or (objective.related_task_ids[-1] if objective.related_task_ids else None),
                summary=f"Objective status changed: {objective.title}",
                detail=f"{previous_status.value} -> {target_status.value}",
                user_visible=user_visible,
                details=objective.model_dump(mode="json"),
            )
            self.operations.persist_runtime_state()
        # Closing the Plan may have saved its own links on the Objective.
        return self._get_objective_record(objective.objective_id) or objective

    @staticmethod
    def _satisfaction_refusal(
        objective: ObjectiveRecord,
        target_status: ObjectiveStatus,
        user_confirmation_summary: Optional[str],
    ) -> Optional[str]:
        """Why the stored Objective cannot be marked satisfied yet, or None."""
        if target_status != ObjectiveStatus.SATISFIED:
            return None
        if objective.requires_user_confirmation and not (
            user_confirmation_summary or objective.user_confirmation_summary
        ):
            return "Objective requires user confirmation before it can be marked satisfied."
        if objective.completion_policy == ObjectiveCompletionPolicy.SUCCESS_CRITERIA_MET and any(
            criterion.status != ObjectiveCriterionStatus.MET for criterion in objective.success_criteria
        ):
            return "Objective success criteria must all be met before it can be marked satisfied."
        return None

    def _apply_objective_status_fields(
        self,
        objective: ObjectiveRecord,
        target_status: ObjectiveStatus,
        *,
        summary: Optional[str],
        user_confirmation_summary: Optional[str],
        satisfied_by_task_id: Optional[str],
        task_id: Optional[str],
        plan_id: Optional[str],
        deletion_operation_id: Optional[str],
        timestamp: str,
    ) -> None:
        """Set the status and the fields recorded with it on a loaded record."""
        objective.status = target_status
        if summary is not None:
            objective.progress_summary = summary.strip() or objective.progress_summary
        if user_confirmation_summary:
            objective.user_confirmation_summary = user_confirmation_summary.strip()
            self._append_objective_event(
                objective,
                ObjectiveEventType.USER_CONFIRMATION_RECORDED,
                "Recorded user confirmation for objective.",
                task_id=task_id or satisfied_by_task_id,
                plan_id=plan_id or objective.current_plan_id,
                user_visible=True,
                details={"user_confirmation_summary": objective.user_confirmation_summary},
                timestamp=timestamp,
            )
        if target_status == ObjectiveStatus.SATISFIED:
            objective.satisfied_by_task_id = satisfied_by_task_id or task_id or objective.satisfied_by_task_id
            objective.satisfied_at = objective.satisfied_at or timestamp
        if target_status == ObjectiveStatus.DELETING:
            if deletion_operation_id:
                objective.deletion_operation_id = deletion_operation_id
            objective.deletion_requested_at = objective.deletion_requested_at or timestamp
        if target_status == ObjectiveStatus.DELETED:
            # Commit the completed tombstone in one write. Once DELETED is
            # stored, repeated deletion commands return without changing it.
            objective.deleted_at = objective.deleted_at or timestamp
            objective.deletion_summary = (summary or "").strip() or "Objective deletion completed."

    def review_objective_after_task_terminal(
        self,
        task_id: str,
        terminal_state: ProgressState | str,
        *,
        objective_id: Optional[str],
        timestamp: Optional[str] = None,
        summary: Optional[str] = None,
    ) -> Optional[ObjectiveRecord]:
        """Review the Objective after one of its tasks ended (trusted bookkeeping).

        Which of its tasks and plans are still active is read first, from the
        team lead's own records; the review itself is then applied to the
        stored Objective inside one store transaction
        (``_apply_task_end_review``), so an agent's edit saved meanwhile stays
        and the review is never refused for it. A failed save is logged with
        its conclusion and re-raised as ``ObjectiveSaveFailed`` so the
        terminalization engine can retry the review on later passes up to its
        retry bound.
        """
        objective = self._get_objective_record(objective_id)
        if objective is None:
            return None
        if not self._reviews_task_end(objective, task_id):
            return objective
        review = _TaskEndReview(
            task_id=task_id,
            terminal_state=terminal_state.value if isinstance(terminal_state, ProgressState) else str(terminal_state),
            timestamp=timestamp or datetime.now(timezone.utc).isoformat(),
            summary=summary,
            active_task_ids=self._active_task_ids_for_objective(objective),
            active_plan_ids=self._active_plan_ids_for_objective(objective),
        )

        def apply_review(stored: ObjectiveRecord) -> bool:
            if not self._reviews_task_end(stored, task_id):
                return False
            self._apply_task_end_review(stored, review)
            return True

        try:
            reviewed = self._commit_change(objective.objective_id, apply_review)
        except ObjectiveSaveFailed:
            self._log_skipped(objective.objective_id, f"task_end_review:{review.conclusion or 'not_recorded'}")
            raise
        if reviewed is not None and review.decided_status:
            self.operations.emit_activity(
                activity_type=TaskActivityType.OBJECTIVE_UPDATED,
                stage=(
                    TaskActivityStage.COMPLETED
                    if reviewed.status == ObjectiveStatus.SATISFIED
                    else TaskActivityStage.RUNNING
                ),
                task_id=task_id,
                summary=f"Objective review completed: {reviewed.title}",
                detail=review.decision_summary,
                user_visible=True,
                details=reviewed.model_dump(mode="json"),
            )
        self.operations.persist_runtime_state()
        return reviewed or objective

    def _reviews_task_end(self, objective: ObjectiveRecord, task_id: str) -> bool:
        """Whether a task's end is reviewed on this Objective: one of its own tasks, while it is open.

        Also checks ``objective.event_log`` for a prior ``REVIEW_COMPLETED`` entry for
        ``task_id`` as a store-level second guard against duplicate reviews (note:
        ``_append_objective_event`` caps ``event_log`` at 200 entries, so
        ``TerminalEffect.OBJECTIVE_REVIEW`` in ``TaskTerminalizationRecord.completed_effects``
        remains the primary exactly-once guard on busy standing Objectives).
        """
        owned = set(objective.related_task_ids or []) | set(objective.recovery_task_ids or [])
        if task_id not in owned or objective.status in self._objective_terminal_statuses():
            return False
        return not any(
            event.event_type == ObjectiveEventType.REVIEW_COMPLETED
            and (
                event.task_id == task_id
                or (event.details or {}).get("terminal_task_id") == task_id
            )
            for event in (objective.event_log or [])
        )

    def _apply_task_end_review(self, objective: ObjectiveRecord, review: "_TaskEndReview") -> None:
        """Record the review on the stored record; sets ``review.conclusion``.

        Runs inside the store transaction, so it only edits the record.
        """
        self._append_objective_event(
            objective,
            ObjectiveEventType.REVIEW_REQUESTED,
            "Reviewing objective after linked task reached a terminal state.",
            task_id=review.task_id,
            plan_id=objective.current_plan_id,
            user_visible=False,
            details={
                "terminal_task_id": review.task_id,
                "terminal_state": review.terminal_state,
                "summary": review.summary,
            },
            timestamp=review.timestamp,
        )
        held_conclusion = _HELD_REVIEW_CONCLUSIONS.get(objective.status)
        if held_conclusion is not None:
            # A person's pause or pending deletion outranks the review: the
            # Objective keeps its status and its links stay off. Nothing
            # re-reviews it on resume; the next task, schedule or work
            # session that ends does.
            self._complete_review(
                objective,
                review,
                held_conclusion,
                f"Objective review deferred because the Objective is {objective.status.value}.",
                active_task_ids=review.active_task_ids,
                active_plan_ids=review.active_plan_ids,
            )
            return
        if review.active_task_ids:
            objective.progress_summary = (
                review.summary.strip()
                if review.summary
                else "A linked task reached a terminal state; another Objective-linked Task is still active."
            )
            self._complete_review(
                objective,
                review,
                "active_work_remains",
                "Objective remains active because another linked Task is still running.",
                active_task_ids=review.active_task_ids,
                active_plan_ids=review.active_plan_ids,
            )
            return
        if review.active_plan_ids:
            self._review_with_active_plan(objective, review)
            return
        if self._objective_continues_after_tasks(objective):
            self._review_standing_objective(objective, review)
            return
        self._review_closing_objective(objective, review)

    def _complete_review(
        self,
        objective: ObjectiveRecord,
        review: "_TaskEndReview",
        conclusion: str,
        decision_summary: str,
        *,
        active_task_ids: Sequence[str] = (),
        active_plan_ids: Sequence[str] = (),
    ) -> None:
        review.conclusion = conclusion
        review.decision_summary = decision_summary
        self._append_objective_review_completed(
            objective,
            task_id=review.task_id,
            timestamp=review.timestamp,
            conclusion=conclusion,
            summary=decision_summary,
            terminal_state=review.terminal_state,
            active_task_ids=list(active_task_ids),
            active_plan_ids=list(active_plan_ids),
        )

    def _set_reviewed_status(
        self, objective: ObjectiveRecord, review: "_TaskEndReview", status: ObjectiveStatus, reason: str
    ) -> None:
        """Set the status a review decided, with its event when it changes."""
        previous_status = objective.status
        objective.status = status
        if previous_status == status:
            return
        self._append_objective_event(
            objective,
            ObjectiveEventType.STATUS_CHANGED,
            f"Objective status changed from {previous_status.value} to {status.value}.",
            task_id=review.task_id,
            plan_id=objective.current_plan_id,
            user_visible=True,
            details={
                "previous_status": previous_status.value,
                "new_status": status.value,
                "summary": objective.progress_summary,
                "reason": reason,
            },
            timestamp=review.timestamp,
        )

    def _review_with_active_plan(self, objective: ObjectiveRecord, review: "_TaskEndReview") -> None:
        if review.terminal_state == ProgressState.COMPLETED.value:
            status = ObjectiveStatus.ACTIVE
            conclusion = "plan_work_remains"
            decision_summary = "The execution Task completed, but the Objective-owned Plan still has work remaining."
        else:
            status = ObjectiveStatus.BLOCKED
            conclusion = "task_failed_plan_remains_active"
            decision_summary = (
                f"The execution Task ended with state {review.terminal_state}; the Objective and its Plan remain "
                "available for a replacement Task."
            )
        objective.progress_summary = review.summary.strip() if review.summary else decision_summary
        self._set_reviewed_status(objective, review, status, conclusion)
        self._complete_review(
            objective, review, conclusion, decision_summary, active_plan_ids=review.active_plan_ids
        )

    def _objective_continues_after_tasks(self, objective: ObjectiveRecord) -> bool:
        return (
            objective.completion_policy == ObjectiveCompletionPolicy.RECURRING_INDEFINITE
            or objective.horizon in {ObjectiveHorizon.RECURRING, ObjectiveHorizon.STANDING}
            or self._objective_has_continuing_links(objective)
        )

    def _review_standing_objective(self, objective: ObjectiveRecord, review: "_TaskEndReview") -> None:
        conclusion = "standing_or_recurring_objective_remains_active"
        if objective.status == ObjectiveStatus.PROPOSED:
            previous_status = objective.status
            objective.status = ObjectiveStatus.ACTIVE
            self._append_objective_event(
                objective,
                ObjectiveEventType.STATUS_CHANGED,
                f"Objective status changed from {previous_status.value} to active.",
                task_id=review.task_id,
                plan_id=objective.current_plan_id,
                user_visible=True,
                details={
                    "previous_status": previous_status.value,
                    "new_status": objective.status.value,
                    "summary": "Recurring or standing Objective has terminal task activity.",
                    "reason": conclusion,
                },
                timestamp=review.timestamp,
            )
        objective.progress_summary = (
            review.summary.strip()
            if review.summary
            else "Latest linked task finished; Objective remains active for recurring or standing work."
        )
        self._complete_review(objective, review, conclusion, objective.progress_summary)

    @staticmethod
    def _closing_decision(objective: ObjectiveRecord, terminal_state: str) -> tuple[ObjectiveStatus, str, str]:
        """The status, conclusion and summary for an Objective whose last linked work ended."""
        if terminal_state != ProgressState.COMPLETED.value:
            return (
                ObjectiveStatus.BLOCKED,
                "terminal_task_did_not_satisfy_objective",
                f"Linked task ended with state {terminal_state}; Objective needs follow-up before it can close.",
            )
        if objective.requires_user_confirmation or objective.completion_policy == ObjectiveCompletionPolicy.USER_CONFIRMS:
            return (
                ObjectiveStatus.BLOCKED,
                "awaiting_user_confirmation",
                "Linked work finished; Objective requires user confirmation before it can be marked satisfied.",
            )
        if objective.completion_policy != ObjectiveCompletionPolicy.SUCCESS_CRITERIA_MET:
            return (
                ObjectiveStatus.SATISFIED,
                "manager_decides_task_satisfied_objective",
                "Linked task completed and no active Objective-linked work remains.",
            )
        if objective.success_criteria and all(
            criterion.status == ObjectiveCriterionStatus.MET for criterion in objective.success_criteria
        ):
            return (
                ObjectiveStatus.SATISFIED,
                "success_criteria_met",
                "All Objective success criteria are met and no linked work remains.",
            )
        return (
            ObjectiveStatus.BLOCKED,
            "unmet_success_criteria",
            "Linked work finished, but Objective success criteria are still open.",
        )

    def _review_closing_objective(self, objective: ObjectiveRecord, review: "_TaskEndReview") -> None:
        target_status, conclusion, decision_summary = self._closing_decision(objective, review.terminal_state)
        objective.progress_summary = review.summary.strip() if review.summary else decision_summary
        if target_status == ObjectiveStatus.SATISFIED:
            objective.satisfied_by_task_id = objective.satisfied_by_task_id or review.task_id
            objective.satisfied_at = objective.satisfied_at or review.timestamp
        self._set_reviewed_status(objective, review, target_status, conclusion)
        self._complete_review(objective, review, conclusion, decision_summary)
        review.decided_status = True

    def _active_task_ids_for_objective(self, objective: ObjectiveRecord) -> List[str]:
        linked_task_ids = set(objective.related_task_ids or [])
        linked_task_ids.update(objective.recovery_task_ids or [])
        linked_task_ids.update(
            task_id
            for task_id, objective_id in self.objective_state.task_to_objective_id.items()
            if objective_id == objective.objective_id
        )
        active_task_ids: List[str] = []
        for linked_task_id in sorted(linked_task_ids):
            task_info = self.operations.get_task_info(linked_task_id)
            if task_info is not None and not self.operations.is_terminal_state(task_info.state):
                active_task_ids.append(linked_task_id)
        return active_task_ids

    def _active_plan_ids_for_objective(self, objective: ObjectiveRecord) -> List[str]:
        linked_plan_ids = set(objective.plan_ids or [])
        if objective.current_plan_id:
            linked_plan_ids.add(objective.current_plan_id)
        linked_plan_ids.update(
            plan_id
            for plan_id, objective_id in self.objective_state.plan_to_objective_id.items()
            if objective_id == objective.objective_id
        )
        active_plan_ids: List[str] = []
        terminal_statuses = self._plan_terminal_statuses()
        for linked_plan_id in sorted(linked_plan_ids):
            plan = self.operations.get_plan(linked_plan_id)
            if plan is not None and plan.status not in terminal_statuses:
                active_plan_ids.append(linked_plan_id)
        return active_plan_ids

    @staticmethod
    def _objective_has_continuing_links(objective: ObjectiveRecord) -> bool:
        return any(link.managed_by_objective for link in objective.schedule_links or []) or any(
            link.managed_by_objective for link in objective.heartbeat_links or []
        )

    def _append_objective_review_completed(
        self,
        objective: ObjectiveRecord,
        *,
        task_id: str,
        timestamp: str,
        conclusion: str,
        summary: str,
        terminal_state: str,
        active_task_ids: List[str],
        active_plan_ids: List[str],
    ) -> None:
        self._append_objective_event(
            objective,
            ObjectiveEventType.REVIEW_COMPLETED,
            summary,
            task_id=task_id,
            plan_id=objective.current_plan_id,
            user_visible=True,
            details={
                "conclusion": conclusion,
                "terminal_task_id": task_id,
                "terminal_state": terminal_state,
                "active_task_ids": active_task_ids,
                "active_plan_ids": active_plan_ids,
                "status": objective.status.value,
            },
            timestamp=timestamp,
        )

    def _assert_objective_writable_for_tracking(self, objective: ObjectiveRecord) -> None:
        if objective.status in self._objective_terminal_statuses() | {ObjectiveStatus.DELETING}:
            raise ObjectiveTrackingRefused(
                f"Objective {objective.objective_id} is {objective.status.value} and cannot update tracking fields."
            )

    def _emit_tracking_updated(
        self,
        objective: ObjectiveRecord,
        *,
        summary: str,
        task_id: Optional[str],
        user_visible: bool,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        compact_details: Dict[str, Any] = {
            "objective_id": objective.objective_id,
            "title": objective.title,
            "status": objective.status.value,
        }
        if details:
            compact_details.update(details)
        self.operations.emit_activity(
            activity_type=TaskActivityType.OBJECTIVE_UPDATED,
            stage=TaskActivityStage.RUNNING,
            task_id=task_id or (objective.related_task_ids[-1] if objective.related_task_ids else None),
            summary=summary,
            detail=objective.progress_summary,
            user_visible=user_visible,
            details=compact_details,
        )

    def set_objective_target_date(
        self,
        objective_id: str,
        target_date: Optional[str],
        *,
        expected_version: Optional[str] = None,
        task_id: Optional[str] = None,
        plan_id: Optional[str] = None,
        user_visible: bool = True,
        writer: Optional[ObjectiveWriter] = None,
    ) -> Optional[ObjectiveRecord]:
        """Set or clear an Objective's expected ``target_date`` (YYYY-MM-DD)."""
        try:
            normalized = (
                validate_calendar_date(target_date, field_name="target_date")
                if target_date not in (None, "")
                else None
            )
        except ValueError as exc:
            raise ObjectiveTrackingRefused(str(exc)) from exc
        outcome = {"changed": False}

        def apply(objective: ObjectiveRecord) -> bool:
            self._assert_objective_writable_for_tracking(objective)
            if objective.target_date == normalized:
                return False
            objective.target_date = normalized
            self._append_objective_event(
                objective,
                ObjectiveEventType.PROGRESS_UPDATED,
                (
                    f"Set target date to {normalized}."
                    if normalized is not None
                    else "Cleared target date."
                ),
                task_id=task_id,
                plan_id=plan_id or objective.current_plan_id,
                user_visible=user_visible,
                details={"tracking_action": "set_target_date", "target_date": normalized},
            )
            outcome["changed"] = True
            return True

        objective = self._commit_change(
            objective_id, apply, expected_version=expected_version, writer=writer
        )
        if objective is None:
            return None
        if outcome["changed"]:
            self._emit_tracking_updated(
                objective,
                summary=f"Objective target date updated: {objective.title}",
                task_id=task_id,
                user_visible=user_visible,
                details={
                    "tracking_action": "set_target_date",
                    "target_date": objective.target_date,
                },
            )
        return objective

    def upsert_objective_need(
        self,
        objective_id: str,
        *,
        from_objective_id: Any = _UNSET,
        what: Any = _UNSET,
        needed_by: Any = _UNSET,
        state: Any = _UNSET,
        need_id: Optional[str] = None,
        expected_version: Optional[str] = None,
        task_id: Optional[str] = None,
        plan_id: Optional[str] = None,
        user_visible: bool = True,
        writer: Optional[ObjectiveWriter] = None,
    ) -> Optional[tuple[ObjectiveRecord, ObjectiveNeedRecord]]:
        """Create or update a cross-objective dependency, refusing cycles and foreign/missing targets (C07, C27)."""
        try:
            clean_need_id = (
                require_record_id(need_id, field_name="need_id")
                if need_id not in (None, "")
                else None
            )
            explicit_from_id: Optional[str] = None
            if from_objective_id is not _UNSET and from_objective_id is not None:
                if not isinstance(from_objective_id, str) or not from_objective_id.strip():
                    raise ObjectiveTrackingRefused("from_objective_id must be a non-empty Objective id.")
                explicit_from_id = require_record_id(from_objective_id, field_name="from_objective_id")
            explicit_what: Optional[str] = None
            if what is not _UNSET and what is not None:
                if not isinstance(what, str) or not what.strip():
                    raise ObjectiveTrackingRefused("what must be a non-empty string.")
                explicit_what = what.strip()
            explicit_state: Optional[ObjectiveNeedState] = None
            if state is not _UNSET and state is not None:
                if isinstance(state, ObjectiveNeedState):
                    explicit_state = state
                elif isinstance(state, str) and state.strip():
                    explicit_state = ObjectiveNeedState(state.strip().lower())
                else:
                    raise ObjectiveTrackingRefused("state must be 'open' or 'met'.")
            needed_by_set = False
            parsed_needed_by: Optional[str] = None
            if needed_by is not _UNSET and needed_by is not None:
                needed_by_set = True
                parsed_needed_by = (
                    None
                    if needed_by == ""
                    else validate_calendar_date(needed_by, field_name="needed_by")
                )
        except ObjectiveTrackingRefused:
            raise
        except ValueError as exc:
            raise ObjectiveTrackingRefused(str(exc)) from exc

        if clean_need_id is None:
            if explicit_from_id is None:
                raise ObjectiveTrackingRefused("from_objective_id is required when creating a new need.")
            if explicit_what is None:
                raise ObjectiveTrackingRefused("what is required when creating a new need.")
        if explicit_from_id == objective_id:
            raise ObjectiveTrackingRefused("An Objective cannot depend on itself.")

        pre_obj = self._get_objective_record(objective_id)
        if pre_obj is None:
            return None
        owner_key = pre_obj.owner_canonical_user_id or "team"
        lock_team_id = pre_obj.team_id or self.identity.team_id or ""
        lock_cm = (
            self.objective_repository.objective_lifecycle_lock(
                lock_team_id, f"needs_graph:{owner_key}"
            )
            if lock_team_id
            else contextlib.nullcontext()
        )

        saved_holder: dict[str, Any] = {"need": None, "changed": False}
        with lock_cm:
            current_obj = self._read_objective_record_strict(objective_id)
            if current_obj is None:
                return None
            self._assert_objective_writable_for_tracking(current_obj)
            existing_need: Optional[ObjectiveNeedRecord] = None
            if clean_need_id is not None:
                existing_need = next(
                    (item for item in current_obj.needs if item.need_id == clean_need_id),
                    None,
                )
            if existing_need is None:
                if clean_need_id is not None and (
                    explicit_from_id is None or explicit_what is None
                ):
                    raise ObjectiveTrackingRefused(
                        f"Need '{clean_need_id}' was not found on Objective {objective_id}; "
                        "creating a new need requires both from_objective_id and what."
                    )
                if explicit_from_id is None:
                    raise ObjectiveTrackingRefused(
                        "from_objective_id is required when creating a new need."
                    )
                if explicit_what is None:
                    raise ObjectiveTrackingRefused(
                        "what is required when creating a new need."
                    )
                resolved_from_id = explicit_from_id
                resolved_what = explicit_what
                resolved_needed_by = parsed_needed_by if needed_by_set else None
                resolved_state = explicit_state or ObjectiveNeedState.OPEN
                check_target_and_cycle = True
            else:
                resolved_from_id = (
                    explicit_from_id
                    if explicit_from_id is not None
                    else existing_need.from_objective_id
                )
                resolved_what = (
                    explicit_what if explicit_what is not None else existing_need.what
                )
                resolved_needed_by = (
                    parsed_needed_by if needed_by_set else existing_need.needed_by
                )
                resolved_state = (
                    explicit_state if explicit_state is not None else existing_need.state
                )
                check_target_and_cycle = resolved_from_id != existing_need.from_objective_id

            if resolved_from_id == objective_id:
                raise ObjectiveTrackingRefused("An Objective cannot depend on itself.")
            resolved_need_id = clean_need_id or _deterministic_tracking_id(
                "obj_need",
                writer=writer,
                objective_id=objective_id,
                content={
                    "from_objective_id": resolved_from_id,
                    "what": resolved_what,
                    "needed_by": resolved_needed_by,
                    "state": resolved_state.value,
                },
                existing_ids={n.need_id for n in current_obj.needs},
            )
            try:
                candidate_template = ObjectiveNeedRecord(
                    need_id=resolved_need_id,
                    from_objective_id=resolved_from_id,
                    what=resolved_what,
                    needed_by=resolved_needed_by,
                    state=resolved_state,
                )
            except ValueError as exc:
                raise ObjectiveTrackingRefused(str(exc)) from exc

            if check_target_and_cycle:
                target_obj = self._read_objective_record_strict(resolved_from_id)
                same_team = (
                    not current_obj.team_id
                    or not (target_obj.team_id if target_obj else None)
                    or (target_obj is not None and target_obj.team_id == current_obj.team_id)
                )
                if (
                    target_obj is None
                    or target_obj.status in {ObjectiveStatus.DELETING, ObjectiveStatus.DELETED}
                    or target_obj.owner_canonical_user_id != current_obj.owner_canonical_user_id
                    or not same_team
                ):
                    raise ObjectiveTrackingRefused(
                        f"Referenced Objective '{resolved_from_id}' was not found or belongs to another owner."
                    )

                # Traverse needs directly by objective_id with a visited set so neither
                # closed/satisfied statuses nor list limits can hide a cycle (C07, F6).
                visited: set[str] = set()
                stack: list[str] = [resolved_from_id]
                while stack:
                    node_id = stack.pop()
                    if node_id == objective_id:
                        raise ObjectiveTrackingRefused(
                            "Adding this need would create a circular dependency between Objectives."
                        )
                    if node_id in visited:
                        continue
                    visited.add(node_id)
                    node = (
                        target_obj
                        if node_id == resolved_from_id
                        else self._read_objective_record_strict(node_id)
                    )
                    if node is None:
                        continue
                    if node.owner_canonical_user_id != current_obj.owner_canonical_user_id:
                        continue
                    if current_obj.team_id and node.team_id and node.team_id != current_obj.team_id:
                        continue
                    for dep in node.needs or ():
                        if dep.from_objective_id not in visited:
                            stack.append(dep.from_objective_id)

            def apply_need(objective: ObjectiveRecord) -> bool:
                self._assert_objective_writable_for_tracking(objective)
                now_ts = datetime.now(timezone.utc).isoformat()
                existing_idx: Optional[int] = None
                if clean_need_id is not None:
                    for idx, existing in enumerate(objective.needs):
                        if existing.need_id == clean_need_id:
                            existing_idx = idx
                            break
                if existing_idx is None and existing_need is not None:
                    raise ObjectiveTrackingRefused(
                        f"Need '{clean_need_id}' was not found on Objective {objective_id}."
                    )
                try:
                    new_record = ObjectiveNeedRecord(
                        need_id=candidate_template.need_id,
                        from_objective_id=resolved_from_id,
                        what=candidate_template.what,
                        needed_by=resolved_needed_by,
                        state=resolved_state,
                        updated_at=now_ts,
                    )
                except ValueError as exc:
                    raise ObjectiveTrackingRefused(str(exc)) from exc
                if existing_idx is not None:
                    prev = objective.needs[existing_idx]
                    if (
                        prev.from_objective_id == new_record.from_objective_id
                        and prev.what == new_record.what
                        and prev.needed_by == new_record.needed_by
                        and prev.state == new_record.state
                    ):
                        saved_holder["need"] = prev
                        return False
                    objective.needs[existing_idx] = new_record
                else:
                    if len(objective.needs) >= MAX_OBJECTIVE_NEEDS:
                        raise ObjectiveTrackingRefused(
                            f"An Objective can record at most {MAX_OBJECTIVE_NEEDS} needs."
                        )
                    objective.needs.append(new_record)
                saved_holder["need"] = new_record
                saved_holder["changed"] = True
                self._append_objective_event(
                    objective,
                    ObjectiveEventType.PROGRESS_UPDATED,
                    f"Recorded dependency on {resolved_from_id}: {new_record.what}",
                    task_id=task_id,
                    plan_id=plan_id or objective.current_plan_id,
                    user_visible=user_visible,
                    details={
                        "tracking_action": "upsert_need",
                        "need_id": new_record.need_id,
                        "from_objective_id": resolved_from_id,
                        "state": new_record.state.value,
                    },
                )
                return True

            objective = self._commit_change(
                objective_id, apply_need, expected_version=expected_version, writer=writer
            )
        if objective is None or saved_holder["need"] is None:
            return None
        if saved_holder["changed"]:
            saved_need = saved_holder["need"]
            self._emit_tracking_updated(
                objective,
                summary=f"Objective dependency updated: {objective.title}",
                task_id=task_id,
                user_visible=user_visible,
                details={
                    "tracking_action": "upsert_need",
                    "need_id": saved_need.need_id,
                    "from_objective_id": saved_need.from_objective_id,
                    "state": saved_need.state.value,
                },
            )
        return objective, saved_holder["need"]

    def remove_objective_need(
        self,
        objective_id: str,
        need_id: str,
        *,
        expected_version: Optional[str] = None,
        task_id: Optional[str] = None,
        plan_id: Optional[str] = None,
        user_visible: bool = True,
        writer: Optional[ObjectiveWriter] = None,
    ) -> Optional[tuple[ObjectiveRecord, ObjectiveNeedRecord]]:
        """Remove a recorded dependency from an Objective by ``need_id``."""
        try:
            clean_need_id = require_record_id(need_id, field_name="need_id")
        except ValueError as exc:
            raise ObjectiveTrackingRefused(str(exc)) from exc
        removed_holder: dict[str, Any] = {"need": None}

        def apply_remove(objective: ObjectiveRecord) -> bool:
            self._assert_objective_writable_for_tracking(objective)
            for idx, existing in enumerate(objective.needs):
                if existing.need_id == clean_need_id:
                    removed_holder["need"] = objective.needs.pop(idx)
                    self._append_objective_event(
                        objective,
                        ObjectiveEventType.PROGRESS_UPDATED,
                        f"Removed dependency {clean_need_id}.",
                        task_id=task_id,
                        plan_id=plan_id or objective.current_plan_id,
                        user_visible=user_visible,
                        details={"tracking_action": "remove_need", "need_id": clean_need_id},
                    )
                    return True
            raise ObjectiveTrackingRefused(
                f"Need '{clean_need_id}' was not found on Objective {objective_id}."
            )

        objective = self._commit_change(
            objective_id, apply_remove, expected_version=expected_version, writer=writer
        )
        if objective is None or removed_holder["need"] is None:
            return None
        removed_need = removed_holder["need"]
        self._emit_tracking_updated(
            objective,
            summary=f"Objective dependency removed: {objective.title}",
            task_id=task_id,
            user_visible=user_visible,
            details={
                "tracking_action": "remove_need",
                "need_id": removed_need.need_id,
            },
        )
        return objective, removed_holder["need"]

    def record_objective_measurement(
        self,
        objective_id: str,
        *,
        measurement_id: Optional[str] = None,
        name: Optional[str] = None,
        unit: Optional[str] = None,
        change_unit: bool = False,
        target: Any = _UNSET,
        better_direction: Optional[ObjectiveMeasurementDirection | str] = None,
        point_date: Optional[str] = None,
        point_value: Any = None,
        point_note: Optional[str] = None,
        expected_version: Optional[str] = None,
        task_id: Optional[str] = None,
        plan_id: Optional[str] = None,
        user_visible: bool = True,
        writer: Optional[ObjectiveWriter] = None,
    ) -> Optional[
        tuple[
            ObjectiveRecord,
            ObjectiveMeasurementRecord,
            Optional[ObjectiveMeasurementPoint],
            int,
        ]
    ]:
        """Create/update a measurement series or record a dated point on an Objective (C04, C22, C26, C28)."""
        try:
            clean_id = (
                require_record_id(measurement_id, field_name="measurement_id")
                if measurement_id not in (None, "")
                else None
            )
            if clean_id is not None:
                _, sep, suffix = clean_id.rpartition(":")
                if sep and CALENDAR_DATE_PATTERN.match(suffix):
                    raise ObjectiveTrackingRefused(
                        "measurement_id must not end with ':<YYYY-MM-DD>' because that suffix is reserved for measurement point keys."
                    )
            clean_name = name.strip() if isinstance(name, str) and name.strip() else None
            if clean_id is None and clean_name is None:
                raise ObjectiveTrackingRefused("Provide measurement_id or name.")

            parsed_direction: Optional[ObjectiveMeasurementDirection] = None
            if better_direction not in (None, ""):
                parsed_direction = (
                    better_direction
                    if isinstance(better_direction, ObjectiveMeasurementDirection)
                    else ObjectiveMeasurementDirection(str(better_direction).strip().lower())
                )
            parsed_target: Any = _UNSET
            if target is not _UNSET:
                parsed_target = (
                    None
                    if target in (None, "")
                    else validate_finite_number(target, field_name="target", allow_none=True)
                )
            provided_unit: Optional[str] = None
            if unit is not None:
                if not isinstance(unit, str):
                    raise ObjectiveTrackingRefused("unit must be a string")
                provided_unit = unit.strip()

            new_point: Optional[ObjectiveMeasurementPoint] = None
            if point_date not in (None, ""):
                if point_value is None or point_value == "":
                    raise ObjectiveTrackingRefused(
                        "point_value is required when point_date is provided."
                    )
                new_point = ObjectiveMeasurementPoint(
                    date=point_date,
                    value=point_value,
                    note=point_note,
                )
            elif point_value is not None or (
                point_note is not None and str(point_note).strip() != ""
            ):
                raise ObjectiveTrackingRefused(
                    "point_date is required when recording a point value or note."
                )
        except ObjectiveTrackingRefused:
            raise
        except ValueError as exc:
            raise ObjectiveTrackingRefused(str(exc)) from exc

        state_box: dict[str, Any] = {
            "measurement": None,
            "points_thinned": 0,
            "oldest_kept_date": None,
            "changed": False,
        }

        def apply_measurement(objective: ObjectiveRecord) -> bool:
            self._assert_objective_writable_for_tracking(objective)
            now_ts = datetime.now(timezone.utc).isoformat()
            existing_idx: Optional[int] = None
            if clean_id is not None:
                for idx, item in enumerate(objective.measurements):
                    if item.measurement_id == clean_id:
                        existing_idx = idx
                        break
            if existing_idx is None and clean_name is not None:
                # Look up by name inside the write transaction so two concurrent
                # requests creating the same named metric merge into one series.
                name_key = clean_name.lower()
                for idx, item in enumerate(objective.measurements):
                    if item.name.strip().lower() == name_key:
                        if clean_id is not None and item.measurement_id != clean_id:
                            raise ObjectiveTrackingRefused(
                                f"Measurement named '{item.name}' already exists with id '{item.measurement_id}'; "
                                "pass that measurement_id or choose a different name."
                            )
                        existing_idx = idx
                        break

            if existing_idx is None:
                if clean_name is None:
                    raise ObjectiveTrackingRefused(
                        f"Measurement '{clean_id}' was not found; provide name to create a new measurement."
                    )
                if len(objective.measurements) >= MAX_OBJECTIVE_MEASUREMENTS:
                    raise ObjectiveTrackingRefused(
                        f"An Objective can record at most {MAX_OBJECTIVE_MEASUREMENTS} measurements."
                    )
                try:
                    resolved_measurement_id = clean_id or _deterministic_tracking_id(
                        "obj_meas",
                        writer=writer,
                        objective_id=objective_id,
                        content={"name": clean_name.lower()},
                        existing_ids={m.measurement_id for m in objective.measurements},
                    )
                    created = ObjectiveMeasurementRecord(
                        measurement_id=resolved_measurement_id,
                        name=clean_name,
                        unit=provided_unit or "",
                        target=None if parsed_target is _UNSET else parsed_target,
                        better_direction=parsed_direction or ObjectiveMeasurementDirection.HIGHER,
                        points=[new_point] if new_point is not None else [],
                        updated_at=now_ts,
                    )
                except ValueError as exc:
                    raise ObjectiveTrackingRefused(str(exc)) from exc
                objective.measurements.append(created)
                state_box["measurement"] = created
                state_box["points_thinned"] = 0
                state_box["changed"] = True
                return True

            existing = objective.measurements[existing_idx]
            if clean_name is not None and clean_name.lower() != existing.name.strip().lower():
                for other_idx, other in enumerate(objective.measurements):
                    if other_idx != existing_idx and other.name.strip().lower() == clean_name.lower():
                        raise ObjectiveTrackingRefused(
                            f"Another measurement named '{other.name}' already exists on this Objective."
                        )

            # C22, C28, C32: verify unit inside the write. Labeling a previously
            # unitless series ('' -> named) adds a missing label without converting
            # values; changing or clearing an existing named unit is refused whenever
            # points exist at other dates or an existing target would be relabeled.
            stored_unit = existing.unit.strip()
            next_unit = stored_unit
            if change_unit:
                if provided_unit is None:
                    raise ObjectiveTrackingRefused("Pass unit when change_unit=True.")
                if provided_unit != stored_unit:
                    if stored_unit:
                        other_points = [
                            pt
                            for pt in existing.points
                            if new_point is None or pt.date != new_point.date
                        ]
                        if other_points:
                            raise ObjectiveTrackingRefused(
                                f"Cannot change unit of measurement '{existing.name}' from "
                                f"'{stored_unit}' to '{provided_unit or '(none)'}' "
                                f"while {len(other_points)} point(s) exist at other dates; "
                                "start a new measurement series under a different name for the new unit "
                                "so older points are not relabeled without conversion."
                            )
                        if existing.target is not None and parsed_target is _UNSET:
                            raise ObjectiveTrackingRefused(
                                f"Measurement '{existing.name}' has target {format_decimal_string(existing.target)} "
                                f"in '{stored_unit}'; pass the converted target (or '' / null to clear target) "
                                f"when changing unit to '{provided_unit or '(none)'}'."
                            )
                    next_unit = provided_unit
            elif new_point is not None:
                if stored_unit:
                    if not provided_unit:
                        raise ObjectiveTrackingRefused(
                            f"Measurement '{existing.name}' records values in '{stored_unit}'; "
                            f"pass unit='{stored_unit}' when adding a point, or start a new series "
                            "under a different name for a different unit."
                        )
                    if provided_unit != stored_unit:
                        raise ObjectiveTrackingRefused(
                            f"Measurement '{existing.name}' currently uses unit '{stored_unit}', not '{provided_unit}'. "
                            f"Convert the value to '{stored_unit}', or start a new series under a different name for '{provided_unit}'."
                        )
                elif provided_unit:
                    raise ObjectiveTrackingRefused(
                        f"Measurement '{existing.name}' currently has no unit, not '{provided_unit}'. "
                        "Omit unit to keep it unitless, pass change_unit=True to add a unit label, "
                        "or start a new series under a different name for a unit."
                    )
            elif provided_unit is not None and provided_unit != stored_unit:
                raise ObjectiveTrackingRefused(
                    f"Measurement '{existing.name}' currently uses unit '{stored_unit or '(none)'}'. "
                    "Pass change_unit=True (to label a unitless series or when no points exist at other dates) "
                    "or start a new series under a different name to change units."
                )

            next_name = (
                clean_name
                if (clean_name is not None and clean_name.lower() != existing.name.strip().lower())
                else existing.name
            )
            next_target = existing.target if parsed_target is _UNSET else parsed_target
            next_direction = parsed_direction if parsed_direction is not None else existing.better_direction
            next_points = [p.model_copy(deep=True) for p in existing.points]
            points_thinned = 0
            oldest_kept_date: Optional[str] = None

            if new_point is not None:
                replaced = False
                for p_idx, existing_pt in enumerate(next_points):
                    if existing_pt.date == new_point.date:
                        next_points[p_idx] = new_point
                        replaced = True
                        break
                if not replaced:
                    if len(next_points) >= MAX_OBJECTIVE_MEASUREMENT_POINTS:
                        next_points.sort(key=lambda pt: pt.date)
                        oldest_kept = next_points[0].date
                        if new_point.date < oldest_kept:
                            raise ObjectiveTrackingRefused(
                                f"Point date {new_point.date} is older than the "
                                f"{MAX_OBJECTIVE_MEASUREMENT_POINTS}-point retention window starting {oldest_kept}."
                            )
                        next_points.append(new_point)
                        next_points.sort(key=lambda pt: pt.date)
                        points_thinned = len(next_points) - MAX_OBJECTIVE_MEASUREMENT_POINTS
                        next_points = next_points[-MAX_OBJECTIVE_MEASUREMENT_POINTS:]
                        oldest_kept_date = next_points[0].date
                    else:
                        next_points.append(new_point)
                        next_points.sort(key=lambda pt: pt.date)

            try:
                updated = ObjectiveMeasurementRecord(
                    measurement_id=existing.measurement_id,
                    name=next_name,
                    unit=next_unit,
                    target=next_target,
                    better_direction=next_direction,
                    points=next_points,
                    updated_at=now_ts,
                )
            except ValueError as exc:
                raise ObjectiveTrackingRefused(str(exc)) from exc
            unchanged = (
                existing.name == updated.name
                and existing.unit == updated.unit
                and existing.target == updated.target
                and existing.better_direction == updated.better_direction
                and [(p.date, p.value, p.note) for p in existing.points]
                == [(p.date, p.value, p.note) for p in updated.points]
            )
            if unchanged:
                state_box["measurement"] = existing
                return False
            objective.measurements[existing_idx] = updated
            state_box["measurement"] = updated
            state_box["points_thinned"] = points_thinned
            state_box["oldest_kept_date"] = oldest_kept_date
            state_box["changed"] = True
            # C04: Do not append an event_log entry per measurement point; the change ledger records it.
            return True

        objective = self._commit_change(
            objective_id, apply_measurement, expected_version=expected_version, writer=writer
        )
        if objective is None or state_box["measurement"] is None:
            return None
        saved_measurement: ObjectiveMeasurementRecord = state_box["measurement"]
        points_thinned = int(state_box["points_thinned"] or 0)
        if points_thinned > 0:
            self._logger.info(
                "Thinned oldest Objective measurement points. "
                "event=objective_measurement_points_thinned objective_id=%s "
                "measurement_id=%s points_thinned=%s oldest_kept_date=%s",
                objective_id,
                saved_measurement.measurement_id,
                points_thinned,
                state_box["oldest_kept_date"],
            )
        if state_box["changed"]:
            meas_details: Dict[str, Any] = {
                "tracking_action": "record_measurement",
                "measurement_id": saved_measurement.measurement_id,
                "name": saved_measurement.name,
                "unit": saved_measurement.unit,
                "point_count": len(saved_measurement.points),
            }
            if new_point is not None:
                meas_details["point"] = new_point.model_dump(mode="json")
            if points_thinned > 0:
                meas_details["points_thinned"] = points_thinned
            self._emit_tracking_updated(
                objective,
                summary=f"Objective measurement updated: {saved_measurement.name}",
                task_id=task_id,
                user_visible=user_visible,
                details=meas_details,
            )
        return objective, saved_measurement, new_point, points_thinned

    def remove_objective_measurement(
        self,
        objective_id: str,
        *,
        measurement_id: Optional[str] = None,
        name: Optional[str] = None,
        point_date: Optional[str] = None,
        expected_version: Optional[str] = None,
        task_id: Optional[str] = None,
        plan_id: Optional[str] = None,
        user_visible: bool = True,
        writer: Optional[ObjectiveWriter] = None,
    ) -> Optional[tuple[ObjectiveRecord, ObjectiveMeasurementRecord]]:
        """Remove a measurement series, or one point by ``point_date`` (F9), by ``measurement_id`` or ``name``."""
        try:
            clean_id = (
                require_record_id(measurement_id, field_name="measurement_id")
                if measurement_id not in (None, "")
                else None
            )
            clean_point_date = (
                validate_calendar_date(point_date, field_name="point_date")
                if point_date not in (None, "")
                else None
            )
        except ValueError as exc:
            raise ObjectiveTrackingRefused(str(exc)) from exc
        clean_name = name.strip() if isinstance(name, str) and name.strip() else None
        if clean_id is None and clean_name is None:
            raise ObjectiveTrackingRefused("Provide measurement_id or name.")
        removed_box: dict[str, Any] = {"measurement": None}

        def apply_remove(objective: ObjectiveRecord) -> bool:
            self._assert_objective_writable_for_tracking(objective)
            target_idx: Optional[int] = None
            if clean_id is not None:
                for idx, item in enumerate(objective.measurements):
                    if item.measurement_id == clean_id:
                        target_idx = idx
                        break
            elif clean_name is not None:
                name_key = clean_name.lower()
                for idx, item in enumerate(objective.measurements):
                    if item.name.strip().lower() == name_key:
                        target_idx = idx
                        break
            if target_idx is None:
                label = clean_id or clean_name
                raise ObjectiveTrackingRefused(
                    f"Measurement '{label}' was not found on Objective {objective_id}."
                )
            if clean_point_date is None:
                removed_box["measurement"] = objective.measurements.pop(target_idx)
                return True
            existing = objective.measurements[target_idx]
            remaining_points = [
                pt.model_copy(deep=True) for pt in existing.points if pt.date != clean_point_date
            ]
            if len(remaining_points) == len(existing.points):
                raise ObjectiveTrackingRefused(
                    f"Measurement '{existing.name}' has no point recorded for date {clean_point_date}."
                )
            now_ts = datetime.now(timezone.utc).isoformat()
            updated = ObjectiveMeasurementRecord(
                measurement_id=existing.measurement_id,
                name=existing.name,
                unit=existing.unit,
                target=existing.target,
                better_direction=existing.better_direction,
                points=remaining_points,
                updated_at=now_ts,
            )
            objective.measurements[target_idx] = updated
            removed_box["measurement"] = updated
            return True

        objective = self._commit_change(
            objective_id, apply_remove, expected_version=expected_version, writer=writer
        )
        if objective is None or removed_box["measurement"] is None:
            return None
        target_measurement = removed_box["measurement"]
        remove_details: Dict[str, Any] = {
            "tracking_action": "remove_measurement",
            "measurement_id": target_measurement.measurement_id,
            "name": target_measurement.name,
        }
        if clean_point_date is not None:
            remove_details["removed_point_date"] = clean_point_date
            remove_details["point_count"] = len(target_measurement.points)
            remove_summary = f"Objective measurement point removed: {target_measurement.name} ({clean_point_date})"
        else:
            remove_details["series_removed"] = True
            remove_summary = f"Objective measurement removed: {target_measurement.name}"
        self._emit_tracking_updated(
            objective,
            summary=remove_summary,
            task_id=task_id,
            user_visible=user_visible,
            details=remove_details,
        )
        return objective, target_measurement

    def upsert_objective_proposal(
        self,
        objective_id: str,
        *,
        proposal_id: Optional[str] = None,
        question: Optional[str] = None,
        options: Optional[List[Any]] = None,
        recommended_option_id: Any = _UNSET,
        state: Optional[ObjectiveProposalState | str] = None,
        chosen_option_id: Any = _UNSET,
        answer_summary: Any = _UNSET,
        expected_version: Optional[str] = None,
        task_id: Optional[str] = None,
        plan_id: Optional[str] = None,
        user_visible: bool = True,
        writer: Optional[ObjectiveWriter] = None,
    ) -> Optional[tuple[ObjectiveRecord, ObjectiveProposalRecord, Optional[str]]]:
        """Create or update a conversational proposal on an Objective (never an access decision)."""
        try:
            clean_proposal_id = (
                require_record_id(proposal_id, field_name="proposal_id")
                if proposal_id not in (None, "")
                else None
            )
            parsed_state: Optional[ObjectiveProposalState] = None
            if state not in (None, ""):
                parsed_state = (
                    state
                    if isinstance(state, ObjectiveProposalState)
                    else ObjectiveProposalState(str(state).strip().lower())
                )
            parsed_options: Optional[List[ObjectiveProposalOption]] = None
            explicit_option_ids: Optional[List[Optional[str]]] = None
            if options is not None:
                parsed_options = []
                explicit_option_ids = []
                seen_opt_ids: set[str] = set()
                for idx, raw_opt in enumerate(options):
                    if isinstance(raw_opt, ObjectiveProposalOption):
                        parsed_options.append(raw_opt)
                        explicit_option_ids.append(raw_opt.option_id)
                        seen_opt_ids.add(raw_opt.option_id)
                    elif isinstance(raw_opt, dict):
                        opt_dict = dict(raw_opt)
                        raw_opt_id = opt_dict.get("option_id")
                        has_explicit_id = raw_opt_id not in (None, "")
                        if not has_explicit_id:
                            opt_dict["option_id"] = _deterministic_tracking_id(
                                "obj_opt",
                                writer=writer,
                                objective_id=objective_id,
                                content={
                                    "proposal_id": clean_proposal_id or "",
                                    "question": str(question or "").strip(),
                                    "index": idx,
                                    "label": str(opt_dict.get("label") or "").strip(),
                                    "cost": str(opt_dict.get("cost") or "").strip(),
                                    "consequence": str(opt_dict.get("consequence") or "").strip(),
                                },
                                existing_ids=seen_opt_ids,
                            )
                        validated_opt = ObjectiveProposalOption.model_validate(opt_dict)
                        parsed_options.append(validated_opt)
                        explicit_option_ids.append(
                            validated_opt.option_id if has_explicit_id else None
                        )
                        seen_opt_ids.add(validated_opt.option_id)
                    else:
                        raise ObjectiveTrackingRefused(
                            "Each proposal option must be a JSON object with at least a label."
                        )
        except ObjectiveTrackingRefused:
            raise
        except ValueError as exc:
            raise ObjectiveTrackingRefused(str(exc)) from exc

        result_box: dict[str, Any] = {
            "proposal": None,
            "pruned_proposal_id": None,
            "changed": False,
        }

        def apply_proposal(objective: ObjectiveRecord) -> bool:
            now_ts = datetime.now(timezone.utc).isoformat()
            existing_idx: Optional[int] = None
            if clean_proposal_id is not None:
                for idx, item in enumerate(objective.proposals):
                    if item.proposal_id == clean_proposal_id:
                        existing_idx = idx
                        break

            # F7: On a closed (terminal) Objective, allow only withdrawing or
            # answering an existing open proposal so finished work does not leave
            # unanswered prompts hanging; refuse new proposals or other edits.
            if objective.status in self._objective_terminal_statuses():
                can_close_open = (
                    existing_idx is not None
                    and objective.proposals[existing_idx].state == ObjectiveProposalState.OPEN
                    and parsed_state in {ObjectiveProposalState.WITHDRAWN, ObjectiveProposalState.ANSWERED}
                    and question in (None, "")
                    and parsed_options is None
                    and recommended_option_id is _UNSET
                )
                if not can_close_open:
                    self._assert_objective_writable_for_tracking(objective)
            else:
                self._assert_objective_writable_for_tracking(objective)

            if existing_idx is None:
                if clean_proposal_id is not None and (
                    not question or not str(question).strip() or not parsed_options
                ):
                    raise ObjectiveTrackingRefused(
                        f"Proposal '{clean_proposal_id}' was not found on Objective {objective_id}; "
                        "creating a new proposal requires both question and options (2 to 4 options)."
                    )
                if not question or not str(question).strip():
                    raise ObjectiveTrackingRefused(
                        "question is required when creating a new proposal."
                    )
                if not parsed_options:
                    raise ObjectiveTrackingRefused(
                        "options are required when creating a new proposal (2 to 4 options)."
                    )
                next_state = parsed_state or ObjectiveProposalState.OPEN
                next_rec = (
                    None
                    if recommended_option_id is _UNSET or recommended_option_id in (None, "")
                    else str(recommended_option_id).strip()
                )
                next_chosen = (
                    None
                    if chosen_option_id is _UNSET or chosen_option_id in (None, "")
                    else str(chosen_option_id).strip()
                )
                next_answer = (
                    None
                    if answer_summary is _UNSET or answer_summary in (None, "")
                    else str(answer_summary).strip()
                )
                resolved_proposal_id = clean_proposal_id or _deterministic_tracking_id(
                    "obj_prop",
                    writer=writer,
                    objective_id=objective_id,
                    content={
                        "question": str(question).strip(),
                        "options": [
                            [o.option_id, o.label, o.cost, o.consequence]
                            for o in parsed_options
                        ],
                        "recommended_option_id": next_rec,
                        "state": next_state.value,
                        "chosen_option_id": next_chosen,
                        "answer_summary": next_answer,
                    },
                    existing_ids={p.proposal_id for p in objective.proposals},
                )
                try:
                    created = ObjectiveProposalRecord(
                        proposal_id=resolved_proposal_id,
                        question=question,
                        options=parsed_options,
                        recommended_option_id=next_rec,
                        state=next_state,
                        chosen_option_id=next_chosen,
                        answer_summary=next_answer,
                        created_at=now_ts,
                        updated_at=now_ts,
                    )
                except ValueError as exc:
                    raise ObjectiveTrackingRefused(str(exc)) from exc
                # F8 + C55: Repeating an open new-proposal call with the same
                # question returns the existing open proposal silently only when
                # its options and recommendation also match. Otherwise refuse
                # and name the open proposal_id so callers pass it to edit it.
                if clean_proposal_id is None and next_state == ObjectiveProposalState.OPEN:
                    norm_q = " ".join(str(created.question).strip().lower().split())
                    for existing_prop in objective.proposals:
                        if (
                            existing_prop.state == ObjectiveProposalState.OPEN
                            and " ".join(str(existing_prop.question).strip().lower().split()) == norm_q
                        ):
                            same_options = (
                                len(existing_prop.options) == len(created.options)
                                and all(
                                    (old.label, old.cost, old.consequence)
                                    == (new.label, new.cost, new.consequence)
                                    and (
                                        exp_id is None
                                        or old.option_id == exp_id
                                    )
                                    for old, new, exp_id in zip(
                                        existing_prop.options,
                                        created.options,
                                        explicit_option_ids or [None] * len(created.options),
                                    )
                                )
                            )
                            same_rec = existing_prop.recommended_option_id == created.recommended_option_id
                            if same_options and same_rec:
                                result_box["proposal"] = existing_prop
                                return False
                            raise ObjectiveTrackingRefused(
                                f"An open proposal '{existing_prop.proposal_id}' already asks this question "
                                "with different options or recommendation. Pass "
                                f"proposal_id='{existing_prop.proposal_id}' to change that choice."
                            )
                if len(objective.proposals) >= MAX_OBJECTIVE_PROPOSALS:
                    closed = [
                        p
                        for p in objective.proposals
                        if p.state in {ObjectiveProposalState.ANSWERED, ObjectiveProposalState.WITHDRAWN}
                    ]
                    if not closed:
                        raise ObjectiveTrackingRefused(
                            f"An Objective can have at most {MAX_OBJECTIVE_PROPOSALS} proposals and all "
                            f"{MAX_OBJECTIVE_PROPOSALS} are open. Answer or withdraw an existing proposal first."
                        )
                    oldest_closed = min(
                        closed, key=lambda p: (p.updated_at, p.created_at, p.proposal_id)
                    )
                    objective.proposals = [
                        p for p in objective.proposals if p.proposal_id != oldest_closed.proposal_id
                    ]
                    result_box["pruned_proposal_id"] = oldest_closed.proposal_id
                objective.proposals.append(created)
                result_box["proposal"] = created
                result_box["changed"] = True
                self._append_objective_event(
                    objective,
                    ObjectiveEventType.PROGRESS_UPDATED,
                    f"Recorded proposal ({created.state.value}): {created.question}",
                    task_id=task_id,
                    plan_id=plan_id or objective.current_plan_id,
                    user_visible=user_visible,
                    details={
                        "tracking_action": "upsert_proposal",
                        "proposal_id": created.proposal_id,
                        "state": created.state.value,
                    },
                )
                return True

            existing = objective.proposals[existing_idx]
            next_state = parsed_state if parsed_state is not None else existing.state
            next_question = question if question not in (None, "") else existing.question
            next_options = (
                parsed_options
                if parsed_options is not None
                else [opt.model_copy(deep=True) for opt in existing.options]
            )
            next_rec = (
                existing.recommended_option_id
                if recommended_option_id is _UNSET
                else (
                    None
                    if recommended_option_id in (None, "")
                    else str(recommended_option_id).strip()
                )
            )
            if next_state in {ObjectiveProposalState.OPEN, ObjectiveProposalState.WITHDRAWN}:
                if chosen_option_id is not _UNSET and chosen_option_id not in (None, ""):
                    raise ObjectiveTrackingRefused(
                        "chosen_option_id is only allowed when proposal state is 'answered'."
                    )
                next_chosen = None
                if next_state == ObjectiveProposalState.OPEN and answer_summary is _UNSET:
                    next_answer = None
                elif answer_summary is _UNSET:
                    next_answer = existing.answer_summary
                else:
                    next_answer = (
                        None if answer_summary in (None, "") else str(answer_summary).strip()
                    )
            else:
                next_chosen = (
                    existing.chosen_option_id
                    if chosen_option_id is _UNSET
                    else (
                        None
                        if chosen_option_id in (None, "")
                        else str(chosen_option_id).strip()
                    )
                )
                next_answer = (
                    existing.answer_summary
                    if answer_summary is _UNSET
                    else (
                        None if answer_summary in (None, "") else str(answer_summary).strip()
                    )
                )

            try:
                updated = ObjectiveProposalRecord(
                    proposal_id=existing.proposal_id,
                    question=next_question,
                    options=next_options,
                    recommended_option_id=next_rec,
                    state=next_state,
                    chosen_option_id=next_chosen,
                    answer_summary=next_answer,
                    created_at=existing.created_at,
                    updated_at=now_ts,
                )
            except ValueError as exc:
                raise ObjectiveTrackingRefused(str(exc)) from exc
            unchanged = (
                existing.question == updated.question
                and existing.recommended_option_id == updated.recommended_option_id
                and existing.state == updated.state
                and existing.chosen_option_id == updated.chosen_option_id
                and existing.answer_summary == updated.answer_summary
                and [(o.option_id, o.label, o.cost, o.consequence) for o in existing.options]
                == [(o.option_id, o.label, o.cost, o.consequence) for o in updated.options]
            )
            if unchanged:
                result_box["proposal"] = existing
                return False
            objective.proposals[existing_idx] = updated
            result_box["proposal"] = updated
            result_box["changed"] = True
            self._append_objective_event(
                objective,
                ObjectiveEventType.PROGRESS_UPDATED,
                f"Updated proposal ({updated.state.value}): {updated.question}",
                task_id=task_id,
                plan_id=plan_id or objective.current_plan_id,
                user_visible=user_visible,
                details={
                    "tracking_action": "upsert_proposal",
                    "proposal_id": updated.proposal_id,
                    "state": updated.state.value,
                },
            )
            return True

        objective = self._commit_change(
            objective_id, apply_proposal, expected_version=expected_version, writer=writer
        )
        if objective is None or result_box["proposal"] is None:
            return None
        pruned_id: Optional[str] = result_box["pruned_proposal_id"]
        if pruned_id:
            self._logger.info(
                "Pruned oldest closed Objective proposal to stay within limit. "
                "event=objective_proposal_pruned objective_id=%s pruned_proposal_id=%s",
                objective_id,
                pruned_id,
            )
        if result_box["changed"]:
            saved_proposal = result_box["proposal"]
            prop_details: Dict[str, Any] = {
                "tracking_action": "upsert_proposal",
                "proposal_id": saved_proposal.proposal_id,
                "state": saved_proposal.state.value,
            }
            if saved_proposal.chosen_option_id:
                prop_details["chosen_option_id"] = saved_proposal.chosen_option_id
            if pruned_id:
                prop_details["pruned_proposal_id"] = pruned_id
            self._emit_tracking_updated(
                objective,
                summary=f"Objective proposal updated: {objective.title}",
                task_id=task_id,
                user_visible=user_visible,
                details=prop_details,
            )
        return objective, result_box["proposal"], pruned_id

    @staticmethod
    def _parse_step_date_args(
        *,
        step_id: Optional[str],
        step_order: Optional[int],
        expected_start: Optional[str],
        expected_end: Optional[str],
        expected_step_updated_at: Optional[str],
    ) -> tuple[str, Optional[int], Optional[str], Optional[str], Optional[str]]:
        step_id_clean = str(step_id).strip() if step_id is not None else ""
        if step_order is not None:
            if isinstance(step_order, bool) or not isinstance(step_order, int) or step_order < 0:
                raise ObjectiveTrackingRefused("step_order must be a non-negative integer.")
        if not step_id_clean and step_order is None:
            raise ObjectiveTrackingRefused("Provide step_id or step_order to identify which step to update.")
        if expected_start is None and expected_end is None:
            raise ObjectiveTrackingRefused(
                "Provide expected_start, expected_end, or both (pass an empty string to clear a date)."
            )
        expected_ts_clean: Optional[str] = None
        if expected_step_updated_at is not None:
            if not isinstance(expected_step_updated_at, str):
                raise ObjectiveTrackingRefused("expected_step_updated_at must be a string timestamp.")
            stripped_ts = expected_step_updated_at.strip()
            if stripped_ts:
                expected_ts_clean = stripped_ts
        try:
            parsed_start = (
                None
                if expected_start in (None, "")
                else validate_calendar_date(expected_start, field_name="expected_start")
            )
            parsed_end = (
                None
                if expected_end in (None, "")
                else validate_calendar_date(expected_end, field_name="expected_end")
            )
        except ValueError as exc:
            raise ObjectiveTrackingRefused(str(exc)) from exc
        return step_id_clean, step_order, parsed_start, parsed_end, expected_ts_clean

    @staticmethod
    def _step_item_summary(
        target_item: ExecutionPlanItem,
        target_index: int,
        items: Sequence[ExecutionPlanItem],
    ) -> Dict[str, Any]:
        return {
            "step": {
                "step_id": target_item.step_id,
                "order_index": target_index,
                "title": target_item.title,
                "status": target_item.status.value,
                "expected_start": target_item.expected_start,
                "expected_end": target_item.expected_end,
                "started_at": target_item.started_at,
                "ended_at": target_item.ended_at,
                "updated_at": target_item.updated_at,
            },
            "steps": [
                {
                    "step_id": item.step_id,
                    "order_index": idx,
                    "title": item.title,
                    "expected_start": item.expected_start,
                    "expected_end": item.expected_end,
                    "updated_at": item.updated_at,
                }
                for idx, item in enumerate(items)
            ],
        }

    @staticmethod
    def _resolve_step_date_change(
        step: PlanStepRecord | ExecutionPlanItem,
        *,
        expected_start: Optional[str],
        expected_end: Optional[str],
        parsed_start: Optional[str],
        parsed_end: Optional[str],
        expected_ts_clean: Optional[str],
        objective_id: str,
        plan_id: str,
    ) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str], bool]:
        """Compute old/new step dates, check range and optimistic step timestamp."""
        old_start = step.expected_start
        old_end = step.expected_end
        new_start = old_start if expected_start is None else parsed_start
        new_end = old_end if expected_end is None else parsed_end
        try:
            validate_date_range(new_start, new_end)
        except ValueError as exc:
            raise ObjectiveTrackingRefused(str(exc)) from exc
        changed = new_start != old_start or new_end != old_end
        if (
            changed
            and expected_ts_clean is not None
            and str(step.updated_at or "").strip() != expected_ts_clean
        ):
            raise ChangeRefused(
                ChangeRefusal.CHANGED_SINCE_READ,
                f"Plan step '{step.step_id}' changed since you read it, so nothing was changed. "
                "Read it again, check that your change still fits, and pass its new step timestamp.",
                {
                    "objective_id": objective_id,
                    "plan_id": plan_id,
                    "step_id": step.step_id,
                },
            )
        return old_start, old_end, new_start, new_end, changed

    def _append_step_dates_event(
        self,
        objective: ObjectiveRecord,
        *,
        plan_id: str,
        step_id: str,
        step_title: str,
        old_expected_start: Optional[str],
        old_expected_end: Optional[str],
        new_expected_start: Optional[str],
        new_expected_end: Optional[str],
        task_id: Optional[str],
        user_visible: bool,
    ) -> ObjectiveEventRecord:
        """Append the Objective event recording a plan step's date update."""
        return self._append_objective_event(
            objective,
            ObjectiveEventType.PROGRESS_UPDATED,
            (
                f"Updated plan step '{step_title}' dates to "
                f"expected_start={new_expected_start or '(none)'}, "
                f"expected_end={new_expected_end or '(none)'}."
            ),
            task_id=task_id,
            plan_id=plan_id,
            user_visible=user_visible,
            details={
                "tracking_action": "set_step_dates",
                "plan_id": plan_id,
                "step_id": step_id,
                "old_expected_start": old_expected_start,
                "old_expected_end": old_expected_end,
                "expected_start": new_expected_start,
                "expected_end": new_expected_end,
            },
        )

    @staticmethod
    def _apply_plan_store_step_dates(
        plan: PlanRecord,
        *,
        step_id_clean: str,
        step_order: Optional[int],
        expected_start: Optional[str],
        expected_end: Optional[str],
        parsed_start: Optional[str],
        parsed_end: Optional[str],
        expected_ts_clean: Optional[str],
        objective_id: str,
    ) -> tuple[PlanRecord, Dict[str, Any]]:
        """Validate and apply step dates onto a deep copy of ``plan`` in the plan store."""
        updated_plan = plan.model_copy(deep=True)
        base_ts = datetime.now(timezone.utc).isoformat()
        plan_id = updated_plan.plan_id

        if updated_plan.plan_steps:
            ordered_steps = sorted(updated_plan.plan_steps, key=lambda item: item.order_index)
            target_step: Optional[PlanStepRecord] = None
            if step_id_clean:
                target_step = next(
                    (step for step in ordered_steps if step.step_id == step_id_clean),
                    None,
                )
                if target_step is None:
                    raise ObjectiveTrackingRefused(
                        f"Plan step '{step_id_clean}' was not found on plan '{plan_id}'."
                    )
                if step_order is not None and target_step.order_index != step_order:
                    raise ObjectiveTrackingRefused(
                        f"step_id '{step_id_clean}' has order_index {target_step.order_index}, not {step_order}."
                    )
            else:
                target_step = next(
                    (step for step in ordered_steps if step.order_index == step_order),
                    None,
                )
                if target_step is None:
                    raise ObjectiveTrackingRefused(
                        f"Plan step at order_index {step_order} was not found on plan '{plan_id}' "
                        f"(valid range: 0..{len(ordered_steps) - 1})."
                    )
            old_start, old_end, new_start, new_end, changed = (
                ObjectiveCoordinator._resolve_step_date_change(
                    target_step,
                    expected_start=expected_start,
                    expected_end=expected_end,
                    parsed_start=parsed_start,
                    parsed_end=parsed_end,
                    expected_ts_clean=expected_ts_clean,
                    objective_id=objective_id,
                    plan_id=plan_id,
                )
            )
            effective_ts = (
                advance_step_timestamp(base_ts, target_step.updated_at)
                if changed
                else target_step.updated_at
            )
            if changed:
                target_step.expected_start = new_start
                target_step.expected_end = new_end
                target_step.updated_at = effective_ts
                updated_plan.updated_at = effective_ts
            return updated_plan, {
                "changed": changed,
                "step_id": target_step.step_id,
                "step_title": target_step.title,
                "old_expected_start": old_start,
                "old_expected_end": old_end,
                "new_expected_start": target_step.expected_start,
                "new_expected_end": target_step.expected_end,
                "summary": {
                    "step": {
                        "step_id": target_step.step_id,
                        "order_index": target_step.order_index,
                        "title": target_step.title,
                        "status": target_step.status.value,
                        "expected_start": target_step.expected_start,
                        "expected_end": target_step.expected_end,
                        "started_at": target_step.started_at,
                        "ended_at": target_step.ended_at,
                        "updated_at": target_step.updated_at,
                    },
                    "steps": [
                        {
                            "step_id": s.step_id,
                            "order_index": s.order_index,
                            "title": s.title,
                            "expected_start": s.expected_start,
                            "expected_end": s.expected_end,
                            "updated_at": s.updated_at,
                        }
                        for s in ordered_steps
                    ],
                },
            }

        if updated_plan.plan_items:
            target_index: Optional[int] = None
            if step_id_clean:
                for idx, item in enumerate(updated_plan.plan_items):
                    if item.step_id == step_id_clean:
                        target_index = idx
                        break
                if target_index is None:
                    raise ObjectiveTrackingRefused(
                        f"Plan item '{step_id_clean}' was not found on plan '{plan_id}'."
                    )
                if step_order is not None and target_index != step_order:
                    raise ObjectiveTrackingRefused(
                        f"step_id '{step_id_clean}' has order_index {target_index}, not {step_order}."
                    )
            else:
                assert step_order is not None
                if step_order >= len(updated_plan.plan_items):
                    raise ObjectiveTrackingRefused(
                        f"Plan item at order_index {step_order} was not found on plan '{plan_id}' "
                        f"(valid range: 0..{len(updated_plan.plan_items) - 1})."
                    )
                target_index = step_order
            target_item = updated_plan.plan_items[target_index]
            old_start, old_end, new_start, new_end, changed = (
                ObjectiveCoordinator._resolve_step_date_change(
                    target_item,
                    expected_start=expected_start,
                    expected_end=expected_end,
                    parsed_start=parsed_start,
                    parsed_end=parsed_end,
                    expected_ts_clean=expected_ts_clean,
                    objective_id=objective_id,
                    plan_id=plan_id,
                )
            )
            effective_ts = (
                advance_step_timestamp(base_ts, target_item.updated_at)
                if changed
                else target_item.updated_at
            )
            if changed:
                target_item.expected_start = new_start
                target_item.expected_end = new_end
                target_item.updated_at = effective_ts
                updated_plan.updated_at = effective_ts
            return updated_plan, {
                "changed": changed,
                "step_id": target_item.step_id,
                "step_title": target_item.title,
                "old_expected_start": old_start,
                "old_expected_end": old_end,
                "new_expected_start": target_item.expected_start,
                "new_expected_end": target_item.expected_end,
                "summary": ObjectiveCoordinator._step_item_summary(
                    target_item, target_index, updated_plan.plan_items
                ),
            }

        raise ObjectiveTrackingRefused(
            "The Objective's current plan has no steps yet. "
            "Add steps with update_execution_plan_step or activate_plan_execution first."
        )

    def _find_live_task_for_plan_item(
        self,
        plan: PlanRecord,
        *,
        preferred_task_id: Optional[str],
        step_id_clean: str,
        step_order: Optional[int],
    ) -> Optional[tuple[str, ExecutionPlanItem, int, List[ExecutionPlanItem]]]:
        """Locate the live materializing task whose execution_digest holds this non-activated step."""
        candidates: List[str] = []
        for tid in (
            preferred_task_id
            if preferred_task_id and self.operations.get_task_plan_id(preferred_task_id) == plan.plan_id
            else None,
            plan.source_task_id,
            plan.root_task_id,
            *(plan.related_task_ids or ()),
        ):
            if tid and tid not in candidates:
                candidates.append(tid)

        live_materializing: List[tuple[str, List[ExecutionPlanItem]]] = []
        for tid in candidates:
            info = self.operations.get_task_info(tid)
            if info is None:
                continue
            if not self.plan_coordinator._task_materializes_plan_state(tid, info, plan):
                continue
            digest = getattr(info.task, "execution_digest", None)
            items = list(digest.plan_items) if digest is not None else []
            live_materializing.append((tid, items))

        if not live_materializing:
            return None
        if all(not items for _, items in live_materializing):
            if plan.plan_items:
                return None
            raise ObjectiveTrackingRefused(
                "The Objective's current plan has no steps yet. "
                "Add steps with update_execution_plan_step or activate_plan_execution first."
            )

        if step_id_clean:
            for tid, items in live_materializing:
                for idx, item in enumerate(items):
                    if item.step_id == step_id_clean:
                        if step_order is not None and idx != step_order:
                            raise ObjectiveTrackingRefused(
                                f"step_id '{step_id_clean}' has order_index {idx}, not {step_order}."
                            )
                        return tid, item, idx, items
            raise ObjectiveTrackingRefused(
                f"Plan item '{step_id_clean}' was not found on plan '{plan.plan_id}'."
            )

        assert step_order is not None
        for tid, items in live_materializing:
            if items:
                if step_order >= len(items):
                    raise ObjectiveTrackingRefused(
                        f"Plan item at order_index {step_order} was not found on plan '{plan.plan_id}' "
                        f"(valid range: 0..{len(items) - 1})."
                    )
                return tid, items[step_order], step_order, items
        return None

    def set_objective_plan_step_dates(
        self,
        objective_id: str,
        *,
        expected_version: str,
        plan_id: Optional[str] = None,
        step_id: Optional[str] = None,
        step_order: Optional[int] = None,
        expected_start: Optional[str] = None,
        expected_end: Optional[str] = None,
        expected_step_updated_at: Optional[str] = None,
        task_id: Optional[str] = None,
        user_visible: bool = True,
        writer: Optional[ObjectiveWriter] = None,
    ) -> Optional[tuple[ObjectiveRecord, PlanRecord, Dict[str, Any]]]:
        """Update expected dates on a step of an open Objective's plan (C01, C31, F1, F2).

        Non-activated plans keep their steps in the task's own ``execution_digest.plan_items``:
        request and ledger checks run before the write, and the write goes through
        ``upsert_execution_plan_item`` (which saves the task's state and copies it to the plan).
        Activated plans keep their steps in ``PlanRecord.plan_steps`` in the plan store and are
        updated directly inside the Objective lifecycle lock without touching any task.
        """
        if (
            not objective_id
            or not self.operations.objectives_enabled()
            or not self.plan_coordinator.operations.plans_enabled()
            or not self.identity.owner_agent_id
        ):
            return None
        scope = self.operations.durable_manager_scope_id()
        if not scope:
            return None
        step_id_clean, parsed_order, parsed_start, parsed_end, expected_ts_clean = (
            self._parse_step_date_args(
                step_id=step_id,
                step_order=step_order,
                expected_start=expected_start,
                expected_end=expected_end,
                expected_step_updated_at=expected_step_updated_at,
            )
        )
        explicit_plan_id = (plan_id or "").strip()
        pre_obj = self._get_objective_record(objective_id)
        if pre_obj is None:
            return None
        lock_team_id = (
            (writer.team_id if writer is not None and writer.team_id else "")
            or pre_obj.team_id
            or self.identity.team_id
            or ""
        )

        with self.objective_repository.objective_lifecycle_lock(lock_team_id, objective_id):
            stored_obj = self._get_objective_record(objective_id)
            if stored_obj is None:
                return None
            self._assert_objective_writable_for_tracking(stored_obj)
            target_plan_id = explicit_plan_id or (stored_obj.current_plan_id or "")
            if not target_plan_id:
                raise ObjectiveTrackingRefused(f"Objective {objective_id} has no current plan.")
            if (
                explicit_plan_id
                and target_plan_id != stored_obj.current_plan_id
                and target_plan_id not in (stored_obj.plan_ids or ())
            ):
                raise ObjectiveTrackingRefused("No plan could be resolved from the supplied context.")
            stored_plan = self.plan_coordinator.get_plan(target_plan_id)
            if stored_plan is None:
                raise ObjectiveTrackingRefused(f"Plan {target_plan_id} was not found.")
            if stored_plan.status in {PlanStatus.ABANDONED, PlanStatus.CANCELLED}:
                raise ObjectiveTrackingRefused(
                    f"Plan {target_plan_id} is {stored_plan.status.value} and cannot update step dates."
                )

            live_target = (
                None
                if stored_plan.plan_steps or self.operations.upsert_execution_plan_item is None
                else self._find_live_task_for_plan_item(
                    stored_plan,
                    preferred_task_id=task_id,
                    step_id_clean=step_id_clean,
                    step_order=parsed_order,
                )
            )

            if live_target is not None:
                owner_task_id, target_item, target_index, current_items = live_target
                old_start, old_end, new_start, new_end, changed = self._resolve_step_date_change(
                    target_item,
                    expected_start=expected_start,
                    expected_end=expected_end,
                    parsed_start=parsed_start,
                    parsed_end=parsed_end,
                    expected_ts_clean=expected_ts_clean,
                    objective_id=objective_id,
                    plan_id=stored_plan.plan_id,
                )
                if not changed:
                    try:
                        checked_obj = self.objective_repository.check_objective_change(
                            objective_id,
                            owner_agent_id=scope,
                            planned=None,
                            expected_version=expected_version,
                            writer=writer,
                        )
                    except ChangeRefused:
                        raise
                    except Exception as exc:
                        raise self._save_failed(objective_id, exc) from exc
                    if checked_obj is None:
                        return None
                    return (
                        checked_obj,
                        stored_plan,
                        self._step_item_summary(target_item, target_index, current_items),
                    )

                planned, after_version = planned_objective_plan_step_dates_update(
                    stored_obj,
                    plan_id=stored_plan.plan_id,
                    step_id=target_item.step_id,
                    step_title=target_item.title,
                    old_expected_start=old_start,
                    old_expected_end=old_end,
                    new_expected_start=new_start,
                    new_expected_end=new_end,
                )
                try:
                    checked_obj = self.objective_repository.check_objective_change(
                        objective_id,
                        owner_agent_id=scope,
                        planned=planned,
                        expected_version=expected_version,
                        writer=writer,
                    )
                except ChangeRefused:
                    raise
                except Exception as exc:
                    raise self._save_failed(objective_id, exc) from exc
                if checked_obj is None:
                    return None

                try:
                    updated_item = self.operations.upsert_execution_plan_item(
                        owner_task_id,
                        title=target_item.title,
                        rationale=target_item.rationale,
                        step_id=target_item.step_id,
                        status=target_item.status,
                        status_detail=target_item.status_detail,
                        resolution_summary=target_item.resolution_summary,
                        expected_start=expected_start,
                        expected_end=expected_end,
                        agent_name=self.identity.owner_agent_name,
                        agent_id=self.identity.owner_agent_id,
                    )
                except ValueError as exc:
                    raise ObjectiveTrackingRefused(str(exc)) from exc
                except Exception as exc:
                    self._logger.error(
                        "Failed to save non-activated plan step dates via upsert_execution_plan_item. "
                        "event=objective_step_date_save_failed objective_id=%s plan_id=%s task_id=%s step_id=%s error=%s",
                        objective_id,
                        stored_plan.plan_id,
                        owner_task_id,
                        target_item.step_id,
                        exc,
                    )
                    raise ObjectiveSaveFailed(objective_id) from exc
                if updated_item is None:
                    raise ObjectiveSaveFailed(objective_id)

                def _restore_old_dates() -> None:
                    try:
                        restored = self.operations.upsert_execution_plan_item(
                            owner_task_id,
                            title=target_item.title,
                            rationale=target_item.rationale,
                            step_id=target_item.step_id,
                            status=target_item.status,
                            status_detail=target_item.status_detail,
                            resolution_summary=target_item.resolution_summary,
                            expected_start=old_start or "",
                            expected_end=old_end or "",
                            agent_name=self.identity.owner_agent_name,
                            agent_id=self.identity.owner_agent_id,
                        )
                        if restored is None:
                            self._logger.error(
                                "Failed to roll back non-activated plan step dates after recording failure "
                                "(task unavailable). event=objective_step_date_rollback_failed "
                                "objective_id=%s plan_id=%s task_id=%s step_id=%s",
                                objective_id,
                                stored_plan.plan_id,
                                owner_task_id,
                                target_item.step_id,
                            )
                    except Exception as rollback_exc:
                        self._logger.error(
                            "Failed to roll back non-activated plan step dates after recording failure. "
                            "event=objective_step_date_rollback_failed objective_id=%s plan_id=%s "
                            "task_id=%s step_id=%s error=%s",
                            objective_id,
                            stored_plan.plan_id,
                            owner_task_id,
                            target_item.step_id,
                            rollback_exc,
                        )

                def record_item_step_dates(
                    objective: ObjectiveRecord,
                    _plan: Optional[PlanRecord],
                ) -> Optional[tuple[Optional[PlanRecord], Any, str]]:
                    self._assert_objective_writable_for_tracking(objective)
                    self._append_step_dates_event(
                        objective,
                        plan_id=stored_plan.plan_id,
                        step_id=updated_item.step_id,
                        step_title=updated_item.title,
                        old_expected_start=old_start,
                        old_expected_end=old_end,
                        new_expected_start=updated_item.expected_start,
                        new_expected_end=updated_item.expected_end,
                        task_id=task_id,
                        user_visible=user_visible,
                    )
                    self._stamp(objective)
                    return None, planned, after_version

                try:
                    recorded = self.objective_repository.change_objective_plan(
                        objective_id,
                        owner_agent_id=scope,
                        plan_id=stored_plan.plan_id,
                        change=record_item_step_dates,
                        expected_version=expected_version,
                        writer=writer,
                    )
                except (ChangeRefused, ObjectiveTrackingRefused):
                    _restore_old_dates()
                    raise
                except Exception as exc:
                    _restore_old_dates()
                    raise self._save_failed(objective_id, exc) from exc
                if recorded is None:
                    _restore_old_dates()
                    return None
                objective, updated_plan = recorded
                self._remember_links(objective)
                owner_info = self.operations.get_task_info(owner_task_id)
                updated_items = (
                    list(owner_info.task.execution_digest.plan_items)
                    if owner_info is not None and owner_info.task.execution_digest is not None
                    else list(updated_plan.plan_items)
                )
                step_summary = self._step_item_summary(updated_item, target_index, updated_items)
                info_changed = True
                event_step_id = updated_item.step_id
                event_start = updated_item.expected_start
                event_end = updated_item.expected_end
            else:
                outcome_box: dict[str, Any] = {"info": None}

                def apply_step_dates(
                    objective: ObjectiveRecord,
                    plan: Optional[PlanRecord],
                ) -> Optional[tuple[Optional[PlanRecord], Any, str]]:
                    self._assert_objective_writable_for_tracking(objective)
                    resolved_plan_id = explicit_plan_id or (objective.current_plan_id or "")
                    if not resolved_plan_id:
                        raise ObjectiveTrackingRefused(f"Objective {objective_id} has no current plan.")
                    if (
                        explicit_plan_id
                        and resolved_plan_id != objective.current_plan_id
                        and resolved_plan_id not in (objective.plan_ids or ())
                    ):
                        raise ObjectiveTrackingRefused(
                            "No plan could be resolved from the supplied context."
                        )
                    if plan is None:
                        raise ObjectiveTrackingRefused(f"Plan {resolved_plan_id} was not found.")
                    if plan.status in {PlanStatus.ABANDONED, PlanStatus.CANCELLED}:
                        raise ObjectiveTrackingRefused(
                            f"Plan {resolved_plan_id} is {plan.status.value} and cannot update step dates."
                        )
                    updated_plan_copy, info = self._apply_plan_store_step_dates(
                        plan,
                        step_id_clean=step_id_clean,
                        step_order=parsed_order,
                        expected_start=expected_start,
                        expected_end=expected_end,
                        parsed_start=parsed_start,
                        parsed_end=parsed_end,
                        expected_ts_clean=expected_ts_clean,
                        objective_id=objective_id,
                    )
                    outcome_box["info"] = info
                    if not info["changed"]:
                        return None
                    planned, after_version = planned_objective_plan_step_dates_update(
                        objective,
                        plan_id=updated_plan_copy.plan_id,
                        step_id=info["step_id"],
                        step_title=info["step_title"],
                        old_expected_start=info["old_expected_start"],
                        old_expected_end=info["old_expected_end"],
                        new_expected_start=info["new_expected_start"],
                        new_expected_end=info["new_expected_end"],
                    )
                    self._append_step_dates_event(
                        objective,
                        plan_id=updated_plan_copy.plan_id,
                        step_id=info["step_id"],
                        step_title=info["step_title"],
                        old_expected_start=info["old_expected_start"],
                        old_expected_end=info["old_expected_end"],
                        new_expected_start=info["new_expected_start"],
                        new_expected_end=info["new_expected_end"],
                        task_id=task_id,
                        user_visible=user_visible,
                    )
                    self._stamp(objective)
                    return updated_plan_copy, planned, after_version

                try:
                    result = self.objective_repository.change_objective_plan(
                        objective_id,
                        owner_agent_id=scope,
                        plan_id=explicit_plan_id or None,
                        change=apply_step_dates,
                        expected_version=expected_version,
                        writer=writer,
                    )
                except (ChangeRefused, ObjectiveTrackingRefused):
                    raise
                except Exception as exc:
                    raise self._save_failed(objective_id, exc) from exc

                if result is None or outcome_box["info"] is None:
                    return None
                objective, updated_plan = result
                info = outcome_box["info"]
                self._remember_links(objective)
                step_summary = info["summary"]
                info_changed = bool(info["changed"])
                event_step_id = info["step_id"]
                event_start = info["new_expected_start"]
                event_end = info["new_expected_end"]

        if info_changed:
            self._emit_tracking_updated(
                objective,
                summary=f"Objective plan step dates updated: {objective.title}",
                task_id=task_id,
                user_visible=user_visible,
                details={
                    "tracking_action": "set_step_dates",
                    "plan_id": updated_plan.plan_id,
                    "step_id": event_step_id,
                    "expected_start": event_start,
                    "expected_end": event_end,
                },
            )
        return objective, updated_plan, step_summary

    def render_objective_markdown(self, objective_id: str, *, max_events: int = 8) -> str:
        objective = self.get_objective(objective_id)
        if objective is None:
            return ""
        lines = [
            "## Objective",
            f"- **ID:** {objective.objective_id}",
            f"- **Title:** {objective.title}",
            f"- **Status:** {objective.status.value}",
            f"- **Horizon:** {objective.horizon.value}",
            f"- **Priority:** {objective.priority.value}",
            f"- **Desired Outcome:** {objective.desired_outcome}",
            f"- **Why:** {objective.why}",
            f"- **Current Focus:** {objective.current_focus or 'N/A'}",
            f"- **Progress:** {objective.progress_summary or 'N/A'}",
            f"- **Current Plan:** {objective.current_plan_id or 'N/A'}",
        ]
        if objective.target_date:
            lines.append(f"- **Target Date:** {objective.target_date}")
        if objective.needs:
            lines.append("\n### Needs")
            for need in objective.needs:
                due = f" (by {need.needed_by})" if need.needed_by else ""
                lines.append(
                    f"- [{need.state.value}] `{need.need_id}` from `{need.from_objective_id}`: {need.what}{due}"
                )
        if objective.measurements:
            lines.append("\n### Measurements")
            for m in objective.measurements:
                unit_suffix = f" {m.unit}" if m.unit else ""
                target_part = (
                    f", target {format_decimal_string(m.target)}{unit_suffix}"
                    if m.target is not None
                    else ""
                )
                latest_part = ""
                if m.points:
                    latest = m.points[-1]
                    latest_part = (
                        f", latest {latest.date}: {format_decimal_string(latest.value)}{unit_suffix} "
                        f"({len(m.points)} pts)"
                    )
                lines.append(
                    f"- `{m.measurement_id}` {m.name} ({m.better_direction.value} is better{target_part}{latest_part})"
                )
        if objective.proposals:
            lines.append("\n### Proposals")
            for prop in objective.proposals:
                opt_labels = ", ".join(opt.label for opt in prop.options)
                extra = ""
                if prop.chosen_option_id:
                    extra = f" | chosen: {prop.chosen_option_id}"
                elif prop.recommended_option_id:
                    extra = f" | recommended: {prop.recommended_option_id}"
                lines.append(
                    f"- [{prop.state.value}] `{prop.proposal_id}` {prop.question} (options: {opt_labels}{extra})"
                )
        lines.append("\n### Success Criteria")
        if objective.success_criteria:
            for criterion in objective.success_criteria:
                lines.append(f"- [{criterion.status.value}] {criterion.description}")
                if criterion.evidence_summary:
                    lines.append(f"  Evidence: {criterion.evidence_summary}")
        else:
            lines.append("- None recorded.")
        lines.append("\n### Related Work")
        lines.append(f"- Plans: {', '.join(objective.plan_ids) if objective.plan_ids else 'None'}")
        lines.append(f"- Tasks: {', '.join(objective.related_task_ids) if objective.related_task_ids else 'None'}")
        if objective.schedule_links:
            lines.append(f"- Schedules: {', '.join(link.schedule_id for link in objective.schedule_links)}")
        if objective.heartbeat_links:
            lines.append(f"- Heartbeats: {', '.join(link.heartbeat_item_id for link in objective.heartbeat_links)}")
        lines.append("\n### Recent Objective Events")
        for event in objective.event_log[-max(1, int(max_events or 8)):]:
            lines.append(f"- [{event.created_at}] {event.event_type.value}: {event.summary}")
        if not objective.event_log:
            lines.append("- None recorded.")
        return "\n".join(lines)

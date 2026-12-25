"""Plan and recovery workflow coordination for TaskManager."""

from __future__ import annotations

from storage.task_manager_ports import PlanCoordinatorOperations
from storage.task_runtime_state import RuntimeOwnerIdentity
from storage.task_runtime_state import ObjectiveRuntimeState
from storage.task_runtime_state import PlanRuntimeState
from storage.task_runtime_state import TaskRuntimeState
import logging
from custom_agents.objective_work_sessions import ObjectiveWorkSessionCoordinator
from storage.objective_repository import ObjectiveLifecycleLockTimeout
from storage.plan_repository import PlanRepository

from collections import deque
from collections.abc import Collection, Iterator
import contextlib
from datetime import datetime, timedelta, timezone
import threading
from typing import Any, Dict, List, Optional

from custom_agents.task_state_transitions import entry_written_by_this_task
from custom_messages.contracts.runtime_snapshot_v3 import PlanStepTaskLink, RecoveryTaskLink
from storage.change_ledger import ChangeRefused
from storage.task_records import TaskInfo
from custom_messages.contracts.common_v1 import validate_calendar_date, validate_date_range
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import ExecutionDigest, ExecutionPlanItem, Task, TaskAnswer
from custom_messages.enums import ChangeRefusal, ExecutionPlanItemStatus, ExecutionUnknownStatus, MessageMetaType, ObjectiveEventType, PlanActionStatus, PlanActionType, PlanStatus, PlanStepFailurePolicy, ProgressState, RequesterType, TaskActivityStage, TaskActivityType, TaskHistoryImportance, TaskHistorySource, TaskHistoryType
from custom_messages.records.objectives import ObjectiveRecord
from custom_messages.records.plans import PlanActionRecord, PlanRecord, PlanStepRecord
from id_generation import new_id


# Step-date ownership invariant:
# The durable PlanRecord in PlanRepository (the plan store) owns every step's
# expected_start, expected_end, started_at, and ended_at (for both plan_items
# and plan_steps). Task.execution_digest.plan_items (and its persisted runtime
# snapshot) is a read-side copy derived from the plan store.
# Only callers holding PlanCoordinator.plan_step_lock(...) may edit step dates
# or timing, and every edit reads existing dates from the plan store inside that
# lock before writing the updated plan to the store and refreshing the task
# digest copy from it. Non-date digest syncs never write stale digest dates back
# over the plan store.


def resolve_execution_plan_item_dates_and_timing(
    existing: Any,
    *,
    status: ExecutionPlanItemStatus,
    expected_start: Optional[str],
    expected_end: Optional[str],
    now_ts: str,
) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str], str]:
    """Validate expected dates and compute actual ``started_at``/``ended_at``/``updated_at`` for an ExecutionPlanItem."""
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
    new_start = (
        (existing.expected_start if existing is not None else None)
        if expected_start is None
        else parsed_start
    )
    new_end = (
        (existing.expected_end if existing is not None else None)
        if expected_end is None
        else parsed_end
    )
    validate_date_range(new_start, new_end)
    terminal_statuses = {
        ExecutionPlanItemStatus.COMPLETED,
        ExecutionPlanItemStatus.DROPPED,
    }
    if existing is None:
        started_at = now_ts if status == ExecutionPlanItemStatus.IN_PROGRESS else None
        ended_at = now_ts if status in terminal_statuses else None
        updated_at = now_ts
    else:
        prev_status = existing.status
        started_at = existing.started_at
        if (
            status == ExecutionPlanItemStatus.IN_PROGRESS
            and prev_status != ExecutionPlanItemStatus.IN_PROGRESS
            and started_at is None
        ):
            started_at = now_ts
        if status in terminal_statuses:
            ended_at = (
                existing.ended_at
                if prev_status in terminal_statuses
                else (existing.ended_at or now_ts)
            )
        else:
            ended_at = None
        updated_at = advance_step_timestamp(now_ts, existing.updated_at)
    return new_start, new_end, started_at, ended_at, updated_at


def plan_execution_active(
    plan: Optional[PlanRecord],
    root_task_id: str,
    *,
    active_task_ids: Optional[Collection[str]] = None,
) -> bool:
    """Whether ``root_task_id`` is running ``plan``'s steps now.

    It must be the plan's active execution with a step still planned or in
    progress. When ``active_task_ids`` is given, an ``IN_PROGRESS`` step whose
    ``current_step_task_id`` is no longer active is treated as stalled rather
    than active (e.g. after a forced archive whose plan clear could not save).
    The plan coordinator and the stuck-task check
    (``custom_agents.task_wait_reasons``) share this rule.
    """
    if plan is None or not plan.plan_steps or plan.active_execution_task_id != root_task_id:
        return False
    if active_task_ids is not None and any(
        step.status == ExecutionPlanItemStatus.IN_PROGRESS
        and step.current_step_task_id
        and step.current_step_task_id not in active_task_ids
        for step in plan.plan_steps
    ):
        return False
    return any(
        step.status in {ExecutionPlanItemStatus.PLANNED, ExecutionPlanItemStatus.IN_PROGRESS}
        for step in plan.plan_steps
    )


def _parse_utc_timestamp(ts: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp string into a UTC-aware datetime, or None when absent/invalid."""
    raw = str(ts or "").strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _is_step_timestamp_newer(candidate: Optional[str], baseline: Optional[str]) -> bool:
    """Return True when ``candidate`` is strictly newer than ``baseline``."""
    cand_dt = _parse_utc_timestamp(candidate)
    if cand_dt is None:
        return False
    base_dt = _parse_utc_timestamp(baseline)
    if base_dt is None:
        return True
    return cand_dt > base_dt


def advance_step_timestamp(now_ts: str, previous_ts: Optional[str]) -> str:
    """Ensure a modified step's ``updated_at`` strictly moves forward even within the same microsecond."""
    prev_dt = _parse_utc_timestamp(previous_ts)
    now_dt = _parse_utc_timestamp(now_ts)
    if prev_dt is None or now_dt is None:
        return now_ts
    if now_dt <= prev_dt:
        return (prev_dt + timedelta(microseconds=1)).isoformat()
    return now_ts


_advance_step_timestamp = advance_step_timestamp


def apply_plan_step_dates(
    plan: PlanRecord,
    *,
    step_id: Optional[str] = None,
    step_order: Optional[int] = None,
    expected_start: Optional[str] = None,
    expected_end: Optional[str] = None,
    expected_step_updated_at: Optional[str] = None,
    now_ts: Optional[str] = None,
    objective_id: Optional[str] = None,
) -> tuple[PlanRecord, Dict[str, Any]]:
    """Validate and apply step dates onto a deep copy of ``plan`` without touching live digests (F1, F2)."""
    step_id_clean = str(step_id).strip() if step_id is not None else ""
    if step_order is not None:
        if isinstance(step_order, bool) or not isinstance(step_order, int) or step_order < 0:
            raise ValueError("step_order must be a non-negative integer.")
    if not step_id_clean and step_order is None:
        raise ValueError("Provide step_id or step_order to identify which step to update.")
    if expected_start is None and expected_end is None:
        raise ValueError(
            "Provide expected_start, expected_end, or both (pass an empty string to clear a date)."
        )
    expected_ts_clean: Optional[str] = None
    if expected_step_updated_at is not None:
        if not isinstance(expected_step_updated_at, str):
            raise ValueError("expected_step_updated_at must be a string timestamp.")
        stripped_ts = expected_step_updated_at.strip()
        if stripped_ts:
            expected_ts_clean = stripped_ts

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
    updated_plan = plan.model_copy(deep=True)
    base_ts = now_ts or datetime.now(timezone.utc).isoformat()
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
                raise ValueError(f"Plan step '{step_id_clean}' was not found on plan '{plan_id}'.")
            if step_order is not None and target_step.order_index != step_order:
                raise ValueError(
                    f"step_id '{step_id_clean}' has order_index {target_step.order_index}, not {step_order}."
                )
        else:
            target_step = next(
                (step for step in ordered_steps if step.order_index == step_order),
                None,
            )
            if target_step is None:
                raise ValueError(
                    f"Plan step at order_index {step_order} was not found on plan '{plan_id}' "
                    f"(valid range: 0..{len(ordered_steps) - 1})."
                )
        old_start = target_step.expected_start
        old_end = target_step.expected_end
        new_start = old_start if expected_start is None else parsed_start
        new_end = old_end if expected_end is None else parsed_end
        validate_date_range(new_start, new_end)
        changed = new_start != old_start or new_end != old_end
        if (
            changed
            and expected_ts_clean is not None
            and str(target_step.updated_at or "").strip() != expected_ts_clean
        ):
            raise ChangeRefused(
                ChangeRefusal.CHANGED_SINCE_READ,
                f"Plan step '{target_step.step_id}' changed since you read it, so nothing was changed. "
                "Read it again, check that your change still fits, and pass its new step timestamp.",
                {
                    "objective_id": objective_id or updated_plan.objective_id or "",
                    "plan_id": plan_id,
                    "step_id": target_step.step_id,
                },
            )
        effective_ts = (
            _advance_step_timestamp(base_ts, target_step.updated_at) if changed else target_step.updated_at
        )
        if changed:
            target_step.expected_start = new_start
            target_step.expected_end = new_end
            target_step.updated_at = effective_ts
            updated_plan.updated_at = effective_ts
        return updated_plan, {
            "changed": changed,
            "is_plan_item": False,
            "step_id": target_step.step_id,
            "step_title": target_step.title,
            "old_expected_start": old_start,
            "old_expected_end": old_end,
            "new_expected_start": target_step.expected_start,
            "new_expected_end": target_step.expected_end,
            "updated_at": effective_ts,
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
        }

    if updated_plan.plan_items:
        target_index: Optional[int] = None
        if step_id_clean:
            for idx, item in enumerate(updated_plan.plan_items):
                if item.step_id == step_id_clean:
                    target_index = idx
                    break
            if target_index is None:
                raise ValueError(f"Plan item '{step_id_clean}' was not found on plan '{plan_id}'.")
            if step_order is not None and target_index != step_order:
                raise ValueError(
                    f"step_id '{step_id_clean}' has order_index {target_index}, not {step_order}."
                )
        else:
            assert step_order is not None
            if step_order >= len(updated_plan.plan_items):
                raise ValueError(
                    f"Plan item at order_index {step_order} was not found on plan '{plan_id}' "
                    f"(valid range: 0..{len(updated_plan.plan_items) - 1})."
                )
            target_index = step_order
        target_item = updated_plan.plan_items[target_index]
        old_start = target_item.expected_start
        old_end = target_item.expected_end
        new_start = old_start if expected_start is None else parsed_start
        new_end = old_end if expected_end is None else parsed_end
        validate_date_range(new_start, new_end)
        changed = new_start != old_start or new_end != old_end
        if (
            changed
            and expected_ts_clean is not None
            and str(target_item.updated_at or "").strip() != expected_ts_clean
        ):
            raise ChangeRefused(
                ChangeRefusal.CHANGED_SINCE_READ,
                f"Plan step '{target_item.step_id}' changed since you read it, so nothing was changed. "
                "Read it again, check that your change still fits, and pass its new step timestamp.",
                {
                    "objective_id": objective_id or updated_plan.objective_id or "",
                    "plan_id": plan_id,
                    "step_id": target_item.step_id,
                },
            )
        effective_ts = (
            _advance_step_timestamp(base_ts, target_item.updated_at) if changed else target_item.updated_at
        )
        if changed:
            target_item.expected_start = new_start
            target_item.expected_end = new_end
            target_item.updated_at = effective_ts
            updated_plan.updated_at = effective_ts
        return updated_plan, {
            "changed": changed,
            "is_plan_item": True,
            "step_id": target_item.step_id,
            "step_title": target_item.title,
            "old_expected_start": old_start,
            "old_expected_end": old_end,
            "new_expected_start": target_item.expected_start,
            "new_expected_end": target_item.expected_end,
            "updated_at": effective_ts,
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
                for idx, item in enumerate(updated_plan.plan_items)
            ],
        }

    raise ValueError(
        "The Objective's current plan has no steps yet. "
        "Add steps with update_execution_plan_step or activate_plan_execution first."
    )


class PlanCoordinator:
    """Coordinate execution plans, plan-step tasks, and isolated recovery workflows."""

    def __init__(
        self,
        *,
        operations: PlanCoordinatorOperations,
        identity: RuntimeOwnerIdentity,
        objective_state: ObjectiveRuntimeState,
        plan_state: PlanRuntimeState,
        task_state: TaskRuntimeState,
        logger: logging.Logger,
        objective_work_coordinator: ObjectiveWorkSessionCoordinator,
        plan_repository: PlanRepository,
    ) -> None:
        self.operations = operations
        self.identity = identity
        self.objective_state = objective_state
        self.plan_state = plan_state
        self.task_state = task_state
        self._logger = logger
        self.objective_work_coordinator = objective_work_coordinator
        self.plan_repository = plan_repository
        self._plan_step_lock = threading.RLock()

    def _resolve_lock_objective_id(
        self,
        *,
        task_id: Optional[str] = None,
        plan_id: Optional[str] = None,
        objective_id: Optional[str] = None,
    ) -> Optional[str]:
        if objective_id:
            return objective_id
        resolved_plan_id = plan_id
        if not resolved_plan_id and task_id:
            resolved_plan_id = self.plan_state.task_to_plan_id.get(task_id)
        if resolved_plan_id:
            mapped = self.objective_state.plan_to_objective_id.get(resolved_plan_id)
            if mapped:
                return mapped
            obj = self.operations.get_objective_for_plan_id(resolved_plan_id)
            if obj is not None:
                return obj.objective_id
        if task_id:
            tid_obj = self.operations.get_task_objective_id(task_id)
            if tid_obj:
                return tid_obj
        return None

    @contextlib.contextmanager
    def plan_step_lock(
        self,
        *,
        task_id: Optional[str] = None,
        plan_id: Optional[str] = None,
        objective_id: Optional[str] = None,
        team_id: Optional[str] = None,
    ) -> Iterator[None]:
        """Serialize every step-date and step-lifecycle write in fixed lock order.

        Order: cross-process ``objective_lifecycle_lock`` (when Objective-backed)
        first, then in-process ``self._plan_step_lock`` (both are thread-reentrant).
        """
        resolved_obj_id = self._resolve_lock_objective_id(
            task_id=task_id, plan_id=plan_id, objective_id=objective_id
        )
        lock_team_id = (team_id or "").strip() or (self.identity.team_id or "").strip()
        repo = getattr(self.objective_work_coordinator, "objective_repository", None)
        lock_fn = getattr(repo, "objective_lifecycle_lock", None)
        outer_cm = (
            lock_fn(lock_team_id, resolved_obj_id)
            if resolved_obj_id and lock_team_id and callable(lock_fn)
            else contextlib.nullcontext()
        )
        with outer_cm:
            with self._plan_step_lock:
                yield


    def _ensure_task_plan_link(
        self,
        task_info: TaskInfo,
        parent_task_info: Optional[TaskInfo] = None,
        *,
        create: bool = False,
    ) -> Optional[str]:
        if not self.operations.plans_enabled():
            return None

        task_id = task_info.task.task_id
        existing_plan_id = self.plan_state.task_to_plan_id.get(task_id)
        if existing_plan_id:
            return existing_plan_id

        if parent_task_info:
            parent_plan_id = self._ensure_task_plan_link(parent_task_info, create=False)
            if parent_plan_id:
                self.plan_state.task_to_plan_id[task_id] = parent_plan_id
                return parent_plan_id

        parent_task_id = task_info.task.parent_task_id
        if parent_task_id and parent_task_id in self.task_state.tasks:
            parent_plan_id = self._ensure_task_plan_link(self.task_state.tasks[parent_task_id], create=False)
            if parent_plan_id:
                self.plan_state.task_to_plan_id[task_id] = parent_plan_id
                return parent_plan_id

        if not create:
            return None

        plan_id = self.operations.new_plan_id()
        self.plan_state.task_to_plan_id[task_id] = plan_id
        return plan_id

    @staticmethod
    def _plan_status_for_progress_state(state: Optional[ProgressState]) -> Optional[PlanStatus]:
        if state == ProgressState.COMPLETED:
            return PlanStatus.COMPLETED
        if state == ProgressState.FAILED:
            return PlanStatus.FAILED
        if state == ProgressState.CANCELLED:
            return PlanStatus.CANCELLED
        if state == ProgressState.ABANDONED:
            return PlanStatus.ABANDONED
        return None

    def _related_task_ids_for_plan(self, plan_id: str, existing: Optional[PlanRecord] = None) -> List[str]:
        related: List[str] = list(dict.fromkeys(existing.related_task_ids if existing else []))
        for task_id, task_plan_id in self.plan_state.task_to_plan_id.items():
            if task_plan_id == plan_id and task_id in self.task_state.tasks and task_id not in related:
                related.append(task_id)
        for link in self.plan_state.recovery_links.values():
            if link.original_plan_id != plan_id:
                continue
            for task_id in (link.original_task_id, link.recovery_task_id):
                if task_id and task_id not in related:
                    related.append(task_id)
        for link in self.plan_state.plan_step_task_links.values():
            if link.plan_id != plan_id:
                continue
            for task_id in (link.root_task_id, link.step_task_id):
                if task_id and task_id in self.task_state.tasks and task_id not in related:
                    related.append(task_id)
        return related

    @staticmethod
    def _apply_plan_digest_to_task(task: Task, plan: PlanRecord) -> None:
        """Hydrate one replaceable execution Task from Objective-owned Plan state."""
        task.task_plan = plan.plan_summary
        task.execution_digest = ExecutionDigest(
            goal_summary=plan.goal_summary,
            plan_summary=plan.plan_summary,
            current_focus=plan.current_focus,
            plan_items=[item.model_copy(deep=True) for item in plan.plan_items],
            unknowns=[item.model_copy(deep=True) for item in plan.unknowns],
            last_updated_at=plan.updated_at,
        )

    def link_task_to_plan(self, task_id: str, plan_id: str, *, hydrate: bool = True) -> Optional[PlanRecord]:
        """Link a manager-local Task to a durable Plan without transferring lifecycle ownership."""
        if not self.operations.plans_enabled():
            return None
        task_info = self.operations.get_task_info(task_id)
        plan = self.get_plan(plan_id)
        if task_info is None or plan is None:
            return None
        self.plan_state.task_to_plan_id[task_id] = plan.plan_id
        if task_id not in plan.related_task_ids:
            plan.related_task_ids.append(task_id)
        if hydrate:
            self._apply_plan_digest_to_task(task_info.task, plan)
        plan.updated_at = datetime.now(timezone.utc).isoformat()
        if not self._save_plan(plan):
            self.plan_state.task_to_plan_id.pop(task_id, None)
            return None
        return plan

    def _task_materializes_plan_state(
        self,
        task_id: str,
        task_info: TaskInfo,
        existing: Optional[PlanRecord],
    ) -> bool:
        if existing is None or task_id == existing.root_task_id:
            return True
        if self.is_plan_step_task(task_id) or self.is_isolated_recovery_task(task_id):
            return False
        return task_info.task.parent_task_id is None and bool(existing.objective_id)

    def _status_for_plan_sync(
        self,
        task_id: str,
        task_info: TaskInfo,
        plan: PlanRecord,
        *,
        objective_owned: bool,
    ) -> PlanStatus:
        if objective_owned:
            return plan.status
        root_info = self.operations.get_task_info(plan.root_task_id) if plan.root_task_id else None
        root_state = root_info.state if root_info is not None else None
        if root_state is None and plan.root_task_id == task_id:
            root_state = task_info.state
        return self._plan_status_for_progress_state(root_state) or plan.status

    def _build_plan_for_task_sync(
        self,
        *,
        plan_id: str,
        task_id: str,
        task_info: TaskInfo,
        existing: Optional[PlanRecord],
        objective: Any,
        now_ts: str,
        healed_step_ids: Optional[List[str]] = None,
    ) -> PlanRecord:
        plan = existing.model_copy(deep=True) if existing is not None else PlanRecord(
            plan_id=plan_id,
            root_task_id=self.operations.get_top_level_task_id(task_id),
            root_conversation_id=getattr(task_info.meta, "conversation_id", None),
            created_at=now_ts,
            updated_at=now_ts,
        )
        plan.owner_agent_id = self.operations.durable_manager_scope_id()
        plan.owner_agent_name = self.identity.owner_agent_name
        plan.team_id = self.identity.team_id
        plan.owner_named_agent_type = self.identity.owner_named_agent_type
        if not plan.root_task_id:
            plan.root_task_id = self.operations.get_top_level_task_id(task_id)
        if not plan.root_conversation_id:
            plan.root_conversation_id = getattr(task_info.meta, "conversation_id", None)
        plan.source_task_id = task_id
        plan.related_task_ids = self._related_task_ids_for_plan(plan_id, existing)

        if objective is not None:
            plan.objective_id = objective.objective_id
            plan.objective_title = objective.title
        plan.status = self._status_for_plan_sync(
            task_id,
            task_info,
            plan,
            objective_owned=objective is not None or bool(plan.objective_id),
        )
        if self._task_materializes_plan_state(task_id, task_info, existing):
            digest = self.operations.ensure_execution_digest(task_info.task)
            # Plan-store ownership rule: for any step already recorded in the
            # plan store, the plan store owns expected_start, expected_end,
            # started_at, and ended_at. Stale task digests are healed from the
            # plan store and never write old dates back.
            if existing is not None and existing.plan_items:
                existing_by_step = {
                    item.step_id: item for item in existing.plan_items if item.step_id
                }
                for d_item in digest.plan_items:
                    saved_item = existing_by_step.get(d_item.step_id)
                    if saved_item is None:
                        continue
                    dates_differ = (
                        d_item.expected_start != saved_item.expected_start
                        or d_item.expected_end != saved_item.expected_end
                    )
                    started_missing = saved_item.started_at is not None and d_item.started_at is None
                    ended_missing = (
                        saved_item.ended_at is not None
                        and d_item.ended_at is None
                        and d_item.status in {ExecutionPlanItemStatus.COMPLETED, ExecutionPlanItemStatus.DROPPED}
                    )
                    if dates_differ or started_missing or ended_missing:
                        d_item.expected_start = saved_item.expected_start
                        d_item.expected_end = saved_item.expected_end
                        if started_missing:
                            d_item.started_at = saved_item.started_at
                        if ended_missing:
                            d_item.ended_at = saved_item.ended_at
                        if _is_step_timestamp_newer(saved_item.updated_at, d_item.updated_at):
                            d_item.updated_at = saved_item.updated_at
                        if _is_step_timestamp_newer(saved_item.updated_at, digest.last_updated_at):
                            digest.last_updated_at = saved_item.updated_at
                        if healed_step_ids is not None:
                            healed_step_ids.append(d_item.step_id)
            plan.goal_summary = digest.goal_summary
            plan.plan_summary = digest.plan_summary
            plan.current_focus = digest.current_focus
            plan.plan_items = list(digest.plan_items)
            plan.unknowns = list(digest.unknowns)
            plan.updated_at = digest.last_updated_at or plan.updated_at or now_ts
        return plan

    def _follow_plan_on_objective(
        self,
        *,
        objective: ObjectiveRecord,
        plan_id: str,
        plan: PlanRecord,
        task_id: str,
    ) -> None:
        related_task_ids = self._related_task_ids_for_plan(plan_id, plan)

        def follow_plan(stored: ObjectiveRecord) -> bool:
            changed = False
            if plan_id not in stored.plan_ids:
                stored.plan_ids.append(plan_id)
                changed = True
                self.operations.append_objective_event(
                    stored,
                    ObjectiveEventType.PLAN_LINKED,
                    f"Linked plan {plan_id} to objective.",
                    task_id=task_id,
                    plan_id=plan_id,
                    user_visible=False,
                )
            if stored.current_plan_id != plan_id:
                stored.current_plan_id = plan_id
                changed = True
            for related_task_id in related_task_ids:
                if related_task_id not in stored.related_task_ids:
                    stored.related_task_ids.append(related_task_id)
                    changed = True
            return changed

        # The save records the task and plan lookups for the related tasks.
        self.operations.change_objective(
            objective.objective_id, follow_plan, step="plan_followed_task"
        )

    def upsert_plan_item(
        self,
        task_id: str,
        *,
        title: str,
        rationale: str,
        step_id: Optional[str] = None,
        status: ExecutionPlanItemStatus = ExecutionPlanItemStatus.PLANNED,
        status_detail: Optional[str] = None,
        resolution_summary: Optional[str] = None,
        expected_start: Optional[str] = None,
        expected_end: Optional[str] = None,
        agent_name: Optional[str] = None,
        agent_id: Optional[str] = None,
        source: TaskHistorySource = TaskHistorySource.AGENT,
    ) -> Optional[ExecutionPlanItem]:
        """Edit or create a plan item under ``plan_step_lock``, reading and writing the plan store first."""
        if not rationale or not rationale.strip():
            raise ValueError("Execution plan items require a rationale.")

        task_info = self.operations.get_task_info(task_id)
        if not task_info:
            self._logger.warning(
                "Cannot update execution plan item for unknown task %s.", task_id
            )
            return None

        now_ts = datetime.now(timezone.utc).isoformat()
        task = task_info.task
        digest = self.operations.ensure_execution_digest(task)
        clean_rationale = rationale.strip()
        resolved_step_id = step_id or ("plan_step_" + title.lower().replace(" ", "_")[:24])

        # C54: Only tasks that materialize shared plan state use the plan-store
        # path and acquire plan_step_lock. Plan-step tasks, recovery tasks, and
        # subtasks keep their own task-local plan_items without mutating the
        # shared plan or waiting on the Objective lifecycle lock.
        use_plan_store_path = self.operations.plans_enabled()
        if use_plan_store_path:
            pre_plan_id = self._ensure_task_plan_link(task_info, create=False)
            pre_plan = self.get_plan(pre_plan_id) if pre_plan_id else None
            if pre_plan is not None and not self._task_materializes_plan_state(
                task_id, task_info, pre_plan
            ):
                use_plan_store_path = False

        if use_plan_store_path:
            with self.plan_step_lock(task_id=task_id):
                plan_id = self._ensure_task_plan_link(task_info, create=True)
                existing_plan = self.get_plan(plan_id) if plan_id else None
                if self._task_materializes_plan_state(task_id, task_info, existing_plan):
                    # Authoritative existing step comes from the plan store first so
                    # omitting dates can never read stale dates from a task digest
                    # (including when step_id is omitted and derived from title).
                    existing_item: Optional[ExecutionPlanItem] = None
                    if existing_plan is not None:
                        existing_item = next(
                            (it for it in existing_plan.plan_items if it.step_id == resolved_step_id),
                            None,
                        )
                    if existing_item is None:
                        existing_item = next(
                            (it for it in digest.plan_items if it.step_id == resolved_step_id),
                            None,
                        )
                    previous: Dict[str, Any] = (
                        existing_item.model_dump(mode="json") if existing_item is not None else {}
                    )
                    new_expected_start, new_expected_end, started_at, ended_at, now_ts = (
                        resolve_execution_plan_item_dates_and_timing(
                            existing_item,
                            status=status,
                            expected_start=expected_start,
                            expected_end=expected_end,
                            now_ts=now_ts,
                        )
                    )
                    if existing_item is None:
                        item = ExecutionPlanItem(
                            step_id=resolved_step_id,
                            title=title,
                            rationale=clean_rationale,
                            status=status,
                            status_detail=status_detail or None,
                            resolution_summary=resolution_summary or None,
                            expected_start=new_expected_start,
                            expected_end=new_expected_end,
                            started_at=started_at,
                            ended_at=ended_at,
                            created_at=now_ts,
                            updated_at=now_ts,
                        )
                    else:
                        item = existing_item.model_copy(deep=True)
                        item.title = title
                        item.rationale = clean_rationale
                        item.status = status
                        item.status_detail = status_detail or None
                        item.resolution_summary = resolution_summary or None
                        item.expected_start, item.expected_end = new_expected_start, new_expected_end
                        item.started_at, item.ended_at, item.updated_at = started_at, ended_at, now_ts

                    assert plan_id is not None
                    objective = self.operations.get_objective_for_plan_id(plan_id)
                    if objective is None:
                        objective = self.operations.get_task_objective_record(task_id)
                    if objective is not None:
                        self.objective_state.plan_to_objective_id[plan_id] = objective.objective_id

                    plan = (
                        existing_plan.model_copy(deep=True)
                        if existing_plan is not None
                        else PlanRecord(
                            plan_id=plan_id,
                            root_task_id=self.operations.get_top_level_task_id(task_id),
                            root_conversation_id=getattr(task_info.meta, "conversation_id", None),
                            created_at=now_ts,
                            updated_at=now_ts,
                        )
                    )
                    plan.owner_agent_id = self.operations.durable_manager_scope_id()
                    plan.owner_agent_name = self.identity.owner_agent_name
                    plan.team_id = self.identity.team_id
                    plan.owner_named_agent_type = self.identity.owner_named_agent_type
                    if not plan.root_task_id:
                        plan.root_task_id = self.operations.get_top_level_task_id(task_id)
                    if not plan.root_conversation_id:
                        plan.root_conversation_id = getattr(task_info.meta, "conversation_id", None)
                    plan.source_task_id = task_id
                    plan.related_task_ids = self._related_task_ids_for_plan(plan_id, existing_plan)
                    if objective is not None:
                        plan.objective_id = objective.objective_id
                        plan.objective_title = objective.title
                    plan.status = self._status_for_plan_sync(
                        task_id,
                        task_info,
                        plan,
                        objective_owned=objective is not None or bool(plan.objective_id),
                    )
                    plan.goal_summary = digest.goal_summary
                    plan.plan_summary = digest.plan_summary
                    plan.current_focus = digest.current_focus
                    plan.unknowns = list(digest.unknowns)
                    base_items = (
                        [it.model_copy(deep=True) for it in existing_plan.plan_items]
                        if existing_plan is not None and existing_plan.plan_items
                        else [it.model_copy(deep=True) for it in digest.plan_items]
                    )
                    replaced = False
                    for idx, existing_entry in enumerate(base_items):
                        if existing_entry.step_id == item.step_id:
                            base_items[idx] = item.model_copy(deep=True)
                            replaced = True
                            break
                    if not replaced:
                        base_items.append(item.model_copy(deep=True))
                    plan.plan_items = base_items
                    plan.updated_at = now_ts
                    try:
                        self.plan_repository.save_plan(plan)
                    except Exception as exc:
                        self._logger.error(
                            "Failed to persist plan %s while updating step %s for task %s: %s",
                            plan_id,
                            item.step_id,
                            task_id,
                            exc,
                        )
                        raise RuntimeError(
                            f"Failed to persist plan '{plan_id}' for task '{task_id}'."
                        ) from exc

                    # Copy the saved plan-store state into the task digest copy.
                    digest.plan_items = [it.model_copy(deep=True) for it in plan.plan_items]
                    digest.last_updated_at = now_ts
                    if digest.plan_summary:
                        task.task_plan = digest.plan_summary
                    self._refresh_other_live_digests_from_plan(plan, skip_task_id=task_id)
                    self.operations.append_history_entry(
                        task_id,
                        f"Updated plan item `{item.step_id}` ({item.status.value}).",
                        source=source,
                        entry_type=TaskHistoryType.PLAN_EVENT,
                        importance=TaskHistoryImportance.HIGH,
                        timestamp=now_ts,
                        agent_name=agent_name,
                        agent_id=agent_id,
                        plan_step_id=item.step_id,
                        tracks_to_plan=True,
                        details={
                            "action": "upsert_plan_item",
                            "step_id": item.step_id,
                            "title": item.title,
                            "status": item.status.value,
                            "rationale": item.rationale,
                            "status_detail": item.status_detail,
                            "resolution_summary": item.resolution_summary,
                            "previous": previous,
                        },
                    )
                    if objective is not None:
                        self._follow_plan_on_objective(
                            objective=objective, plan_id=plan_id, plan=plan, task_id=task_id
                        )
                    return item

        # Task-local path (workers, plan-step tasks, recovery tasks, subtasks):
        # update this task's own digest directly without modifying any shared plan.
        existing_local: Optional[ExecutionPlanItem] = None
        previous_local: Dict[str, Any] = {}
        for candidate in digest.plan_items:
            if candidate.step_id == resolved_step_id:
                existing_local = candidate
                previous_local = candidate.model_dump(mode="json")
                break
        new_expected_start, new_expected_end, started_at, ended_at, now_ts = (
            resolve_execution_plan_item_dates_and_timing(
                existing_local,
                status=status,
                expected_start=expected_start,
                expected_end=expected_end,
                now_ts=now_ts,
            )
        )
        if existing_local is None:
            item = ExecutionPlanItem(
                step_id=resolved_step_id,
                title=title,
                rationale=clean_rationale,
                status=status,
                status_detail=status_detail or None,
                resolution_summary=resolution_summary or None,
                expected_start=new_expected_start,
                expected_end=new_expected_end,
                started_at=started_at,
                ended_at=ended_at,
                created_at=now_ts,
                updated_at=now_ts,
            )
            digest.plan_items.append(item)
        else:
            item = existing_local
            item.title = title
            item.rationale = clean_rationale
            item.status = status
            item.status_detail = status_detail or None
            item.resolution_summary = resolution_summary or None
            item.expected_start, item.expected_end = new_expected_start, new_expected_end
            item.started_at, item.ended_at, item.updated_at = started_at, ended_at, now_ts
        digest.last_updated_at = now_ts
        if digest.plan_summary:
            task.task_plan = digest.plan_summary
        self.operations.append_history_entry(
            task_id,
            f"Updated plan item `{item.step_id}` ({item.status.value}).",
            source=source,
            entry_type=TaskHistoryType.PLAN_EVENT,
            importance=TaskHistoryImportance.HIGH,
            timestamp=now_ts,
            agent_name=agent_name,
            agent_id=agent_id,
            plan_step_id=item.step_id,
            tracks_to_plan=True,
            details={
                "action": "upsert_plan_item",
                "step_id": item.step_id,
                "title": item.title,
                "status": item.status.value,
                "rationale": item.rationale,
                "status_detail": item.status_detail,
                "resolution_summary": item.resolution_summary,
                "previous": previous_local,
            },
        )
        return item

    def _refresh_other_live_digests_from_plan(
        self,
        plan: PlanRecord,
        *,
        skip_task_id: Optional[str] = None,
    ) -> None:
        """Keep other live tasks sharing ``plan`` aligned with the plan store's plan_items."""
        candidate_task_ids: list[str] = []
        if plan.root_task_id:
            candidate_task_ids.append(plan.root_task_id)
        for rel_tid in plan.related_task_ids or ():
            if rel_tid and rel_tid not in candidate_task_ids:
                candidate_task_ids.append(rel_tid)
        items_by_id = {it.step_id: it for it in plan.plan_items if it.step_id}
        for tid in candidate_task_ids:
            if tid == skip_task_id:
                continue
            info = self.operations.get_task_info(tid)
            if info is None or not self._task_materializes_plan_state(tid, info, plan):
                continue
            digest = getattr(info.task, "execution_digest", None)
            if digest is None or not digest.plan_items:
                continue
            updated_any = False
            for idx, d_item in enumerate(digest.plan_items):
                saved = items_by_id.get(d_item.step_id)
                if saved is not None:
                    digest.plan_items[idx] = saved.model_copy(deep=True)
                    updated_any = True
            if updated_any:
                if _is_step_timestamp_newer(plan.updated_at, digest.last_updated_at):
                    digest.last_updated_at = plan.updated_at
                self.operations.persist_runtime_state(task_id=tid)

    def _sync_plan_from_task(self, task_id: str, *, create: bool = False) -> Optional[PlanRecord]:
        if not self.operations.plans_enabled():
            return None
        task_info = self.operations.get_task_info(task_id)
        if not task_info:
            return None

        try:
            with self.plan_step_lock(task_id=task_id):
                plan_id = self._ensure_task_plan_link(task_info, create=create)
                if not plan_id:
                    return None
                now_ts = datetime.now(timezone.utc).isoformat()

                existing: Optional[PlanRecord] = None
                try:
                    existing = self.plan_repository.get_plan(
                        plan_id,
                        owner_agent_id=self.operations.durable_manager_scope_id(),
                    )
                except Exception as exc:
                    self._logger.error("Failed to load plan %s before sync: %s", plan_id, exc)

                objective = self.operations.get_objective_for_plan_id(plan_id)
                if objective is None:
                    objective = self.operations.get_task_objective_record(task_id)
                if objective is not None:
                    self.objective_state.plan_to_objective_id[plan_id] = objective.objective_id
                healed_step_ids: List[str] = []
                plan = self._build_plan_for_task_sync(
                    plan_id=plan_id,
                    task_id=task_id,
                    task_info=task_info,
                    existing=existing,
                    objective=objective,
                    now_ts=now_ts,
                    healed_step_ids=healed_step_ids,
                )

                try:
                    self.plan_repository.save_plan(plan)
                except Exception as exc:
                    self._logger.error("Failed to persist plan %s for task %s: %s", plan_id, task_id, exc)
                    return None
                if healed_step_ids:
                    self._logger.warning(
                        "Reconciled stale task execution digest step dates from plan store record. "
                        "event=plan_item_dates_reconciled_from_plan_store plan_id=%s task_id=%s step_ids=%s",
                        plan_id,
                        task_id,
                        ",".join(healed_step_ids),
                    )
                    try:
                        self.operations.persist_runtime_state(task_id=task_id)
                    except Exception as exc:
                        self._logger.warning(
                            "Failed to persist task snapshot after reconciling step dates from plan store. "
                            "event=plan_item_dates_reconcile_snapshot_failed plan_id=%s task_id=%s error=%s",
                            plan_id,
                            task_id,
                            exc,
                        )
                if objective is not None:
                    self._follow_plan_on_objective(
                        objective=objective, plan_id=plan_id, plan=plan, task_id=task_id
                    )
                return plan
        except ObjectiveLifecycleLockTimeout as exc:
            plan_id = self.plan_state.task_to_plan_id.get(task_id)
            self._logger.warning(
                "Skipped plan sync because the Objective lifecycle lock timed out; "
                "the next sync will reconcile from the plan store. "
                "event=plan_sync_lock_timeout task_id=%s plan_id=%s error=%s",
                task_id,
                plan_id,
                exc,
            )
            return None

    def get_plan(self, plan_id: str) -> Optional[PlanRecord]:
        if not self.operations.plans_enabled():
            return None
        try:
            return self.plan_repository.get_plan(
                plan_id,
                owner_agent_id=self.operations.durable_manager_scope_id(),
            )
        except Exception as exc:
            self._logger.error("Failed to load plan %s: %s", plan_id, exc)
            return None

    def update_plan_status(
        self,
        plan_id: str,
        status: PlanStatus | str,
        *,
        summary: str,
        task_id: Optional[str] = None,
        agent_name: Optional[str] = None,
        agent_id: Optional[str] = None,
        timestamp: Optional[str] = None,
        raise_on_lock_timeout: bool = False,
    ) -> Optional[PlanRecord]:
        """Apply an explicit Plan lifecycle transition; Task terminal state is never used here."""
        if not self.operations.plans_enabled():
            return None
        if not summary or not summary.strip():
            raise ValueError("Plan status transitions require a summary.")
        target_status = status if isinstance(status, PlanStatus) else PlanStatus(str(status))
        try:
            with self.plan_step_lock(plan_id=plan_id, task_id=task_id):
                plan = self.get_plan(plan_id)
                if plan is None:
                    return None
                terminal_statuses = {
                    PlanStatus.COMPLETED,
                    PlanStatus.FAILED,
                    PlanStatus.CANCELLED,
                    PlanStatus.ABANDONED,
                }
                if plan.status in terminal_statuses and plan.status != target_status:
                    raise ValueError("A terminal Plan cannot be reactivated or changed to another terminal state.")
                previous_status = plan.status
                now_ts = timestamp or datetime.now(timezone.utc).isoformat()
                plan.status = target_status
                if target_status in terminal_statuses:
                    plan.active_execution_task_id = None
                plan.updated_at = now_ts
                if not self._save_plan(plan):
                    return None
        except ObjectiveLifecycleLockTimeout as exc:
            if raise_on_lock_timeout:
                raise
            self._logger.warning(
                "Skipped plan status update because the Objective lifecycle lock timed out. "
                "event=update_plan_status_lock_timeout plan_id=%s task_id=%s target_status=%s error=%s",
                plan_id,
                task_id,
                target_status.value,
                exc,
            )
            return None

        history_task_id = task_id or plan.source_task_id or plan.root_task_id
        if history_task_id and self.operations.get_task_info(history_task_id) is not None:
            self.operations.append_history_entry(
                history_task_id,
                f"Plan status changed from {previous_status.value} to {target_status.value}: {summary.strip()}",
                entry_type=TaskHistoryType.PLAN_EVENT,
                importance=TaskHistoryImportance.HIGH,
                timestamp=now_ts,
                agent_name=agent_name,
                agent_id=agent_id,
                tracks_to_plan=True,
                details={
                    "action": "update_plan_status",
                    "previous_status": previous_status.value,
                    "new_status": target_status.value,
                    "summary": summary.strip(),
                },
            )
        activity_stage = {
            PlanStatus.COMPLETED: TaskActivityStage.COMPLETED,
            PlanStatus.FAILED: TaskActivityStage.FAILED,
            PlanStatus.CANCELLED: TaskActivityStage.CANCELLED,
            PlanStatus.ABANDONED: TaskActivityStage.CANCELLED,
        }.get(target_status, TaskActivityStage.PLANNING)
        self.operations.emit_activity(
            activity_type=TaskActivityType.PLAN_UPDATED,
            stage=activity_stage,
            task_id=history_task_id,
            summary=f"Plan status changed to {target_status.value}.",
            detail=summary.strip(),
            details={
                "plan_id": plan.plan_id,
                "previous_status": previous_status.value,
                "new_status": target_status.value,
                "objective_id": plan.objective_id,
            },
        )
        return plan

    def get_task_plan_id(self, task_id: str) -> Optional[str]:
        if not self.operations.plans_enabled():
            return None
        existing_plan_id = self.plan_state.task_to_plan_id.get(task_id)
        if existing_plan_id:
            return existing_plan_id
        recovery_link = self.plan_state.recovery_links.get(task_id)
        if recovery_link:
            return recovery_link.original_plan_id
        task_info = self.operations.get_task_info(task_id)
        if task_info:
            return self._ensure_task_plan_link(task_info, create=False)

        if not self.identity.owner_agent_id:
            return None
        try:
            plan = self.plan_repository.get_plan_by_task(
                task_id,
                owner_agent_id=self.operations.durable_manager_scope_id(),
            )
        except Exception as exc:
            self._logger.error("Failed to load plan id for archived task %s: %s", task_id, exc)
            return None
        return plan.plan_id if plan else None

    @staticmethod
    def _plan_action_importance(action_type: PlanActionType, user_visible: bool) -> TaskHistoryImportance:
        if action_type in {
            PlanActionType.RECORD_FAILURE,
            PlanActionType.START_PLAN_EXECUTION,
            PlanActionType.START_INLINE_RECOVERY,
            PlanActionType.START_ISOLATED_RECOVERY,
            PlanActionType.RECOVERY_RESULT_READY,
            PlanActionType.ASK_USER,
            PlanActionType.ABANDON_BRANCH,
        }:
            return TaskHistoryImportance.HIGH
        if user_visible:
            return TaskHistoryImportance.HIGH
        return TaskHistoryImportance.NORMAL

    def get_plan_actions(self, task_id: str, *, limit: int = 10) -> List[PlanActionRecord]:
        if not self.operations.plans_enabled():
            return []
        plan_id = self.get_task_plan_id(task_id)
        if not plan_id:
            return []
        plan = self.get_plan(plan_id)
        if plan is None:
            return []
        safe_limit = max(1, min(int(limit or 10), 100))
        return list(plan.plan_actions)[-safe_limit:]

    def record_plan_action(
        self,
        task_id: str,
        action_type: PlanActionType,
        summary: str,
        *,
        status: PlanActionStatus = PlanActionStatus.RECORDED,
        reason: Optional[str] = None,
        related_task_id: Optional[str] = None,
        recovery_task_id: Optional[str] = None,
        plan_step_id: Optional[str] = None,
        branch_id: Optional[str] = None,
        user_visible: bool = False,
        details: Optional[Dict[str, Any]] = None,
        agent_name: Optional[str] = None,
        agent_id: Optional[str] = None,
        timestamp: Optional[str] = None,
        raise_on_lock_timeout: bool = False,
    ) -> Optional[PlanActionRecord]:
        if not self.operations.plans_enabled():
            self._logger.info("Ignoring plan action for task %s because first-class plans are manager-only.", task_id)
            return None
        if not summary or not summary.strip():
            raise ValueError("Plan action summary is required.")

        task_info = self.operations.get_task_info(task_id)
        archived_task = None
        if task_info is None:
            archived = self.operations.get_task_from_db(task_id)
            archived_task = archived["main_task"] if archived else None
            if archived_task is None:
                self._logger.warning("Cannot record plan action for unknown task %s.", task_id)
                return None

        try:
            with self.plan_step_lock(task_id=task_id):
                plan = self._sync_plan_from_task(task_id, create=True) if task_info is not None else None
                if plan is None:
                    plan_id = self.get_task_plan_id(task_id)
                    plan = self.get_plan(plan_id) if plan_id else None
                if plan is None:
                    self._logger.warning("Cannot record plan action for task %s without a manager plan.", task_id)
                    return None

                now_ts = timestamp or datetime.now(timezone.utc).isoformat()
                action = PlanActionRecord(
                    action_type=action_type,
                    status=status,
                    summary=summary.strip(),
                    reason=reason or None,
                    task_id=task_id,
                    related_task_id=related_task_id or None,
                    recovery_task_id=recovery_task_id or None,
                    plan_step_id=plan_step_id or None,
                    branch_id=branch_id or None,
                    user_visible=bool(user_visible),
                    details=details or {},
                    created_at=now_ts,
                    updated_at=now_ts,
                )

                plan.plan_actions.append(action)
                if recovery_task_id and recovery_task_id not in plan.recovery_task_ids:
                    plan.recovery_task_ids.append(recovery_task_id)
                plan.source_task_id = task_id
                plan.updated_at = now_ts
                try:
                    self.plan_repository.save_plan(plan)
                except Exception as exc:
                    self._logger.error("Failed to persist plan action %s for task %s: %s", action.action_id, task_id, exc)
                    return None
        except ObjectiveLifecycleLockTimeout as exc:
            if raise_on_lock_timeout:
                raise
            plan_id = self.plan_state.task_to_plan_id.get(task_id)
            self._logger.warning(
                "Skipped recording plan action because the Objective lifecycle lock timed out. "
                "event=record_plan_action_lock_timeout task_id=%s plan_id=%s action_type=%s error=%s",
                task_id,
                plan_id,
                action_type.value,
                exc,
            )
            return None

        history_summary = f"Plan action `{action.action_type.value}` recorded: {action.summary}"
        history_details = {
            "action": "record_plan_action",
            "plan_action": action.model_dump(mode="json"),
        }
        history_importance = self._plan_action_importance(action.action_type, action.user_visible)
        history_writer = self.operations.append_history_entry if task_info is not None else self.operations.append_history_entry_to_archived_task
        history_writer(
            task_id,
            history_summary,
            source=TaskHistorySource.AGENT if agent_id or agent_name else TaskHistorySource.SYSTEM,
            entry_type=TaskHistoryType.PLAN_EVENT,
            importance=history_importance,
            timestamp=now_ts,
            agent_name=agent_name,
            agent_id=agent_id,
            related_task_id=related_task_id,
            plan_step_id=plan_step_id,
            tracks_to_plan=True,
            details=history_details,
        )
        self.operations.emit_activity(
            activity_type=TaskActivityType.PLAN_UPDATED,
            stage=TaskActivityStage.PLANNING,
            task_id=task_id,
            summary=f"Plan action recorded: {action.action_type.value}.",
            detail=action.summary,
            user_visible=bool(user_visible),
            details=action.model_dump(mode="json"),
        )
        return action

    def is_isolated_recovery_task(self, task_id: str) -> bool:
        """Return whether a task is an internally linked isolated recovery task."""
        return task_id in self.plan_state.recovery_links

    def get_recovery_link(self, recovery_task_id: str) -> Optional[RecoveryTaskLink]:
        return self.plan_state.recovery_links.get(recovery_task_id)

    def is_plan_step_task(self, task_id: str) -> bool:
        """Return whether a task is an internal manager PlanStep execution task."""
        return task_id in self.plan_state.plan_step_task_links

    def get_plan_step_task_link(self, step_task_id: str) -> Optional[PlanStepTaskLink]:
        return self.plan_state.plan_step_task_links.get(step_task_id)

    def is_plan_execution_root_active(self, root_task_id: str) -> bool:
        """Return whether the root task has active runtime-owned plan steps."""
        plan_id = self.get_task_plan_id(root_task_id)
        if not plan_id:
            return False
        return plan_execution_active(
            self.get_plan(plan_id),
            root_task_id,
            active_task_ids=self.task_state.tasks,
        )

    def has_pending_plan_or_recovery_children(self, task_id: str) -> bool:
        """True while ``task_id`` has an active unmerged plan-step or isolated-recovery child task."""
        for link in self.plan_state.plan_step_task_links.values():
            if (
                link.root_task_id == task_id
                and link.completed_at is None
                and link.step_task_id in self.task_state.tasks
            ):
                return True
        for rlink in self.plan_state.recovery_links.values():
            if (
                rlink.original_task_id == task_id
                and rlink.merged_at is None
                and rlink.recovery_task_id in self.task_state.tasks
            ):
                return True
        return False

    def is_final_review_pending(self, task_id: str) -> bool:
        """Return whether a suppressed terminal response queued a bounded final review turn."""
        return task_id in self.plan_state.final_review_pending_task_ids

    def _collect_unresolved_final_review_items(self, task_id: str) -> Dict[str, Any]:
        digest = self.operations.get_execution_digest(task_id)
        open_plan_items: List[Dict[str, Any]] = []
        open_unknowns: List[Dict[str, Any]] = []
        if digest is not None:
            open_plan_items = [
                {
                    "step_id": item.step_id,
                    "title": item.title,
                    "status": item.status.value,
                    "status_detail": item.status_detail,
                    "resolution_summary": item.resolution_summary,
                }
                for item in digest.plan_items
                if item.status not in {ExecutionPlanItemStatus.COMPLETED, ExecutionPlanItemStatus.DROPPED}
            ]
            open_unknowns = [
                {
                    "unknown_id": item.unknown_id,
                    "summary": item.summary,
                    "status": item.status.value,
                    "resolution_plan": item.resolution_plan,
                    "resolution_summary": item.resolution_summary,
                }
                for item in digest.unknowns
                if item.status == ExecutionUnknownStatus.OPEN
            ]

        plan_id = self.get_task_plan_id(task_id)
        plan = self.get_plan(plan_id) if plan_id else None
        unresolved_plan_steps: List[Dict[str, Any]] = []
        if plan is not None:
            unresolved_plan_steps = [
                {
                    "step_id": step.step_id,
                    "title": step.title,
                    "status": step.status.value,
                    "status_detail": step.status_detail,
                    "failure_type": step.failure_type,
                    "failure_summary": step.failure_summary,
                }
                for step in plan.plan_steps
                if step.status not in {ExecutionPlanItemStatus.COMPLETED, ExecutionPlanItemStatus.DROPPED}
            ]

        return {
            "open_plan_items": open_plan_items,
            "open_unknowns": open_unknowns,
            "unresolved_plan_steps": unresolved_plan_steps,
        }

    @staticmethod
    def _has_unresolved_final_review_items(items: Dict[str, Any]) -> bool:
        return bool(
            items.get("open_plan_items")
            or items.get("open_unknowns")
            or items.get("unresolved_plan_steps")
        )

    def begin_final_review_if_needed(
        self,
        task_id: str,
        *,
        attempted_answer: Any = None,
        max_attempts: int = 1,
        agent_name: Optional[str] = None,
        agent_id: Optional[str] = None,
        timestamp: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Suppress one terminal response and requeue a bounded final review turn when plan state is unresolved."""
        if not self.operations.plans_enabled():
            return None
        task_info = self.operations.get_task_info(task_id)
        if task_info is None or task_id in self.task_state.subtask_to_parent_map:
            return None
        if self.is_plan_step_task(task_id) or self.is_isolated_recovery_task(task_id):
            return None
        if self.is_plan_execution_root_active(task_id):
            return None
        plan_id = self.get_task_plan_id(task_id)
        plan = self.get_plan(plan_id) if plan_id else None
        if plan is not None and plan.objective_id:
            return None

        unresolved = self._collect_unresolved_final_review_items(task_id)
        if not self._has_unresolved_final_review_items(unresolved):
            return None

        attempts = int(self.plan_state.final_review_attempt_counts.get(task_id, 0) or 0)
        if attempts >= max(1, int(max_attempts or 1)):
            return None
        if task_id in self.plan_state.final_review_pending_task_ids:
            return {
                "task_id": task_id,
                "attempt": attempts,
                "max_attempts": max_attempts,
                "already_pending": True,
                **unresolved,
            }

        now_ts = timestamp or datetime.now(timezone.utc).isoformat()
        self.plan_state.final_review_attempt_counts[task_id] = attempts + 1
        self.plan_state.final_review_pending_task_ids.add(task_id)
        # Review budget/pending state is an explicit workflow commit. Appending
        # history persists the affected task, not unrelated coordinator state.
        self.operations.persist_runtime_state()
        attempted_answer_preview = self._compact_answer_text(attempted_answer, max_chars=1200)

        self.operations.append_history_entry(
            task_id,
            (
                "Final review required before completion: unresolved plan items, "
                "unknowns, or runtime plan steps remain. Decide whether to continue, "
                "ask the user, or complete with explicit caveats."
            ),
            source=TaskHistorySource.SYSTEM,
            entry_type=TaskHistoryType.PLAN_EVENT,
            importance=TaskHistoryImportance.HIGH,
            timestamp=now_ts,
            agent_name=agent_name,
            agent_id=agent_id,
            tracks_to_plan=True,
            details={
                "action": "begin_final_review_loop",
                "attempt": attempts + 1,
                "max_attempts": max_attempts,
                "attempted_answer_preview": attempted_answer_preview,
                **unresolved,
            },
        )
        self.record_plan_action(
            task_id,
            PlanActionType.CHECKPOINT,
            "Final review loop started because unresolved plan state remains.",
            status=PlanActionStatus.ACTIVE,
            user_visible=False,
            details={
                "action": "begin_final_review_loop",
                "attempt": attempts + 1,
                "max_attempts": max_attempts,
                **unresolved,
            },
            agent_name=agent_name,
            agent_id=agent_id,
            timestamp=now_ts,
        )
        self.operations.update_main_task_state(task_id, ProgressState.PARTIAL, now_ts)
        self.operations.enqueue_task(task_id, front=True)
        return {
            "task_id": task_id,
            "attempt": attempts + 1,
            "max_attempts": max_attempts,
            "attempted_answer_preview": attempted_answer_preview,
            **unresolved,
        }

    def _first_in_progress_timestamp(self, step_task_id: Optional[str]) -> Optional[str]:
        """Return the first ``ProgressState.IN_PROGRESS`` timestamp recorded on ``step_task_id``, or None."""
        if not step_task_id:
            return None
        task_info = self.operations.get_task_info(step_task_id)
        if task_info is not None:
            task = task_info.task
        else:
            archived = self.operations.get_task_from_db(step_task_id)
            task = archived.get("main_task") if isinstance(archived, dict) else None
        if task is None:
            return None
        for state, ts in getattr(task, "task_state", ()) or ():
            state_val = state.value if isinstance(state, ProgressState) else str(state)
            if state_val == ProgressState.IN_PROGRESS.value and ts:
                return str(ts)
        return None

    def record_plan_step_started(self, task_id: str, timestamp: str) -> bool:
        """Record a ``PlanStepRecord``'s actual ``started_at`` on its step task's first IN_PROGRESS state (C02)."""
        if not self.operations.plans_enabled():
            return False
        link = self.plan_state.plan_step_task_links.get(task_id)
        if link is None:
            return False
        try:
            with self.plan_step_lock(task_id=task_id, plan_id=link.plan_id):
                plan = self.get_plan(link.plan_id)
                if plan is None:
                    return False
                target_step = next(
                    (step for step in plan.plan_steps if step.step_id == link.step_id),
                    None,
                )
                if target_step is None or target_step.started_at is not None:
                    return False
                started_at = self._first_in_progress_timestamp(task_id) or timestamp
                if not started_at:
                    return False
                effective_ts = advance_step_timestamp(timestamp or started_at, target_step.updated_at)
                target_step.started_at = started_at
                target_step.updated_at = effective_ts
                plan.updated_at = effective_ts
                return self._save_plan(plan)
        except ObjectiveLifecycleLockTimeout as exc:
            self._logger.warning(
                "Skipped recording plan step started_at because the Objective lifecycle lock timed out. "
                "event=record_plan_step_started_lock_timeout task_id=%s plan_id=%s step_id=%s error=%s",
                task_id,
                link.plan_id,
                link.step_id,
                exc,
            )
            return False

    def sync_live_digests_and_persist_after_step_date_save(
        self,
        plan: PlanRecord,
        *,
        step_id: str,
        expected_start: Optional[str],
        expected_end: Optional[str],
        updated_at: str,
    ) -> None:
        """Align matching live task digests with the saved plan and persist each matching task snapshot (F1, C47)."""
        with self.plan_step_lock(plan_id=plan.plan_id, objective_id=plan.objective_id):
            candidate_task_ids: list[str] = []
            if plan.root_task_id:
                candidate_task_ids.append(plan.root_task_id)
            for rel_tid in plan.related_task_ids or ():
                if rel_tid and rel_tid not in candidate_task_ids:
                    candidate_task_ids.append(rel_tid)
            matched_task_ids: list[str] = []
            for tid in candidate_task_ids:
                info = self.operations.get_task_info(tid)
                if info is None or not self._task_materializes_plan_state(tid, info, plan):
                    continue
                digest = getattr(info.task, "execution_digest", None)
                if digest is None:
                    continue
                step_matched = False
                for d_item in digest.plan_items:
                    if d_item.step_id == step_id:
                        d_item.expected_start = expected_start
                        d_item.expected_end = expected_end
                        if _is_step_timestamp_newer(d_item.updated_at, updated_at):
                            d_item.updated_at = advance_step_timestamp(updated_at, d_item.updated_at)
                        else:
                            d_item.updated_at = updated_at
                        step_matched = True
                if step_matched:
                    if _is_step_timestamp_newer(updated_at, digest.last_updated_at):
                        digest.last_updated_at = updated_at
                    matched_task_ids.append(tid)
            for tid in matched_task_ids:
                self.operations.persist_runtime_state(task_id=tid)

    def _save_plan(self, plan: PlanRecord) -> bool:
        try:
            self.plan_repository.save_plan(plan)
            if plan.objective_id:
                self.objective_state.plan_to_objective_id[plan.plan_id] = plan.objective_id
            self.operations.emit_activity(
                activity_type=TaskActivityType.PLAN_UPDATED,
                stage=TaskActivityStage.PLANNING,
                task_id=plan.active_execution_task_id or plan.root_task_id,
                summary="Objective plan snapshot updated.",
                user_visible=True,
                details={"plan": plan.model_dump(mode="json")},
            )
            return True
        except Exception as exc:
            self._logger.error("Failed to persist plan %s: %s", plan.plan_id, exc)
            return False

    def _next_runnable_plan_step(self, plan: PlanRecord) -> Optional[PlanStepRecord]:
        completed = {
            step.step_id
            for step in plan.plan_steps
            if step.status in {ExecutionPlanItemStatus.COMPLETED, ExecutionPlanItemStatus.DROPPED}
        }
        for step in sorted(plan.plan_steps, key=lambda item: item.order_index):
            if step.status != ExecutionPlanItemStatus.PLANNED:
                continue
            if all(dep in completed for dep in step.depends_on_step_ids):
                return step
        return None

    def _record_plan_progress_notice(
        self,
        root_task_id: str,
        summary: str,
        *,
        reason: Optional[str] = None,
        related_task_id: Optional[str] = None,
        recovery_task_id: Optional[str] = None,
        plan_step_id: Optional[str] = None,
        branch_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        agent_name: Optional[str] = None,
        agent_id: Optional[str] = None,
        timestamp: Optional[str] = None,
    ) -> Optional[PlanActionRecord]:
        """Record a user-visible plan progress notice through the plan activity path."""
        return self.record_plan_action(
            root_task_id,
            PlanActionType.USER_NOTICE,
            summary,
            status=PlanActionStatus.COMPLETED,
            reason=reason,
            related_task_id=related_task_id,
            recovery_task_id=recovery_task_id,
            plan_step_id=plan_step_id,
            branch_id=branch_id,
            user_visible=True,
            details={"notice_type": "plan_progress", **(details or {})},
            agent_name=agent_name,
            agent_id=agent_id,
            timestamp=timestamp,
        )

    def _enqueue_plan_step_task(
        self,
        plan: PlanRecord,
        next_step: PlanStepRecord,
        *,
        root_task_info: TaskInfo,
        timestamp: Optional[str] = None,
    ) -> Optional[TaskInfo]:
        now_ts = timestamp or datetime.now(timezone.utc).isoformat()
        try:
            lock_cm = self.plan_step_lock(plan_id=plan.plan_id, objective_id=plan.objective_id)
            with lock_cm:
                # Reload from the plan store inside the lock before creating any
                # step task so a concurrent set_step_dates edit is preserved and
                # a lock timeout never leaves an orphaned step task behind.
                fresh_plan = self.get_plan(plan.plan_id)
                if fresh_plan is not None:
                    plan = fresh_plan
                    fresh_step = next(
                        (step for step in plan.plan_steps if step.step_id == next_step.step_id),
                        None,
                    )
                    if fresh_step is not None:
                        next_step = fresh_step

                step_task_id = new_id("plan_step_task")
                step_task = Task(
                    task_id=step_task_id,
                    task_type=MessageMetaType.REQUEST,
                    problem_statement=self.operations.build_plan_step_problem_statement(
                        root_problem_statement=root_task_info.task.problem_statement,
                        step=next_step,
                        plan_steps=plan.plan_steps,
                    ),
                )
                requester_route = (
                    root_task_info.header.response_routing_key
                    or root_task_info.header.from_agent_id
                )
                step_header = root_task_info.header.model_copy(deep=True)
                step_header.from_agent_id = self.identity.owner_agent_id or step_header.from_agent_id
                step_header.to_routing_path = self.identity.owner_agent_id or step_header.to_routing_path
                # Plan-step execution stays local, but requester-bound actions created by
                # the step must still reach the root task's requester.
                step_header.response_routing_key = requester_route
                step_meta = root_task_info.meta.model_copy(deep=True)
                step_meta.msg_correlation_id = f"plan_step_corr_{step_task_id}"
                step_meta.conversation_id = new_id("plan_step_conv")
                step_meta.followup_to_task_id = None
                step_meta.is_response_requested = False
                step_meta.to_agent_name = self.identity.owner_agent_name
                step_meta.to_named_agent_type = self.identity.owner_named_agent_type
                step_meta.objective_id = plan.objective_id or self.operations.get_task_objective_id(root_task_info.task.task_id)

                link = PlanStepTaskLink(
                    root_task_id=root_task_info.task.task_id,
                    plan_id=plan.plan_id,
                    step_id=next_step.step_id,
                    step_task_id=step_task_id,
                    created_at=now_ts,
                )
                self.plan_state.task_to_plan_id[step_task_id] = plan.plan_id
                if step_meta.objective_id:
                    self.objective_state.task_to_objective_id[step_task_id] = step_meta.objective_id
                self.plan_state.plan_step_task_links[step_task_id] = link
                # A plan step works for its root task's person (TaskInfo.owner_person_id).
                try:
                    added = bool(
                        self.operations.add_task(
                            step_task,
                            step_header,
                            step_meta,
                            owner_person_id=root_task_info.owner_person_id,
                        )
                    )
                except Exception:
                    self.plan_state.task_to_plan_id.pop(step_task_id, None)
                    self.objective_state.task_to_objective_id.pop(step_task_id, None)
                    self.plan_state.plan_step_task_links.pop(step_task_id, None)
                    raise
                if not added:
                    self.plan_state.task_to_plan_id.pop(step_task_id, None)
                    self.objective_state.task_to_objective_id.pop(step_task_id, None)
                    self.plan_state.plan_step_task_links.pop(step_task_id, None)
                    return None

                next_step.status = ExecutionPlanItemStatus.IN_PROGRESS
                next_step.status_detail = "Internal manager step task is queued."
                next_step.current_step_task_id = step_task_id
                next_step.step_task_ids.append(step_task_id)
                next_step.attempt_count = max(int(next_step.attempt_count or 0), 0) + 1
                effective_ts = advance_step_timestamp(now_ts, next_step.updated_at)
                next_step.updated_at = effective_ts
                plan.updated_at = effective_ts
                plan.related_task_ids = self._related_task_ids_for_plan(plan.plan_id, plan)
                self._require_save_plan(plan, context="enqueue_plan_step_task")
                started_action = self.record_plan_action(
                    root_task_info.task.task_id,
                    PlanActionType.PLAN_STEP_STARTED,
                    f"Started plan step: {next_step.title}",
                    status=PlanActionStatus.ACTIVE,
                    plan_step_id=next_step.step_id,
                    related_task_id=step_task_id,
                    user_visible=False,
                    details={"step_order": next_step.order_index},
                    agent_name=self.identity.owner_agent_name,
                    agent_id=self.identity.owner_agent_id,
                    timestamp=now_ts,
                )
                self._require_plan_action(plan, started_action, context="enqueue_plan_step_task_started")
                self.operations.append_history_entry(
                    step_task_id,
                    "Internal plan-step task linked to root plan execution by runtime metadata.",
                    entry_type=TaskHistoryType.PLAN_EVENT,
                    importance=TaskHistoryImportance.HIGH,
                    related_task_id=root_task_info.task.task_id,
                    plan_step_id=next_step.step_id,
                    tracks_to_plan=True,
                    details={"action": "plan_step_task_created"},
                )
                self.operations.persist_runtime_state()
                return self.operations.get_task_info(step_task_id)
        except ObjectiveLifecycleLockTimeout as exc:
            self._logger.warning(
                "Skipped enqueueing plan step task because the Objective lifecycle lock timed out. "
                "event=enqueue_plan_step_task_lock_timeout plan_id=%s step_id=%s root_task_id=%s error=%s",
                plan.plan_id,
                next_step.step_id,
                root_task_info.task.task_id,
                exc,
            )
            return None

    def _enqueue_next_plan_step_task(
        self,
        plan: PlanRecord,
        *,
        root_task_info: TaskInfo,
        timestamp: Optional[str] = None,
    ) -> Optional[TaskInfo]:
        if not self.objective_work_coordinator.admits_plan_step(plan, root_task_info):
            self._logger.info(
                "Deferring plan step for Objective %s until its next bounded work session.",
                plan.objective_id,
            )
            self.objective_work_coordinator._emit_snapshot(
                plan.objective_id,
                "Plan is checkpointed until the next Objective work session.",
                task_id=root_task_info.task.task_id,
            )
            return None
        next_step = self._next_runnable_plan_step(plan)
        if next_step is None:
            return None
        return self._enqueue_plan_step_task(
            plan,
            next_step,
            root_task_info=root_task_info,
            timestamp=timestamp,
        )

    def activate_plan_execution(
        self,
        root_task_id: str,
        *,
        steps: List[Dict[str, Any]],
        final_review: bool = True,
        agent_name: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> Optional[PlanRecord]:
        """Promote a manager plan into runtime-owned sequential PlanStep execution."""
        if not self.operations.plans_enabled():
            self._logger.info("Ignoring plan execution activation because first-class plans are manager-only.")
            return None
        root_info = self.operations.get_task_info(root_task_id)
        if root_info is None:
            self._logger.warning("Cannot activate plan execution for unknown root task %s.", root_task_id)
            return None
        with self.plan_step_lock(task_id=root_task_id):
            return self._activate_plan_execution_locked(
                root_task_id,
                root_info=root_info,
                steps=steps,
                final_review=final_review,
                agent_name=agent_name,
                agent_id=agent_id,
            )

    def _activate_plan_execution_locked(
        self,
        root_task_id: str,
        *,
        root_info: TaskInfo,
        steps: List[Dict[str, Any]],
        final_review: bool = True,
        agent_name: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> Optional[PlanRecord]:
        plan = self._sync_plan_from_task(root_task_id, create=True)
        if plan is None:
            return None
        if plan.plan_steps and self.is_plan_execution_root_active(root_task_id):
            self._logger.warning("Plan execution is already active for root task %s.", root_task_id)
            return plan

        semantic_steps: List[Dict[str, Any]] = []
        for raw_step in steps:
            if not isinstance(raw_step, dict):
                continue
            title = self.operations.compact_plan_step_text(raw_step.get("title"), max_chars=180)
            objective = self.operations.compact_plan_step_text(raw_step.get("objective") or raw_step.get("description"), max_chars=1000)
            rationale = self.operations.compact_plan_step_text(raw_step.get("rationale"), max_chars=1000) or None
            if not title or not objective:
                continue
            raw_expected_start = raw_step.get("expected_start")
            raw_expected_end = raw_step.get("expected_end")
            expected_start = (
                validate_calendar_date(raw_expected_start, field_name="expected_start")
                if raw_expected_start not in (None, "")
                else None
            )
            expected_end = (
                validate_calendar_date(raw_expected_end, field_name="expected_end")
                if raw_expected_end not in (None, "")
                else None
            )
            validate_date_range(expected_start, expected_end)
            semantic_steps.append(
                {
                    "title": title,
                    "objective": objective,
                    "rationale": rationale,
                    "expected_start": expected_start,
                    "expected_end": expected_end,
                }
            )

        if final_review:
            titles = {step["title"].strip().lower() for step in semantic_steps}
            if "final review and response" not in titles:
                semantic_steps.append(
                    {
                        "title": "Final review and response",
                        "objective": "Review completed step outcomes and prepare the final user-facing response.",
                        "rationale": "The manager should synthesize the result only after bounded plan execution is complete.",
                        "final_response_step": True,
                    }
                )
        if not semantic_steps:
            raise ValueError("At least one plan step with title and objective is required.")

        now_ts = datetime.now(timezone.utc).isoformat()
        plan.plan_steps = []
        plan.active_execution_task_id = root_task_id
        previous_step_id: Optional[str] = None
        for index, raw_step in enumerate(semantic_steps):
            step = PlanStepRecord(
                step_id=new_id("plan_step"),
                title=raw_step["title"],
                objective=raw_step["objective"],
                rationale=raw_step.get("rationale") or None,
                order_index=index,
                depends_on_step_ids=[previous_step_id] if previous_step_id else [],
                final_response_step=bool(raw_step.get("final_response_step")),
                expected_start=raw_step.get("expected_start"),
                expected_end=raw_step.get("expected_end"),
                created_at=now_ts,
                updated_at=now_ts,
            )
            plan.plan_steps.append(step)
            previous_step_id = step.step_id
        plan.current_focus = plan.plan_steps[0].title
        plan.updated_at = now_ts
        if not self._save_plan(plan):
            return None
        self.record_plan_action(
            root_task_id,
            PlanActionType.START_PLAN_EXECUTION,
            "Activated runtime plan-step execution.",
            status=PlanActionStatus.ACTIVE,
            user_visible=False,
            details={"step_count": len(plan.plan_steps), "final_review": bool(final_review)},
            agent_name=agent_name,
            agent_id=agent_id,
            timestamp=now_ts,
        )
        self._record_plan_progress_notice(
            root_task_id,
            f"Created a runtime plan with {len(plan.plan_steps)} steps. Starting: {plan.plan_steps[0].title}",
            reason="plan_created",
            plan_step_id=plan.plan_steps[0].step_id,
            details={
                "step_count": len(plan.plan_steps),
                "first_step_title": plan.plan_steps[0].title,
                "final_review": bool(final_review),
            },
            agent_name=agent_name,
            agent_id=agent_id,
            timestamp=now_ts,
        )
        latest_plan = self.get_plan(plan.plan_id) or plan
        admitted = self._enqueue_next_plan_step_task(latest_plan, root_task_info=root_info, timestamp=now_ts)
        if admitted is not None:
            self.task_state.task_queue = deque(task_id for task_id in self.task_state.task_queue if task_id != root_task_id)
        else:
            latest_plan.active_execution_task_id = None
            self._save_plan(latest_plan)
        self.operations.persist_runtime_state()
        return self.get_plan(plan.plan_id) or latest_plan

    def _resume_checkpointed_plan_root(
        self,
        plan: PlanRecord,
        root_info: TaskInfo,
        timestamp: str,
        *,
        step_task_id: str,
        plan_step_id: str,
        reason: str,
        agent_name: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> bool:
        """Finish this execution window while retaining the Objective's plan."""
        existing = self._find_plan_action(
            self.get_plan(plan.plan_id) or plan,
            PlanActionType.RESUME_TASK,
            related_task_id=step_task_id,
            plan_step_id=plan_step_id,
        )
        if existing is not None and existing.status != PlanActionStatus.ACTIVE:
            return bool(
                (existing.details or {}).get(
                    "resume_enqueued", existing.status == PlanActionStatus.COMPLETED
                )
            )
        if existing is None:
            session = self.objective_work_coordinator.session_for_task(root_info.task.task_id)
            if session is None or not session.checkpoint_id:
                return False
            if any(step.status == ExecutionPlanItemStatus.IN_PROGRESS for step in plan.plan_steps):
                return False
            if plan.active_execution_task_id is not None:
                plan.active_execution_task_id = None
                plan.updated_at = timestamp
                self._require_save_plan(plan, context="plan_checkpoint_clear_active")
        return self._resume_task_once(
            plan.plan_id,
            root_info,
            "Root task queued to continue after a plan-step work-session checkpoint.",
            reason=reason,
            context="plan_step_checkpoint_resume",
            timestamp=timestamp,
            related_task_id=step_task_id,
            plan_step_id=plan_step_id,
            agent_name=agent_name,
            agent_id=agent_id,
        )

    def _build_plan_step_result_summary(self, step_task: Task, terminal_state: ProgressState) -> str:
        answer_text = self._compact_answer_text(getattr(step_task, "answer", None))
        errors = list(getattr(step_task, "errors", None) or [])
        if terminal_state == ProgressState.COMPLETED and answer_text:
            return answer_text
        if terminal_state == ProgressState.COMPLETED:
            return "Plan step completed without a textual result."
        if errors:
            compact_errors = " ".join(str(error).strip() for error in errors if str(error).strip())
            if len(compact_errors) > 1800:
                compact_errors = compact_errors[:1797].rstrip() + "..."
            return f"Plan step ended in {terminal_state.value}: {compact_errors}"
        return f"Plan step ended in {terminal_state.value} without additional detail."

    @staticmethod
    def _classify_plan_step_failure(step_task: Task, terminal_state: ProgressState, result_summary: str) -> str:
        text_parts = [
            terminal_state.value,
            result_summary,
            getattr(step_task, "problem_statement", "") or "",
            " ".join(str(error) for error in (getattr(step_task, "errors", None) or [])),
        ]
        haystack = " ".join(text_parts).lower()
        if terminal_state == ProgressState.CANCELLED:
            return "cancelled"
        if any(marker in haystack for marker in ("context window", "context length", "context_limit", "context limit")):
            return "context_pressure"
        if any(marker in haystack for marker in ("tool-call", "tool call", "max_tool", "tool result", "tool budget", "budget exhausted")):
            return "tool_budget_exhausted"
        if any(marker in haystack for marker in ("timeout", "timed out", "subtask_timeout", "watchdog")):
            return "specialist_timeout"
        if any(marker in haystack for marker in ("subtask failed", "delegated task failed", "specialist failed")):
            return "delegated_subtask_failed"
        if any(marker in haystack for marker in ("clarification", "ambiguous", "missing user", "need user", "user input")):
            return "missing_user_input"
        return "transient_runtime_error"

    @staticmethod
    def _resolve_plan_step_failure_policy(
        *,
        failure_type: str,
        target_step: PlanStepRecord,
    ) -> PlanStepFailurePolicy:
        if failure_type in {"context_pressure", "tool_budget_exhausted"}:
            return PlanStepFailurePolicy.START_ISOLATED_RECOVERY
        if failure_type in {"missing_user_input", "cancelled"}:
            return PlanStepFailurePolicy.RESUME_ROOT_FOR_REPLAN
        if int(target_step.attempt_count or 0) < max(int(target_step.max_attempts or 1), 1):
            return PlanStepFailurePolicy.RETRY_STEP
        return PlanStepFailurePolicy.RESUME_ROOT_FOR_REPLAN

    def _build_plan_step_failure_recovery_context(
        self,
        *,
        root_info: TaskInfo,
        step_info: TaskInfo,
        plan: PlanRecord,
        target_step: PlanStepRecord,
        failure_type: str,
        result_summary: str,
    ) -> str:
        completed_steps = [
            step
            for step in sorted(plan.plan_steps, key=lambda item: item.order_index)
            if step.status == ExecutionPlanItemStatus.COMPLETED and step.result_summary
        ]
        recent_history = list(root_info.task.execution_history)[-5:]
        lines = [
            "Original user goal:",
            self.operations.compact_plan_step_text(root_info.task.problem_statement, max_chars=1400) or "N/A",
            "",
            "Failed plan step:",
            f"- Title: {target_step.title}",
            f"- Objective: {target_step.objective}",
            f"- Attempt: {target_step.attempt_count} of {max(target_step.max_attempts, 1)}",
            f"- Failure type: {failure_type}",
            f"- Failure summary: {self.operations.compact_plan_step_text(result_summary, max_chars=1200)}",
        ]
        if completed_steps:
            lines.extend(["", "Completed step outcomes:"])
            for step in completed_steps[-4:]:
                lines.append(f"- {step.title}: {self.operations.compact_plan_step_text(step.result_summary, max_chars=500)}")
        if recent_history:
            lines.extend(["", "Recent root task history:"])
            for entry in recent_history:
                lines.append(f"- {self.operations.compact_plan_step_text(entry.summary, max_chars=500)}")
        step_errors = getattr(step_info.task, "errors", None) or []
        if step_errors:
            lines.extend(["", "Failed step errors:"])
            for error in step_errors[-3:]:
                lines.append(f"- {self.operations.compact_plan_step_text(error, max_chars=700)}")
        return "\n".join(lines)

    def _start_isolated_recovery_for_plan_step_failure(
        self,
        *,
        root_info: TaskInfo,
        step_info: TaskInfo,
        plan: PlanRecord,
        target_step: PlanStepRecord,
        failure_type: str,
        result_summary: str,
        timestamp: str,
        agent_name: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> Optional[TaskInfo]:
        recovery_task_id = new_id("recovery_task")
        response_route = root_info.header.response_routing_key or root_info.header.from_agent_id or self.identity.owner_agent_id
        recovery_header = root_info.header.model_copy(deep=True)
        recovery_header.from_agent_id = root_info.header.from_agent_id or self.identity.owner_agent_id
        recovery_header.to_routing_path = self.identity.owner_agent_id or recovery_header.to_routing_path
        recovery_header.response_routing_key = response_route

        recovery_meta = root_info.meta.model_copy(deep=True)
        recovery_meta.msg_correlation_id = f"recovery_corr_{recovery_task_id}"
        recovery_meta.conversation_id = new_id("recov_conv")
        recovery_meta.followup_to_task_id = None
        recovery_meta.requester_type = recovery_meta.requester_type or RequesterType.AGENT_REQUESTER
        recovery_meta.is_response_requested = True
        recovery_meta.to_agent_name = self.identity.owner_agent_name
        recovery_meta.to_named_agent_type = self.identity.owner_named_agent_type

        recovery_brief = (
            "Investigate why this internal plan step failed and identify a practical way to continue. "
            "Return a concise recovery result the manager can use to replan, retry safely, ask the user, "
            "or complete with caveats."
        )
        return self.start_isolated_recovery_task(
            root_info.task.task_id,
            failure_type=failure_type,
            failure_summary=result_summary,
            recovery_brief=recovery_brief,
            initial_recovery_context=self._build_plan_step_failure_recovery_context(
                root_info=root_info,
                step_info=step_info,
                plan=plan,
                target_step=target_step,
                failure_type=failure_type,
                result_summary=result_summary,
            ),
            header=recovery_header,
            meta=recovery_meta,
            affected_step_id=target_step.step_id,
            affected_subtask_id=step_info.task.task_id,
            recovery_task_id=recovery_task_id,
            notify_user=True,
            details={"policy": PlanStepFailurePolicy.START_ISOLATED_RECOVERY.value, "source": "plan_step_failure_policy"},
            agent_name=agent_name,
            agent_id=agent_id,
        )

    @staticmethod
    def _find_plan_action(
        plan: Optional[PlanRecord],
        action_type: PlanActionType,
        *,
        related_task_id: Optional[str] = None,
        recovery_task_id: Optional[str] = None,
        plan_step_id: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> Optional[PlanActionRecord]:
        if plan is None:
            return None
        checks = (
            ("action_type", action_type),
            ("related_task_id", related_task_id),
            ("recovery_task_id", recovery_task_id),
            ("plan_step_id", plan_step_id),
            ("reason", reason),
        )
        for action in plan.plan_actions:
            if all(expected is None or getattr(action, attr) == expected for attr, expected in checks):
                return action
        return None

    def _record_plan_action_once(
        self,
        plan_id: str,
        root_task_id: str,
        action_type: PlanActionType,
        summary: str,
        *,
        context: str,
        status: PlanActionStatus = PlanActionStatus.RECORDED,
        reason: Optional[str] = None,
        related_task_id: Optional[str] = None,
        recovery_task_id: Optional[str] = None,
        plan_step_id: Optional[str] = None,
        branch_id: Optional[str] = None,
        user_visible: bool = False,
        details: Optional[Dict[str, Any]] = None,
        agent_name: Optional[str] = None,
        agent_id: Optional[str] = None,
        timestamp: Optional[str] = None,
        match_reason: bool = False,
    ) -> Optional[PlanActionRecord]:
        """Record a plan action at most once per matching key; raise if persisting fails."""
        plan = self.get_plan(plan_id)
        existing = self._find_plan_action(
            plan,
            action_type,
            related_task_id=related_task_id,
            recovery_task_id=recovery_task_id,
            plan_step_id=plan_step_id,
            reason=reason if match_reason else None,
        )
        if existing is not None:
            return existing
        action = self.record_plan_action(
            root_task_id,
            action_type,
            summary,
            status=status,
            reason=reason,
            related_task_id=related_task_id,
            recovery_task_id=recovery_task_id,
            plan_step_id=plan_step_id,
            branch_id=branch_id,
            user_visible=user_visible,
            details=details,
            agent_name=agent_name,
            agent_id=agent_id,
            timestamp=timestamp,
        )
        return self._require_plan_action(plan, action, context=context)

    def _record_plan_progress_notice_once(
        self,
        plan_id: str,
        root_task_id: str,
        summary: str,
        *,
        context: str,
        reason: Optional[str] = None,
        related_task_id: Optional[str] = None,
        plan_step_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        agent_name: Optional[str] = None,
        agent_id: Optional[str] = None,
        timestamp: Optional[str] = None,
    ) -> Optional[PlanActionRecord]:
        return self._record_plan_action_once(
            plan_id,
            root_task_id,
            PlanActionType.USER_NOTICE,
            summary,
            context=context,
            status=PlanActionStatus.COMPLETED,
            reason=reason,
            related_task_id=related_task_id,
            plan_step_id=plan_step_id,
            user_visible=True,
            details={"notice_type": "plan_progress", **(details or {})},
            agent_name=agent_name,
            agent_id=agent_id,
            timestamp=timestamp,
            match_reason=True,
        )

    @staticmethod
    def _has_root_plan_step_history(
        root_info: TaskInfo, *, step_task_id: str, step_id: str
    ) -> bool:
        for entry in list(getattr(root_info.task, "execution_history", None) or []):
            if not entry_written_by_this_task(entry):
                continue
            if (
                entry.entry_type == TaskHistoryType.PLAN_EVENT
                and entry.related_task_id == step_task_id
                and entry.plan_step_id == step_id
                and (entry.details or {}).get("action") == "plan_step_result_merged"
            ):
                return True
        return False

    @staticmethod
    def _has_original_recovery_history(
        original_info: TaskInfo, *, recovery_task_id: str
    ) -> bool:
        for entry in list(getattr(original_info.task, "execution_history", None) or []):
            if not entry_written_by_this_task(entry):
                continue
            entry_details = entry.details or {}
            if (
                entry.entry_type == TaskHistoryType.PLAN_EVENT
                and entry_details.get("recovery_task_id") == recovery_task_id
                and entry_details.get("action") == "recovery_result_merged"
            ):
                return True
        return False

    def _require_save_plan(self, plan: PlanRecord, *, context: str) -> None:
        if not self._save_plan(plan):
            raise RuntimeError(f"Failed to persist plan {plan.plan_id} during {context}.")

    def _require_plan_action(
        self,
        plan: Optional[PlanRecord],
        action: Optional[PlanActionRecord],
        *,
        context: str,
    ) -> Optional[PlanActionRecord]:
        if self.operations.plans_enabled() and plan is not None and action is None:
            raise RuntimeError(
                f"Failed to persist plan action for plan {plan.plan_id} during {context}."
            )
        return action

    def _commit_plan_step_link(
        self, link: PlanStepTaskLink, status: str, timestamp: str
    ) -> None:
        previous_status = link.status
        previous_completed_at = link.completed_at
        link.status = status
        link.completed_at = timestamp
        try:
            self.operations.persist_runtime_state()
        except Exception:
            link.status = previous_status
            link.completed_at = previous_completed_at
            raise

    def _commit_recovery_link(
        self, link: RecoveryTaskLink, merge_status: str, timestamp: str
    ) -> None:
        previous_merge_status = link.merge_status
        previous_merged_at = link.merged_at
        link.merge_status = merge_status
        link.merged_at = timestamp
        try:
            self.operations.persist_runtime_state()
        except Exception:
            link.merge_status = previous_merge_status
            link.merged_at = previous_merged_at
            raise

    def _update_plan_action_status(
        self,
        plan_id: str,
        action_id: str,
        *,
        status: PlanActionStatus,
        details_update: Dict[str, Any],
        timestamp: str,
        context: str,
    ) -> None:
        plan = self.get_plan(plan_id)
        if plan is None:
            return
        for action in plan.plan_actions:
            if action.action_id == action_id:
                action.status = status
                action.details = {**(action.details or {}), **details_update}
                action.updated_at = timestamp
                plan.updated_at = timestamp
                self._require_save_plan(plan, context=context)
                return

    def _finish_active_resume_action(
        self,
        plan_id: str,
        existing: PlanActionRecord,
        target_info: TaskInfo,
        *,
        timestamp: str,
        context: str,
    ) -> bool:
        """Complete an ``ACTIVE`` ``RESUME_TASK`` action after a crash or split write."""
        target_id = target_info.task.task_id
        details = existing.details or {}
        raw_count = details.get("target_state_count")
        state_count = int(raw_count) if isinstance(raw_count, int) else None
        new_transitions = (
            list(target_info.task.task_state[state_count:])
            if state_count is not None
            else []
        )
        if target_id in self.task_state.task_queue:
            resumed = True
        elif state_count is not None:
            if (
                target_info.state == ProgressState.PARTIAL
                and len(new_transitions) <= 1
                and all(state == ProgressState.PARTIAL for state, _ in new_transitions)
            ):
                # Stopped between PARTIAL and enqueue_task: finish queueing once.
                resumed = self.operations.enqueue_task(target_id, front=True)
            elif target_info.state == ProgressState.WAITING and not new_transitions:
                # Stopped right after recording ACTIVE, before moving WAITING -> PARTIAL.
                self.operations.update_main_task_state(target_id, ProgressState.PARTIAL, timestamp)
                resumed = self.operations.enqueue_task(target_id, front=True)
            else:
                # Target already moved past the resume (e.g. IN_PROGRESS, or ran and waited again).
                resumed = any(state == ProgressState.PARTIAL for state, _ in new_transitions) or (
                    target_info.state == ProgressState.IN_PROGRESS
                )
        elif target_info.state == ProgressState.WAITING:
            self.operations.update_main_task_state(target_id, ProgressState.PARTIAL, timestamp)
            resumed = self.operations.enqueue_task(target_id, front=True)
        elif target_info.state == ProgressState.PARTIAL:
            resumed = self.operations.enqueue_task(target_id, front=True)
        else:
            resumed = target_info.state == ProgressState.IN_PROGRESS

        self._update_plan_action_status(
            plan_id,
            existing.action_id,
            status=PlanActionStatus.COMPLETED if resumed else PlanActionStatus.FAILED,
            details_update={"resume_enqueued": resumed},
            timestamp=timestamp,
            context=context,
        )
        return resumed

    def _resume_task_once(
        self,
        plan_id: str,
        target_info: TaskInfo,
        summary: str,
        *,
        reason: str,
        context: str,
        timestamp: str,
        related_task_id: Optional[str] = None,
        recovery_task_id: Optional[str] = None,
        plan_step_id: Optional[str] = None,
        branch_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        agent_name: Optional[str] = None,
        agent_id: Optional[str] = None,
        require_waiting: bool = False,
    ) -> bool:
        """Resume ``target_info`` to PARTIAL + enqueue at most once per step/recovery key.

        Persists an ``ACTIVE`` ``RESUME_TASK`` action before mutating task state
        or queue, then updates it to ``COMPLETED``/``FAILED`` with
        ``resume_enqueued``. Re-runs reuse the stored result without demoting a
        running task or waking one that moved on to wait on something else.
        """
        target_id = target_info.task.task_id
        plan = self.get_plan(plan_id)
        existing = self._find_plan_action(
            plan,
            PlanActionType.RESUME_TASK,
            related_task_id=None if recovery_task_id else related_task_id,
            recovery_task_id=recovery_task_id,
            plan_step_id=None if recovery_task_id else plan_step_id,
        )
        if existing is not None:
            if existing.status != PlanActionStatus.ACTIVE:
                return bool(
                    (existing.details or {}).get(
                        "resume_enqueued", existing.status == PlanActionStatus.COMPLETED
                    )
                )
            return self._finish_active_resume_action(
                plan_id,
                existing,
                target_info,
                timestamp=timestamp,
                context=context,
            )

        base_details = dict(details or {})
        terminal_states = {
            ProgressState.COMPLETED,
            ProgressState.FAILED,
            ProgressState.CANCELLED,
            ProgressState.ABANDONED,
        }
        ineligible = target_info.state in terminal_states or (
            require_waiting
            and (
                target_info.state != ProgressState.WAITING
                or self.operations.is_waiting_on_task_query(target_id)
            )
        )
        if ineligible:
            self._record_plan_action_once(
                plan_id,
                target_id,
                PlanActionType.RESUME_TASK,
                summary,
                context=context,
                status=PlanActionStatus.FAILED,
                reason=reason,
                related_task_id=related_task_id,
                recovery_task_id=recovery_task_id,
                plan_step_id=plan_step_id,
                branch_id=branch_id,
                details={**base_details, "resume_enqueued": False},
                agent_name=agent_name,
                agent_id=agent_id,
                timestamp=timestamp,
            )
            return False

        action = self.record_plan_action(
            target_id,
            PlanActionType.RESUME_TASK,
            summary,
            status=PlanActionStatus.ACTIVE,
            reason=reason,
            related_task_id=related_task_id,
            recovery_task_id=recovery_task_id,
            plan_step_id=plan_step_id,
            branch_id=branch_id,
            details={**base_details, "target_state_count": len(target_info.task.task_state)},
            agent_name=agent_name,
            agent_id=agent_id,
            timestamp=timestamp,
        )
        action = self._require_plan_action(plan, action, context=f"{context}_start")
        if target_info.state != ProgressState.PARTIAL:
            self.operations.update_main_task_state(target_id, ProgressState.PARTIAL, timestamp)
        resumed = self.operations.enqueue_task(target_id, front=True)
        if action is not None:
            self._update_plan_action_status(
                plan_id,
                action.action_id,
                status=PlanActionStatus.COMPLETED if resumed else PlanActionStatus.FAILED,
                details_update={"resume_enqueued": resumed},
                timestamp=timestamp,
                context=f"{context}_finish",
            )
        return resumed

    def _sync_existing_step_task_to_plan(
        self,
        plan: PlanRecord,
        step: PlanStepRecord,
        *,
        step_task_id: str,
        root_task_id: str,
        timestamp: str,
        link_completed: bool = False,
    ) -> None:
        """Finish syncing a follow-up step task created in snapshot state before plan save.

        Never reverts a step from a terminal state (``COMPLETED`` / ``DROPPED``) or points
        ``current_step_task_id`` at a follow-up task that is already finished or archived (F3).
        """
        if step_task_id not in step.step_task_ids:
            followup_info = self.operations.get_task_info(step_task_id)
            followup_still_active = (
                followup_info is not None
                and followup_info.state
                not in {
                    ProgressState.COMPLETED,
                    ProgressState.FAILED,
                    ProgressState.CANCELLED,
                    ProgressState.ABANDONED,
                }
                and not link_completed
            )
            step_already_terminal = step.status in {
                ExecutionPlanItemStatus.COMPLETED,
                ExecutionPlanItemStatus.DROPPED,
            }
            step_has_newer_task = (
                step.current_step_task_id is not None
                and step.current_step_task_id != step_task_id
                and step.current_step_task_id in step.step_task_ids
            )
            step.step_task_ids.append(step_task_id)
            step.attempt_count = max(int(step.attempt_count or 0), len(step.step_task_ids))
            if step.started_at is None:
                first_started = self._first_in_progress_timestamp(step_task_id)
                if first_started is not None:
                    step.started_at = first_started
            if followup_still_active and not step_already_terminal and not step_has_newer_task:
                step.status = ExecutionPlanItemStatus.IN_PROGRESS
                step.status_detail = "Internal manager step task is queued."
                step.current_step_task_id = step_task_id
            step.updated_at = timestamp
            plan.updated_at = timestamp
            plan.related_task_ids = self._related_task_ids_for_plan(plan.plan_id, plan)
            self._require_save_plan(plan, context="plan_step_followup_sync")
        latest = self.get_plan(plan.plan_id) or plan
        if (
            self._find_plan_action(
                latest,
                PlanActionType.PLAN_STEP_STARTED,
                related_task_id=step_task_id,
                plan_step_id=step.step_id,
            )
            is None
        ):
            action = self.record_plan_action(
                root_task_id,
                PlanActionType.PLAN_STEP_STARTED,
                f"Started plan step: {step.title}",
                status=PlanActionStatus.ACTIVE,
                plan_step_id=step.step_id,
                related_task_id=step_task_id,
                user_visible=False,
                details={"step_order": step.order_index},
                agent_name=self.identity.owner_agent_name,
                agent_id=self.identity.owner_agent_id,
                timestamp=timestamp,
            )
            self._require_plan_action(latest, action, context="plan_step_started_sync")

    def _followup_task_exists(self, task_id: str) -> bool:
        """True only when a follow-up task actually exists (active in memory or archived)."""
        if self.operations.get_task_info(task_id) is not None:
            return True
        return self.operations.get_task_from_db(task_id) is not None

    def _drop_orphan_step_link(self, step_task_id: str) -> None:
        self.plan_state.plan_step_task_links.pop(step_task_id, None)
        self.plan_state.task_to_plan_id.pop(step_task_id, None)
        self.objective_state.task_to_objective_id.pop(step_task_id, None)

    def _drop_orphan_recovery_link(self, recovery_task_id: str) -> None:
        self.plan_state.recovery_links.pop(recovery_task_id, None)
        self.plan_state.task_to_plan_id.pop(recovery_task_id, None)
        self.objective_state.task_to_objective_id.pop(recovery_task_id, None)

    def _existing_retry_step_task(
        self,
        plan: PlanRecord,
        target_step: PlanStepRecord,
        link: PlanStepTaskLink,
        timestamp: str,
    ) -> Optional[str]:
        """Return an already-created retry task id for ``link`` (snapshot first, plan second)."""
        prior_ids: set[str] = set()
        later_ids: list[str] = []
        if link.step_task_id in target_step.step_task_ids:
            idx = target_step.step_task_ids.index(link.step_task_id)
            prior_ids = set(target_step.step_task_ids[:idx])
            later_ids = list(target_step.step_task_ids[idx + 1 :])

        for other in list(self.plan_state.plan_step_task_links.values()):
            if (
                other.plan_id != link.plan_id
                or other.step_id != link.step_id
                or other.step_task_id == link.step_task_id
                or other.step_task_id in prior_ids
            ):
                continue
            if link.created_at and other.created_at and other.created_at < link.created_at:
                continue
            if not self._followup_task_exists(other.step_task_id):
                self._drop_orphan_step_link(other.step_task_id)
                continue
            self._sync_existing_step_task_to_plan(
                plan,
                target_step,
                step_task_id=other.step_task_id,
                root_task_id=link.root_task_id,
                timestamp=timestamp,
                link_completed=other.completed_at is not None,
            )
            return other.step_task_id

        if later_ids:
            return later_ids[-1]
        if (
            target_step.current_step_task_id
            and target_step.current_step_task_id != link.step_task_id
            and target_step.current_step_task_id not in prior_ids
        ):
            return target_step.current_step_task_id
        return None

    @staticmethod
    def _is_later_plan_step(target_step: PlanStepRecord, candidate: PlanStepRecord) -> bool:
        return candidate.step_id != target_step.step_id and (
            candidate.order_index > target_step.order_index
            or target_step.step_id in candidate.depends_on_step_ids
        )

    def _existing_next_step_task(
        self,
        plan: PlanRecord,
        target_step: PlanStepRecord,
        link: PlanStepTaskLink,
        timestamp: str,
    ) -> Optional[str]:
        """Return an already-created next-step task id after ``link`` (snapshot first, plan second)."""
        steps_by_id = {step.step_id: step for step in plan.plan_steps}
        for other in list(self.plan_state.plan_step_task_links.values()):
            other_step = steps_by_id.get(other.step_id)
            if (
                other.plan_id != link.plan_id
                or other.step_task_id == link.step_task_id
                or other_step is None
                or not self._is_later_plan_step(target_step, other_step)
            ):
                continue
            if link.created_at and other.created_at and other.created_at < link.created_at:
                continue
            if not self._followup_task_exists(other.step_task_id):
                self._drop_orphan_step_link(other.step_task_id)
                continue
            self._sync_existing_step_task_to_plan(
                plan,
                other_step,
                step_task_id=other.step_task_id,
                root_task_id=link.root_task_id,
                timestamp=timestamp,
                link_completed=other.completed_at is not None,
            )
            return other.step_task_id

        for other_step in plan.plan_steps:
            if not self._is_later_plan_step(target_step, other_step):
                continue
            if other_step.status == ExecutionPlanItemStatus.IN_PROGRESS or other_step.step_task_ids:
                return other_step.current_step_task_id or other_step.step_task_ids[-1]
        return None

    def _existing_step_recovery_task(
        self,
        plan: PlanRecord,
        link: PlanStepTaskLink,
        *,
        timestamp: str,
        agent_name: Optional[str],
        agent_id: Optional[str],
    ) -> Optional[str]:
        """Return an already-created isolated recovery task id for ``link`` (snapshot first, plan second)."""
        for rlink in list(self.plan_state.recovery_links.values()):
            if (
                rlink.original_plan_id == link.plan_id
                and rlink.affected_step_id == link.step_id
                and rlink.affected_subtask_id == link.step_task_id
            ):
                if not self._followup_task_exists(rlink.recovery_task_id):
                    self._drop_orphan_recovery_link(rlink.recovery_task_id)
                    continue
                if (
                    self._find_plan_action(
                        plan,
                        PlanActionType.START_ISOLATED_RECOVERY,
                        recovery_task_id=rlink.recovery_task_id,
                    )
                    is None
                ):
                    action = self.record_plan_action(
                        link.root_task_id,
                        PlanActionType.START_ISOLATED_RECOVERY,
                        f"Started isolated recovery: {rlink.failure_summary}",
                        status=PlanActionStatus.ACTIVE,
                        reason=rlink.failure_type,
                        related_task_id=link.step_task_id,
                        recovery_task_id=rlink.recovery_task_id,
                        plan_step_id=link.step_id,
                        branch_id=rlink.branch_id,
                        user_visible=False,
                        details={
                            "failure_type": rlink.failure_type,
                            "failure_summary": rlink.failure_summary,
                            "affected_step_id": link.step_id,
                            "affected_subtask_id": link.step_task_id,
                            "recovery_task_id": rlink.recovery_task_id,
                            "branch_id": rlink.branch_id,
                            "policy": PlanStepFailurePolicy.START_ISOLATED_RECOVERY.value,
                            "source": "plan_step_failure_policy",
                        },
                        agent_name=agent_name,
                        agent_id=agent_id,
                        timestamp=timestamp,
                    )
                    self._require_plan_action(plan, action, context="isolated_recovery_start_sync")
                return rlink.recovery_task_id

        existing = self._find_plan_action(
            plan,
            PlanActionType.START_ISOLATED_RECOVERY,
            related_task_id=link.step_task_id,
            plan_step_id=link.step_id,
        )
        if existing is not None:
            return existing.recovery_task_id or existing.action_id
        return None

    def _merge_completed_plan_step(
        self,
        *,
        link: PlanStepTaskLink,
        plan: PlanRecord,
        target_step: PlanStepRecord,
        root_info: TaskInfo,
        result_summary: str,
        timestamp: str,
        agent_name: Optional[str],
        agent_id: Optional[str],
    ) -> tuple[bool, bool]:
        """Record a completed plan step and enqueue the next step if runnable."""
        step_task_id = link.step_task_id
        first_started = (
            self._first_in_progress_timestamp(step_task_id)
            if target_step.started_at is None
            else None
        )
        if (
            target_step.status != ExecutionPlanItemStatus.COMPLETED
            or target_step.current_step_task_id == step_task_id
            or target_step.result_summary != result_summary
            or step_task_id not in target_step.step_task_ids
            or target_step.ended_at is None
            or first_started is not None
        ):
            if step_task_id not in target_step.step_task_ids:
                target_step.step_task_ids.append(step_task_id)
                target_step.attempt_count = max(
                    int(target_step.attempt_count or 0), len(target_step.step_task_ids)
                )
            if target_step.started_at is None and first_started is not None:
                target_step.started_at = first_started
            if target_step.ended_at is None:
                target_step.ended_at = timestamp
            target_step.status = ExecutionPlanItemStatus.COMPLETED
            target_step.status_detail = "Internal step task completed."
            target_step.result_summary = result_summary
            target_step.failure_type = None
            target_step.failure_summary = None
            target_step.last_failure_policy = None
            target_step.current_step_task_id = None
            target_step.updated_at = timestamp
            plan.current_focus = target_step.title
            plan.updated_at = timestamp
            self._require_save_plan(plan, context="plan_step_completed")

        if not self._has_root_plan_step_history(
            root_info, step_task_id=step_task_id, step_id=target_step.step_id
        ):
            self.operations.append_history_entry(
                link.root_task_id,
                f"Plan step completed: {target_step.title}. Result: {result_summary}",
                source=TaskHistorySource.SYSTEM,
                entry_type=TaskHistoryType.PLAN_EVENT,
                importance=TaskHistoryImportance.HIGH,
                timestamp=timestamp,
                agent_name=agent_name,
                agent_id=agent_id,
                related_task_id=step_task_id,
                plan_step_id=target_step.step_id,
                tracks_to_plan=True,
                details={"action": "plan_step_result_merged", "terminal_state": ProgressState.COMPLETED.value},
            )
        self._record_plan_action_once(
            link.plan_id,
            link.root_task_id,
            PlanActionType.PLAN_STEP_COMPLETED,
            f"Completed plan step: {target_step.title}",
            context="plan_step_completed_action",
            status=PlanActionStatus.COMPLETED,
            related_task_id=step_task_id,
            plan_step_id=target_step.step_id,
            details={"terminal_state": ProgressState.COMPLETED.value},
            agent_name=agent_name,
            agent_id=agent_id,
            timestamp=timestamp,
        )
        self._record_plan_progress_notice_once(
            link.plan_id,
            link.root_task_id,
            f"Plan milestone completed: {target_step.title}",
            context="plan_step_completed_notice",
            reason="plan_step_completed",
            related_task_id=step_task_id,
            plan_step_id=target_step.step_id,
            details={"terminal_state": ProgressState.COMPLETED.value, "result_summary": result_summary},
            agent_name=agent_name,
            agent_id=agent_id,
            timestamp=timestamp,
        )
        latest_plan = self.get_plan(link.plan_id) or plan
        if self._existing_next_step_task(latest_plan, target_step, link, timestamp) is not None:
            return True, False
        next_step_info = self._enqueue_next_plan_step_task(
            latest_plan, root_task_info=root_info, timestamp=timestamp
        )
        if next_step_info is not None:
            return True, False
        current_plan = self.get_plan(link.plan_id) or latest_plan
        if all(
            step.status in {ExecutionPlanItemStatus.COMPLETED, ExecutionPlanItemStatus.DROPPED}
            for step in current_plan.plan_steps
        ):
            return False, False
        resumed = self._resume_checkpointed_plan_root(
            current_plan,
            root_info,
            timestamp,
            step_task_id=step_task_id,
            plan_step_id=target_step.step_id,
            reason="plan_step_checkpoint_resume",
            agent_name=agent_name,
            agent_id=agent_id,
        )
        return False, resumed

    def _resolve_plan_step_failure_decision(
        self,
        *,
        plan: PlanRecord,
        target_step: PlanStepRecord,
        step_info: TaskInfo,
        terminal_state: ProgressState,
        result_summary: str,
    ) -> tuple[str, PlanStepFailurePolicy]:
        existing = self._find_plan_action(
            plan,
            PlanActionType.RECORD_FAILURE,
            related_task_id=step_info.task.task_id,
            plan_step_id=target_step.step_id,
        )
        if existing is not None:
            details = existing.details or {}
            failure_type = str(
                details.get("failure_type")
                or existing.reason
                or self._classify_plan_step_failure(step_info.task, terminal_state, result_summary)
            )
            raw_policy = details.get("failure_policy")
            policy = (
                PlanStepFailurePolicy(raw_policy)
                if raw_policy
                else self._resolve_plan_step_failure_policy(
                    failure_type=failure_type, target_step=target_step
                )
            )
            return failure_type, policy
        failure_type = self._classify_plan_step_failure(step_info.task, terminal_state, result_summary)
        policy = self._resolve_plan_step_failure_policy(
            failure_type=failure_type, target_step=target_step
        )
        return failure_type, policy

    def _merge_failed_plan_step(
        self,
        *,
        link: PlanStepTaskLink,
        plan: PlanRecord,
        target_step: PlanStepRecord,
        step_info: TaskInfo,
        root_info: TaskInfo,
        terminal_state: ProgressState,
        result_summary: str,
        timestamp: str,
        agent_name: Optional[str],
        agent_id: Optional[str],
    ) -> tuple[PlanStepFailurePolicy, bool, bool, bool]:
        """Record a failed/cancelled plan step and apply its failure policy idempotently."""
        step_task_id = link.step_task_id
        failure_type, selected_policy = self._resolve_plan_step_failure_decision(
            plan=plan,
            target_step=target_step,
            step_info=step_info,
            terminal_state=terminal_state,
            result_summary=result_summary,
        )
        existing_retry_id = (
            self._existing_retry_step_task(plan, target_step, link, timestamp)
            if selected_policy == PlanStepFailurePolicy.RETRY_STEP
            else None
        )
        existing_recovery_id = (
            self._existing_step_recovery_task(
                plan, link, timestamp=timestamp, agent_name=agent_name, agent_id=agent_id
            )
            if selected_policy == PlanStepFailurePolicy.START_ISOLATED_RECOVERY
            else None
        )
        existing_resume = self._find_plan_action(
            plan,
            PlanActionType.RESUME_TASK,
            related_task_id=step_task_id,
            plan_step_id=target_step.step_id,
        )
        step_moved_on = (
            target_step.current_step_task_id is not None
            and target_step.current_step_task_id != step_task_id
        )
        step_already_terminal = target_step.status in {
            ExecutionPlanItemStatus.COMPLETED,
            ExecutionPlanItemStatus.DROPPED,
        }
        if (
            existing_retry_id is None
            and existing_recovery_id is None
            and existing_resume is None
            and not step_moved_on
            and not step_already_terminal
            and (
                target_step.status != ExecutionPlanItemStatus.BLOCKED
                or target_step.current_step_task_id == step_task_id
                or target_step.last_failure_policy != selected_policy
                or step_task_id not in target_step.step_task_ids
            )
        ):
            if step_task_id not in target_step.step_task_ids:
                target_step.step_task_ids.append(step_task_id)
                target_step.attempt_count = max(
                    int(target_step.attempt_count or 0), len(target_step.step_task_ids)
                )
            if target_step.started_at is None:
                first_started = self._first_in_progress_timestamp(step_task_id)
                if first_started is not None:
                    target_step.started_at = first_started
            target_step.status = ExecutionPlanItemStatus.BLOCKED
            target_step.status_detail = f"Internal step task ended in {terminal_state.value}."
            target_step.result_summary = result_summary
            target_step.failure_type = failure_type
            target_step.failure_summary = result_summary
            target_step.last_failure_policy = selected_policy
            target_step.current_step_task_id = None
            target_step.updated_at = timestamp
            plan.current_focus = target_step.title
            plan.updated_at = timestamp
            self._require_save_plan(plan, context="plan_step_failed")

        if not self._has_root_plan_step_history(
            root_info, step_task_id=step_task_id, step_id=target_step.step_id
        ):
            self.operations.append_history_entry(
                link.root_task_id,
                f"Plan step failed: {target_step.title}. Failure type: {failure_type}. Result: {result_summary}",
                source=TaskHistorySource.SYSTEM,
                entry_type=TaskHistoryType.PLAN_EVENT,
                importance=TaskHistoryImportance.HIGH,
                timestamp=timestamp,
                agent_name=agent_name,
                agent_id=agent_id,
                related_task_id=step_task_id,
                plan_step_id=target_step.step_id,
                tracks_to_plan=True,
                details={
                    "action": "plan_step_result_merged",
                    "terminal_state": terminal_state.value,
                    "failure_type": failure_type,
                    "failure_policy": selected_policy.value,
                },
            )
        self._record_plan_action_once(
            link.plan_id,
            link.root_task_id,
            PlanActionType.PLAN_STEP_COMPLETED,
            f"Failed plan step: {target_step.title}",
            context="plan_step_failed_action",
            status=PlanActionStatus.FAILED,
            reason=failure_type,
            related_task_id=step_task_id,
            plan_step_id=target_step.step_id,
            details={"terminal_state": terminal_state.value, "failure_type": failure_type},
            agent_name=agent_name,
            agent_id=agent_id,
            timestamp=timestamp,
        )
        self._record_plan_action_once(
            link.plan_id,
            link.root_task_id,
            PlanActionType.RECORD_FAILURE,
            f"Plan step failure policy selected: {selected_policy.value}",
            context="plan_step_record_failure",
            status=PlanActionStatus.RECORDED,
            reason=failure_type,
            related_task_id=step_task_id,
            plan_step_id=target_step.step_id,
            details={
                "terminal_state": terminal_state.value,
                "failure_type": failure_type,
                "failure_summary": result_summary,
                "failure_policy": selected_policy.value,
                "attempt_count": target_step.attempt_count,
                "max_attempts": target_step.max_attempts,
            },
            agent_name=agent_name,
            agent_id=agent_id,
            timestamp=timestamp,
        )
        self._record_plan_progress_notice_once(
            link.plan_id,
            link.root_task_id,
            f"Plan milestone failed: {target_step.title}. Failure type: {failure_type}. Next action: {selected_policy.value}.",
            context="plan_step_failed_notice",
            reason=failure_type,
            related_task_id=step_task_id,
            plan_step_id=target_step.step_id,
            details={
                "terminal_state": terminal_state.value,
                "failure_type": failure_type,
                "failure_policy": selected_policy.value,
                "attempt_count": target_step.attempt_count,
                "max_attempts": target_step.max_attempts,
            },
            agent_name=agent_name,
            agent_id=agent_id,
            timestamp=timestamp,
        )

        if selected_policy == PlanStepFailurePolicy.RETRY_STEP:
            if existing_retry_id is not None:
                return selected_policy, True, False, False
            latest_plan = self.get_plan(link.plan_id) or plan
            retry_step = next(
                (step for step in latest_plan.plan_steps if step.step_id == link.step_id), target_step
            )
            retry_step.status = ExecutionPlanItemStatus.PLANNED
            retry_step.status_detail = f"Retrying after {failure_type}."
            retry_step.current_step_task_id = None
            retry_step.updated_at = timestamp
            latest_plan.updated_at = timestamp
            self._require_save_plan(latest_plan, context="plan_step_retry_reset")
            if root_info.state != ProgressState.WAITING:
                self.operations.update_main_task_state(link.root_task_id, ProgressState.WAITING, timestamp)
            next_info = self._enqueue_plan_step_task(
                latest_plan, retry_step, root_task_info=root_info, timestamp=timestamp
            )
            return selected_policy, next_info is not None, False, False

        if selected_policy == PlanStepFailurePolicy.START_ISOLATED_RECOVERY:
            if existing_recovery_id is not None:
                return selected_policy, False, True, False
            latest_plan = self.get_plan(link.plan_id) or plan
            existing_fallback_resume = self._find_plan_action(
                latest_plan,
                PlanActionType.RESUME_TASK,
                related_task_id=step_task_id,
                plan_step_id=target_step.step_id,
                reason="isolated_recovery_start_failed",
            )
            if existing_fallback_resume is None:
                if root_info.state != ProgressState.WAITING:
                    self.operations.update_main_task_state(link.root_task_id, ProgressState.WAITING, timestamp)
                recovery_info = self._start_isolated_recovery_for_plan_step_failure(
                    root_info=root_info,
                    step_info=step_info,
                    plan=latest_plan,
                    target_step=target_step,
                    failure_type=failure_type,
                    result_summary=result_summary,
                    timestamp=timestamp,
                    agent_name=agent_name,
                    agent_id=agent_id,
                )
                if recovery_info is not None:
                    return selected_policy, False, True, False
            resumed = self._resume_task_once(
                link.plan_id,
                root_info,
                "Root task queued to replan because isolated recovery could not be started.",
                reason="isolated_recovery_start_failed",
                context="plan_step_recovery_fallback_resume",
                timestamp=timestamp,
                related_task_id=step_task_id,
                plan_step_id=target_step.step_id,
                details={"failure_type": failure_type},
                agent_name=agent_name,
                agent_id=agent_id,
            )
            return selected_policy, False, False, resumed

        resumed = self._resume_task_once(
            link.plan_id,
            root_info,
            "Root task queued to replan after a failed runtime plan step.",
            reason="plan_step_needs_replanning",
            context="plan_step_replan_resume",
            timestamp=timestamp,
            related_task_id=step_task_id,
            plan_step_id=target_step.step_id,
            details={"failure_type": failure_type},
            agent_name=agent_name,
            agent_id=agent_id,
        )
        return selected_policy, False, False, resumed

    def merge_plan_step_result_and_continue(
        self,
        step_task_id: str,
        terminal_state: ProgressState,
        timestamp: str,
        *,
        agent_name: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        link = self.plan_state.plan_step_task_links.get(step_task_id)
        if link is None or link.completed_at is not None or link.status != "active":
            return None
        with self.plan_step_lock(task_id=link.root_task_id, plan_id=link.plan_id):
            return self._merge_plan_step_result_and_continue_locked(
                link=link,
                step_task_id=step_task_id,
                terminal_state=terminal_state,
                timestamp=timestamp,
                agent_name=agent_name,
                agent_id=agent_id,
            )

    def _merge_plan_step_result_and_continue_locked(
        self,
        *,
        link: PlanStepTaskLink,
        step_task_id: str,
        terminal_state: ProgressState,
        timestamp: str,
        agent_name: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        if link.completed_at is not None or link.status != "active":
            return None
        step_info = self.operations.get_task_info(step_task_id)
        if step_info is None:
            self._logger.warning("Cannot merge plan-step task %s because it is no longer active.", step_task_id)
            return None
        root_info = self.operations.get_task_info(link.root_task_id)
        plan = self.get_plan(link.plan_id)
        if root_info is None or plan is None:
            self._commit_plan_step_link(link, "skipped_missing_root_or_plan", timestamp)
            return {"step_task_id": step_task_id, "merge_status": link.status}

        target_step = next((step for step in plan.plan_steps if step.step_id == link.step_id), None)
        if target_step is None:
            self._commit_plan_step_link(link, "skipped_missing_step", timestamp)
            return {"step_task_id": step_task_id, "merge_status": link.status}

        result_summary = self._build_plan_step_result_summary(step_info.task, terminal_state)
        if "objective_work_session_yield" in list(getattr(step_info.task, "errors", None) or []):
            existing_yield_resume = self._find_plan_action(
                plan,
                PlanActionType.RESUME_TASK,
                related_task_id=step_task_id,
                plan_step_id=target_step.step_id,
            )
            step_moved_on = (
                target_step.current_step_task_id is not None
                and target_step.current_step_task_id != step_task_id
            ) or target_step.status in {
                ExecutionPlanItemStatus.COMPLETED,
                ExecutionPlanItemStatus.DROPPED,
            }
            if (
                existing_yield_resume is None
                and not step_moved_on
                and (
                    target_step.status != ExecutionPlanItemStatus.PLANNED
                    or target_step.current_step_task_id == step_task_id
                )
            ):
                target_step.status = ExecutionPlanItemStatus.PLANNED
                target_step.status_detail = "Checkpointed at the bounded Objective work-session boundary."
                target_step.current_step_task_id = None
                target_step.failure_type = None
                target_step.failure_summary = None
                target_step.last_failure_policy = None
                target_step.updated_at = timestamp
                plan.current_focus = target_step.title
                plan.updated_at = timestamp
                self._require_save_plan(plan, context="plan_step_yield")
            resumed = self._resume_checkpointed_plan_root(
                plan,
                root_info,
                timestamp,
                step_task_id=step_task_id,
                plan_step_id=target_step.step_id,
                reason="plan_step_checkpoint_yield",
                agent_name=agent_name,
                agent_id=agent_id,
            )
            self._commit_plan_step_link(link, "checkpointed_for_next_work_session", timestamp)
            return {
                "step_task_id": step_task_id,
                "merge_status": link.status,
                "plan_id": plan.plan_id,
                "plan_step_id": target_step.step_id,
                "resumed_root": resumed,
            }

        recovery_task_started = False
        selected_policy: Optional[PlanStepFailurePolicy] = None
        if terminal_state == ProgressState.COMPLETED:
            final_link_status = "completed"
            next_step_enqueued, resumed = self._merge_completed_plan_step(
                link=link,
                plan=plan,
                target_step=target_step,
                root_info=root_info,
                result_summary=result_summary,
                timestamp=timestamp,
                agent_name=agent_name,
                agent_id=agent_id,
            )
        else:
            final_link_status = terminal_state.value
            selected_policy, next_step_enqueued, recovery_task_started, resumed = (
                self._merge_failed_plan_step(
                    link=link,
                    plan=plan,
                    target_step=target_step,
                    step_info=step_info,
                    root_info=root_info,
                    terminal_state=terminal_state,
                    result_summary=result_summary,
                    timestamp=timestamp,
                    agent_name=agent_name,
                    agent_id=agent_id,
                )
            )

        latest_terminal_plan = self.get_plan(link.plan_id) or plan
        all_terminal = all(
            step.status in {ExecutionPlanItemStatus.COMPLETED, ExecutionPlanItemStatus.DROPPED}
            for step in latest_terminal_plan.plan_steps
        )
        if all_terminal and latest_terminal_plan.active_execution_task_id is not None:
            latest_terminal_plan.active_execution_task_id = None
            latest_terminal_plan.updated_at = timestamp
            self._require_save_plan(latest_terminal_plan, context="plan_steps_terminal_clear")
        if terminal_state == ProgressState.COMPLETED and not next_step_enqueued and all_terminal:
            self._record_plan_progress_notice_once(
                link.plan_id,
                link.root_task_id,
                "All runtime plan milestones are complete. Preparing the final response.",
                context="plan_steps_terminal_notice",
                reason="plan_steps_terminal",
                related_task_id=step_task_id,
                plan_step_id=target_step.step_id,
                details={"all_steps_terminal": True},
                agent_name=agent_name,
                agent_id=agent_id,
                timestamp=timestamp,
            )
            resumed = self._resume_task_once(
                link.plan_id,
                root_info,
                "Root task queued to continue after runtime plan-step execution.",
                reason="plan_steps_terminal",
                context="plan_steps_terminal_resume",
                timestamp=timestamp,
                related_task_id=step_task_id,
                plan_step_id=target_step.step_id,
                details={"all_steps_terminal": all_terminal},
                agent_name=agent_name,
                agent_id=agent_id,
            )

        self._commit_plan_step_link(link, final_link_status, timestamp)
        return {
            "step_task_id": step_task_id,
            "root_task_id": link.root_task_id,
            "plan_id": link.plan_id,
            "terminal_state": terminal_state.value,
            "merge_status": link.status,
            "next_step_enqueued": next_step_enqueued,
            "recovery_task_started": recovery_task_started,
            "root_resumed": resumed,
            "failure_policy": selected_policy.value if selected_policy else None,
        }

    def set_recovery_checkpoint_schedule_id(
        self,
        recovery_task_id: str,
        checkpoint_schedule_id: str,
    ) -> bool:
        link = self.plan_state.recovery_links.get(recovery_task_id)
        if link is None:
            return False
        link.checkpoint_schedule_id = checkpoint_schedule_id
        self.operations.persist_runtime_state()
        return True

    @staticmethod
    def _compact_answer_text(answer: Any, *, max_chars: int = 1800) -> str:
        if answer is None:
            return ""
        if isinstance(answer, TaskAnswer):
            text = answer.answer
        else:
            text = str(answer)
        text = " ".join(text.split())
        if len(text) > max_chars:
            return text[: max_chars - 3].rstrip() + "..."
        return text

    def _build_recovery_result_summary(self, recovery_task: Task, terminal_state: ProgressState) -> str:
        answer_text = self._compact_answer_text(getattr(recovery_task, "answer", None))
        errors = list(getattr(recovery_task, "errors", None) or [])
        if terminal_state == ProgressState.COMPLETED and answer_text:
            return answer_text
        if terminal_state == ProgressState.COMPLETED:
            return "Recovery completed without a textual recommendation."
        if errors:
            compact_errors = " ".join(str(error).strip() for error in errors if str(error).strip())
            if len(compact_errors) > 1800:
                compact_errors = compact_errors[:1797].rstrip() + "..."
            return f"Recovery ended in {terminal_state.value}: {compact_errors}"
        return f"Recovery ended in {terminal_state.value} without additional detail."

    def _mark_recovery_start_action_terminal(
        self,
        link: RecoveryTaskLink,
        status: PlanActionStatus,
        timestamp: str,
    ) -> None:
        plan = self.get_plan(link.original_plan_id)
        if plan is None:
            return
        changed = False
        for action in plan.plan_actions:
            if (
                action.action_type == PlanActionType.START_ISOLATED_RECOVERY
                and action.recovery_task_id == link.recovery_task_id
                and action.status == PlanActionStatus.ACTIVE
            ):
                action.status = status
                action.updated_at = timestamp
                changed = True
        if not changed:
            return
        plan.updated_at = timestamp
        try:
            self.plan_repository.save_plan(plan)
        except Exception as exc:
            self._logger.error("Failed to update recovery start action status for %s: %s", link.recovery_task_id, exc)
            raise

    def merge_recovery_result_and_resume_original(
        self,
        recovery_task_id: str,
        terminal_state: ProgressState,
        timestamp: str,
        *,
        agent_name: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Merge a completed isolated recovery result back into the original task.

        The merge stores raw linkage only in runtime-owned metadata/action
        details. Prompt-visible history receives a compact semantic summary.
        """
        link = self.plan_state.recovery_links.get(recovery_task_id)
        if link is None or link.merged_at is not None or link.merge_status != "pending":
            return None

        recovery_info = self.operations.get_task_info(recovery_task_id)
        if recovery_info is None:
            self._logger.warning("Cannot merge recovery task %s because it is no longer active.", recovery_task_id)
            return None

        original_info = self.operations.get_task_info(link.original_task_id)
        original_is_active = original_info is not None
        original_waiting_on_user = bool(
            original_is_active and self.operations.is_waiting_on_task_query(link.original_task_id)
        )
        plan = self.get_plan(link.original_plan_id)
        existing_ready = self._find_plan_action(
            plan,
            PlanActionType.RECOVERY_RESULT_READY,
            recovery_task_id=recovery_task_id,
        )
        if existing_ready is not None:
            details = dict(existing_ready.details or {})
            merge_status = str(details.get("merge_status") or "merged_not_resumed")
            result_summary = str(
                details.get("result_summary")
                or self._build_recovery_result_summary(recovery_info.task, terminal_state)
            )
            action = existing_ready
            # Resume decision comes from the stored merge_status plus the keyed
            # RESUME_TASK action (checked inside _resume_task_once), never from
            # the original task's current state alone.
            should_resume = bool(
                merge_status == "merged_resumed" and original_info is not None
            )
        else:
            original_can_resume = bool(
                original_info is not None
                and original_info.state == ProgressState.WAITING
                and not original_waiting_on_user
            )
            result_summary = self._build_recovery_result_summary(recovery_info.task, terminal_state)
            merge_status = "merged_resumed" if original_can_resume else "merged_not_resumed"
            skip_reason = None
            if not original_is_active:
                merge_status = "skipped_original_not_active"
                skip_reason = "original_task_not_active"
            elif original_waiting_on_user:
                merge_status = "merged_waiting_on_user"
                skip_reason = "original_task_waiting_on_user"
            elif original_info and original_info.state != ProgressState.WAITING:
                skip_reason = f"original_task_state_{original_info.state.value}"

            details = {
                "merge_status": merge_status,
                "terminal_state": terminal_state.value,
                "recovery_task_id": recovery_task_id,
                "original_task_id": link.original_task_id,
                "original_plan_id": link.original_plan_id,
                "branch_id": link.branch_id,
                "failure_type": link.failure_type,
                "failure_summary": link.failure_summary,
                "affected_step_id": link.affected_step_id,
                "affected_subtask_id": link.affected_subtask_id,
                "checkpoint_schedule_id": link.checkpoint_schedule_id,
                "result_summary": result_summary,
                "skip_reason": skip_reason,
            }
            action = self.record_plan_action(
                link.original_task_id,
                PlanActionType.RECOVERY_RESULT_READY,
                "Isolated recovery produced a compact result for the original task.",
                status=PlanActionStatus.COMPLETED if terminal_state == ProgressState.COMPLETED else PlanActionStatus.FAILED,
                reason=link.failure_type,
                related_task_id=link.affected_subtask_id,
                recovery_task_id=recovery_task_id,
                plan_step_id=link.affected_step_id,
                branch_id=link.branch_id,
                user_visible=False,
                details=details,
                agent_name=agent_name,
                agent_id=agent_id,
                timestamp=timestamp,
            )
            self._require_plan_action(plan, action, context="recovery_result_ready")
            should_resume = original_can_resume

        if terminal_state == ProgressState.COMPLETED:
            history_summary = f"Isolated recovery completed. Recovery guidance: {result_summary}"
        else:
            history_summary = f"Isolated recovery did not complete cleanly. Recovery guidance: {result_summary}"

        self._mark_recovery_start_action_terminal(
            link,
            PlanActionStatus.COMPLETED if terminal_state == ProgressState.COMPLETED else PlanActionStatus.FAILED,
            timestamp,
        )

        if original_info is not None and not self._has_original_recovery_history(
            original_info, recovery_task_id=recovery_task_id
        ):
            self.operations.append_history_entry(
                link.original_task_id,
                history_summary,
                source=TaskHistorySource.SYSTEM,
                entry_type=TaskHistoryType.PLAN_EVENT,
                importance=TaskHistoryImportance.HIGH,
                timestamp=timestamp,
                agent_name=agent_name,
                agent_id=agent_id,
                tracks_to_plan=True,
                details={"action": "recovery_result_merged", **details},
            )

        resumed = False
        if should_resume and original_info is not None:
            resumed = self._resume_task_once(
                link.original_plan_id,
                original_info,
                "Original task queued to continue from the isolated recovery result.",
                reason="isolated_recovery_result_ready",
                context="recovery_resume_task",
                timestamp=timestamp,
                related_task_id=link.affected_subtask_id,
                recovery_task_id=recovery_task_id,
                plan_step_id=link.affected_step_id,
                branch_id=link.branch_id,
                details=details,
                agent_name=agent_name,
                agent_id=agent_id,
                require_waiting=True,
            )

        self._commit_recovery_link(link, "resumed" if resumed else merge_status, timestamp)
        self._logger.info(
            "Merged isolated recovery result. original_active=%s resumed=%s merge_status=%s",
            original_is_active,
            resumed,
            link.merge_status,
        )
        return {
            "recovery_task_id": recovery_task_id,
            "original_task_id": link.original_task_id,
            "plan_id": link.original_plan_id,
            "terminal_state": terminal_state.value,
            "merge_status": link.merge_status,
            "resumed": resumed,
            "plan_action_id": action.action_id if action else None,
        }

    @staticmethod
    def _build_isolated_recovery_problem_statement(
        *,
        original_task_id: str,
        failure_type: str,
        failure_summary: str,
        recovery_brief: str,
        initial_recovery_context: Optional[str] = None,
        affected_step_id: Optional[str] = None,
        affected_subtask_id: Optional[str] = None,
        branch_id: Optional[str] = None,
    ) -> str:
        lines = [
            "Isolated recovery task.",
            "",
            "Use only this compact recovery brief.",
            "Do not assume the full original task context is available.",
            "Investigate the failure, identify a practical recovery path, and return a concise result.",
            "Runtime-owned metadata links this recovery to the original task; do not ask for or infer transport, task, conversation, or plan identifiers.",
            "",
            f"Failure type: {failure_type}",
            f"Failure summary: {failure_summary}",
        ]
        if initial_recovery_context and initial_recovery_context.strip():
            lines.extend(
                [
                    "",
                    "Initial sanitized recovery context:",
                    initial_recovery_context.strip(),
                ]
            )
        lines.extend(["", "Recovery brief:", recovery_brief.strip()])
        return "\n".join(lines)

    def _isolated_recovery_origin(self, original_task_id: str) -> Optional[tuple[TaskInfo, str]]:
        """The active original task and its plan id, or None (logged) when recovery cannot start.

        The recovery task works for the original task's person, recorded at its
        admission (``TaskInfo.owner_person_id``), so the original must be active.
        """
        original_plan_id = self.get_task_plan_id(original_task_id)
        if not original_plan_id:
            self._logger.warning("Cannot start isolated recovery for task %s without a manager plan.", original_task_id)
            return None
        original_info = self.operations.get_task_info(original_task_id)
        if original_info is None:
            self._logger.warning(
                "Cannot start isolated recovery for a task that is not active. "
                "event=isolated_recovery_original_inactive original_task_id=%s",
                original_task_id,
            )
            return None
        return original_info, original_plan_id

    def start_isolated_recovery_task(
        self,
        original_task_id: str,
        *,
        failure_type: str,
        failure_summary: str,
        recovery_brief: str,
        initial_recovery_context: Optional[str] = None,
        header: MessageHeader,
        meta: MessageMeta,
        affected_step_id: Optional[str] = None,
        affected_subtask_id: Optional[str] = None,
        recovery_task_id: Optional[str] = None,
        branch_id: Optional[str] = None,
        notify_user: bool = True,
        details: Optional[Dict[str, Any]] = None,
        agent_name: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> Optional[TaskInfo]:
        """
        Queue a fresh-context manager recovery task linked through local plan state.

        The recovery task remains a normal transport `Task` payload. Correlation to
        the original work is kept in manager-owned plan sidecar state and
        `PlanActionRecord`, not by embedding `plan_id` in the task.
        """
        if not self.operations.plans_enabled():
            self._logger.info("Ignoring isolated recovery request because first-class plans are manager-only.")
            return None
        if not failure_type or not failure_type.strip():
            raise ValueError("failure_type is required.")
        if not failure_summary or not failure_summary.strip():
            raise ValueError("failure_summary is required.")
        if not recovery_brief or not recovery_brief.strip():
            raise ValueError("recovery_brief is required.")

        origin = self._isolated_recovery_origin(original_task_id)
        if origin is None:
            return None
        original_info, original_plan_id = origin

        recovery_task_id = recovery_task_id or new_id("recovery_task")
        branch_id = branch_id or new_id("recovery_branch")
        if recovery_task_id in self.task_state.tasks:
            self._logger.warning("Cannot start isolated recovery task %s because it already exists.", recovery_task_id)
            return None

        now_ts = datetime.now(timezone.utc).isoformat()
        recovery_link = RecoveryTaskLink(
            original_task_id=original_task_id,
            original_plan_id=original_plan_id,
            recovery_task_id=recovery_task_id,
            branch_id=branch_id,
            failure_type=failure_type.strip(),
            failure_summary=failure_summary.strip(),
            affected_step_id=affected_step_id or None,
            affected_subtask_id=affected_subtask_id or None,
            created_at=now_ts,
        )
        recovery_task = Task(
            task_id=recovery_task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement=self._build_isolated_recovery_problem_statement(
                original_task_id=original_task_id,
                failure_type=failure_type.strip(),
                failure_summary=failure_summary.strip(),
                recovery_brief=recovery_brief.strip(),
                initial_recovery_context=initial_recovery_context,
                affected_step_id=affected_step_id,
                affected_subtask_id=affected_subtask_id,
                branch_id=branch_id,
            ),
        )
        self.plan_state.task_to_plan_id[recovery_task_id] = original_plan_id
        original_objective_id = self.operations.get_task_objective_id(original_task_id)
        if original_objective_id:
            self.objective_state.task_to_objective_id[recovery_task_id] = original_objective_id
            meta.objective_id = original_objective_id
        self.plan_state.recovery_links[recovery_task_id] = recovery_link
        try:
            added = bool(
                self.operations.add_task(
                    recovery_task, header, meta, owner_person_id=original_info.owner_person_id
                )
            )
        except Exception:
            self.plan_state.task_to_plan_id.pop(recovery_task_id, None)
            self.objective_state.task_to_objective_id.pop(recovery_task_id, None)
            self.plan_state.recovery_links.pop(recovery_task_id, None)
            raise
        if not added:
            self.plan_state.task_to_plan_id.pop(recovery_task_id, None)
            self.objective_state.task_to_objective_id.pop(recovery_task_id, None)
            self.plan_state.recovery_links.pop(recovery_task_id, None)
            return None
        task_info = self.operations.get_task_info(recovery_task_id)
        if task_info is None:
            self.plan_state.task_to_plan_id.pop(recovery_task_id, None)
            self.objective_state.task_to_objective_id.pop(recovery_task_id, None)
            self.plan_state.recovery_links.pop(recovery_task_id, None)
            return None

        action_details = {
            "failure_type": failure_type.strip(),
            "failure_summary": failure_summary.strip(),
            "initial_recovery_context_included": bool(initial_recovery_context and initial_recovery_context.strip()),
            "affected_step_id": affected_step_id,
            "affected_subtask_id": affected_subtask_id,
            "recovery_task_id": recovery_task_id,
            "branch_id": branch_id,
            "notify_user": bool(notify_user),
            **(details or {}),
        }
        plan = self.get_plan(original_plan_id)
        start_action = self.record_plan_action(
            original_task_id,
            PlanActionType.START_ISOLATED_RECOVERY,
            f"Started isolated recovery: {failure_summary.strip()}",
            status=PlanActionStatus.ACTIVE,
            reason=failure_type.strip(),
            related_task_id=affected_subtask_id or recovery_task_id,
            recovery_task_id=recovery_task_id,
            plan_step_id=affected_step_id,
            branch_id=branch_id,
            user_visible=bool(notify_user),
            details=action_details,
            agent_name=agent_name,
            agent_id=agent_id,
        )
        self._require_plan_action(plan, start_action, context="start_isolated_recovery_action")
        if notify_user:
            notice = (
                f"The task hit `{failure_type.strip()}` during execution. "
                "I am starting isolated recovery with a compact recovery brief so "
                "the original task context does not keep growing. You can ask me to stop and return partial "
                "findings at any time."
            )
            notice_action = self.record_plan_action(
                original_task_id,
                PlanActionType.USER_NOTICE,
                notice,
                status=PlanActionStatus.COMPLETED,
                reason=failure_type.strip(),
                related_task_id=affected_subtask_id or recovery_task_id,
                recovery_task_id=recovery_task_id,
                plan_step_id=affected_step_id,
                branch_id=branch_id,
                user_visible=True,
                details={
                    "failure_type": failure_type.strip(),
                    "failure_summary": failure_summary.strip(),
                    "recovery_task_id": recovery_task_id,
                    "notice_type": "isolated_recovery_started",
                },
                agent_name=agent_name,
                agent_id=agent_id,
            )
            self._require_plan_action(plan, notice_action, context="start_isolated_recovery_notice")
        self.operations.append_history_entry(
            recovery_task_id,
            "Isolated recovery task linked to the original task through runtime metadata.",
            entry_type=TaskHistoryType.PLAN_EVENT,
            importance=TaskHistoryImportance.HIGH,
            agent_name=agent_name,
            agent_id=agent_id,
            related_task_id=original_task_id,
            plan_step_id=affected_step_id,
            tracks_to_plan=True,
            details={
                "action": "isolated_recovery_task_created",
                "original_task_id": original_task_id,
                "branch_id": branch_id,
                "failure_type": failure_type.strip(),
            },
        )
        self._sync_plan_from_task(recovery_task_id, create=False)
        self.operations.persist_runtime_state()
        return task_info

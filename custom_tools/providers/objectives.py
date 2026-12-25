"""The team lead's Objective tools (catalog tool ``fn:objectives``).

``objectives``, ``objective_work_sessions`` and ``objective_work_profiles``
group related functions under an ``action`` argument to keep model requests
within providers' tool-count limits. The catalog records the level required
by each action, while grants cover the whole tool; blocks may stop one
action. Each tool checks which inputs its action takes
(``custom_tools.action_inputs``). Status changes use fresh records and the
shared lifecycle operation (``custom_agents.objective_lifecycle``), including
linked schedules and heartbeat items.

Versions: reading or listing an Objective returns its ``version``
(``objective_version``, the fields an agent decides on). The ``objectives``
tool's changes (``update_progress``, ``update_status``) require it as
``expected_version`` and are refused with ``changed_since_read`` when the
Objective's definition or success criteria changed since the agent read it.
Progress, focus and lifecycle status are outside that version; each change
updates only its own fields on the stored row, under current lifecycle rules.
Starting or recording work on
an Objective (continuation tasks, plan execution, work sessions, linking a
schedule or heartbeat item) only adds to its bookkeeping, which merges into
the stored record, so those tools take no version. Functions with many inputs of their
own stay separate: ``create_objective``,
``start_objective_task``, ``propose_objective_work_profile``,
``record_objective_work_checkpoint``, ``activate_plan_execution`` and
``start_isolated_recovery``. The work-session and profile tools live in
``custom_tools.providers.objective_work``; this module's provider lists them.
"""

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import partial
from types import SimpleNamespace
from typing import Any, Dict, List, Literal, Optional

from strands import tool

from access_control.ownership import PRIVATE_READ, PRIVATE_UPDATE
from storage.schedule_permits import ScheduleMutationOperation, is_system_managed_schedule
from custom_agents.heartbeat_store import HeartbeatStore
from custom_agents.objective_lifecycle import (
    LinkSwitchResult,
    ObjectiveLifecycleOutcome,
    ObjectiveStatusChange,
    apply_objective_lifecycle,
)
from custom_agents.task_manager_objectives import (
    ObjectiveReadFailed,
    ObjectiveSaveFailed,
    ObjectiveStepDateSnapshotSaveFailed,
    _UNSET,
)
from custom_agents.schedule_store import (
    schedule_claim_scope_for_agent,
)
from custom_messages.contracts.control_v1 import OBJECTIVE_PART_POLICY, OBJECTIVE_PART_RECORD
from custom_messages.contracts.routing_v1 import MessageHeader
from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.records.objectives import (
    ObjectiveHeartbeatLink,
    ObjectiveRecord,
    ObjectiveScheduleLink,
    objective_version,
)
from custom_messages.enums import (
    MessageMetaType,
    ObjectiveHealthDisposition,
    ObjectiveStatus,
    PlanActionType,
    PlanStatus,
    RequesterType,
    ScheduleManagementClass,
    SystemScheduleKind,
)
from custom_tools.action_inputs import actions, input_refusal
from ua_kernel.provider_contract import ToolProvider
from custom_tools.tool_results import failed
from custom_tools.providers.objective_work import (
    objective_work_profiles,
    objective_work_sessions,
    propose_objective_work_profile,
)
from custom_tools.runtime_context import (
    bound_task_id,
    get_agent_ref,
)
from id_generation import (
    new_id,
)
from custom_agents.change_writers import agent_change_writer
from storage.change_ledger import ChangeRefused
from storage.heartbeat_changes import HeartbeatWriter
from storage.objective_changes import ObjectiveWriter
from storage.objective_repository import ObjectiveLifecycleLockTimeout
from storage.schedule_changes import ScheduleWriter



from custom_agents.pending_work_runtime import wake_scheduler
from custom_tools.providers._runtime import (
    _get_current_task_info,
    _link_to_objective,
    _named_task_refusal,
    _new_conversation_id,
    _objective_in_view,
    _objective_view,
    _require_manager_tool,
    _resolve_objective_id_for_tool,
    _schedule_store,
    _task_person,
    _UnverifiedTask,
)
from custom_tools.providers.diagnostics import (
    _build_initial_recovery_context,
    _coerce_tool_bool,
    _parse_json_list,
    _parse_objective_completion_policy,
    _parse_objective_horizon,
    _parse_objective_horizon_list,
    _parse_objective_priority,
    _parse_objective_status,
    _parse_objective_status_list,
    _parse_plan_action_status,
    _parse_plan_action_type,
    _parse_plan_item_status,
    _parse_unknown_status,
)
from custom_tools.providers.heartbeat import _heartbeat_store

logger = logging.getLogger(__name__)


def _objective_payload(
    agent: Any,
    objective: ObjectiveRecord,
    *,
    measurement: str = "",
) -> dict[str, Any]:
    """An Objective as the tools return it: compact measurement summaries by default, plus one series's points on request (F10)."""

    record_dict = objective.model_dump(mode="json")
    record_dict["measurements"] = [
        _measurement_compact_summary(item) for item in (objective.measurements or ())
    ]
    payload: dict[str, Any] = {
        "objective_id": objective.objective_id,
        "version": objective_version(objective),
        "objective": record_dict,
        "markdown": agent.task_manager.operations_runtime.run_sync(
            agent.task_manager.objective_coordinator.render_objective_markdown, objective.objective_id
        ),
    }
    clean_measurement = measurement.strip()
    if clean_measurement:
        matched = next(
            (
                item
                for item in (objective.measurements or ())
                if item.measurement_id == clean_measurement
                or item.name.strip().lower() == clean_measurement.lower()
            ),
            None,
        )
        if matched is None:
            raise ValueError(
                f"Measurement '{clean_measurement}' was not found on Objective {objective.objective_id}."
            )
        payload["measurement_points"] = {
            "measurement_id": matched.measurement_id,
            "name": matched.name,
            "unit": matched.unit,
            "target": matched.target,
            "better_direction": matched.better_direction.value,
            "points": [pt.model_dump(mode="json") for pt in matched.points],
        }
    return payload


def _refused(refusal: ChangeRefused) -> dict[str, Any]:
    """A change the store refused (``changed_since_read`` or change-ledger conflict), as a failed result."""

    from custom_agents.record_busy_enrichment import refusal_details

    details = refusal_details(get_agent_ref(), refusal.reason, refusal.details)
    return failed(
        {
            "error": refusal.message,
            "error_code": refusal.reason.value,
            "reason_code": refusal.reason.value,
            **details,
        }
    )


def _objective_writer(agent: Any) -> ObjectiveWriter | None:
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    if not team_id:
        return None
    return ObjectiveWriter(team_id=team_id, writer=agent_change_writer(agent))


































@tool
def record_objective_work_checkpoint(
    observe: str,
    orient: str,
    decide: str,
    act: str,
    health: str,
    evidence_delta_json: str = "[]",
    completed_subgoals_json: str = "[]",
    next_subgoal: str = "",
    blockers_json: str = "[]",
    in_flight_effects_json: str = "[]",
    artifacts_json: str = "[]",
) -> str | dict[str, Any]:
    """Persist the required OODA continuation checkpoint for the active bounded run."""
    agent = get_agent_ref()
    denial = _require_manager_tool(agent, "record_objective_work_checkpoint")
    if denial:
        return failed({"error": denial})
    current = _get_current_task_info(agent)
    session_id = getattr(
        getattr(current, "meta", None), "objective_work_session_id", None
    )
    if not session_id:
        return failed(
            {"error": "The active task is not part of an Objective work session."}
        )
    try:
        checkpoint = agent.task_manager.operations_runtime.run_sync(
            agent.task_manager.objective_work_coordinator.checkpoint,
            session_id,
            observe=observe,
            orient=orient,
            decide=decide,
            act=act,
            health=ObjectiveHealthDisposition(health.strip().lower()),
            evidence_delta=_parse_json_list(
                evidence_delta_json, field_name="evidence_delta_json"
            ),
            completed_subgoals=_parse_json_list(
                completed_subgoals_json, field_name="completed_subgoals_json"
            ),
            next_subgoal=next_subgoal.strip() or None,
            blockers=_parse_json_list(blockers_json, field_name="blockers_json"),
            in_flight_effects=_parse_json_list(
                in_flight_effects_json, field_name="in_flight_effects_json"
            ),
            artifacts=_parse_json_list(artifacts_json, field_name="artifacts_json"),
        )
        return checkpoint.model_dump_json()
    except (RuntimeError, ValueError) as exc:
        return failed({"error": str(exc)})


def _plan_in_view(agent: Any, plan_id: str) -> bool:
    """Whether the active task may change one Plan: its Objective's, or its root task's person.

    Missing and inaccessible Plans both fail without revealing which case
    occurred.
    """

    plan = agent.task_manager.operations_runtime.run_sync(
        agent.task_manager.plan_coordinator.get_plan, plan_id
    )
    if plan is None:
        return False
    if plan.objective_id:
        return _objective_in_view(agent, plan.objective_id, action=PRIVATE_UPDATE)
    if plan.root_task_id:
        return _named_task_refusal(agent, plan.root_task_id) is None
    logger.warning(
        "Plan with neither an Objective nor a root task was refused. "
        "event=plan_owner_unknown plan_id=%s",
        plan_id,
    )
    return False


def _resolve_plan_id_for_tool(
    agent: Any,
    *,
    plan_id: str,
    objective_id: str,
    task_id: str,
) -> str:
    if plan_id.strip():
        return plan_id.strip()
    resolved_objective_id = _resolve_objective_id_for_tool(
        agent,
        objective_id,
        task_id,
        "",
        action=PRIVATE_UPDATE,
    )
    objective = (
        agent.task_manager.operations_runtime.run_sync(
            agent.task_manager.objective_coordinator.get_objective, resolved_objective_id
        )
        if resolved_objective_id
        else None
    )
    if objective is not None and objective.current_plan_id:
        return objective.current_plan_id
    if objective_id.strip():
        # A named Objective means its own plan, never the task's instead.
        return ""
    return (
        agent.task_manager.operations_runtime.run_sync(
            agent.task_manager.plan_coordinator.get_task_plan_id, task_id
        )
        or ""
    )


@tool
def create_objective(
    title: str,
    desired_outcome: str,
    why: str,
    horizon: str = "finite",
    priority: str = "normal",
    completion_policy: str = "manager_decides",
    success_criteria_json: str = "",
    constraints_json: str = "",
    non_goals_json: str = "",
    requires_user_confirmation: bool = False,
    current_focus: str = "",
    progress_summary: str = "",
    target_date: str = "",
    creation_mode: str = "promote_task",
    task_id: str = "",
) -> str | dict[str, Any]:
    """
    Create a durable Objective from the current manager task, or a specified manager task.

    Use this only when a normal Task or Task+Plan is not enough: long-horizon,
    recurring, standing, research, analysis, or user-visible tracking work.

    `target_date` is an optional ISO calendar date (`YYYY-MM-DD`) when the
    Objective is expected to finish; omit it when unknown (never guess a date).

    creation_mode controls lineage:
    - promote_task: the source task becomes the Objective root work.
    - spawn_task: the source task creates a separate Objective root task.

    A Plan already owned by an Objective cannot be promoted again. Use
    spawn_task for separate work with its own Plan.

    Objective creation always ensures at least one Objective-owned task and one
    durable plan. Use activate_plan_execution later when the manager decides the
    plan needs staged fresh-context execution.

    The Objective belongs to the person the source task works for, so a
    specified task must work for the same person as the current one.

    The reply includes the Objective's `version`; `objectives` and
    `objective_tracking` updates need it as `expected_version`.
    """
    agent = get_agent_ref()
    if agent is None:
        return failed({"error": "Agent reference not set"})
    manager_error = _require_manager_tool(agent, "create_objective")
    if manager_error:
        return failed({"error": manager_error, "manager_only": True})

    resolved_task_id = task_id or bound_task_id()
    if not resolved_task_id:
        return failed(
            {"error": "No task_id provided and no task currently in progress"}
        )
    task_refusal = _named_task_refusal(agent, resolved_task_id)
    if task_refusal:
        return failed({"error": task_refusal})
    # A person's task can share a team Objective's Plan. Creating an
    # Objective from it must not move that Plan into personal ownership.
    source_objective_id = agent.task_manager.operations_runtime.run_sync(
        agent.task_manager.objective_coordinator.get_task_objective_id, resolved_task_id
    )
    source_plan_id = agent.task_manager.operations_runtime.run_sync(
        agent.task_manager.plan_coordinator.get_task_plan_id, resolved_task_id
    )
    if (
        source_objective_id
        and not _objective_in_view(agent, source_objective_id, action=PRIVATE_UPDATE)
    ) or (source_plan_id and not _plan_in_view(agent, source_plan_id)):
        return failed({"error": "No objective could be resolved from the supplied context."})

    try:
        success_criteria = _parse_json_list(
            success_criteria_json, field_name="success_criteria_json"
        )
        constraints = _parse_json_list(constraints_json, field_name="constraints_json")
        non_goals = _parse_json_list(non_goals_json, field_name="non_goals_json")
        objective = agent.task_manager.operations_runtime.run_sync(
            agent.task_manager.objective_coordinator.create_objective,
            task_id=resolved_task_id,
            title=title,
            desired_outcome=desired_outcome,
            why=why,
            creation_mode=creation_mode,
            horizon=_parse_objective_horizon(horizon),
            priority=_parse_objective_priority(priority),
            completion_policy=_parse_objective_completion_policy(completion_policy),
            success_criteria=success_criteria,
            constraints=[str(item) for item in constraints],
            non_goals=[str(item) for item in non_goals],
            requires_user_confirmation=_coerce_tool_bool(requires_user_confirmation),
            current_focus=current_focus or None,
            progress_summary=progress_summary or None,
            target_date=target_date or None,
            writer=_objective_writer(agent),
        )
    except ChangeRefused as refusal:
        return _refused(refusal)
    except (ValueError, json.JSONDecodeError, ObjectiveSaveFailed) as exc:
        return failed({"error": str(exc)})

    if objective is None:
        return failed(
            {"error": f"Failed to create objective for task {resolved_task_id}"}
        )
    returned_creation_mode = (
        "promote_task" if objective.promoted_from_task_id else "spawn_task"
    )
    return json.dumps(
        {
            "task_id": objective.related_task_ids[0]
            if objective.related_task_ids
            else resolved_task_id,
            "created_by_task_id": objective.created_by_task_id,
            "promoted_from_task_id": objective.promoted_from_task_id,
            "creation_mode": returned_creation_mode,
            "plan_id": objective.current_plan_id,
            **_objective_payload(agent, objective),
        },
        default=str,
    )


def _get_objective(
    objective_id: str = "",
    task_id: str = "",
    plan_id: str = "",
    measurement: str = "",
) -> str:
    """
    Inspect a durable Objective by objective_id, task_id, plan_id, or current task context.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    manager_error = _require_manager_tool(agent, "objectives")
    if manager_error:
        return json.dumps({"error": manager_error, "manager_only": True})

    resolved_objective_id = _resolve_objective_id_for_tool(
        agent, objective_id, task_id, plan_id, action=PRIVATE_READ
    )
    if not resolved_objective_id:
        return json.dumps(
            {
                "objective": None,
                "error": "No objective could be resolved from the supplied context.",
            }
        )
    objective = agent.task_manager.operations_runtime.run_sync(
        agent.task_manager.objective_coordinator.get_objective, resolved_objective_id
    )
    if objective is None:
        return json.dumps({"objective_id": resolved_objective_id, "objective": None})
    try:
        payload = _objective_payload(agent, objective, measurement=measurement)
    except ValueError as exc:
        return json.dumps({"objective_id": resolved_objective_id, "error": str(exc)})
    return json.dumps(payload, default=str)


def _list_objectives(
    limit: int = 20,
    statuses: str = "",
    horizons: str = "",
    include_closed: bool = False,
) -> str:
    """
    List the Objectives this task may see: the team's and those of the person it works for.

    statuses and horizons are optional comma-separated enum values.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    manager_error = _require_manager_tool(agent, "objectives")
    if manager_error:
        return json.dumps({"error": manager_error, "manager_only": True})

    view = _objective_view(agent)
    if view is None:
        return json.dumps({"returned": 0, "objectives": []})
    rows = agent.task_manager.operations_runtime.run_sync(
        agent.task_manager.objective_coordinator.list_objectives,
        view=view,
        limit=limit,
        statuses=_parse_objective_status_list(statuses),
        horizons=_parse_objective_horizon_list(horizons),
        include_closed=_coerce_tool_bool(include_closed),
    )
    return json.dumps(
        {
            "returned": len(rows),
            "objectives": [row.__dict__ for row in rows],
        },
        default=str,
    )


def _update_progress(
    expected_version: str,
    objective_id: str = "",
    progress_summary: str = "",
    current_focus: str = "",
    criterion_updates_json: str = "",
    task_id: str = "",
    plan_id: str = "",
    user_visible: bool = True,
) -> str | dict[str, Any]:
    """
    Update a durable Objective's progress summary, focus, or success criteria.

    criterion_updates_json must be a JSON list of criterion update objects.
    """
    agent = get_agent_ref()
    if agent is None:
        return failed({"error": "Agent reference not set"})
    manager_error = _require_manager_tool(agent, "objectives")
    if manager_error:
        return failed({"error": manager_error, "manager_only": True})

    task_refusal = _named_task_refusal(agent, task_id)
    if task_refusal:
        return failed({"error": task_refusal})
    resolved_objective_id = _resolve_objective_id_for_tool(
        agent, objective_id, task_id, plan_id, action=PRIVATE_UPDATE
    )
    if not resolved_objective_id:
        return failed(
            {"error": "No objective could be resolved from the supplied context."}
        )
    try:
        criterion_updates = _parse_json_list(
            criterion_updates_json,
            field_name="criterion_updates_json",
        )
        objective = agent.task_manager.operations_runtime.run_sync(
            agent.task_manager.objective_coordinator.update_objective_progress,
            resolved_objective_id,
            progress_summary=progress_summary if progress_summary else None,
            current_focus=current_focus if current_focus else None,
            criterion_updates=criterion_updates,
            task_id=task_id or bound_task_id(),
            plan_id=plan_id or None,
            user_visible=_coerce_tool_bool(user_visible),
            expected_version=expected_version,
            writer=_objective_writer(agent),
        )
    except ChangeRefused as refusal:
        return _refused(refusal)
    except (ValueError, json.JSONDecodeError, ObjectiveSaveFailed) as exc:
        return failed({"error": str(exc)})

    if objective is None:
        return failed(
            {"error": f"Failed to update objective {resolved_objective_id}"}
        )
    return json.dumps(_objective_payload(agent, objective), default=str)


def _update_status(
    status: str,
    expected_version: str,
    objective_id: str = "",
    summary: str = "",
    user_confirmation_summary: str = "",
    satisfied_by_current_task: bool = False,
    task_id: str = "",
    plan_id: str = "",
    user_visible: bool = True,
) -> str | dict[str, Any]:
    """
    Change a durable Objective lifecycle status.

    Marking a user-confirmed Objective satisfied requires user_confirmation_summary.
    Deletion is the person's own control, so ``deleting`` and ``deleted`` are refused.
    """
    agent = get_agent_ref()
    if agent is None:
        return failed({"error": "Agent reference not set"})
    manager_error = _require_manager_tool(agent, "objectives")
    if manager_error:
        return failed({"error": manager_error, "manager_only": True})

    parsed_status = _settable_status(status)
    if isinstance(parsed_status, dict):
        return failed(parsed_status)
    task_refusal = _named_task_refusal(agent, task_id)
    if task_refusal:
        return failed({"error": task_refusal})
    current_task_id = bound_task_id()
    resolved_task_id = task_id or current_task_id
    resolved_objective_id = _resolve_objective_id_for_tool(
        agent, objective_id, resolved_task_id or "", plan_id, action=PRIVATE_UPDATE
    )
    if not resolved_objective_id:
        return failed(
            {"error": "No objective could be resolved from the supplied context."}
        )
    try:
        person = _task_person(agent)
    except _UnverifiedTask:
        return failed({"error": "No objective could be resolved from the supplied context."})
    change = ObjectiveStatusChange(
        status=parsed_status,
        summary=summary or None,
        user_confirmation_summary=user_confirmation_summary or None,
        satisfied_by_task_id=(
            resolved_task_id if _coerce_tool_bool(satisfied_by_current_task) else None
        ),
        task_id=resolved_task_id or None,
        plan_id=plan_id or None,
        user_visible=_coerce_tool_bool(user_visible),
        policy_person_id=person.person_id if person is not None else None,
        expected_version=expected_version,
        writer=_objective_writer(agent),
    )
    try:
        outcome = agent.task_manager.operations_runtime.run_sync(
            partial(_change_status_in_operation, agent), resolved_objective_id, change
        )
    except ChangeRefused as refusal:
        return _refused(refusal)
    except (ValueError, ObjectiveSaveFailed) as exc:
        return failed({"error": str(exc)})

    if outcome is None:
        return failed(
            {"error": f"Failed to update objective {resolved_objective_id}"}
        )
    if outcome.links_switched:
        wake_scheduler(agent)
    return json.dumps(_status_payload(agent, outcome), default=str)


def _settable_status(status: str) -> ObjectiveStatus | dict[str, Any]:
    """The status the team lead asked for, or the refusal to return instead."""

    parsed = _parse_objective_status(status)
    allowed = list(_AGENT_SETTABLE_STATUSES)
    if parsed is None:
        return {"error": f"Unknown objective status: {status}", "allowed_statuses": allowed}
    if parsed in _PERSON_DELETION_STATUSES:
        return {"error": _PERSON_DELETION_REFUSAL, "allowed_statuses": allowed}
    return parsed


def _status_payload(agent: Any, outcome: ObjectiveLifecycleOutcome) -> dict[str, Any]:
    objective = outcome.objective
    payload = _objective_payload(agent, objective)
    warnings = [_lifecycle_warning(objective.objective_id, item) for item in outcome.incomplete]
    warnings += [_skipped_link_warning(objective.objective_id, item) for item in outcome.skipped]
    if warnings:
        payload["lifecycle_warnings"] = warnings
    return payload


# Deletion is the person's control (``/delete objective`` or Settings ->
# Runtime): it stops active work and turns off links in its own steps, which
# a status change from the team lead would skip.
_PERSON_DELETION_STATUSES = frozenset({ObjectiveStatus.DELETING, ObjectiveStatus.DELETED})
_PERSON_DELETION_REFUSAL = (
    "Only the person can delete an Objective: they use /delete objective <id> or "
    "Settings > Runtime. Use paused, abandoned or cancelled to stop it."
)
_AGENT_SETTABLE_STATUSES = tuple(
    item.value for item in ObjectiveStatus if item not in _PERSON_DELETION_STATUSES
)


@dataclass
class _AgentLinkSwitch:
    """Turns an Objective's linked items on or off under the team lead's rules.

    A system-managed schedule changes only through ``apply_change``
    (``custom_agents.system_schedule_changes``), so this leaves it alone and
    logs that it did.
    """

    agent: Any
    _heartbeats: Optional[HeartbeatStore] = None

    def switch_schedule(
        self, objective_id: str, link: ObjectiveScheduleLink, enabled: bool
    ) -> LinkSwitchResult:
        store = _schedule_store(self.agent)
        schedule = store.get_scheduled_message(link.schedule_id)
        if schedule is None:
            return LinkSwitchResult.MISSING
        if is_system_managed_schedule(schedule):
            logger.warning(
                "Objective lifecycle change left a protected system schedule alone. "
                "event=objective_system_schedule_mutation_skipped objective_id=%s "
                "schedule_id=%s requested_enabled=%s",
                objective_id,
                link.schedule_id,
                enabled,
            )
            return LinkSwitchResult.SKIPPED
        team_id = str(getattr(self.agent, "team_id", "") or "").strip()
        schedule_writer = (
            ScheduleWriter(team_id, agent_change_writer(self.agent)) if team_id else None
        )
        changed = store.set_enabled(
            link.schedule_id,
            enabled,
            operation=(
                ScheduleMutationOperation.ENABLE if enabled else ScheduleMutationOperation.DISABLE
            ),
            change_writer=schedule_writer,
        )
        return LinkSwitchResult.SWITCHED if changed else LinkSwitchResult.FAILED

    def switch_heartbeat(
        self, objective_id: str, link: ObjectiveHeartbeatLink, enabled: bool
    ) -> LinkSwitchResult:
        try:
            if self._heartbeats is None:
                self._heartbeats = _heartbeat_store(self.agent)
            team_id = str(getattr(self.agent, "team_id", "") or "").strip()
            heartbeat_writer = (
                HeartbeatWriter(team_id, agent_change_writer(self.agent)) if team_id else None
            )
            item = self._heartbeats.set_item_enabled(
                link.heartbeat_item_id, enabled, writer=heartbeat_writer
            )
        except ChangeRefused:
            raise
        except Exception as exc:
            logger.warning(
                "Objective lifecycle change could not switch a heartbeat item. "
                "event=objective_heartbeat_switch_failed objective_id=%s heartbeat_item_id=%s "
                "error_type=%s",
                objective_id,
                link.heartbeat_item_id,
                type(exc).__name__,
                exc_info=True,
            )
            return LinkSwitchResult.FAILED
        return LinkSwitchResult.SWITCHED if item is not None else LinkSwitchResult.MISSING


def _change_status_in_operation(
    agent: Any, objective_id: str, change: ObjectiveStatusChange
) -> Optional[ObjectiveLifecycleOutcome]:
    """Change the status and everything that follows it in one task operation.

    Runs inside the manager's operation lane, so it calls the manager
    directly. A deletion in progress or finished is the person's, so the
    Objective is left alone.
    """

    # The status write checks deletion on the locked row. Checking it here
    # would leave a gap where another process could begin deletion first.
    return apply_objective_lifecycle(
        agent.task_manager, objective_id, change, _AgentLinkSwitch(agent)
    )


def _lifecycle_warning(objective_id: str, incomplete: str) -> str:
    """Plain words for one control the status change did not finish."""

    kind, _, item_id = incomplete.partition(":")
    if kind == OBJECTIVE_PART_RECORD:
        return (
            f"Objective {objective_id} could not record which schedules and heartbeat items it "
            "paused or resumed, so resuming it will not restart the ones it paused. Tell the person."
        )
    if kind == OBJECTIVE_PART_POLICY:
        return (
            f"The bounded work-session setting of Objective {objective_id} did not follow the new "
            "status; check it with objective_work_sessions(action=\"status\") and tell the person."
        )
    return (
        f"The linked {kind} {item_id} could not be turned on or off with Objective "
        f"{objective_id}; operator review is required."
    )


def _skipped_link_warning(objective_id: str, skipped: str) -> str:
    """Plain words for a linked item the team lead's rules left as it was."""

    _kind, _, item_id = skipped.partition(":")
    return (
        f"Schedule {item_id} is managed by the system, so this status change of Objective "
        f"{objective_id} left it as it was. It changes only through a system schedule change "
        "(apply_change) or the person's Runtime controls; tell the person if it should follow."
    )


@tool
def start_objective_task(
    work_brief: str,
    objective_id: str = "",
    current_focus: str = "",
    source_task_id: str = "",
    user_visible: bool = True,
) -> str | dict[str, Any]:
    """Queue a replaceable Task that continues a durable Objective and its current Plan."""
    agent = get_agent_ref()
    if agent is None:
        return failed({"error": "Agent reference not set"})
    manager_error = _require_manager_tool(agent, "start_objective_task")
    if manager_error:
        return failed({"error": manager_error, "manager_only": True})
    if not work_brief or not work_brief.strip():
        return failed({"error": "work_brief is required"})

    resolved_source_task_id = source_task_id or bound_task_id()
    if not resolved_source_task_id:
        return failed({"error": "No source task is currently in progress"})
    # The new task works for the source task's person.
    task_refusal = _named_task_refusal(agent, resolved_source_task_id)
    if task_refusal:
        return failed({"error": task_refusal})
    resolved_objective_id = _resolve_objective_id_for_tool(
        agent,
        objective_id,
        resolved_source_task_id,
        "",
        action=PRIVATE_UPDATE,
    )
    if not resolved_objective_id:
        return failed(
            {"error": "No objective could be resolved from the supplied context."}
        )

    try:
        task_info = agent.task_manager.operations_runtime.run_sync(
            agent.task_manager.objective_coordinator.start_objective_task,
            resolved_objective_id,
            source_task_id=resolved_source_task_id,
            work_brief=work_brief,
            current_focus=current_focus or None,
            user_visible=_coerce_tool_bool(user_visible),
        )
    except (ValueError, ObjectiveSaveFailed) as exc:
        return failed({"error": str(exc)})
    if task_info is None:
        return failed(
            {
                "error": f"Failed to start a continuation Task for Objective {resolved_objective_id}"
            }
        )

    objective = agent.task_manager.operations_runtime.run_sync(
        agent.task_manager.objective_coordinator.get_objective, resolved_objective_id
    )
    return json.dumps(
        {
            "queued": True,
            "task_id": task_info.task.task_id,
            "objective_id": resolved_objective_id,
            "plan_id": objective.current_plan_id if objective is not None else None,
            "task_payload_has_plan_id": "plan_id" in task_info.task.model_dump(),
        },
        default=str,
    )


@tool
def update_execution_plan_status(
    status: str,
    summary: str,
    plan_id: str = "",
    objective_id: str = "",
    task_id: str = "",
) -> str:
    """Explicitly transition a durable Plan independently from any Task lifecycle."""
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    manager_error = _require_manager_tool(agent, "update_execution_plan_status")
    if manager_error:
        return json.dumps({"error": manager_error, "manager_only": True})
    if not summary or not summary.strip():
        return json.dumps({"error": "summary is required"})
    try:
        parsed_status = PlanStatus(str(status).strip().lower())
    except ValueError:
        return json.dumps(
            {
                "error": f"Unknown plan status: {status}",
                "allowed_statuses": [item.value for item in PlanStatus],
            }
        )

    task_refusal = _named_task_refusal(agent, task_id)
    if task_refusal:
        return json.dumps({"error": task_refusal})
    current_task_id = bound_task_id()
    resolved_task_id = task_id or current_task_id
    resolved_plan_id = _resolve_plan_id_for_tool(
        agent,
        plan_id=plan_id,
        objective_id=objective_id,
        task_id=resolved_task_id or "",
    )
    if not resolved_plan_id or not _plan_in_view(agent, resolved_plan_id):
        return json.dumps(
            {"error": "No plan could be resolved from the supplied context."}
        )

    try:
        plan = agent.task_manager.operations_runtime.run_sync(
            agent.task_manager.plan_coordinator.update_plan_status,
            resolved_plan_id,
            parsed_status,
            summary=summary,
            task_id=resolved_task_id or None,
            agent_name=agent.name,
            agent_id=agent.id,
            raise_on_lock_timeout=True,
        )
    except ObjectiveLifecycleLockTimeout:
        return json.dumps(
            {
                "error": (
                    f"Another change to Plan {resolved_plan_id}'s Objective is in progress. "
                    "Try again shortly."
                ),
                "error_code": "lock_timeout",
                "retryable": True,
            }
        )
    except ValueError as exc:
        return json.dumps({"error": str(exc)})
    if plan is None:
        return json.dumps({"error": f"Failed to update Plan {resolved_plan_id}"})
    return json.dumps(
        {
            "plan_id": plan.plan_id,
            "objective_id": plan.objective_id,
            "plan": plan.model_dump(mode="json"),
        },
        default=str,
    )


@tool
def set_execution_plan(
    plan_summary: str,
    goal_summary: str = "",
    current_focus: str = "",
    rationale: str = "",
) -> str:
    """
    Update the durable high-level execution plan summary for the current task.

    Use this for the living top-level plan, not for ephemeral notes.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})

    current_task_id = bound_task_id()
    if not current_task_id:
        return json.dumps({"error": "No task currently in progress"})

    digest = agent.task_manager.operations_runtime.run_sync(
        agent.task_manager.set_task_plan,
        current_task_id,
        plan_summary,
        goal_summary=goal_summary or None,
        current_focus=current_focus or None,
        rationale=rationale or None,
        agent_name=agent.name,
        agent_id=agent.id,
    )
    if digest is None:
        return json.dumps(
            {"error": f"Failed to update execution plan for task {current_task_id}"}
        )

    return json.dumps(
        {
            "task_id": current_task_id,
            "plan_id": agent.task_manager.operations_runtime.run_sync(
                agent.task_manager.plan_coordinator.get_task_plan_id, current_task_id
            ),
            "digest": digest.model_dump(mode="json"),
        },
        default=str,
    )


@tool
def update_execution_plan_step(
    title: str,
    rationale: str,
    step_id: str = "",
    status: str = "planned",
    status_detail: str = "",
    resolution_summary: str = "",
    expected_start: Optional[str] = None,
    expected_end: Optional[str] = None,
) -> str:
    """
    Create or update one durable plan step for the current task.

    Every plan step must include rationale so the manager can understand why it exists.
    Optional `expected_start` and `expected_end` accept ISO calendar dates (`YYYY-MM-DD`);
    omit them to keep existing dates (never guess unknown dates) or pass an empty string `""`
    to clear a date. Once `activate_plan_execution` is running, use
    `objective_tracking(action="set_step_dates")` to update runtime step dates.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})

    current_task_id = bound_task_id()
    if not current_task_id:
        return json.dumps({"error": "No task currently in progress"})

    try:
        item = agent.task_manager.operations_runtime.run_sync(
            agent.task_manager.upsert_execution_plan_item,
            current_task_id,
            title=title,
            rationale=rationale,
            step_id=step_id or None,
            status=_parse_plan_item_status(status),
            status_detail=status_detail or None,
            resolution_summary=resolution_summary or None,
            expected_start=expected_start,
            expected_end=expected_end,
            agent_name=agent.name,
            agent_id=agent.id,
        )
    except ObjectiveLifecycleLockTimeout:
        return json.dumps(
            {
                "error": (
                    "Another change to this plan's Objective is in progress. "
                    "Try again shortly."
                ),
                "error_code": "lock_timeout",
                "retryable": True,
            }
        )
    except ValueError as exc:
        return json.dumps({"error": str(exc)})
    except RuntimeError as exc:
        return json.dumps(
            {
                "error": str(exc),
                "error_code": "save_failed",
                "retryable": True,
            }
        )

    if item is None:
        return json.dumps(
            {
                "error": f"Failed to update execution plan step for task {current_task_id}"
            }
        )

    return json.dumps(
        {
            "task_id": current_task_id,
            "plan_id": agent.task_manager.operations_runtime.run_sync(
                agent.task_manager.plan_coordinator.get_task_plan_id, current_task_id
            ),
            "step": item.model_dump(mode="json"),
        },
        default=str,
    )


@tool
def update_execution_unknown(
    summary: str,
    unknown_id: str = "",
    status: str = "open",
    why_it_matters: str = "",
    resolution_plan: str = "",
    resolution_summary: str = "",
) -> str:
    """
    Create or update one durable tracked unknown for the current task.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})

    current_task_id = bound_task_id()
    if not current_task_id:
        return json.dumps({"error": "No task currently in progress"})

    item = agent.task_manager.operations_runtime.run_sync(
        agent.task_manager.upsert_execution_unknown,
        current_task_id,
        summary=summary,
        unknown_id=unknown_id or None,
        status=_parse_unknown_status(status),
        why_it_matters=why_it_matters or None,
        resolution_plan=resolution_plan or None,
        resolution_summary=resolution_summary or None,
        agent_name=agent.name,
        agent_id=agent.id,
    )
    if item is None:
        return json.dumps(
            {"error": f"Failed to update execution unknown for task {current_task_id}"}
        )

    return json.dumps(
        {
            "task_id": current_task_id,
            "plan_id": agent.task_manager.operations_runtime.run_sync(
                agent.task_manager.plan_coordinator.get_task_plan_id, current_task_id
            ),
            "unknown": item.model_dump(mode="json"),
        },
        default=str,
    )


@tool
def record_plan_action(
    action_type: str,
    summary: str,
    reason: str = "",
    status: str = "recorded",
    related_task_id: str = "",
    recovery_task_id: str = "",
    plan_step_id: str = "",
    branch_id: str = "",
    user_visible: bool = False,
    details_json: str = "",
) -> str:
    """
    Record a manager-owned recovery or orchestration action on the current plan.

    Use this when the manager diverges from the happy path: checkpointing,
    recording a failure, starting inline or isolated recovery, asking the user,
    pausing/resuming work, or abandoning a branch. This does not mutate core task
    lifecycle state and is only meaningful for TeamArchitect tasks.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    if getattr(agent, "named_agent_type", None) != TEAM_ARCHITECT_AGENT_TYPE:
        return json.dumps(
            {
                "error": "record_plan_action is manager-only; specialists should use normal task history/digest tools.",
                "manager_only": True,
            }
        )

    current_task_id = bound_task_id()
    if not current_task_id:
        return json.dumps({"error": "No task currently in progress"})

    parsed_action_type = _parse_plan_action_type(action_type)
    if parsed_action_type is None:
        return json.dumps(
            {
                "error": f"Unknown plan action type: {action_type}",
                "allowed_action_types": [item.value for item in PlanActionType],
            }
        )
    if not summary or not summary.strip():
        return json.dumps({"error": "summary is required"})

    details: Dict[str, Any] = {}
    if details_json.strip():
        try:
            parsed_details = json.loads(details_json)
        except json.JSONDecodeError as exc:
            return json.dumps({"error": f"details_json must be valid JSON: {exc}"})
        if not isinstance(parsed_details, dict):
            return json.dumps({"error": "details_json must decode to a JSON object"})
        details = parsed_details

    try:
        action = agent.task_manager.operations_runtime.run_sync(
            agent.task_manager.plan_coordinator.record_plan_action,
            current_task_id,
            parsed_action_type,
            summary,
            status=_parse_plan_action_status(status),
            reason=reason or None,
            related_task_id=related_task_id or None,
            recovery_task_id=recovery_task_id or None,
            plan_step_id=plan_step_id or None,
            branch_id=branch_id or None,
            user_visible=_coerce_tool_bool(user_visible),
            details=details,
            agent_name=agent.name,
            agent_id=agent.id,
            raise_on_lock_timeout=True,
        )
    except ObjectiveLifecycleLockTimeout:
        return json.dumps(
            {
                "error": (
                    "Another change to this plan's Objective is in progress. "
                    "Try again shortly."
                ),
                "error_code": "lock_timeout",
                "retryable": True,
            }
        )
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    if action is None:
        return json.dumps(
            {"error": f"Failed to record plan action for task {current_task_id}"}
        )

    return json.dumps(
        {
            "task_id": current_task_id,
            "plan_id": agent.task_manager.operations_runtime.run_sync(
                agent.task_manager.plan_coordinator.get_task_plan_id, current_task_id
            ),
            "plan_action": action.model_dump(mode="json"),
        },
        default=str,
    )


@tool
def activate_plan_execution(
    steps_json: str,
    final_review: bool = True,
) -> str | dict[str, Any]:
    """
    Promote the current manager task's plan into runtime-owned step execution.

    `steps_json` must be a JSON list of objects with semantic fields only:
    `title`, `objective`, optional `rationale`, and optional ISO calendar dates
    `expected_start` and `expected_end` (`YYYY-MM-DD`, with `expected_start <= expected_end`;
    omit dates when unknown and never guess them). The runtime creates and persists
    all task, plan, step, conversation, and dependency identifiers. To adjust step
    dates while a plan is running, use `objective_tracking(action="set_step_dates")`.
    """
    agent = get_agent_ref()
    if agent is None:
        return failed({"error": "Agent reference not set"})
    if getattr(agent, "named_agent_type", None) != TEAM_ARCHITECT_AGENT_TYPE:
        return failed(
            {
                "error": "activate_plan_execution is manager-only; specialists should execute their assigned Task directly.",
                "manager_only": True,
            }
        )

    try:
        current_task_info = _get_current_task_info(agent)
    except ValueError as exc:
        return failed({"error": str(exc)})

    try:
        parsed_steps = json.loads(steps_json)
    except json.JSONDecodeError as exc:
        return failed({"error": f"steps_json must be valid JSON: {exc}"})
    if not isinstance(parsed_steps, list):
        return failed({"error": "steps_json must decode to a JSON list"})

    semantic_steps: List[Dict[str, Any]] = []
    for index, raw_step in enumerate(parsed_steps):
        if not isinstance(raw_step, dict):
            return failed({"error": f"Step {index + 1} must be a JSON object"})
        title = str(raw_step.get("title") or "").strip()
        objective = str(
            raw_step.get("objective") or raw_step.get("description") or ""
        ).strip()
        rationale = str(raw_step.get("rationale") or "").strip()
        if not title or not objective:
            return failed(
                {"error": f"Step {index + 1} requires title and objective"}
            )
        step_entry: Dict[str, Any] = {
            "title": title,
            "objective": objective,
            "rationale": rationale,
        }
        if "expected_start" in raw_step and raw_step.get("expected_start") is not None:
            step_entry["expected_start"] = raw_step.get("expected_start")
        if "expected_end" in raw_step and raw_step.get("expected_end") is not None:
            step_entry["expected_end"] = raw_step.get("expected_end")
        semantic_steps.append(step_entry)

    try:
        plan = agent.task_manager.operations_runtime.run_sync(
            agent.task_manager.plan_coordinator.activate_plan_execution,
            current_task_info.task.task_id,
            steps=semantic_steps,
            final_review=_coerce_tool_bool(final_review),
            agent_name=agent.name,
            agent_id=agent.id,
        )
    except ObjectiveLifecycleLockTimeout:
        return failed(
            {
                "error": (
                    "Another change to this plan's Objective is in progress. "
                    "Try again shortly."
                ),
                "error_code": "lock_timeout",
                "retryable": True,
            }
        )
    except ValueError as exc:
        return failed({"error": str(exc)})

    if plan is None:
        return failed({"error": "Failed to activate runtime plan execution"})

    return json.dumps(
        {
            "plan_execution_started": True,
            "step_count": len(plan.plan_steps),
            "metadata_hidden": True,
            "ids_available_to_model": False,
            "next_action": (
                "Stop working in this invocation. Return control so the runtime can execute "
                "the first internal plan step in a fresh context."
            ),
        },
        default=str,
    )


@tool
def start_isolated_recovery(
    failure_type: str,
    failure_summary: str,
    recovery_brief: str,
    affected_step_id: str = "",
    affected_subtask_id: str = "",
    notify_user: bool = True,
    details_json: str = "",
    checkpoint_delay_seconds: int = 300,
) -> str:
    """
    Queue a fresh-context manager recovery task linked to the current plan.

    The new task receives only the compact recovery brief. Correlation and
    resume linkage are tracked in manager-owned runtime metadata; task, plan,
    conversation, and routing identifiers are intentionally not returned to the
    model.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    if getattr(agent, "named_agent_type", None) != TEAM_ARCHITECT_AGENT_TYPE:
        return json.dumps(
            {
                "error": "start_isolated_recovery is manager-only; specialists should return their task result or ask a TaskQuery.",
                "manager_only": True,
            }
        )
    if not failure_type.strip():
        return json.dumps({"error": "failure_type is required"})
    if not failure_summary.strip():
        return json.dumps({"error": "failure_summary is required"})
    if not recovery_brief.strip():
        return json.dumps({"error": "recovery_brief is required"})

    try:
        current_task_info = _get_current_task_info(agent)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    details: Dict[str, Any] = {}
    if details_json.strip():
        try:
            parsed_details = json.loads(details_json)
        except json.JSONDecodeError as exc:
            return json.dumps({"error": f"details_json must be valid JSON: {exc}"})
        if not isinstance(parsed_details, dict):
            return json.dumps({"error": "details_json must decode to a JSON object"})
        details = parsed_details

    recovery_task_id = new_id("recovery_task")
    branch_id = new_id("recovery_branch")
    original_header = current_task_info.header
    original_meta = current_task_info.meta
    response_route = (
        original_header.response_routing_key
        or original_header.from_agent_id
        or agent.id
    )
    recovery_header = MessageHeader(
        from_agent_id=original_header.from_agent_id or agent.id,
        to_routing_path=agent.id,
        response_routing_key=response_route,
        agent_signature=original_header.agent_signature,
    )
    recovery_meta = original_meta.model_copy(deep=True)
    recovery_meta.msg_correlation_id = f"recovery_corr_{recovery_task_id}"
    recovery_meta.conversation_id = _new_conversation_id()
    recovery_meta.followup_to_task_id = None
    recovery_meta.requester_type = (
        original_meta.requester_type or RequesterType.AGENT_REQUESTER
    )
    recovery_meta.is_response_requested = _coerce_tool_bool(notify_user)
    recovery_meta.to_agent_name = agent.name
    recovery_meta.to_named_agent_type = agent.named_agent_type
    plan_id = agent.task_manager.operations_runtime.run_sync(
        agent.task_manager.plan_coordinator.get_task_plan_id, current_task_info.task.task_id
    )
    objective_id = agent.task_manager.operations_runtime.run_sync(
        agent.task_manager.objective_coordinator.get_task_objective_id, current_task_info.task.task_id
    )
    recovery_meta.objective_id = objective_id
    link_preview = SimpleNamespace(
        original_task_id=current_task_info.task.task_id,
        original_plan_id=plan_id or "",
        recovery_task_id=recovery_task_id,
        branch_id=branch_id,
        failure_type=failure_type.strip(),
        failure_summary=failure_summary.strip(),
        affected_step_id=affected_step_id or None,
        affected_subtask_id=affected_subtask_id or None,
        checkpoint_schedule_id=None,
    )
    initial_recovery_context = _build_initial_recovery_context(agent, link_preview)

    try:
        recovery_task_info = agent.task_manager.operations_runtime.run_sync(
            agent.task_manager.plan_coordinator.start_isolated_recovery_task,
            current_task_info.task.task_id,
            failure_type=failure_type,
            failure_summary=failure_summary,
            recovery_brief=recovery_brief,
            initial_recovery_context=initial_recovery_context,
            header=recovery_header,
            meta=recovery_meta,
            affected_step_id=affected_step_id or None,
            affected_subtask_id=affected_subtask_id or None,
            recovery_task_id=recovery_task_id,
            branch_id=branch_id,
            notify_user=_coerce_tool_bool(notify_user),
            details=details,
            agent_name=agent.name,
            agent_id=agent.id,
        )
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    if recovery_task_info is None:
        return json.dumps({"error": "Failed to queue isolated recovery task"})

    checkpoint_schedule: ScheduledMessage | dict[str, Any] | None = None
    checkpoint_link_fields: dict[str, str] = {}
    if _coerce_tool_bool(notify_user) and checkpoint_delay_seconds > 0:
        checkpoint_schedule_id = new_id("recov_ckpt")
        try:
            checkpoint_schedule = ScheduledMessage(
                schedule_id=checkpoint_schedule_id,
                schedule_name=(
                    "isolated_recovery_checkpoint:"
                    f"{current_task_info.task.task_id}:{recovery_task_id}"
                ),
                management_class=ScheduleManagementClass.SYSTEM,
                system_schedule_kind=SystemScheduleKind.ISOLATED_RECOVERY_CHECKPOINT,
                objective_id=objective_id,
                payload=Task(
                    task_id=new_id("recov_ckpt_task"),
                    task_type=MessageMetaType.REQUEST,
                    problem_statement=(
                        "Internal isolated-recovery checkpoint. If the recovery task is still active, "
                        "ask the user whether to continue troubleshooting, stop and return partial findings, "
                        "or abort the original task."
                    ),
                ),
                payload_header=MessageHeader(
                    from_agent_id=agent.id,
                    to_routing_path=agent.id,
                    response_routing_key=response_route,
                    agent_signature=original_header.agent_signature,
                ),
                payload_meta=original_meta.model_copy(deep=True),
                repeat_count=1,
                next_fire_at=(
                    datetime.now(timezone.utc)
                    + timedelta(seconds=checkpoint_delay_seconds)
                ).isoformat(),
            )
            checkpoint_schedule.payload_meta.requester_type = (
                RequesterType.TIMER_REQUESTER
            )
            checkpoint_schedule.payload_meta.is_response_requested = True
            checkpoint_schedule.payload_meta.msg_correlation_id = (
                f"checkpoint_corr_{checkpoint_schedule_id}"
            )
            checkpoint_schedule.payload_meta.followup_to_task_id = (
                current_task_info.task.task_id
            )
            checkpoint_schedule.payload_meta.objective_id = objective_id
            claim_scope = schedule_claim_scope_for_agent(agent, task_local=True)
            checkpoint_schedule.claim_team_id = claim_scope.get("claim_team_id")
            checkpoint_schedule.claim_named_agent_type = claim_scope.get("claim_named_agent_type")
            checkpoint_schedule.claim_agent_id = claim_scope.get("claim_agent_id")
            from custom_agents.schedule_install_client import (
                extract_task_authority_token,
                extract_task_delivery_ref,
                install_schedule_via_team_services_sync,
            )

            install_schedule_via_team_services_sync(
                agent,
                checkpoint_schedule,
                mode="create",
                authority_token=extract_task_authority_token(original_meta),
                delivery_ref=extract_task_delivery_ref(original_meta),
            )
            checkpoint_link_fields = _link_to_objective(
                agent,
                "schedule",
                objective_id,
                checkpoint_schedule_id,
                managed_by_objective=True,
                user_visible=False,
                reason="Isolated recovery checkpoint schedule.",
            )
            agent.task_manager.operations_runtime.run_sync(
                agent.task_manager.plan_coordinator.set_recovery_checkpoint_schedule_id,
                recovery_task_id,
                checkpoint_schedule_id,
            )
            wake_scheduler(agent)
        except Exception as exc:
            outcome = exc.reason.value if isinstance(exc, ChangeRefused) else getattr(exc, "outcome", None)
            (agent.logger or logger).warning(
                "Failed to install isolated-recovery checkpoint schedule; no checkpoint was set. "
                "event=isolated_recovery_checkpoint_install_failed schedule_id=%s objective_id=%s "
                "recovery_task_id=%s outcome=%s error_type=%s error=%s",
                checkpoint_schedule_id,
                objective_id,
                recovery_task_id,
                outcome,
                type(exc).__name__,
                exc,
            )
            checkpoint_schedule = {
                "scheduled": False,
                "error": str(exc),
                "outcome": outcome,
                **(
                    {
                        "error_code": exc.reason.value,
                        "reason_code": exc.reason.value,
                        **exc.details,
                    }
                    if isinstance(exc, ChangeRefused)
                    else {}
                ),
                "notice": (
                    "No isolated-recovery checkpoint schedule was set, so the person will not be "
                    "asked automatically whether to continue, stop, or abort. Inform the person "
                    "directly or follow up on the recovery task."
                ),
            }

    return json.dumps(
        {
            "queued": True,
            "recovery_started": True,
            "metadata_hidden": True,
            "recovery_task_payload_has_plan_id": "plan_id"
            in recovery_task_info.task.model_dump(),
            "user_notice_recorded": bool(_coerce_tool_bool(notify_user)),
            "checkpoint_schedule": (
                {"scheduled": True, **checkpoint_link_fields}
                if isinstance(checkpoint_schedule, ScheduledMessage)
                else checkpoint_schedule
            ),
        },
        default=str,
    )


# -- action tools ----------------------------------------------------------------------

ObjectivesAction = Literal["get", "list", "update_progress", "update_status"]

_OBJECTIVE_REF = ("objective_id", "task_id", "plan_id")
OBJECTIVES_ACTIONS = actions(
    get=((), (*_OBJECTIVE_REF, "measurement")),
    list=((), ("limit", "statuses", "horizons", "include_closed")),
    update_progress=(
        ("expected_version",),
        (*_OBJECTIVE_REF, "progress_summary", "current_focus", "criterion_updates_json", "user_visible"),
    ),
    update_status=(
        ("status", "expected_version"),
        (*_OBJECTIVE_REF, "summary", "user_confirmation_summary", "satisfied_by_current_task", "user_visible"),
    ),
)


@tool
def objectives(
    action: ObjectivesAction,
    objective_id: Optional[str] = None,
    task_id: Optional[str] = None,
    plan_id: Optional[str] = None,
    measurement: Optional[str] = None,
    limit: Optional[int] = None,
    statuses: Optional[str] = None,
    horizons: Optional[str] = None,
    include_closed: bool = False,
    progress_summary: Optional[str] = None,
    current_focus: Optional[str] = None,
    criterion_updates_json: Optional[str] = None,
    status: Optional[str] = None,
    summary: Optional[str] = None,
    user_confirmation_summary: Optional[str] = None,
    satisfied_by_current_task: bool = False,
    user_visible: Optional[bool] = None,
    expected_version: Optional[str] = None,
) -> str | dict[str, Any]:
    """See and update durable Objectives (manager-only).

    Sees team Objectives and those of the current person (team Objectives change only for no
    person or an admin). Resolves by `objective_id`, `task_id`, `plan_id`, or current task.

    Actions:
    - `get`: Objective, `version`, compact measurement summaries (pass `measurement` id/name
      for one series's full points), and markdown.
    - `list`: up to `limit` (default 20), filtered by comma-separated `statuses`/`horizons`;
      omits closed unless `include_closed`.
    - `update_progress`: `progress_summary`, `current_focus`, or `criterion_updates_json`.
    - `update_status`: change `status` with `summary` (`user_confirmation_summary` required for
      user-confirmed `satisfied`; `satisfied_by_current_task` records this task; `deleting`/`deleted`
      refused). Pausing/closing pauses managed work sessions, schedules, and heartbeats.

    Updates require `expected_version` from `get`/`list` (`changed_since_read` means re-read and
    retry with the new version). Updates are visible unless `user_visible` is false.

    Args:
        action: `get`, `list`, `update_progress`, or `update_status`.
        objective_id: Objective id.
        task_id: Linked task id.
        plan_id: Linked plan id.
        measurement: For `get`, optional measurement id or name for full points.
        limit: Max Objectives to list.
        statuses: Comma-separated statuses to list.
        horizons: Comma-separated horizons to list.
        include_closed: Include closed Objectives.
        progress_summary: Progress summary text.
        current_focus: Current focus text.
        criterion_updates_json: JSON list of criterion updates.
        status: New lifecycle status.
        summary: Reason for status change.
        user_confirmation_summary: Person's confirmation for user-confirmed `satisfied`.
        satisfied_by_current_task: Record this task as satisfying the Objective.
        user_visible: Show update to person (default true).
        expected_version: Objective `version` from `get`/`list`; required for updates.
    """

    reference = {"objective_id": objective_id, "task_id": task_id, "plan_id": plan_id}
    inputs = {
        **reference,
        "measurement": measurement,
        "limit": limit,
        "statuses": statuses,
        "horizons": horizons,
        "include_closed": include_closed,
        "progress_summary": progress_summary,
        "current_focus": current_focus,
        "criterion_updates_json": criterion_updates_json,
        "status": status,
        "summary": summary,
        "user_confirmation_summary": user_confirmation_summary,
        "satisfied_by_current_task": satisfied_by_current_task,
        "user_visible": user_visible,
        "expected_version": expected_version,
    }
    refusal = input_refusal("objectives", action, OBJECTIVES_ACTIONS, inputs)
    if refusal:
        return refusal
    found = {key: value or "" for key, value in reference.items()}
    visible = True if user_visible is None else user_visible
    if action == "get":
        return _get_objective(**found, measurement=measurement or "")
    if action == "list":
        return _list_objectives(
            limit=limit or 20, statuses=statuses or "", horizons=horizons or "", include_closed=include_closed
        )
    if action == "update_progress":
        return _update_progress(
            str(expected_version),
            **found,
            progress_summary=progress_summary or "",
            current_focus=current_focus or "",
            criterion_updates_json=criterion_updates_json or "",
            user_visible=visible,
        )
    return _update_status(
        str(status),
        str(expected_version),
        **found,
        summary=summary or "",
        user_confirmation_summary=user_confirmation_summary or "",
        satisfied_by_current_task=satisfied_by_current_task,
        user_visible=visible,
    )






ObjectiveTrackingAction = Literal[
    "set_target_date",
    "upsert_need",
    "remove_need",
    "record_measurement",
    "remove_measurement",
    "upsert_proposal",
    "set_step_dates",
]

OBJECTIVE_TRACKING_ACTIONS = actions(
    set_target_date=((), ("target_date",)),
    upsert_need=((), ("need_id", "from_objective_id", "what", "needed_by", "state")),
    remove_need=(("need_id",), ()),
    record_measurement=(
        (),
        (
            "measurement_id",
            "name",
            "unit",
            "change_unit",
            "target",
            "better_direction",
            "point_date",
            "point_value",
            "point_note",
        ),
    ),
    remove_measurement=((), ("measurement_id", "name", "point_date")),
    upsert_proposal=(
        (),
        (
            "proposal_id",
            "question",
            "options",
            "recommended_option_id",
            "state",
            "chosen_option_id",
            "answer_summary",
        ),
    ),
    set_step_dates=(
        (),
        ("step_id", "step_order", "expected_start", "expected_end", "expected_step_updated_at"),
    ),
)


def _measurement_compact_summary(measurement: Any) -> dict[str, Any]:
    return {
        "measurement_id": measurement.measurement_id,
        "name": measurement.name,
        "unit": measurement.unit,
        "target": measurement.target,
        "better_direction": measurement.better_direction.value,
        "point_count": len(measurement.points),
        "latest_point": (
            measurement.points[-1].model_dump(mode="json") if measurement.points else None
        ),
        "updated_at": measurement.updated_at,
    }


@tool
def objective_tracking(
    action: ObjectiveTrackingAction,
    expected_version: str,
    data_json: str = "{}",
    objective_id: str = "",
    task_id: str = "",
    plan_id: str = "",
    user_visible: bool = True,
) -> str | dict[str, Any]:
    """Record dates, needs, measurements, proposals, and step dates on an Objective (manager-only).

    Never alters status, access, or work; never guess dates (omit or clear with "").
    Pass action fields in `data_json`:
    - `set_target_date`: `target_date` (required key: `YYYY-MM-DD` or `""` to clear).
    - `upsert_need` / `remove_need`: new need requires `from_objective_id`, `what` (optional
      `need_id`, `needed_by`, `state` `open`/`met`); existing `need_id` keeps omitted fields (`""`
      clears `needed_by`). Same-owner; cycles/missing refused. `remove_need`: `need_id`.
    - `record_measurement` / `remove_measurement`: `measurement_id` or `name` (id cannot end in
      `:<YYYY-MM-DD>`), optional `unit`, `change_unit`, `target`, `better_direction` (`higher`/`lower`),
      `point_date`, `point_value`, `point_note` (`remove_measurement` with `point_date` removes one point).
      Pass existing `unit` when adding points; `change_unit=true` labels a unitless series or changes
      unit with no other-date points (and converted `target`), else start a new series. Max 12 series,
      60 points (newer thins oldest; older than window refused).
    - `upsert_proposal`: chat choice (never access approval). `question`, `options` (2-4: `label`,
      optional `option_id`, `cost`, `consequence`), optional `proposal_id`, `recommended_option_id`,
      `state` (`open`/`answered`/`withdrawn`), `chosen_option_id` (answered only), `answer_summary`.
      Reopening clears choice. Max 12 (prunes oldest closed).
    - `set_step_dates`: `step_id` or 0-based `step_order`, `expected_start`/`expected_end` (and
      optional `expected_step_updated_at` to guard against a moved step) on current plan
      (including running plans).

    Args:
        action: Tracking action name.
        expected_version: Objective `version` from `get`, `list`, or prior update.
        data_json: JSON object of action fields.
        objective_id: Target Objective id (resolved from context if omitted).
        task_id: Optional linked task id.
        plan_id: Optional linked plan id.
        user_visible: Show update to person (default true).
    """

    try:
        raw_data = json.loads(data_json) if data_json and data_json.strip() else {}
    except json.JSONDecodeError as exc:
        return failed({"error": f"data_json must be valid JSON: {exc}", "error_code": "invalid_input"})
    if not isinstance(raw_data, dict):
        return failed({"error": "data_json must decode to a JSON object.", "error_code": "invalid_input"})

    refusal = input_refusal("objective_tracking", action, OBJECTIVE_TRACKING_ACTIONS, raw_data)
    if refusal:
        return refusal

    agent = get_agent_ref()
    if agent is None:
        return failed({"error": "Agent reference not set"})
    manager_error = _require_manager_tool(agent, "objective_tracking")
    if manager_error:
        return failed({"error": manager_error, "manager_only": True})

    task_refusal = _named_task_refusal(agent, task_id or "")
    if task_refusal:
        return failed({"error": task_refusal})
    resolved_task_id = task_id or bound_task_id()
    resolved_objective_id = _resolve_objective_id_for_tool(
        agent, objective_id or "", task_id or "", plan_id or "", action=PRIVATE_UPDATE
    )
    if not resolved_objective_id:
        return failed({"error": "No objective could be resolved from the supplied context."})

    visible = _coerce_tool_bool(user_visible)
    writer = _objective_writer(agent)
    ops = agent.task_manager.operations_runtime
    coord = agent.task_manager.objective_coordinator

    try:
        if action == "set_target_date":
            if "target_date" not in raw_data:
                return failed(
                    {
                        "error": (
                            "objective_tracking(action='set_target_date') requires 'target_date' in "
                            "data_json (pass 'YYYY-MM-DD' to set it, or '' / null to clear it)."
                        ),
                        "error_code": "invalid_input",
                    }
                )
            objective = ops.run_sync(
                coord.set_objective_target_date,
                resolved_objective_id,
                raw_data.get("target_date"),
                expected_version=expected_version,
                task_id=resolved_task_id,
                plan_id=plan_id or None,
                user_visible=visible,
                writer=writer,
            )
            if objective is None:
                return failed({"error": f"Failed to update objective {resolved_objective_id}"})
            return json.dumps(
                {
                    "objective_id": objective.objective_id,
                    "version": objective_version(objective),
                    "target_date": objective.target_date,
                },
                default=str,
            )

        if action == "upsert_need":
            res = ops.run_sync(
                coord.upsert_objective_need,
                resolved_objective_id,
                from_objective_id=(
                    _UNSET
                    if "from_objective_id" not in raw_data
                    else raw_data.get("from_objective_id")
                ),
                what=_UNSET if "what" not in raw_data else raw_data.get("what"),
                needed_by=_UNSET if "needed_by" not in raw_data else raw_data.get("needed_by"),
                state=_UNSET if "state" not in raw_data else raw_data.get("state"),
                need_id=raw_data.get("need_id"),
                expected_version=expected_version,
                task_id=resolved_task_id,
                plan_id=plan_id or None,
                user_visible=visible,
                writer=writer,
            )
            if res is None:
                return failed({"error": f"Failed to update objective {resolved_objective_id}"})
            objective, saved_need = res
            return json.dumps(
                {
                    "objective_id": objective.objective_id,
                    "version": objective_version(objective),
                    "need": saved_need.model_dump(mode="json"),
                },
                default=str,
            )

        if action == "remove_need":
            res = ops.run_sync(
                coord.remove_objective_need,
                resolved_objective_id,
                str(raw_data["need_id"]),
                expected_version=expected_version,
                task_id=resolved_task_id,
                plan_id=plan_id or None,
                user_visible=visible,
                writer=writer,
            )
            if res is None:
                return failed({"error": f"Failed to update objective {resolved_objective_id}"})
            objective, removed_need = res
            return json.dumps(
                {
                    "objective_id": objective.objective_id,
                    "version": objective_version(objective),
                    "removed_need_id": removed_need.need_id,
                },
                default=str,
            )

        if action == "record_measurement":
            res = ops.run_sync(
                coord.record_objective_measurement,
                resolved_objective_id,
                measurement_id=raw_data.get("measurement_id"),
                name=raw_data.get("name"),
                unit=raw_data.get("unit"),
                change_unit=_coerce_tool_bool(raw_data.get("change_unit", False)),
                target=_UNSET if "target" not in raw_data else raw_data.get("target"),
                better_direction=raw_data.get("better_direction"),
                point_date=raw_data.get("point_date"),
                point_value=raw_data.get("point_value"),
                point_note=raw_data.get("point_note"),
                expected_version=expected_version,
                task_id=resolved_task_id,
                plan_id=plan_id or None,
                user_visible=visible,
                writer=writer,
            )
            if res is None:
                return failed({"error": f"Failed to update objective {resolved_objective_id}"})
            objective, saved_measurement, recorded_point, points_thinned = res
            payload: dict[str, Any] = {
                "objective_id": objective.objective_id,
                "version": objective_version(objective),
                "measurement": _measurement_compact_summary(saved_measurement),
                "points_thinned": points_thinned,
            }
            if recorded_point is not None:
                payload["recorded_point"] = recorded_point.model_dump(mode="json")
            return json.dumps(payload, default=str)

        if action == "remove_measurement":
            point_date_arg = raw_data.get("point_date")
            res = ops.run_sync(
                coord.remove_objective_measurement,
                resolved_objective_id,
                measurement_id=raw_data.get("measurement_id"),
                name=raw_data.get("name"),
                point_date=point_date_arg,
                expected_version=expected_version,
                task_id=resolved_task_id,
                plan_id=plan_id or None,
                user_visible=visible,
                writer=writer,
            )
            if res is None:
                return failed({"error": f"Failed to update objective {resolved_objective_id}"})
            objective, target_measurement = res
            if point_date_arg not in (None, ""):
                return json.dumps(
                    {
                        "objective_id": objective.objective_id,
                        "version": objective_version(objective),
                        "removed_point_date": str(point_date_arg).strip(),
                        "measurement": _measurement_compact_summary(target_measurement),
                    },
                    default=str,
                )
            return json.dumps(
                {
                    "objective_id": objective.objective_id,
                    "version": objective_version(objective),
                    "removed_measurement_id": target_measurement.measurement_id,
                    "removed_name": target_measurement.name,
                },
                default=str,
            )

        if action == "upsert_proposal":
            raw_options = raw_data.get("options")
            if raw_options is not None and not isinstance(raw_options, list):
                return failed({"error": "options must be a JSON list of option objects."})
            res = ops.run_sync(
                coord.upsert_objective_proposal,
                resolved_objective_id,
                proposal_id=raw_data.get("proposal_id"),
                question=raw_data.get("question"),
                options=raw_options,
                recommended_option_id=(
                    _UNSET
                    if "recommended_option_id" not in raw_data
                    else raw_data.get("recommended_option_id")
                ),
                state=raw_data.get("state"),
                chosen_option_id=(
                    _UNSET
                    if "chosen_option_id" not in raw_data
                    else raw_data.get("chosen_option_id")
                ),
                answer_summary=(
                    _UNSET
                    if "answer_summary" not in raw_data
                    else raw_data.get("answer_summary")
                ),
                expected_version=expected_version,
                task_id=resolved_task_id,
                plan_id=plan_id or None,
                user_visible=visible,
                writer=writer,
            )
            if res is None:
                return failed({"error": f"Failed to update objective {resolved_objective_id}"})
            objective, saved_proposal, pruned_id = res
            payload = {
                "objective_id": objective.objective_id,
                "version": objective_version(objective),
                "proposal": saved_proposal.model_dump(mode="json"),
            }
            if pruned_id:
                payload["pruned_proposal_id"] = pruned_id
            return json.dumps(payload, default=str)

        # action == "set_step_dates"
        explicit_plan_id = (plan_id or "").strip()
        if explicit_plan_id and not _plan_in_view(agent, explicit_plan_id):
            return failed({"error": "No plan could be resolved from the supplied context."})
        step_res = ops.run_sync(
            coord.set_objective_plan_step_dates,
            resolved_objective_id,
            expected_version=expected_version,
            plan_id=explicit_plan_id or None,
            step_id=raw_data.get("step_id"),
            step_order=raw_data.get("step_order"),
            expected_start=raw_data.get("expected_start"),
            expected_end=raw_data.get("expected_end"),
            expected_step_updated_at=raw_data.get("expected_step_updated_at"),
            task_id=resolved_task_id,
            user_visible=visible,
            writer=writer,
        )
        if step_res is None:
            return failed({"error": f"Objective {resolved_objective_id} was not found."})
        objective, updated_plan, step_summary = step_res
        return json.dumps(
            {
                "objective_id": objective.objective_id,
                "version": objective_version(objective),
                "plan_id": updated_plan.plan_id,
                "step": step_summary["step"],
                "steps": step_summary["steps"],
            },
            default=str,
        )
    except ChangeRefused as refusal:
        return _refused(refusal)
    except ObjectiveLifecycleLockTimeout:
        return failed(
            {
                "error": (
                    f"Another change to Objective {resolved_objective_id} is in progress. "
                    "Try again shortly."
                ),
                "error_code": "lock_timeout",
                "retryable": True,
            }
        )
    except ObjectiveReadFailed as exc:
        return failed(
            {
                "error": str(exc),
                "error_code": "read_failed",
                "retryable": True,
            }
        )
    except ObjectiveStepDateSnapshotSaveFailed as exc:
        err_payload: dict[str, Any] = {
            "error": str(exc),
            "error_code": "snapshot_save_failed",
            "retryable": True,
            "plan_saved": True,
            "plan_id": exc.plan_id,
            "step_id": exc.step_id,
        }
        if exc.step_updated_at:
            err_payload["step_updated_at"] = exc.step_updated_at
        return failed(err_payload)
    except (ValueError, RuntimeError, json.JSONDecodeError, ObjectiveSaveFailed) as exc:
        return failed({"error": str(exc)})


PROVIDER = ToolProvider(
    name="objectives",
    tools=(
        objectives,
        objective_tracking,
        objective_work_sessions,
        objective_work_profiles,
        propose_objective_work_profile,
        record_objective_work_checkpoint,
        create_objective,
        start_objective_task,
        activate_plan_execution,
        start_isolated_recovery,
    ),
)

"""Derive execution identity from durable schedules and verified runtime custody."""

from __future__ import annotations

from typing import Any

from custom_agents.schedule_execution_identity import execution_digest

from custom_agents.schedule_store import owner_canonical_user_id_for_schedule

from custom_messages.contracts.schedule_worker_v1 import (
    ScheduleExecutionScopeV1,
    ScheduleOccurrenceV1,
    occurrence_identity,
)


def _task_id_for_occurrence(occurrence_id: str) -> str:
    return f"task_{occurrence_id}"


def worker_occurrence_id(schedule: Any) -> str | None:
    """Deterministic occurrence id for a worker-claimed local schedule, or None."""

    from custom_agents.local_schedule_policy import supports_local_worker

    if not supports_local_worker(schedule) or not (
        schedule.claim_named_agent_type or schedule.claim_agent_id
    ):
        return None
    return occurrence_identity(schedule.schedule_id, schedule.next_fire_at)


def occurrence_task_id(
    schedule: Any, *, heartbeat_item_id: str | None = None
) -> str | None:
    """Deterministic task id for the currently claimed occurrence of ``schedule``.

    Single source of truth shared by ``prepare_occurrence`` (worker-claimed
    schedules), ``scheduled_runtime._prepared_heartbeat_run`` (heartbeat items),
    ``scheduled_runtime._fired_task`` (fixed one-off/child timers), and
    ``scheduled_run_contexts`` (manager signing check). Returns ``None`` when
    the schedule has no deterministic occurrence task id.
    """

    from custom_messages.contracts.schedule_v1 import is_recurring_schedule

    if heartbeat_item_id:
        # Persisted launchers always have a due time. A directly constructed
        # launcher has only its creation time, which still identifies that fire.
        due_ref = schedule.next_fire_at or schedule.created_at
        occ_id = occurrence_identity(f"{schedule.schedule_id}:{heartbeat_item_id}", due_ref)
        return _task_id_for_occurrence(occ_id)
    occ_id = worker_occurrence_id(schedule)
    if occ_id is not None:
        return _task_id_for_occurrence(occ_id)
    if schedule.payload.parent_task_id is not None or not is_recurring_schedule(schedule):
        return schedule.payload.task_id
    return None


def prepare_occurrence(
    agent: Any, schedule: Any, claim_token: str
) -> ScheduleOccurrenceV1 | None:
    # Receipts are for runs a worker claims: a person's schedules and the
    # system timers the table marks local_worker. Such a run proves whom it
    # works for with the schedule's permit, checked live against the row, so
    # the receipt keeps a finishing schedule until the run ends
    # (custom_agents.schedule_store). The team lead's own system timers sign
    # their runs and are never checked against the row; a receipt would only
    # count a run as started before its Objective work session opened, so a
    # failed opening would skip the run instead of retrying it (2026-10-30
    # review). Child timers keep their existing correlation.
    # Exact-agent targets need the same final-run authority as type targets.
    # The admitted worker supplies its type under the durable custody guard.
    occurrence_id = worker_occurrence_id(schedule)
    if occurrence_id is None:
        return None
    binding = agent._schedule_store.worker_records.get_binding(
        schedule.schedule_id, team_id=agent.team_id, active=True
    )
    definition = binding.definition_digest if binding else ""
    return ScheduleOccurrenceV1(
        occurrence_id=occurrence_id,
        schedule_id=schedule.schedule_id,
        due_at=schedule.next_fire_at,
        task_id=_task_id_for_occurrence(occurrence_id),
        team_id=agent.team_id,
        owner_canonical_user_id=owner_canonical_user_id_for_schedule(schedule) or "",
        named_agent_type=agent.named_agent_type,
        execution_digest=execution_digest(schedule, definition),
        agent_id=agent.id,
        claim_token=claim_token,
        policy_revision=binding.revision if binding else None,
        launch_id=getattr(getattr(agent, "_worker_launch", None), "launch_id", None),
    )


def trusted_execution_scope(
    agent: Any, task_id: str | None
) -> ScheduleExecutionScopeV1 | None:
    """Never infer schedule authority from model-authored message metadata."""
    if not task_id:
        return None
    store = getattr(agent, "_schedule_store", None)
    if store is None:
        return None
    record = store.worker_records.for_task(task_id, agent.team_id)
    if (
        record is None
        or record.agent_id != agent.id
        or record.named_agent_type != agent.named_agent_type
    ):
        return None
    schedule = store.get_scheduled_message(record.schedule_id)
    binding = store.worker_records.get_binding(
        record.schedule_id, team_id=agent.team_id, active=True
    )
    if (
        schedule is None
        or binding is None
        or record.execution_digest
        != execution_digest(schedule, binding.definition_digest)
    ):
        return None
    from custom_agents.agent_instantiation_service import AgentInstantiationService
    from custom_agents.schedule_definition_identity import definition_is_current

    definition, _ = AgentInstantiationService(agent).validate_type(
        record.named_agent_type, automatic=False
    )
    if not definition_is_current(binding, definition):
        return None
    return ScheduleExecutionScopeV1(
        schedule_id=record.schedule_id, execution_digest=record.execution_digest
    )


def invocation_schedule_context(agent: Any, task_id: str) -> dict[str, Any]:
    scope = trusted_execution_scope(agent, task_id)
    return {"schedule_execution": scope.model_dump(mode="json")} if scope else {}

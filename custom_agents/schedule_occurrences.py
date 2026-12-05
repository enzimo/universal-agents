"""Derive execution identity from durable schedules and verified runtime custody."""

from __future__ import annotations

import hashlib
from typing import Any

from custom_agents.schedule_execution_identity import execution_digest
from custom_agents.schedule_management import effective_system_schedule_kind
from custom_agents.schedule_store import owner_canonical_user_id_for_schedule
from custom_messages.contracts.schedule_v1 import is_recurring_schedule
from custom_messages.contracts.schedule_worker_v1 import (
    ScheduleExecutionScopeV1,
    ScheduleOccurrenceV1,
    occurrence_identity,
)
from custom_messages.enums import SystemScheduleKind
from id_generation import INTERNAL_IMPROVEMENT_ID_PREFIX, operational_id


def expected_scheduled_run_task_id(
    schedule: Any,
    *,
    heartbeat_item_id: str | None = None,
) -> str | None:
    """Return the deterministic task id for one claimed schedule occurrence.

    Shared by ``prepare_occurrence``, ``scheduled_runtime._fired_task``,
    ``scheduled_runtime._prepared_heartbeat_run``,
    ``internal_improvement_runtime.enqueue_internal_improvement_job``, and
    ``team_services.scheduler.SchedulerOperations._sign_or_refuse`` (C02, F12)
    so claim-bound ``run_context.sign`` checks match every scheduled firing path
    identically and a claim holder cannot mint a run token for an arbitrary task id.
    """

    from custom_agents.local_schedule_policy import supports_local_worker

    cleaned_hb = str(heartbeat_item_id or "").strip() or None
    if cleaned_hb is not None:
        occurrence_id = occurrence_identity(
            f"{schedule.schedule_id}:{cleaned_hb}",
            schedule.next_fire_at or schedule.created_at,
        )
        return f"task_{occurrence_id}"
    if effective_system_schedule_kind(schedule) == SystemScheduleKind.INTERNAL_IMPROVEMENT.value:
        occurrence_key = hashlib.sha256(
            f"{schedule.schedule_id}:{schedule.next_fire_at or 'unknown'}".encode("utf-8")
        ).hexdigest()[:20]
        return operational_id(INTERNAL_IMPROVEMENT_ID_PREFIX, occurrence_key)
    if supports_local_worker(schedule) and (schedule.claim_named_agent_type or schedule.claim_agent_id):
        return f"task_{occurrence_identity(schedule.schedule_id, schedule.next_fire_at)}"
    payload = getattr(schedule, "payload", None)
    if not is_recurring_schedule(schedule) or getattr(payload, "parent_task_id", None) is not None:
        payload_task_id = str(getattr(payload, "task_id", "") or "").strip()
        return payload_task_id or None
    return f"task_{occurrence_identity(schedule.schedule_id, schedule.next_fire_at or schedule.created_at)}"


def prepare_occurrence(
    agent: Any, schedule: Any, claim_token: str
) -> ScheduleOccurrenceV1 | None:
    from custom_agents.local_schedule_policy import supports_local_worker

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
    if not supports_local_worker(schedule) or not (schedule.claim_named_agent_type or schedule.claim_agent_id):
        return None
    occurrence_id = occurrence_identity(schedule.schedule_id, schedule.next_fire_at)
    expected_task_id = expected_scheduled_run_task_id(schedule)
    if expected_task_id is None:
        raise ValueError(
            f"Could not derive scheduled occurrence task_id for schedule {schedule.schedule_id!r}"
        )
    binding = agent._schedule_store.worker_records.get_binding(
        schedule.schedule_id, team_id=agent.team_id, active=True
    )
    definition = binding.definition_digest if binding else ""
    return ScheduleOccurrenceV1(
        occurrence_id=occurrence_id,
        schedule_id=schedule.schedule_id,
        due_at=schedule.next_fire_at,
        task_id=expected_task_id,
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

"""Pure local-worker schedule classification and deterministic occurrence task-id rules (DS)."""

from __future__ import annotations

import hashlib
from typing import Any

from custom_messages.contracts.runtime_v1 import MEM_REVIEW_AGENT_TYPE
from custom_messages.contracts.schedule_v1 import is_recurring_schedule
from custom_messages.contracts.schedule_worker_v1 import occurrence_identity
from custom_messages.enums import ScheduleManagementClass, SystemScheduleKind
from custom_messages.system_schedules import (
    SystemScheduleKindSpec,
    system_schedule_spec,
    system_schedule_spec_for_name,
)
from id_generation import INTERNAL_IMPROVEMENT_ID_PREFIX, operational_id
from storage.schedule_permits import effective_system_schedule_kind


def local_system_timer_spec(schedule: Any) -> SystemScheduleKindSpec | None:
    """The table row of a system root timer that an on-demand local worker runs; ``None`` for any other schedule.

    Recognized by name, as before kinds existed, so an unclassified timer of a
    ``local_worker`` kind still counts. A stored kind must belong to the same
    agent type as the name's row. The timer may still be claimed by another
    agent type (an old memory timer of TeamArchitect); ``supports_local_worker``
    checks the claim.
    """

    if schedule.management_class != ScheduleManagementClass.SYSTEM or schedule.payload.parent_task_id:
        return None
    spec = system_schedule_spec_for_name(schedule.schedule_name)
    if spec is None or not spec.local_worker:
        return None
    if schedule.system_schedule_kind in (None, SystemScheduleKind.UNCLASSIFIED):
        return spec
    stored = system_schedule_spec(schedule.system_schedule_kind)
    if stored is None or not stored.local_worker or stored.agent_type != spec.agent_type:
        return None
    return spec


def is_memory_review_timer(schedule: Any) -> bool:
    """A local system timer of MemReviewAgent; the one-time upgrade moves old ones off TeamArchitect."""

    spec = local_system_timer_spec(schedule)
    return spec is not None and spec.agent_type == MEM_REVIEW_AGENT_TYPE


def supports_local_worker(schedule: Any) -> bool:
    """Whether ``schedule`` is eligible to run on an on-demand local worker."""

    if schedule.payload.parent_task_id:
        return False
    if schedule.management_class == ScheduleManagementClass.USER:
        return True
    spec = local_system_timer_spec(schedule)
    return spec is not None and schedule.claim_named_agent_type == spec.agent_type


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


__all__ = [
    "expected_scheduled_run_task_id",
    "is_memory_review_timer",
    "local_system_timer_spec",
    "supports_local_worker",
]

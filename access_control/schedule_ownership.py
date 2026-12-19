"""Pure schedule ownership and heartbeat-launcher identification predicates (DP5 layer)."""

from __future__ import annotations

from typing import Any, Optional

from access_control.ownership import RESOURCE_SCHEDULE, private_access
from custom_messages.enums import (
    ScheduleManagementClass,
    SystemScheduleKind,
)


def owner_canonical_user_id_for_schedule(msg: Any) -> Optional[str]:
    """Return the canonical owner user id stored on a schedule's gateway context, or ``None``."""

    meta = getattr(msg, "payload_meta", None)
    gateway_context = getattr(meta, "gateway_context", None) if meta is not None else None
    value = getattr(gateway_context, "canonical_user_id", None) if gateway_context is not None else None
    return str(value or "").strip() or None


def schedule_owned_by(schedule: Any, *, person_id: str, action: str) -> bool:
    """Whether the person owns the schedule for this action (a missing schedule is nobody's)."""

    if schedule is None:
        return False
    return private_access(
        person_id=person_id,
        owner_id=owner_canonical_user_id_for_schedule(schedule),
        resource_type=RESOURCE_SCHEDULE,
        resource_id=schedule.schedule_id,
        action=action,
    ).allowed


def is_heartbeat_launcher(scheduled_message: Any) -> bool:
    """Recognize only the protected heartbeat launcher, never a person's chosen name."""

    gateway_context = getattr(scheduled_message.payload_meta, "gateway_context", None)
    return bool(
        scheduled_message.management_class == ScheduleManagementClass.SYSTEM
        and scheduled_message.system_schedule_kind == SystemScheduleKind.HEARTBEAT_LAUNCHER
        and gateway_context
        and gateway_context.heartbeat_source_id
        and scheduled_message.schedule_name
        and str(scheduled_message.schedule_name).startswith("heartbeat:")
    )


__all__ = [
    "is_heartbeat_launcher",
    "owner_canonical_user_id_for_schedule",
    "schedule_owned_by",
]

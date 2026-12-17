"""Heartbeat items in the change ledger (``storage.change_ledger``): fields and writers.

A heartbeat item is one ledger record of kind ``heartbeat_item``, keyed by
``heartbeat_item_id``. Its tracked fields are the fields people and agents
decide on and toggle: ``title``, ``instruction``, ``target_agent_type``,
``objective_id``, and ``enabled``. Run timestamps and conversation resets are
runtime bookkeeping and never enter the change ledger.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from custom_messages.enums import ChangeRecordKind
from storage.change_ledger_schema import ALL_FIELDS
from storage.change_ledger import (
    ChangeType,
    ChangeWriter,
    ChangeWriterKind,
    PlannedChange,
    RecordRef,
)

if TYPE_CHECKING:
    from storage.heartbeat_repository import HeartbeatItemRecord

HEARTBEAT_LEDGER_FIELDS = ("title", "instruction", "target_agent_type", "objective_id", "enabled")


@dataclass(frozen=True)
class HeartbeatWriter:
    """Who changes a heartbeat item: the team whose ledger records it and the verified writer."""

    team_id: str
    writer: ChangeWriter

    @classmethod
    def system(cls, team_id: str) -> "HeartbeatWriter":
        return cls(team_id=team_id, writer=ChangeWriter(ChangeWriterKind.SYSTEM))

    @classmethod
    def person(cls, team_id: str, person_id: str) -> "HeartbeatWriter":
        return cls(team_id=team_id, writer=ChangeWriter(ChangeWriterKind.PERSON, person_id=person_id))


def heartbeat_item_label(item: "HeartbeatItemRecord") -> str:
    return (item.title or "").strip() or item.heartbeat_item_id


def heartbeat_item_values(item: "HeartbeatItemRecord") -> dict[str, str]:
    return {
        "title": str(item.title or ""),
        "instruction": str(item.instruction or ""),
        "target_agent_type": str(item.target_agent_type or ""),
        "objective_id": str(item.objective_id or ""),
        "enabled": "enabled" if item.enabled else "disabled",
    }


def heartbeat_ledger_version(item: "HeartbeatItemRecord", base_version: str) -> str:
    """Ledger version binding both definition fields and enabled state (contract record_version regex)."""

    return f"{base_version}_{'1' if item.enabled else '0'}"


def planned_heartbeat_creation(item: "HeartbeatItemRecord") -> PlannedChange:
    return PlannedChange(
        _record(item.heartbeat_item_id),
        ChangeType.CREATE,
        label=heartbeat_item_label(item),
        fields=frozenset({ALL_FIELDS}),
        planned=heartbeat_item_values(item),
        coordination_key=(f"record:heartbeat_item:{item.heartbeat_item_id}", ""),
    )


def planned_heartbeat_update(
    current: "HeartbeatItemRecord",
    updated: "HeartbeatItemRecord",
    *,
    current_version: str,
) -> PlannedChange:
    now_values = heartbeat_item_values(current)
    next_values = heartbeat_item_values(updated)
    changed = frozenset(name for name in HEARTBEAT_LEDGER_FIELDS if next_values[name] != now_values[name])
    return PlannedChange(
        _record(current.heartbeat_item_id),
        ChangeType.CHANGE,
        label=heartbeat_item_label(current),
        fields=changed,
        current=now_values,
        planned={name: next_values[name] for name in sorted(changed)},
        current_version=current_version,
        coordination_key=(f"record:heartbeat_item:{current.heartbeat_item_id}", ""),
    )


def planned_heartbeat_enabled(
    current: "HeartbeatItemRecord",
    enabled: bool,
    *,
    current_version: str,
) -> PlannedChange:
    now_values = heartbeat_item_values(current)
    next_enabled = "enabled" if enabled else "disabled"
    changed = frozenset({"enabled"}) if now_values["enabled"] != next_enabled else frozenset()
    return PlannedChange(
        _record(current.heartbeat_item_id),
        ChangeType.CHANGE,
        label=heartbeat_item_label(current),
        fields=changed,
        current=now_values,
        planned={"enabled": next_enabled} if changed else {},
        current_version=current_version,
        coordination_key=(f"record:heartbeat_item:{current.heartbeat_item_id}", ""),
    )


def planned_heartbeat_removal(
    current: "HeartbeatItemRecord",
    *,
    current_version: str,
) -> PlannedChange:
    return PlannedChange(
        _record(current.heartbeat_item_id),
        ChangeType.CHANGE,
        label=heartbeat_item_label(current),
        fields=frozenset({ALL_FIELDS}),
        current=heartbeat_item_values(current),
        current_version=current_version,
        coordination_key=(f"record:heartbeat_item:{current.heartbeat_item_id}", ""),
    )


def _record(heartbeat_item_id: str) -> RecordRef:
    return RecordRef(ChangeRecordKind.HEARTBEAT_ITEM, heartbeat_item_id)


__all__ = [
    "HEARTBEAT_LEDGER_FIELDS",
    "HeartbeatWriter",
    "heartbeat_item_label",
    "heartbeat_item_values",
    "heartbeat_ledger_version",
    "planned_heartbeat_creation",
    "planned_heartbeat_enabled",
    "planned_heartbeat_removal",
    "planned_heartbeat_update",
]

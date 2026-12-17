"""Objectives in the change ledger (``storage.change_ledger``): fields and writers.

An Objective is one ledger record of kind ``objective``, keyed by ``objective_id``.
Its tracked fields are the fields people and agents decide on and change:
definition fields (``title``, ``desired_outcome``, ``why``, ``horizon``,
``priority``, ``completion_policy``, ``success_criteria``, ``constraints``,
``non_goals``, ``requires_user_confirmation``), lifecycle ``status``, and
``progress_summary`` / ``current_focus``. Runtime bookkeeping (task links, plan
links, event log, timestamps, custody owners) is left out so background progress
never triggers false change conflicts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from custom_messages.contracts.common_v1 import contract_sha256
from custom_messages.enums import ChangeRecordKind, ObjectiveStatus
from storage.change_ledger_schema import ALL_FIELDS
from storage.change_ledger import (
    ChangeType,
    ChangeWriter,
    ChangeWriterKind,
    PlannedChange,
    RecordRef,
)

if TYPE_CHECKING:
    from custom_messages.records.objectives import ObjectiveRecord

OBJECTIVE_LEDGER_FIELDS = (
    "title",
    "desired_outcome",
    "why",
    "horizon",
    "priority",
    "completion_policy",
    "success_criteria",
    "constraints",
    "non_goals",
    "requires_user_confirmation",
    "status",
    "progress_summary",
    "current_focus",
)

_DISABLE_STATUSES = frozenset(
    {
        ObjectiveStatus.PAUSED.value,
        ObjectiveStatus.CANCELLED.value,
        ObjectiveStatus.ABANDONED.value,
        ObjectiveStatus.DELETING.value,
        ObjectiveStatus.DELETED.value,
    }
)


@dataclass(frozen=True)
class ObjectiveWriter:
    """Who changes an Objective: the team whose ledger records it and the verified writer."""

    team_id: str
    writer: ChangeWriter

    @classmethod
    def system(cls, team_id: str) -> "ObjectiveWriter":
        return cls(team_id=team_id, writer=ChangeWriter(ChangeWriterKind.SYSTEM))

    @classmethod
    def person(cls, team_id: str, person_id: str) -> "ObjectiveWriter":
        return cls(team_id=team_id, writer=ChangeWriter(ChangeWriterKind.PERSON, person_id=person_id))


def objective_label(objective: "ObjectiveRecord") -> str:
    return (objective.title or "").strip() or objective.objective_id


def objective_values(objective: "ObjectiveRecord") -> dict[str, str]:
    criteria = [
        {key: value for key, value in c.model_dump(mode="json").items() if key != "updated_at"}
        for c in (objective.success_criteria or ())
    ]
    return {
        "title": str(objective.title or ""),
        "desired_outcome": str(objective.desired_outcome or ""),
        "why": str(objective.why or ""),
        "horizon": str(getattr(objective.horizon, "value", objective.horizon) or ""),
        "priority": str(getattr(objective.priority, "value", objective.priority) or ""),
        "completion_policy": str(getattr(objective.completion_policy, "value", objective.completion_policy) or ""),
        "success_criteria": json.dumps(criteria, sort_keys=True, ensure_ascii=False),
        "constraints": json.dumps(list(objective.constraints or ()), ensure_ascii=False),
        "non_goals": json.dumps(list(objective.non_goals or ()), ensure_ascii=False),
        "requires_user_confirmation": "yes" if objective.requires_user_confirmation else "no",
        "status": str(getattr(objective.status, "value", objective.status) or ""),
        "progress_summary": str(objective.progress_summary or ""),
        "current_focus": str(objective.current_focus or ""),
    }


def objective_ledger_version(objective: "ObjectiveRecord") -> str:
    """Digest of all ledger-tracked Objective fields (contract record_version regex)."""

    return contract_sha256({"objective_id": objective.objective_id, **objective_values(objective)})


def planned_objective_creation(objective: "ObjectiveRecord") -> PlannedChange:
    return PlannedChange(
        _record(objective.objective_id),
        ChangeType.CREATE,
        label=objective_label(objective),
        fields=frozenset({ALL_FIELDS}),
        planned=objective_values(objective),
        coordination_key=(f"record:objective:{objective.objective_id}", ""),
    )


def planned_objective_update(
    before: "ObjectiveRecord",
    after: "ObjectiveRecord",
    *,
    current_version: str,
) -> PlannedChange:
    now_values = objective_values(before)
    next_values = objective_values(after)
    changed = frozenset(name for name in OBJECTIVE_LEDGER_FIELDS if next_values[name] != now_values[name])
    return PlannedChange(
        _record(before.objective_id),
        ChangeType.CHANGE,
        label=objective_label(before),
        fields=changed,
        current=now_values,
        planned={name: next_values[name] for name in sorted(changed)},
        current_version=current_version,
        coordination_key=(f"record:objective:{before.objective_id}", ""),
    )


def is_objective_disable_only(planned: PlannedChange, after: "ObjectiveRecord") -> bool:
    """True when an update only pauses, cancels, abandons, or deletes an Objective (never waits, §7.10)."""

    status_val = str(getattr(after.status, "value", after.status) or "")
    return planned.fields == frozenset({"status"}) and status_val in _DISABLE_STATUSES


def _record(objective_id: str) -> RecordRef:
    return RecordRef(ChangeRecordKind.OBJECTIVE, objective_id)


__all__ = [
    "OBJECTIVE_LEDGER_FIELDS",
    "ObjectiveWriter",
    "is_objective_disable_only",
    "objective_label",
    "objective_ledger_version",
    "objective_values",
    "planned_objective_creation",
    "planned_objective_update",
]

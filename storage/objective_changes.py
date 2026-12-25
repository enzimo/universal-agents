"""Objectives in the change ledger (``storage.change_ledger``): fields and writers.

An Objective is one ledger record of kind ``objective``, keyed by ``objective_id``.
Its tracked fields are the fields people and agents decide on and change:
definition fields (``title``, ``desired_outcome``, ``why``, ``horizon``,
``priority``, ``completion_policy``, ``success_criteria``, ``constraints``,
``non_goals``, ``requires_user_confirmation``, ``target_date``, ``needs``),
lifecycle ``status``, ``progress_summary`` / ``current_focus``, and per-entry
``measurements:<measurement_id>`` / ``proposals:<proposal_id>`` keys so
concurrent writes to unrelated measurements or proposals do not collide while
edits to the same entry still require a person's decision (C03). Runtime
bookkeeping (task links, plan links, event log, timestamps, custody owners) is
left out so background progress never triggers false change conflicts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from custom_messages.contracts.common_v1 import contract_sha256, format_decimal_string
from custom_messages.enums import ChangeRecordKind, ObjectiveMeasurementDirection, ObjectiveStatus
from storage.change_ledger_schema import ALL_FIELDS
from storage.change_ledger import (
    ChangeType,
    ChangeWriter,
    ChangeWriterKind,
    PlannedChange,
    RecordRef,
)

if TYPE_CHECKING:
    from custom_messages.records.objectives import (
        ObjectiveMeasurementRecord,
        ObjectiveProposalRecord,
        ObjectiveRecord,
    )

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
    "target_date",
    "needs",
    "status",
    "progress_summary",
    "current_focus",
)

MEASUREMENT_FIELD_PREFIX = "measurements:"
PROPOSAL_FIELD_PREFIX = "proposals:"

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


def _measurement_canonical_value(measurement: "ObjectiveMeasurementRecord") -> str:
    payload = {
        key: value
        for key, value in measurement.model_dump(mode="json").items()
        if key not in {"updated_at", "message_class"}
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _proposal_canonical_value(proposal: "ObjectiveProposalRecord") -> str:
    payload = {
        key: value
        for key, value in proposal.model_dump(mode="json").items()
        if key not in {"updated_at", "created_at", "message_class"}
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _format_measurement_value(
    measurement: "ObjectiveMeasurementRecord",
    *,
    highlight_dates: frozenset[str] = frozenset(),
) -> str:
    """Format a measurement with name, target, and newest/changed points first for briefs and Inbox cards."""

    unit = str(measurement.unit or "").strip()
    header = f"{measurement.name} ({unit})" if unit else str(measurement.name)
    unit_suffix = f" {unit}" if unit else ""
    higher = measurement.better_direction is ObjectiveMeasurementDirection.HIGHER
    if measurement.target is not None:
        comparator = ">=" if higher else "<="
        meta = f"target {comparator} {format_decimal_string(measurement.target)}{unit_suffix}"
    else:
        meta = "higher is better" if higher else "lower is better"
    points = list(measurement.points or ())
    if highlight_dates:
        highlighted = [p for p in reversed(points) if p.date in highlight_dates]
        rest = [p for p in reversed(points) if p.date not in highlight_dates]
        ordered = highlighted + rest
    else:
        ordered = list(reversed(points))
    if ordered:
        point_parts = [
            f"{p.date}: {format_decimal_string(p.value)}{unit_suffix}"
            + (f" ({p.note})" if p.note else "")
            for p in ordered
        ]
        points_text = "; ".join(point_parts)
    else:
        points_text = "no points"
    return f"{header} | {meta} | {points_text}"


def _format_proposal_value(proposal: "ObjectiveProposalRecord") -> str:
    """Format a proposal with its question, state, choice, and options first for briefs and Inbox cards."""

    labels = {opt.option_id: opt.label for opt in (proposal.options or ())}
    state_parts = [str(getattr(proposal.state, "value", proposal.state) or "")]
    if proposal.chosen_option_id:
        state_parts.append(f"chosen: {labels.get(proposal.chosen_option_id, proposal.chosen_option_id)}")
    if proposal.answer_summary:
        state_parts.append(f"answer: {proposal.answer_summary}")
    if proposal.recommended_option_id:
        state_parts.append(f"rec: {labels.get(proposal.recommended_option_id, proposal.recommended_option_id)}")
    option_parts = []
    for opt in proposal.options or ():
        detail = opt.label
        if opt.cost:
            detail += f" (cost: {opt.cost})"
        if opt.consequence:
            detail += f" -> {opt.consequence}"
        option_parts.append(detail)
    return f"{proposal.question} | {', '.join(state_parts)} | options: {'; '.join(option_parts)}"


def _scalar_objective_values(objective: "ObjectiveRecord") -> dict[str, str]:
    criteria = [
        {key: value for key, value in c.model_dump(mode="json").items() if key != "updated_at"}
        for c in (objective.success_criteria or ())
    ]
    needs = [
        {key: value for key, value in n.model_dump(mode="json").items() if key != "updated_at"}
        for n in (objective.needs or ())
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
        "target_date": str(objective.target_date or ""),
        "needs": json.dumps(needs, sort_keys=True, ensure_ascii=False),
        "status": str(getattr(objective.status, "value", objective.status) or ""),
        "progress_summary": str(objective.progress_summary or ""),
        "current_focus": str(objective.current_focus or ""),
    }


def _objective_canonical_values(objective: "ObjectiveRecord") -> dict[str, str]:
    values = _scalar_objective_values(objective)
    for measurement in objective.measurements or ():
        values[f"{MEASUREMENT_FIELD_PREFIX}{measurement.measurement_id}"] = _measurement_canonical_value(measurement)
    for proposal in objective.proposals or ():
        values[f"{PROPOSAL_FIELD_PREFIX}{proposal.proposal_id}"] = _proposal_canonical_value(proposal)
    return values


def objective_values(objective: "ObjectiveRecord") -> dict[str, str]:
    values = _scalar_objective_values(objective)
    for measurement in objective.measurements or ():
        values[f"{MEASUREMENT_FIELD_PREFIX}{measurement.measurement_id}"] = _format_measurement_value(measurement)
    for proposal in objective.proposals or ():
        values[f"{PROPOSAL_FIELD_PREFIX}{proposal.proposal_id}"] = _format_proposal_value(proposal)
    return values


def objective_ledger_version(objective: "ObjectiveRecord") -> str:
    """Digest of all ledger-tracked Objective fields (contract record_version regex)."""

    return contract_sha256({"objective_id": objective.objective_id, **_objective_canonical_values(objective)})


def planned_objective_creation(objective: "ObjectiveRecord") -> PlannedChange:
    return PlannedChange(
        _record(objective.objective_id),
        ChangeType.CREATE,
        label=objective_label(objective),
        fields=frozenset({ALL_FIELDS}),
        planned=objective_values(objective),
        planned_canonical=_objective_canonical_values(objective),
        coordination_key=(f"record:objective:{objective.objective_id}", ""),
    )


def _is_measurement_append_only(
    before: "ObjectiveRecord",
    after: "ObjectiveRecord",
    changed: frozenset[str],
) -> bool:
    """True when an update only adds new measurement series or new dated points (plus oldest-point thinning)."""

    from custom_messages.records.objectives import MAX_OBJECTIVE_MEASUREMENT_POINTS

    if not changed or not all(name.startswith(MEASUREMENT_FIELD_PREFIX) for name in changed):
        return False
    before_by_id = {m.measurement_id: m for m in (before.measurements or ())}
    after_by_id = {m.measurement_id: m for m in (after.measurements or ())}
    if not set(before_by_id).issubset(after_by_id):
        return False
    for name in changed:
        measurement_id = name[len(MEASUREMENT_FIELD_PREFIX) :]
        after_m = after_by_id.get(measurement_id)
        if after_m is None:
            return False
        before_m = before_by_id.get(measurement_id)
        if before_m is None:
            continue
        if (
            before_m.name != after_m.name
            or before_m.unit != after_m.unit
            or before_m.target != after_m.target
            or before_m.better_direction != after_m.better_direction
        ):
            return False
        before_pts = {p.date: (p.value, p.note) for p in (before_m.points or ())}
        after_pts = {p.date: (p.value, p.note) for p in (after_m.points or ())}
        added_dates = set(after_pts) - set(before_pts)
        if not added_dates:
            return False
        for shared_date in set(before_pts) & set(after_pts):
            if before_pts[shared_date] != after_pts[shared_date]:
                return False
        dropped_dates = set(before_pts) - set(after_pts)
        if dropped_dates:
            if len(after_pts) != MAX_OBJECTIVE_MEASUREMENT_POINTS:
                return False
            if max(dropped_dates) >= min(after_pts):
                return False
    return True


def planned_objective_update(
    before: "ObjectiveRecord",
    after: "ObjectiveRecord",
    *,
    current_version: str,
) -> PlannedChange:
    now_canonical = _objective_canonical_values(before)
    next_canonical = _objective_canonical_values(after)
    all_keys = set(now_canonical) | set(next_canonical)
    changed = frozenset(
        name for name in all_keys if next_canonical.get(name, "") != now_canonical.get(name, "")
    )
    current = objective_values(before)
    next_display = objective_values(after)
    before_meas = {m.measurement_id: m for m in (before.measurements or ())}
    after_meas = {m.measurement_id: m for m in (after.measurements or ())}
    planned_display: dict[str, str] = {}
    for name in sorted(changed):
        current.setdefault(name, "")
        if name.startswith(MEASUREMENT_FIELD_PREFIX):
            mid = name[len(MEASUREMENT_FIELD_PREFIX) :]
            bm = before_meas.get(mid)
            am = after_meas.get(mid)
            if bm is not None and am is not None:
                b_pts = {p.date: (p.value, p.note) for p in (bm.points or ())}
                a_pts = {p.date: (p.value, p.note) for p in (am.points or ())}
                diff_dates = frozenset(
                    d for d in (set(b_pts) | set(a_pts)) if b_pts.get(d) != a_pts.get(d)
                )
                current[name] = _format_measurement_value(bm, highlight_dates=diff_dates)
                planned_display[name] = _format_measurement_value(am, highlight_dates=diff_dates)
                continue
        planned_display[name] = next_display.get(name, "")
    change_type = (
        ChangeType.APPEND
        if _is_measurement_append_only(before, after, changed)
        else ChangeType.CHANGE
    )
    return PlannedChange(
        _record(before.objective_id),
        change_type,
        label=objective_label(before),
        fields=changed,
        current=current,
        planned=planned_display,
        current_version=current_version,
        planned_canonical={name: next_canonical.get(name, "") for name in sorted(changed)},
        coordination_key=(f"record:objective:{before.objective_id}", ""),
    )


def is_objective_disable_only(planned: PlannedChange, after: "ObjectiveRecord") -> bool:
    """True when an update only pauses, cancels, abandons, or deletes an Objective (never waits, §7.10)."""

    status_val = str(getattr(after.status, "value", after.status) or "")
    return planned.fields == frozenset({"status"}) and status_val in _DISABLE_STATUSES


def _record(objective_id: str) -> RecordRef:
    return RecordRef(ChangeRecordKind.OBJECTIVE, objective_id)


__all__ = [
    "MEASUREMENT_FIELD_PREFIX",
    "OBJECTIVE_LEDGER_FIELDS",
    "PROPOSAL_FIELD_PREFIX",
    "ObjectiveWriter",
    "is_objective_disable_only",
    "objective_label",
    "objective_ledger_version",
    "objective_values",
    "planned_objective_creation",
    "planned_objective_update",
]

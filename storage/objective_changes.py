"""Objectives in the change ledger (``storage.change_ledger``): fields and writers.

An Objective is one ledger record of kind ``objective``, keyed by ``objective_id``.
Its tracked fields are the fields people and agents decide on and change:
definition fields (``title``, ``desired_outcome``, ``why``, ``horizon``,
``priority``, ``completion_policy``, ``success_criteria``, ``constraints``,
``non_goals``, ``requires_user_confirmation``, ``target_date``, ``needs``),
lifecycle ``status``, ``progress_summary`` / ``current_focus``, and per-entry
``measurements:<measurement_id>`` (for new series, removals, and metadata edits),
``measurement_names:<normalized_name>`` (recorded alongside series creation,
removal, and metadata edits so removing a series and re-recording a point by
name meet on one key, F4/C48), ``measurements:<measurement_id>:<date>`` (for
individual point appends and corrections), ``proposals:<proposal_id>``, and
``plan_steps:<plan_id>:<step_id>`` keys so concurrent writes to unrelated
measurements, dates, proposals, or plan steps do not collide while edits to the
same entry (or a series-level change overlapping a recent point append) still
require a person's decision (C03, C16, F2, F4). Runtime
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
    MEASUREMENT_FIELD_PREFIX,
    PLAN_STEP_FIELD_PREFIX,
    PROPOSAL_FIELD_PREFIX,
    ChangeType,
    ChangeWriter,
    ChangeWriterKind,
    PlannedChange,
    RecordRef,
    measurement_name_field_key,
)

if TYPE_CHECKING:
    from custom_messages.records.objectives import (
        ObjectiveMeasurementPoint,
        ObjectiveMeasurementRecord,
        ObjectiveProposalOption,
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


def _measurement_point_canonical_value(point: "ObjectiveMeasurementPoint") -> str:
    return json.dumps(point.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)


def _proposal_canonical_value(proposal: "ObjectiveProposalRecord") -> str:
    payload = {
        key: value
        for key, value in proposal.model_dump(mode="json").items()
        if key not in {"updated_at", "created_at", "message_class"}
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _measurement_header_and_meta(measurement: "ObjectiveMeasurementRecord") -> tuple[str, str, str]:
    unit = str(measurement.unit or "").strip()
    header = f"{measurement.name} ({unit})" if unit else str(measurement.name)
    unit_suffix = f" {unit}" if unit else ""
    higher = measurement.better_direction is ObjectiveMeasurementDirection.HIGHER
    if measurement.target is not None:
        comparator = ">=" if higher else "<="
        meta = f"target {comparator} {format_decimal_string(measurement.target)}{unit_suffix}"
    else:
        meta = "higher is better" if higher else "lower is better"
    return header, meta, unit_suffix


def _format_measurement_point(point: "ObjectiveMeasurementPoint", unit_suffix: str) -> str:
    return f"{point.date}: {format_decimal_string(point.value)}{unit_suffix}" + (
        f" ({point.note})" if point.note else ""
    )


def _format_measurement_point_value(
    measurement: "ObjectiveMeasurementRecord", point_date: str
) -> str:
    """Format one dated point with its series header and metadata for briefs and Inbox cards."""

    header, meta, unit_suffix = _measurement_header_and_meta(measurement)
    point = next((p for p in (measurement.points or ()) if p.date == point_date), None)
    point_text = _format_measurement_point(point, unit_suffix) if point is not None else f"{point_date}: (missing)"
    return f"{header} | {meta} | {point_text}"


def _format_measurement_value(
    measurement: "ObjectiveMeasurementRecord",
    *,
    highlight_dates: frozenset[str] = frozenset(),
) -> str:
    """Format a measurement with name, target, and newest/changed points first for briefs and Inbox cards."""

    header, meta, unit_suffix = _measurement_header_and_meta(measurement)
    points = list(measurement.points or ())
    if highlight_dates:
        highlighted = [p for p in reversed(points) if p.date in highlight_dates]
        rest = [p for p in reversed(points) if p.date not in highlight_dates]
        ordered = highlighted + rest
    else:
        ordered = list(reversed(points))
    if ordered:
        point_parts = [_format_measurement_point(p, unit_suffix) for p in ordered]
        points_text = "; ".join(point_parts)
    else:
        points_text = "no points"
    return f"{header} | {meta} | {points_text}"


def _diff_excerpt(text: str, other: str, *, max_len: int = 110) -> str:
    """When ``text`` is long and differs from ``other`` late, center the excerpt around the first difference."""

    if len(text) <= max_len or text == other:
        return text
    limit = min(len(text), len(other))
    first_diff = 0
    while first_diff < limit and text[first_diff] == other[first_diff]:
        first_diff += 1
    if first_diff < max_len - 24:
        return text
    start = max(0, first_diff - 20)
    if start > 0:
        space = text.find(" ", start, min(len(text), first_diff))
        if space != -1 and first_diff - (space + 1) >= 8:
            start = space + 1
        avail = max_len - 1
        window = text[start:]
        if len(window) > avail:
            window = window[: avail - 1].rstrip() + "…"
        return "…" + window
    return text[: max_len - 1].rstrip() + "…"


def _format_proposal_option(
    opt: "ObjectiveProposalOption",
    *,
    compare_to: "ObjectiveProposalOption | None" = None,
) -> str:
    if compare_to is None:
        detail = opt.label
        if opt.cost:
            detail += f" (cost: {opt.cost})"
        if opt.consequence:
            detail += f" -> {opt.consequence}"
        return detail
    # For a modified option, show the label and only the parts that actually changed (C24).
    detail = opt.label
    if opt.cost != compare_to.cost:
        cost_text = _diff_excerpt(opt.cost, compare_to.cost) if opt.cost else "(none)"
        detail += f" (cost: {cost_text})"
    if opt.consequence != compare_to.consequence:
        cons_text = _diff_excerpt(opt.consequence, compare_to.consequence) if opt.consequence else "(none)"
        detail += f" -> {cons_text}"
    return detail


def _format_proposal_value(
    proposal: "ObjectiveProposalRecord",
    *,
    compare_to: "ObjectiveProposalRecord | None" = None,
) -> str:
    """Format a proposal with its question header and differing parts first for briefs and Inbox cards."""

    labels = {opt.option_id: opt.label for opt in (proposal.options or ())}
    state_val = str(getattr(proposal.state, "value", proposal.state) or "")
    chosen_text = (
        f"chosen: {labels.get(proposal.chosen_option_id, proposal.chosen_option_id)}"
        if proposal.chosen_option_id
        else None
    )
    answer_text = f"answer: {proposal.answer_summary}" if proposal.answer_summary else None
    rec_text = (
        f"rec: {labels.get(proposal.recommended_option_id, proposal.recommended_option_id)}"
        if proposal.recommended_option_id
        else None
    )
    options = list(proposal.options or ())

    if compare_to is None:
        state_parts = [state_val]
        if chosen_text:
            state_parts.append(chosen_text)
        if answer_text:
            state_parts.append(answer_text)
        if rec_text:
            state_parts.append(rec_text)
        option_parts = [_format_proposal_option(opt) for opt in options]
        return f"{proposal.question} | {', '.join(state_parts)} | options: {'; '.join(option_parts)}"

    other_state_val = str(getattr(compare_to.state, "value", compare_to.state) or "")
    other_opts_by_id = {opt.option_id: opt for opt in (compare_to.options or ())}

    diff_meta: list[str] = []
    same_meta: list[str] = []

    if state_val != other_state_val:
        diff_meta.append(state_val)
    else:
        same_meta.append(state_val)

    if proposal.chosen_option_id != compare_to.chosen_option_id:
        diff_meta.append(chosen_text or "chosen: (none)")
    elif chosen_text:
        same_meta.append(chosen_text)

    if proposal.answer_summary != compare_to.answer_summary:
        diff_meta.append(answer_text or "answer: (none)")
    elif answer_text:
        same_meta.append(answer_text)

    if proposal.recommended_option_id != compare_to.recommended_option_id:
        diff_meta.append(rec_text or "rec: (none)")
    elif rec_text:
        same_meta.append(rec_text)

    diff_opts: list[str] = []
    same_opts: list[str] = []
    for opt in options:
        other_opt = other_opts_by_id.get(opt.option_id)
        if (
            other_opt is None
            or opt.label != other_opt.label
            or opt.cost != other_opt.cost
            or opt.consequence != other_opt.consequence
        ):
            diff_opts.append(_format_proposal_option(opt, compare_to=other_opt))
        else:
            same_opts.append(_format_proposal_option(opt))
    # Also surface options present only on compare_to so deletions show as a diff.
    ordered_opts = diff_opts + same_opts
    opts_changed = bool(diff_opts) or set(other_opts_by_id) != {opt.option_id for opt in options}

    sections: list[str] = []
    if diff_meta:
        sections.append(", ".join(diff_meta))
    if opts_changed and ordered_opts:
        sections.append(f"options: {'; '.join(ordered_opts)}")
    if same_meta:
        sections.append(", ".join(same_meta))
    if not opts_changed and ordered_opts:
        sections.append(f"options: {'; '.join(ordered_opts)}")
    return f"{proposal.question} | {' | '.join(sections)}"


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


def planned_objective_update(
    before: "ObjectiveRecord",
    after: "ObjectiveRecord",
    *,
    current_version: str,
) -> PlannedChange:
    from custom_messages.records.objectives import MAX_OBJECTIVE_MEASUREMENT_POINTS

    now_scalars = _scalar_objective_values(before)
    next_scalars = _scalar_objective_values(after)
    current = objective_values(before)
    next_display = objective_values(after)

    changed_keys: set[str] = set()
    planned_display: dict[str, str] = {}
    planned_canonical: dict[str, str] = {}
    append_only = True

    # 1. Scalar fields.
    for name in sorted(set(now_scalars) | set(next_scalars)):
        if next_scalars.get(name, "") != now_scalars.get(name, ""):
            changed_keys.add(name)
            current.setdefault(name, "")
            planned_display[name] = next_scalars.get(name, "")
            planned_canonical[name] = next_scalars.get(name, "")
            append_only = False

    # 2. Proposals (per-proposal key, with differing fields surfaced first).
    before_props = {p.proposal_id: p for p in (before.proposals or ())}
    after_props = {p.proposal_id: p for p in (after.proposals or ())}
    for pid in sorted(set(before_props) | set(after_props)):
        bp = before_props.get(pid)
        ap = after_props.get(pid)
        b_canon = _proposal_canonical_value(bp) if bp is not None else ""
        a_canon = _proposal_canonical_value(ap) if ap is not None else ""
        if b_canon == a_canon:
            continue
        key = f"{PROPOSAL_FIELD_PREFIX}{pid}"
        changed_keys.add(key)
        append_only = False
        if bp is not None and ap is not None:
            current[key] = _format_proposal_value(bp, compare_to=ap)
            planned_display[key] = _format_proposal_value(ap, compare_to=bp)
        else:
            current.setdefault(key, "")
            planned_display[key] = next_display.get(key, "")
        planned_canonical[key] = a_canon

    # 3. Measurements: series key for new/removed/metadata edits, per-point key for point-only edits (C16).
    before_meas = {m.measurement_id: m for m in (before.measurements or ())}
    after_meas = {m.measurement_id: m for m in (after.measurements or ())}
    for mid in sorted(set(before_meas) | set(after_meas)):
        bm = before_meas.get(mid)
        am = after_meas.get(mid)
        b_canon = _measurement_canonical_value(bm) if bm is not None else ""
        a_canon = _measurement_canonical_value(am) if am is not None else ""
        if b_canon == a_canon:
            continue
        series_key = f"{MEASUREMENT_FIELD_PREFIX}{mid}"
        if bm is None and am is not None:
            # Brand-new measurement series: append-only, keyed at series id and
            # normalized name so concurrent removal/rename + by-name recreation
            # overlap on one ledger key (F4, C48).
            name_key = measurement_name_field_key(am.name)
            changed_keys.add(series_key)
            changed_keys.add(name_key)
            current.setdefault(series_key, "")
            current.setdefault(name_key, "")
            planned_display[series_key] = next_display.get(series_key, "")
            planned_canonical[series_key] = a_canon
            continue
        if bm is not None and am is None:
            # Series removal: CHANGE at series id and normalized name (overlaps
            # both id-targeted points and by-name re-creations, F4, C48).
            changed_keys.add(series_key)
            changed_keys.add(measurement_name_field_key(bm.name))
            append_only = False
            planned_display[series_key] = ""
            planned_canonical[series_key] = ""
            continue
        assert bm is not None and am is not None
        meta_changed = (
            bm.name != am.name
            or bm.unit != am.unit
            or bm.target != am.target
            or bm.better_direction != am.better_direction
        )
        b_pts = {p.date: p for p in (bm.points or ())}
        a_pts = {p.date: p for p in (am.points or ())}
        added_dates = set(a_pts) - set(b_pts)
        removed_dates = set(b_pts) - set(a_pts)
        modified_dates = {
            d
            for d in (set(b_pts) & set(a_pts))
            if (b_pts[d].value, b_pts[d].note) != (a_pts[d].value, a_pts[d].note)
        }
        if meta_changed:
            # Metadata edit: CHANGE at series id and normalized name(s) (overlaps
            # all points of this series and any concurrent by-name recreation after rename).
            changed_keys.add(series_key)
            changed_keys.add(measurement_name_field_key(bm.name))
            changed_keys.add(measurement_name_field_key(am.name))
            append_only = False
            diff_dates = frozenset(added_dates | removed_dates | modified_dates)
            current[series_key] = _format_measurement_value(bm, highlight_dates=diff_dates)
            planned_display[series_key] = _format_measurement_value(am, highlight_dates=diff_dates)
            planned_canonical[series_key] = a_canon
            continue

        is_thinning = (
            bool(removed_dates)
            and bool(added_dates)
            and not modified_dates
            and len(a_pts) == MAX_OBJECTIVE_MEASUREMENT_POINTS
            and max(removed_dates) < min(a_pts)
        )
        is_pure_point_append = bool(added_dates) and not modified_dates and (not removed_dates or is_thinning)
        if is_pure_point_append:
            # Point append (with optional oldest-point thinning): per-point APPEND keys.
            for d in sorted(added_dates):
                pt_key = f"{series_key}:{d}"
                changed_keys.add(pt_key)
                current.setdefault(pt_key, "")
                planned_display[pt_key] = _format_measurement_point_value(am, d)
                planned_canonical[pt_key] = _measurement_point_canonical_value(a_pts[d])
        else:
            # Correction or non-thinning removal of existing point(s): per-point CHANGE keys.
            append_only = False
            for d in sorted(modified_dates | removed_dates | added_dates):
                pt_key = f"{series_key}:{d}"
                changed_keys.add(pt_key)
                current[pt_key] = _format_measurement_point_value(bm, d) if d in b_pts else ""
                planned_display[pt_key] = _format_measurement_point_value(am, d) if d in a_pts else ""
                planned_canonical[pt_key] = (
                    _measurement_point_canonical_value(a_pts[d]) if d in a_pts else ""
                )

    changed = frozenset(changed_keys)
    change_type = ChangeType.APPEND if (changed and append_only) else ChangeType.CHANGE
    return PlannedChange(
        _record(before.objective_id),
        change_type,
        label=objective_label(before),
        fields=changed,
        current=current,
        planned=planned_display,
        current_version=current_version,
        planned_canonical=planned_canonical,
        coordination_key=(f"record:objective:{before.objective_id}", ""),
    )


def _format_plan_step_dates_value(
    step_title: str,
    expected_start: str | None,
    expected_end: str | None,
) -> str:
    start_text = expected_start or "(none)"
    end_text = expected_end or "(none)"
    label = " ".join(str(step_title or "").split()).strip() or "step"
    return f"{label} | expected_start: {start_text}, expected_end: {end_text}"


def objective_plan_step_ledger_version(
    objective: "ObjectiveRecord",
    *,
    plan_id: str,
    step_id: str,
    expected_start: str | None,
    expected_end: str | None,
) -> str:
    """Digest combining the Objective's ledger version with one plan step's current dates (F2)."""

    return contract_sha256(
        {
            "objective_ledger_version": objective_ledger_version(objective),
            "plan_id": plan_id,
            "step_id": step_id,
            "expected_start": expected_start,
            "expected_end": expected_end,
        }
    )


def planned_objective_plan_step_dates_update(
    objective: "ObjectiveRecord",
    *,
    plan_id: str,
    step_id: str,
    step_title: str,
    old_expected_start: str | None,
    old_expected_end: str | None,
    new_expected_start: str | None,
    new_expected_end: str | None,
) -> tuple[PlannedChange, str]:
    """Build a per-step ``PlannedChange`` and post-change ledger version for ``set_step_dates`` (F2)."""

    field_key = f"{PLAN_STEP_FIELD_PREFIX}{plan_id}:{step_id}"
    current_values = objective_values(objective)
    current_values[field_key] = _format_plan_step_dates_value(
        step_title, old_expected_start, old_expected_end
    )
    planned_display = {
        field_key: _format_plan_step_dates_value(
            step_title, new_expected_start, new_expected_end
        )
    }
    planned_canonical = {
        field_key: json.dumps(
            {
                "expected_start": new_expected_start,
                "expected_end": new_expected_end,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
    }
    before_version = objective_plan_step_ledger_version(
        objective,
        plan_id=plan_id,
        step_id=step_id,
        expected_start=old_expected_start,
        expected_end=old_expected_end,
    )
    after_version = objective_plan_step_ledger_version(
        objective,
        plan_id=plan_id,
        step_id=step_id,
        expected_start=new_expected_start,
        expected_end=new_expected_end,
    )
    planned = PlannedChange(
        _record(objective.objective_id),
        ChangeType.CHANGE,
        label=objective_label(objective),
        fields=frozenset({field_key}),
        current=current_values,
        planned=planned_display,
        current_version=before_version,
        planned_canonical=planned_canonical,
        coordination_key=(f"record:objective:{objective.objective_id}", ""),
    )
    return planned, after_version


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
    "objective_plan_step_ledger_version",
    "objective_values",
    "planned_objective_creation",
    "planned_objective_plan_step_dates_update",
    "planned_objective_update",
]

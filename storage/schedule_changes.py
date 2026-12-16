"""Schedules in the change ledger (``storage.change_ledger``): fields and writers.

A schedule is one ledger record of kind ``schedule``, keyed by ``schedule_id``.
Its tracked fields are the fields people and agents decide on and edit
(name, instruction, interval/cron/timezone, repeat count, enabled, pause,
expiration, linked Objective, schedule/action kind, notification policy).
Scheduler advances (``update_after_fire``), claims, run permits, run notes,
and expiration pruning are runtime upkeep and pass no ``ScheduleWriter``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from custom_messages.contracts.common_v1 import contract_sha256
from custom_messages.enums import ChangeRecordKind
from storage.change_ledger_schema import ALL_FIELDS
from storage.change_ledger import (
    ChangeType,
    ChangeWriter,
    ChangeWriterKind,
    PlannedChange,
    RecordRef,
)

SCHEDULE_LEDGER_FIELDS = (
    "schedule_name",
    "instruction",
    "interval_ms",
    "cron_expression",
    "cron_timezone",
    "next_fire_at",
    "repeat_count",
    "enabled",
    "paused_until",
    "expires_at_utc",
    "objective_id",
    "schedule_kind",
    "action_type",
    "notify",
    "evidence_required",
    "notify_on_failure",
)

# Fields whose edits automatically recompute next_fire_at from wall-clock time;
# excluding the derived next_fire_at from planned_fields keeps an approved
# interval/cron edit's canonical digest stable when re-sent later (C21).
_TIMING_RECOMPUTE_FIELDS = frozenset({"interval_ms", "cron_expression", "cron_timezone"})


@dataclass(frozen=True)
class ScheduleWriter:
    """Who changes a schedule: the team whose ledger records it and the verified writer."""

    team_id: str
    writer: ChangeWriter

    @classmethod
    def system(cls, team_id: str) -> "ScheduleWriter":
        return cls(team_id=team_id, writer=ChangeWriter(ChangeWriterKind.SYSTEM))

    @classmethod
    def person(cls, team_id: str, person_id: str) -> "ScheduleWriter":
        return cls(team_id=team_id, writer=ChangeWriter(ChangeWriterKind.PERSON, person_id=person_id))


def _load_json_dict(raw: Any) -> dict[str, Any]:
    if not raw:
        return {}
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError):
        return {}


def _extract_instruction(schedule_doc: Mapping[str, Any], payload_doc: Mapping[str, Any]) -> str:
    payload = schedule_doc.get("payload")
    if isinstance(payload, Mapping):
        for key in ("problem_statement", "content", "message", "text"):
            val = payload.get(key)
            if isinstance(val, str) and val:
                return val
    for key in ("problem_statement", "content", "message", "text"):
        val = payload_doc.get(key)
        if isinstance(val, str) and val:
            return val
    return ""


def schedule_row_label(schedule_id: str, row: Optional[Mapping[str, Any]]) -> str:
    if row is not None:
        name = str(row.get("schedule_name") or "").strip()
        if name:
            return name
        schedule_doc = _load_json_dict(row.get("schedule_json"))
        doc_name = str(schedule_doc.get("schedule_name") or "").strip()
        if doc_name:
            return doc_name
    return schedule_id


def schedule_row_values(row: Mapping[str, Any]) -> dict[str, str]:
    schedule_doc = _load_json_dict(row.get("schedule_json"))
    payload_doc = _load_json_dict(row.get("payload_json"))
    memory_doc = schedule_doc.get("schedule_memory")
    if not isinstance(memory_doc, Mapping):
        memory_doc = {}
    policy_doc = memory_doc.get("policy")
    if not isinstance(policy_doc, Mapping):
        policy_doc = {}
    enabled_raw = row.get("enabled")
    if enabled_raw is None:
        enabled_raw = schedule_doc.get("enabled", True)
    enabled_bool = bool(int(enabled_raw)) if isinstance(enabled_raw, (int, bool)) else bool(enabled_raw)
    interval_raw = row.get("interval_ms")
    if interval_raw is None:
        interval_raw = schedule_doc.get("interval_ms")
    repeat_raw = row.get("repeat_count")
    if repeat_raw is None:
        repeat_raw = schedule_doc.get("repeat_count")
    notify_on_failure = policy_doc.get("notify_on_failure")
    return {
        "schedule_name": str(row.get("schedule_name") or schedule_doc.get("schedule_name") or ""),
        "instruction": _extract_instruction(schedule_doc, payload_doc),
        "interval_ms": "" if interval_raw is None else str(interval_raw),
        "cron_expression": str(row.get("cron_expression") or schedule_doc.get("cron_expression") or ""),
        "cron_timezone": str(schedule_doc.get("cron_timezone") or ""),
        "next_fire_at": str(row.get("next_fire_at") or schedule_doc.get("next_fire_at") or ""),
        "repeat_count": "" if repeat_raw is None else str(repeat_raw),
        "enabled": "enabled" if enabled_bool else "disabled",
        "paused_until": str(row.get("paused_until") or schedule_doc.get("paused_until") or ""),
        "expires_at_utc": str(row.get("expires_at_utc") or schedule_doc.get("expires_at_utc") or ""),
        "objective_id": str(row.get("objective_id") or schedule_doc.get("objective_id") or ""),
        "schedule_kind": str(memory_doc.get("schedule_kind") or ""),
        "action_type": str(row.get("action_type") or schedule_doc.get("action_type") or "task"),
        "notify": str(policy_doc.get("notify") or ""),
        "evidence_required": str(policy_doc.get("evidence_required") or ""),
        "notify_on_failure": "" if notify_on_failure is None else ("yes" if notify_on_failure else "no"),
    }


def schedule_row_ledger_version(schedule_id: str, row: Mapping[str, Any]) -> str:
    """Digest of all ledger-tracked schedule fields (contract record_version regex)."""

    return contract_sha256({"schedule_id": schedule_id, **schedule_row_values(row)})


def planned_schedule_write(
    schedule_id: str,
    before_row: Optional[Mapping[str, Any]],
    *,
    columns: Mapping[str, Any],
    insert: bool,
    delete: bool,
) -> tuple[PlannedChange, str, bool]:
    """Build ``(planned_change, after_version, skip_conflict)`` for a ``write_locked`` mutation."""

    record = RecordRef(ChangeRecordKind.SCHEDULE, schedule_id)
    coord_key = (f"record:schedule:{schedule_id}", "")
    if delete:
        before_vals = schedule_row_values(before_row or {})
        before_ver = schedule_row_ledger_version(schedule_id, before_row or {})
        planned = PlannedChange(
            record,
            ChangeType.CHANGE,
            label=schedule_row_label(schedule_id, before_row),
            fields=frozenset({ALL_FIELDS}),
            current=before_vals,
            current_version=before_ver,
            coordination_key=coord_key,
        )
        return planned, f"deleted_{before_ver[:100]}", False

    if insert:
        after_row = {**columns, "schedule_id": schedule_id}
        after_vals = schedule_row_values(after_row)
        after_ver = schedule_row_ledger_version(schedule_id, after_row)
        planned = PlannedChange(
            record,
            ChangeType.CREATE,
            label=schedule_row_label(schedule_id, after_row),
            fields=frozenset({ALL_FIELDS}),
            planned=after_vals,
            coordination_key=coord_key,
        )
        return planned, after_ver, False

    before_map = dict(before_row or {})
    after_row = {**before_map, **columns}
    before_vals = schedule_row_values(before_map)
    after_vals = schedule_row_values(after_row)
    before_ver = schedule_row_ledger_version(schedule_id, before_map)
    after_ver = schedule_row_ledger_version(schedule_id, after_row)
    changed = frozenset(name for name in SCHEDULE_LEDGER_FIELDS if after_vals[name] != before_vals[name])
    if changed & _TIMING_RECOMPUTE_FIELDS:
        # C21: An interval/cron/timezone change recomputes next_fire_at from wall-clock time;
        # omit the derived next_fire_at so an approved re-send matches the exact planned digest,
        # while keeping explicit next_fire_at re-timing edits (e.g. one-time reminders) checked.
        changed = changed - {"next_fire_at"}
    planned = PlannedChange(
        record,
        ChangeType.CHANGE,
        label=schedule_row_label(schedule_id, before_map),
        fields=changed,
        current=before_vals,
        planned={name: after_vals[name] for name in sorted(changed)},
        current_version=before_ver,
        coordination_key=coord_key,
    )
    return planned, after_ver, is_schedule_disable_only(planned, after_vals)


def is_schedule_disable_only(planned: PlannedChange, after_vals: Mapping[str, str]) -> bool:
    """True when an update only disables or pauses a schedule (turning something off never waits, §7.10)."""

    if not planned.fields or not (planned.fields <= {"enabled", "paused_until"}):
        return False
    if "enabled" in planned.fields and after_vals.get("enabled") != "disabled":
        return False
    if "paused_until" in planned.fields and not after_vals.get("paused_until"):
        return False
    return True


__all__ = [
    "SCHEDULE_LEDGER_FIELDS",
    "ScheduleWriter",
    "is_schedule_disable_only",
    "planned_schedule_write",
    "schedule_row_label",
    "schedule_row_ledger_version",
    "schedule_row_values",
]

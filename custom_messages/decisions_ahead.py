"""Pre-approved lead ``decisions_ahead`` validation and model-shorthand normalization (11A.5, A3, C01).

The team lead may attach up to 8 ``common.$defs.decision_ahead`` entries on a delegated
``task.request`` (or schedule):
- ``forward_result_to_person``: when the subtask completes (or returns partial) AND the root
  request is still open, unstopped, unpaused, and has zero other open subtasks, ``team_services``
  atomically closes root custody, forwards the subtask's verbatim result (including ``text_file``
  and ``artifacts``) to the person's gateway edge with ``forwarded_from_task_id``, and emits
  ``ledger.fact(decision_ahead_used)`` so the lead terminalizes locally in 0 turns (C01).
- ``forward_progress_to_person``: when the subtask sends ``task.progress`` while root custody is
  open, ``team_services`` emits ``person.notify`` (``reason.code='delegated_work_progress'``) to
  the person's gateway edge and ``ledger.fact(decision_ahead_used)`` to the lead in 0 turns.
- ``forward_steering_to_holders``: validated and persisted for Step 5 steering runtime.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import re
from typing import Any

from id_generation import new_id

DECISION_FORWARD_RESULT = "forward_result_to_person"
DECISION_FORWARD_PROGRESS = "forward_progress_to_person"
DECISION_FORWARD_STEERING = "forward_steering_to_holders"

VALID_DECISION_AHEAD_KINDS = frozenset(
    {
        DECISION_FORWARD_RESULT,
        DECISION_FORWARD_PROGRESS,
        DECISION_FORWARD_STEERING,
    }
)
MAX_DECISIONS_AHEAD = 8
_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$")


class DecisionAheadValidationError(ValueError):
    """Raised when ``decisions_ahead`` contains an invalid entry, duplicate, or unauthorized sender."""


@dataclass(frozen=True)
class DecisionAheadEntry:
    """One validated ``common.$defs.decision_ahead`` entry."""

    decision_id: str
    kind: str

    def to_wire_dict(self) -> dict[str, str]:
        return {"decision_id": self.decision_id, "kind": self.kind}


def validate_decisions_ahead(
    raw: Any,
    *,
    sender_authorized: bool = True,
    allow_string_shorthand: bool = False,
) -> tuple[DecisionAheadEntry, ...]:
    """Validate and normalize ``work.decisions_ahead`` (max 8, unique kind & decision_id, lead-only)."""

    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise DecisionAheadValidationError("decisions_ahead must be a list.")
    if not raw:
        return ()
    if not sender_authorized:
        raise DecisionAheadValidationError("Only the team lead or trusted schedule runtime may set decisions_ahead.")
    if len(raw) > MAX_DECISIONS_AHEAD:
        raise DecisionAheadValidationError(
            f"decisions_ahead allows at most {MAX_DECISIONS_AHEAD} entries, got {len(raw)}."
        )

    entries: list[DecisionAheadEntry] = []
    seen_ids: set[str] = set()
    seen_kinds: set[str] = set()
    for idx, item in enumerate(raw):
        if isinstance(item, DecisionAheadEntry):
            decision_id = item.decision_id.strip()
            kind = item.kind.strip()
        elif allow_string_shorthand and isinstance(item, str):
            kind = item.strip()
            decision_id = new_id("da")
        elif isinstance(item, Mapping):
            raw_kind = item.get("kind")
            raw_id = item.get("decision_id")
            if not isinstance(raw_kind, str) or not raw_kind.strip():
                raise DecisionAheadValidationError(f"decisions_ahead[{idx}] requires non-empty string kind.")
            kind = raw_kind.strip()
            if not isinstance(raw_id, str) or not raw_id.strip():
                raise DecisionAheadValidationError(f"decisions_ahead[{idx}] requires non-empty decision_id.")
            decision_id = raw_id.strip()
        else:
            raise DecisionAheadValidationError(f"decisions_ahead[{idx}] must be an object with decision_id and kind.")

        if kind not in VALID_DECISION_AHEAD_KINDS:
            raise DecisionAheadValidationError(f"Unsupported decisions_ahead kind: {kind!r}.")
        if not _RECORD_ID_RE.fullmatch(decision_id):
            raise DecisionAheadValidationError(f"Invalid decisions_ahead decision_id: {decision_id!r}.")
        if decision_id in seen_ids:
            raise DecisionAheadValidationError(f"Duplicate decisions_ahead decision_id: {decision_id!r}.")
        if kind in seen_kinds:
            raise DecisionAheadValidationError(f"Duplicate decisions_ahead kind: {kind!r}.")
        seen_ids.add(decision_id)
        seen_kinds.add(kind)
        entries.append(DecisionAheadEntry(decision_id=decision_id, kind=kind))
    return tuple(entries)


def normalize_model_decisions_ahead(raw: Any) -> list[dict[str, str]]:
    """Convert model-supplied kind names or dicts into wire ``decision_ahead`` dicts with generated IDs."""

    entries = validate_decisions_ahead(
        raw,
        sender_authorized=True,
        allow_string_shorthand=True,
    )
    return [entry.to_wire_dict() for entry in entries]


__all__ = [
    "DECISION_FORWARD_PROGRESS",
    "DECISION_FORWARD_RESULT",
    "DECISION_FORWARD_STEERING",
    "DecisionAheadEntry",
    "DecisionAheadValidationError",
    "MAX_DECISIONS_AHEAD",
    "VALID_DECISION_AHEAD_KINDS",
    "normalize_model_decisions_ahead",
    "validate_decisions_ahead",
]

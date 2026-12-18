"""Pure work-ledger label parsing, visibility-scope, and error value types (DS, CP6d)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re
from typing import Optional

from storage.work_ledger_sql import (
    LABEL_KIND_BY_PREFIX,
    WorkLedgerLabelRow,
    WorkLedgerTaskRow,
    format_short_label,
    format_task_label,
)

_TASK_ONLY_RE = re.compile(r"^[Tt]([1-9][0-9]*)$")
_SHORT_LABEL_RE = re.compile(r"^([SsQqAaRr])([1-9][0-9]*)$")
_QUALIFIED_LABEL_RE = re.compile(r"^[Tt]([1-9][0-9]*)\.([SsQqAaRr])([1-9][0-9]*)$")


@dataclass(frozen=True)
class ParsedLabelRef:
    """Structured result of parsing a short or qualified work ledger label."""

    raw: str
    task_number: Optional[int]
    label_kind: Optional[str]  # None for task-only T<n>
    label_number: Optional[int]

    @property
    def is_task_only(self) -> bool:
        return self.task_number is not None and self.label_kind is None

    @property
    def is_qualified(self) -> bool:
        return self.task_number is not None and self.label_kind is not None

    @property
    def normalized(self) -> str:
        if self.is_task_only:
            assert self.task_number is not None
            return format_task_label(self.task_number)
        assert self.label_kind is not None and self.label_number is not None
        short = format_short_label(self.label_kind, self.label_number)
        if self.task_number is not None:
            return f"{format_task_label(self.task_number)}.{short}"
        return short


def parse_label_ref(raw: str) -> Optional[ParsedLabelRef]:
    """Parse ``T<n>``, ``S/Q/A/R<n>``, or ``T<m>.S/Q/A/R<n>``; return ``None`` if not a label."""

    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > 32:
        return None
    match_task = _TASK_ONLY_RE.fullmatch(cleaned)
    if match_task:
        return ParsedLabelRef(
            raw=cleaned,
            task_number=int(match_task.group(1)),
            label_kind=None,
            label_number=None,
        )
    match_short = _SHORT_LABEL_RE.fullmatch(cleaned)
    if match_short:
        prefix = match_short.group(1).upper()
        return ParsedLabelRef(
            raw=cleaned,
            task_number=None,
            label_kind=LABEL_KIND_BY_PREFIX[prefix],
            label_number=int(match_short.group(2)),
        )
    match_qual = _QUALIFIED_LABEL_RE.fullmatch(cleaned)
    if match_qual:
        prefix = match_qual.group(2).upper()
        return ParsedLabelRef(
            raw=cleaned,
            task_number=int(match_qual.group(1)),
            label_kind=LABEL_KIND_BY_PREFIX[prefix],
            label_number=int(match_qual.group(3)),
        )
    return None


@dataclass(frozen=True)
class LedgerVisibilityScope:
    """Single person- and request-scoping gate for every ledger read and refusal (C02)."""

    verified_person_ref: Optional[str]
    is_team_lead: bool = False
    current_task_id: Optional[str] = None
    current_root_task_id: Optional[str] = None


class LabelResolutionError(ValueError):
    """Raised when a model supplies an unknown, closed, or out-of-scope label (11A.7, C02)."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        label: str,
        valid_open_labels: Sequence[str] = (),
        state: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.label = label
        self.valid_open_labels = tuple(valid_open_labels)
        self.state = state


@dataclass(frozen=True)
class ResolvedLabelRef:
    """Resolved target behind a validated short or qualified label."""

    parsed: ParsedLabelRef
    task: WorkLedgerTaskRow
    label_row: Optional[WorkLedgerLabelRow] = None

    @property
    def record_id(self) -> str:
        if self.label_row is not None:
            return self.label_row.record_id
        return self.task.task_id

    @property
    def canonical_label(self) -> str:
        if self.label_row is not None:
            return f"{self.task.label}.{self.label_row.label}"
        return self.task.label


__all__ = [
    "LabelResolutionError",
    "LedgerVisibilityScope",
    "ParsedLabelRef",
    "ResolvedLabelRef",
    "parse_label_ref",
]

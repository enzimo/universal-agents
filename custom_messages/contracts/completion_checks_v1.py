"""Typed completion check contracts for delegated tasks (Protocol 1.9).

All check kinds live here while the wire schema stays a flat object with an open ``kind``.
Any new condition must be a new ``kind``, never an optional field on an existing kind,
because ``verify_frame`` prunes unknown optional fields before decoding.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from types import MappingProxyType
from typing import Annotated, Any, Literal, Optional, Tuple, Union

import pydantic as pd

MAX_COMPLETION_CHECKS = 8
MAX_COMPLETION_CHECK_REASON_CHARS = 500
COMPLETION_CHECK_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
COMPLETION_CHECK_KIND_PATTERN = r"^[a-z][a-z0-9_]{0,63}$"
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
CHECK_KIND_FILE_NONEMPTY: Literal["file_nonempty"] = "file_nonempty"
CHECK_KIND_JSON_FILE: Literal["json_file"] = "json_file"
SUPPORTED_COMPLETION_CHECK_KINDS = frozenset({CHECK_KIND_FILE_NONEMPTY, CHECK_KIND_JSON_FILE})
OUTCOME_PASSED: Literal["passed"] = "passed"
OUTCOME_FAILED: Literal["failed"] = "failed"
OUTCOME_NOT_CHECKED: Literal["not_checked"] = "not_checked"
CompletionCheckOutcomeKind = Literal["passed", "failed", "not_checked"]
_DEFAULT_REASON = "No reason reported."
COMPLETION_CHECKS_FORWARD_RESULT_CONFLICT = (
    "Cannot combine completion_checks with forward_result_to_person: remove one, "
    "because checks require you to review the result first."
)


class CompletionCheckValidationError(ValueError):
    """Raised when lead-supplied completion checks fail strict validation."""


def _clean_path(value: str) -> str:
    cleaned = value.strip()
    if not cleaned or _CTRL_RE.search(cleaned):
        raise ValueError("path must be non-empty and must not contain control characters")
    return cleaned


def _clean_reason(reason: Any) -> Optional[str]:
    if reason is None:
        return None
    cleaned = " ".join(_CTRL_RE.sub(" ", str(reason)).split())
    if not cleaned:
        return None
    limit = MAX_COMPLETION_CHECK_REASON_CHARS
    return cleaned[: limit - 1].rstrip() + "…" if len(cleaned) > limit else cleaned


_CheckId = Annotated[str, pd.Field(pattern=COMPLETION_CHECK_ID_PATTERN)]
_CheckKind = Annotated[str, pd.Field(pattern=COMPLETION_CHECK_KIND_PATTERN)]
_CheckPath = Annotated[str, pd.Field(min_length=1, max_length=512), pd.AfterValidator(_clean_path)]
_CFG = pd.ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class FileNonemptyCheckV1(pd.BaseModel):
    model_config = _CFG
    id: _CheckId
    kind: Literal["file_nonempty"] = CHECK_KIND_FILE_NONEMPTY
    path: _CheckPath


class JsonFileCheckV1(pd.BaseModel):
    model_config = _CFG
    id: _CheckId
    kind: Literal["json_file"] = CHECK_KIND_JSON_FILE
    path: _CheckPath
    required_keys: Tuple[str, ...] = pd.Field(default=(), max_length=32, exclude_if=lambda v: not v)

    @pd.field_validator("required_keys")
    @classmethod
    def _validate_keys(cls, value: Tuple[str, ...]) -> Tuple[str, ...]:
        seen: set[str] = set()
        for key in value:
            if not key.strip() or len(key) > 128 or _CTRL_RE.search(key):
                raise ValueError(f"required_keys entry {key!r} must be a non-empty string")
            if key in seen:
                raise ValueError(f"duplicate required_keys entry {key!r}")
            seen.add(key)
        return value


class UnsupportedCompletionCheckV1(pd.BaseModel):
    model_config = _CFG
    id: _CheckId
    kind: _CheckKind
    reason: Annotated[str, pd.Field(min_length=1), pd.BeforeValidator(_clean_reason)]


SupportedCompletionCheckV1 = Annotated[
    Union[FileNonemptyCheckV1, JsonFileCheckV1], pd.Field(discriminator="kind")
]
CompletionCheckV1 = Union[FileNonemptyCheckV1, JsonFileCheckV1, UnsupportedCompletionCheckV1]
_MODELS: Mapping[str, type[pd.BaseModel]] = MappingProxyType(
    {CHECK_KIND_FILE_NONEMPTY: FileNonemptyCheckV1, CHECK_KIND_JSON_FILE: JsonFileCheckV1}
)


class CompletionCheckOutcomeV1(pd.BaseModel):
    model_config = _CFG
    id: _CheckId
    kind: _CheckKind
    outcome: CompletionCheckOutcomeKind
    reason: Annotated[Optional[str], pd.BeforeValidator(_clean_reason)] = None

    @pd.model_validator(mode="after")
    def _require_reason(self) -> "CompletionCheckOutcomeV1":
        if self.outcome != OUTCOME_PASSED and not self.reason:
            raise ValueError(f"reason is required when outcome is {self.outcome!r}")
        return self


def make_completion_check_outcome(
    check_id: str, kind: str, outcome: CompletionCheckOutcomeKind, *, reason: Optional[str] = None
) -> CompletionCheckOutcomeV1:
    cleaned = _clean_reason(reason) or (_DEFAULT_REASON if outcome != OUTCOME_PASSED else None)
    return CompletionCheckOutcomeV1(id=check_id, kind=kind, outcome=outcome, reason=cleaned)


def _err(label: str, exc: pd.ValidationError) -> str:
    first = exc.errors()[0] if exc.errors() else {"msg": str(exc)}
    loc = ".".join(str(p) for p in first.get("loc", ()))
    msg = str(first.get("msg", str(exc))).removeprefix("Value error, ")
    return f"Invalid completion check {label}{f' ({loc})' if loc else ''}: {msg}"


def validate_lead_completion_checks(raw: Any) -> Optional[Tuple[SupportedCompletionCheckV1, ...]]:
    if raw is None:
        return None
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)) or not raw:
        raise CompletionCheckValidationError(
            "completion_checks must be a non-empty list of check objects, or be left out."
        )
    if len(raw) > MAX_COMPLETION_CHECKS:
        raise CompletionCheckValidationError(
            f"At most {MAX_COMPLETION_CHECKS} completion checks are allowed."
        )
    out: dict[str, SupportedCompletionCheckV1] = {}
    for idx, item in enumerate(raw, start=1):
        raw_obj = item.model_dump() if isinstance(item, pd.BaseModel) else item
        if not isinstance(raw_obj, Mapping):
            raise CompletionCheckValidationError(f"Completion check #{idx} must be an object.")
        data = {k: v for k, v in raw_obj.items() if v is not None}
        label = repr(data["id"]) if data.get("id") else f"#{idx}"
        cls = _MODELS.get(str(data.get("kind")))
        if cls is None:
            kinds = ", ".join(sorted(SUPPORTED_COMPLETION_CHECK_KINDS))
            raise CompletionCheckValidationError(
                f"Unsupported completion check kind {data.get('kind')!r} on {label}; "
                f"supported: {kinds}."
            )
        try:
            check: Any = cls.model_validate(data)
        except pd.ValidationError as exc:
            raise CompletionCheckValidationError(_err(label, exc)) from exc
        if check.id in out:
            raise CompletionCheckValidationError(f"Duplicate completion check id {check.id!r}.")
        out[check.id] = check
    return tuple(out.values())


def decode_completion_checks_from_wire(raw: Sequence[Mapping[str, Any]]) -> list[CompletionCheckV1]:
    """Decode checks from a verified frame; unsupported kinds stay as UnsupportedCompletionCheckV1."""
    out: list[CompletionCheckV1] = []
    for data in raw:
        reason = f"This worker does not support check kind '{data['kind']}'."
        if cls := _MODELS.get(data["kind"]):
            try:
                out.append(cls.model_validate(data))  # type: ignore[arg-type]
                continue
            except pd.ValidationError as exc:
                reason = _err(repr(data["id"]), exc)
        out.append(UnsupportedCompletionCheckV1(id=data["id"], kind=data["kind"], reason=reason))
    return out


def encode_completion_checks(checks: Sequence[CompletionCheckV1]) -> list[dict[str, Any]]:
    return [c.model_dump(mode="json", exclude_none=True, exclude={"reason"}) for c in checks]


def outcome_from_mapping(data: Mapping[str, Any]) -> CompletionCheckOutcomeV1:
    """Decode one outcome from a verified frame or ledger row, supplying a default reason if omitted."""
    return make_completion_check_outcome(
        data["id"], data["kind"], data["outcome"], reason=data.get("reason")
    )

"""Explicit conversation reference v1 contracts, independent of runtime hosts and SDKs.

When a person drags past threads onto the Web Chat composer or picks them via
``@thread``, the gateway validates the payload strictly through
``parse_referenced_conversations``, verifies ownership fail-closed via
``access_control.ownership.private_access``, and forwards the canonical bounded
list (at most 5 unique references) beside the person's words on ``task.request``,
``task.answer``, ``tasks.steer``, and ``task.steer``.

References carry only the authoritative ``conversation_id`` on the wire so
TeamLead always re-verifies ownership fail-closed and reads titles, tags,
epoch summaries, turn outcomes, and taint flags directly from its own
``ConversationStore`` rather than trusting browser-supplied text.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

MAX_REFERENCED_CONVERSATIONS = 5
CONVERSATION_REFERENCE_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$"
_RECORD_ID_RE = re.compile(CONVERSATION_REFERENCE_ID_PATTERN)


class ConversationReferenceValidationError(ValueError):
    """Raised when a caller supplies a malformed or out-of-bounds thread reference list."""


def _check_clean_id(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("Referenced conversation id must be text.")
    cleaned = value.strip()
    if not cleaned or cleaned != value:
        if not cleaned:
            raise ValueError("Referenced conversation id cannot be empty.")
        raise ValueError("Referenced conversation id cannot have leading or trailing whitespace.")
    if not _RECORD_ID_RE.fullmatch(cleaned):
        raise ValueError(
            "Referenced conversation id must start with a letter or digit and use at most 128 allowed characters."
        )
    return cleaned


class ConversationReferenceV1(BaseModel):
    """One explicit conversation thread referenced by a person's message."""

    model_config = ConfigDict(extra="forbid")

    conversation_id: str = Field(
        pattern=CONVERSATION_REFERENCE_ID_PATTERN,
        description="Identifier of the referenced conversation thread owned by the verified person.",
    )

    @field_validator("conversation_id", mode="before")
    @classmethod
    def _validate_conversation_id(cls, value: Any) -> str:
        return _check_clean_id(value)


def _format_validation_error(exc: ValidationError) -> str:
    first = exc.errors()[0] if exc.errors() else None
    if first is None:
        return "Referenced conversation entry is invalid."
    err_type = str(first.get("type") or "")
    loc = first.get("loc") or ()
    if err_type == "extra_forbidden":
        field_name = ".".join(str(part) for part in loc) or "field"
        return f"Referenced conversation contains an unsupported field: {field_name}."
    if err_type == "missing":
        field_name = ".".join(str(part) for part in loc) or "field"
        return f"Referenced conversation is missing required field: {field_name}."
    msg = str(first.get("msg") or "").strip()
    if msg.startswith("Value error, "):
        msg = msg[len("Value error, ") :].strip()
    return msg or "Referenced conversation entry is invalid."


def _coerce_one_reference(item: Any) -> ConversationReferenceV1:
    if isinstance(item, ConversationReferenceV1):
        raw_obj: Any = item.model_dump(mode="json")
    elif isinstance(item, BaseModel):
        raw_obj = item.model_dump(mode="json", by_alias=True)
    elif isinstance(item, Mapping):
        raw_obj = dict(item)
    elif isinstance(item, str):
        raw_obj = {"conversation_id": item}
    else:
        raise ConversationReferenceValidationError(
            "Each referenced conversation must be a conversation_id string or object."
        )
    try:
        return ConversationReferenceV1.model_validate(raw_obj)
    except ValidationError as exc:
        raise ConversationReferenceValidationError(_format_validation_error(exc)) from exc


def parse_referenced_conversations(
    raw: Any,
    *,
    exclude_conversation_id: Optional[str] = None,
    allow_duplicates: bool = False,
) -> list[ConversationReferenceV1]:
    """Strictly parse and validate up to ``MAX_REFERENCED_CONVERSATIONS`` references.

    Accepts ``None`` (returns ``[]``) or a list/tuple of ``ConversationReferenceV1``,
    wire models, mappings with ``conversation_id``, or bare ``conversation_id`` strings.
    Rejects non-sequence inputs, invalid IDs, lists exceeding 5 entries, and (unless
    ``allow_duplicates=True``) duplicate conversation IDs.
    """
    if raw is None:
        return []
    if isinstance(raw, (str, bytes, Mapping)) or not isinstance(raw, Sequence):
        raise ConversationReferenceValidationError(
            "Referenced conversations must be a JSON list."
        )
    if len(raw) > MAX_REFERENCED_CONVERSATIONS:
        raise ConversationReferenceValidationError(
            f"At most {MAX_REFERENCED_CONVERSATIONS} referenced conversations are allowed per message."
        )
    excluded = str(exclude_conversation_id or "").strip() or None
    parsed: list[ConversationReferenceV1] = []
    seen: set[str] = set()
    for item in raw:
        ref = _coerce_one_reference(item)
        if excluded is not None and ref.conversation_id == excluded:
            continue
        if ref.conversation_id in seen:
            if not allow_duplicates:
                raise ConversationReferenceValidationError(
                    "Referenced conversations cannot list the same conversation more than once."
                )
            continue
        seen.add(ref.conversation_id)
        parsed.append(ref)
    return parsed


def encode_referenced_conversations(
    references: Sequence[ConversationReferenceV1 | BaseModel | Mapping[str, Any] | str] | None,
) -> Optional[list[dict[str, str]]]:
    """Encode references into the canonical wire list, returning ``None`` when empty."""
    if references is None:
        return None
    parsed = parse_referenced_conversations(references)
    if not parsed:
        return None
    return [{"conversation_id": ref.conversation_id} for ref in parsed]


def decode_referenced_conversations(raw: Any) -> list[ConversationReferenceV1]:
    """Decode wire models, mappings, or blob ``referenced_conversations`` into canonical models."""
    if raw is None:
        return []
    return parse_referenced_conversations(raw)


__all__ = [
    "CONVERSATION_REFERENCE_ID_PATTERN",
    "ConversationReferenceV1",
    "ConversationReferenceValidationError",
    "MAX_REFERENCED_CONVERSATIONS",
    "decode_referenced_conversations",
    "encode_referenced_conversations",
    "parse_referenced_conversations",
]

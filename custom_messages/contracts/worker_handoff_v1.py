"""Bounded deterministic worker handoff packet contract (v1).

Carried on delegated ``Task`` requests (and additive Protocol 1.8 ``task.request``
bodies) so every delegated worker starts in a fresh isolated thread seeded with
authoritative parent contract state, artifact handles, workspace anchor, and
monotonically propagated external-content taint — never inheriting parent human
chat history or trusting authorization flags from message bodies.
"""

from __future__ import annotations

from collections.abc import Mapping
import re
from typing import Any, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator

WORKER_HANDOFF_PACKET_SCHEMA_VERSION: Literal[1] = 1
WORKER_HANDOFF_PACKET_MIN_TOKENS = 300
WORKER_HANDOFF_PACKET_MAX_TOKENS = 900
WORKER_HANDOFF_FENCE_TAG = "worker_handoff_packet"
HANDOFF_RECORD_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$"
_HANDOFF_RECORD_ID_RE = re.compile(HANDOFF_RECORD_ID_PATTERN)


def is_valid_handoff_record_id(value: Any) -> bool:
    """Return True when ``value`` matches the wire ``record_id`` identifier pattern."""
    return isinstance(value, str) and bool(_HANDOFF_RECORD_ID_RE.fullmatch(value))

MAX_HANDOFF_CONTRACT_CHARS = 1200
MAX_HANDOFF_NON_GOALS = 8
MAX_HANDOFF_NON_GOAL_CHARS = 200
MAX_HANDOFF_CLARIFICATIONS = 8
MAX_HANDOFF_CLARIFICATION_CHARS = 240
MAX_HANDOFF_REJECTED_APPROACHES = 8
MAX_HANDOFF_REJECTED_CHARS = 240
MAX_HANDOFF_ARTIFACTS = 12
MAX_HANDOFF_TAINT_SOURCES = 32

HandoffDomainProfile = Literal["chat", "coding", "research", "objective", "operations"]


class _HandoffContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class HandoffArtifactHandleV1(_HandoffContractModel):
    """Authoritative, bounded reference to one artifact available to the worker."""

    artifact_id: str = Field(min_length=1, max_length=128, pattern=HANDOFF_RECORD_ID_PATTERN)
    label: Optional[str] = Field(default=None, min_length=1, max_length=64)
    storage_path: Optional[str] = Field(default=None, min_length=1, max_length=240)
    media_type: Optional[str] = Field(default=None, min_length=1, max_length=100)
    sha256: Optional[str] = Field(default=None, min_length=1, max_length=128)
    summary: Optional[str] = Field(default=None, min_length=1, max_length=160)


class HandoffWorkspaceAnchorV1(_HandoffContractModel):
    """Deterministic git/workspace anchor within the verified WorkspaceScope."""

    repo_rel_path: Optional[str] = Field(default=None, min_length=1, max_length=240)
    git_branch: Optional[str] = Field(default=None, min_length=1, max_length=120)
    head_sha: Optional[str] = Field(default=None, min_length=1, max_length=64)
    workspace_scope_hint: Optional[str] = Field(default=None, min_length=1, max_length=160)


class HandoffInheritedTaintV1(_HandoffContractModel):
    """Monotonically propagated external-content taint inherited from parent work."""

    external_content_tainted: bool = False
    taint_sources: Tuple[str, ...] = Field(default=(), max_length=MAX_HANDOFF_TAINT_SOURCES)

    @field_validator("taint_sources")
    @classmethod
    def _clean_taint_sources(cls, value: Tuple[str, ...]) -> Tuple[str, ...]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            text = str(item or "").strip()[:120]
            if text and text not in seen:
                seen.add(text)
                cleaned.append(text)
        return tuple(cleaned[:MAX_HANDOFF_TAINT_SOURCES])


class WorkerHandoffPacketV1(_HandoffContractModel):
    """Deterministic, bounded handoff packet seeded into a fresh delegated worker thread."""

    schema_version: Literal[1] = WORKER_HANDOFF_PACKET_SCHEMA_VERSION
    root_task_id: str = Field(min_length=1, max_length=128, pattern=HANDOFF_RECORD_ID_PATTERN)
    parent_task_id: str = Field(min_length=1, max_length=128, pattern=HANDOFF_RECORD_ID_PATTERN)
    objective_id: Optional[str] = Field(default=None, min_length=1, max_length=128, pattern=HANDOFF_RECORD_ID_PATTERN)
    domain_profile: HandoffDomainProfile = "chat"
    intent_version: int = Field(default=0, ge=0, le=1_000_000_000)
    contract_summary: str = Field(min_length=1, max_length=MAX_HANDOFF_CONTRACT_CHARS)
    non_goals: Tuple[str, ...] = Field(default=(), max_length=MAX_HANDOFF_NON_GOALS)
    resolved_clarifications: Tuple[str, ...] = Field(default=(), max_length=MAX_HANDOFF_CLARIFICATIONS)
    rejected_approaches: Tuple[str, ...] = Field(default=(), max_length=MAX_HANDOFF_REJECTED_APPROACHES)
    artifact_handles: Tuple[HandoffArtifactHandleV1, ...] = Field(default=(), max_length=MAX_HANDOFF_ARTIFACTS)
    workspace_anchor: Optional[HandoffWorkspaceAnchorV1] = None
    inherited_taint: HandoffInheritedTaintV1 = Field(default_factory=HandoffInheritedTaintV1)

    @field_validator("non_goals")
    @classmethod
    def _clean_non_goals(cls, value: Tuple[str, ...]) -> Tuple[str, ...]:
        return _clean_bounded_tuple(value, max_items=MAX_HANDOFF_NON_GOALS, max_chars=MAX_HANDOFF_NON_GOAL_CHARS)

    @field_validator("resolved_clarifications")
    @classmethod
    def _clean_clarifications(cls, value: Tuple[str, ...]) -> Tuple[str, ...]:
        return _clean_bounded_tuple(
            value, max_items=MAX_HANDOFF_CLARIFICATIONS, max_chars=MAX_HANDOFF_CLARIFICATION_CHARS
        )

    @field_validator("rejected_approaches")
    @classmethod
    def _clean_rejected(cls, value: Tuple[str, ...]) -> Tuple[str, ...]:
        return _clean_bounded_tuple(
            value, max_items=MAX_HANDOFF_REJECTED_APPROACHES, max_chars=MAX_HANDOFF_REJECTED_CHARS
        )


def _clean_bounded_tuple(
    items: Tuple[str, ...],
    *,
    max_items: int,
    max_chars: int,
) -> Tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = " ".join(str(item or "").split())
        if not text:
            continue
        if len(text) > max_chars:
            text = text[: max_chars - 1].rstrip() + "…"
        if text not in seen:
            seen.add(text)
            out.append(text)
        if len(out) >= max_items:
            break
    return tuple(out)


def encode_worker_handoff_packet(
    packet: Optional[WorkerHandoffPacketV1 | Mapping[str, Any]],
) -> Optional[dict[str, Any]]:
    """Serialize ``packet`` into a Protocol 1.8 wire dict omitting absent optional fields."""

    if packet is None:
        return None
    validated = (
        packet
        if isinstance(packet, WorkerHandoffPacketV1)
        else WorkerHandoffPacketV1.model_validate(packet)
    )
    return validated.model_dump(mode="json", exclude_none=True)


def decode_worker_handoff_packet(raw: Any) -> Optional[WorkerHandoffPacketV1]:
    """Validate and decode a wire or persisted mapping into ``WorkerHandoffPacketV1``."""

    if raw is None:
        return None
    if isinstance(raw, WorkerHandoffPacketV1):
        return raw
    return WorkerHandoffPacketV1.model_validate(raw)


__all__ = [
    "HANDOFF_RECORD_ID_PATTERN",
    "HandoffArtifactHandleV1",
    "HandoffDomainProfile",
    "HandoffInheritedTaintV1",
    "HandoffWorkspaceAnchorV1",
    "MAX_HANDOFF_ARTIFACTS",
    "MAX_HANDOFF_CLARIFICATIONS",
    "MAX_HANDOFF_CLARIFICATION_CHARS",
    "MAX_HANDOFF_CONTRACT_CHARS",
    "MAX_HANDOFF_NON_GOALS",
    "MAX_HANDOFF_NON_GOAL_CHARS",
    "MAX_HANDOFF_REJECTED_APPROACHES",
    "MAX_HANDOFF_REJECTED_CHARS",
    "MAX_HANDOFF_TAINT_SOURCES",
    "WORKER_HANDOFF_FENCE_TAG",
    "WORKER_HANDOFF_PACKET_MAX_TOKENS",
    "WORKER_HANDOFF_PACKET_MIN_TOKENS",
    "WORKER_HANDOFF_PACKET_SCHEMA_VERSION",
    "WorkerHandoffPacketV1",
    "decode_worker_handoff_packet",
    "encode_worker_handoff_packet",
    "is_valid_handoff_record_id",
]

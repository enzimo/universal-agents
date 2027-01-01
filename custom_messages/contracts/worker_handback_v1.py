"""Durable handback records for workers that lost their launch lease or drained on another contract.

On the wire, worker handbacks travel exclusively as signed protocol 1 ``task.handback`` frames
(Step 7b, A3). This module defines the internal durable storage record (``WorkerHandbackRecord``),
wire reason cause encoding (distinguishing ``launch_lease_lost`` from ``other_message_contract``
without losing escalation exemption), and deterministic ``handback_identity``.

Per Decision 105, ``WorkerHandbackRecord.worker_agent_id`` allows up to 240 characters so
settled 0.9 handback rows with pre-protocol-1 agent ids (> 32 chars) load and migrate cleanly.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any, Final, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from custom_messages.contracts.redispatch_v1 import DispatchedActionNoteV1
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task

HANDBACK_NOT_STARTED = "not_started"
HANDBACK_INTERRUPTED = "interrupted"
# Delegation-only request fields preserved across worker handbacks and redispatches
# while remaining excluded from top-level gateway admission (access_control.ownership._ALLOWED_REQUEST_FIELDS).
HANDBACK_DELEGATION_ONLY_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "worker_handoff_packet",
        "completion_checks",
    }
)
# Request fields preserved when reconstructing a handed-back Task.
HANDBACK_REQUEST_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "message_class",
        "task_id",
        "parent_task_id",
        "task_type",
        "problem_statement",
        "attachments",
        "replied_message",
        "knowledge_view",
        "referenced_conversations",
        *HANDBACK_DELEGATION_ONLY_FIELDS,
    }
)
# Why a worker winds down and hands work back (``WorkerLeaseLossEvidenceV1.cause``).
WIND_DOWN_LEASE_LOST: Final = "launch_lease_lost"
WIND_DOWN_OTHER_CONTRACT: Final = "other_message_contract"
WIND_DOWN_PARTITION_HANDOVER: Final = "partition_handover"
WIND_DOWN_CONFIRMATION_TIMEOUT: Final = "custody_confirmation_timeout"
WIND_DOWN_UNKNOWN: Final = "unknown"
WindDownCause = Literal[
    "launch_lease_lost",
    "other_message_contract",
    "partition_handover",
    "custody_confirmation_timeout",
    "unknown",
]
MAX_HANDBACK_ERROR_ENTRIES = 10
MAX_HANDBACK_ACTION_NOTES = 50
MAX_HANDBACK_TEXT = 500

__all__ = [
    "DispatchedActionNoteV1",
    "HANDBACK_DELEGATION_ONLY_FIELDS",
    "HANDBACK_INTERRUPTED",
    "HANDBACK_NOT_STARTED",
    "HANDBACK_REQUEST_FIELDS",
    "HandedBackTaskV1",
    "MAX_HANDBACK_ACTION_NOTES",
    "MAX_HANDBACK_ERROR_ENTRIES",
    "MAX_HANDBACK_TEXT",
    "WIND_DOWN_CONFIRMATION_TIMEOUT",
    "WIND_DOWN_LEASE_LOST",
    "WIND_DOWN_OTHER_CONTRACT",
    "WIND_DOWN_PARTITION_HANDOVER",
    "WIND_DOWN_UNKNOWN",
    "WindDownCause",
    "WorkerHandbackRecord",
    "WorkerLeaseLossEvidenceV1",
    "decode_worker_handback_record",
    "encode_handback_wire_reason",
    "handback_identity",
    "parse_handback_wire_reason",
]


class HandbackContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class WorkerLeaseLossEvidenceV1(HandbackContract):
    """Why the worker stopped: its launch identity and recent scheduler errors."""

    launch_id: Optional[str] = Field(default=None, max_length=240)
    lease_lost_at_utc: datetime
    lease_expires_at_utc: Optional[datetime] = None
    reason: str = Field(min_length=1, max_length=MAX_HANDBACK_TEXT)
    recent_scheduler_errors: tuple[str, ...] = Field(
        default=(), max_length=MAX_HANDBACK_ERROR_ENTRIES
    )
    # Why it winds down (module docstring). Handbacks saved before the cause was
    # recorded all came from a lost lease, the only cause there was.
    cause: WindDownCause = WIND_DOWN_LEASE_LOST


class HandedBackTaskV1(HandbackContract):
    """A task returned with its original request so it can run again unchanged."""

    task_id: str = Field(min_length=1, max_length=240)
    disposition: Literal["not_started", "interrupted"]
    prior_state: str = Field(min_length=1, max_length=60)
    task: Task
    header: MessageHeader
    meta: MessageMeta
    # The scheduled job this task ran for; the lead resolves the occurrence
    # receipt from the task id, so the worker needs no storage read here.
    schedule_id: Optional[str] = Field(default=None, max_length=240)
    dispatched_actions: tuple[DispatchedActionNoteV1, ...] = Field(
        default=(), max_length=MAX_HANDBACK_ACTION_NOTES
    )
    ledger_snapshot: Optional[dict[str, Any]] = None


class WorkerHandbackRecord(HandbackContract):
    """Durable TeamLead record of one task returned via protocol 1 ``task.handback`` (not a wire envelope)."""

    schema_version: Literal[1] = 1
    handback_id: str = Field(min_length=1, max_length=240)
    team_id: str = Field(min_length=1, max_length=240)
    # Decision 105: settled 0.9 handbacks may carry >32-char agent ids.
    worker_agent_id: str = Field(min_length=1, max_length=240)
    worker_named_agent_type: str = Field(min_length=1, max_length=240)
    evidence: WorkerLeaseLossEvidenceV1
    handed_back: HandedBackTaskV1


def decode_worker_handback_record(raw_json: str) -> WorkerHandbackRecord:
    """Decode a stored ``worker_task_handbacks.payload_json`` row."""

    return WorkerHandbackRecord.model_validate_json(raw_json)


def encode_handback_wire_reason(cause: WindDownCause, reason: str) -> str:
    """Encode wind-down ``cause`` into protocol 1 ``task.handback`` ``body.reason`` (``short_text``)."""

    cleaned = str(reason or "").strip() or cause
    if cause in (
        WIND_DOWN_OTHER_CONTRACT,
        WIND_DOWN_PARTITION_HANDOVER,
        WIND_DOWN_LEASE_LOST,
        WIND_DOWN_CONFIRMATION_TIMEOUT,
    ):
        prefix = f"{cause}: "
        if cleaned == cause or cleaned.startswith(prefix):
            return cleaned[:MAX_HANDBACK_TEXT]
        return f"{prefix}{cleaned}"[:MAX_HANDBACK_TEXT]
    return cleaned[:MAX_HANDBACK_TEXT]


def parse_handback_wire_reason(wire_reason: str) -> tuple[WindDownCause, str]:
    """Decode ``(cause, reason)`` from protocol 1 ``task.handback`` ``body.reason``."""

    cleaned = str(wire_reason or "").strip()
    if not cleaned:
        return WIND_DOWN_UNKNOWN, WIND_DOWN_UNKNOWN
    for cause in (
        WIND_DOWN_OTHER_CONTRACT,
        WIND_DOWN_PARTITION_HANDOVER,
        WIND_DOWN_LEASE_LOST,
        WIND_DOWN_CONFIRMATION_TIMEOUT,
    ):
        if cleaned == cause:
            return cause, cleaned
        prefix = f"{cause}:"
        if cleaned.startswith(prefix):
            detail = cleaned[len(prefix) :].strip()
            return cause, (detail or cleaned)[:MAX_HANDBACK_TEXT]
    return WIND_DOWN_UNKNOWN, cleaned[:MAX_HANDBACK_TEXT]


def handback_identity(
    *,
    worker_agent_id: str,
    launch_id: str | None,
    task_id: str,
    attempt_token: str | None = None,
) -> str:
    """Deterministic handback id: one handback per worker launch (or startup session/attempt) and task."""

    parts = [worker_agent_id, launch_id or "", task_id]
    if attempt_token:
        parts.append(str(attempt_token))
    material = "\x1f".join(parts)
    return "handback_" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]

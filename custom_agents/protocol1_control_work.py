"""Agent-side protocol 1 control-plane work: ``task.stop``, ``task.steer``, and ``access.decision`` (Steps 7b–9).

This module owns the codec, verification, and bounded in-memory early-delivery buffering for
durable control frames arriving on ``work.control.<agent>``:

- **Delegated stops (``task.stop``, A1 / decision 53 / C16 / C17 / C20):**
  - Requester sends signed ``task.stop`` via ``AgentProtocol1WorkBridge.send_task_stop`` with
    ``authority=None`` (C20(1): handlers authenticate the signed sender, and omitting an optional
    authority token prevents ``Protocol1DurableOutbox`` from cutting the entry's lifetime short
    at token expiry): to ``work.control.<holder>`` (with automatic copy-first to ``work.team``
    via ``copy_to``) when a holder or target mailbox is known, or directly to ``team_services``
    (``work.team``) to withdraw unclaimed pool/partition work.
  - Holder verifies sender (``team_services``, verified team lead session, or task requester)
    and optional ``root_task`` authority binding, then executes stop idempotently **per task**
    (C16(1): both requester primary ``stop_id`` and ``team_services`` forward ``fwd:<hash>``
    arrive with distinct idempotency keys and must produce at most one cancelled ``task.result``).
  - Unconfirmed-task stop and crash recovery (C17): when a stop reaches a worker while the task
    is still ``awaiting_custody=True``, the custody coordinator marks the task dropped so any
    late ``custody.confirmed`` emits a compensating ``not_started`` handback (which
    ``team_services`` closes as ``withdrawn``); and if ``team_services_task_custody`` still
    records this agent as the ``claimed`` holder when a stop arrives for an already-stopped,
    archived-cancelled, unconfirmed, or early-stopped task, the holder sends a compensating
    cancelled ``task.result`` carrying the record's ``custody_token``.
  - Early ``task.stop`` arriving before ``task.request`` is kept in a bounded in-memory buffer
    (expiring at frame ``expires_at``; safe across restarts because ``team_services`` withdraws
    unclaimed tasks or refuses late claims).
- **Lead-to-holder steering (``task.steer``, A2 / C06 / C18 Option A / C20):**
  - Outbound ``task.steer`` omits ``authority`` (C20(1)) so queued guidance never expires early
    at token expiry.
  - ``guidance`` checks ``mid_turn_steering_enabled(agent)`` (C20(3)), verifies ``UA1_BLOBS``
    attachments via ``BlobStore`` (SHA-256 + size) without hitting gateway-only ``parent_task_id``
    attachment refusal (C06), records guidance, and wakes execution.
  - ``hold`` and ``release`` verify sender and holder, record in the replay ledger and task
    history so future senders are never dead-lettered, and do **not** pause execution in Phase 3
    (C18 Option A; full hold pause/deadline + ``task.account`` waits for Phase 4 per
    ``plans/message_contract_plan.md``).
  - Early ``task.steer`` arriving before ``task.request`` is kept in a bounded in-memory buffer
    (C20(4): early guidance for an unadmitted task is lost if the holder process restarts after
    acknowledging it).
- **A person's guidance (``task.steer`` from the team services' ``tasks.steer``, Step 8 A3):**
  source ``person_as_is`` signed by ``team_services`` goes to
  ``task_steering_runtime.apply_person_task_steer``: an answer to the task's waiting
  question resumes the paused turn (C02), other guidance is saved, recorded with its
  files on the request's conversation turn and passed on to delegated subtasks; every
  refusal raises ``DeliveryRefused`` so the team services tell the person (C03).
- **Access decisions (``access.decision`` from ``team_services``, Step 9 A3, Decision 37):**
  - Verifies the frame came from this installation's ``team_services`` host (without an agent
    session) for the expected team and agent (predecessor-aware during gone-agent control
    draining), quarantining sender/team/audience violations via ``FrameRefused`` (F4).
  - Checks ``team_services_task_custody`` via ``verify_access_decision_custody``: refuses
    deposed holders with ``DeliveryRefused("not_holder")``, defers with ``DeferDelivery``
    while a pre-adoption or post-adoption custody takeover against the recorded holder is
    still in flight (F2), and clears stale ``ACCESS_REQUEST_BLOCKER`` entries on terminal tasks.
  - Dispatches decided states to ``access_request_runtime.handle_access_decision`` (which
    always re-reads ``AccessRequestV1`` from ``AccessRepository`` as source of truth, durably
    persists recovery directives before JetStream ACK, and integrates with ``set_up_tools``).
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import logging
import re
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Annotated, Any, Awaitable, Callable, Mapping, Optional, Protocol, Sequence, get_args, get_origin

from custom_agents.conversation_attachments import task_files_details
from custom_agents.requester_waits import (
    ANSWER_TAKEN_EVENTS,
    GUIDANCE_TAKEN_EVENTS,
    STEERING_HOLD_APPLIED_EVENT,
    STEERING_RELEASE_APPLIED_EVENT,
    SYNTHETIC_REFUSAL_CLEAR_REASON,
)
from custom_agents.task_human_interaction_blockers import clear_stale_access_blocker
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.knowledge_view_v1 import (
    KnowledgeView,
    KnowledgeViewValidationError,
    decode_knowledge_view,
    encode_knowledge_view,
)
from custom_messages.contracts.replied_message_v1 import (
    RepliedMessage,
    decode_replied_message,
    encode_replied_message,
)
from custom_messages.contracts.routing_v1 import (
    PERSON_GUIDANCE_SOURCE,
    SESSION_GUIDANCE_SOURCES,
    VALID_GUIDANCE_SOURCES,
)
from custom_messages.contracts.task_v1 import Task, TaskSteering
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    TaskHistoryImportance,
    TaskHistoryType,
    TaskSteeringStatus,
    TaskSteeringType,
)
from pydantic import MISSING

from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import FrameRefused, VerifiedFrame, wire_dump, wire_optional
from custom_messages.wire.models import (
    AccessDecisionBody,
    LedgerFactBody,
    TaskSteerBody,
    TaskStopBody,
    WaitEndedBody,
)
from custom_messages.wire.values import parse_timestamp
from custom_transport.protocol1.blob_errors import MAX_TASK_ATTACHMENT_BYTES
from custom_transport.protocol1.blobs import (
    BlobCorrupted,
    BlobDeleted,
    BlobNotFound,
    BlobTooLarge,
)
from protocol1_durable.durable_outbox import PublishAttemptResult
from protocol1_durable.durable_receiver import DeliveryRefused
from custom_transport.protocol1.knowledge_blobs import BlobStore
from custom_transport.protocol1.live import utc_now
from custom_transport.protocol1.work_blobs import (
    decode_protocol1_attachment,
    fetch_verified_blob,
)
from storage.team_custody_repository import STATE_CLAIMED, TeamCustodyRepository

_LOGGER = logging.getLogger(__name__)

_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$")
_SHORT_TEXT_MAX = 500
_LONG_TEXT_MAX = 32768
_MAX_STEER_ATTACHMENTS = 20

DEFAULT_MAX_EARLY_CONTROL_ENTRIES = 2048
DEFAULT_MAX_EARLY_STEERS_PER_TASK = 64
DEFAULT_MAX_STOPPED_TASK_ENTRIES = 4096

VALID_STEER_ACTIONS = frozenset({"hold", "guidance", "release"})
def _access_decision_states_from_contract() -> frozenset[str]:
    """Derive valid ``access.decision`` ``status.state`` literals from generated ``AccessDecisionBody`` (ARC-7)."""

    ann: Any = AccessDecisionBody.model_fields["status"].annotation
    while get_origin(ann) is Annotated:
        ann = get_args(ann)[0]
    states: set[str] = set()
    for member in get_args(ann):
        state_field = getattr(member, "model_fields", {}).get("state")
        if state_field is not None:
            states.update(str(value) for value in get_args(state_field.annotation))
    return frozenset(states)


VALID_ACCESS_DECISION_STATES = _access_decision_states_from_contract()
PHASE4_CHANGE_DECISION_STATES = frozenset({"change_decided", "change_not_decided"})


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


async def _run_tm_op(task_manager: Any, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    ops_runtime = getattr(task_manager, "operations_runtime", None)
    run_op = getattr(ops_runtime, "run", None)
    if callable(run_op):
        inside = getattr(ops_runtime, "inside_operation", None)
        if not (callable(inside) and inside()):
            return await run_op(fn, *args, **kwargs)
    return fn(*args, **kwargs)


def normalize_control_id(raw_id: Optional[str], *, prefix: str) -> str:
    """Return a contract-valid ``record_id`` (deterministic SHA-256 fallback if ``raw_id`` violates bounds)."""

    candidate = str(raw_id or "").strip()
    if candidate and _RECORD_ID_RE.fullmatch(candidate):
        return candidate
    seed = candidate or prefix
    digest = hashlib.sha256(f"{prefix}\0{seed}".encode("utf-8")).hexdigest()[:32]
    return f"{prefix}:{digest}"


def deterministic_stop_id(
    task_id: str,
    *,
    scope: str = "stop",
    command_id: Optional[str] = None,
) -> str:
    """Build a deterministic, ``record_id``-valid ``stop_id`` for requester stop retries."""

    if command_id and command_id.strip():
        raw = f"{command_id.strip()}:{task_id}"
    else:
        raw = f"{scope}:{task_id}"
    return normalize_control_id(raw, prefix="stop")


def deterministic_steer_id(steering_key: str, *, task_id: str) -> str:
    """Build a deterministic, ``record_id``-valid ``steer_id`` for lead->holder steering retries."""

    raw = f"{str(steering_key or '').strip()}:{task_id}"
    return normalize_control_id(raw, prefix="steer")


def _verified_sender_flags(verified: VerifiedFrame) -> tuple[Optional[str], str, bool, bool]:
    cert_roles = set(verified.certificate.roles) if verified.certificate is not None else set()
    session = verified.session
    raw_agent = verified.frame.issuer.agent
    sender_agent_id = (
        str(raw_agent).strip() if isinstance(raw_agent, str) and raw_agent.strip() else None
    )
    sender_runtime = str(verified.frame.issuer.runtime)
    sender_is_team_services = (
        "team_services" in cert_roles and sender_agent_id is None and session is None
    )
    sender_is_lead = (
        "lead_host" in cert_roles
        and session is not None
        and getattr(session, "agent_role", None) == "lead"
    )
    return sender_agent_id, sender_runtime, sender_is_team_services, sender_is_lead


@dataclass(frozen=True)
class DecodedTaskStop:
    """Decoded agent-side representation of a verified protocol 1 ``task.stop`` frame."""

    task_id: str
    stop_id: str
    reason: Optional[str]
    cascade_to_subtasks: bool
    sender_agent_id: Optional[str]
    sender_runtime: str
    sender_is_team_services: bool
    sender_is_lead: bool
    expires_at: datetime


@dataclass(frozen=True)
class DecodedTaskSteer:
    """Decoded agent-side representation of a verified protocol 1 ``task.steer`` frame."""

    task_id: str
    steer_id: str
    person_steering_id: Optional[str]
    action_type: str
    guidance_source: Optional[str]
    guidance_text: Optional[str]
    attachments: tuple[dict[str, Any], ...]
    replied_message: Optional[RepliedMessage]
    sender_agent_id: Optional[str]
    sender_runtime: str
    sender_is_team_services: bool
    sender_is_lead: bool
    expires_at: datetime
    issued_at: Optional[datetime] = None
    knowledge_view: Optional[KnowledgeView] = None


@dataclass(frozen=True)
class DecodedAccessDecision:
    """Decoded agent-side representation of a verified protocol 1 ``access.decision`` frame."""

    request_id: str
    task_id: str
    state: str
    level: Optional[str]
    lifetime: Optional[str]
    expires_at: Optional[str]
    note: Optional[str]
    withdrawn_by: Optional[str]
    refused_code: Optional[str]
    refused_message: Optional[str]
    decider: Optional[str]
    sender_agent_id: Optional[str]
    sender_runtime: str
    sender_is_team_services: bool
    expires_at_frame: datetime
    choice: Optional[str] = None
    seen_version: Optional[str] = None


@dataclass(frozen=True)
class DecodedLedgerFact:
    """Decoded agent-side representation of a verified protocol 1 ``ledger.fact`` frame (A2)."""

    fact_id: str
    task_id: Optional[str]
    fact_type: str
    fact: dict[str, Any]
    body: dict[str, Any]
    sender_agent_id: Optional[str]
    sender_runtime: str
    sender_is_team_services: bool


@dataclass(frozen=True)
class DecodedWaitEnded:
    """Decoded agent-side representation of a verified protocol 1 ``wait.ended`` frame (A3, CP9)."""

    wait_id: str
    task_id: str
    root_task_id: str
    ended: dict[str, Any]
    body: dict[str, Any]
    sender_agent_id: Optional[str]
    sender_runtime: str
    sender_is_team_services: bool
    expires_at_frame: datetime
    delivery_attempt: int = 1
    stored_at: Optional[datetime] = None


@dataclass(frozen=True)
class EarlyStopEntry:
    """Bounded buffered ``task.stop`` that arrived before its matching ``task.request``."""

    task_id: str
    stop_id: str
    reason: Optional[str]
    cascade_to_subtasks: bool
    expires_at: datetime


def build_task_stop_body(
    *,
    task_id: str,
    stop_id: str,
    reason: Optional[str] = None,
    cascade_to_subtasks: bool = True,
) -> dict[str, Any]:
    """Build a schema-valid protocol 1 ``task.stop`` body."""

    cleaned_task_id = str(task_id or "").strip()
    if not cleaned_task_id:
        raise ValueError("task.stop requires a non-empty task_id")
    normalized_stop_id = normalize_control_id(stop_id, prefix="stop")
    body: dict[str, Any] = {
        "task_id": cleaned_task_id,
        "stop_id": normalized_stop_id,
        "cascade_to_subtasks": bool(cascade_to_subtasks),
    }
    cleaned_reason = str(reason or "").strip()
    if cleaned_reason:
        body["reason"] = cleaned_reason[:_SHORT_TEXT_MAX]
    return body


def decode_task_stop(verified: VerifiedFrame) -> DecodedTaskStop:
    """Decode a verified protocol 1 ``task.stop`` frame."""

    body = verified.require_body(TaskStopBody)
    task_id = body.task_id.strip()
    stop_id = body.stop_id.strip()
    raw_reason = wire_optional(body.reason)
    reason = str(raw_reason).strip() if isinstance(raw_reason, str) and raw_reason.strip() else None
    cascade = bool(body.cascade_to_subtasks)
    sender_agent_id, sender_runtime, is_ts, is_lead = _verified_sender_flags(verified)
    expires_at = parse_timestamp(str(verified.frame.expires_at))
    return DecodedTaskStop(
        task_id=task_id,
        stop_id=stop_id,
        reason=reason,
        cascade_to_subtasks=cascade,
        sender_agent_id=sender_agent_id,
        sender_runtime=sender_runtime,
        sender_is_team_services=is_ts,
        sender_is_lead=is_lead,
        expires_at=expires_at,
    )


def build_task_steer_body(
    *,
    task_id: str,
    steer_id: str,
    action_type: str,
    guidance_source: Optional[str] = None,
    guidance_text: Optional[str] = None,
    attachments: Sequence[Mapping[str, Any]] = (),
    replied_message: Optional[RepliedMessage | Mapping[str, Any]] = None,
    knowledge_view: Optional[KnowledgeView | Mapping[str, Any]] = None,
    person_steering_id: Optional[str] = None,
) -> dict[str, Any]:
    """Build a schema-valid protocol 1 ``task.steer`` body for ``hold``, ``guidance``, or ``release``."""

    cleaned_task_id = str(task_id or "").strip()
    if not cleaned_task_id:
        raise ValueError("task.steer requires a non-empty task_id")
    normalized_action = str(action_type or "").strip().lower()
    if normalized_action not in VALID_STEER_ACTIONS:
        raise ValueError(f"Unsupported task.steer action.type: {action_type!r}")
    normalized_steer_id = normalize_control_id(steer_id, prefix="steer")

    action_obj: dict[str, Any]
    if normalized_action in {"hold", "release"}:
        action_obj = {"type": normalized_action}
    else:
        source = str(guidance_source or "lead").strip()
        if source not in VALID_GUIDANCE_SOURCES:
            raise ValueError(f"Unsupported task.steer guidance source: {guidance_source!r}")
        text = str(guidance_text or "").strip()
        if not text:
            raise ValueError("task.steer guidance action requires non-empty text")
        if len(text) > _LONG_TEXT_MAX:
            text = text[:_LONG_TEXT_MAX]
        action_obj = {
            "type": "guidance",
            "source": source,
            "text": text,
        }
        if attachments:
            encoded_atts = [dict(item) for item in attachments[:_MAX_STEER_ATTACHMENTS]]
            if encoded_atts:
                action_obj["attachments"] = encoded_atts
        encoded_replied = encode_replied_message(replied_message)
        if encoded_replied is not None:
            action_obj["replied_message"] = encoded_replied
        encoded_view = encode_knowledge_view(knowledge_view)
        if encoded_view is not None:
            if source not in SESSION_GUIDANCE_SOURCES:
                raise ValueError(
                    f"task.steer knowledge_view is allowed only for person_as_is or person_after_timeout, not {source!r}"
                )
            action_obj["knowledge_view"] = encoded_view

    body: dict[str, Any] = {
        "task_id": cleaned_task_id,
        "steer_id": normalized_steer_id,
        "action": action_obj,
    }
    if person_steering_id and str(person_steering_id).strip():
        body["person_steering_id"] = normalize_control_id(str(person_steering_id), prefix="psteer")
    return body


def decode_task_steer(verified: VerifiedFrame) -> DecodedTaskSteer:
    """Decode a verified protocol 1 ``task.steer`` frame."""

    body = verified.require_body(TaskSteerBody)
    task_id = body.task_id.strip()
    steer_id = body.steer_id.strip()
    raw_person_steer = wire_optional(body.person_steering_id)
    person_steering_id = (
        str(raw_person_steer).strip()
        if isinstance(raw_person_steer, str) and raw_person_steer.strip()
        else None
    )
    action = body.action
    action_type = str(action.type).strip()
    if action_type not in VALID_STEER_ACTIONS:
        raise ValueError(f"Unsupported task.steer action.type: {action_type!r}")
    guidance_source: Optional[str] = None
    guidance_text: Optional[str] = None
    attachments: tuple[dict[str, Any], ...] = ()
    replied_message: Optional[RepliedMessage] = None
    knowledge_view: Optional[KnowledgeView] = None
    sender_agent_id, sender_runtime, is_ts, is_lead = _verified_sender_flags(verified)
    if action_type == "guidance":
        raw_source = wire_optional(getattr(action, "source", MISSING))
        guidance_source = str(raw_source).strip() if isinstance(raw_source, str) else None
        raw_text = wire_optional(getattr(action, "text", MISSING))
        guidance_text = str(raw_text) if isinstance(raw_text, str) else ""
        raw_atts = wire_optional(getattr(action, "attachments", MISSING))
        if raw_atts is not None:
            attachments = tuple(wire_dump(item) for item in raw_atts)
        raw_replied = wire_optional(getattr(action, "replied_message", MISSING))
        replied_message = decode_replied_message(wire_dump(raw_replied) if raw_replied is not None else None)
        raw_view = wire_optional(getattr(action, "knowledge_view", MISSING))
        if raw_view is not None:
            if is_ts and guidance_source in SESSION_GUIDANCE_SOURCES:
                try:
                    knowledge_view = decode_knowledge_view(wire_dump(raw_view))
                except KnowledgeViewValidationError as exc:
                    raise FrameRefused(
                        "invalid_body",
                        str(exc),
                        at="/body/action/knowledge_view",
                    ) from exc
            else:
                _LOGGER.warning(
                    "Ignoring unauthorized knowledge_view on task.steer. "
                    "event=task_steer_knowledge_view_dropped task_id=%s steer_id=%s "
                    "source=%s sender_runtime=%s sender_is_team_services=%s",
                    task_id,
                    steer_id,
                    guidance_source or "-",
                    sender_runtime or "-",
                    is_ts,
                )

    expires_at = parse_timestamp(str(verified.frame.expires_at))
    raw_issued = getattr(verified.frame, "issued_at", None)
    issued_at = parse_timestamp(str(raw_issued)) if raw_issued is not None else None
    return DecodedTaskSteer(
        task_id=task_id,
        steer_id=steer_id,
        person_steering_id=person_steering_id,
        action_type=action_type,
        guidance_source=guidance_source,
        guidance_text=guidance_text,
        attachments=attachments,
        replied_message=replied_message,
        sender_agent_id=sender_agent_id,
        sender_runtime=sender_runtime,
        sender_is_team_services=is_ts,
        sender_is_lead=is_lead,
        expires_at=expires_at,
        issued_at=issued_at,
        knowledge_view=knowledge_view,
    )


def _opt_str(value: Any) -> Optional[str]:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return None


def decode_access_decision(verified: VerifiedFrame) -> DecodedAccessDecision:
    """Decode a verified protocol 1 ``access.decision`` frame."""

    body = verified.require_body(AccessDecisionBody)
    request_id = _opt_str(body.request_id)
    task_id = _opt_str(body.task_id)
    if not request_id or not task_id:
        raise ValueError("access.decision body requires non-empty request_id and task_id")
    status = body.status
    state = _opt_str(status.state)
    if not state or state not in VALID_ACCESS_DECISION_STATES:
        raise ValueError(f"Unsupported access.decision status.state: {status.state!r}")
    sender_agent_id, sender_runtime, is_ts, _is_lead = _verified_sender_flags(verified)
    expires_at_frame = parse_timestamp(str(verified.frame.expires_at))
    return DecodedAccessDecision(
        request_id=request_id,
        task_id=task_id,
        state=state,
        level=_opt_str(wire_optional(getattr(status, "level", MISSING))),
        lifetime=_opt_str(wire_optional(getattr(status, "lifetime", MISSING))),
        expires_at=_opt_str(wire_optional(getattr(status, "expires_at", MISSING))),
        note=_opt_str(wire_optional(getattr(status, "note", MISSING))),
        withdrawn_by=_opt_str(wire_optional(getattr(status, "by", MISSING))),
        refused_code=_opt_str(wire_optional(getattr(status, "code", MISSING))),
        refused_message=_opt_str(wire_optional(getattr(status, "message", MISSING))),
        decider=_opt_str(wire_optional(getattr(status, "decider", MISSING))),
        sender_agent_id=sender_agent_id,
        sender_runtime=sender_runtime,
        sender_is_team_services=is_ts,
        expires_at_frame=expires_at_frame,
        choice=_opt_str(wire_optional(getattr(status, "choice", MISSING))),
        seen_version=_opt_str(wire_optional(getattr(status, "seen_version", MISSING))),
    )


def decode_ledger_fact(verified: VerifiedFrame) -> DecodedLedgerFact:
    """Decode a verified protocol 1 ``ledger.fact`` frame (A2)."""

    sender_agent_id, sender_runtime, sender_is_team_services, _ = _verified_sender_flags(verified)
    if not sender_is_team_services:
        raise FrameRefused(
            "wrong_sender",
            "ledger.fact must be sent by team_services without an agent session",
            at="/issuer",
        )
    if not isinstance(verified.body, LedgerFactBody):
        raise FrameRefused("invalid_body", "ledger.fact body must be a LedgerFactBody", at="/body")
    body = verified.body
    fact = wire_dump(body.fact)
    task_id = wire_optional(body.task_id)
    return DecodedLedgerFact(
        fact_id=body.fact_id,
        task_id=str(task_id) if task_id else None,
        fact_type=body.fact.type,
        fact=fact,
        body=wire_dump(body),
        sender_agent_id=sender_agent_id,
        sender_runtime=sender_runtime,
        sender_is_team_services=sender_is_team_services,
    )


def verify_ledger_fact_sender_and_audience(
    decoded: DecodedLedgerFact,
    verified: VerifiedFrame,
    *,
    expected_agent_id: str,
    team_id: str,
    logger: logging.Logger = _LOGGER,
) -> None:
    """Verify ``ledger.fact`` came from this installation's ``team_services`` for ``expected_agent_id`` (A2)."""

    frame = verified.frame
    issuer = frame.issuer
    audience = frame.audience
    cert = verified.certificate
    if (
        cert is None
        or not decoded.sender_is_team_services
        or issuer.installation != audience.installation
        or cert.installation != audience.installation
        or issuer.team != team_id
    ):
        logger.warning(
            "Refused ledger.fact from unauthorized or cross-installation/cross-team sender. "
            "event=agent_ledger_fact_wrong_sender team_id=%s fact_id=%s fact_type=%s "
            "issuer_installation=%s audience_installation=%s issuer_team=%s sender_runtime=%s",
            team_id,
            decoded.fact_id,
            decoded.fact_type,
            issuer.installation,
            audience.installation,
            issuer.team,
            decoded.sender_runtime,
        )
        raise FrameRefused(
            "wrong_sender",
            "ledger.fact must be sent by this installation's team_services without an agent session",
            at="/issuer",
        )
    if audience.team != team_id or audience.target != "agent" or audience.id != expected_agent_id:
        logger.warning(
            "Refused ledger.fact with mismatched audience. "
            "event=agent_ledger_fact_wrong_audience team_id=%s fact_id=%s expected_agent=%s audience=%s:%s:%s",
            team_id,
            decoded.fact_id,
            expected_agent_id,
            audience.team,
            audience.target,
            audience.id,
        )
        raise FrameRefused(
            "wrong_audience",
            f"ledger.fact audience {audience.team}:{audience.target}:{audience.id} does not match {team_id}:agent:{expected_agent_id}",
            at="/audience",
        )


def decode_wait_ended(
    verified: VerifiedFrame,
    *,
    delivery_attempt: int = 1,
    stored_at: Optional[datetime] = None,
) -> DecodedWaitEnded:
    """Decode a verified protocol 1 ``wait.ended`` frame (A3, CP9)."""

    sender_agent_id, sender_runtime, sender_is_team_services, _ = _verified_sender_flags(verified)
    if not sender_is_team_services:
        raise FrameRefused(
            "wrong_sender",
            "wait.ended must be sent by team_services without an agent session",
            at="/issuer",
        )
    if not isinstance(verified.body, WaitEndedBody):
        raise FrameRefused("invalid_body", "wait.ended body must be a WaitEndedBody", at="/body")
    body = verified.body
    return DecodedWaitEnded(
        wait_id=body.wait_id,
        task_id=body.task_id,
        root_task_id=body.root_task_id,
        ended=wire_dump(body.ended),
        body=wire_dump(body),
        sender_agent_id=sender_agent_id,
        sender_runtime=sender_runtime,
        sender_is_team_services=sender_is_team_services,
        expires_at_frame=_utc(parse_timestamp(verified.frame.expires_at)),
        delivery_attempt=max(1, int(delivery_attempt or 1)),
        stored_at=_utc(stored_at) if stored_at is not None else None,
    )


def verify_wait_ended_sender_and_audience(
    decoded: DecodedWaitEnded,
    verified: VerifiedFrame,
    *,
    expected_agent_id: str,
    team_id: str,
    logger: logging.Logger = _LOGGER,
) -> None:
    """Verify ``wait.ended`` came from this installation's ``team_services`` for ``expected_agent_id``."""

    frame = verified.frame
    issuer = frame.issuer
    audience = frame.audience
    cert = verified.certificate
    if (
        cert is None
        or not decoded.sender_is_team_services
        or issuer.installation != audience.installation
        or cert.installation != audience.installation
        or issuer.team != team_id
    ):
        logger.warning(
            "Refused wait.ended from unauthorized or cross-installation/cross-team sender. "
            "event=agent_wait_ended_wrong_sender team_id=%s wait_id=%s task_id=%s "
            "issuer_installation=%s audience_installation=%s issuer_team=%s sender_runtime=%s",
            team_id,
            decoded.wait_id,
            decoded.task_id,
            issuer.installation,
            audience.installation,
            issuer.team,
            decoded.sender_runtime,
        )
        raise FrameRefused(
            "wrong_sender",
            "wait.ended must be sent by this installation's team_services without an agent session",
            at="/issuer",
        )
    if audience.team != team_id or audience.target != "agent" or audience.id != expected_agent_id:
        logger.warning(
            "Refused wait.ended with mismatched audience. "
            "event=agent_wait_ended_wrong_audience team_id=%s wait_id=%s task_id=%s "
            "expected_agent=%s audience=%s:%s:%s",
            team_id,
            decoded.wait_id,
            decoded.task_id,
            expected_agent_id,
            audience.team,
            audience.target,
            audience.id,
        )
        raise FrameRefused(
            "wrong_audience",
            f"wait.ended audience {audience.team}:{audience.target}:{audience.id} does not match {team_id}:agent:{expected_agent_id}",
            at="/audience",
        )


def verify_access_decision_sender_and_audience(
    decoded: DecodedAccessDecision,
    verified: VerifiedFrame,
    *,
    expected_agent_id: str,
    team_id: str,
    logger: logging.Logger = _LOGGER,
) -> None:
    """Verify ``access.decision`` came from this installation's ``team_services`` for ``expected_agent_id`` (C01, F4)."""

    frame = verified.frame
    issuer = frame.issuer
    audience = frame.audience
    cert = verified.certificate
    if (
        cert is None
        or not decoded.sender_is_team_services
        or issuer.installation != audience.installation
        or cert.installation != audience.installation
        or issuer.team != team_id
    ):
        logger.warning(
            "Refused access.decision from unauthorized or cross-installation/cross-team sender. "
            "event=holder_access_decision_wrong_sender team_id=%s task_id=%s request_id=%s "
            "issuer_installation=%s audience_installation=%s issuer_team=%s sender_agent=%s sender_runtime=%s",
            team_id,
            decoded.task_id,
            decoded.request_id,
            issuer.installation,
            audience.installation,
            issuer.team,
            decoded.sender_agent_id or "-",
            decoded.sender_runtime,
        )
        raise FrameRefused(
            "wrong_sender",
            "access.decision must be sent by this installation's team_services without an agent session",
            at="/issuer",
        )
    if audience.team != team_id:
        logger.warning(
            "Refused access.decision with mismatched audience team. "
            "event=holder_access_decision_audience_mismatch team_id=%s task_id=%s request_id=%s "
            "expected_agent=%s audience=%s:%s:%s",
            team_id,
            decoded.task_id,
            decoded.request_id,
            expected_agent_id,
            audience.target,
            audience.team,
            audience.id,
        )
        raise FrameRefused(
            "wrong_team",
            f"access.decision audience team {audience.team!r} does not match {team_id!r}",
            at="/audience/team",
        )
    if audience.target != "agent" or audience.id != expected_agent_id:
        logger.warning(
            "Refused access.decision with mismatched audience. "
            "event=holder_access_decision_audience_mismatch team_id=%s task_id=%s request_id=%s "
            "expected_agent=%s audience=%s:%s:%s",
            team_id,
            decoded.task_id,
            decoded.request_id,
            expected_agent_id,
            audience.target,
            audience.team,
            audience.id,
        )
        raise FrameRefused(
            "wrong_audience",
            f"access.decision audience {audience.target}:{audience.id} does not match agent:{expected_agent_id}",
            at="/audience/id",
        )


def verify_access_decision_custody(
    team_custody_repo: Optional[TeamCustodyRepository],
    *,
    team_id: str,
    task_id: str,
    receiver_agent_id: str,
    pending_takeover_from_holder: Optional[str] = None,
    logger: logging.Logger = _LOGGER,
) -> Any:
    """Check ``team_services_task_custody`` before resuming an access wait (C01).

    Returns the custody row when present (caller handles ``row.is_terminal`` by
    clearing stale access blockers). Refuses with ``DeliveryRefused('not_holder')``
    when custody names a different holder than ``receiver_agent_id`` and
    ``pending_takeover_from_holder``.
    """

    row = team_custody_repo.get(team_id, task_id) if team_custody_repo is not None else None
    if row is None or row.is_terminal:
        return row
    if (
        row.holder_agent_id is not None
        and row.holder_agent_id != receiver_agent_id
        and (
            not pending_takeover_from_holder
            or row.holder_agent_id != pending_takeover_from_holder
        )
    ):
        logger.warning(
            "Refused access.decision because another agent holds the task in team custody. "
            "event=holder_access_decision_not_holder team_id=%s task_id=%s receiver=%s holder=%s",
            team_id,
            task_id,
            receiver_agent_id,
            row.holder_agent_id,
        )
        raise DeliveryRefused(
            "not_holder",
            task_id=task_id,
            current_custody_token=row.custody_token if row.custody_token >= 1 else None,
        )
    return row


def _expected_root_task_id(row: Any, task_info: Any) -> Optional[str]:
    if row is not None and getattr(row, "root_task_id", None):
        return str(row.root_task_id)
    if task_info is not None:
        persisted = str(getattr(task_info, "protocol1_root_task_id", "") or "").strip()
        if persisted:
            return persisted
        gw = getattr(getattr(task_info, "meta", None), "gateway_context", None)
        token = getattr(gw, "task_context", None)
        bound = getattr(token, "bound_to", None)
        bound_id = str(getattr(bound, "id", "") or "").strip()
        if bound_id:
            return bound_id
    return None


def _verify_optional_root_authority(
    verified: VerifiedFrame,
    *,
    task_id: str,
    expected_root_task_id: Optional[str],
    kind: str,
    logger: logging.Logger,
) -> None:
    if verified.authority is None:
        return
    bound_to = verified.authority.token.bound_to
    bound_type = getattr(bound_to, "type", None)
    bound_id = str(getattr(bound_to, "id", "") or "").strip()
    if bound_type != "root_task" or not bound_id:
        logger.warning(
            "Refused %s whose authority token is not a root_task token. "
            "event=protocol1_control_bad_authority kind=%s task_id=%s bound_type=%s",
            kind,
            kind,
            task_id,
            bound_type or "-",
        )
        raise DeliveryRefused("not_holder", task_id=task_id)
    if expected_root_task_id and bound_id != expected_root_task_id:
        logger.warning(
            "Refused %s whose authority root_task_id disagreed with task. "
            "event=protocol1_control_root_mismatch kind=%s task_id=%s expected_root=%s actual_root=%s",
            kind,
            kind,
            task_id,
            expected_root_task_id,
            bound_id,
        )
        raise DeliveryRefused("not_holder", task_id=task_id)


def _sender_is_authorized_for_task(
    verified: VerifiedFrame,
    *,
    row: Any,
    task_info: Any,
) -> bool:
    sender_agent_id, _runtime, is_ts, is_lead = _verified_sender_flags(verified)
    if is_ts or is_lead:
        return True
    if not sender_agent_id:
        return False
    if row is not None and row.requester_target == "agent" and row.requester_id == sender_agent_id:
        return True
    if task_info is not None:
        header = getattr(task_info, "header", None)
        from_agent = str(getattr(header, "from_agent_id", "") or "").strip()
        reply_key = str(getattr(header, "response_routing_key", "") or "").strip()
        if sender_agent_id in {from_agent, reply_key}:
            return True
    return False


def verify_task_stop_sender(
    verified: VerifiedFrame,
    *,
    team_custody_repo: Optional[TeamCustodyRepository],
    team_id: str,
    task_id: str,
    task_info: Any = None,
    logger: logging.Logger = _LOGGER,
) -> Any:
    """Verify ``task.stop`` sender and optional ``root_task`` authority binding; return custody row if present."""

    row = team_custody_repo.get(team_id, task_id) if team_custody_repo is not None else None
    if not _sender_is_authorized_for_task(verified, row=row, task_info=task_info):
        logger.warning(
            "Holder refused unauthorized task.stop frame. "
            "event=holder_task_stop_unauthorized team_id=%s task_id=%s sender_agent=%s sender_runtime=%s",
            team_id,
            task_id,
            verified.frame.issuer.agent or "-",
            verified.frame.issuer.runtime,
        )
        raise DeliveryRefused("not_holder", task_id=task_id)
    _verify_optional_root_authority(
        verified,
        task_id=task_id,
        expected_root_task_id=_expected_root_task_id(row, task_info),
        kind="task.stop",
        logger=logger,
    )
    return row


def verify_task_steer_sender_and_holder(
    verified: VerifiedFrame,
    *,
    team_custody_repo: Optional[TeamCustodyRepository],
    team_id: str,
    task_id: str,
    receiver_agent_id: str,
    task_info: Any = None,
    pending_takeover_from_holder: Optional[str] = None,
    logger: logging.Logger = _LOGGER,
) -> Any:
    """Verify ``task.steer`` sender, authority binding, and that ``receiver_agent_id`` holds ``task_id``."""

    row = team_custody_repo.get(team_id, task_id) if team_custody_repo is not None else None
    if not _sender_is_authorized_for_task(verified, row=row, task_info=task_info):
        logger.warning(
            "Holder refused unauthorized task.steer frame. "
            "event=holder_task_steer_unauthorized team_id=%s task_id=%s receiver=%s sender_agent=%s",
            team_id,
            task_id,
            receiver_agent_id,
            verified.frame.issuer.agent or "-",
        )
        raise DeliveryRefused("not_holder", task_id=task_id)
    _verify_optional_root_authority(
        verified,
        task_id=task_id,
        expected_root_task_id=_expected_root_task_id(row, task_info),
        kind="task.steer",
        logger=logger,
    )
    if row is not None:
        if row.is_terminal:
            raise DeliveryRefused("task_closed", task_id=task_id)
        if (
            row.holder_agent_id is not None
            and row.holder_agent_id != receiver_agent_id
            and (
                not pending_takeover_from_holder
                or row.holder_agent_id != pending_takeover_from_holder
            )
        ):
            logger.warning(
                "Refused task.steer because another agent holds the task in team custody. "
                "event=holder_task_steer_not_holder team_id=%s task_id=%s receiver=%s holder=%s",
                team_id,
                task_id,
                receiver_agent_id,
                row.holder_agent_id,
            )
            raise DeliveryRefused(
                "not_holder",
                task_id=task_id,
                current_custody_token=row.custody_token if row.custody_token >= 1 else None,
            )
    return row


# -- cached team custody repository helper (C20(2)) --------------------------------


def get_team_custody_repository(agent: Any) -> Optional[TeamCustodyRepository]:
    """Return a cached ``TeamCustodyRepository`` for ``agent`` (avoiding per-subtask schema init)."""

    bridge = getattr(agent, "_protocol1_work_bridge", None)
    bridge_repo = getattr(bridge, "team_custody_repo", None) if bridge is not None else None
    if isinstance(bridge_repo, TeamCustodyRepository):
        return bridge_repo
    cached = getattr(agent, "_team_custody_repository", None)
    if isinstance(cached, TeamCustodyRepository):
        return cached
    storage_settings = getattr(getattr(agent, "task_manager", None), "storage_settings", None)
    if storage_settings is None:
        return None
    repo = TeamCustodyRepository(storage_settings)
    with contextlib.suppress(Exception):
        agent._team_custody_repository = repo
    return repo


def _archived_is_cancelled(archived: Any) -> bool:
    """Whether an archived task record from ``get_task_from_db`` ended in cancelled state (never completed)."""

    if isinstance(archived, Mapping):
        raw_status = archived.get("status")
        if isinstance(raw_status, ProgressState):
            return raw_status is ProgressState.CANCELLED
        if isinstance(raw_status, str) and raw_status.strip():
            return raw_status.strip().lower() == ProgressState.CANCELLED.value
        main_task = archived.get("main_task")
        if main_task is not None:
            return _task_obj_is_cancelled(main_task)
        return False
    return _task_obj_is_cancelled(archived)


def _task_obj_is_cancelled(task_or_info: Any) -> bool:
    state = getattr(task_or_info, "state", None)
    if isinstance(state, ProgressState):
        return state is ProgressState.CANCELLED
    if isinstance(state, str) and state.strip():
        return state.strip().lower() == ProgressState.CANCELLED.value
    task_obj = getattr(task_or_info, "task", task_or_info)
    task_state = getattr(task_obj, "task_state", None)
    if isinstance(task_state, Sequence) and task_state:
        last = task_state[-1]
        if isinstance(last, tuple) and last:
            head = last[0]
            if isinstance(head, ProgressState):
                return head is ProgressState.CANCELLED
            if isinstance(head, str):
                return head.strip().lower() == ProgressState.CANCELLED.value
    return False


async def send_compensating_cancelled_result(
    agent: Any,
    *,
    row: Any,
    task_id: str,
    reason: str,
    agent_id: str,
    logger: logging.Logger = _LOGGER,
) -> bool:
    """Emit a cancelled ``task.result`` carrying ``row.custody_token`` when ``team_services`` still records this agent as holder (C17)."""

    if (
        row is None
        or getattr(row, "state", None) != STATE_CLAIMED
        or getattr(row, "holder_agent_id", None) != agent_id
    ):
        return False
    token = getattr(row, "custody_token", None)
    if not isinstance(token, int) or isinstance(token, bool) or token < 1:
        return False
    bridge = getattr(agent, "_protocol1_work_bridge", None)
    if bridge is None:
        return False
    now_iso = format_timestamp(utc_now())
    cancelled_task = Task(
        task_id=task_id,
        parent_task_id=getattr(row, "parent_task_id", None),
        task_state=[(ProgressState.CANCELLED, now_iso)],
        task_type=MessageMetaType.RESPONSE,
        problem_statement="",
        errors=[reason] if reason else [],
        answer=f"Conversation cancelled: {reason}",
    )
    requester_target = str(getattr(row, "requester_target", "") or "").strip()
    requester_id = str(getattr(row, "requester_id", "") or "").strip()
    conversation_id = getattr(row, "conversation_id", None)
    if requester_target == "agent" and requester_id:
        await bridge.send_delegated_task_result(
            task=cancelled_task,
            requester_agent_id=requester_id,
            conversation_id=conversation_id,
            custody_version=token,
            cancel_reason="stopped",
        )
    elif requester_target == "edge" and requester_id and getattr(row, "delivery_ref", None):
        await bridge.send_task_result(
            task=cancelled_task,
            reply_edge=requester_id,
            delivery_ref=str(row.delivery_ref),
            conversation_id=conversation_id,
            custody_version=token,
            cancel_reason="stopped",
        )
    else:
        return False
    logger.info(
        "Sent compensating cancelled task.result so team_services closes claimed custody after stop. "
        "event=protocol1_task_stop_compensating_result agent_id=%s task_id=%s custody_token=%d requester=%s:%s",
        agent_id,
        task_id,
        token,
        requester_target,
        requester_id,
    )
    return True


def _reply_target_for_unconfirmed_stop(coordinator: Any, task_info: Any, row: Any) -> tuple[str, str]:
    from custom_agents.protocol1_custody_runtime import _reply_target_from_task_info

    awaiting_meta = getattr(coordinator, "_awaiting_meta", None)
    task_id = task_info.task.task_id
    if isinstance(awaiting_meta, Mapping) and task_id in awaiting_meta:
        meta = awaiting_meta[task_id]
        return str(meta.reply_target), str(meta.reply_id)
    if row is not None and getattr(row, "requester_target", None) and getattr(row, "requester_id", None):
        return str(row.requester_target), str(row.requester_id)
    return _reply_target_from_task_info(task_info)


# -- verified protocol 1 task.steer attachments (C06) -------------------------------


async def verify_and_keep_protocol1_steer_attachments(
    agent: Any,
    task_info: Any,
    raw_attachments: Sequence[Mapping[str, Any]],
    *,
    steer_id: str,
    blob_store: Optional[BlobStore],
    logger: logging.Logger = _LOGGER,
) -> list[UserTaskAttachment]:
    """Verify ``UA1_BLOBS`` integrity on a verified ``task.steer`` and record attachments on the task (C06).

    For person-originated ``tasks.steer``, ``team_services`` checks each attachment's ownership
    against the person (``TaskOperations._attachments_owned`` / ``BlobService.attachment_owned_by``)
    before signing ``task.steer``; this helper then verifies each ``UA1_BLOBS`` reference's
    SHA-256 digest and byte size directly against ``BlobStore``.
    """

    if not raw_attachments:
        return []
    task_id = task_info.task.task_id
    if blob_store is None:
        logger.warning(
            "Refused protocol 1 task.steer with attachments because UA1_BLOBS is unavailable. "
            "event=task_steer_blob_store_unavailable agent_id=%s task_id=%s steer_id=%s",
            getattr(agent, "id", "-"),
            task_id,
            steer_id,
        )
        raise DeliveryRefused("task_unknown", task_id=task_id)

    verified_attachments: list[UserTaskAttachment] = []
    for raw_item in raw_attachments:
        try:
            decoded_att = decode_protocol1_attachment(raw_item)
            blob_ref = raw_item.get("blob")
            if not isinstance(blob_ref, Mapping):
                raise BlobCorrupted("task.steer attachment missing blob reference")
            await fetch_verified_blob(
                blob_store,
                blob_ref,
                max_bytes=MAX_TASK_ATTACHMENT_BYTES,
            )
        except (ValueError, BlobCorrupted, BlobTooLarge, BlobDeleted, BlobNotFound) as exc:
            logger.warning(
                "Refused protocol 1 task.steer because an attachment blob failed verification. "
                "event=task_steer_blob_refused agent_id=%s task_id=%s steer_id=%s error=%s",
                getattr(agent, "id", "-"),
                task_id,
                steer_id,
                exc,
            )
            raise DeliveryRefused("task_unknown", task_id=task_id) from exc
        verified_attachments.append(decoded_att)

    names = ", ".join(att.filename for att in verified_attachments)
    details = task_files_details(
        verified_attachments,
        message_id=steer_id,
        message_type="task.steer",
    )
    entry = await _run_tm_op(
        agent.task_manager,
        agent.task_manager.append_history_entry,
        task_id,
        f"Files sent with protocol 1 steering accepted: {names}",
        entry_type=TaskHistoryType.TASK_EVENT,
        importance=TaskHistoryImportance.NORMAL,
        details=details,
    )
    if entry is None:
        raise DeliveryRefused("task_closed", task_id=task_id)
    return verified_attachments


# -- higher-layer hook registries (keeps protocol1_control_work acyclic, C36) -------

TaskStopExecutor = Callable[..., Any]
RecordGuidanceHistoryFn = Callable[..., Any]


class SavedProactiveGuidanceFn(Protocol):
    def __call__(
        self,
        task_info: Any,
        batch_exists: Callable[[str], bool] = ...,
    ) -> tuple[Mapping[str, Any], set[str]]: ...


MidTurnSteeringEnabledFn = Callable[[Any], bool]
# ``task_steering_runtime.apply_person_task_steer``: a person's guidance from ``tasks.steer``.
PersonGuidanceFn = Callable[..., Awaitable[str]]
# ``access_request_runtime.handle_access_decision``: protocol 1 ``access.decision`` on ``work.control.<agent>``.
AccessDecisionExecutor = Callable[..., Awaitable[str]]

_TASK_STOP_EXECUTOR: Optional[TaskStopExecutor] = None
_RECORD_GUIDANCE_HISTORY_FN: Optional[RecordGuidanceHistoryFn] = None
_SAVED_PROACTIVE_GUIDANCE_FN: Optional[SavedProactiveGuidanceFn] = None
_MID_TURN_STEERING_ENABLED_FN: Optional[MidTurnSteeringEnabledFn] = None
_PERSON_GUIDANCE_FN: Optional[PersonGuidanceFn] = None
_ACCESS_DECISION_HANDLER: Optional[AccessDecisionExecutor] = None


def register_task_stop_executor(handler: Optional[TaskStopExecutor]) -> None:
    """Register the higher-layer ``stop_task_execution`` handler invoked by ``handle_task_stop``."""

    global _TASK_STOP_EXECUTOR
    _TASK_STOP_EXECUTOR = handler


def register_access_decision_handler(handler: Optional[AccessDecisionExecutor]) -> None:
    """Register the higher-layer ``handle_access_decision`` handler without a module cycle."""

    global _ACCESS_DECISION_HANDLER
    _ACCESS_DECISION_HANDLER = handler


def register_task_steering_hooks(
    *,
    record_guidance_history: Optional[RecordGuidanceHistoryFn],
    saved_proactive_guidance: Optional[SavedProactiveGuidanceFn],
    mid_turn_steering_enabled: Optional[MidTurnSteeringEnabledFn],
    person_guidance: Optional[PersonGuidanceFn],
) -> None:
    """Register higher-layer steering hooks invoked by ``apply_protocol1_task_steer``."""

    global _RECORD_GUIDANCE_HISTORY_FN, _SAVED_PROACTIVE_GUIDANCE_FN, _MID_TURN_STEERING_ENABLED_FN
    global _PERSON_GUIDANCE_FN
    _RECORD_GUIDANCE_HISTORY_FN = record_guidance_history
    _SAVED_PROACTIVE_GUIDANCE_FN = saved_proactive_guidance
    _MID_TURN_STEERING_ENABLED_FN = mid_turn_steering_enabled
    _PERSON_GUIDANCE_FN = person_guidance


def _resolve_person_guidance_hook() -> PersonGuidanceFn:
    if _PERSON_GUIDANCE_FN is None:
        raise RuntimeError(
            "Protocol 1 person guidance hook is not registered yet; deferring steer application for retry."
        )
    return _PERSON_GUIDANCE_FN


def _resolve_task_stop_executor() -> TaskStopExecutor:
    handler = _TASK_STOP_EXECUTOR
    if handler is None:
        raise RuntimeError(
            "Protocol 1 task.stop executor is not registered yet; deferring stop execution for retry."
        )
    return handler


def _resolve_access_decision_handler() -> AccessDecisionExecutor:
    handler = _ACCESS_DECISION_HANDLER
    if handler is None:
        raise RuntimeError(
            "Protocol 1 access.decision handler is not registered yet; deferring decision handling for retry."
        )
    return handler


def pending_takeover_from_holder(
    agent: Any,
    task_id: str,
    *,
    include_adopted: bool = False,
    task_info: Any = None,
) -> Optional[str]:
    """Return the former holder id for a pending custody takeover of ``task_id`` (F2, ARC-6).

    When ``include_adopted`` is ``False`` (the default), only pre-adoption takeovers
    (``source_owner_agent_id is not None``) are returned. When ``include_adopted`` is ``True``,
    post-adoption takeovers (``source_owner_agent_id is None``) and ``task_info.awaiting_custody``
    are also covered.
    """

    bridge = getattr(agent, "_protocol1_work_bridge", None)
    custody_coord = getattr(bridge, "custody_coordinator", None) or getattr(
        agent, "_protocol1_custody_coordinator", None
    )
    holder: Any = None
    if custody_coord is not None:
        if include_adopted and callable(getattr(custody_coord, "any_pending_takeover_from_holder", None)):
            holder = custody_coord.any_pending_takeover_from_holder(task_id)
        elif callable(getattr(custody_coord, "pending_takeover_from_holder", None)):
            holder = custody_coord.pending_takeover_from_holder(task_id)
    if not holder and include_adopted and task_info is not None and bool(getattr(task_info, "awaiting_custody", False)):
        holder = getattr(task_info, "takeover_from_agent_id", None)
    cleaned = str(holder).strip() if isinstance(holder, str) and holder.strip() else None
    return cleaned


async def _clear_stale_access_blocker(agent: Any, task_id: str) -> None:
    """Remove a stale ``ACCESS_REQUEST_BLOCKER`` on a task that custody already closed."""

    manager = getattr(agent, "task_manager", None)
    if manager is None:
        return
    await _run_tm_op(manager, functools.partial(clear_stale_access_blocker, manager), task_id)


def _resolve_task_steering_hooks() -> tuple[
    RecordGuidanceHistoryFn, SavedProactiveGuidanceFn, MidTurnSteeringEnabledFn
]:
    if (
        _RECORD_GUIDANCE_HISTORY_FN is None
        or _SAVED_PROACTIVE_GUIDANCE_FN is None
        or _MID_TURN_STEERING_ENABLED_FN is None
    ):
        raise RuntimeError(
            "Protocol 1 task.steer hooks are not registered yet; deferring steer application for retry."
        )
    return _RECORD_GUIDANCE_HISTORY_FN, _SAVED_PROACTIVE_GUIDANCE_FN, _MID_TURN_STEERING_ENABLED_FN


def can_send_team_stop(agent: Any) -> bool:
    """True when ``agent`` has an attached protocol 1 bridge authorized to send ``task.stop`` (lead_host)."""

    bridge = getattr(agent, "_protocol1_work_bridge", None)
    if bridge is None or not callable(getattr(bridge, "send_task_stop", None)):
        return False
    if getattr(agent, "is_team_lead", False):
        return True
    identity_provider = getattr(bridge, "identity_provider", None)
    if callable(identity_provider):
        try:
            identity = identity_provider()
            roles = getattr(getattr(identity, "certificate", None), "roles", ()) or ()
            return "lead_host" in roles or "team_services" in roles
        except Exception:  # noqa: BLE001
            return False
    return False


async def _apply_steer_hold(
    agent: Any,
    *,
    task_info: Any,
    decoded: DecodedTaskSteer,
    logger: logging.Logger,
) -> str:
    """Apply a verified ``task.steer(hold)`` to a worker task (11A.4, C04, C05, C13, C27)."""

    from custom_agents.worker_steering_hold import (
        attach_hold_registry_to_task_manager,
        history_closed_person_steering_session,
        resolve_worker_hold_timing,
        schedule_hold_deadline_wakeup,
        send_worker_task_account_best_effort,
    )

    task_id = task_info.task.task_id
    history = task_info.task.execution_history or []
    if any(
        (e.details or {}).get("event") == STEERING_HOLD_APPLIED_EVENT
        and (e.details or {}).get("steer_id") == decoded.steer_id
        for e in history
    ):
        return "duplicate_hold"

    registry = attach_hold_registry_to_task_manager(agent)
    # C27: Ignore a late CG-1 refresh hold arriving after its steering session was already
    # released or guided, so the worker is never held again with no future release coming.
    if decoded.person_steering_id and (
        registry.is_session_closed(task_id, decoded.person_steering_id)
        or history_closed_person_steering_session(history, decoded.person_steering_id)
    ):
        registry.mark_session_closed(task_id, decoded.person_steering_id)
        logger.info(
            "Ignored stale steering hold for already-decided steering session. "
            "event=worker_steering_stale_hold agent_id=%s task_id=%s steer_id=%s person_steering_id=%s",
            getattr(agent, "id", "-"),
            task_id,
            decoded.steer_id,
            decoded.person_steering_id,
        )
        return "stale_hold"

    hold_seconds, margin_seconds = resolve_worker_hold_timing(agent)
    issued_at = decoded.issued_at or utc_now()
    session, is_new_hold = registry.apply_hold(
        task_id=task_id,
        steer_id=decoded.steer_id,
        issued_at=issued_at,
        expires_at=decoded.expires_at,
        person_steering_id=decoded.person_steering_id,
        steering_hold_seconds=hold_seconds,
        steering_hold_margin_seconds=margin_seconds,
    )
    if session is None:
        logger.info(
            "Ignored stale steering hold rejected by closed-session registry. "
            "event=worker_steering_stale_hold agent_id=%s task_id=%s steer_id=%s person_steering_id=%s",
            getattr(agent, "id", "-"),
            task_id,
            decoded.steer_id,
            decoded.person_steering_id or "-",
        )
        return "stale_hold"
    entry = await _run_tm_op(
        agent.task_manager,
        agent.task_manager.append_history_entry,
        task_id,
        (
            "Protocol 1 steering hold extended."
            if not is_new_hold
            else "Protocol 1 steering hold applied."
        ),
        entry_type=TaskHistoryType.TASK_EVENT,
        importance=TaskHistoryImportance.HIGH,
        details={
            "event": STEERING_HOLD_APPLIED_EVENT,
            "steer_id": decoded.steer_id,
            "person_steering_id": decoded.person_steering_id,
            "sender": decoded.sender_agent_id or decoded.sender_runtime,
            "frame_issued_at": format_timestamp(session.frame_issued_at),
            "frame_expires_at": (
                format_timestamp(session.frame_expires_at)
                if session.frame_expires_at is not None
                else None
            ),
            "deadline_utc": format_timestamp(session.local_deadline),
            "refreshed": not is_new_hold,
        },
    )
    if entry is None:
        if is_new_hold:
            registry.clear_hold(
                task_id,
                person_steering_id=decoded.person_steering_id,
                steer_id=decoded.steer_id,
                mark_closed=False,
            )
        raise DeliveryRefused("task_closed", task_id=task_id)

    schedule_hold_deadline_wakeup(agent, task_id=task_id, deadline=session.local_deadline)

    # C04: Only a brand-new hold emits immediate (and idle safe_point) task.account;
    # a CG-1 extension refresh extends the deadline without duplicating accounts.
    if is_new_hold:
        await send_worker_task_account_best_effort(
            agent,
            task_info=task_info,
            session=session,
            stage_type="immediate",
            logger=logger,
        )
        if not registry.is_turn_active(task_id) and not registry.tools_in_progress(task_id):
            await send_worker_task_account_best_effort(
                agent,
                task_info=task_info,
                session=session,
                stage_type="safe_point",
                note="Task idle between turns when hold arrived; paused at safe point.",
                logger=logger,
            )
    return "hold_recorded" if is_new_hold else "hold_refreshed"


async def _apply_steer_release(
    agent: Any,
    *,
    task_info: Any,
    decoded: DecodedTaskSteer,
    logger: logging.Logger,
) -> str:
    """Apply a verified ``task.steer(release)``, waking any held worker and sending ``steering_seen`` (C04, C09)."""

    from custom_agents.pending_work_runtime import schedule_pending_work
    from custom_agents.worker_steering_hold import (
        get_worker_hold_registry,
        send_steering_seen_progress_best_effort,
    )

    task_id = task_info.task.task_id
    if any(
        (e.details or {}).get("event") == STEERING_RELEASE_APPLIED_EVENT
        and (e.details or {}).get("steer_id") == decoded.steer_id
        for e in (task_info.task.execution_history or [])
    ):
        return "duplicate_release"

    registry = get_worker_hold_registry(agent)
    # C04: Clear the matching person_steering_id session; legacy/direct release without
    # person_steering_id clears all open holds on this task.
    registry.clear_hold(
        task_id,
        person_steering_id=decoded.person_steering_id,
        steer_id=decoded.steer_id,
        clear_all_if_unspecified=decoded.person_steering_id is None,
    )
    entry = await _run_tm_op(
        agent.task_manager,
        agent.task_manager.append_history_entry,
        task_id,
        "Protocol 1 steering release applied.",
        entry_type=TaskHistoryType.TASK_EVENT,
        importance=TaskHistoryImportance.HIGH,
        details={
            "event": STEERING_RELEASE_APPLIED_EVENT,
            "steer_id": decoded.steer_id,
            "person_steering_id": decoded.person_steering_id,
            "sender": decoded.sender_agent_id or decoded.sender_runtime,
        },
    )
    if entry is None:
        raise DeliveryRefused("task_closed", task_id=task_id)
    await send_steering_seen_progress_best_effort(
        agent,
        task_info=task_info,
        steer_id=decoded.steer_id,
        summary="Steering hold released",
        logger=logger,
    )
    schedule_pending_work(agent)
    return "release_recorded"


async def _record_hold_cleared_on_refusal(
    agent: Any,
    *,
    task_id: str,
    decoded: DecodedTaskSteer,
) -> None:
    """Persist release history if a hold was cleared before a guidance refusal so restarts agree (C02, C05)."""

    with contextlib.suppress(Exception):
        await _run_tm_op(
            agent.task_manager,
            agent.task_manager.append_history_entry,
            task_id,
            "Protocol 1 steering hold cleared by incoming steering guidance.",
            entry_type=TaskHistoryType.TASK_EVENT,
            importance=TaskHistoryImportance.NORMAL,
            details={
                "event": STEERING_RELEASE_APPLIED_EVENT,
                "steer_id": f"clear:{decoded.steer_id}",
                "person_steering_id": decoded.person_steering_id,
                "sender": decoded.sender_agent_id or decoded.sender_runtime,
                "reason": SYNTHETIC_REFUSAL_CLEAR_REASON,
            },
        )


async def apply_protocol1_task_steer(
    agent: Any,
    *,
    task_info: Any,
    decoded: DecodedTaskSteer,
    blob_store: Optional[BlobStore],
    logger: logging.Logger = _LOGGER,
) -> str:
    """Apply a verified ``task.steer`` (``hold``, ``guidance``, or ``release``) to an admitted task.

    Phase 4 Step 5 (11A.4, C02, C04, C05, C07, C13):
    - ``hold`` records a bounded per-session hold in ``WorkerHoldRegistry``, persists its
      timing fields in task history for restart recovery, and (for brand-new holds, never
      CG-1 extension refreshes) emits ``task.account(immediate)`` plus ``safe_point`` when
      the worker is idle between turns.
    - ``release`` clears the matching hold session first, records history, emits a
      ``task.progress(steering_seen=...)`` receipt, and schedules pending work.
    - ``guidance`` on a **root task** (``parent_task_id is None``) with source
      ``person_as_is`` from ``team_services`` routes through
      ``task_steering_runtime.apply_person_task_steer`` and emits ``steering_seen``.
    - ``guidance`` on a **subtask** (``parent_task_id`` set) clears any matching hold
      FIRST before any refusal check, never routes to ``apply_person_task_steer`` (so
      person steering never answers a worker's own waiting question), allows session
      steering even when ``mid_turn_steering_enabled(agent)`` is off, verifies
      ``UA1_BLOBS`` attachments, queues guidance, emits ``steering_seen``, and wakes work.
    """

    from custom_agents.pending_work_runtime import schedule_pending_work
    from custom_agents.worker_steering_hold import (
        get_worker_hold_registry,
        send_steering_seen_progress_best_effort,
    )

    _record_guidance_history, _saved_proactive_guidance, mid_turn_steering_enabled = (
        _resolve_task_steering_hooks()
    )

    task_id = task_info.task.task_id
    if decoded.action_type == "hold":
        return await _apply_steer_hold(agent, task_info=task_info, decoded=decoded, logger=logger)

    if decoded.action_type == "release":
        return await _apply_steer_release(agent, task_info=task_info, decoded=decoded, logger=logger)

    # action_type == "guidance"
    is_subtask = bool(str(getattr(task_info.task, "parent_task_id", "") or "").strip())
    if (
        not is_subtask
        and decoded.guidance_source == PERSON_GUIDANCE_SOURCE
        and decoded.sender_is_team_services
    ):
        # A person's own message on a root task from tasks.steer: may answer the root task's
        # waiting question, and emits steering_seen so 0-hold sessions move with_lead -> passed_on (C02, C07).
        person_guidance = _resolve_person_guidance_hook()
        outcome = await person_guidance(
            agent,
            task_info=task_info,
            decoded=decoded,
            keep_files=functools.partial(
                verify_and_keep_protocol1_steer_attachments, blob_store=blob_store, logger=logger
            ),
        )
        await send_steering_seen_progress_best_effort(
            agent,
            task_info=task_info,
            steer_id=decoded.steer_id,
            summary="Person steering applied",
            logger=logger,
        )
        if (
            bool(getattr(agent, "is_team_lead", False))
            and decoded.person_steering_id
            and outcome == "guidance_applied"
        ):
            from custom_agents.lead_steering_runtime import request_priority_steering_turn

            await request_priority_steering_turn(
                agent,
                task_id,
                reason="team_services_lead_wake",
                logger=logger,
            )
        return outcome

    registry = get_worker_hold_registry(agent)
    clear_all_if_unspecified = (
        decoded.person_steering_id is None
        and decoded.guidance_source in SESSION_GUIDANCE_SOURCES
    )
    # F1: Check whether a matching hold is open WITHOUT clearing/waking waiters yet so
    # an active held worker cannot wake and commit a pre-steering result while attachments,
    # history, or pending guidance are still being persisted. Every refusal and duplicate
    # branch still clears the hold (keeping C02 intact).
    has_matching_hold = is_subtask and registry.has_matching_hold(
        task_id,
        person_steering_id=decoded.person_steering_id,
        steer_id=decoded.steer_id,
        match_all_if_unspecified=clear_all_if_unspecified,
    )

    def _clear_matching_hold() -> list[Any]:
        if not is_subtask:
            return []
        return registry.clear_hold(
            task_id,
            person_steering_id=decoded.person_steering_id,
            steer_id=decoded.steer_id,
            clear_all_if_unspecified=clear_all_if_unspecified,
        )

    is_reassignment_checkpoint_steer = bool(
        decoded.sender_is_team_services and decoded.steer_id.startswith("reassign_cp_")
    )
    allow_without_mid_turn = is_reassignment_checkpoint_steer or (
        is_subtask
        and (
            has_matching_hold
            or decoded.person_steering_id is not None
            or decoded.guidance_source in SESSION_GUIDANCE_SOURCES
        )
    )
    if not mid_turn_steering_enabled(agent) and not allow_without_mid_turn:
        if _clear_matching_hold():
            await _record_hold_cleared_on_refusal(agent, task_id=task_id, decoded=decoded)
        logger.info(
            "Refused protocol 1 task.steer guidance because mid-turn steering is disabled for this agent. "
            "event=holder_task_steer_disabled agent_id=%s task_id=%s steer_id=%s",
            getattr(agent, "id", "-"),
            task_id,
            decoded.steer_id,
        )
        raise DeliveryRefused("task_closed", task_id=task_id)
    text = (decoded.guidance_text or "").strip()
    if not text:
        if _clear_matching_hold():
            await _record_hold_cleared_on_refusal(agent, task_id=task_id, decoded=decoded)
        raise DeliveryRefused("task_unknown", task_id=task_id)
    seen = getattr(agent, "_processed_task_steering_ids", None)
    if not isinstance(seen, set):
        seen = set()
        agent._processed_task_steering_ids = seen
    _saved, saved_keys = _saved_proactive_guidance(task_info)
    if decoded.steer_id in seen or decoded.steer_id in saved_keys:
        if _clear_matching_hold():
            schedule_pending_work(agent)
        return "duplicate_guidance"

    try:
        verified_attachments = await verify_and_keep_protocol1_steer_attachments(
            agent,
            task_info,
            decoded.attachments,
            steer_id=decoded.steer_id,
            blob_store=blob_store,
            logger=logger,
        )
    except DeliveryRefused:
        if _clear_matching_hold():
            await _record_hold_cleared_on_refusal(agent, task_id=task_id, decoded=decoded)
        raise
    steering = TaskSteering(
        steering_id=decoded.steer_id,
        steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
        target_task_id=task_id,
        conversation_id=getattr(getattr(task_info, "meta", None), "conversation_id", None),
        guidance_text=text,
        attachments=verified_attachments,
        replied_message=decoded.replied_message,
        knowledge_view=decoded.knowledge_view,
        status=TaskSteeringStatus.ACCEPTED,
        idempotency_key=decoded.steer_id,
        person_steering_id=decoded.person_steering_id,
        guidance_source=decoded.guidance_source,
    )
    recorded = await _record_guidance_history(agent, task_id, steering, applied=False)
    if not recorded:
        if _clear_matching_hold():
            await _record_hold_cleared_on_refusal(agent, task_id=task_id, decoded=decoded)
        raise DeliveryRefused("task_closed", task_id=task_id)
    seen.add(decoded.steer_id)
    pending_map = getattr(agent, "_pending_proactive_task_steering", None)
    if not isinstance(pending_map, dict):
        pending_map = {}
        agent._pending_proactive_task_steering = pending_map
    pending_map.setdefault(task_id, []).append(steering)
    # Record any reassignment checkpoint blob_ref in WorkLedger so Your Work and resume context
    # expose the prior holder's checkpoint for fetching from UA1_BLOBS.
    if is_reassignment_checkpoint_steer and decoded.attachments:
        try:
            from custom_agents.pending_report_runtime import get_pending_report_runtime

            cp_runtime = get_pending_report_runtime(agent)
            if cp_runtime is not None:
                for raw_att in decoded.attachments:
                    if not isinstance(raw_att, Mapping):
                        continue
                    att_id = str(raw_att.get("attachment_id") or "").strip()
                    blob = raw_att.get("blob")
                    if att_id.startswith("checkpoint_resume_") and isinstance(blob, Mapping):
                        if cp_runtime.ledger.get_task(task_id) is None:
                            cp_runtime.ledger.register_task(
                                task_id=task_id,
                                root_task_id=getattr(task_info, "root_task_id", None) or task_id,
                                parent_task_id=getattr(task_info.task, "parent_task_id", None),
                                durable=True,
                            )
                        cp_label = str(blob.get("name") or str(blob.get("sha256") or "")[:12]).strip()
                        cp_runtime.record_checkpoint_ref(
                            task_id,
                            checkpoint_ref=dict(blob),
                            summary=f"Resuming from reassignment checkpoint ({cp_label})",
                        )
                        break
        except Exception:  # noqa: BLE001 - steering delivery must still finish cleanly
            logger.warning(
                "Failed to persist reassignment checkpoint_ref into WorkLedger; continuing steer delivery. "
                "event=reassignment_checkpoint_ledger_record_failed agent_id=%s task_id=%s steer_id=%s",
                getattr(agent, "id", "-"),
                task_id,
                decoded.steer_id,
                exc_info=True,
            )
    # C23 + C30: Mark any declared assumptions referenced by this guidance for dependent rework.
    # Best-effort so a transient storage error never aborts hold release or steering_seen confirmation.
    try:
        from custom_agents.pending_report_runtime import mark_steering_corrected_assumptions

        mark_steering_corrected_assumptions(
            agent,
            task_id=task_id,
            guidance_text=text,
            steer_id=decoded.steer_id,
        )
    except Exception:  # noqa: BLE001 - steering delivery must still finish cleanly
        logger.warning(
            "Failed to mark referenced assumptions for rework during task.steer; continuing steer delivery. "
            "event=steering_assumption_rework_mark_failed agent_id=%s task_id=%s steer_id=%s",
            getattr(agent, "id", "-"),
            task_id,
            decoded.steer_id,
            exc_info=True,
        )
    # F1: Clear the matching hold and wake safe-point waiters ONLY AFTER attachments,
    # history, and pending_map are durably in place so the resumed worker reads guidance.
    _clear_matching_hold()
    await send_steering_seen_progress_best_effort(
        agent,
        task_info=task_info,
        steer_id=decoded.steer_id,
        summary="Steering guidance received",
        logger=logger,
    )
    schedule_pending_work(agent)
    return "guidance_applied"


# -- control-plane coordinator ------------------------------------------------------


def _task_history_recorded_steer(task: Any, steer_id: str) -> bool:
    """Whether ``task.execution_history`` already recorded ``steer_id`` as taken guidance or answer (C15)."""

    for entry in getattr(task, "execution_history", None) or []:
        details = getattr(entry, "details", None) or {}
        event = details.get("event")
        if event in GUIDANCE_TAKEN_EVENTS:
            key = details.get("dedupe_key") or details.get("steering_id")
            if key == steer_id:
                return True
        elif event in ANSWER_TAKEN_EVENTS and details.get("steering_id") == steer_id:
            return True
    return False


async def _steer_was_already_taken(
    agent: Any,
    task_id: str,
    steer_id: str,
    *,
    task_info: Any = None,
    archived: Any = None,
) -> bool:
    """Whether ``steer_id`` was already applied to ``task_id`` before the task finished or archived (C15).

    Prevents a deferred subtask-forwarding redelivery from raising ``DeliveryRefused("task_closed")``
    and triggering a false "your message was not added" notice after the root task completed.
    """

    seen = getattr(agent, "_processed_task_steering_ids", None)
    if isinstance(seen, set) and steer_id in seen:
        return True
    if task_info is not None and _task_history_recorded_steer(getattr(task_info, "task", None), steer_id):
        return True
    if archived is None:
        archived = await _run_tm_op(
            agent.task_manager,
            agent.task_manager.get_task_from_db,
            task_id,
        )
    if archived is None:
        return False
    archived_task = (
        archived.get("main_task")
        if isinstance(archived, Mapping)
        else getattr(archived, "task", archived)
    )
    return _task_history_recorded_steer(archived_task, steer_id)


class Protocol1ControlCoordinator:
    """Coordinate inbound ``task.stop`` and ``task.steer`` with per-task locks and early-frame buffers."""

    def __init__(
        self,
        *,
        agent_id: str,
        max_early_entries: int = DEFAULT_MAX_EARLY_CONTROL_ENTRIES,
        max_stopped_entries: int = DEFAULT_MAX_STOPPED_TASK_ENTRIES,
        task_lock_registry: Optional[Any] = None,
        clock: Callable[[], datetime] = utc_now,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._agent_id = agent_id
        self._max_early_entries = max(16, int(max_early_entries))
        self._max_stopped_entries = max(32, int(max_stopped_entries))
        self._clock = clock
        self._logger = logger
        self._early_stops: OrderedDict[str, EarlyStopEntry] = OrderedDict()
        self._early_steers: OrderedDict[str, list[DecodedTaskSteer]] = OrderedDict()
        # Maps task_id -> (stopped_at, response_sent) so duplicate stops (primary + fwd:<hash>)
        # produce at most one cancelled task.result while still allowing a late forwarded stop
        # to close a previously unconfirmed stop once team_services confirms custody (C16/C17).
        self._stopped_tasks: OrderedDict[str, tuple[datetime, bool]] = OrderedDict()
        self._shared_lock_registry = task_lock_registry
        self._task_locks: dict[str, asyncio.Lock] = (
            task_lock_registry._locks if task_lock_registry is not None else {}
        )
        self._task_lock_refs: dict[str, int] = (
            task_lock_registry._refs if task_lock_registry is not None else {}
        )

    @contextlib.asynccontextmanager
    async def _task_lock(self, task_id: str) -> Any:
        if self._shared_lock_registry is not None:
            async with self._shared_lock_registry.lock(task_id):
                yield
            return
        lock = self._task_locks.get(task_id)
        if lock is None:
            lock = asyncio.Lock()
            self._task_locks[task_id] = lock
        self._task_lock_refs[task_id] = self._task_lock_refs.get(task_id, 0) + 1
        try:
            async with lock:
                yield
        finally:
            remaining = self._task_lock_refs.get(task_id, 1) - 1
            if remaining <= 0:
                self._task_lock_refs.pop(task_id, None)
                self._task_locks.pop(task_id, None)
            else:
                self._task_lock_refs[task_id] = remaining

    @contextlib.asynccontextmanager
    async def _task_lock_for(self, task_id: str, *, agent: Any = None) -> Any:
        """Acquire the ONE shared per-task lock across control, custody, and request admission (CON-2, CON-4)."""

        if self._shared_lock_registry is not None:
            async with self._shared_lock_registry.lock(task_id):
                yield
            return
        custody_coord = getattr(agent, "_protocol1_custody_coordinator", None) if agent is not None else None
        if custody_coord is not None and callable(getattr(custody_coord, "_task_lock", None)):
            async with custody_coord._task_lock(task_id):
                yield
            return
        async with self._task_lock(task_id):
            yield

    def _prune_expired(self) -> None:
        now = _utc(self._clock())
        expired_stops = [tid for tid, entry in self._early_stops.items() if entry.expires_at <= now]
        for tid in expired_stops:
            self._early_stops.pop(tid, None)
        expired_steer_tasks: list[str] = []
        for tid, items in self._early_steers.items():
            kept = [item for item in items if item.expires_at > now]
            if kept:
                self._early_steers[tid] = kept
            else:
                expired_steer_tasks.append(tid)
        for tid in expired_steer_tasks:
            self._early_steers.pop(tid, None)

    def record_task_stopped(self, task_id: str, *, response_sent: bool = False) -> None:
        self._early_stops.pop(task_id, None)
        self._early_steers.pop(task_id, None)
        prev = self._stopped_tasks.get(task_id)
        merged_sent = bool(response_sent) or (prev is not None and prev[1])
        self._stopped_tasks[task_id] = (_utc(self._clock()), merged_sent)
        self._stopped_tasks.move_to_end(task_id)
        while len(self._stopped_tasks) > self._max_stopped_entries:
            self._stopped_tasks.popitem(last=False)

    def is_task_stopped(self, task_id: str) -> bool:
        return task_id in self._stopped_tasks

    def has_sent_stop_response(self, task_id: str) -> bool:
        entry = self._stopped_tasks.get(task_id)
        return bool(entry is not None and entry[1])

    def consume_early_stop(self, task_id: str) -> Optional[EarlyStopEntry]:
        self._prune_expired()
        return self._early_stops.pop(task_id, None)

    def consume_early_steers(self, task_id: str) -> list[DecodedTaskSteer]:
        self._prune_expired()
        return self._early_steers.pop(task_id, [])

    def _buffer_early_stop(self, decoded: DecodedTaskStop) -> None:
        self._prune_expired()
        if decoded.expires_at <= _utc(self._clock()):
            return
        self._early_steers.pop(decoded.task_id, None)
        self._early_stops[decoded.task_id] = EarlyStopEntry(
            task_id=decoded.task_id,
            stop_id=decoded.stop_id,
            reason=decoded.reason,
            cascade_to_subtasks=decoded.cascade_to_subtasks,
            expires_at=decoded.expires_at,
        )
        self._early_stops.move_to_end(decoded.task_id)
        while len(self._early_stops) > self._max_early_entries:
            self._early_stops.popitem(last=False)

    def _buffer_early_steer(self, decoded: DecodedTaskSteer) -> None:
        self._prune_expired()
        if decoded.expires_at <= _utc(self._clock()):
            return
        bucket = self._early_steers.setdefault(decoded.task_id, [])
        if any(existing.steer_id == decoded.steer_id for existing in bucket):
            return
        bucket.append(decoded)
        if len(bucket) > DEFAULT_MAX_EARLY_STEERS_PER_TASK:
            del bucket[:-DEFAULT_MAX_EARLY_STEERS_PER_TASK]
        self._early_steers.move_to_end(decoded.task_id)
        while len(self._early_steers) > self._max_early_entries:
            self._early_steers.popitem(last=False)

    async def handle_task_stop(
        self,
        decoded: DecodedTaskStop,
        verified: VerifiedFrame,
        *,
        agent: Any,
        team_custody_repo: Optional[TeamCustodyRepository],
        team_id: str,
    ) -> str:
        """Handle one verified protocol 1 ``task.stop`` on ``work.control.<agent>`` (C16(1)/C17/C20(2))."""

        stop_task_execution = _resolve_task_stop_executor()

        async with self._task_lock_for(decoded.task_id, agent=agent):
            task_info = await _run_tm_op(agent.task_manager, agent.task_manager.get_task_info, decoded.task_id)
            row = await asyncio.to_thread(
                verify_task_stop_sender,
                verified,
                team_custody_repo=team_custody_repo,
                team_id=team_id,
                task_id=decoded.task_id,
                task_info=task_info,
                logger=self._logger,
            )
            if task_info is None:
                task_info = await _run_tm_op(
                    agent.task_manager, agent.task_manager.get_task_info, decoded.task_id
                )
            reason = decoded.reason or "Task stopped by requester."
            # C16(1)/C17: requester primary stop_id and team_services forward fwd:<hash> both pass
            # replay checks; key local stop idempotency on task_id so a normal confirmed stop sends
            # at most one cancelled task.result, while a previously unconfirmed stop still answers
            # team_services once custody is recorded as claimed by this agent.
            if decoded.task_id in self._stopped_tasks:
                _, already_sent = self._stopped_tasks[decoded.task_id]
                if not already_sent:
                    archived = await _run_tm_op(
                        agent.task_manager,
                        agent.task_manager.get_task_from_db,
                        decoded.task_id,
                    )
                    if archived is None or _archived_is_cancelled(archived):
                        from custom_agents.task_terminalization_runtime import (
                            _in_flight_failure_replies,
                            failure_reply_in_flight,
                            mark_requester_notified_best_effort,
                        )

                        if decoded.task_id in _in_flight_failure_replies(agent):
                            return "already_stopped"
                        with failure_reply_in_flight(agent, decoded.task_id):
                            sent = await send_compensating_cancelled_result(
                                agent,
                                row=row,
                                task_id=decoded.task_id,
                                reason=reason,
                                agent_id=self._agent_id,
                                logger=self._logger,
                            )
                            if sent:
                                coordinator = getattr(agent, "_protocol1_custody_coordinator", None)
                                if coordinator is not None:
                                    coordinator.clear_unconfirmed_stop_reply(decoded.task_id)
                                current_info = await _run_tm_op(
                                    agent.task_manager,
                                    agent.task_manager.get_task_info,
                                    decoded.task_id,
                                )
                                if current_info is not None:
                                    await mark_requester_notified_best_effort(
                                        agent,
                                        agent.task_manager,
                                        decoded.task_id,
                                        finish_archive=True,
                                        clear_awaiting_custody=True,
                                    )
                                self.record_task_stopped(decoded.task_id, response_sent=True)
                                return "already_stopped"
                self._logger.info(
                    "Ignored duplicate task.stop for task already stopped locally. "
                    "event=protocol1_task_stop_duplicate_task agent_id=%s task_id=%s stop_id=%s",
                    self._agent_id,
                    decoded.task_id,
                    decoded.stop_id,
                )
                return "already_stopped"

            if task_info is not None:
                is_terminal = await _run_tm_op(
                    agent.task_manager,
                    agent.task_manager.is_terminal_state,
                    task_info.state,
                )
                if is_terminal:
                    sent = False
                    if _task_obj_is_cancelled(task_info):
                        from custom_agents.task_terminalization_runtime import (
                            _in_flight_failure_replies,
                            failure_reply_in_flight,
                            mark_requester_notified_best_effort,
                        )

                        if decoded.task_id not in _in_flight_failure_replies(agent):
                            with failure_reply_in_flight(agent, decoded.task_id):
                                sent = await send_compensating_cancelled_result(
                                    agent,
                                    row=row,
                                    task_id=decoded.task_id,
                                    reason=reason,
                                    agent_id=self._agent_id,
                                    logger=self._logger,
                                )
                                if sent:
                                    coordinator = getattr(agent, "_protocol1_custody_coordinator", None)
                                    if coordinator is not None:
                                        coordinator.clear_unconfirmed_stop_reply(decoded.task_id)
                                    await mark_requester_notified_best_effort(
                                        agent,
                                        agent.task_manager,
                                        decoded.task_id,
                                        finish_archive=True,
                                        clear_awaiting_custody=True,
                                    )
                    self.record_task_stopped(decoded.task_id, response_sent=sent)
                    return "already_terminal"

                awaiting_custody = bool(getattr(task_info, "awaiting_custody", False))
                coordinator = getattr(agent, "_protocol1_custody_coordinator", None)
                row_confirmed_to_self = bool(
                    row is not None
                    and getattr(row, "state", None) == STATE_CLAIMED
                    and getattr(row, "holder_agent_id", None) == self._agent_id
                    and isinstance(getattr(row, "custody_token", None), int)
                    and int(row.custody_token) >= 1
                )
                from custom_agents.worker_steering_hold import get_worker_hold_registry

                # C33: Record the stop reason BEFORE waking any steering-hold commit wait so a
                # self-cancelled turn entering handle_interrupted_turn observes the real reason
                # and suppresses duplicate replies (send_response=stop_reason is None).
                stop_reasons = getattr(agent, "_stop_reasons_by_task_id", None)
                if isinstance(stop_reasons, dict):
                    stop_reasons[decoded.task_id] = reason

                # C09: Wake any safe-point steering hold wait immediately before stopping the task.
                get_worker_hold_registry(agent).mark_stopped(decoded.task_id)

                try:
                    if awaiting_custody:
                        reply_target, reply_id = _reply_target_for_unconfirmed_stop(coordinator, task_info, row)
                        info_seq = int(getattr(task_info, "custody_sequence", 0) or 0)
                        info_token = int(getattr(task_info, "custody_token", 0) or 0)
                        if coordinator is not None:
                            coordinator.record_unconfirmed_stop(
                                decoded.task_id,
                                task=task_info.task,
                                header=task_info.header,
                                meta=task_info.meta,
                                reason=reason,
                                reply_target=reply_target,
                                reply_id=reply_id,
                                sequence=info_seq if info_seq > 0 else None,
                                custody_token=info_token,
                            )
                        await stop_task_execution(
                            agent,
                            task_info=task_info,
                            reason=reason,
                            cascade_to_subtasks=decoded.cascade_to_subtasks,
                            command_id=decoded.stop_id,
                            send_response=False,
                        )
                        sent = False
                        if row_confirmed_to_self:
                            sent = await send_compensating_cancelled_result(
                                agent,
                                row=row,
                                task_id=decoded.task_id,
                                reason=reason,
                                agent_id=self._agent_id,
                                logger=self._logger,
                            )
                            if sent:
                                if coordinator is not None:
                                    coordinator.clear_unconfirmed_stop_reply(decoded.task_id)
                                from custom_agents.task_terminalization_runtime import (
                                    mark_requester_notified_best_effort,
                                )

                                await mark_requester_notified_best_effort(
                                    agent,
                                    agent.task_manager,
                                    decoded.task_id,
                                    finish_archive=True,
                                    clear_awaiting_custody=True,
                                )
                        self.record_task_stopped(decoded.task_id, response_sent=sent)
                        return "stopped_unconfirmed"

                    if coordinator is not None:
                        coordinator.record_task_closed(decoded.task_id)
                    await stop_task_execution(
                        agent,
                        task_info=task_info,
                        reason=reason,
                        cascade_to_subtasks=decoded.cascade_to_subtasks,
                        command_id=decoded.stop_id,
                        send_response=True,
                    )
                    self.record_task_stopped(decoded.task_id, response_sent=True)
                    return "stopped"
                finally:
                    # C38: Only clear the pre-recorded stop reason if no live turn still holds
                    # decoded.task_id; a slow turn that outlasted ACTIVE_STOP_GRACE_SECONDS must
                    # still observe stop_reason in handle_interrupted_turn so it suppresses any
                    # duplicate or premature reply.
                    if isinstance(stop_reasons, dict):
                        from custom_agents.turn_registry import running_turn_works

                        still_running = any(
                            work.task_id == decoded.task_id
                            and work.turn_owner is not None
                            and not work.turn_owner.done()
                            for work in running_turn_works(agent)
                        )
                        if not still_running:
                            stop_reasons.pop(decoded.task_id, None)

            archived = await _run_tm_op(
                agent.task_manager,
                agent.task_manager.get_task_from_db,
                decoded.task_id,
            )
            if archived is not None:
                sent = False
                if _archived_is_cancelled(archived):
                    sent = await send_compensating_cancelled_result(
                        agent,
                        row=row,
                        task_id=decoded.task_id,
                        reason=reason,
                        agent_id=self._agent_id,
                        logger=self._logger,
                    )
                self.record_task_stopped(decoded.task_id, response_sent=sent)
                return "already_archived"

            # C17 sibling path 2: early stop for a task already confirmed to this agent (e.g. by
            # reassignment) must still answer team_services while keeping the early stop buffered.
            sent_early = await send_compensating_cancelled_result(
                agent,
                row=row,
                task_id=decoded.task_id,
                reason=reason,
                agent_id=self._agent_id,
                logger=self._logger,
            )
            self._buffer_early_stop(decoded)
            if sent_early:
                self._stopped_tasks[decoded.task_id] = (_utc(self._clock()), True)
                self._stopped_tasks.move_to_end(decoded.task_id)
            self._logger.info(
                "Buffered early task.stop arriving before task.request admission. "
                "event=protocol1_early_task_stop_buffered agent_id=%s task_id=%s stop_id=%s compensating_sent=%s",
                self._agent_id,
                decoded.task_id,
                decoded.stop_id,
                sent_early,
            )
            return "buffered_early_stop"

    async def handle_task_steer(
        self,
        decoded: DecodedTaskSteer,
        verified: VerifiedFrame,
        *,
        agent: Any,
        team_custody_repo: Optional[TeamCustodyRepository],
        team_id: str,
        blob_store: Optional[BlobStore],
    ) -> str:
        """Handle one verified protocol 1 ``task.steer`` on ``work.control.<agent>`` (C20(2))."""

        async with self._task_lock_for(decoded.task_id, agent=agent):
            task_info = await _run_tm_op(agent.task_manager, agent.task_manager.get_task_info, decoded.task_id)
            pending_from_holder = pending_takeover_from_holder(agent, decoded.task_id)
            try:
                await asyncio.to_thread(
                    verify_task_steer_sender_and_holder,
                    verified,
                    team_custody_repo=team_custody_repo,
                    team_id=team_id,
                    task_id=decoded.task_id,
                    receiver_agent_id=self._agent_id,
                    task_info=task_info,
                    pending_takeover_from_holder=pending_from_holder,
                    logger=self._logger,
                )
            except DeliveryRefused as refused:
                if (
                    refused.reason == "task_closed"
                    and decoded.action_type == "guidance"
                    and await _steer_was_already_taken(
                        agent, decoded.task_id, decoded.steer_id, task_info=task_info
                    )
                ):
                    return "duplicate_guidance"
                raise
            if task_info is None:
                task_info = await _run_tm_op(
                    agent.task_manager, agent.task_manager.get_task_info, decoded.task_id
                )
            if decoded.task_id in self._stopped_tasks or decoded.task_id in self._early_stops:
                if decoded.action_type == "guidance" and await _steer_was_already_taken(
                    agent, decoded.task_id, decoded.steer_id, task_info=task_info
                ):
                    return "duplicate_guidance"
                raise DeliveryRefused("task_closed", task_id=decoded.task_id)

            if task_info is None:
                if pending_from_holder is not None:
                    # C43: Keep protocol 1 task.steer durable in JetStream until pre-adoption takeover settles!
                    from protocol1_durable.durable_receiver import DeferDelivery

                    raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")
                archived = await _run_tm_op(
                    agent.task_manager,
                    agent.task_manager.get_task_from_db,
                    decoded.task_id,
                )
                if archived is not None:
                    if decoded.action_type == "guidance" and await _steer_was_already_taken(
                        agent, decoded.task_id, decoded.steer_id, archived=archived
                    ):
                        return "duplicate_guidance"
                    raise DeliveryRefused("task_closed", task_id=decoded.task_id)
                if decoded.guidance_source == PERSON_GUIDANCE_SOURCE and decoded.sender_is_team_services:
                    # CON-7: keep person_as_is task.steer durable in JetStream rather than buffering/ACKing
                    # early so refusal propagation (delivery.refused -> person.notify) and subtask-forwarding
                    # DeferDelivery stay on the durable control receiver path.
                    from protocol1_durable.durable_receiver import DeferDelivery

                    raise DeferDelivery(delay_seconds=0.5, reason="person_steer_task_not_admitted")
                self._buffer_early_steer(decoded)
                self._logger.info(
                    "Buffered early task.steer arriving before task.request admission. "
                    "event=protocol1_early_task_steer_buffered agent_id=%s task_id=%s steer_id=%s action=%s",
                    self._agent_id,
                    decoded.task_id,
                    decoded.steer_id,
                    decoded.action_type,
                )
                return "buffered_early_steer"

            is_terminal = await _run_tm_op(
                agent.task_manager,
                agent.task_manager.is_terminal_state,
                task_info.state,
            )
            if is_terminal:
                if decoded.action_type == "guidance" and await _steer_was_already_taken(
                    agent, decoded.task_id, decoded.steer_id, task_info=task_info
                ):
                    return "duplicate_guidance"
                raise DeliveryRefused("task_closed", task_id=decoded.task_id)

            return await apply_protocol1_task_steer(
                agent,
                task_info=task_info,
                decoded=decoded,
                blob_store=blob_store,
                logger=self._logger,
            )

    async def handle_access_decision(
        self,
        decoded: DecodedAccessDecision,
        verified: VerifiedFrame,
        *,
        agent: Any,
        team_id: str,
        team_custody_repo: Optional[TeamCustodyRepository] = None,
        taken_over_from_agent_id: Optional[str] = None,
    ) -> str:
        """Handle one verified protocol 1 ``access.decision`` on ``work.control.<agent>`` (A3, C01)."""

        async with self._task_lock_for(decoded.task_id, agent=agent):
            expected_agent_id = taken_over_from_agent_id or self._agent_id
            verify_access_decision_sender_and_audience(
                decoded,
                verified,
                expected_agent_id=expected_agent_id,
                team_id=team_id,
                logger=self._logger,
            )
            if decoded.state == "waiting":
                return "waiting_noop"

            manager = getattr(agent, "task_manager", None)
            task_info = (
                await _run_tm_op(manager, manager.get_task_info, decoded.task_id)
                if manager is not None and callable(getattr(manager, "get_task_info", None))
                else None
            )
            pending_from_holder = pending_takeover_from_holder(
                agent,
                decoded.task_id,
                include_adopted=True,
                task_info=task_info,
            )
            row = await asyncio.to_thread(
                verify_access_decision_custody,
                team_custody_repo,
                team_id=team_id,
                task_id=decoded.task_id,
                receiver_agent_id=self._agent_id,
                pending_takeover_from_holder=pending_from_holder,
                logger=self._logger,
            )
            if row is not None and row.is_terminal:
                await _clear_stale_access_blocker(agent, decoded.task_id)
                self._logger.info(
                    "Ignored access.decision because team custody already closed the task. "
                    "event=holder_access_decision_task_terminal team_id=%s task_id=%s request_id=%s agent_id=%s",
                    team_id,
                    decoded.task_id,
                    decoded.request_id,
                    self._agent_id,
                )
                return "task_terminal"
            if (
                row is not None
                and row.holder_agent_id is not None
                and row.holder_agent_id != self._agent_id
                and pending_from_holder is not None
                and row.holder_agent_id == pending_from_holder
            ):
                from protocol1_durable.durable_receiver import DeferDelivery

                self._logger.info(
                    "Deferring access.decision while custody takeover against previous holder is in flight. "
                    "event=holder_access_decision_deferred_pending_takeover team_id=%s task_id=%s "
                    "request_id=%s from_holder=%s agent_id=%s",
                    team_id,
                    decoded.task_id,
                    decoded.request_id,
                    pending_from_holder,
                    self._agent_id,
                )
                raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")

            handler = _resolve_access_decision_handler()
            return await handler(
                agent,
                decision=decoded,
                pending_takeover_from_holder=pending_from_holder,
            )

    async def handle_ledger_fact(
        self,
        agent: Any,
        *,
        decoded: DecodedLedgerFact,
        verified: VerifiedFrame,
        replay_admission: Any,
        taken_over_from_agent_id: Optional[str] = None,
        on_decision_ahead_root_closed: Optional[Callable[[str], Awaitable[bool]]] = None,
    ) -> Any:
        """Apply one verified ``ledger.fact`` to this agent's ``WorkLedger`` without waking the model (A2)."""

        from custom_agents.work_ledger_effects import build_ledger_effect_changes

        team_id = str(getattr(agent, "team_id", "") or "").strip()
        expected_agent = (
            str(taken_over_from_agent_id).strip()
            if taken_over_from_agent_id
            else self._agent_id
        )
        verify_ledger_fact_sender_and_audience(
            decoded,
            verified,
            expected_agent_id=expected_agent,
            team_id=team_id,
            logger=self._logger,
        )
        manager = getattr(agent, "task_manager", None)
        repo = getattr(manager, "runtime_state_store", None) or getattr(
            manager, "runtime_state_repository", None
        )
        if repo is None or not callable(
            getattr(repo, "commit_protocol1_replay_with_thread_changes", None)
        ):
            self._logger.error(
                "Cannot record ledger.fact because runtime_state_store lacks transactional replay commit. "
                "event=agent_ledger_fact_store_unavailable team_id=%s agent_id=%s fact_id=%s fact_type=%s",
                team_id,
                self._agent_id,
                decoded.fact_id,
                decoded.fact_type,
            )
            raise RuntimeError(
                f"Agent {self._agent_id!r} cannot persist ledger.fact {decoded.fact_id!r} without runtime_state_store"
            )
        # F1: Resolve delegated child task_id through its owning subtask label row so events and
        # waits inherit the lead's owning (task_id, root_task_id, person_ref) while keeping
        # decoded.body['task_id'] intact as child record_id for custody_confirmed label patches.
        from custom_agents.work_ledger import WorkLedger

        resolved_owner_tid: Optional[str] = decoded.task_id
        resolved_root_tid: Optional[str] = None
        resolved_person_ref: Optional[str] = None
        work_ledger: Optional[WorkLedger] = None
        if hasattr(repo, "get_work_ledger_task"):
            work_ledger = WorkLedger(
                repository=repo,
                team_id=team_id,
                owner_agent_id=self._agent_id,
                logger=self._logger,
            )
            if decoded.task_id:
                resolved_owner_tid = await asyncio.to_thread(
                    work_ledger.resolve_owner_task_id,
                    decoded.task_id,
                )
                if resolved_owner_tid:
                    owner_row = await asyncio.to_thread(work_ledger.get_task, resolved_owner_tid)
                    if owner_row is not None:
                        resolved_root_tid = owner_row.root_task_id
                        resolved_person_ref = owner_row.person_ref
        changes = build_ledger_effect_changes(
            "ledger.fact",
            decoded.body,
            event_id=f"ledger.fact:{decoded.fact_id}",
            task_id=resolved_owner_tid,
            root_task_id=resolved_root_tid,
            person_ref=resolved_person_ref,
        )
        thread_changes_for_fact: Any = None
        if decoded.fact_type == "intent_changed":
            # C06 + C41: Update ThreadRecordStore.intent_version alongside WorkLedgerIntentUpdate
            # in ONE atomic SQL transaction per root_task_id (zero Python full-table scans).
            from storage.thread_record_sql import ThreadIntentVersionUpdate, ThreadRecordChanges

            raw_fact = decoded.body.get("fact") if isinstance(decoded.body, Mapping) else None
            fact_map = raw_fact if isinstance(raw_fact, Mapping) else {}
            intent_root_tid = (
                str(fact_map.get("root_task_id") or resolved_root_tid or decoded.task_id or "").strip()
            )
            intent_ver = max(0, int(fact_map.get("version") or 0))
            if intent_root_tid:
                thread_changes_for_fact = ThreadRecordChanges(
                    intent_version_updates=(
                        ThreadIntentVersionUpdate(
                            root_task_id=intent_root_tid,
                            intent_version=intent_ver,
                        ),
                    )
                )
        commit_kwargs: dict[str, Any] = {
            "team_id": team_id,
            "owner_agent_id": self._agent_id,
            "replay_admission": replay_admission,
            "work_ledger_changes": changes,
        }
        if thread_changes_for_fact is not None:
            commit_kwargs["thread_changes"] = thread_changes_for_fact
        status = await asyncio.to_thread(
            repo.commit_protocol1_replay_with_thread_changes,
            **commit_kwargs,
        )
        self._logger.debug(
            "Recorded ledger.fact into WorkLedger without waking model. "
            "event=agent_ledger_fact_recorded team_id=%s agent_id=%s fact_id=%s "
            "fact_type=%s task_id=%s status=%s",
            team_id,
            self._agent_id,
            decoded.fact_id,
            decoded.fact_type,
            decoded.task_id or "-",
            getattr(status, "value", status),
        )
        from storage.protocol1_replay_ledger import ReplayStatus

        if status is ReplayStatus.NEW and decoded.fact_type == "decision_ahead_used":
            await self._maybe_complete_root_for_decision_ahead(
                agent,
                team_id=team_id,
                root_task_id=resolved_owner_tid or decoded.task_id,
                decision_id=str(decoded.fact.get("decision_id") or "").strip(),
                repo=repo,
                on_root_closed=on_decision_ahead_root_closed,
            )
        return status

    async def _maybe_complete_root_for_decision_ahead(
        self,
        agent: Any,
        *,
        team_id: str,
        root_task_id: Optional[str],
        decision_id: str,
        repo: Any,
        on_root_closed: Optional[Callable[[str], Awaitable[bool]]] = None,
    ) -> bool:
        """Silently complete a local root task in 0 turns when ``forward_result_to_person`` closed it (A3)."""

        if not root_task_id:
            return False
        root_closed = False
        custody_repo = get_team_custody_repository(agent)
        if custody_repo is not None and team_id:
            row = await asyncio.to_thread(custody_repo.get, team_id, root_task_id)
            if row is not None and row.state in {"completed", "partial"}:
                root_closed = True
        if not root_closed and decision_id and hasattr(repo, "list_work_ledger_labels"):
            from custom_agents.work_ledger import LABEL_KIND_SUBTASK, WorkLedger

            work_ledger = WorkLedger(
                repository=repo,
                team_id=team_id,
                owner_agent_id=self._agent_id,
                logger=self._logger,
            )
            labels = await asyncio.to_thread(work_ledger.list_labels, task_id=root_task_id)
            for lbl in labels:
                if lbl.label_kind != LABEL_KIND_SUBTASK:
                    continue
                raw_decisions = (lbl.metadata or {}).get("decisions_ahead")
                if not isinstance(raw_decisions, list):
                    continue
                for item in raw_decisions:
                    if (
                        isinstance(item, Mapping)
                        and str(item.get("decision_id") or "").strip() == decision_id
                        and str(item.get("kind") or "").strip() == "forward_result_to_person"
                    ):
                        root_closed = True
                        break
                if root_closed:
                    break
        if not root_closed:
            return False
        if on_root_closed is None:
            self._logger.warning(
                "Skipped silent root completion for decision_ahead_used because no run_complete_task "
                "callback was supplied (C24). event=agent_decision_ahead_missing_completion_callback "
                "agent_id=%s root_task_id=%s decision_id=%s",
                self._agent_id,
                root_task_id,
                decision_id or "-",
            )
            return False
        return await on_root_closed(root_task_id)

    async def handle_wait_ended(
        self,
        decoded: DecodedWaitEnded,
        verified: VerifiedFrame,
        *,
        agent: Any,
        team_id: str,
        taken_over_from_agent_id: Optional[str] = None,
    ) -> bool:
        """Verify and dispatch one ``wait.ended`` control frame to ``shared_work_runtime`` (A3, CP9)."""

        expected_agent = (
            str(taken_over_from_agent_id).strip()
            if taken_over_from_agent_id
            else self._agent_id
        )
        verify_wait_ended_sender_and_audience(
            decoded,
            verified,
            expected_agent_id=expected_agent,
            team_id=team_id,
            logger=self._logger,
        )
        from custom_agents.shared_work_runtime import handle_wait_ended as dispatch_wait_ended

        return await dispatch_wait_ended(
            agent,
            wait_id=decoded.wait_id,
            task_id=decoded.task_id,
            ended=decoded.ended,
            frame_expires_at=decoded.expires_at_frame,
            delivery_attempt=decoded.delivery_attempt,
            stored_at=decoded.stored_at,
        )


# -- outbound agent helpers ---------------------------------------------------------


def _require_work_bridge(agent: Any, kind: str) -> Any:
    bridge = getattr(agent, "_protocol1_work_bridge", None)
    if bridge is None:
        raise RuntimeError(
            f"Cannot send protocol 1 {kind} for agent {getattr(agent, 'id', '-')} "
            "without an attached protocol 1 work bridge."
        )
    return bridge


async def send_protocol1_task_stop(
    agent: Any,
    *,
    task_id: str,
    reason: str,
    holder_agent_id: Optional[str] = None,
    stop_id: Optional[str] = None,
    cascade_to_subtasks: bool = True,
) -> PublishAttemptResult:
    """Send a signed protocol 1 ``task.stop`` without an authority token (C20(1)).

    Handlers verify the signed sender (lead session, requester, or ``team_services``), so
    omitting the optional authority token prevents ``Protocol1DurableOutbox`` from cutting the
    entry's lifetime short at token expiry while NATS is unavailable.
    """

    bridge = _require_work_bridge(agent, "task.stop")
    resolved_stop_id = stop_id or deterministic_stop_id(task_id)
    result: PublishAttemptResult = await bridge.send_task_stop(
        task_id=task_id,
        stop_id=resolved_stop_id,
        reason=reason,
        cascade_to_subtasks=cascade_to_subtasks,
        holder_agent_id=holder_agent_id,
    )
    return result


async def send_protocol1_task_steer(
    agent: Any,
    *,
    holder_agent_id: str,
    task_id: str,
    steer_id: str,
    action_type: str,
    guidance_source: Optional[str] = None,
    guidance_text: Optional[str] = None,
    attachments: Sequence[UserTaskAttachment | Mapping[str, Any]] = (),
    replied_message: Optional[RepliedMessage | Mapping[str, Any]] = None,
    knowledge_view: Optional[KnowledgeView | Mapping[str, Any]] = None,
    person_steering_id: Optional[str] = None,
) -> PublishAttemptResult:
    """Send a signed protocol 1 ``task.steer`` without an authority token (C20(1))."""

    bridge = _require_work_bridge(agent, "task.steer")
    result: PublishAttemptResult = await bridge.send_task_steer(
        holder_agent_id=holder_agent_id,
        task_id=task_id,
        steer_id=steer_id,
        action_type=action_type,
        guidance_source=guidance_source,
        guidance_text=guidance_text,
        attachments=attachments,
        replied_message=replied_message,
        knowledge_view=knowledge_view,
        person_steering_id=person_steering_id,
    )
    return result


__all__ = [
    "AccessDecisionExecutor",
    "DEFAULT_MAX_EARLY_CONTROL_ENTRIES",
    "DEFAULT_MAX_EARLY_STEERS_PER_TASK",
    "DEFAULT_MAX_STOPPED_TASK_ENTRIES",
    "DecodedAccessDecision",
    "DecodedLedgerFact",
    "DecodedTaskSteer",
    "DecodedTaskStop",
    "DecodedWaitEnded",
    "EarlyStopEntry",
    "PHASE4_CHANGE_DECISION_STATES",
    "Protocol1ControlCoordinator",
    "STEERING_HOLD_APPLIED_EVENT",
    "STEERING_RELEASE_APPLIED_EVENT",
    "VALID_ACCESS_DECISION_STATES",
    "VALID_GUIDANCE_SOURCES",
    "VALID_STEER_ACTIONS",
    "apply_protocol1_task_steer",
    "build_task_steer_body",
    "build_task_stop_body",
    "decode_access_decision",
    "decode_ledger_fact",
    "decode_task_steer",
    "decode_task_stop",
    "decode_wait_ended",
    "deterministic_steer_id",
    "deterministic_stop_id",
    "get_team_custody_repository",
    "normalize_control_id",
    "register_access_decision_handler",
    "send_compensating_cancelled_result",
    "send_protocol1_task_steer",
    "send_protocol1_task_stop",
    "verify_access_decision_custody",
    "verify_access_decision_sender_and_audience",
    "verify_ledger_fact_sender_and_audience",
    "verify_wait_ended_sender_and_audience",
    "verify_and_keep_protocol1_steer_attachments",
    "verify_task_steer_sender_and_holder",
    "verify_task_stop_sender",
]

"""Agent-side protocol 1 durable work bridge (inbox/control pull, gone-lead drain, task.result outbox).

This module implements the agent side of protocol 1 durable work for step 6a:

- **Control before inbox (decision 54):** Every agent binds two pull consumers owned by
  ``InstallationAuthority`` in its partition stream ``UA1_PART_<team>~<partition>``:
  ``control~<agent>`` (always ready, ``ready=None``, started first) and ``agent~<agent>``
  (gated by the agent's local admission readiness, ``FetchPolicy.CONTINUOUS``).
- **Gone-lead consumer drain (decision 92):** When a replacement lead recovers work from a
  gone lead on the same host, it drains ``control~<old_lead>`` then ``agent~<old_lead>``
  until empty, accepting ``old_lead`` as an owned taken-over audience while signing any
  outbound ``delivery.refused`` with the live replacement lead's own session. Under
  operator-mode NATS (``credentials_issued=True``), gone-lead drains are gated by live
  ``host.credential_partitions`` and ``HostPartitionTracker`` ownership (``granted`` drains
  immediately, ``pending`` waits without calling JetStream until granted or lost, and
  ``unowned`` skips JetStream, logs once at WARNING, defers in memory for the current
  process lifetime so ``prune_departed_agent_rows()`` does not deadlock, and resumes if this
  process later acquires the partition). Handover and shrinking renewals stop and unsubscribe
  active gone-lead drains via ``stop_gone_agent_drains_for_partitions`` before NATS key rotation.
- **Transactional admission (C03):** Decoded ``task.request`` frames carry only opaque
  ``delivery_ref``, ``delivery_mode``, ``parallel_thread``, ``conversation_id``,
  ``follows_task_id``, ``time_zone``, ``reply_to``, and the verified ``AuthorityTokenRecord``
  (zero chat fields). Admission handlers commit domain state and the ``ReplayAdmission``
  in one transaction on ``RuntimeStateRepository``.
- **Outbound ``task.result``:** Signed once with the agent's protocol 1 session via
  ``Protocol1DurableOutbox`` (copy-first to ``work.team`` before primary ``work.edge.<edge>``),
  carrying ``delivery_ref``, ``conversation_id``, and ``outcome.custody_token = max(1, custody_version)``.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import logging
import re
import threading
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Awaitable, Callable, Collection, Coroutine, Mapping, Optional, Sequence, TypeVar, cast, get_args

from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.credentials_v1 import (
    CREDENTIAL_DELETION_FLOWS,
    DELEGATE_CREDENTIAL_REQUEST_REFUSAL,
    SecureCredentialCollectionRequest,
    SecureCredentialCollectionResult,
    SecureCredentialFieldSpec,
    SignupAutomationRequest,
    TOOL_SETUP_ACCOUNT_LINK,
    TOOL_SETUP_EXTERNAL_STEP,
    TOOL_SETUP_OWNER_PERSON,
    TOOL_SETUP_OWNER_TEAM,
    TOOL_SETUP_SIGN_IN,
    TOOL_SETUP_SOURCE_TASK,
    TOOL_SETUP_TEAM_SIGN_IN_APP,
    TOOL_SETUP_UNAVAILABLE,
    ToolSetupRequestV1,
    ToolSetupResultV1,
)
from custom_messages.contracts.delegated_work_v1 import TaskFailureCategory
from custom_messages.contracts.delivery_v1 import UserNotification, UserNotificationAttachment
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.knowledge_view_v1 import (
    KnowledgeView,
    decode_knowledge_view,
)
from custom_messages.contracts.redispatch_v1 import TaskRedispatchNoticeV1
from custom_messages.contracts.replied_message_v1 import (
    RepliedMessage,
    decode_replied_message,
)
from custom_messages.contracts.routing_v1 import (
    DELIVERY_MODE_INTERACTIVE,
    GatewayContext,
    MessageHeader,
    MessageMeta,
    normalize_intent_text,
)
from custom_messages.contracts.runtime_v1 import MEM_REVIEW_AGENT_TYPE
from custom_messages.system_schedules import MEMORY_REVIEW_DELIVERY_MODE
from custom_messages.contracts.task_v1 import AfterActionReport, Task, TaskAnswer, TaskQuery
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    RecoverablePauseTrigger,
    RequesterType,
    RoutingType,
    TaskQueryDecision,
    TaskQueryReason,
)
from pydantic import MISSING

from custom_messages.wire.authority_bindings import AuthorityTokenRecord
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver, VerifiedFrame, body_model, idempotency_key, wire_dump, wire_optional
from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT
from custom_messages.wire.models import (
    AccessDecisionBody,
    AnswerFile,
    CredentialFieldKind,
    CredentialFormRequestBodyAdapter,
    CredentialFormResultBody,
    CredentialVisibleKind,
    DeliveryRefusedBody,
    PersonNotifyBodyReasonCode,
    TaskAnswerBody,
    TaskQuestionBody,
    TaskRequestBody,
    TaskResultBody,
    ToolSetupResultBody,
)
from custom_messages.wire.partitions import agent_partition
from custom_messages.wire.queues import QueueConsumer, agent_consumers, pool_consumer
from custom_messages.wire.values import parse_timestamp
from custom_agents.prompt_context_sanitization import render_question_closed_summary
from custom_agents.protocol1_control_work import (
    DecodedAccessDecision,
    DecodedLedgerFact,
    DecodedTaskSteer,
    DecodedTaskStop,
    DecodedWaitEnded,
    Protocol1ControlCoordinator,
    apply_protocol1_task_steer,
    build_task_steer_body,
    build_task_stop_body,
    decode_access_decision,
    decode_ledger_fact,
    decode_task_steer,
    decode_task_stop,
    decode_wait_ended,
    send_compensating_cancelled_result,
    verify_access_decision_sender_and_audience,
)
from custom_agents.protocol1_custody_runtime import (
    PerTaskLockRegistry,
    Protocol1CustodyCoordinator,
)
from custom_agents.protocol1_delegation import (
    LONG_TEXT_MAX,
    DecodedAgentTaskQuestion,
    DecodedCustodyConfirmed,
    DecodedCustodyMoved,
    DecodedDelegatedTaskResult,
    DecodedQuestionClosed,
    DecodedTaskAccount,
    DecodedTaskClaimed,
    DecodedTaskHandback,
    DecodedTaskProgress,
    DecodedTaskReport,
    build_delegated_task_request_body,
    build_escalation_task_question_body,
    build_lessons_report_body,
    encode_wire_assumptions,
    build_question_closed_body,
    build_setup_task_question_body,
    build_task_account_body,
    build_task_answer_body,
    build_task_claimed_body,
    build_task_handback_body,
    build_task_progress_body,
    build_worker_result_report_body,
    decode_agent_task_question,
    decode_custody_confirmed,
    decode_custody_moved,
    decode_delegated_task_result,
    decode_question_closed,
    decode_reassignment_notice,
    decode_task_account,
    decode_task_claimed,
    decode_task_handback,
    decode_task_progress,
    decode_task_report,
    verify_task_request_target,
)
from custom_transport.base import FetchPolicy
from custom_transport.protocol1.blobs import (
    BlobCorrupted,
    BlobDeleted,
    BlobNotFound,
    BlobOwner,
    BlobTooLarge,
)
from custom_transport.protocol1.contract_files import transport as contract_transport
from custom_transport.protocol1.dead_letters import DeadLetterSetter
from protocol1_durable.durable_outbox import (
    ExpiredCallback,
    IdempotentOutboxEntry,
    OUTBOX_BACKOFF_SECONDS,
    Protocol1DurableOutbox,
    PublishAttemptResult,
    REASON_PENDING_SIGN_UNRECOVERABLE,
    jetstream_for_host,
)
from custom_transport.nats_pull import delivery_count
from protocol1_durable.durable_receiver import (
    DeferDelivery,
    DeliveryRefused,
    DurableConsumerSpec,
    DurableDelivery,
    Protocol1DurableReceiver,
)
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.knowledge_blobs import BlobStore
from custom_transport.protocol1.live import utc_now
from custom_transport.protocol1.work_blobs import (
    blob_owner_from_authority,
    decode_long_text_blob,
    decode_protocol1_attachments,
    decode_root_request_blob,
    encode_long_text_blob,
    encode_protocol1_attachment,
    encode_protocol1_notify_attachment,
    encode_root_request_text,
    store_root_request_blob,
    encode_template_variant_blob,
    needs_answer_text_blob,
    normalize_blob_name,
    validate_protocol1_media_type,
)
from id_generation import new_id
from storage.protocol1_durable_repository import DurableOutboxEntry, Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import (
    Protocol1ReplayLedger,
    ReplayAdmission,
    ReplayStatus,
)
from storage.team_custody_repository import TeamCustodyRepository

_LOGGER = logging.getLogger(__name__)

# Contract text bounds (contracts/messages/v1/schemas/common.schema.json).
_SHORT_TEXT_MAX = 500
_NOTE_TEXT_MAX = 2000
_LONG_TEXT_MAX = LONG_TEXT_MAX
# Quiescence grace window for taken-over gone-lead consumer drains so late gateway outbox
# retries addressed to the replaced lead still arrive and drain cleanly (F16 / CON-6).
DEFAULT_GONE_DRAIN_QUIESCENCE_SECONDS = 65.0

# Partition ownership classification for gone-agent consumer drains under operator-mode NATS.
GONE_DRAIN_PARTITION_GRANTED = "granted"
GONE_DRAIN_PARTITION_PENDING = "pending"
GONE_DRAIN_PARTITION_UNOWNED = "unowned"
_GONE_DRAIN_STOP_RECLASSIFY = "reclassify"
_GONE_DRAIN_STOP_DEFERRED = "deferred"


@dataclass
class _GoneDrainHandle:
    """Host-loop state for one active or pending gone-agent consumer drain task."""

    old_agent_id: str
    partition: int
    drain_stop: asyncio.Event
    task: asyncio.Task[None]
    in_drain: bool = False
    in_backoff: bool = False
    stop_reason: Optional[str] = None


def classify_gone_drain_partition(
    host: Any,
    partition: int,
    *,
    tracker: Any = None,
) -> str:
    """Classify whether this host may pull a gone-agent consumer on ``partition`` (host loop only).

    When host credentials are not issued (shared NATS login / non-enforced mode), returns
    ``GONE_DRAIN_PARTITION_GRANTED`` so immediate drain behavior stays unchanged. Under issued
    operator-mode credentials, reads ``host.credential_partitions`` live alongside optional
    ``HostPartitionTracker`` snapshots:
    - ``granted``: ``partition`` is in ``host.credential_partitions`` and is not released,
      rejected, or unowned after tracker catch-up.
    - ``pending``: the tracker is not yet ready, or ``partition`` is in
      ``owned_by_host - rejected_partitions - released_by_host`` awaiting credential renewal.
    - ``unowned``: ``partition`` is released, rejected, owned by another host, or unowned after
      tracker catch-up (or absent from ``host.credential_partitions`` when no tracker is present).
    """

    if not getattr(host, "credentials_issued", False):
        return GONE_DRAIN_PARTITION_GRANTED
    credential_partitions = frozenset(getattr(host, "credential_partitions", frozenset()) or ())
    if tracker is None:
        return GONE_DRAIN_PARTITION_GRANTED if partition in credential_partitions else GONE_DRAIN_PARTITION_UNOWNED
    released = frozenset(getattr(tracker, "released_by_host", ()) or ())
    rejected = frozenset(getattr(tracker, "rejected_partitions", ()) or ())
    owned = frozenset(getattr(tracker, "owned_by_host", ()) or ())
    ready_ev = getattr(tracker, "ready", None)
    tracker_ready = bool(ready_ev.is_set()) if ready_ev is not None else True
    if partition in released or partition in rejected:
        return GONE_DRAIN_PARTITION_UNOWNED
    if partition in credential_partitions:
        if tracker_ready and partition not in owned:
            return GONE_DRAIN_PARTITION_UNOWNED
        return GONE_DRAIN_PARTITION_GRANTED
    if not tracker_ready or partition in owned:
        return GONE_DRAIN_PARTITION_PENDING
    return GONE_DRAIN_PARTITION_UNOWNED

_EDGE_ROUTE_PREFIX = "edge:"
_VALID_CANCEL_REASONS = frozenset(
    {"stopped", "parent_ended", "request_closed", "conflict_not_decided", "custody_moved"}
)
_VALID_PAUSE_TRIGGERS = frozenset(
    {
        "tool_call_budget_exceeded",
        "context_budget_exceeded",
        "delegated_subtask_timeout",
        "specialist_runtime_budget_pause",
        "provider_overloaded",
    }
)
_SIMPLE_FAILURE_CATEGORIES = frozenset(
    {"admission_refused", "budget_exhausted", "deadline_reached", "not_allowed", "error"}
)
# Derived directly from the generated contract model so reason codes never drift (C35).
PROTOCOL1_NOTIFY_REASON_CODES: frozenset[str] = frozenset(
    str(code) for code in get_args(PersonNotifyBodyReasonCode.model_fields["code"].annotation)
)
PROTOCOL1_CREDENTIAL_FIELD_KINDS: frozenset[str] = frozenset(
    str(kind) for kind in get_args(CredentialFieldKind)
)
PROTOCOL1_CREDENTIAL_VISIBLE_KINDS: frozenset[str] = frozenset(
    str(kind) for kind in get_args(CredentialVisibleKind)
)
PROTOCOL1_CREDENTIAL_VALUE_SOURCES: frozenset[str] = frozenset(
    {
        "user_input",
        "agent_supplied_metadata",
        "user_or_agent_supplied_metadata",
        "store_generated_secret",
    }
)
_STEP_ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
_GEN_POLICY_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_CREDENTIAL_VALUE_MAX = 1000


class UnknownPersonRefError(RuntimeError):
    """A verified authority token's ``person_ref`` did not match any active team person."""


class TaskRequestBindingError(ValueError):
    """Raised when a protocol 1 ``task.request`` violates top-level identity or sender-origin invariants."""


@dataclass(frozen=True)
class DecodedProtocol1TaskRequest:
    """Decoded agent-side representation of a verified protocol 1 ``task.request`` frame."""

    envelope: MessageEnvelope
    task_id: str
    root_task_id: str
    origin: str
    reply_target: str
    reply_id: str
    delivery_ref: Optional[str]
    delivery_mode: str
    conversation_id: Optional[str]
    parallel_thread: bool
    person_ref: Optional[str]
    canonical_user_id: Optional[str]
    taken_over_from_agent_id: Optional[str] = None
    stored_at: Optional[datetime] = None
    parent_task_id: Optional[str] = None
    objective_id: Optional[str] = None
    from_pool: bool = False
    reassignment_notice: Optional[TaskRedispatchNoticeV1] = None
    thread_record: Optional[Any] = None
    intent_version: Optional[int] = None
    intent_text: Optional[str] = None
    deadline_at: Optional[str] = None
    deadline_rule: Optional[str] = None
    expected_offline_until: Optional[str] = None

    @property
    def reply_edge(self) -> Optional[str]:
        return self.reply_id if self.reply_target == "edge" else None


@dataclass(frozen=True)
class DecodedProtocol1TaskAnswer:
    """Decoded agent-side representation of a verified protocol 1 ``task.answer`` frame."""

    envelope: MessageEnvelope
    question_id: str
    task_id: str
    text: str
    selected_choice_ids: tuple[str, ...]
    decision: Optional[str]
    text_file: Optional[dict[str, Any]]
    attachments: tuple[dict[str, Any], ...]
    person_ref: Optional[str]
    canonical_user_id: Optional[str]
    taken_over_from_agent_id: Optional[str] = None
    stored_at: Optional[datetime] = None


@dataclass(frozen=True)
class DecodedProtocol1CredentialFormResult:
    """Decoded agent-side representation of a verified protocol 1 ``credential.form.result`` frame."""

    envelope: MessageEnvelope
    form_id: str
    task_id: str
    status: str
    flow: str
    taken_over_from_agent_id: Optional[str] = None
    stored_at: Optional[datetime] = None


@dataclass(frozen=True)
class DecodedProtocol1ToolSetupResult:
    """Decoded agent-side representation of a verified protocol 1 ``tool.setup.result`` frame."""

    envelope: MessageEnvelope
    setup_request_id: str
    task_id: str
    tool_id: str
    status: str
    kind: str
    taken_over_from_agent_id: Optional[str] = None
    stored_at: Optional[datetime] = None


def _requester_type_for_work(origin: str, delivery_mode: str) -> RequesterType:
    """Derive ``RequesterType`` from protocol 1 ``work.origin`` and ``work.delivery_mode`` (C29).

    Only an interactive ``person_request`` maps to ``USER_REQUESTER``. Scheduled runs,
    system work, and any non-interactive ``delivery_mode`` (``cron``, ``deferred``,
    ``heartbeat``, ``memory_review``, ``internal_improvement``, ``knowledge_curation``)
    map to ``TIMER_REQUESTER`` so timer/heartbeat suppression paths stay intact.
    """

    normalized_origin = str(origin or "").strip().lower()
    normalized_mode = str(delivery_mode or DELIVERY_MODE_INTERACTIVE).strip().lower()
    if normalized_origin in {"schedule_run", "system_work"}:
        return RequesterType.TIMER_REQUESTER
    if normalized_origin == "person_request":
        if normalized_mode != DELIVERY_MODE_INTERACTIVE:
            return RequesterType.TIMER_REQUESTER
        return RequesterType.USER_REQUESTER
    return RequesterType.AGENT_REQUESTER


def _is_response_requested_for_work(
    origin: str,
    delivery_mode: str,
    *,
    parent_task_id: Optional[str],
) -> bool:
    """Return False for top-level fire-and-forget memory review tasks; True for ordinary requests."""
    if parent_task_id is None and str(delivery_mode or "").strip().lower() == MEMORY_REVIEW_DELIVERY_MODE:
        return False
    return True


def _optional_str(mapping: Mapping[str, Any], key: str) -> Optional[str]:
    raw = mapping.get(key)
    return str(raw) if isinstance(raw, str) and raw else None


def _parse_work_reply_to(work: Mapping[str, Any]) -> tuple[str, str]:
    reply_to = work.get("reply_to")
    if not isinstance(reply_to, Mapping):
        raise ValueError("task.request work context must include reply_to")
    reply_target = str(reply_to.get("target") or "")
    reply_id = str(reply_to.get("id") or "")
    if not reply_target or not reply_id:
        raise ValueError("task.request work.reply_to requires target and id")
    return reply_target, reply_id


def _resolve_task_authority(
    verified: VerifiedFrame,
    *,
    task_id: str,
    person_resolver: Optional[Callable[[str], Optional[str]]],
) -> tuple[Optional[AuthorityTokenRecord], Optional[str], Optional[str]]:
    raw_authority = verified.raw.get("authority")
    task_context = (
        AuthorityTokenRecord.model_validate(raw_authority)
        if isinstance(raw_authority, Mapping)
        else None
    )
    if verified.authority is None or not verified.authority.token.person:
        return task_context, None, None
    person_ref = str(verified.authority.token.person)
    if person_resolver is None:
        return task_context, person_ref, None
    canonical_user_id = person_resolver(person_ref)
    if not canonical_user_id:
        raise UnknownPersonRefError(f"Unknown person_ref {person_ref!r} on task {task_id!r}")
    return task_context, person_ref, canonical_user_id


def _resolve_request_knowledge_view(
    *,
    origin: str,
    body_knowledge_view: Any,
    knowledge_view_override: Optional[Mapping[str, Any]],
) -> Optional[KnowledgeView]:
    """Decode ``knowledge_view`` strictly for ``person_request`` work; refuse on other origins (A4, CG-4)."""

    raw_model = wire_optional(body_knowledge_view)
    if origin != "person_request":
        if raw_model is not None:
            raise TaskRequestBindingError(
                "knowledge_view on task.request is allowed only when work.origin is person_request"
            )
        return None
    raw_view: Any = knowledge_view_override if knowledge_view_override is not None else raw_model
    return decode_knowledge_view(raw_view) if raw_view is not None else None


def _resolve_answer_knowledge_view(
    *,
    body_knowledge_view: Any,
    sender_is_gateway: bool,
) -> Optional[KnowledgeView]:
    """Decode ``knowledge_view`` on ``task.answer`` strictly for gateway senders (A4, C36)."""

    raw_model = wire_optional(body_knowledge_view)
    if raw_model is None:
        return None
    if not sender_is_gateway:
        raise ValueError("knowledge_view on task.answer is allowed only from a gateway host")
    return decode_knowledge_view(raw_model)


def decode_task_request_envelope(
    verified: VerifiedFrame,
    *,
    receiver_agent_id: str,
    person_resolver: Optional[Callable[[str], Optional[str]]] = None,
    taken_over_from_agent_id: Optional[str] = None,
    instructions_override: Optional[str] = None,
    replied_message_override: Optional[Mapping[str, Any]] = None,
    knowledge_view_override: Optional[Mapping[str, Any]] = None,
    root_request_context_text: Optional[str] = None,
    root_request_blob_ref: Optional[Mapping[str, Any]] = None,
    stored_at: Optional[datetime] = None,
    from_pool: bool = False,
) -> DecodedProtocol1TaskRequest:
    """Translate a verified protocol 1 ``task.request`` into an agent-internal ``MessageEnvelope``.

    Zero chat fields (``session_key``, ``channel_name``, ``user_id``, ``chat_id``,
    ``thread_id``, ``original_message_id``) are populated on ``GatewayContext``.
    ``canonical_user_id`` is derived strictly from the verified authority token's
    ``person`` reference via ``person_resolver``.

    CG-4 invariant: ``instructions_override`` replaces ``body["instructions"]`` ONLY when
    ``work.origin == "person_request"``; for delegations and scheduled/system work,
    ``body["instructions"]`` is preserved intact and any ``work.root_request`` blob is
    surfaced strictly as read-only fenced context (``root_request_context_text``).
    """

    if not isinstance(verified.body, TaskRequestBody):
        raise ValueError("task.request frame body must be a TaskRequestBody")
    body = verified.body
    work = body.work

    task_id = body.task_id
    origin = str(work.origin or "person_request")
    if origin == "person_request" and instructions_override is not None:
        instructions = instructions_override
    else:
        instructions = body.instructions
    effective_root_context = (
        root_request_context_text
        if origin != "person_request"
        else None
    )
    if effective_root_context is None and origin != "person_request" and instructions_override is not None:
        # Defensive CG-4 guard: if a caller passed decoded root_request text via instructions_override
        # on a non-person_request frame, keep it as read-only context rather than overwriting instructions.
        effective_root_context = instructions_override
    raw_work_root_blob = wire_optional(work.root_request)
    effective_root_blob_ref = (
        dict(root_request_blob_ref)
        if isinstance(root_request_blob_ref, Mapping)
        else (wire_dump(raw_work_root_blob) if raw_work_root_blob is not None else None)
    )
    root_task_id = str(work.root_task_id or task_id)
    raw_parent = wire_optional(work.parent_task_id)
    parent_task_id = str(raw_parent) if isinstance(raw_parent, str) and raw_parent else None
    if parent_task_id is None and task_id != root_task_id:
        raise TaskRequestBindingError(
            f"Top-level task.request task_id {task_id!r} must match work.root_task_id {root_task_id!r}"
        )
    raw_obj = wire_optional(work.objective_id)
    objective_id = str(raw_obj) if isinstance(raw_obj, str) and raw_obj else None
    reply_target = str(work.reply_to.target or "")
    reply_id = str(work.reply_to.id or "")
    if not reply_target or not reply_id:
        raise ValueError("task.request work.reply_to requires target and id")
    raw_dref = wire_optional(work.delivery_ref)
    delivery_ref = str(raw_dref) if isinstance(raw_dref, str) and raw_dref else None
    if origin == "person_request":
        sender_roles = (
            frozenset(verified.certificate.roles) if verified.certificate is not None else frozenset()
        )
        if "gateway" not in sender_roles:
            raise TaskRequestBindingError(
                "person_request task.request requires a gateway-certified sender"
            )
        if reply_target != "edge" or not delivery_ref:
            raise ValueError("person_request task.request requires reply_to.target=='edge' and delivery_ref")
        if not from_pool:
            auth_cert = getattr(verified.authority, "certificate", None) if verified.authority is not None else None
            auth_roles = frozenset(getattr(auth_cert, "roles", ()) or ()) if auth_cert is not None else frozenset()
            auth_bound_type = (
                getattr(getattr(verified.authority.token, "bound_to", None), "type", None)
                if verified.authority is not None
                else None
            )
            if "gateway" not in auth_roles or auth_bound_type != "root_task":
                raise TaskRequestBindingError(
                    "person_request task.request requires a gateway-signed root_task authority token"
                )

    delivery_mode = str(wire_optional(work.delivery_mode) or DELIVERY_MODE_INTERACTIVE)
    raw_conv = wire_optional(work.conversation_id)
    conversation_id = str(raw_conv) if isinstance(raw_conv, str) and raw_conv else None
    raw_follows = wire_optional(work.follows_task_id)
    follows_task_id = str(raw_follows) if isinstance(raw_follows, str) and raw_follows else None
    raw_tz = wire_optional(work.time_zone)
    time_zone = str(raw_tz) if isinstance(raw_tz, str) and raw_tz else None
    parallel_thread = bool(wire_optional(work.parallel_thread, False))
    task_context, person_ref, canonical_user_id = _resolve_task_authority(
        verified,
        task_id=task_id,
        person_resolver=person_resolver,
    )
    raw_atts = wire_optional(body.attachments)
    decoded_attachments = decode_protocol1_attachments([wire_dump(item) for item in raw_atts] if raw_atts is not None else None)
    raw_replied_model = wire_optional(body.replied_message)
    raw_replied = (
        replied_message_override
        if replied_message_override is not None
        else (wire_dump(raw_replied_model) if raw_replied_model is not None else None)
    )
    raw_reassignment = wire_optional(body.reassignment)
    reassignment_notice = (
        decode_reassignment_notice(wire_dump(raw_reassignment))
        if raw_reassignment is not None
        else None
    )
    raw_intent = wire_optional(work.intent)
    decoded_intent_version: Optional[int] = None
    decoded_intent_text: Optional[str] = None
    if raw_intent is not None:
        raw_i_text = str(raw_intent.text or "").strip()
        if raw_i_text:
            decoded_intent_text = normalize_intent_text(raw_i_text, max_chars=_NOTE_TEXT_MAX)
            raw_i_ver = raw_intent.version
            decoded_intent_version = (
                max(0, int(raw_i_ver))
                if isinstance(raw_i_ver, int) and not isinstance(raw_i_ver, bool)
                else 0
            )

    raw_deadline = wire_optional(work.deadline)
    decoded_deadline_at: Optional[str] = None
    decoded_deadline_rule: Optional[str] = None
    if raw_deadline is not None:
        decoded_deadline_at = str(raw_deadline.at) if raw_deadline.at else None
        decoded_deadline_rule = str(raw_deadline.rule) if raw_deadline.rule else None
    raw_offline = wire_optional(work.expected_offline_until)
    decoded_expected_offline_until = str(raw_offline) if isinstance(raw_offline, str) and raw_offline else None

    decoded_knowledge_view = _resolve_request_knowledge_view(
        origin=origin,
        body_knowledge_view=body.knowledge_view,
        knowledge_view_override=knowledge_view_override,
    )
    task = Task(
        task_id=task_id,
        parent_task_id=parent_task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement=instructions,
        replied_message=decode_replied_message(raw_replied),
        knowledge_view=decoded_knowledge_view,
        attachments=decoded_attachments,
    )
    raw_schedule_id = getattr(task_context, "schedule_id", None) if task_context is not None else None
    scheduled_job_id = (
        str(raw_schedule_id).strip()
        if isinstance(raw_schedule_id, str) and raw_schedule_id.strip()
        else None
    )
    gateway_context = GatewayContext(
        delivery_ref=delivery_ref,
        delivery_mode=delivery_mode,
        parallel_thread=parallel_thread,
        task_context=task_context,
        canonical_user_id=canonical_user_id,
        scheduled_job_id=scheduled_job_id,
    )
    from custom_agents.protocol1_routing import is_top_level_scheduled_or_system_work

    sender_is_gateway, issuer_agent = _verified_sender_gateway_info(verified)
    sender_id = issuer_agent if issuer_agent is not None else verified.frame.issuer.runtime
    if is_top_level_scheduled_or_system_work(origin, parent_task_id):
        verified_issuer_kind = "scheduler"
    elif sender_is_gateway:
        verified_issuer_kind = "gateway"
    elif issuer_agent is not None:
        verified_issuer_kind = "agent"
    else:
        verified_issuer_kind = None
    response_routing = f"{_EDGE_ROUTE_PREFIX}{reply_id}" if reply_target == "edge" else reply_id
    envelope = MessageEnvelope(
        msg_content=task,
        msg_header=MessageHeader(
            message_id=verified.frame.message_id,
            idempotency_key=verified.frame.idempotency_key,
            from_agent_id=sender_id,
            to_routing_path=receiver_agent_id,
            response_routing_key=response_routing,
            agent_signature="",
            stored_at=stored_at,
            verified_issuer_kind=verified_issuer_kind,
        ),
        msg_meta=MessageMeta(
            from_agent_name=sender_id,
            conversation_id=conversation_id,
            objective_id=objective_id,
            followup_to_task_id=follows_task_id,
            request_timezone=time_zone,
            requester_type=_requester_type_for_work(origin, delivery_mode),
            is_response_requested=_is_response_requested_for_work(
                origin, delivery_mode, parent_task_id=parent_task_id
            ),
            gateway_context=gateway_context,
            redispatch_notice=reassignment_notice,
            root_request_blob_ref=effective_root_blob_ref,
            root_request_context_text=effective_root_context,
        ),
    )
    return DecodedProtocol1TaskRequest(
        envelope=envelope,
        task_id=task_id,
        root_task_id=root_task_id,
        origin=origin,
        reply_target=reply_target,
        reply_id=reply_id,
        delivery_ref=delivery_ref,
        delivery_mode=delivery_mode,
        conversation_id=conversation_id,
        parallel_thread=parallel_thread,
        person_ref=person_ref,
        canonical_user_id=canonical_user_id,
        taken_over_from_agent_id=taken_over_from_agent_id,
        stored_at=stored_at,
        parent_task_id=parent_task_id,
        objective_id=objective_id,
        from_pool=from_pool,
        reassignment_notice=reassignment_notice,
        intent_version=decoded_intent_version,
        intent_text=decoded_intent_text,
        deadline_at=decoded_deadline_at,
        deadline_rule=decoded_deadline_rule,
        expected_offline_until=decoded_expected_offline_until,
    )


def _latest_progress_state(task: Task) -> ProgressState:
    if task.task_state:
        last_state = task.task_state[-1][0]
        if isinstance(last_state, ProgressState):
            return last_state
        try:
            return ProgressState(str(last_state))
        except ValueError:
            pass
    if task.errors:
        return ProgressState.FAILED
    return ProgressState.COMPLETED


def _answer_text_from_task(task: Task) -> str:
    if task.answer is None:
        return ""
    if isinstance(task.answer, str):
        return task.answer
    return str(getattr(task.answer, "answer", "") or "")


def _build_answer_object(
    *,
    text: str,
    answer_text_blob: Optional[Mapping[str, Any]] = None,
    fallback_text: str = "Completed.",
    forwarded_from_task_id: Optional[str] = None,
    note: Optional[str] = None,
) -> dict[str, Any]:
    if answer_text_blob is not None:
        answer: dict[str, Any] = {"form": "file", "text_file": dict(answer_text_blob)}
    else:
        resolved = text.strip() if text else ""
        if not resolved:
            resolved = fallback_text
        if len(resolved) > _LONG_TEXT_MAX:
            raise ValueError(
                f"Inline task.result answer text ({len(resolved)} chars) exceeds {_LONG_TEXT_MAX}; "
                "store oversized answers in UA1_BLOBS and pass answer_text_blob."
            )
        answer = {"form": "text", "text": resolved}
    if forwarded_from_task_id and str(forwarded_from_task_id).strip():
        answer["forwarded_from_task_id"] = str(forwarded_from_task_id).strip()
    if note and str(note).strip():
        answer["note"] = str(note).strip()[:_NOTE_TEXT_MAX]
    return answer


def _completed_outcome(
    text: str,
    custody_token: int,
    answer_text_blob: Optional[Mapping[str, Any]],
    artifacts: Sequence[Mapping[str, Any]],
    *,
    forwarded_from_task_id: Optional[str] = None,
    note: Optional[str] = None,
) -> dict[str, Any]:
    outcome: dict[str, Any] = {
        "state": "completed",
        "custody_token": custody_token,
        "answer": _build_answer_object(
            text=text,
            answer_text_blob=answer_text_blob,
            forwarded_from_task_id=forwarded_from_task_id,
            note=note,
        ),
    }
    if artifacts:
        outcome["artifacts"] = [dict(item) for item in artifacts]
    return outcome


def _partial_outcome(
    task: Task,
    text: str,
    custody_token: int,
    answer_text_blob: Optional[Mapping[str, Any]],
    artifacts: Sequence[Mapping[str, Any]],
    missing: Optional[str],
    *,
    forwarded_from_task_id: Optional[str] = None,
    note: Optional[str] = None,
) -> dict[str, Any]:
    missing_text = (missing or (task.errors[0] if task.errors else "") or "Task finished partially.").strip()
    outcome: dict[str, Any] = {
        "state": "partial",
        "custody_token": custody_token,
        "answer": _build_answer_object(
            text=text,
            answer_text_blob=answer_text_blob,
            fallback_text="Partial result.",
            forwarded_from_task_id=forwarded_from_task_id,
            note=note,
        ),
        "missing": missing_text[:_NOTE_TEXT_MAX],
    }
    if artifacts:
        outcome["artifacts"] = [dict(item) for item in artifacts]
    return outcome


def _failed_outcome(task: Task, text: str, custody_token: int, failure_category: str) -> dict[str, Any]:
    message = "; ".join(str(e) for e in (task.errors or []) if str(e).strip()) or text.strip()
    task_failure = getattr(task, "failure", None)
    failure: dict[str, Any]
    if task_failure is not None and task_failure.category == TaskFailureCategory.PROVIDER_LIMITED:
        provider = (task_failure.provider or "").strip()[:120] or "unknown"
        model_id = (task_failure.model_id or "").strip()[:240] or "unknown"
        failure = {
            "category": TaskFailureCategory.PROVIDER_LIMITED.value,
            "provider": provider,
            "model_id": model_id,
            "attempts": max(0, int(task_failure.attempts or 0)),
        }
        if task_failure.status_code is not None and 100 <= int(task_failure.status_code) <= 599:
            failure["status_code"] = int(task_failure.status_code)
    elif task_failure is not None and task_failure.category == TaskFailureCategory.WORKER_LOST:
        failure = {
            "category": TaskFailureCategory.WORKER_LOST.value,
            "attempts": max(0, int(task_failure.attempts or 0)),
        }
    else:
        category = failure_category if failure_category in _SIMPLE_FAILURE_CATEGORIES else "error"
        failure = {"category": category}
    if message:
        failure["message"] = message[:_NOTE_TEXT_MAX]
    return {"state": "failed", "custody_token": custody_token, "failure": failure}


def _build_outcome(
    *,
    task: Task,
    state: ProgressState,
    custody_token: int,
    answer_text_blob: Optional[Mapping[str, Any]],
    artifacts: Sequence[Mapping[str, Any]],
    missing: Optional[str],
    cancel_reason: str,
    pause_trigger: str,
    pause_detail: Optional[str],
    failure_category: str,
) -> dict[str, Any]:
    text = _answer_text_from_task(task)
    task_answer = task.answer if isinstance(task.answer, TaskAnswer) else None
    forwarded_from = getattr(task_answer, "forwarded_from_task_id", None)
    forward_note = getattr(task_answer, "forward_note", None)
    effective_blob = (
        answer_text_blob
        if answer_text_blob is not None
        else getattr(task_answer, "forwarded_text_file", None)
    )
    effective_artifacts: Sequence[Mapping[str, Any]] = (
        artifacts
        if artifacts
        else tuple(getattr(task_answer, "forwarded_artifacts", ()) or ())
    )
    if state is ProgressState.COMPLETED:
        return _completed_outcome(
            text,
            custody_token,
            effective_blob,
            effective_artifacts,
            forwarded_from_task_id=forwarded_from,
            note=forward_note,
        )
    if state is ProgressState.PARTIAL:
        return _partial_outcome(
            task,
            text,
            custody_token,
            effective_blob,
            effective_artifacts,
            missing,
            forwarded_from_task_id=forwarded_from,
            note=forward_note,
        )
    if state is ProgressState.CANCELLED:
        reason = cancel_reason if cancel_reason in _VALID_CANCEL_REASONS else "stopped"
        return {"state": "cancelled", "custody_token": custody_token, "reason": reason}
    if state is ProgressState.PAUSED:
        trigger = pause_trigger if pause_trigger in _VALID_PAUSE_TRIGGERS else "provider_overloaded"
        outcome: dict[str, Any] = {"state": "paused", "custody_token": custody_token, "trigger": trigger}
        detail = (pause_detail or text or "").strip()
        if detail:
            outcome["detail"] = detail[:_NOTE_TEXT_MAX]
        return outcome
    return _failed_outcome(task, text, custody_token, failure_category)


def build_task_result_body(
    *,
    task: Task,
    delivery_ref: Optional[str],
    conversation_id: Optional[str] = None,
    custody_version: int = 1,
    sequence: int = 1,
    summary: Optional[str] = None,
    answer_text_blob: Optional[Mapping[str, Any]] = None,
    artifacts: Sequence[Mapping[str, Any]] = (),
    missing: Optional[str] = None,
    cancel_reason: str = "stopped",
    pause_trigger: str = "provider_overloaded",
    pause_detail: Optional[str] = None,
    failure_category: str = "error",
    require_delivery_ref: bool = True,
    intent_version: Optional[int] = None,
    steering_seen: Optional[str] = None,
    assumptions: Sequence[Mapping[str, Any]] = (),
    coordination: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Build a contract-valid protocol 1 ``task.result`` body from an agent's terminal ``Task``.

    Populates ``outcome.custody_token = max(1, custody_version)`` from local custody state
    (plan section 4) and requires ``delivery_ref`` whenever sending to a gateway edge (C25).
    """

    if require_delivery_ref and (not delivery_ref or not delivery_ref.strip()):
        raise ValueError("task.result to a gateway edge requires a non-empty delivery_ref")
    custody_token = max(1, int(custody_version))
    seq = max(1, int(sequence))
    state = _latest_progress_state(task)
    outcome = _build_outcome(
        task=task,
        state=state,
        custody_token=custody_token,
        answer_text_blob=answer_text_blob,
        artifacts=artifacts,
        missing=missing,
        cancel_reason=cancel_reason,
        pause_trigger=pause_trigger,
        pause_detail=pause_detail,
        failure_category=failure_category,
    )
    body: dict[str, Any] = {
        "task_id": task.task_id,
        "sequence": seq,
        "outcome": outcome,
    }
    if delivery_ref and delivery_ref.strip():
        body["delivery_ref"] = delivery_ref.strip()
    if conversation_id and conversation_id.strip():
        body["conversation_id"] = conversation_id.strip()
    if summary and summary.strip():
        body["summary"] = summary.strip()[:_SHORT_TEXT_MAX]
    if intent_version is not None and not isinstance(intent_version, bool) and int(intent_version) >= 0:
        body["intent_version"] = int(intent_version)
    if steering_seen and steering_seen.strip():
        body["steering_seen"] = steering_seen.strip()
    encoded_assumptions = encode_wire_assumptions(assumptions)
    if encoded_assumptions:
        body["assumptions"] = encoded_assumptions
    if coordination:
        body["coordination"] = [dict(item) for item in coordination]
    return body


def _encode_question_choices(query: TaskQuery) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for choice in query.choices:
        choice_id = str(choice.option_id or "").strip()
        label = str(choice.label or "").strip()
        if not choice_id or not label or choice_id in seen_ids:
            continue
        seen_ids.add(choice_id)
        item: dict[str, Any] = {
            "choice_id": choice_id,
            "label": label[:200],
            "recommended": bool(choice.recommended),
        }
        if choice.description and choice.description.strip():
            item["description"] = choice.description.strip()[:1000]
        encoded.append(item)
    return encoded


def _build_runtime_pause_purpose(query: TaskQuery) -> dict[str, Any]:
    trigger = (
        query.recoverable_pause_trigger.value
        if isinstance(query.recoverable_pause_trigger, RecoverablePauseTrigger)
        else str(query.recoverable_pause_trigger or RecoverablePauseTrigger.PROVIDER_OVERLOADED.value)
    )
    decisions = list(
        dict.fromkeys(
            d.value if isinstance(d, TaskQueryDecision) else str(d)
            for d in query.allowed_decisions
        )
    )
    if not decisions:
        decisions = [TaskQueryDecision.RESUME.value, TaskQueryDecision.CANCEL.value]
    return {
        "type": "runtime_pause",
        "trigger": trigger,
        "allowed_decisions": decisions,
    }


def _build_input_purpose(query: TaskQuery, encoded_choices: list[dict[str, Any]]) -> dict[str, Any]:
    if not query.allow_free_text and not encoded_choices:
        raise ValueError("task.question with allow_free_text=False requires at least one choice")
    purpose: dict[str, Any] = {
        "type": "input",
        "allow_free_text": bool(query.allow_free_text),
    }
    if encoded_choices:
        purpose["choices"] = encoded_choices
        if query.choice_mode in {"single", "multiple"}:
            purpose["choice_mode"] = query.choice_mode
    return purpose


def _build_question_purpose(query: TaskQuery) -> dict[str, Any]:
    if query.query_reason == TaskQueryReason.RECOVERABLE_RUNTIME_PAUSE:
        return _build_runtime_pause_purpose(query)
    encoded_choices = _encode_question_choices(query)
    if query.query_reason == TaskQueryReason.RECOVERY_CHECKPOINT:
        purpose: dict[str, Any] = {"type": "recovery_checkpoint"}
        if encoded_choices:
            purpose["choices"] = encoded_choices
        return purpose
    return _build_input_purpose(query, encoded_choices)


def build_task_question_body(
    *,
    query: TaskQuery,
    task_id: Optional[str] = None,
    delivery_ref: Optional[str] = None,
    conversation_id: Optional[str] = None,
    sequence: int = 1,
    can_answer: str = "person",
    require_delivery_ref: bool = True,
    relays_question_id: Optional[str] = None,
    raw_purpose: Optional[Mapping[str, Any]] = None,
    deadline: Optional[str] = None,
) -> dict[str, Any]:
    """Build a protocol 1 ``task.question`` body from an agent's ``TaskQuery`` (no chat fields)."""

    resolved_task_id = str(task_id or query.parent_task_id or "").strip()
    if not resolved_task_id:
        raise ValueError("task.question requires a non-empty task_id")
    if require_delivery_ref and (not delivery_ref or not delivery_ref.strip()):
        raise ValueError("task.question to a gateway edge requires a non-empty opaque delivery_ref")
    text = str(query.message or "").strip()
    if not text:
        raise ValueError("task.question requires non-empty question text")
    if len(text) > _LONG_TEXT_MAX:
        raise ValueError(f"task.question text ({len(text)} chars) exceeds {_LONG_TEXT_MAX}")
    purpose = dict(raw_purpose) if raw_purpose is not None else _build_question_purpose(query)
    body: dict[str, Any] = {
        "question_id": query.task_query_id,
        "task_id": resolved_task_id,
        "sequence": max(1, int(sequence)),
        "text": text,
        "can_answer": can_answer,
        "purpose": purpose,
    }
    if relays_question_id and relays_question_id.strip():
        body["relays_question_id"] = relays_question_id.strip()
    if delivery_ref and delivery_ref.strip():
        body["delivery_ref"] = delivery_ref.strip()
    if conversation_id and conversation_id.strip():
        body["conversation_id"] = conversation_id.strip()
    if deadline and deadline.strip():
        body["deadline"] = deadline.strip()
    return body


def _extract_answer_attachments(raw_attachments: Any) -> tuple[dict[str, Any], ...]:
    if not isinstance(raw_attachments, Sequence) or isinstance(raw_attachments, (str, bytes)):
        return ()
    return tuple(dict(item) for item in raw_attachments if isinstance(item, Mapping))


def _verified_sender_gateway_info(verified: VerifiedFrame) -> tuple[bool, Optional[str]]:
    """Return ``(sender_is_gateway, issuer_agent)`` from a verified protocol 1 frame (F3/C73)."""

    cert_roles = set(verified.certificate.roles) if verified.certificate is not None else set()
    raw_issuer_agent = verified.frame.issuer.agent
    issuer_agent = (
        raw_issuer_agent.strip()
        if isinstance(raw_issuer_agent, str) and raw_issuer_agent.strip()
        else None
    )
    sender_is_gateway = "gateway" in cert_roles and issuer_agent is None
    return sender_is_gateway, issuer_agent


def decode_task_answer_envelope(
    verified: VerifiedFrame,
    *,
    receiver_agent_id: str,
    person_resolver: Optional[Callable[[str], Optional[str]]] = None,
    taken_over_from_agent_id: Optional[str] = None,
    answer_text_override: Optional[str] = None,
    stored_at: Optional[datetime] = None,
) -> DecodedProtocol1TaskAnswer:
    """Translate a verified protocol 1 ``task.answer`` into an agent-internal ``MessageEnvelope``.

    Zero chat fields are populated on ``GatewayContext``. ``canonical_user_id`` comes strictly
    from the verified ``authority`` token via ``person_resolver``.
    """

    if not isinstance(verified.body, TaskAnswerBody):
        raise ValueError("task.answer frame body must be a TaskAnswerBody")
    body = verified.body
    question_id = body.question_id
    task_id = body.task_id
    task_context, person_ref, canonical_user_id = _resolve_task_authority(
        verified,
        task_id=task_id,
        person_resolver=person_resolver,
    )
    raw_choices = wire_optional(body.selected_choice_ids)
    selected_choices = tuple(str(item) for item in (raw_choices or ()) if isinstance(item, str) and item)
    raw_decision = wire_optional(body.decision)
    decision = str(raw_decision) if isinstance(raw_decision, str) and raw_decision else None
    raw_text_file = wire_optional(body.text_file)
    text_file = wire_dump(raw_text_file) if raw_text_file is not None else None
    raw_atts = wire_optional(body.attachments)
    att_dicts = [wire_dump(item) for item in raw_atts] if raw_atts is not None else None
    attachments = _extract_answer_attachments(att_dicts)
    decoded_attachments = decode_protocol1_attachments(att_dicts)
    raw_text = wire_optional(body.text)
    answer_text = (
        answer_text_override
        if answer_text_override is not None
        else str(raw_text or decision or "")
    )
    sender_is_gateway, issuer_agent = _verified_sender_gateway_info(verified)
    decoded_knowledge_view = _resolve_answer_knowledge_view(
        body_knowledge_view=body.knowledge_view,
        sender_is_gateway=sender_is_gateway,
    )
    raw_replied = wire_optional(body.replied_message)
    query = TaskQuery(
        task_query_id=question_id,
        query_type=MessageMetaType.RESPONSE,
        message=answer_text,
        replied_message=decode_replied_message(wire_dump(raw_replied) if raw_replied is not None else None),
        knowledge_view=decoded_knowledge_view,
        attachments=decoded_attachments,
        parent_task_id=task_id,
        selected_choice_ids=list(selected_choices),
    )
    gateway_context = GatewayContext(
        delivery_mode=DELIVERY_MODE_INTERACTIVE,
        task_context=task_context,
        canonical_user_id=canonical_user_id,
    )
    sender_id = issuer_agent if issuer_agent is not None else verified.frame.issuer.runtime
    verified_issuer_kind = (
        "gateway" if sender_is_gateway else ("agent" if issuer_agent is not None else None)
    )
    requester_type = (
        RequesterType.USER_REQUESTER
        if sender_is_gateway and verified.authority is not None
        else RequesterType.AGENT_REQUESTER
    )
    envelope = MessageEnvelope(
        msg_content=query,
        msg_header=MessageHeader(
            message_id=verified.frame.message_id,
            idempotency_key=verified.frame.idempotency_key,
            from_agent_id=sender_id,
            to_routing_path=receiver_agent_id,
            agent_signature="",
            stored_at=stored_at,
            verified_issuer_kind=verified_issuer_kind,
        ),
        msg_meta=MessageMeta(
            from_agent_name=sender_id,
            requester_type=requester_type,
            is_response_requested=True,
            gateway_context=gateway_context,
        ),
    )
    return DecodedProtocol1TaskAnswer(
        envelope=envelope,
        question_id=question_id,
        task_id=task_id,
        text=answer_text,
        selected_choice_ids=selected_choices,
        decision=decision,
        text_file=text_file,
        attachments=attachments,
        person_ref=person_ref,
        canonical_user_id=canonical_user_id,
        taken_over_from_agent_id=taken_over_from_agent_id,
        stored_at=stored_at,
    )


def _build_notify_recipient(delivery_ref: Optional[str], for_administrators: bool) -> dict[str, Any]:
    if for_administrators:
        return {"type": "administrators"}
    if not delivery_ref or not delivery_ref.strip():
        raise ValueError("person.notify for a person requires a non-empty opaque delivery_ref")
    return {"type": "person", "delivery_ref": delivery_ref.strip()}


def _build_notify_reason(raw_reason: Optional[str]) -> dict[str, Any]:
    cleaned = str(raw_reason or "").strip()
    if cleaned in PROTOCOL1_NOTIFY_REASON_CODES:
        return {"source": "code", "code": cleaned}
    return {"source": "agent", "note": (cleaned or "Agent notification")[:_SHORT_TEXT_MAX]}


_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$")


def _normalize_notice_id(raw_id: Optional[str], fallback: str) -> str:
    candidate = str(raw_id or "").strip()
    if candidate:
        if _RECORD_ID_RE.match(candidate):
            return candidate
        return f"notice_{hashlib.sha256(candidate.encode('utf-8')).hexdigest()[:32]}"
    return fallback


def build_person_notify_body(
    *,
    notification: UserNotification,
    delivery_ref: Optional[str] = None,
    for_administrators: bool = False,
    conversation_id: Optional[str] = None,
    attachments: Sequence[Mapping[str, Any]] = (),
    notice_id: Optional[str] = None,
) -> dict[str, Any]:
    """Build a protocol 1 ``person.notify`` body from a ``UserNotification`` (no chat fields)."""

    text = str(notification.text or "").strip()
    if not text:
        raise ValueError("person.notify requires non-empty text")
    if len(text) > _LONG_TEXT_MAX:
        raise ValueError(f"person.notify text ({len(text)} chars) exceeds {_LONG_TEXT_MAX}")
    effective_notice_id = _normalize_notice_id(notice_id, notification.notification_id)
    body: dict[str, Any] = {
        "notice_id": effective_notice_id,
        "recipient": _build_notify_recipient(delivery_ref, for_administrators),
        "text": text,
        "urgency": "urgent" if notification.urgency == "urgent" else "normal",
        "reason": _build_notify_reason(notification.reason),
    }
    if notification.source_task_id and notification.source_task_id.strip():
        body["task_id"] = notification.source_task_id.strip()
    if conversation_id and conversation_id.strip():
        body["conversation_id"] = conversation_id.strip()
    if attachments:
        body["attachments"] = [dict(item) for item in attachments]
    return body


def signup_request_to_credential_collection_request(
    content: SignupAutomationRequest,
) -> SecureCredentialCollectionRequest:
    """Translate ``SignupAutomationRequest`` to ``SecureCredentialCollectionRequest`` (``manual_signup``)."""

    desired_username = (
        content.desired_username.strip()
        if isinstance(content.desired_username, str) and content.desired_username.strip()
        else None
    )
    password_field_name = str(content.password_field_name or "password").strip() or "password"
    return SecureCredentialCollectionRequest(
        credential_request_id=content.signup_request_id,
        parent_task_id=content.parent_task_id,
        service_name=content.service_name,
        signup_url=content.signup_url,
        credential_key=content.credential_key,
        display_name=f"{content.service_name} Login",
        purpose="Account created for approved agent signup workflow.",
        store_target=content.store_target or "default",
        flow="manual_signup",
        fields=[
            SecureCredentialFieldSpec(
                name="username",
                kind="username",
                visibility="metadata_visible",
                value_source="user_or_agent_supplied_metadata",
                value=desired_username,
            ),
            SecureCredentialFieldSpec(
                name=password_field_name,
                kind="password",
                visibility="secret",
                value_source="user_input",
            ),
        ],
        automation_steps=list(content.automation_steps),
        user_approved=bool(content.user_approved),
        continue_task=False,
    )


def _default_credential_form_fields() -> list[SecureCredentialFieldSpec]:
    """Broker default fields when a collection request omits explicit field specs."""

    return [
        SecureCredentialFieldSpec(
            name="username",
            kind="username",
            visibility="metadata_visible",
            value_source="user_or_agent_supplied_metadata",
            required=True,
        ),
        SecureCredentialFieldSpec(
            name="password",
            kind="password",
            visibility="secret",
            value_source="user_input",
            required=True,
        ),
    ]


def _encode_credential_form_field_spec(field: SecureCredentialFieldSpec) -> dict[str, Any]:
    name = str(field.name or "").strip()
    if not name or len(name) > 120:
        raise ValueError(f"Invalid credential.form.request field name {field.name!r}")
    visibility = str(field.visibility or "").strip()
    if visibility not in {"metadata_visible", "secret"}:
        raise ValueError(f"Unsupported credential field visibility {field.visibility!r}")
    kind = str(field.kind or "").strip()
    if kind not in PROTOCOL1_CREDENTIAL_FIELD_KINDS:
        raise ValueError(f"Unsupported credential field kind {field.kind!r}")
    value_source = str(field.value_source or "").strip()
    if value_source not in PROTOCOL1_CREDENTIAL_VALUE_SOURCES:
        raise ValueError(f"Unsupported credential field value_source {field.value_source!r}")
    if visibility == "secret":
        if field.value is not None and str(field.value) != "":
            raise ValueError(f"Secret field {name!r} must not carry a value on the wire.")
    else:
        if kind not in PROTOCOL1_CREDENTIAL_VISIBLE_KINDS:
            raise ValueError(
                f"metadata_visible field {name!r} cannot use secret kind {kind!r}."
            )
    encoded: dict[str, Any] = {
        "name": name,
        "required": bool(field.required),
        "kind": kind,
        "visibility": visibility,
        "value_source": value_source,
    }
    if visibility == "metadata_visible" and field.value is not None and str(field.value) != "":
        val = str(field.value)
        if len(val) > _CREDENTIAL_VALUE_MAX:
            raise ValueError(f"Visible field {name!r} value exceeds {_CREDENTIAL_VALUE_MAX} characters.")
        encoded["value"] = val
    if field.generation_policy and field.generation_policy.strip():
        policy = field.generation_policy.strip()
        if not _GEN_POLICY_RE.match(policy):
            raise ValueError(f"Invalid credential field generation_policy {policy!r}")
        encoded["generation_policy"] = policy
    if field.label and field.label.strip():
        encoded["label"] = field.label.strip()[:200]
    if field.description and field.description.strip():
        encoded["description"] = field.description.strip()[:1000]
    if field.placeholder and field.placeholder.strip():
        encoded["placeholder"] = field.placeholder.strip()[:200]
    if field.form is not None:
        form_obj: dict[str, Any] = {"input_control": field.form.input_control}
        if field.form.autocomplete and field.form.autocomplete.strip():
            form_obj["autocomplete"] = field.form.autocomplete.strip()[:64]
        accept_parts = [str(item).strip() for item in field.form.accept if str(item).strip()]
        if accept_parts:
            form_obj["accept"] = ",".join(accept_parts)[:200]
        if field.form.help_text and field.form.help_text.strip():
            form_obj["help_text"] = field.form.help_text.strip()[:1000]
        encoded["form"] = form_obj
    return encoded


def _resolve_credential_form_wire_flow(request: SecureCredentialCollectionRequest) -> str:
    raw = str(request.flow or "credential_collection").strip().lower()
    if raw in CREDENTIAL_DELETION_FLOWS or raw == "delete":
        return "delete"
    if raw == "manual_signup":
        return "manual_signup"
    if raw == "signup":
        has_url = bool(request.signup_url and request.signup_url.strip())
        if has_url and request.automation_steps:
            return "manual_signup"
        return "collect"
    if raw in {"credential_collection", "collect"}:
        return "collect"
    raise ValueError(f"Unsupported credential form flow {request.flow!r}")


def _build_credential_form_flow_object(request: SecureCredentialCollectionRequest) -> dict[str, Any]:
    wire_flow = _resolve_credential_form_wire_flow(request)
    service_name = str(request.service_name or "").strip()
    credential_key = str(request.credential_key or "").strip()
    if not service_name or not credential_key:
        raise ValueError("credential.form.request requires non-empty service_name and credential_key")
    if wire_flow == "delete":
        flow_obj: dict[str, Any] = {
            "type": "delete",
            "credential_key": credential_key,
            "service_name": service_name[:200],
        }
        if request.source and request.source.strip():
            flow_obj["source"] = request.source.strip()[:120]
        if request.source_item_id and request.source_item_id.strip():
            flow_obj["source_item_id"] = request.source_item_id.strip()[:200]
        if request.source_item_name and request.source_item_name.strip():
            flow_obj["source_item_name"] = request.source_item_name.strip()[:200]
        return flow_obj

    purpose = str(request.purpose or "").strip()
    if not purpose:
        raise ValueError(f"credential.form.request flow {wire_flow!r} requires a non-empty purpose")
    store_target = str(request.store_target or "default").strip() or "default"
    raw_fields = list(request.fields) if request.fields else _default_credential_form_fields()
    if len(raw_fields) > 20:
        raise ValueError(f"credential.form.request carries {len(raw_fields)} fields, exceeding limit of 20")
    encoded_fields = [_encode_credential_form_field_spec(field) for field in raw_fields]
    flow_obj = {
        "type": wire_flow,
        "service_name": service_name[:200],
        "credential_key": credential_key,
        "purpose": purpose[:_NOTE_TEXT_MAX],
        "store_target": store_target[:200],
        "fields": encoded_fields,
    }
    if request.display_name and request.display_name.strip():
        flow_obj["display_name"] = request.display_name.strip()[:200]
    signup_url = str(request.signup_url or "").strip()
    if wire_flow == "manual_signup":
        if not signup_url:
            raise ValueError("credential.form.request manual_signup flow requires a non-empty signup_url")
        flow_obj["signup_url"] = signup_url[:2000]
        steps = [str(step).strip()[:_SHORT_TEXT_MAX] for step in request.automation_steps if str(step).strip()]
        if steps:
            flow_obj["automation_steps"] = steps[:20]
    elif signup_url:
        flow_obj["signup_url"] = signup_url[:2000]
    if request.expires_at is not None:
        flow_obj["expires_at"] = format_timestamp(request.expires_at)
    return flow_obj


def _build_credential_form_request_base_body(
    *,
    collection: SecureCredentialCollectionRequest,
    root_task_id: str,
    delivery_ref: Optional[str] = None,
    task_id: Optional[str] = None,
    require_delivery_ref: bool = True,
) -> dict[str, Any]:
    """Build and validate all non-blob fields of a ``credential.form.request`` body."""

    form_id = str(collection.credential_request_id or "").strip()
    resolved_task_id = str(task_id or collection.parent_task_id or "").strip()
    resolved_root_task_id = str(root_task_id or "").strip()
    if not form_id or not resolved_task_id or not resolved_root_task_id:
        raise ValueError("credential.form.request requires non-empty form_id, task_id, and root_task_id")
    if require_delivery_ref and (not delivery_ref or not delivery_ref.strip()):
        raise ValueError("credential.form.request to a gateway edge requires a non-empty opaque delivery_ref")

    body: dict[str, Any] = {
        "form_id": form_id,
        "task_id": resolved_task_id,
        "root_task_id": resolved_root_task_id,
        "continue_task": bool(collection.continue_task),
        "user_approved": bool(collection.user_approved),
        "flow": _build_credential_form_flow_object(collection),
    }
    if delivery_ref and delivery_ref.strip():
        body["delivery_ref"] = delivery_ref.strip()
    if collection.template_reference is not None:
        ref = collection.template_reference
        ref_obj: dict[str, Any] = {
            "template_id": ref.template_id,
            "template_source": ref.template_source,
            "template_version": int(ref.template_version),
        }
        if ref.base_template_id and ref.base_template_id.strip():
            ref_obj["base_template_id"] = ref.base_template_id.strip()
        body["template_reference"] = ref_obj
    if collection.save_template_variant_on_approval:
        body["save_template_variant_on_approval"] = True
    return body


def _attach_template_variant_to_body(
    body: dict[str, Any],
    *,
    collection: SecureCredentialCollectionRequest,
    template_variant_blob: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    if collection.template_variant is not None:
        if template_variant_blob is None:
            raise ValueError(
                "credential.form.request with template_variant requires template_variant_blob stored in UA1_BLOBS"
            )
        tv = collection.template_variant
        tv_obj: dict[str, Any] = {"template": dict(template_variant_blob)}
        if tv.template_id and tv.template_id.strip():
            tv_obj["template_id"] = tv.template_id.strip()
        if tv.base_template_id and tv.base_template_id.strip():
            tv_obj["base_template_id"] = tv.base_template_id.strip()
        if tv.augmentation_summary and tv.augmentation_summary.strip():
            tv_obj["augmentation_summary"] = tv.augmentation_summary.strip()[:_NOTE_TEXT_MAX]
        body["template_variant"] = tv_obj
    return body


def build_credential_form_request_body(
    *,
    request: SecureCredentialCollectionRequest | SignupAutomationRequest,
    root_task_id: str,
    delivery_ref: Optional[str] = None,
    task_id: Optional[str] = None,
    template_variant_blob: Optional[Mapping[str, Any]] = None,
    require_delivery_ref: bool = True,
) -> dict[str, Any]:
    """Build a schema-valid protocol 1 ``credential.form.request`` body (no chat fields or secrets)."""

    collection = (
        signup_request_to_credential_collection_request(request)
        if isinstance(request, SignupAutomationRequest)
        else request
    )
    body = _build_credential_form_request_base_body(
        collection=collection,
        root_task_id=root_task_id,
        delivery_ref=delivery_ref,
        task_id=task_id,
        require_delivery_ref=require_delivery_ref,
    )
    return _attach_template_variant_to_body(
        body,
        collection=collection,
        template_variant_blob=template_variant_blob,
    )


def build_tool_setup_request_body(
    *,
    request: ToolSetupRequestV1,
    root_task_id: str,
    delivery_ref: Optional[str] = None,
    task_id: Optional[str] = None,
    require_delivery_ref: bool = True,
) -> dict[str, Any]:
    """Build a schema-valid protocol 1 ``tool.setup.request`` body (no chat fields)."""

    setup_request_id = str(request.setup_request_id or "").strip()
    resolved_task_id = str(task_id or request.parent_task_id or "").strip()
    resolved_root_task_id = str(root_task_id or "").strip()
    tool_id = str(request.tool_id or "").strip()
    reason = str(request.reason or "").strip()
    if not setup_request_id or not resolved_task_id or not resolved_root_task_id or not tool_id or not reason:
        raise ValueError(
            "tool.setup.request requires non-empty setup_request_id, task_id, root_task_id, tool_id, and reason"
        )
    if require_delivery_ref and (not delivery_ref or not delivery_ref.strip()):
        raise ValueError("tool.setup.request to a gateway edge requires a non-empty opaque delivery_ref")

    kind = str(request.kind)
    owner = str(request.owner)
    if kind == TOOL_SETUP_SIGN_IN:
        if owner != TOOL_SETUP_OWNER_PERSON:
            raise ValueError(f"sign_in requires owner='person', got {owner!r}")
        setup: dict[str, Any] = {"type": TOOL_SETUP_SIGN_IN, "owner": TOOL_SETUP_OWNER_PERSON}
    elif kind == TOOL_SETUP_TEAM_SIGN_IN_APP:
        if owner != TOOL_SETUP_OWNER_TEAM:
            raise ValueError(f"team_sign_in_app requires owner='team', got {owner!r}")
        setup = {"type": TOOL_SETUP_TEAM_SIGN_IN_APP, "owner": TOOL_SETUP_OWNER_TEAM}
    elif kind == TOOL_SETUP_ACCOUNT_LINK:
        if owner not in {TOOL_SETUP_OWNER_TEAM, TOOL_SETUP_OWNER_PERSON}:
            raise ValueError(f"account_link requires owner 'team' or 'person', got {owner!r}")
        setup = {"type": TOOL_SETUP_ACCOUNT_LINK, "owner": owner}
    elif kind == TOOL_SETUP_EXTERNAL_STEP:
        if owner not in {TOOL_SETUP_OWNER_TEAM, TOOL_SETUP_OWNER_PERSON}:
            raise ValueError(f"external_step requires owner 'team' or 'person', got {owner!r}")
        step_id = str(request.step_id or "").strip()
        if not step_id or not _STEP_ID_RE.match(step_id):
            raise ValueError(f"external_step requires a valid step_id, got {request.step_id!r}")
        setup = {"type": TOOL_SETUP_EXTERNAL_STEP, "owner": owner, "step_id": step_id}
    else:
        raise ValueError(f"Unsupported tool.setup.request kind {kind!r}")

    body: dict[str, Any] = {
        "setup_request_id": setup_request_id,
        "task_id": resolved_task_id,
        "root_task_id": resolved_root_task_id,
        "tool_id": tool_id,
        "reason": reason[:_NOTE_TEXT_MAX],
        "setup": setup,
    }
    if delivery_ref and delivery_ref.strip():
        body["delivery_ref"] = delivery_ref.strip()
    return body


def decode_credential_form_result_envelope(
    verified: VerifiedFrame,
    *,
    receiver_agent_id: str,
    taken_over_from_agent_id: Optional[str] = None,
    stored_at: Optional[datetime] = None,
) -> DecodedProtocol1CredentialFormResult:
    """Translate a verified protocol 1 ``credential.form.result`` into an agent-internal ``MessageEnvelope``."""

    if not isinstance(verified.body, CredentialFormResultBody):
        raise ValueError("credential.form.result frame body must be a CredentialFormResultBody")
    body = verified.body
    form_id = body.form_id
    task_id = body.task_id
    status = body.status
    wire_flow = body.flow
    internal_flow = {
        "collect": "credential_collection",
        "manual_signup": "manual_signup",
        "delete": "credential_deletion",
    }.get(wire_flow)
    if internal_flow is None:
        raise ValueError(f"Unsupported credential.form.result flow {wire_flow!r}")

    metadata: dict[str, Any] = {"flow": internal_flow}
    expires_at: Optional[datetime] = None
    credential = wire_optional(body.credential)
    if credential is not None:
        raw_fields = wire_optional(credential.fields)
        if raw_fields is not None:
            fields_map: dict[str, dict[str, Any]] = {}
            for item in raw_fields:
                name = str(item.name or "").strip()
                if not name:
                    continue
                visibility = str(item.visibility or "secret")
                is_secret = visibility == "secret"
                field_meta: dict[str, Any] = {
                    "kind": str(item.kind or "custom"),
                    "visibility": visibility,
                    "value_source": str(item.value_source or "user_input"),
                    "secret": is_secret,
                }
                raw_val = wire_optional(getattr(item, "value", MISSING))
                if not is_secret and isinstance(raw_val, str) and raw_val:
                    field_meta["value"] = raw_val
                fields_map[name] = field_meta
            metadata["fields"] = fields_map
        raw_purpose = wire_optional(credential.purpose)
        if isinstance(raw_purpose, str) and raw_purpose:
            metadata["purpose"] = raw_purpose
        raw_expires = wire_optional(credential.expires_at)
        if isinstance(raw_expires, str) and raw_expires:
            expires_at = parse_timestamp(raw_expires)
            metadata["expires_at"] = raw_expires

    raw_display = wire_optional(body.display_name)
    raw_broker_sid = wire_optional(body.broker_session_id)
    raw_msg = wire_optional(body.message)
    raw_err = wire_optional(body.error)
    result_content = SecureCredentialCollectionResult(
        credential_request_id=form_id,
        parent_task_id=task_id,
        status=status,
        continue_task=bool(body.continue_task),
        credential_key=body.credential_key,
        service_name=body.service_name,
        display_name=str(raw_display) if isinstance(raw_display, str) and raw_display else None,
        broker_session_id=str(raw_broker_sid) if isinstance(raw_broker_sid, str) and raw_broker_sid else None,
        metadata=metadata,
        expires_at=expires_at,
        message=str(raw_msg or ""),
        error=str(raw_err) if isinstance(raw_err, str) and raw_err else None,
    )
    sender_is_gateway, issuer_agent = _verified_sender_gateway_info(verified)
    sender_id = issuer_agent if issuer_agent is not None else verified.frame.issuer.runtime
    verified_issuer_kind = (
        "gateway" if sender_is_gateway else ("agent" if issuer_agent is not None else None)
    )
    envelope = MessageEnvelope(
        msg_content=result_content,
        msg_header=MessageHeader(
            message_id=verified.frame.message_id,
            idempotency_key=verified.frame.idempotency_key,
            from_agent_id=sender_id,
            to_routing_path=receiver_agent_id,
            agent_signature="",
            stored_at=stored_at,
            verified_issuer_kind=verified_issuer_kind,
        ),
        msg_meta=MessageMeta(
            from_agent_name=sender_id,
            requester_type=RequesterType.USER_REQUESTER,
            is_response_requested=False,
            gateway_context=GatewayContext(delivery_mode=DELIVERY_MODE_INTERACTIVE),
        ),
    )
    return DecodedProtocol1CredentialFormResult(
        envelope=envelope,
        form_id=form_id,
        task_id=task_id,
        status=status,
        flow=internal_flow,
        taken_over_from_agent_id=taken_over_from_agent_id,
        stored_at=stored_at,
    )


def decode_tool_setup_result_envelope(
    verified: VerifiedFrame,
    *,
    receiver_agent_id: str,
    taken_over_from_agent_id: Optional[str] = None,
    stored_at: Optional[datetime] = None,
) -> DecodedProtocol1ToolSetupResult:
    """Translate a verified protocol 1 ``tool.setup.result`` into an agent-internal ``MessageEnvelope``."""

    if not isinstance(verified.body, ToolSetupResultBody):
        raise ValueError("tool.setup.result frame body must be a ToolSetupResultBody")
    body = verified.body
    setup = body.setup
    setup_request_id = body.setup_request_id
    task_id = body.task_id
    tool_id = body.tool_id
    status = body.status
    kind = str(setup.type)
    owner = str(setup.owner)
    raw_step = wire_optional(getattr(setup, "step_id", MISSING))
    step_id = str(raw_step) if isinstance(raw_step, str) and raw_step else None
    if kind == TOOL_SETUP_EXTERNAL_STEP and not step_id:
        raise ValueError("tool.setup.result external_step requires setup.step_id")

    raw_label = wire_optional(body.account_label)
    raw_reason = wire_optional(body.reason_code)
    raw_msg = wire_optional(body.message)
    raw_link = wire_optional(body.link_id)
    result_content = ToolSetupResultV1(
        setup_request_id=setup_request_id,
        parent_task_id=task_id,
        status=status,
        tool_id=tool_id,
        kind=kind,
        owner=owner,
        source=body.source,
        attempt=int(body.attempt),
        account_label=str(raw_label) if isinstance(raw_label, str) and raw_label else None,
        needs_administrator=bool(body.needs_administrator),
        reason_code=str(raw_reason) if isinstance(raw_reason, str) and raw_reason else None,
        message=str(raw_msg or ""),
        link_id=str(raw_link) if isinstance(raw_link, str) and raw_link else None,
        broker_session_id=None,
        step_id=step_id,
    )
    sender_is_gateway, issuer_agent = _verified_sender_gateway_info(verified)
    sender_id = issuer_agent if issuer_agent is not None else verified.frame.issuer.runtime
    verified_issuer_kind = (
        "gateway" if sender_is_gateway else ("agent" if issuer_agent is not None else None)
    )
    envelope = MessageEnvelope(
        msg_content=result_content,
        msg_header=MessageHeader(
            message_id=verified.frame.message_id,
            idempotency_key=verified.frame.idempotency_key,
            from_agent_id=sender_id,
            to_routing_path=receiver_agent_id,
            agent_signature="",
            stored_at=stored_at,
            verified_issuer_kind=verified_issuer_kind,
        ),
        msg_meta=MessageMeta(
            from_agent_name=sender_id,
            requester_type=RequesterType.USER_REQUESTER,
            is_response_requested=False,
            gateway_context=GatewayContext(delivery_mode=DELIVERY_MODE_INTERACTIVE),
        ),
    )
    return DecodedProtocol1ToolSetupResult(
        envelope=envelope,
        setup_request_id=setup_request_id,
        task_id=task_id,
        tool_id=tool_id,
        status=status,
        kind=kind,
        taken_over_from_agent_id=taken_over_from_agent_id,
        stored_at=stored_at,
    )


TaskRequestAdmissionHandler = Callable[
    [DecodedProtocol1TaskRequest, ReplayAdmission],
    Awaitable[ReplayStatus],
]
TaskAnswerAdmissionHandler = Callable[
    [DecodedProtocol1TaskAnswer, ReplayAdmission],
    Awaitable[ReplayStatus],
]
CredentialFormResultAdmissionHandler = Callable[
    [DecodedProtocol1CredentialFormResult, ReplayAdmission],
    Awaitable[ReplayStatus],
]
ToolSetupResultAdmissionHandler = Callable[
    [DecodedProtocol1ToolSetupResult, ReplayAdmission],
    Awaitable[ReplayStatus],
]
DelegatedTaskResultHandler = Callable[
    [DecodedDelegatedTaskResult, VerifiedFrame, ReplayAdmission],
    Awaitable[ReplayStatus],
]
AgentTaskQuestionHandler = Callable[
    [DecodedAgentTaskQuestion, VerifiedFrame, ReplayAdmission],
    Awaitable[ReplayStatus],
]
TaskClaimedHandler = Callable[
    [DecodedTaskClaimed, VerifiedFrame, ReplayAdmission],
    Awaitable[ReplayStatus],
]
TaskHandbackHandler = Callable[
    [DecodedTaskHandback, VerifiedFrame, ReplayAdmission],
    Awaitable[ReplayStatus],
]
TaskReportHandler = Callable[
    [DecodedTaskReport, VerifiedFrame, ReplayAdmission],
    Awaitable[ReplayStatus],
]
TaskProgressHandler = Callable[
    [DecodedTaskProgress, VerifiedFrame, ReplayAdmission],
    Awaitable[ReplayStatus],
]
TaskAccountHandler = Callable[
    [DecodedTaskAccount, VerifiedFrame, ReplayAdmission],
    Awaitable[ReplayStatus],
]
CustodyConfirmedHandler = Callable[
    [DecodedCustodyConfirmed, VerifiedFrame, ReplayAdmission],
    Awaitable[ReplayStatus],
]
CustodyMovedHandler = Callable[
    [DecodedCustodyMoved, VerifiedFrame, ReplayAdmission],
    Awaitable[ReplayStatus],
]
TaskStopHandler = Callable[
    [DecodedTaskStop, VerifiedFrame, ReplayAdmission],
    Awaitable[ReplayStatus],
]
TaskSteerHandler = Callable[
    [DecodedTaskSteer, VerifiedFrame, ReplayAdmission],
    Awaitable[ReplayStatus],
]
AccessDecisionHandler = Callable[
    [DecodedAccessDecision, VerifiedFrame, ReplayAdmission, Optional[str]],
    Awaitable[ReplayStatus],
]
LedgerFactHandler = Callable[
    [DecodedLedgerFact, VerifiedFrame, ReplayAdmission, Optional[str]],
    Awaitable[ReplayStatus],
]
WaitEndedHandler = Callable[
    [DecodedWaitEnded, VerifiedFrame, ReplayAdmission, Optional[str]],
    Awaitable[ReplayStatus],
]
QuestionClosedHandler = Callable[
    [DecodedQuestionClosed, VerifiedFrame, ReplayAdmission, Optional[str]],
    Awaitable[ReplayStatus],
]
TaskAnswerAuthorizer = Callable[[VerifiedFrame, DecodedProtocol1TaskAnswer], Any]
QuestionClosedValidator = Callable[[VerifiedFrame, DecodedQuestionClosed], Any]
ControlDeliveryHandler = Callable[[DurableDelivery], Awaitable[ReplayStatus]]
AgentLoopRunner = Callable[[Callable[[], Awaitable[Any]]], Awaitable[Any]]


def _split_agent_consumers(consumers: Sequence[QueueConsumer]) -> tuple[QueueConsumer, QueueConsumer]:
    control_consumer: Optional[QueueConsumer] = None
    inbox_consumer: Optional[QueueConsumer] = None
    for qc in consumers:
        if qc.name.startswith("control~"):
            control_consumer = qc
        elif qc.name.startswith("agent~"):
            inbox_consumer = qc
    if control_consumer is None or inbox_consumer is None:
        raise ValueError(f"Expected control~ and agent~ consumers, got {[c.name for c in consumers]!r}")
    return control_consumer, inbox_consumer


_T = TypeVar("_T")


class AgentProtocol1WorkBridge:
    """Own one agent's protocol 1 ``control~`` + ``agent~`` receivers, gone-lead drain, and outbox."""

    def __init__(
        self,
        *,
        team_id: str,
        agent_id: str,
        outbox: Protocol1DurableOutbox,
        replay_ledger: Protocol1ReplayLedger,
        identity_provider: Callable[[], HostIdentity],
        on_task_request: TaskRequestAdmissionHandler,
        agent_role: Optional[str] = None,
        pool_agent_type: Optional[str] = None,
        pool_ready: Optional[Callable[[], Any]] = None,
        custody_coordinator: Optional[Protocol1CustodyCoordinator] = None,
        control_coordinator: Optional[Protocol1ControlCoordinator] = None,
        team_custody_repo: Optional[TeamCustodyRepository] = None,
        emit_claim_on_admit: Optional[bool] = None,
        on_task_answer: Optional[TaskAnswerAdmissionHandler] = None,
        validate_task_answer: Optional[TaskAnswerAuthorizer] = None,
        on_credential_form_result: Optional[CredentialFormResultAdmissionHandler] = None,
        on_tool_setup_result: Optional[ToolSetupResultAdmissionHandler] = None,
        on_task_result: Optional[DelegatedTaskResultHandler] = None,
        on_task_question: Optional[AgentTaskQuestionHandler] = None,
        on_task_claimed: Optional[TaskClaimedHandler] = None,
        on_task_handback: Optional[TaskHandbackHandler] = None,
        on_task_report: Optional[TaskReportHandler] = None,
        on_task_progress: Optional[TaskProgressHandler] = None,
        on_task_account: Optional[TaskAccountHandler] = None,
        on_custody_confirmed: Optional[CustodyConfirmedHandler] = None,
        on_custody_moved: Optional[CustodyMovedHandler] = None,
        on_task_stop: Optional[TaskStopHandler] = None,
        on_task_steer: Optional[TaskSteerHandler] = None,
        on_access_decision: Optional[AccessDecisionHandler] = None,
        on_ledger_fact: Optional[LedgerFactHandler] = None,
        on_wait_ended: Optional[WaitEndedHandler] = None,
        on_question_closed: Optional[QuestionClosedHandler] = None,
        validate_question_closed: Optional[QuestionClosedValidator] = None,
        on_control_delivery: Optional[ControlDeliveryHandler] = None,
        on_terminal_result_task_closed: Optional[Callable[[str, Optional[str]], Awaitable[Any]]] = None,
        custody_decide_sender: Optional[Callable[[dict[str, Any], float], Awaitable[dict[str, Any]]]] = None,
        access_withdraw_sender: Optional[
            Callable[[dict[str, Any], Optional[Mapping[str, Any]], float], Awaitable[dict[str, Any]]]
        ] = None,
        custody_row_lookup: Optional[Callable[[str], Optional[Any]]] = None,
        adopt_approved_takeover: Optional[Callable[..., Awaitable[str]]] = None,
        inbox_ready: Optional[Callable[[], Any]] = None,
        person_resolver: Optional[Callable[[str], Optional[str]]] = None,
        gone_agent_ids: Sequence[str] = (),
        partition_count_provider: Optional[Callable[[], int]] = None,
        run_on_agent_loop: Optional[AgentLoopRunner] = None,
        host_accepting_work: Optional[Callable[[], bool]] = None,
        blob_store: Optional[BlobStore] = None,
        outgoing_attachment_loader: Optional[
            Callable[[UserNotificationAttachment, Optional[str]], tuple[bytes, str, str, str]]
        ] = None,
        owns_outbox_drainer: bool = True,
        on_stopped: Optional[Callable[[str, Optional[BaseException]], None]] = None,
        on_started: Optional[Callable[[str], None]] = None,
        is_closing: Optional[Callable[[], bool]] = None,
        drain_poll_interval: float = 0.25,
        drain_quiescence_seconds: float = DEFAULT_GONE_DRAIN_QUIESCENCE_SECONDS,
        drain_retry_backoff_seconds: Sequence[float] = OUTBOX_BACKOFF_SECONDS,
        allowed_topologies: Sequence[str] = ("hub_and_spoke",),
        allowed_topologies_provider: Optional[Callable[[], Sequence[str]]] = None,
        runtime_state_store: Optional[Any] = None,
        team_view_reader: Optional[Any] = None,
        team_view_reader_provider: Optional[Callable[[], Any]] = None,
        team_lead_id_provider: Optional[Callable[[], Optional[str]]] = None,
        task_info_lookup: Optional[Callable[[str], Any]] = None,
        handlers_apply_ledger_effects: bool = False,
        run_on_js_loop: Optional[Callable[[Awaitable[Any]], Awaitable[Any]]] = None,
        clock: Callable[[], datetime] = utc_now,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self.team_id = team_id
        self.agent_id = agent_id
        self._run_on_js_loop = (
            run_on_js_loop if run_on_js_loop is not None else getattr(outbox, "_run_on_js_loop", None)
        )
        self._on_stopped = on_stopped
        self._on_started = on_started
        self._is_closing = is_closing
        self._agent_role = agent_role
        self._pool_agent_type = pool_agent_type.strip() if isinstance(pool_agent_type, str) and pool_agent_type.strip() else None
        self._pool_ready = pool_ready
        self._custody_coordinator = custody_coordinator
        self._control_coordinator = control_coordinator
        self.team_custody_repo = team_custody_repo
        self._emit_claim_on_admit = (
            bool(emit_claim_on_admit)
            if emit_claim_on_admit is not None
            else custody_coordinator is not None
        )
        self._outbox = outbox
        self._replay_ledger = replay_ledger
        self._identity_provider = identity_provider
        self._on_task_request = on_task_request
        self._on_task_answer = on_task_answer
        self._validate_task_answer = validate_task_answer
        self._on_credential_form_result = on_credential_form_result
        self._on_tool_setup_result = on_tool_setup_result
        self._on_task_result = on_task_result
        self._on_task_question = on_task_question
        self._on_task_claimed = on_task_claimed
        self._on_task_handback = on_task_handback
        self._on_task_report = on_task_report
        self._on_task_progress = on_task_progress
        self._on_task_account = on_task_account
        self._on_custody_confirmed = on_custody_confirmed
        self._on_custody_moved = on_custody_moved
        self._on_task_stop = on_task_stop
        self._on_task_steer = on_task_steer
        self._on_access_decision = on_access_decision
        self._on_ledger_fact = on_ledger_fact
        self._on_wait_ended = on_wait_ended
        self._on_question_closed = on_question_closed
        self._validate_question_closed = validate_question_closed
        self._on_control_delivery = on_control_delivery
        self._on_terminal_result_task_closed = on_terminal_result_task_closed
        self._custody_decide_sender = custody_decide_sender
        self._access_withdraw_sender = access_withdraw_sender
        self._pending_access_request_events: dict[
            str,
            tuple[asyncio.AbstractEventLoop, asyncio.Event, list[dict[str, Any]]],
        ] = {}
        self._pending_access_request_tasks: dict[str, str] = {}
        self._custody_row_lookup = custody_row_lookup
        self._adopt_approved_takeover = adopt_approved_takeover
        self._inbox_ready = inbox_ready
        self._person_resolver = person_resolver
        self._gone_drains_lock = threading.Lock()
        self._gone_agent_ids = tuple(
            aid for aid in dict.fromkeys(gone_agent_ids) if aid and aid != agent_id
        )
        self._started_gone_drains: set[str] = set()
        self._active_gone_drains: set[str] = set()
        self._completed_gone_drains: set[str] = set()
        self._deferred_unowned_gone_drains: dict[str, int] = {}
        self._logged_unowned_gone_drains: set[tuple[str, int]] = set()
        self._gone_drain_handles: dict[str, _GoneDrainHandle] = {}
        self._partition_waiters: set[asyncio.Future[None]] = set()
        self._partition_tracker_provider: Optional[Callable[[], Any]] = None
        self._active_drain_ctx: Optional[dict[str, Any]] = None
        self._active_pool_rx: Optional[Protocol1DurableReceiver] = None
        self._active_pool_loop: Optional[asyncio.AbstractEventLoop] = None
        self._pool_stopped: bool = False
        self._pool_rx_lock = threading.Lock()
        self._session_ready: bool = False
        self._partition_count_provider = partition_count_provider
        self._run_on_agent_loop = run_on_agent_loop
        self._host_accepting_work = host_accepting_work
        self._blob_store = blob_store
        self._outgoing_attachment_loader = outgoing_attachment_loader
        self._owns_outbox_drainer = bool(owns_outbox_drainer)
        self._drain_poll_interval = max(0.01, float(drain_poll_interval))
        self._drain_quiescence_seconds = max(0.0, float(drain_quiescence_seconds))
        self._drain_retry_backoff = tuple(drain_retry_backoff_seconds) or (1.0,)
        self._allowed_topologies = tuple(
            dict.fromkeys(str(t).strip() for t in allowed_topologies if str(t).strip())
        ) or ("hub_and_spoke",)
        self._allowed_topologies_provider = allowed_topologies_provider
        self._logged_topology_provider_errors: set[str] = set()
        self._runtime_state_store = runtime_state_store
        self._team_view_reader = team_view_reader
        self._team_view_reader_provider = team_view_reader_provider
        self._team_lead_id_provider = team_lead_id_provider
        self._task_info_lookup = task_info_lookup
        self._handlers_apply_ledger_effects = bool(handlers_apply_ledger_effects)
        self._admitted_task_requesters: dict[str, tuple[str, str]] = {}
        self._clock = clock
        self._logger = logger

    def _record_admitted_task_requester(
        self,
        task_id: str,
        reply_target: str,
        reply_id: str,
    ) -> None:
        """Remember the cryptographically verified requester of an admitted task.request (C37)."""

        cleaned_task = str(task_id or "").strip()
        cleaned_target = str(reply_target or "").strip()
        cleaned_id = str(reply_id or "").strip()
        if not cleaned_task or not cleaned_target or not cleaned_id:
            return
        self._admitted_task_requesters.pop(cleaned_task, None)
        self._admitted_task_requesters[cleaned_task] = (cleaned_target, cleaned_id)
        while len(self._admitted_task_requesters) > 4096:
            oldest_key = next(iter(self._admitted_task_requesters))
            self._admitted_task_requesters.pop(oldest_key, None)

    def _outbound_custody_requester_matches(
        self,
        *,
        task_id: Optional[str],
        audience: Mapping[str, Any],
    ) -> bool:
        """Return True when ``audience`` targets the verified agent requester of an admitted/custody task (C37)."""

        if not task_id or str(audience.get("target") or "").strip() != "agent":
            return False
        target_id = str(audience.get("id") or "").strip()
        if not target_id:
            return False
        admitted = self._admitted_task_requesters.get(task_id)
        if admitted is not None and admitted == ("agent", target_id):
            return True
        if self._custody_coordinator is not None:
            lookup_fn = getattr(self._custody_coordinator, "verified_requester_for_task", None)
            if callable(lookup_fn):
                custody_req = lookup_fn(task_id)
                if custody_req == ("agent", target_id):
                    return True
        return False

    def _current_team_view_reader(self) -> Any:
        if self._team_view_reader is not None:
            return self._team_view_reader
        if self._team_view_reader_provider is not None:
            try:
                return self._team_view_reader_provider()
            except Exception as exc:
                self._logger.warning(
                    "[%s] Failed to obtain team view reader from provider. "
                    "event=protocol1_team_view_reader_provider_failed error=%s",
                    self.agent_id,
                    exc,
                )
                return None
        return None

    def _thread_record_store(self) -> Any:
        if self._runtime_state_store is None or not hasattr(
            self._runtime_state_store, "get_task_thread_record"
        ):
            return None
        from custom_agents.thread_records import ThreadRecordStore

        return ThreadRecordStore(
            self._runtime_state_store,
            team_id=self.team_id,
            owner_agent_id=self.agent_id,
        )

    @property
    def thread_store(self) -> Any:
        """Read-only ThreadRecordStore facade for mediation and tool presentation callers (C15)."""

        return self._thread_record_store()

    def digest_sources(self) -> dict[str, Any]:
        """Return public read-only sources for the ``Your Work`` digest (C33)."""

        tv_reader = self._team_view_reader
        if tv_reader is None and self._team_view_reader_provider is not None:
            try:
                tv_reader = self._team_view_reader_provider()
            except Exception as exc:
                self._logger.warning(
                    "TeamViewReader provider failed while building digest sources. "
                    "event=protocol1_digest_team_view_failed agent_id=%s error=%s",
                    self.agent_id,
                    exc,
                )
                tv_reader = None
        outbox_obj = getattr(self, "_outbox", None)
        outbox_repo = getattr(outbox_obj, "repository", None) if outbox_obj is not None else None
        outbox_scope = getattr(outbox_obj, "owner_scope", None) if outbox_obj is not None else None
        return {
            "team_view_reader": tv_reader,
            "outbox_repository": outbox_repo,
            "outbox_owner_scope": outbox_scope,
            "team_lead_id": self._current_team_lead_id(),
        }

    def _work_ledger(self) -> Any:
        store = getattr(self, "_runtime_state_store", None)
        if store is None or not hasattr(store, "apply_work_ledger_changes"):
            return None
        from custom_agents.work_ledger import WorkLedger

        return WorkLedger(
            repository=store,
            team_id=self.team_id,
            owner_agent_id=self.agent_id,
            logger=getattr(self, "_logger", _LOGGER),
        )

    def _self_topology_role(self) -> str:
        """Resolve this bridge's own verified topology role ('lead' or 'worker', fail-closed to 'worker')."""

        explicit = str(self._agent_role or "").strip().lower()
        if explicit in {"lead", "team_lead"}:
            return "lead"
        if explicit == "worker":
            return "worker"
        reader = self._current_team_view_reader()
        if reader is not None and hasattr(reader, "roster_agent"):
            try:
                entry = reader.roster_agent(self.agent_id)
                role = str(getattr(entry, "role", "") or "").strip().lower()
                if role in {"lead", "team_lead"}:
                    return "lead"
                if role == "worker":
                    return "worker"
            except Exception as exc:
                _LOGGER.warning(
                    "[%s] Failed to read roster role from team view while resolving topology role; "
                    "failing closed to worker. event=protocol1_topology_role_lookup_failed source=team_view error=%s",
                    self.agent_id,
                    exc,
                )
        # Never infer 'lead' from a lead_host certificate role because a lead host may also
        # host specialist workers; fail closed to 'worker' (F8).
        return "worker"

    def _current_team_lead_id(self) -> Optional[str]:
        """Resolve the current verified team lead id from TeamViewReader or provider (C20, C24)."""

        reader = self._current_team_view_reader()
        if reader is not None:
            snapshot_fn = getattr(reader, "snapshot", None)
            if callable(snapshot_fn):
                try:
                    snap = snapshot_fn()
                    roster = getattr(snap, "roster", None)
                    if isinstance(roster, Mapping):
                        for aid, entry in roster.items():
                            if str(getattr(entry, "role", "") or "").strip().lower() == "lead":
                                cleaned = str(aid).strip()
                                if cleaned:
                                    return cleaned
                except Exception as exc:
                    _LOGGER.warning(
                        "[%s] Failed to resolve team lead id from team view snapshot; falling back to provider. "
                        "event=protocol1_team_lead_id_lookup_failed source=team_view error=%s",
                        self.agent_id,
                        exc,
                    )
        if self._team_lead_id_provider is not None:
            try:
                resolved = self._team_lead_id_provider()
                if isinstance(resolved, str) and resolved.strip():
                    return resolved.strip()
            except Exception as exc:
                _LOGGER.warning(
                    "[%s] Failed to resolve team lead id from fallback provider. "
                    "event=protocol1_team_lead_id_lookup_failed source=provider error=%s",
                    self.agent_id,
                    exc,
                )
                return None
        return None

    def _enforce_outbound_before_publish(
        self,
        *,
        kind: str,
        body: Mapping[str, Any],
        audience: Mapping[str, Any],
        agent: Optional[str] = None,
        correlation: Optional[Mapping[str, Any]] = None,
        routing_context: Optional[Any] = None,
        authority: Optional[Mapping[str, Any]] = None,
        schedule_run: Any = None,
    ) -> None:
        """Single Layer 2 send-side topology gate covering every bridge publish site (C03, C20, C30)."""

        if not agent:
            return
        from custom_agents.protocol1_routing import (
            classify_outbound_publish,
            enforce_outbound_topology,
            resolve_local_execution_task_id,
        )

        sender_role = self._self_topology_role()
        raw_task_id = str(body.get("task_id") or body.get("source_task_id") or "").strip() or None
        if raw_task_id is None and isinstance(correlation, Mapping):
            raw_corr_task = correlation.get("task_id")
            if isinstance(raw_corr_task, str) and raw_corr_task.strip():
                raw_task_id = raw_corr_task.strip()
        resolved_task_id = resolve_local_execution_task_id(
            raw_task_id,
            task_info_lookup=self._task_info_lookup,
        )
        custody_requester_matches = self._outbound_custody_requester_matches(
            task_id=resolved_task_id,
            audience=audience,
        )
        decision = classify_outbound_publish(
            kind=kind,
            sender_role=sender_role,
            sender_agent_id=agent,
            audience=audience,
            body=body,
            correlation=correlation,
            thread_store=self._thread_record_store(),
            routing_context=routing_context,
            team_view_reader=self._current_team_view_reader(),
            resolved_team_lead_id=self._current_team_lead_id(),
            task_info_lookup=self._task_info_lookup,
            custody_requester_matches=custody_requester_matches,
            team_id=self.team_id,
            authority=authority,
            schedule_run=schedule_run,
        )
        task_id = resolved_task_id or raw_task_id
        enforce_outbound_topology(
            decision,
            sender_id=agent,
            task_id=task_id,
            logger=self._logger,
        )

    async def _enforce_outbound_before_publish_async(
        self,
        *,
        kind: str,
        body: Mapping[str, Any],
        audience: Mapping[str, Any],
        agent: Optional[str] = None,
        correlation: Optional[Mapping[str, Any]] = None,
        authority: Optional[Mapping[str, Any]] = None,
        schedule_run: Any = None,
        routing_context: Optional[Any] = None,
    ) -> Optional[Any]:
        """Async Layer 2 send-side gate that loads thread routing context off the event loop (C22, C30, F8)."""

        if not agent:
            return None
        from custom_agents.protocol1_routing import (
            load_routing_context_async,
            resolve_local_execution_task_id,
        )

        routing_ctx = routing_context
        if routing_ctx is None:
            raw_task_id = str(body.get("task_id") or body.get("source_task_id") or "").strip() or None
            if raw_task_id is None and isinstance(correlation, Mapping):
                raw_corr_task = correlation.get("task_id")
                if isinstance(raw_corr_task, str) and raw_corr_task.strip():
                    raw_task_id = raw_corr_task.strip()
            task_id = resolve_local_execution_task_id(raw_task_id, task_info_lookup=self._task_info_lookup)
            question_id = str(body.get("question_id") or "").strip() or None
            if question_id is None and isinstance(correlation, Mapping):
                raw_corr_q = correlation.get("question_id")
                if isinstance(raw_corr_q, str) and raw_corr_q.strip():
                    question_id = raw_corr_q.strip()

            routing_ctx = await load_routing_context_async(
                self._thread_record_store(),
                task_id=task_id,
                question_id=question_id,
            )
        self._enforce_outbound_before_publish(
            kind=kind,
            body=body,
            audience=audience,
            agent=agent,
            correlation=correlation,
            routing_context=routing_ctx,
            authority=authority,
            schedule_run=schedule_run,
        )
        return routing_ctx

    async def _enqueue_and_publish_checked(
        self,
        *,
        kind: str,
        team: str,
        body: Mapping[str, Any],
        audience: Mapping[str, Any],
        agent: Optional[str] = None,
        correlation: Optional[Mapping[str, Any]] = None,
        schedule_run: Any = None,
        routing_context: Optional[Any] = None,
        **kwargs: Any,
    ) -> PublishAttemptResult:
        """Checked wrapper around ``self._outbox.enqueue_and_publish`` enforcing Layer 2 (C03, C22, C30, F8)."""

        authority_arg = kwargs.get("authority")
        await self._enforce_outbound_before_publish_async(
            kind=kind,
            body=body,
            audience=audience,
            agent=agent,
            correlation=correlation,
            authority=authority_arg if isinstance(authority_arg, Mapping) else None,
            schedule_run=schedule_run,
            routing_context=routing_context,
        )
        return await self._outbox.enqueue_and_publish(
            kind=kind,
            team=team,
            body=body,
            audience=audience,
            agent=agent,
            correlation=correlation,
            **kwargs,
        )

    async def _publish_or_enqueue_idempotent_checked(
        self,
        *,
        kind: str,
        idempotency_key: str,
        build_entry: Callable[[], Awaitable[Any]],
        authority: Optional[Mapping[str, Any]] = None,
        schedule_run: Any = None,
        **kwargs: Any,
    ) -> PublishAttemptResult:
        """Checked wrapper around ``self._outbox.publish_or_enqueue_idempotent`` enforcing Layer 2 (C03, C22, C30)."""

        async def _checked_build_entry() -> Any:
            built = await build_entry()
            await self._enforce_outbound_before_publish_async(
                kind=kind,
                body=built.body,
                audience=built.audience,
                agent=built.agent,
                correlation=built.correlation,
                authority=authority,
                schedule_run=schedule_run,
            )
            return built

        return await self._outbox.publish_or_enqueue_idempotent(
            kind=kind,
            idempotency_key=idempotency_key,
            build_entry=_checked_build_entry,
            **kwargs,
        )

    async def _enforce_inbound_topology(self, delivery: DurableDelivery) -> None:
        """Layer 3 receive-side topology guard across inbox, pool, and control deliveries (11A.2, C02, F8)."""

        from custom_agents.protocol1_routing import enforce_inbound_topology_on_agent

        receiver_role = self._self_topology_role()
        await enforce_inbound_topology_on_agent(
            verified=delivery.verified,
            kind=delivery.verified.frame.kind,
            receiver_agent_id=self.agent_id,
            receiver_role=receiver_role,
            thread_store=self._thread_record_store(),
            team_view_reader=self._current_team_view_reader(),
            team_custody_repo=self.team_custody_repo,
            team_id=self.team_id,
            logger=self._logger,
        )

    def _current_allowed_topologies(self) -> tuple[str, ...]:
        if self._allowed_topologies_provider is not None:
            try:
                provided = self._allowed_topologies_provider()
                cleaned = tuple(dict.fromkeys(str(t).strip() for t in provided if str(t).strip()))
                if cleaned:
                    return cleaned
            except Exception as exc:
                err_key = f"{type(exc).__name__}:{exc}"
                if err_key not in self._logged_topology_provider_errors:
                    self._logged_topology_provider_errors.add(err_key)
                    self._logger.warning(
                        "Failed to read dynamic allowed_topologies from team view; falling back to configured allowed_topologies (C19). "
                        "event=protocol1_allowed_topologies_fallback agent_id=%s fallback=%s error=%s",
                        self.agent_id,
                        list(self._allowed_topologies),
                        exc,
                    )
        return self._allowed_topologies

    @property
    def identity_provider(self) -> Callable[[], HostIdentity]:
        """Public accessor for the bridge's host identity provider (C29)."""

        return self._identity_provider

    @property
    def custody_coordinator(self) -> Optional[Protocol1CustodyCoordinator]:
        """Public accessor for the bridge's ``Protocol1CustodyCoordinator`` (C29)."""

        return self._custody_coordinator

    @property
    def outbox(self) -> Any:
        """Public accessor for the bridge's protocol 1 durable outbox (C50.4)."""

        return self._outbox

    @property
    def clock(self) -> Callable[[], datetime]:
        """Public accessor for the bridge's UTC clock."""

        return self._clock

    def active_gone_agent_drains(self) -> frozenset[str]:
        """Prior lead IDs whose gone-agent consumer drains are still pending or in progress (F16).

        Excludes completed drains and gone-lead IDs deferred because their partition is not owned
        by this host under operator-mode NATS so ``prune_departed_agent_rows()`` does not deadlock.
        """

        with self._gone_drains_lock:
            return frozenset(
                (set(self._gone_agent_ids) | self._active_gone_drains)
                - self._completed_gone_drains
                - set(self._deferred_unowned_gone_drains)
            )

    def _partition_count_for(self, host: Any) -> int:
        if self._partition_count_provider is not None:
            return int(self._partition_count_provider())
        live = getattr(host, "live", None)
        trust = getattr(live, "trust", None)
        store = getattr(trust, "store", None)
        count = getattr(store, "partition_count", None)
        return int(count) if isinstance(count, int) and count >= 1 else DEFAULT_PARTITION_COUNT

    async def _invoke_on_agent_loop(self, work: Callable[[], Awaitable[_T]]) -> _T:
        runner = self._run_on_agent_loop
        if runner is not None:
            result: _T = await runner(work)
            return result
        return await work()

    def _is_host_draining(self) -> bool:
        """Fast synchronous drain check used by PullRunner._deliver without a cross-loop hop (C31, C34)."""

        return self._host_accepting_work is not None and not self._host_accepting_work()

    async def _check_inbox_ready(self) -> bool:
        """Gate inbox pulls by reconnect control barrier, host drain state, and agent admission readiness (C02, C30, C31)."""

        barrier = getattr(self, "_reconnect_barrier", None)
        if barrier is not None and barrier.is_blocking_admissions:
            with contextlib.suppress(Exception):
                await barrier.check_caught_up_once()
            if barrier.is_blocking_admissions:
                return False
        if self._is_host_draining():
            return False
        if self._inbox_ready is None:
            return True
        ready_fn = self._inbox_ready

        async def _eval_ready() -> bool:
            result = ready_fn()
            return bool(await result) if inspect.isawaitable(result) else bool(result)

        return bool(await self._invoke_on_agent_loop(_eval_ready))

    async def _check_pool_ready(self) -> bool:
        """Gate pool pulls on ``UA1_POOL_WORK_<team>`` by reconnect control barrier, host drain state, and ``may_take_pool_task`` (C02)."""

        barrier = getattr(self, "_reconnect_barrier", None)
        if barrier is not None and barrier.is_blocking_admissions:
            with contextlib.suppress(Exception):
                await barrier.check_caught_up_once()
            if barrier.is_blocking_admissions:
                return False
        if self._is_host_draining():
            return False
        if self._pool_ready is None:
            return True
        ready_fn = self._pool_ready

        async def _eval_ready() -> bool:
            result = ready_fn()
            return bool(await result) if inspect.isawaitable(result) else bool(result)

        return bool(await self._invoke_on_agent_loop(_eval_ready))

    def _host_connection_class(self) -> str:
        identity = self._identity_provider()
        raw = getattr(getattr(identity, "certificate", None), "connection_class", None)
        return str(raw).strip() if isinstance(raw, str) and raw.strip() else "connected"

    async def handle_pool_delivery(self, delivery: DurableDelivery) -> ReplayStatus:
        """Admit one verified protocol 1 ``task.request`` from ``pool~<team>~<agent_type>``."""

        kind = delivery.verified.frame.kind
        if kind != "task.request":
            self._logger.warning(
                "Agent pool receiver refused non-task.request protocol 1 kind. "
                "event=agent_pool_unsupported_kind agent_id=%s pool=%s kind=%s message_id=%s",
                self.agent_id,
                self._pool_agent_type or "-",
                kind,
                delivery.verified.frame.message_id,
            )
            raise DeliveryRefused("task_unknown")
        await self._enforce_inbound_topology(delivery)
        return await self._handle_task_request(delivery, from_pool=True)

    async def handle_inbox_delivery(
        self,
        delivery: DurableDelivery,
        *,
        taken_over_from_agent_id: Optional[str] = None,
    ) -> ReplayStatus:
        """Admit one verified protocol 1 frame from ``agent~<agent>`` (or a taken-over gone lead)."""

        kind = delivery.verified.frame.kind
        await self._enforce_inbound_topology(delivery)
        if kind == "task.request":
            return await self._handle_task_request(
                delivery,
                taken_over_from_agent_id=taken_over_from_agent_id,
            )
        if kind == "task.result":
            return await self._handle_delegated_task_result(
                delivery,
                taken_over_from_agent_id=taken_over_from_agent_id,
            )
        if kind == "task.question":
            return await self._handle_agent_task_question(
                delivery,
                taken_over_from_agent_id=taken_over_from_agent_id,
            )
        if kind == "task.answer":
            return await self._handle_task_answer(
                delivery,
                taken_over_from_agent_id=taken_over_from_agent_id,
            )
        if kind == "question.closed":
            return await self._handle_question_closed(
                delivery,
                taken_over_from_agent_id=taken_over_from_agent_id,
            )
        if kind == "credential.form.result":
            return await self._handle_credential_form_result(
                delivery,
                taken_over_from_agent_id=taken_over_from_agent_id,
            )
        if kind == "tool.setup.result":
            return await self._handle_tool_setup_result(
                delivery,
                taken_over_from_agent_id=taken_over_from_agent_id,
            )
        self._logger.warning(
            "Agent inbox receiver refused unsupported protocol 1 kind on this step. "
            "event=agent_inbox_unsupported_kind agent_id=%s kind=%s message_id=%s",
            self.agent_id,
            kind,
            delivery.verified.frame.message_id,
        )
        raise DeliveryRefused("task_unknown")

    async def handle_control_delivery(
        self,
        delivery: DurableDelivery,
        *,
        taken_over_from_agent_id: Optional[str] = None,
    ) -> ReplayStatus:
        """Admit one verified protocol 1 frame from ``control~<agent>`` (always-ready queue)."""

        await self._enforce_inbound_topology(delivery)
        if self._on_control_delivery is not None:
            control_handler = self._on_control_delivery
            return await self._invoke_on_agent_loop(lambda: control_handler(delivery))
        kind = delivery.verified.frame.kind
        if kind == "custody.confirmed":
            connection_class = self._host_connection_class()
            decoded_confirmed = decode_custody_confirmed(
                delivery.verified,
                connection_class=connection_class,
            )
            if self._on_custody_confirmed is not None:
                confirmed_handler = self._on_custody_confirmed
                return await self._invoke_on_agent_loop(
                    lambda: confirmed_handler(decoded_confirmed, delivery.verified, delivery.admission)
                )
            if self._custody_coordinator is not None:
                coordinator = self._custody_coordinator
                await self._invoke_on_agent_loop(
                    lambda: coordinator.handle_custody_confirmed(
                        decoded_confirmed,
                        delivery.verified,
                        host_connection_class=connection_class,
                        person_resolver=self._person_resolver,
                    )
                )
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)
        if kind == "custody.moved":
            decoded_moved = decode_custody_moved(delivery.verified)
            if self._on_custody_moved is not None:
                moved_handler = self._on_custody_moved
                return await self._invoke_on_agent_loop(
                    lambda: moved_handler(decoded_moved, delivery.verified, delivery.admission)
                )
            if self._custody_coordinator is not None:
                coordinator = self._custody_coordinator
                await self._invoke_on_agent_loop(lambda: coordinator.handle_custody_moved(decoded_moved))
            # C16: custody.moved goes to the former holder, whose snapshot drop removes its own
            # thread record; the delegator updates holder_agent_id from the winner's task.claimed.
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)
        if kind == "task.claimed":
            decoded_claimed = decode_task_claimed(delivery.verified)
            if self._on_task_claimed is not None:
                claimed_handler = self._on_task_claimed
                return await self._invoke_on_agent_loop(
                    lambda: claimed_handler(decoded_claimed, delivery.verified, delivery.admission)
                )
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)
        if kind == "task.handback":
            decoded_handback = decode_task_handback(delivery.verified)
            if self._on_task_handback is not None:
                handback_handler = self._on_task_handback
                return await self._invoke_on_agent_loop(
                    lambda: handback_handler(decoded_handback, delivery.verified, delivery.admission)
                )
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)
        if kind == "task.report":
            decoded_report = decode_task_report(
                delivery.verified,
                receiver_agent_id=self.agent_id,
            )
            if self._on_task_report is None:
                raise DeliveryRefused("task_unknown", task_id=decoded_report.task_id)
            if not getattr(self, "_handlers_apply_ledger_effects", False):
                await self._apply_registry_ledger_effect(
                    "task.report",
                    delivery.verified,
                    event_id=f"task.report:{decoded_report.report_id}",
                    task_id=decoded_report.task_id,
                )
            report_handler = self._on_task_report
            return await self._invoke_on_agent_loop(
                lambda: report_handler(decoded_report, delivery.verified, delivery.admission)
            )
        if kind == "task.progress":
            decoded_progress = decode_task_progress(delivery.verified)
            if self._on_task_progress is not None:
                progress_handler = self._on_task_progress
                return await self._invoke_on_agent_loop(
                    lambda: progress_handler(decoded_progress, delivery.verified, delivery.admission)
                )
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)
        if kind == "task.account":
            decoded_account = decode_task_account(delivery.verified)
            if self._on_task_account is not None:
                account_handler = self._on_task_account
                return await self._invoke_on_agent_loop(
                    lambda: account_handler(decoded_account, delivery.verified, delivery.admission)
                )
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)
        if kind == "task.stop":
            decoded_stop = decode_task_stop(delivery.verified)
            if self._on_task_stop is not None:
                stop_handler = self._on_task_stop
                return await self._invoke_on_agent_loop(
                    lambda: stop_handler(decoded_stop, delivery.verified, delivery.admission)
                )
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)
        if kind == "task.steer":
            decoded_steer = decode_task_steer(delivery.verified)
            if self._on_task_steer is not None:
                steer_handler = self._on_task_steer
                return await self._invoke_on_agent_loop(
                    lambda: steer_handler(decoded_steer, delivery.verified, delivery.admission)
                )
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)
        if kind == "access.decision":
            decoded_decision = decode_access_decision(delivery.verified)
            typed_dec = delivery.verified.body
            status_payload = (
                wire_dump(typed_dec.status)
                if isinstance(typed_dec, AccessDecisionBody)
                else {"state": decoded_decision.state}
            )
            # C29 / F5: If request_access is actively awaiting the initial verdict for this request_id,
            # verify sender/audience, atomically pop & wake the waiter once, record replay, and skip
            # the paused-turn resume handler. Because _notify_pending_access_request pops the waiter
            # atomically on the first verdict (waiting/handed_down), any fast subsequent terminal
            # access.decision (granted/denied/withdrawn) falls directly through to self._on_access_decision.
            matched_request_id = self._match_pending_access_request(decoded_decision)
            if matched_request_id is not None:
                expected_agent_id = taken_over_from_agent_id or self.agent_id
                verify_access_decision_sender_and_audience(
                    decoded_decision,
                    delivery.verified,
                    expected_agent_id=expected_agent_id,
                    team_id=self.team_id,
                    logger=self._logger,
                )
                wake_payload = dict(status_payload)
                if decoded_decision.request_id != matched_request_id:
                    wake_payload["request_id"] = decoded_decision.request_id
                if self._notify_pending_access_request(matched_request_id, wake_payload):
                    return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)
            if self._on_access_decision is not None:
                decision_handler = self._on_access_decision
                return await self._invoke_on_agent_loop(
                    lambda: decision_handler(
                        decoded_decision,
                        delivery.verified,
                        delivery.admission,
                        taken_over_from_agent_id,
                    )
                )
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)
        if kind == "ledger.fact":
            decoded_fact = decode_ledger_fact(delivery.verified)
            if self._on_ledger_fact is not None:
                fact_handler = self._on_ledger_fact
                return await self._invoke_on_agent_loop(
                    lambda: fact_handler(
                        decoded_fact,
                        delivery.verified,
                        delivery.admission,
                        taken_over_from_agent_id,
                    )
                )
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)
        if kind == "wait.ended":
            decoded_wait = decode_wait_ended(
                delivery.verified,
                delivery_attempt=delivery_count(delivery.message) or 1,
                stored_at=delivery.stored_at,
            )
            if self._on_wait_ended is not None:
                wait_handler = self._on_wait_ended
                return await self._invoke_on_agent_loop(
                    lambda: wait_handler(
                        decoded_wait,
                        delivery.verified,
                        delivery.admission,
                        taken_over_from_agent_id,
                    )
                )
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)
        if kind == "delivery.refused":
            return await self._handle_delivery_refused(
                delivery,
                taken_over_from_agent_id=taken_over_from_agent_id,
            )
        self._logger.warning(
            "Agent control receiver refused unsupported protocol 1 kind on this step. "
            "event=agent_control_unsupported_kind agent_id=%s kind=%s message_id=%s",
            self.agent_id,
            kind,
            delivery.verified.frame.message_id,
        )
        raise DeliveryRefused("task_unknown")

    async def _handle_delivery_refused(
        self,
        delivery: DurableDelivery,
        *,
        taken_over_from_agent_id: Optional[str] = None,
    ) -> ReplayStatus:
        typed_refused = delivery.verified.body
        if isinstance(typed_refused, DeliveryRefusedBody):
            refused_message_id = typed_refused.refused_message_id
            refused_kind = typed_refused.refused_kind
            refused_reason = typed_refused.reason
            refused_task_id = str(wire_optional(typed_refused.task_id, "") or "")
        else:
            refused_message_id = ""
            refused_kind = ""
            refused_reason = ""
            refused_task_id = ""
        self._logger.warning(
            "Agent received delivery.refused on control queue. "
            "event=agent_delivery_refused_received agent_id=%s taken_over_from=%s "
            "refused_message_id=%s refused_kind=%s reason=%s task_id=%s",
            self.agent_id,
            taken_over_from_agent_id or "-",
            refused_message_id or "-",
            refused_kind or "-",
            refused_reason or "-",
            refused_task_id or "-",
        )
        if (
            refused_kind == "task.result"
            and refused_reason == "task_closed"
            and refused_task_id
            and self._on_terminal_result_task_closed is not None
        ):
            entry = (
                await asyncio.to_thread(self._outbox.get_entry, refused_message_id)
                if refused_message_id and hasattr(self._outbox, "get_entry")
                else None
            )
            if entry is None or not entry.task_id or entry.task_id == refused_task_id:
                task_closed_handler = self._on_terminal_result_task_closed
                await self._invoke_on_agent_loop(
                    lambda: task_closed_handler(refused_task_id, refused_message_id or None)
                )
        return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)

    async def _handle_task_request(
        self,
        delivery: DurableDelivery,
        *,
        taken_over_from_agent_id: Optional[str] = None,
        from_pool: bool = False,
    ) -> ReplayStatus:
        expected_kind = "pool" if from_pool else "agent"
        expected_id = (
            self._pool_agent_type
            if from_pool
            else (taken_over_from_agent_id or self.agent_id)
        )
        if expected_id:
            verify_task_request_target(
                delivery.verified,
                expected_kind=expected_kind,
                expected_id=expected_id,
            )
        typed_req = delivery.verified.body
        task_id = typed_req.task_id if isinstance(typed_req, TaskRequestBody) else ""
        instructions_override: Optional[str] = None
        replied_override: Optional[Mapping[str, Any]] = None
        knowledge_view_override: Optional[Mapping[str, Any]] = None
        root_request_context_text: Optional[str] = None
        root_request_blob_ref: Optional[dict[str, Any]] = None
        origin = str(typed_req.work.origin or "person_request") if isinstance(typed_req, TaskRequestBody) else "person_request"
        raw_root_blob_model = wire_optional(typed_req.work.root_request) if isinstance(typed_req, TaskRequestBody) else None
        raw_root_blob = wire_dump(raw_root_blob_model) if raw_root_blob_model is not None else None
        if raw_root_blob is not None:
            if self._blob_store is None:
                self._logger.warning(
                    "Agent refused protocol 1 task.request with work.root_request because UA1_BLOBS is unavailable. "
                    "event=agent_inbox_blob_store_unavailable agent_id=%s task_id=%s message_id=%s",
                    self.agent_id,
                    task_id or "-",
                    delivery.verified.frame.message_id,
                )
                raise DeliveryRefused("task_unknown", task_id=task_id or None)
            try:
                decoded_root = await decode_root_request_blob(
                    self._blob_store,
                    raw_root_blob,
                )
            except (BlobCorrupted, BlobTooLarge, BlobDeleted, BlobNotFound) as exc:
                self._logger.warning(
                    "Agent refused protocol 1 task.request because its work.root_request blob failed verification. "
                    "event=agent_inbox_blob_refused agent_id=%s task_id=%s message_id=%s sha256=%s error=%s",
                    self.agent_id,
                    task_id or "-",
                    delivery.verified.frame.message_id,
                    raw_root_blob.get("sha256", "-"),
                    exc,
                )
                raise DeliveryRefused("task_unknown", task_id=task_id or None) from exc
            root_request_blob_ref = dict(raw_root_blob)
            if origin == "person_request":
                instructions_override = decoded_root.instructions
                replied_override = decoded_root.replied_message
                knowledge_view_override = decoded_root.knowledge_view
            else:
                # CG-4: On delegations and scheduled/system work, never overwrite the lead's
                # instructions with work.root_request; surface it as read-only fenced context.
                root_request_context_text = decoded_root.instructions
        try:
            decoded = decode_task_request_envelope(
                delivery.verified,
                receiver_agent_id=self.agent_id,
                person_resolver=self._person_resolver,
                taken_over_from_agent_id=taken_over_from_agent_id,
                instructions_override=instructions_override,
                replied_message_override=replied_override,
                knowledge_view_override=knowledge_view_override,
                root_request_context_text=root_request_context_text,
                root_request_blob_ref=root_request_blob_ref,
                stored_at=delivery.stored_at,
                from_pool=from_pool,
            )
        except TaskRequestBindingError as exc:
            self._logger.warning(
                "Agent refused protocol 1 task.request because its top-level binding or sender origin was invalid. "
                "event=agent_task_request_binding_refused agent_id=%s task_id=%s message_id=%s error=%s",
                self.agent_id,
                task_id or "-",
                delivery.verified.frame.message_id,
                exc,
            )
            raise DeliveryRefused("edge_not_allowed", task_id=task_id or None) from exc
        except (ValueError, UnknownPersonRefError) as exc:
            self._logger.warning(
                "Agent refused protocol 1 task.request because its work context or person could not be admitted. "
                "event=agent_task_request_refused agent_id=%s task_id=%s message_id=%s error=%s",
                self.agent_id,
                task_id or "-",
                delivery.verified.frame.message_id,
                exc,
            )
            raise DeliveryRefused("task_unknown", task_id=task_id or None) from exc
        from custom_agents.thread_records import (
            DisallowedTopologyError,
            InvalidThreadRecordError,
            build_thread_record_from_protocol1_request,
        )

        try:
            thread_record = build_thread_record_from_protocol1_request(
                delivery.verified,
                decoded,
                owner_agent_id=self.agent_id,
                team_id=self.team_id,
                allowed_topologies=self._current_allowed_topologies(),
                now=self._clock().isoformat(),
            )
        except DisallowedTopologyError as exc:
            self._logger.warning(
                "Agent refused protocol 1 task.request because its requested topology is not allowed (C11). "
                "event=protocol1_task_request_topology_refused agent_id=%s task_id=%s sender=%s "
                "requested_topology=%s allowed_topologies=%s message_id=%s",
                self.agent_id,
                exc.task_id,
                exc.sender,
                exc.requested_topology,
                list(exc.allowed_topologies),
                delivery.verified.frame.message_id,
            )
            raise DeliveryRefused("edge_not_allowed", task_id=decoded.task_id) from exc
        except InvalidThreadRecordError as exc:
            self._logger.warning(
                "Agent refused protocol 1 task.request because required verified thread-record fields were missing (C14). "
                "event=protocol1_task_request_thread_record_refused agent_id=%s task_id=%s message_id=%s error=%s",
                self.agent_id,
                decoded.task_id,
                delivery.verified.frame.message_id,
                exc,
            )
            raise DeliveryRefused("task_unknown", task_id=decoded.task_id) from exc
        decoded = replace(decoded, thread_record=thread_record)
        admission_started_at = self._clock()
        status = await self._invoke_on_agent_loop(
            lambda: self._on_task_request(decoded, delivery.admission)
        )
        self._record_admitted_task_requester(
            decoded.task_id,
            decoded.reply_target,
            decoded.reply_id,
        )
        dropped_by_early_stop = bool(
            self._control_coordinator is not None
            and self._control_coordinator.is_task_stopped(decoded.task_id)
        )
        if status is ReplayStatus.NEW and self._emit_claim_on_admit and not dropped_by_early_stop:
            custody_outcome = "awaiting"
            if self._custody_coordinator is not None:
                coordinator = self._custody_coordinator
                custody_outcome = await self._invoke_on_agent_loop(
                    lambda: coordinator.register_awaiting_task(
                        decoded.task_id,
                        reply_target=decoded.reply_target,
                        reply_id=decoded.reply_id,
                        root_task_id=decoded.root_task_id,
                        parent_task_id=decoded.parent_task_id,
                        origin=decoded.origin,
                        admitted_at=admission_started_at,
                        fresh_admission=True,
                    )
                )
            still_stopped = bool(
                self._control_coordinator is not None
                and self._control_coordinator.is_task_stopped(decoded.task_id)
            )
            if custody_outcome == "awaiting" and not still_stopped:
                await self.send_task_claimed(
                    task_id=decoded.task_id,
                    reply_target=decoded.reply_target,
                    reply_id=decoded.reply_id,
                    parent_task_id=decoded.parent_task_id,
                    recovered=taken_over_from_agent_id is not None,
                )
        return status

    @staticmethod
    def _resolve_ledger_owner_task_id(work_ledger: Any, task_id: Optional[str]) -> Optional[str]:
        """Map a delegated child ``task_id`` back to the owning parent task in ``work_ledger`` (C26, F4)."""

        resolve_fn = getattr(work_ledger, "resolve_owner_task_id", None)
        if callable(resolve_fn):
            resolved = resolve_fn(task_id)
            return str(resolved) if isinstance(resolved, str) and resolved else None
        cleaned = str(task_id or "").strip()
        return cleaned or None

    async def _apply_registry_ledger_effect(
        self,
        kind: str,
        verified: VerifiedFrame,
        *,
        event_id: str,
        task_id: Optional[str] = None,
    ) -> None:
        """Apply an inbound Step 3 registry-driven WorkLedger effect BEFORE replay commit (C24, C27).

        Fails closed (propagating storage errors) so a crash or DB failure prevents replay
        acknowledgement and redelivery idempotently retries the ledger update.
        """

        from custom_agents.work_ledger_effects import build_ledger_effect_changes

        work_ledger = self._work_ledger()
        if work_ledger is None:
            return
        typed_body = verified.body
        body_task_id = str(wire_optional(getattr(typed_body, "task_id", MISSING), "") or "").strip() if typed_body is not None else ""
        resolved_tid = await asyncio.to_thread(
            self._resolve_ledger_owner_task_id,
            work_ledger,
            task_id,
        )
        raw_issuer_agent = getattr(getattr(verified.frame, "issuer", None), "agent", None)
        sender_agent_id = (
            raw_issuer_agent.strip()
            if isinstance(raw_issuer_agent, str) and raw_issuer_agent.strip()
            else None
        )
        asking_custody_token: Optional[int] = None
        if kind == "task.question":
            # C48: Capture the asking worker run's custody_token at question receipt so
            # handback+re-claim before lead relay/link/answer is still detected accurately.
            child_tid = body_task_id or str(task_id or "").strip()
            if child_tid:
                custody_repo = getattr(self, "team_custody_repo", None)
                if custody_repo is not None:
                    row = await asyncio.to_thread(custody_repo.get, self.team_id, child_tid)
                    if (
                        row is not None
                        and isinstance(row.custody_token, int)
                        and not isinstance(row.custody_token, bool)
                        and row.custody_token >= 1
                        and (not sender_agent_id or row.holder_agent_id == sender_agent_id)
                    ):
                        asking_custody_token = int(row.custody_token)
                if asking_custody_token is None and resolved_tid:
                    from custom_agents.work_ledger import LABEL_KIND_SUBTASK

                    subtask_label = await asyncio.to_thread(
                        work_ledger.get_label_by_record_id,
                        label_kind=LABEL_KIND_SUBTASK,
                        record_id=child_tid,
                        task_id=resolved_tid,
                    )
                    if subtask_label is not None:
                        s_meta = dict(subtask_label.metadata or {})
                        s_holder = str(s_meta.get("holder") or "").strip() or None
                        raw_tok = s_meta.get("custody_token")
                        if (
                            isinstance(raw_tok, int)
                            and not isinstance(raw_tok, bool)
                            and raw_tok >= 1
                            and (not sender_agent_id or not s_holder or s_holder == sender_agent_id)
                        ):
                            asking_custody_token = int(raw_tok)
        current_request_intent_version: Optional[int] = None
        if kind == "task.result":
            # A4: Compare the worker's reported intent_version against the root request's
            # current intent_version so WorkLedger and Your Work flag stale-intent results.
            owner_row = (
                await asyncio.to_thread(work_ledger.get_task, resolved_tid)
                if resolved_tid
                else None
            )
            root_tid_for_intent = (
                (owner_row.root_task_id if owner_row is not None else None)
                or resolved_tid
                or body_task_id
            )
            custody_repo = getattr(self, "team_custody_repo", None)
            if custody_repo is not None and root_tid_for_intent and hasattr(custody_repo, "get_request_intent"):
                try:
                    intent_rec = await asyncio.to_thread(
                        custody_repo.get_request_intent,
                        self.team_id,
                        root_tid_for_intent,
                    )
                    if intent_rec is not None:
                        current_request_intent_version = max(0, int(intent_rec.version))
                except Exception:  # noqa: BLE001
                    pass
            if owner_row is not None:
                ledger_iv = max(0, int(owner_row.intent_version or 0))
                if (
                    current_request_intent_version is None
                    or ledger_iv > current_request_intent_version
                ):
                    current_request_intent_version = ledger_iv
        changes = build_ledger_effect_changes(
            kind,
            wire_dump(typed_body) if typed_body is not None else {},
            event_id=event_id,
            task_id=resolved_tid,
            direction="inbound",
            sender_agent_id=sender_agent_id,
            message_id=getattr(getattr(verified, "frame", None), "message_id", None),
            asking_custody_token=asking_custody_token,
            current_request_intent_version=current_request_intent_version,
        )
        if not changes.is_empty:
            await asyncio.to_thread(work_ledger.apply_changes, changes)

    async def _apply_outbound_registry_ledger_effect(
        self,
        kind: str,
        body: Mapping[str, Any],
        *,
        event_id: str,
        task_id: Optional[str] = None,
    ) -> None:
        """Apply an outbound Step 3 registry-driven WorkLedger effect with bounded retry (C26, C31, C36).

        Called only after the outbound wire frame has already been published (or accepted by the
        outbox), so this helper must never raise into the sender: propagating an exception after
        publish could cause a caller to retry with a fresh idempotency key and emit duplicate wire
        frames. On transient SQLite errors we retry once, then log at ERROR with full context and
        return cleanly so callers receive the real ``PublishAttemptResult``; any still-open
        ``owed_question`` wait is subsequently closed when the child finishes or is cancelled (C31).
        """

        from custom_agents.work_ledger_effects import build_ledger_effect_changes

        work_ledger = self._work_ledger()
        if work_ledger is None:
            return
        resolved_tid = await asyncio.to_thread(
            self._resolve_ledger_owner_task_id,
            work_ledger,
            task_id,
        )
        changes = build_ledger_effect_changes(
            kind,
            body,
            event_id=event_id,
            task_id=resolved_tid,
            direction="outbound",
        )
        if changes.is_empty:
            return
        last_exc: Optional[Exception] = None
        for attempt in range(2):
            try:
                await asyncio.to_thread(work_ledger.apply_changes, changes)
                return
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    await asyncio.sleep(0.05)
        self._logger.error(
            "WorkLedger outbound registry effect failed after retry; keeping published wire result "
            "without re-sending. event=agent_work_ledger_outbound_effect_failed agent_id=%s "
            "kind=%s task_id=%s event_id=%s error=%s",
            self.agent_id,
            kind,
            task_id or "-",
            event_id,
            last_exc,
        )

    async def _handle_delegated_task_result(
        self,
        delivery: DurableDelivery,
        *,
        taken_over_from_agent_id: Optional[str] = None,
    ) -> ReplayStatus:
        _ = taken_over_from_agent_id
        typed_res = delivery.verified.body
        task_id = typed_res.task_id if isinstance(typed_res, TaskResultBody) else ""
        if self._on_task_result is None:
            raise DeliveryRefused("task_unknown", task_id=task_id or None)
        answer_text_override: Optional[str] = None
        raw_answer = wire_optional(getattr(typed_res.outcome, "answer", MISSING)) if isinstance(typed_res, TaskResultBody) else None
        raw_text_file = wire_dump(raw_answer.text_file) if isinstance(raw_answer, AnswerFile) else None
        if raw_text_file is not None:
            if self._blob_store is None:
                self._logger.warning(
                    "Agent refused delegated task.result with file answer because UA1_BLOBS is unavailable. "
                    "event=agent_inbox_blob_store_unavailable agent_id=%s task_id=%s message_id=%s",
                    self.agent_id,
                    task_id or "-",
                    delivery.verified.frame.message_id,
                )
                raise DeliveryRefused("task_unknown", task_id=task_id or None)
            try:
                answer_text_override = await decode_long_text_blob(self._blob_store, raw_text_file)
            except (BlobCorrupted, BlobTooLarge, BlobDeleted, BlobNotFound) as exc:
                self._logger.warning(
                    "Agent refused delegated task.result because its answer text_file blob failed verification. "
                    "event=agent_inbox_blob_refused agent_id=%s task_id=%s message_id=%s sha256=%s error=%s",
                    self.agent_id,
                    task_id or "-",
                    delivery.verified.frame.message_id,
                    raw_text_file.get("sha256", "-"),
                    exc,
                )
                raise DeliveryRefused("task_unknown", task_id=task_id or None) from exc
        decoded = decode_delegated_task_result(
            delivery.verified,
            receiver_agent_id=self.agent_id,
            answer_text_override=answer_text_override,
        )
        if not getattr(self, "_handlers_apply_ledger_effects", False):
            await self._apply_registry_ledger_effect(
                "task.result",
                delivery.verified,
                event_id=f"task.result:{decoded.task_id}:{delivery.verified.frame.message_id}",
                task_id=None,
            )
        result_handler = self._on_task_result
        return await self._invoke_on_agent_loop(
            lambda: result_handler(decoded, delivery.verified, delivery.admission)
        )

    async def _handle_agent_task_question(
        self,
        delivery: DurableDelivery,
        *,
        taken_over_from_agent_id: Optional[str] = None,
    ) -> ReplayStatus:
        _ = taken_over_from_agent_id
        typed_q = delivery.verified.body
        task_id = typed_q.task_id if isinstance(typed_q, TaskQuestionBody) else ""
        if self._on_task_question is None:
            raise DeliveryRefused("task_unknown", task_id=task_id or None)
        decoded = decode_agent_task_question(
            delivery.verified,
            receiver_agent_id=self.agent_id,
        )
        if not getattr(self, "_handlers_apply_ledger_effects", False):
            await self._apply_registry_ledger_effect(
                "task.question",
                delivery.verified,
                event_id=f"task.question:{decoded.question_id}",
                task_id=decoded.task_id,
            )
        question_handler = self._on_task_question
        return await self._invoke_on_agent_loop(
            lambda: question_handler(decoded, delivery.verified, delivery.admission)
        )

    async def _handle_task_answer(
        self,
        delivery: DurableDelivery,
        *,
        taken_over_from_agent_id: Optional[str] = None,
    ) -> ReplayStatus:
        verified = delivery.verified
        typed_ans = verified.body
        task_id = typed_ans.task_id if isinstance(typed_ans, TaskAnswerBody) else ""
        if self._on_task_answer is None:
            raise DeliveryRefused("task_unknown", task_id=task_id or None)
        sender_is_gateway, _issuer_agent = _verified_sender_gateway_info(verified)
        if sender_is_gateway:
            authority = verified.authority
            bound_to = getattr(getattr(authority, "token", None), "bound_to", None) if authority is not None else None
            if (
                authority is None
                or getattr(bound_to, "type", None) != "root_task"
                or not str(getattr(bound_to, "id", "") or "").strip()
            ):
                self._logger.warning(
                    "Agent refused gateway task.answer without a valid root_task authority token. "
                    "event=agent_task_answer_missing_authority agent_id=%s task_id=%s message_id=%s",
                    self.agent_id,
                    task_id or "-",
                    verified.frame.message_id,
                )
                raise DeliveryRefused("not_holder", task_id=task_id or None)
        elif self._validate_task_answer is None:
            self._logger.warning(
                "Agent refused non-gateway task.answer because no agent-to-agent question validator is configured. "
                "event=agent_task_answer_not_gateway agent_id=%s task_id=%s message_id=%s "
                "issuer_runtime=%s issuer_agent=%s",
                self.agent_id,
                task_id or "-",
                verified.frame.message_id,
                verified.frame.issuer.runtime,
                verified.frame.issuer.agent or "-",
            )
            raise DeliveryRefused("not_holder", task_id=task_id or None)
        # Phase 4 Step 4 (A1, C06): Pre-turn code-only person answer return for relayed worker
        # questions. Runs AFTER gateway authority verification and BEFORE lead turn admission
        # so the answer goes directly to the subtask's live custody holder with 0 lead turns.
        from custom_agents.worker_mediation import try_forward_relayed_task_answer

        if await try_forward_relayed_task_answer(
            bridge=self,
            verified=delivery.verified,
            custody_repo=getattr(self, "team_custody_repo", None),
            sender_is_gateway=sender_is_gateway,
        ):
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)
        answer_text_override: Optional[str] = None
        raw_text_file_model = wire_optional(typed_ans.text_file) if isinstance(typed_ans, TaskAnswerBody) else None
        raw_text_file = wire_dump(raw_text_file_model) if raw_text_file_model is not None else None
        if raw_text_file is not None:
            if self._blob_store is None:
                self._logger.warning(
                    "Agent refused protocol 1 task.answer with text_file because UA1_BLOBS is unavailable. "
                    "event=agent_inbox_blob_store_unavailable agent_id=%s task_id=%s message_id=%s",
                    self.agent_id,
                    task_id or "-",
                    delivery.verified.frame.message_id,
                )
                raise DeliveryRefused("task_unknown", task_id=task_id or None)
            try:
                answer_text_override = await decode_long_text_blob(self._blob_store, raw_text_file)
            except (BlobCorrupted, BlobTooLarge, BlobDeleted, BlobNotFound) as exc:
                self._logger.warning(
                    "Agent refused protocol 1 task.answer because its text_file blob failed verification. "
                    "event=agent_inbox_blob_refused agent_id=%s task_id=%s message_id=%s sha256=%s error=%s",
                    self.agent_id,
                    task_id or "-",
                    delivery.verified.frame.message_id,
                    raw_text_file.get("sha256", "-"),
                    exc,
                )
                raise DeliveryRefused("task_unknown", task_id=task_id or None) from exc
        try:
            decoded = decode_task_answer_envelope(
                delivery.verified,
                receiver_agent_id=self.agent_id,
                person_resolver=self._person_resolver,
                taken_over_from_agent_id=taken_over_from_agent_id,
                answer_text_override=answer_text_override,
                stored_at=delivery.stored_at,
            )
        except (ValueError, UnknownPersonRefError) as exc:
            self._logger.warning(
                "Agent refused protocol 1 task.answer because its body or person could not be admitted. "
                "event=agent_task_answer_refused agent_id=%s task_id=%s message_id=%s error=%s",
                self.agent_id,
                task_id or "-",
                delivery.verified.frame.message_id,
                exc,
            )
            raise DeliveryRefused("task_unknown", task_id=task_id or None) from exc
        if self._validate_task_answer is not None:
            validator = self._validate_task_answer

            async def _run_validate() -> None:
                res = validator(verified, decoded)
                if inspect.isawaitable(res):
                    await res

            await self._invoke_on_agent_loop(_run_validate)
        # C27: Apply idempotent ledger effect AFTER validation and BEFORE handler/replay commit.
        await self._apply_registry_ledger_effect(
            "task.answer",
            delivery.verified,
            event_id=f"task.answer:{decoded.question_id}",
            task_id=decoded.task_id,
        )
        answer_handler = self._on_task_answer
        return await self._invoke_on_agent_loop(
            lambda: answer_handler(decoded, delivery.admission)
        )

    async def _handle_question_closed(
        self,
        delivery: DurableDelivery,
        *,
        taken_over_from_agent_id: Optional[str] = None,
    ) -> ReplayStatus:
        """Handle inbound ``question.closed``: validate against trusted state, update WorkLedger, and wake waiting asker (A2, C22)."""

        from custom_agents.work_ledger import LABEL_KIND_QUESTION

        verified = delivery.verified
        decoded = decode_question_closed(verified)
        from custom_agents.worker_mediation import try_propagate_relayed_question_closed

        if await try_propagate_relayed_question_closed(
            bridge=self,
            decoded_closed=decoded,
            custody_repo=getattr(self, "team_custody_repo", None),
        ):
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)
        if self._on_question_closed is not None:
            closed_handler = self._on_question_closed
            return await self._invoke_on_agent_loop(
                lambda: closed_handler(
                    decoded,
                    verified,
                    delivery.admission,
                    taken_over_from_agent_id,
                )
            )
        should_wake = True
        if self._validate_question_closed is not None:
            validator = self._validate_question_closed

            async def _run_validate() -> bool:
                res = validator(verified, decoded)
                if inspect.isawaitable(res):
                    res = await res
                return bool(res)

            should_wake = await self._invoke_on_agent_loop(_run_validate)

        # F5: Ignore stale or already-answered question.closed frames BEFORE mutating
        # waits or appending ledger events so a late close never overwrites answered state.
        if not should_wake:
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)

        work_ledger = self._work_ledger()
        question_label: Optional[str] = None
        original_question: Optional[str] = None
        if work_ledger is not None:
            try:
                q_row = await asyncio.to_thread(
                    work_ledger.get_label_by_record_id,
                    label_kind=LABEL_KIND_QUESTION,
                    record_id=decoded.question_id,
                    task_id=decoded.task_id,
                )
                if q_row is not None:
                    question_label = q_row.label
                    original_question = q_row.summary or None
            except Exception as exc:
                self._logger.warning(
                    "WorkLedger lookup failed while handling question.closed. "
                    "event=agent_question_closed_ledger_failed agent_id=%s task_id=%s question_id=%s error=%s",
                    self.agent_id,
                    decoded.task_id,
                    decoded.question_id,
                    exc,
                )
        await self._apply_registry_ledger_effect(
            "question.closed",
            verified,
            event_id=f"question.closed:{decoded.question_id}",
            task_id=decoded.task_id,
        )
        if self._on_task_answer is None:
            return await asyncio.to_thread(self._replay_ledger.record_standalone, delivery.admission)
        fenced_summary = render_question_closed_summary(
            question_id=decoded.question_id,
            reason=decoded.reason,
            question_label=question_label,
            original_question=original_question,
        )
        sender_id = decoded.sender_agent_id or decoded.sender_runtime_id
        verified_issuer_kind = (
            "gateway"
            if decoded.sender_kind == "gateway"
            else ("agent" if decoded.sender_agent_id else None)
        )
        query = TaskQuery(
            task_query_id=decoded.question_id,
            query_type=MessageMetaType.RESPONSE,
            message=fenced_summary,
            parent_task_id=decoded.task_id,
        )
        envelope = MessageEnvelope(
            msg_content=query,
            msg_header=MessageHeader(
                message_id=verified.frame.message_id,
                idempotency_key=verified.frame.idempotency_key,
                from_agent_id=sender_id,
                to_routing_path=self.agent_id,
                agent_signature="",
                stored_at=delivery.stored_at,
                verified_issuer_kind=verified_issuer_kind,
            ),
            msg_meta=MessageMeta(
                from_agent_name=sender_id,
                requester_type=RequesterType.AGENT_REQUESTER,
                is_response_requested=True,
                gateway_context=GatewayContext(delivery_mode=DELIVERY_MODE_INTERACTIVE),
            ),
        )
        synth_answer = DecodedProtocol1TaskAnswer(
            envelope=envelope,
            question_id=decoded.question_id,
            task_id=decoded.task_id,
            text=fenced_summary,
            selected_choice_ids=(),
            decision=decoded.reason,
            text_file=None,
            attachments=(),
            person_ref=None,
            canonical_user_id=None,
            taken_over_from_agent_id=taken_over_from_agent_id,
            stored_at=delivery.stored_at,
        )
        answer_handler = self._on_task_answer
        return await self._invoke_on_agent_loop(
            lambda: answer_handler(synth_answer, delivery.admission)
        )

    async def _handle_credential_form_result(
        self,
        delivery: DurableDelivery,
        *,
        taken_over_from_agent_id: Optional[str] = None,
    ) -> ReplayStatus:
        verified = delivery.verified
        typed_cfr = verified.body
        task_id = typed_cfr.task_id if isinstance(typed_cfr, CredentialFormResultBody) else ""
        sender_is_gateway, _ = _verified_sender_gateway_info(verified)
        if not sender_is_gateway:
            self._logger.warning(
                "Agent refused credential.form.result from non-gateway sender. "
                "event=agent_credential_form_result_not_gateway agent_id=%s task_id=%s message_id=%s "
                "issuer_runtime=%s issuer_agent=%s",
                self.agent_id,
                task_id or "-",
                verified.frame.message_id,
                verified.frame.issuer.runtime,
                verified.frame.issuer.agent or "-",
            )
            raise DeliveryRefused("not_holder", task_id=task_id or None)
        if self._agent_role == "worker" or self._on_credential_form_result is None:
            self._logger.warning(
                "Agent refused credential.form.result because this agent is not a team lead holder (F9). "
                "event=agent_credential_form_result_not_lead agent_id=%s agent_role=%s task_id=%s message_id=%s",
                self.agent_id,
                self._agent_role or "-",
                task_id or "-",
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=task_id or None)
        try:
            decoded = decode_credential_form_result_envelope(
                verified,
                receiver_agent_id=self.agent_id,
                taken_over_from_agent_id=taken_over_from_agent_id,
                stored_at=delivery.stored_at,
            )
        except ValueError as exc:
            self._logger.warning(
                "Agent refused protocol 1 credential.form.result because its body could not be decoded. "
                "event=agent_credential_form_result_refused agent_id=%s task_id=%s message_id=%s error=%s",
                self.agent_id,
                task_id or "-",
                verified.frame.message_id,
                exc,
            )
            raise DeliveryRefused("task_unknown", task_id=task_id or None) from exc
        form_handler = self._on_credential_form_result
        status = await self._invoke_on_agent_loop(
            lambda: form_handler(decoded, delivery.admission)
        )
        work_ledger = self._work_ledger()
        if work_ledger is not None:
            try:
                await asyncio.to_thread(
                    work_ledger.close_credential_form_wait,
                    form_id=decoded.form_id,
                    status=decoded.status,
                )
            except Exception as exc:  # noqa: BLE001
                self._logger.warning(
                    "Could not close lead credential form wait in WorkLedger. "
                    "event=agent_credential_form_wait_close_failed agent_id=%s form_id=%s error=%s",
                    self.agent_id,
                    decoded.form_id,
                    exc,
                )
        return status

    async def _handle_tool_setup_result(
        self,
        delivery: DurableDelivery,
        *,
        taken_over_from_agent_id: Optional[str] = None,
    ) -> ReplayStatus:
        verified = delivery.verified
        typed_tsr = verified.body
        task_id = typed_tsr.task_id if isinstance(typed_tsr, ToolSetupResultBody) else ""
        sender_is_gateway, _ = _verified_sender_gateway_info(verified)
        if not sender_is_gateway:
            self._logger.warning(
                "Agent refused tool.setup.result from non-gateway sender. "
                "event=agent_tool_setup_result_not_gateway agent_id=%s task_id=%s message_id=%s "
                "issuer_runtime=%s issuer_agent=%s",
                self.agent_id,
                task_id or "-",
                verified.frame.message_id,
                verified.frame.issuer.runtime,
                verified.frame.issuer.agent or "-",
            )
            raise DeliveryRefused("not_holder", task_id=task_id or None)
        if self._agent_role == "worker" or self._on_tool_setup_result is None:
            self._logger.warning(
                "Agent refused tool.setup.result because this agent is not a team lead holder (F9). "
                "event=agent_tool_setup_result_not_lead agent_id=%s agent_role=%s task_id=%s message_id=%s",
                self.agent_id,
                self._agent_role or "-",
                task_id or "-",
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=task_id or None)
        try:
            decoded = decode_tool_setup_result_envelope(
                verified,
                receiver_agent_id=self.agent_id,
                taken_over_from_agent_id=taken_over_from_agent_id,
                stored_at=delivery.stored_at,
            )
        except ValueError as exc:
            self._logger.warning(
                "Agent refused protocol 1 tool.setup.result because its body could not be decoded. "
                "event=agent_tool_setup_result_refused agent_id=%s task_id=%s message_id=%s error=%s",
                self.agent_id,
                task_id or "-",
                verified.frame.message_id,
                exc,
            )
            raise DeliveryRefused("task_unknown", task_id=task_id or None) from exc
        setup_handler = self._on_tool_setup_result
        return await self._invoke_on_agent_loop(
            lambda: setup_handler(decoded, delivery.admission)
        )

    async def _upload_result_artifacts(
        self,
        raw_attachments: Sequence[UserNotificationAttachment],
        *,
        authority: Optional[Mapping[str, Any]],
        schedule_run: Any = None,
        blob_owner: Optional[BlobOwner] = None,
        person_id: Optional[str],
    ) -> list[dict[str, Any]]:
        if not raw_attachments:
            return []
        if self._blob_store is None:
            raise RuntimeError(
                "Sending task.result artifacts on protocol 1 requires UA1_BLOBS, "
                "which is not configured on this agent host."
            )
        if self._outgoing_attachment_loader is None:
            raise RuntimeError(
                "Sending task.result artifacts on protocol 1 requires an outgoing attachment loader."
            )
        from id_generation import new_id

        owner = blob_owner or blob_owner_from_authority(
            authority,
            schedule_run=schedule_run,
            fallback_agent_id=self.agent_id,
        )
        encoded: list[dict[str, Any]] = []
        for item in raw_attachments:
            data, filename, content_type, kind = await asyncio.to_thread(
                self._outgoing_attachment_loader,
                item,
                person_id,
            )
            media_type = validate_protocol1_media_type(content_type)
            blob_ref = await self._blob_store.put(
                data,
                media_type=media_type,
                owner=owner,
                name=normalize_blob_name(filename, fallback="artifact"),
            )
            resolved_kind = kind if kind in {"image", "document", "audio", "video", "other"} else (
                "image" if media_type.startswith("image/") else (
                    "audio" if media_type.startswith("audio/") else (
                        "video" if media_type.startswith("video/") else "document"
                    )
                )
            )
            artifact: dict[str, Any] = {
                "attachment_id": new_id("att"),
                "blob": {
                    "sha256": str(blob_ref["sha256"]),
                    "size": int(blob_ref["size"]),
                    "media_type": media_type,
                    "name": normalize_blob_name(str(blob_ref.get("name") or filename), fallback="artifact"),
                },
                "kind": resolved_kind,
            }
            if item.caption and str(item.caption).strip():
                artifact["caption"] = str(item.caption).strip()[:1000]
            encoded.append(artifact)
        return encoded

    async def send_task_result(
        self,
        *,
        task: Task,
        reply_edge: str,
        delivery_ref: str,
        conversation_id: Optional[str] = None,
        custody_version: int = 1,
        sequence: int = 1,
        summary: Optional[str] = None,
        answer_text_blob: Optional[Mapping[str, Any]] = None,
        artifacts: Sequence[Mapping[str, Any]] = (),
        missing: Optional[str] = None,
        cancel_reason: str = "stopped",
        pause_trigger: str = "provider_overloaded",
        pause_detail: Optional[str] = None,
        failure_category: str = "error",
        authority: Optional[Mapping[str, Any]] = None,
        schedule_run: Any = None,
        blob_owner: Optional[BlobOwner] = None,
        person_id: Optional[str] = None,
        intent_version: Optional[int] = None,
        steering_seen: Optional[str] = None,
        assumptions: Sequence[Mapping[str, Any]] = (),
        coordination: Sequence[Mapping[str, Any]] = (),
    ) -> PublishAttemptResult:
        """Sign once with this agent's session, enqueue (copy-first to ``work.team``), and publish ``task.result``."""

        if not reply_edge or not reply_edge.strip():
            raise ValueError("send_task_result requires a non-empty reply_edge")
        custody_token = max(1, int(custody_version))
        seq = max(1, int(sequence))
        state = _latest_progress_state(task)
        resolved_assumptions: Sequence[Mapping[str, Any]] = assumptions
        if not resolved_assumptions:
            ledger = self._work_ledger()
            row = ledger.get_task(task.task_id) if ledger is not None else None
            if row is not None and row.assumptions:
                resolved_assumptions = row.assumptions

        async def _build_entry() -> IdempotentOutboxEntry:
            identity = self._identity_provider()
            resolved_answer_blob = answer_text_blob
            resolved_artifacts: Sequence[Mapping[str, Any]] = artifacts
            if state in {ProgressState.COMPLETED, ProgressState.PARTIAL}:
                if isinstance(task.answer, TaskAnswer):
                    if resolved_answer_blob is None and isinstance(task.answer.forwarded_text_file, Mapping):
                        resolved_answer_blob = dict(task.answer.forwarded_text_file)
                    if not resolved_artifacts and task.answer.forwarded_artifacts:
                        resolved_artifacts = [dict(item) for item in task.answer.forwarded_artifacts]
                if (
                    not resolved_artifacts
                    and isinstance(task.answer, TaskAnswer)
                    and task.answer.attachments
                ):
                    resolved_artifacts = await self._upload_result_artifacts(
                        task.answer.attachments,
                        authority=authority,
                        schedule_run=schedule_run,
                        blob_owner=blob_owner,
                        person_id=person_id,
                    )
                if resolved_answer_blob is None:
                    raw_answer = _answer_text_from_task(task).strip()
                    if needs_answer_text_blob(raw_answer, attachments=resolved_artifacts):
                        owner = blob_owner or blob_owner_from_authority(
                            authority,
                            schedule_run=schedule_run,
                            fallback_agent_id=self.agent_id,
                        )
                        resolved_answer_blob = await encode_long_text_blob(
                            self._blob_store,
                            raw_answer,
                            owner=owner,
                            name="answer.txt",
                        )
            body = build_task_result_body(
                task=task,
                delivery_ref=delivery_ref,
                conversation_id=conversation_id,
                custody_version=custody_token,
                sequence=seq,
                summary=summary,
                answer_text_blob=resolved_answer_blob,
                artifacts=resolved_artifacts,
                missing=missing,
                cancel_reason=cancel_reason,
                pause_trigger=pause_trigger,
                pause_detail=pause_detail,
                failure_category=failure_category,
                require_delivery_ref=True,
                intent_version=intent_version,
                steering_seen=steering_seen,
                assumptions=resolved_assumptions,
                coordination=coordination,
            )
            audience = {
                "installation": identity.installation,
                "team": self.team_id,
                "target": "edge",
                "id": reply_edge.strip(),
            }
            return IdempotentOutboxEntry(
                team=self.team_id,
                body=body,
                audience=audience,
                agent=self.agent_id,
                correlation={
                    "task_id": task.task_id,
                    "agent_id": self.agent_id,
                    "reply_edge": reply_edge.strip(),
                },
            )

        if state != ProgressState.PAUSED:
            idem_key = idempotency_key("task.result", task.task_id, self.agent_id, custody_token, seq)
            return await self._publish_or_enqueue_idempotent_checked(
                kind="task.result",
                idempotency_key=idem_key,
                build_entry=_build_entry,
                authority=authority,
                schedule_run=schedule_run,
            )
        built = await _build_entry()
        return await self._enqueue_and_publish_checked(
            kind="task.result",
            team=built.team,
            body=built.body,
            audience=built.audience,
            agent=built.agent,
            correlation=built.correlation,
            authority=authority,
            schedule_run=schedule_run,
        )

    async def send_task_question(
        self,
        *,
        query: TaskQuery,
        reply_edge: str,
        delivery_ref: str,
        task_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        sequence: int = 1,
        relays_question_id: Optional[str] = None,
        raw_purpose: Optional[Mapping[str, Any]] = None,
        deadline: Optional[str] = None,
    ) -> PublishAttemptResult:
        """Sign once with this agent's session, enqueue, and publish ``task.question`` to ``reply_edge``."""

        if not reply_edge or not reply_edge.strip():
            raise ValueError("send_task_question requires a non-empty reply_edge")
        identity = self._identity_provider()
        body = build_task_question_body(
            query=query,
            task_id=task_id,
            delivery_ref=delivery_ref,
            conversation_id=conversation_id,
            sequence=sequence,
            can_answer="person",
            require_delivery_ref=True,
            relays_question_id=relays_question_id,
            raw_purpose=raw_purpose,
            deadline=deadline,
        )
        audience = {
            "installation": identity.installation,
            "team": self.team_id,
            "target": "edge",
            "id": reply_edge.strip(),
        }
        result = await self._enqueue_and_publish_checked(
            kind="task.question",
            team=self.team_id,
            body=body,
            audience=audience,
            agent=self.agent_id,
            correlation={
                "question_id": query.task_query_id,
                "task_id": body["task_id"],
                "agent_id": self.agent_id,
                "reply_edge": reply_edge.strip(),
            },
        )
        await self._apply_outbound_registry_ledger_effect(
            "task.question",
            body,
            event_id=f"task.question:out:{query.task_query_id}",
            task_id=body["task_id"],
        )
        return result

    async def _upload_notify_attachments(
        self,
        raw_attachments: Sequence[UserNotificationAttachment],
        *,
        authority: Optional[Mapping[str, Any]],
        schedule_run: Any = None,
        blob_owner: Optional[BlobOwner] = None,
        person_id: Optional[str],
    ) -> list[dict[str, Any]]:
        if not raw_attachments:
            return []
        if self._blob_store is None:
            raise RuntimeError(
                "Sending person.notify attachments on protocol 1 requires UA1_BLOBS, "
                "which is not configured on this agent host."
            )
        if self._outgoing_attachment_loader is None:
            raise RuntimeError(
                "Sending person.notify attachments on protocol 1 requires an outgoing attachment loader."
            )
        owner = blob_owner or blob_owner_from_authority(
            authority,
            schedule_run=schedule_run,
            fallback_agent_id=self.agent_id,
        )
        encoded: list[dict[str, Any]] = []
        for item in raw_attachments:
            data, filename, content_type, kind = await asyncio.to_thread(
                self._outgoing_attachment_loader,
                item,
                person_id,
            )
            blob_ref = await self._blob_store.put(
                data,
                media_type=validate_protocol1_media_type(content_type),
                owner=owner,
                name=normalize_blob_name(filename, fallback="attachment"),
            )
            encoded.append(
                encode_protocol1_notify_attachment(
                    blob_ref,
                    kind=kind,
                    caption=item.caption,
                )
            )
        return encoded

    async def send_person_notify(
        self,
        *,
        notification: UserNotification,
        reply_edge: str,
        delivery_ref: Optional[str] = None,
        for_administrators: bool = False,
        conversation_id: Optional[str] = None,
        attachments: Sequence[Mapping[str, Any]] = (),
        authority: Optional[Mapping[str, Any]] = None,
        schedule_run: Any = None,
        blob_owner: Optional[BlobOwner] = None,
        person_id: Optional[str] = None,
        notice_id: Optional[str] = None,
    ) -> PublishAttemptResult:
        """Sign once with this agent's session, enqueue, and publish ``person.notify`` to ``reply_edge``."""

        if not reply_edge or not reply_edge.strip():
            raise ValueError("send_person_notify requires a non-empty reply_edge")
        identity = self._identity_provider()
        audience = {
            "installation": identity.installation,
            "team": self.team_id,
            "target": "edge",
            "id": reply_edge.strip(),
        }
        # F3: Map local plan-step / isolated-recovery task IDs to their owning task ID before
        # building the wire person.notify body so Gateway Layer 3 sees the real scheduled root task
        # matching UA1_TEAM_VIEW_<team> and authority.bound_to.id.
        from custom_agents.protocol1_routing import resolve_local_execution_task_id

        wire_task_id = resolve_local_execution_task_id(
            notification.source_task_id,
            task_info_lookup=self._task_info_lookup,
        )
        wire_notification = (
            notification.model_copy(update={"source_task_id": wire_task_id})
            if wire_task_id and wire_task_id != notification.source_task_id
            else notification
        )

        # Enforce Layer 2 topology before uploading attachments or validating delivery_ref:
        # delegated worker tasks carry no delivery_ref, so checking topology first guarantees
        # notify_user receives TopologyEdgeNotAllowedError instead of a wire delivery_ref ValueError
        # and avoids uploading unused attachment blobs on refused sends.
        precheck_body: dict[str, Any] = {}
        if wire_task_id:
            precheck_body["task_id"] = wire_task_id
        if for_administrators:
            precheck_body["recipient"] = {"type": "administrators"}
        routing_ctx = await self._enforce_outbound_before_publish_async(
            kind="person.notify",
            body=precheck_body,
            audience=audience,
            agent=self.agent_id,
            correlation={
                "task_id": wire_task_id,
                "agent_id": self.agent_id,
                "reply_edge": reply_edge.strip(),
            },
            authority=authority,
            schedule_run=schedule_run,
        )
        wire_attachments: Sequence[Mapping[str, Any]] = attachments
        if not wire_attachments and wire_notification.attachments:
            wire_attachments = await self._upload_notify_attachments(
                wire_notification.attachments,
                authority=authority,
                schedule_run=schedule_run,
                blob_owner=blob_owner,
                person_id=person_id,
            )
        body = build_person_notify_body(
            notification=wire_notification,
            delivery_ref=delivery_ref,
            for_administrators=for_administrators,
            conversation_id=conversation_id,
            attachments=wire_attachments,
            notice_id=notice_id,
        )
        return await self._enqueue_and_publish_checked(
            kind="person.notify",
            team=self.team_id,
            body=body,
            audience=audience,
            agent=self.agent_id,
            authority=authority,
            schedule_run=schedule_run,
            routing_context=routing_ctx,
            correlation={
                "notice_id": body["notice_id"],
                "task_id": wire_task_id,
                "agent_id": self.agent_id,
                "reply_edge": reply_edge.strip(),
            },
        )

    @staticmethod
    def _resolve_root_task_from_authority(
        authority: Mapping[str, Any],
        *,
        explicit_root_task_id: Optional[str],
        kind: str,
    ) -> str:
        if not isinstance(authority, Mapping):
            raise ValueError(f"{kind} requires a root_task authority token")
        bound_to = authority.get("bound_to")
        if not isinstance(bound_to, Mapping) or bound_to.get("type") != "root_task":
            raise ValueError(f"{kind} authority token must be bound to root_task")
        token_root = str(bound_to.get("id") or "").strip()
        if not token_root:
            raise ValueError(f"{kind} authority token is missing bound_to.id")
        if explicit_root_task_id and explicit_root_task_id.strip() and explicit_root_task_id.strip() != token_root:
            raise ValueError(
                f"{kind} root_task_id {explicit_root_task_id!r} disagrees with authority bound_to.id {token_root!r}"
            )
        return token_root

    async def send_credential_form_request(
        self,
        *,
        request: SecureCredentialCollectionRequest | SignupAutomationRequest,
        reply_edge: str,
        delivery_ref: str,
        authority: Mapping[str, Any],
        task_id: Optional[str] = None,
        root_task_id: Optional[str] = None,
        schedule_run: Any = None,
        blob_owner: Optional[BlobOwner] = None,
    ) -> PublishAttemptResult:
        """Sign once with this agent's session, upload any ``template_variant`` to ``UA1_BLOBS``, and publish ``credential.form.request``."""

        if not reply_edge or not reply_edge.strip():
            raise ValueError("send_credential_form_request requires a non-empty reply_edge")
        resolved_root = self._resolve_root_task_from_authority(
            authority,
            explicit_root_task_id=root_task_id,
            kind="credential.form.request",
        )
        # Resolve host identity and validate all non-blob fields before uploading any
        # template_variant object to UA1_BLOBS so validation/identity errors never orphan blobs (F18 / FA-5).
        identity = self._identity_provider()
        collection = (
            signup_request_to_credential_collection_request(request)
            if isinstance(request, SignupAutomationRequest)
            else request
        )
        body = _build_credential_form_request_base_body(
            collection=collection,
            root_task_id=resolved_root,
            delivery_ref=delivery_ref,
            task_id=task_id,
            require_delivery_ref=True,
        )
        CredentialFormRequestBodyAdapter.validate_python(body)
        template_variant_blob: Optional[dict[str, Any]] = None
        if collection.template_variant is not None:
            if self._blob_store is None:
                raise RuntimeError(
                    "Sending credential.form.request with template_variant requires UA1_BLOBS, "
                    "which is not configured on this agent host."
                )
            owner = blob_owner or blob_owner_from_authority(
                authority,
                schedule_run=schedule_run,
                fallback_agent_id=self.agent_id,
            )
            template_variant_blob = await encode_template_variant_blob(
                self._blob_store,
                collection.template_variant.template,
                owner=owner,
            )
            _attach_template_variant_to_body(
                body,
                collection=collection,
                template_variant_blob=template_variant_blob,
            )
        audience = {
            "installation": identity.installation,
            "team": self.team_id,
            "target": "edge",
            "id": reply_edge.strip(),
        }
        publish_result = await self._enqueue_and_publish_checked(
            kind="credential.form.request",
            team=self.team_id,
            body=body,
            audience=audience,
            agent=self.agent_id,
            authority=authority,
            correlation={
                "form_id": body["form_id"],
                "task_id": body["task_id"],
                "root_task_id": resolved_root,
                "agent_id": self.agent_id,
                "reply_edge": reply_edge.strip(),
            },
        )
        work_ledger = self._work_ledger()
        if work_ledger is not None and not publish_result.expired:
            from datetime import timedelta as _timedelta, timezone as _timezone
            from custom_agents.work_ledger import DEFAULT_CREDENTIAL_FORM_WAIT_SECONDS
            from custom_messages.wire.kinds import KINDS as _KINDS

            raw_payload = authority.get("payload")
            auth_payload: Mapping[str, Any] = raw_payload if isinstance(raw_payload, Mapping) else {}
            person_ref = str(
                auth_payload.get("person")
                or auth_payload.get("person_ref")
                or auth_payload.get("sub")
                or auth_payload.get("person_id")
                or authority.get("person")
                or authority.get("person_ref")
                or authority.get("sub")
                or authority.get("person_id")
                or ""
            ).strip()
            kind_spec = _KINDS.get("credential.form.request")
            max_expiry = (
                int(kind_spec.expiry_seconds)
                if kind_spec and kind_spec.expiry_seconds
                else DEFAULT_CREDENTIAL_FORM_WAIT_SECONDS
            )
            wait_ttl = min(DEFAULT_CREDENTIAL_FORM_WAIT_SECONDS, max_expiry)
            deadline_at = format_timestamp(
                datetime.now(_timezone.utc) + _timedelta(seconds=wait_ttl)
            )
            try:
                await asyncio.to_thread(
                    work_ledger.record_credential_form_wait,
                    task_id=resolved_root,
                    form_id=str(body["form_id"]),
                    credential_key=collection.credential_key,
                    service_name=collection.service_name,
                    person_id=person_ref,
                    flow=collection.flow,
                    deadline_at=deadline_at,
                )
            except Exception as exc:  # noqa: BLE001
                self._logger.warning(
                    "Could not record lead credential form wait in WorkLedger after enqueue. "
                    "event=agent_credential_form_wait_record_failed agent_id=%s form_id=%s error=%s",
                    self.agent_id,
                    body["form_id"],
                    exc,
                )
        return publish_result

    async def send_tool_setup_request(
        self,
        *,
        request: ToolSetupRequestV1,
        reply_edge: str,
        delivery_ref: str,
        authority: Mapping[str, Any],
        task_id: Optional[str] = None,
        root_task_id: Optional[str] = None,
    ) -> PublishAttemptResult:
        """Sign once with this agent's session, enqueue, and publish ``tool.setup.request`` to ``reply_edge``."""

        if not reply_edge or not reply_edge.strip():
            raise ValueError("send_tool_setup_request requires a non-empty reply_edge")
        resolved_root = self._resolve_root_task_from_authority(
            authority,
            explicit_root_task_id=root_task_id,
            kind="tool.setup.request",
        )
        body = build_tool_setup_request_body(
            request=request,
            root_task_id=resolved_root,
            delivery_ref=delivery_ref,
            task_id=task_id,
            require_delivery_ref=True,
        )
        identity = self._identity_provider()
        audience = {
            "installation": identity.installation,
            "team": self.team_id,
            "target": "edge",
            "id": reply_edge.strip(),
        }
        return await self._enqueue_and_publish_checked(
            kind="tool.setup.request",
            team=self.team_id,
            body=body,
            audience=audience,
            agent=self.agent_id,
            authority=authority,
            correlation={
                "setup_request_id": body["setup_request_id"],
                "task_id": body["task_id"],
                "root_task_id": resolved_root,
                "agent_id": self.agent_id,
                "reply_edge": reply_edge.strip(),
            },
        )

    def _encode_task_attachments(
        self,
        raw_attachments: Sequence[UserTaskAttachment],
    ) -> list[dict[str, Any]]:
        encoded: list[dict[str, Any]] = []
        for item in raw_attachments:
            blob_ref = item.blob_ref() or item.to_blob_attachment().blob_ref()
            if blob_ref is None:
                raise ValueError(
                    f"Task attachment {item.attachment_id!r} has no valid protocol 1 UA1_BLOBS reference."
                )
            encoded.append(encode_protocol1_attachment(item, blob_ref))
        return encoded

    async def send_delegated_task_request(
        self,
        *,
        task: Task,
        target_kind: str,
        target_id: str,
        root_task_id: str,
        origin: str = "delegation",
        reply_target: str = "agent",
        reply_id: Optional[str] = None,
        authority: Optional[Mapping[str, Any]] = None,
        parent_task_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        follows_task_id: Optional[str] = None,
        objective_id: Optional[str] = None,
        delivery_ref: Optional[str] = None,
        delivery_mode: Optional[str] = None,
        time_zone: Optional[str] = None,
        parallel_thread: bool = False,
        reassignment_notice: Optional[TaskRedispatchNoticeV1] = None,
        attachments: Sequence[Mapping[str, Any]] = (),
        root_request_blob_ref: Optional[Mapping[str, Any]] = None,
        decisions_ahead: Sequence[Mapping[str, Any]] = (),
        intent_version: Optional[int] = None,
        intent_text: Optional[str] = None,
        deadline_at: Optional[datetime | str] = None,
        deadline_rule: Optional[str] = None,
        expected_offline_until: Optional[datetime | str] = None,
        schedule_run: Any = None,
        blob_owner: Optional[BlobOwner] = None,
        person_id: Optional[str] = None,
        lifetime_seconds: Optional[int] = None,
        deduplicate_unsent: bool = False,
    ) -> PublishAttemptResult:
        """Sign once and enqueue a delegated ``task.request`` to a named agent or worker pool.

        Pool primaries carry NO authority token (Decision 43); the verified ``authority``
        token travels only on the ``work.team`` copy via ``copy_authority`` and returns
        exclusively to the winning claimant on ``custody.confirmed``.
        """

        if target_kind not in {"agent", "pool"}:
            raise ValueError(f"Delegated task.request target_kind must be 'agent' or 'pool', got {target_kind!r}")
        cleaned_target_id = str(target_id or "").strip()
        if not cleaned_target_id:
            raise ValueError("send_delegated_task_request requires a non-empty target_id")
        resolved_reply_id = str(reply_id or self.agent_id).strip()
        resolved_attachments = (
            [dict(item) for item in attachments]
            if attachments
            else self._encode_task_attachments(task.attachments or ())
        )
        raw_instructions = str(task.problem_statement or "")
        inline_replied: Any
        if origin == "delegation":
            # C05: Never encode oversized lead delegation instructions into work.root_request
            # or silently truncate them; propagate the original work.root_request untouched.
            from custom_transport.protocol1.work_blobs import needs_root_request_blob

            if len(raw_instructions) > _LONG_TEXT_MAX or needs_root_request_blob(
                raw_instructions,
                task.replied_message,
                attachments=resolved_attachments,
            ):
                raise ValueError(
                    f"Delegated task.request instructions ({len(raw_instructions)} chars) exceed the inline frame budget "
                    f"(max {_LONG_TEXT_MAX} chars / inline JSON byte limit); "
                    "pass large content by reference via attachment_ids (A<n>) or blob refs instead."
                )
            inline_instructions = raw_instructions
            inline_replied = (
                task.replied_message.model_dump(mode="json", exclude_none=True)
                if task.replied_message is not None and hasattr(task.replied_message, "model_dump")
                else (dict(task.replied_message) if isinstance(task.replied_message, Mapping) else None)
            )
            effective_root_blob = dict(root_request_blob_ref) if isinstance(root_request_blob_ref, Mapping) else None
        elif isinstance(root_request_blob_ref, Mapping):
            inline_instructions = raw_instructions
            inline_replied = (
                task.replied_message.model_dump(mode="json", exclude_none=True)
                if task.replied_message is not None and hasattr(task.replied_message, "model_dump")
                else (dict(task.replied_message) if isinstance(task.replied_message, Mapping) else None)
            )
            effective_root_blob = dict(root_request_blob_ref)
        else:
            owner = blob_owner or blob_owner_from_authority(
                authority,
                schedule_run=schedule_run,
                fallback_agent_id=self.agent_id,
            )
            encoded_root = await encode_root_request_text(
                self._blob_store,
                owner=owner,
                instructions=raw_instructions,
                replied_message=task.replied_message,
                attachments=resolved_attachments,
            )
            inline_instructions = encoded_root.instructions
            inline_replied = encoded_root.replied_message
            effective_root_blob = encoded_root.root_request_blob
        body = build_delegated_task_request_body(
            task_id=task.task_id,
            target_kind=target_kind,
            target_id=cleaned_target_id,
            instructions=inline_instructions,
            root_task_id=root_task_id,
            origin=origin,
            reply_target=reply_target,
            reply_id=resolved_reply_id,
            parent_task_id=parent_task_id if parent_task_id is not None else task.parent_task_id,
            conversation_id=conversation_id,
            follows_task_id=follows_task_id,
            objective_id=objective_id,
            delivery_ref=delivery_ref,
            delivery_mode=delivery_mode,
            time_zone=time_zone,
            root_request_blob_ref=effective_root_blob,
            replied_message=inline_replied,
            attachments=resolved_attachments,
            reassignment=reassignment_notice,
            decisions_ahead=decisions_ahead,
            intent_version=intent_version,
            intent_text=intent_text,
            deadline_at=deadline_at,
            deadline_rule=deadline_rule,
            expected_offline_until=expected_offline_until,
        )
        # C03: Persist requester-set deadline and expected_offline_until onto the S<n> stand-in.
        resolved_parent_tid = parent_task_id if parent_task_id is not None else task.parent_task_id
        if resolved_parent_tid:
            standin_ledger = self._work_ledger()
            if standin_ledger is not None:
                standin_meta: dict[str, Any] = {
                    "delegated_at": format_timestamp(self._clock()),
                }
                wire_deadline = body.get("work", {}).get("deadline")
                if isinstance(wire_deadline, Mapping):
                    standin_meta["deadline_at"] = str(wire_deadline["at"])
                    standin_meta["deadline_rule"] = str(wire_deadline["rule"])
                wire_offline = body.get("work", {}).get("expected_offline_until")
                if isinstance(wire_offline, str) and wire_offline.strip():
                    standin_meta["expected_offline_until"] = wire_offline.strip()
                try:
                    from storage.work_ledger_sql import (
                        LABEL_KIND_SUBTASK,
                        WorkLedgerChanges,
                        WorkLedgerLabelStateUpdate,
                    )

                    await asyncio.to_thread(
                        standin_ledger.apply_changes,
                        WorkLedgerChanges(
                            label_updates=(
                                WorkLedgerLabelStateUpdate(
                                    task_id=str(resolved_parent_tid),
                                    label_kind=LABEL_KIND_SUBTASK,
                                    record_id=task.task_id,
                                    state=None,
                                    metadata_patch=standin_meta,
                                ),
                            )
                        ),
                    )
                except Exception as exc:  # noqa: BLE001
                    self._logger.warning(
                        "[%s] Failed to persist stand-in deadline metadata on delegation send. "
                        "event=standin_deadline_metadata_sync_failed task_id=%s subtask_id=%s error=%s",
                        self.agent_id,
                        resolved_parent_tid,
                        task.task_id,
                        exc,
                    )
        identity = self._identity_provider()
        audience = {
            "installation": identity.installation,
            "team": self.team_id,
            "target": target_kind,
            "id": cleaned_target_id,
        }
        # Decision 43: pool primary frames carry NO authority token; copy_authority puts it on work.team only.
        primary_authority = None if target_kind == "pool" else authority
        copy_authority = authority if target_kind == "pool" else None
        return await self._enqueue_and_publish_checked(
            kind="task.request",
            team=self.team_id,
            body=body,
            audience=audience,
            agent=self.agent_id,
            authority=primary_authority,
            copy_authority=copy_authority,
            lifetime_seconds=lifetime_seconds,
            correlation={
                "task_id": task.task_id,
                "parent_task_id": parent_task_id if parent_task_id is not None else task.parent_task_id,
                "root_task_id": root_task_id,
                "agent_id": self.agent_id,
                "target_kind": target_kind,
                "target_id": cleaned_target_id,
            },
            deduplicate_unsent=deduplicate_unsent,
        )

    async def send_delegated_task_result(
        self,
        *,
        task: Task,
        requester_agent_id: str,
        conversation_id: Optional[str] = None,
        custody_version: int = 1,
        sequence: int = 1,
        summary: Optional[str] = None,
        answer_text_blob: Optional[Mapping[str, Any]] = None,
        artifacts: Sequence[Mapping[str, Any]] = (),
        missing: Optional[str] = None,
        cancel_reason: str = "stopped",
        pause_trigger: str = "provider_overloaded",
        pause_detail: Optional[str] = None,
        failure_category: str = "error",
        authority: Optional[Mapping[str, Any]] = None,
        schedule_run: Any = None,
        blob_owner: Optional[BlobOwner] = None,
        person_id: Optional[str] = None,
        intent_version: Optional[int] = None,
        steering_seen: Optional[str] = None,
        assumptions: Sequence[Mapping[str, Any]] = (),
        coordination: Sequence[Mapping[str, Any]] = (),
    ) -> PublishAttemptResult:
        """Sign once and enqueue (copy-first to ``work.team``) a delegated ``task.result`` to ``requester_agent_id``."""

        cleaned_requester = str(requester_agent_id or "").strip()
        if not cleaned_requester:
            raise ValueError("send_delegated_task_result requires a non-empty requester_agent_id")
        custody_token = max(1, int(custody_version))
        seq = max(1, int(sequence))
        state = _latest_progress_state(task)
        resolved_assumptions: Sequence[Mapping[str, Any]] = assumptions
        if not resolved_assumptions:
            ledger = self._work_ledger()
            row = ledger.get_task(task.task_id) if ledger is not None else None
            if row is not None and row.assumptions:
                resolved_assumptions = row.assumptions

        async def _build_entry() -> IdempotentOutboxEntry:
            identity = self._identity_provider()
            resolved_answer_blob = answer_text_blob
            resolved_artifacts: Sequence[Mapping[str, Any]] = artifacts
            if state in {ProgressState.COMPLETED, ProgressState.PARTIAL}:
                if not resolved_artifacts:
                    encoded_artifacts: list[dict[str, Any]] = []
                    if task.attachments:
                        encoded_artifacts.extend(self._encode_task_attachments(task.attachments))
                    if isinstance(task.answer, TaskAnswer) and task.answer.attachments:
                        encoded_artifacts.extend(
                            await self._upload_result_artifacts(
                                task.answer.attachments,
                                authority=authority,
                                schedule_run=schedule_run,
                                blob_owner=blob_owner,
                                person_id=person_id,
                            )
                        )
                    resolved_artifacts = encoded_artifacts
                if resolved_answer_blob is None:
                    raw_answer = _answer_text_from_task(task).strip()
                    if needs_answer_text_blob(raw_answer, attachments=resolved_artifacts):
                        owner = blob_owner or blob_owner_from_authority(
                            authority,
                            schedule_run=schedule_run,
                            fallback_agent_id=self.agent_id,
                        )
                        resolved_answer_blob = await encode_long_text_blob(
                            self._blob_store,
                            raw_answer,
                            owner=owner,
                            name="answer.txt",
                        )
            body = build_task_result_body(
                task=task,
                delivery_ref=None,
                conversation_id=conversation_id,
                custody_version=custody_token,
                sequence=seq,
                summary=summary,
                answer_text_blob=resolved_answer_blob,
                artifacts=resolved_artifacts,
                missing=missing,
                cancel_reason=cancel_reason,
                pause_trigger=pause_trigger,
                pause_detail=pause_detail,
                failure_category=failure_category,
                require_delivery_ref=False,
                intent_version=intent_version,
                steering_seen=steering_seen,
                assumptions=resolved_assumptions,
                coordination=coordination,
            )
            audience = {
                "installation": identity.installation,
                "team": self.team_id,
                "target": "agent",
                "id": cleaned_requester,
            }
            return IdempotentOutboxEntry(
                team=self.team_id,
                body=body,
                audience=audience,
                agent=self.agent_id,
                correlation={
                    "task_id": task.task_id,
                    "agent_id": self.agent_id,
                    "requester_agent_id": cleaned_requester,
                },
            )

        if state != ProgressState.PAUSED:
            idem_key = idempotency_key("task.result", task.task_id, self.agent_id, custody_token, seq)
            return await self._publish_or_enqueue_idempotent_checked(
                kind="task.result",
                idempotency_key=idem_key,
                build_entry=_build_entry,
                authority=authority,
                schedule_run=schedule_run,
            )
        built = await _build_entry()
        return await self._enqueue_and_publish_checked(
            kind="task.result",
            team=built.team,
            body=built.body,
            audience=built.audience,
            agent=built.agent,
            correlation=built.correlation,
            authority=authority,
            schedule_run=schedule_run,
        )

    async def send_task_claimed(
        self,
        *,
        task_id: str,
        reply_target: str,
        reply_id: str,
        parent_task_id: Optional[str] = None,
        recovered: bool = False,
        claim_id: Optional[str] = None,
        deduplicate_unsent: bool = False,
    ) -> PublishAttemptResult:
        """Send ``task.claimed`` copy-first to ``work.team`` (plus ``work.control.<requester>`` for agent delegations)."""

        identity = self._identity_provider()
        resolved_claim_id = str(claim_id or new_id("claim")).strip()
        body = build_task_claimed_body(
            claim_id=resolved_claim_id,
            task_id=task_id,
            parent_task_id=parent_task_id,
            recovered=recovered,
        )
        if reply_target == "agent" and reply_id.strip():
            audience = {
                "installation": identity.installation,
                "team": self.team_id,
                "target": "agent",
                "id": reply_id.strip(),
            }
        else:
            audience = {
                "installation": identity.installation,
                "team": self.team_id,
                "target": "team_services",
                "id": self.team_id,
            }
        return await self._enqueue_and_publish_checked(
            kind="task.claimed",
            team=self.team_id,
            body=body,
            audience=audience,
            agent=self.agent_id,
            correlation={
                "claim_id": resolved_claim_id,
                "task_id": task_id,
                "agent_id": self.agent_id,
            },
            deduplicate_unsent=deduplicate_unsent,
        )

    async def send_task_handback(
        self,
        *,
        task_id: str,
        disposition: str,
        reason: str,
        reply_target: str,
        reply_id: str,
        launch_id: Optional[str] = None,
        custody_token: Optional[int] = None,
        handback_id: Optional[str] = None,
        interrupted_at: Optional[datetime] = None,
        actions: Sequence[Any] = (),
        scheduler_errors: Sequence[str] = (),
        ledger: Optional[Mapping[str, Any]] = None,
        deduplicate_unsent: bool = False,
    ) -> PublishAttemptResult:
        """Send ``task.handback`` copy-first to ``work.team`` (plus ``work.control.<requester>`` for agent delegations)."""

        identity = self._identity_provider()
        resolved_handback_id = str(handback_id or new_id("handback")).strip()
        resolved_launch_id = str(launch_id or identity.runtime).strip()
        resolved_ledger: Optional[Mapping[str, Any]] = ledger
        work_ledger = self._work_ledger()
        if resolved_ledger is None and work_ledger is not None:
            try:
                resolved_ledger = await asyncio.to_thread(work_ledger.export_ledger_snapshot, task_id)
            except Exception as exc:
                self._logger.warning(
                    "WorkLedger export failed during task.handback; sending handback without ledger snapshot. "
                    "event=work_ledger_handback_export_failed task_id=%s handback_id=%s error=%s",
                    task_id,
                    resolved_handback_id,
                    exc,
                )
                resolved_ledger = None
        try:
            body = build_task_handback_body(
                handback_id=resolved_handback_id,
                task_id=task_id,
                disposition=disposition,
                launch_id=resolved_launch_id,
                reason=reason,
                custody_token=custody_token,
                interrupted_at=interrupted_at,
                actions=actions,
                scheduler_errors=scheduler_errors,
                ledger=resolved_ledger,
            )
        except Exception as exc:
            if resolved_ledger is None:
                raise
            self._logger.warning(
                "WorkLedger snapshot failed task.handback body validation; sending handback without ledger snapshot. "
                "event=work_ledger_handback_export_failed task_id=%s handback_id=%s error=%s",
                task_id,
                resolved_handback_id,
                exc,
            )
            body = build_task_handback_body(
                handback_id=resolved_handback_id,
                task_id=task_id,
                disposition=disposition,
                launch_id=resolved_launch_id,
                reason=reason,
                custody_token=custody_token,
                interrupted_at=interrupted_at,
                actions=actions,
                scheduler_errors=scheduler_errors,
                ledger=None,
            )
        if reply_target == "agent" and reply_id.strip():
            audience = {
                "installation": identity.installation,
                "team": self.team_id,
                "target": "agent",
                "id": reply_id.strip(),
            }
        else:
            audience = {
                "installation": identity.installation,
                "team": self.team_id,
                "target": "team_services",
                "id": self.team_id,
            }
        if disposition == "not_started" and custody_token is None:
            # F12 (GEN-3/FA-4/CON-5): Cancel any backed-off/unsent task.claimed outbox entry for
            # this task before enqueueing timeout task.handback so the stale claim cannot overtake
            # or confirm custody after this worker drops the task.
            cancel_unsent = getattr(self._outbox, "cancel_unsent_for_task", None)
            if callable(cancel_unsent):
                await asyncio.to_thread(
                    cancel_unsent,
                    team_id=self.team_id,
                    kind="task.claimed",
                    task_id=task_id,
                )
        result = await self._enqueue_and_publish_checked(
            kind="task.handback",
            team=self.team_id,
            body=body,
            audience=audience,
            agent=self.agent_id,
            correlation={
                "handback_id": resolved_handback_id,
                "task_id": task_id,
                "agent_id": self.agent_id,
            },
            deduplicate_unsent=deduplicate_unsent,
        )
        if work_ledger is not None:
            try:
                await asyncio.to_thread(
                    work_ledger.close_task,
                    task_id=task_id,
                    terminal_state="handed_back",
                    durable=False,
                )
            except Exception as exc:
                self._logger.warning(
                    "WorkLedger handed_back closure failed after task.handback enqueue. "
                    "event=work_ledger_handback_close_failed task_id=%s handback_id=%s error=%s",
                    task_id,
                    resolved_handback_id,
                    exc,
                )
        return result

    async def send_question_closed(
        self,
        *,
        question_id: str,
        task_id: str,
        reason: str,
        recipient_target: str,
        recipient_id: str,
        deduplicate_unsent: bool = False,
    ) -> PublishAttemptResult:
        """Send signed ``question.closed`` to ``work.agent.<agent>`` or ``work.edge.<edge>`` (A2)."""

        identity = self._identity_provider()
        target = str(recipient_target or "").strip()
        if target not in ("agent", "edge"):
            raise ValueError(f"question.closed recipient_target must be 'agent' or 'edge', got {recipient_target!r}")
        cleaned_recipient = str(recipient_id or "").strip()
        if not cleaned_recipient:
            raise ValueError("question.closed requires a non-empty recipient_id")
        body = build_question_closed_body(
            question_id=question_id,
            task_id=task_id,
            reason=reason,
        )
        audience = {
            "installation": identity.installation,
            "team": self.team_id,
            "target": target,
            "id": cleaned_recipient,
        }
        result = await self._enqueue_and_publish_checked(
            kind="question.closed",
            team=self.team_id,
            body=body,
            audience=audience,
            agent=self.agent_id,
            correlation={
                "question_id": body["question_id"],
                "task_id": body["task_id"],
                "reason": body["reason"],
                "recipient_target": target,
                "recipient_id": cleaned_recipient,
            },
            deduplicate_unsent=deduplicate_unsent,
        )
        await self._apply_outbound_registry_ledger_effect(
            "question.closed",
            body,
            event_id=f"question.closed:out:{body['question_id']}",
            task_id=body["task_id"],
        )
        return result

    async def send_task_report(
        self,
        *,
        recipient_agent_id: str,
        lessons_report: Optional[AfterActionReport] = None,
        worker_result_task: Optional[Task] = None,
        notice_task: Optional[Task] = None,
        notice_urgency: str = "normal",
        source_task_id: Optional[str] = None,
        summary: Optional[str] = None,
        for_person: bool = True,
        authority: Optional[Mapping[str, Any]] = None,
        schedule_run: Any = None,
        blob_owner: Optional[BlobOwner] = None,
        person_id: Optional[str] = None,
    ) -> PublishAttemptResult:
        """Send a ``task.report`` (``lessons``, ``worker_result``, or ``notice``) to ``work.control.<recipient_agent_id>``."""

        cleaned_recipient = str(recipient_agent_id or "").strip()
        if not cleaned_recipient:
            raise ValueError("send_task_report requires a non-empty recipient_agent_id")
        if lessons_report is not None:
            body = build_lessons_report_body(lessons_report)
            report_id = body["report_id"]
        elif notice_task is not None:
            from custom_agents.worker_mediation import build_notice_report_body

            resolved_source = str(source_task_id or notice_task.parent_task_id or "").strip()
            encoded_attachments = self._encode_task_attachments(notice_task.attachments or ())
            report_text = str(notice_task.problem_statement or "").strip()
            body = build_notice_report_body(
                report_id=notice_task.task_id,
                task_id=resolved_source,
                summary=(summary or report_text[:_SHORT_TEXT_MAX] or "Worker notice").strip()[:_SHORT_TEXT_MAX],
                text=report_text or "Worker notice.",
                for_person=bool(for_person),
                urgency=str(notice_urgency or "normal"),
                attachments=encoded_attachments,
            )
            report_id = body["report_id"]
        elif worker_result_task is not None:
            resolved_source = str(source_task_id or worker_result_task.parent_task_id or "").strip()
            encoded_attachments = self._encode_task_attachments(worker_result_task.attachments or ())
            report_text = str(worker_result_task.problem_statement or "")
            body = build_worker_result_report_body(
                report_id=worker_result_task.task_id,
                task_id=resolved_source,
                summary=summary or report_text[:_SHORT_TEXT_MAX],
                text=report_text,
                attachments=encoded_attachments,
            )
            report_id = body["report_id"]
        else:
            raise ValueError("send_task_report requires lessons_report, notice_task, or worker_result_task")
        identity = self._identity_provider()
        audience = {
            "installation": identity.installation,
            "team": self.team_id,
            "target": "agent",
            "id": cleaned_recipient,
        }
        return await self._enqueue_and_publish_checked(
            kind="task.report",
            team=self.team_id,
            body=body,
            audience=audience,
            agent=self.agent_id,
            correlation={
                "report_id": report_id,
                "task_id": body["task_id"],
                "agent_id": self.agent_id,
                "recipient_agent_id": cleaned_recipient,
            },
        )

    async def send_agent_task_question(
        self,
        *,
        recipient_agent_id: str,
        query: Optional[TaskQuery] = None,
        escalation_task: Optional[Task] = None,
        escalation_context: Any = None,
        setup_request: Optional[SecureCredentialCollectionRequest | SignupAutomationRequest] = None,
        task_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        sequence: int = 1,
        can_answer: str = "lead",
    ) -> PublishAttemptResult:
        """Send an agent-to-agent ``task.question`` (TaskQuery, blocking escalation, or worker setup request)."""

        cleaned_recipient = str(recipient_agent_id or "").strip()
        if not cleaned_recipient:
            raise ValueError("send_agent_task_question requires a non-empty recipient_agent_id")
        if query is not None:
            body = build_task_question_body(
                query=query,
                task_id=task_id,
                delivery_ref=None,
                conversation_id=conversation_id,
                sequence=sequence,
                can_answer=can_answer,
                require_delivery_ref=False,
            )
        elif escalation_task is not None and escalation_context is not None:
            resolved_task_id = str(
                task_id or getattr(escalation_context, "source_task_id", None) or escalation_task.parent_task_id or ""
            ).strip()
            body = build_escalation_task_question_body(
                question_id=escalation_task.task_id,
                task_id=resolved_task_id,
                text=str(escalation_task.problem_statement or ""),
                escalation=escalation_context,
                sequence=sequence,
            )
        elif setup_request is not None:
            resolved_task_id = str(task_id or setup_request.parent_task_id or "").strip()
            body = build_setup_task_question_body(
                setup_request,
                task_id=resolved_task_id,
                sequence=sequence,
            )
        else:
            raise ValueError(
                "send_agent_task_question requires query, (escalation_task + escalation_context), or setup_request"
            )
        identity = self._identity_provider()
        audience = {
            "installation": identity.installation,
            "team": self.team_id,
            "target": "agent",
            "id": cleaned_recipient,
        }
        result = await self._enqueue_and_publish_checked(
            kind="task.question",
            team=self.team_id,
            body=body,
            audience=audience,
            agent=self.agent_id,
            correlation={
                "question_id": body["question_id"],
                "task_id": body["task_id"],
                "agent_id": self.agent_id,
                "recipient_agent_id": cleaned_recipient,
            },
        )
        await self._apply_outbound_registry_ledger_effect(
            "task.question",
            body,
            event_id=f"task.question:out:{body['question_id']}",
            task_id=body["task_id"],
        )
        return result

    async def send_task_answer(
        self,
        *,
        recipient_agent_id: str,
        question_id: str,
        task_id: str,
        text: str = "",
        selected_choice_ids: Sequence[str] = (),
        decision: Optional[str] = None,
        attachments: Sequence[UserTaskAttachment] = (),
        wire_text_file: Optional[Mapping[str, Any]] = None,
        wire_attachments: Sequence[Mapping[str, Any]] = (),
        passed_on_from: Optional[str] = None,
        passed_on_message_id: Optional[str] = None,
        authority: Optional[Mapping[str, Any]] = None,
        schedule_run: Any = None,
        blob_owner: Optional[BlobOwner] = None,
        person_id: Optional[str] = None,
    ) -> PublishAttemptResult:
        """Send a protocol 1 ``task.answer`` reply back to a worker agent."""

        cleaned_recipient = str(recipient_agent_id or "").strip()
        if not cleaned_recipient:
            raise ValueError("send_task_answer requires a non-empty recipient_agent_id")
        resolved_text = str(text or "")
        encoded_attachments = list(self._encode_task_attachments(attachments))
        for raw_att in wire_attachments:
            if isinstance(raw_att, Mapping):
                encoded_attachments.append(dict(raw_att))
        text_file_blob: Optional[dict[str, Any]] = (
            dict(wire_text_file) if isinstance(wire_text_file, Mapping) else None
        )
        if text_file_blob is None and needs_answer_text_blob(resolved_text, attachments=encoded_attachments):
            owner = blob_owner or blob_owner_from_authority(
                authority,
                schedule_run=schedule_run,
                fallback_agent_id=self.agent_id,
            )
            text_file_blob = await encode_long_text_blob(
                self._blob_store,
                resolved_text,
                owner=owner,
                name="answer.txt",
            )
        body = build_task_answer_body(
            question_id=question_id,
            task_id=task_id,
            text=None if text_file_blob is not None else resolved_text,
            text_file=text_file_blob,
            selected_choice_ids=selected_choice_ids,
            decision=decision,
            attachments=encoded_attachments,
            passed_on_from=passed_on_from,
            passed_on_message_id=passed_on_message_id,
        )
        identity = self._identity_provider()
        audience = {
            "installation": identity.installation,
            "team": self.team_id,
            "target": "agent",
            "id": cleaned_recipient,
        }
        result = await self._enqueue_and_publish_checked(
            kind="task.answer",
            team=self.team_id,
            body=body,
            audience=audience,
            agent=self.agent_id,
            authority=authority,
            correlation={
                "question_id": question_id,
                "task_id": task_id,
                "agent_id": self.agent_id,
                "recipient_agent_id": cleaned_recipient,
            },
        )
        await self._apply_outbound_registry_ledger_effect(
            "task.answer",
            body,
            event_id=f"task.answer:out:{question_id}",
            task_id=task_id,
        )
        return result

    async def send_task_progress(
        self,
        *,
        task_id: str,
        custody_token: int,
        sequence: int,
        state: str,
        reply_target: str,
        reply_id: str,
        summary: Optional[str] = None,
        checkpoint: Optional[Mapping[str, Any]] = None,
        assumptions: Sequence[Mapping[str, Any]] = (),
        held_actions: Sequence[Any] = (),
        expected_finish: Optional[datetime | str] = None,
        steering_seen: Optional[str] = None,
    ) -> PublishAttemptResult:
        """Send ``task.progress`` copy-first to ``work.team`` (plus ``work.control.<requester>`` for agent delegations)."""

        identity = self._identity_provider()
        body = build_task_progress_body(
            task_id=task_id,
            custody_token=custody_token,
            sequence=sequence,
            status=(summary or state or "working").strip(),
            state=state,
            checkpoint=checkpoint,
            assumptions=assumptions,
            held_actions=held_actions,
            expected_finish=expected_finish,
            steering_seen=steering_seen,
        )
        if reply_target == "agent" and reply_id.strip():
            audience = {
                "installation": identity.installation,
                "team": self.team_id,
                "target": "agent",
                "id": reply_id.strip(),
            }
        else:
            audience = {
                "installation": identity.installation,
                "team": self.team_id,
                "target": "team_services",
                "id": self.team_id,
            }
        return await self._enqueue_and_publish_checked(
            kind="task.progress",
            team=self.team_id,
            body=body,
            audience=audience,
            agent=self.agent_id,
            correlation={
                "task_id": task_id,
                "agent_id": self.agent_id,
            },
        )

    async def send_prepared_task_result(
        self,
        *,
        body: Mapping[str, Any],
        reply_target: str,
        reply_id: str,
        authority: Optional[Mapping[str, Any]] = None,
        schedule_run: Any = None,
    ) -> PublishAttemptResult:
        """Enqueue and publish a pre-validated ``task.result`` body idempotently with authority/schedule_run (C23, C27)."""

        cleaned_id = str(reply_id or "").strip()
        if reply_target not in {"agent", "edge"} or not cleaned_id:
            raise ValueError(
                f"send_prepared_task_result requires reply_target in ('agent','edge') and non-empty reply_id, "
                f"got {reply_target!r}:{reply_id!r}"
            )
        task_id = str(body.get("task_id") or "").strip()
        raw_outcome = body.get("outcome")
        outcome: Mapping[str, Any] = raw_outcome if isinstance(raw_outcome, Mapping) else {}
        custody_token = max(1, int(outcome.get("custody_token") or 1))
        seq = max(1, int(body.get("sequence") or 1))
        idem_key = idempotency_key("task.result", task_id, self.agent_id, custody_token, seq)

        async def _build_entry() -> IdempotentOutboxEntry:
            identity = self._identity_provider()
            audience = {
                "installation": identity.installation,
                "team": self.team_id,
                "target": reply_target,
                "id": cleaned_id,
            }
            correlation: dict[str, str] = {
                "task_id": task_id,
                "agent_id": self.agent_id,
            }
            if reply_target == "edge":
                correlation["reply_edge"] = cleaned_id
            else:
                correlation["requester_agent_id"] = cleaned_id
            return IdempotentOutboxEntry(
                team=self.team_id,
                body=dict(body),
                audience=audience,
                agent=self.agent_id,
                correlation=correlation,
            )

        return await self._publish_or_enqueue_idempotent_checked(
            kind="task.result",
            idempotency_key=idem_key,
            build_entry=_build_entry,
            authority=authority,
            schedule_run=schedule_run,
        )

    async def send_task_account(
        self,
        *,
        task_id: str,
        steer_id: str,
        sequence: int,
        stage_type: str,
        reply_target: str,
        reply_id: str,
        current_step: Optional[str] = None,
        checkpoint: Optional[Mapping[str, Any]] = None,
        tools_in_progress: Sequence[str] = (),
        held_actions: Sequence[Any] = (),
        assumptions: Sequence[Mapping[str, Any]] = (),
        note: Optional[str] = None,
    ) -> PublishAttemptResult:
        """Send ``task.account`` (``immediate`` or ``safe_point``) copy-first to ``work.team`` and ``work.control.<requester>``."""

        identity = self._identity_provider()
        if stage_type not in {"immediate", "safe_point"}:
            raise ValueError(f"Unsupported task.account stage_type {stage_type!r}")
        stage_lit: Any = stage_type
        body = build_task_account_body(
            task_id=task_id,
            steer_id=steer_id,
            sequence=sequence,
            stage_type=stage_lit,
            current_step=current_step,
            checkpoint=checkpoint,
            tools_in_progress=tools_in_progress,
            held_actions=held_actions,
            assumptions=assumptions,
            note=note,
        )
        if reply_target != "agent" or not reply_id.strip():
            # C25: Registry restricts task.account to work.control.{agent} (lead_host requester);
            # never invent a team_services audience that violates the contract.
            raise ValueError(
                f"send_task_account requires reply_target=='agent' and non-empty reply_id, "
                f"got {reply_target!r}:{reply_id!r}"
            )
        audience = {
            "installation": identity.installation,
            "team": self.team_id,
            "target": "agent",
            "id": reply_id.strip(),
        }
        idem_key = idempotency_key("task.account", body["task_id"], body["steer_id"], stage_type)

        async def _build_entry() -> IdempotentOutboxEntry:
            return IdempotentOutboxEntry(
                team=self.team_id,
                body=body,
                audience=audience,
                agent=self.agent_id,
                correlation={
                    "task_id": body["task_id"],
                    "steer_id": body["steer_id"],
                    "stage_type": stage_type,
                    "agent_id": self.agent_id,
                },
            )

        return await self._publish_or_enqueue_idempotent_checked(
            kind="task.account",
            idempotency_key=idem_key,
            build_entry=_build_entry,
        )

    async def send_task_stop(
        self,
        *,
        task_id: str,
        stop_id: str,
        reason: Optional[str] = None,
        cascade_to_subtasks: bool = True,
        holder_agent_id: Optional[str] = None,
    ) -> PublishAttemptResult:
        """Send a signed ``task.stop`` to ``work.control.<holder>`` (copy-first to ``work.team``) or directly to ``work.team``.

        Always omits the optional ``authority`` token (C20(1)): handlers authenticate the signed
        sender directly, and attaching a root-task token would cause ``Protocol1DurableOutbox`` to
        expire a queued stop early if NATS is unavailable past token expiry.
        """

        identity = self._identity_provider()
        body = build_task_stop_body(
            task_id=task_id,
            stop_id=stop_id,
            reason=reason,
            cascade_to_subtasks=cascade_to_subtasks,
        )
        cleaned_holder = str(holder_agent_id or "").strip()
        if cleaned_holder:
            audience = {
                "installation": identity.installation,
                "team": self.team_id,
                "target": "agent",
                "id": cleaned_holder,
            }
        else:
            audience = {
                "installation": identity.installation,
                "team": self.team_id,
                "target": "team_services",
                "id": self.team_id,
            }
        result = await self._enqueue_and_publish_checked(
            kind="task.stop",
            team=self.team_id,
            body=body,
            audience=audience,
            agent=self.agent_id,
            authority=None,
            correlation={
                "task_id": task_id,
                "stop_id": body["stop_id"],
                "holder_agent_id": cleaned_holder or None,
                "agent_id": self.agent_id,
            },
        )
        # C16: Stopping or withdrawing a delegated subtask closes any open person-bound relays
        # and linked coordination waits referencing this subtask (idempotent).
        from custom_agents.worker_mediation import cleanup_mediation_for_terminal_subtask

        await cleanup_mediation_for_terminal_subtask(
            bridge=self,
            subtask_id=task_id,
            reason="request_ended",
            custody_repo=getattr(self, "team_custody_repo", None),
        )
        return result

    async def send_task_steer(
        self,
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
        """Send a signed ``task.steer`` (``hold``, ``guidance``, or ``release``) to ``work.control.<holder>``.

        Omits the optional ``authority`` token (C20(1)) so outbox-queued guidance never expires
        early at token end.
        """

        cleaned_holder = str(holder_agent_id or "").strip()
        if not cleaned_holder:
            raise ValueError("send_task_steer requires a non-empty holder_agent_id")
        encoded_attachments: list[dict[str, Any]] = []
        for item in attachments:
            if isinstance(item, UserTaskAttachment):
                encoded_attachments.extend(self._encode_task_attachments((item,)))
            elif isinstance(item, Mapping):
                encoded_attachments.append(dict(item))
            else:
                raise TypeError(f"Unsupported task.steer attachment entry: {type(item).__name__}")
        body = build_task_steer_body(
            task_id=task_id,
            steer_id=steer_id,
            action_type=action_type,
            guidance_source=guidance_source,
            guidance_text=guidance_text,
            attachments=encoded_attachments,
            replied_message=replied_message,
            knowledge_view=knowledge_view,
            person_steering_id=person_steering_id,
        )
        identity = self._identity_provider()
        audience = {
            "installation": identity.installation,
            "team": self.team_id,
            "target": "agent",
            "id": cleaned_holder,
        }
        return await self._enqueue_and_publish_checked(
            kind="task.steer",
            team=self.team_id,
            body=body,
            audience=audience,
            agent=self.agent_id,
            authority=None,
            correlation={
                "task_id": task_id,
                "steer_id": body["steer_id"],
                "holder_agent_id": cleaned_holder,
                "action_type": action_type,
                "agent_id": self.agent_id,
            },
        )

    def _replay_ledger_for_target(
        self,
        *,
        target_agent_id: str,
        taken_over: bool,
    ) -> Protocol1ReplayLedger:
        """Select the replay ledger scope for own vs taken-over consumers (F8 / FA-2 / DI-3).

        Team leads use the durable role scope ``lead:<team>`` so replacement chains share one
        ledger automatically. When a caller explicitly supplied a per-agent scope
        ``agent:<team>:<agent_id>``, taken-over drains bind to ``agent:<team>:<target_agent_id>``
        so redeliveries from the dead agent still hit its prior replay entries.
        """

        if taken_over and self._replay_ledger.receiver_scope == f"agent:{self.team_id}:{self.agent_id}":
            return Protocol1ReplayLedger(
                self._replay_ledger.settings,
                receiver_scope=f"agent:{self.team_id}:{target_agent_id}",
            )
        return self._replay_ledger

    def _build_pair(
        self,
        *,
        target_agent_id: str,
        js: Any,
        live: Any,
        dead_letter_setter: DeadLetterSetter,
        installation: str,
        runtime_id: str,
        partition_count: int,
        taken_over: bool,
        refresh_trust_fn: Optional[Callable[[], Any]] = None,
        on_stopped: Optional[Callable[[str, Optional[BaseException]], None]] = None,
        on_started: Optional[Callable[[str], None]] = None,
        is_closing: Optional[Callable[[], bool]] = None,
    ) -> tuple[Protocol1DurableReceiver, Protocol1DurableReceiver]:
        transport = contract_transport()
        control_qc, inbox_qc = _split_agent_consumers(
            agent_consumers(transport, self.team_id, target_agent_id, partition_count)
        )
        receiver = Receiver(
            installation,
            self.team_id,
            "agent",
            target_agent_id,
            runtime_id,
            agent_role=self._agent_role,
        )
        taken_over_from = target_agent_id if taken_over else None
        pair_replay_ledger = self._replay_ledger_for_target(
            target_agent_id=target_agent_id,
            taken_over=taken_over,
        )

        async def _control_handler(delivery: DurableDelivery) -> ReplayStatus:
            return await self.handle_control_delivery(
                delivery,
                taken_over_from_agent_id=taken_over_from,
            )

        async def _inbox_handler(delivery: DurableDelivery) -> ReplayStatus:
            return await self.handle_inbox_delivery(
                delivery,
                taken_over_from_agent_id=taken_over_from,
            )

        # Decision 54 & C30: control is always ready (ready=None); BOTH own and taken-over inboxes
        # are gated by local admission readiness and host drain state (_check_inbox_ready).
        control_spec = DurableConsumerSpec.from_queue_consumer(
            control_qc,
            name=f"p1:control:{self.team_id}:{target_agent_id}",
            policy=FetchPolicy.CONTINUOUS,
            ready=None,
        )
        inbox_spec = DurableConsumerSpec.from_queue_consumer(
            inbox_qc,
            name=f"p1:inbox:{self.team_id}:{target_agent_id}",
            policy=FetchPolicy.CONTINUOUS,
            ready=self._check_inbox_ready,
        )
        closing_fn: Callable[[], bool] = (
            is_closing
            if is_closing is not None
            else (self._is_closing if self._is_closing is not None else (lambda: False))
        )
        control_rx = Protocol1DurableReceiver(
            spec=control_spec,
            js=js,
            live=live,
            receiver=receiver,
            handler=_control_handler,
            replay_ledger=pair_replay_ledger,
            dead_letter_setter=dead_letter_setter,
            outbox=self._outbox,
            signer_agent_id=self.agent_id,
            refresh_trust_fn=refresh_trust_fn,
            on_stopped=on_stopped,
            on_started=on_started,
            is_closing=closing_fn,
            logger=self._logger,
        )
        inbox_rx = Protocol1DurableReceiver(
            spec=inbox_spec,
            js=js,
            live=live,
            receiver=receiver,
            handler=_inbox_handler,
            replay_ledger=pair_replay_ledger,
            dead_letter_setter=dead_letter_setter,
            outbox=self._outbox,
            signer_agent_id=self.agent_id,
            is_draining=self._is_host_draining,
            refresh_trust_fn=refresh_trust_fn,
            on_stopped=on_stopped,
            on_started=on_started,
            is_closing=closing_fn,
            logger=self._logger,
        )
        if not taken_over:
            from custom_agents.protocol1_reconnect_barrier import ReconnectControlBarrier

            barrier = getattr(self, "_reconnect_barrier", None)
            if barrier is None:
                barrier = ReconnectControlBarrier(
                    agent_id=self.agent_id,
                    run_on_js_loop=self._run_on_js_loop,
                    logger=self._logger,
                )
                self._reconnect_barrier = barrier
            else:
                barrier.set_js_loop_runner(self._run_on_js_loop)
            barrier.attach_control_receiver(control_rx)
        return control_rx, inbox_rx

    def build_receivers(
        self,
        *,
        js: Any,
        live: Any,
        dead_letter_setter: DeadLetterSetter,
        installation: str,
        runtime_id: str,
        partition_count: int = DEFAULT_PARTITION_COUNT,
        refresh_trust_fn: Optional[Callable[[], Any]] = None,
        is_closing: Optional[Callable[[], bool]] = None,
    ) -> tuple[Protocol1DurableReceiver, Protocol1DurableReceiver]:
        """Build ``(control_receiver, inbox_receiver)`` for this agent (decision 54)."""

        return self._build_pair(
            target_agent_id=self.agent_id,
            js=js,
            live=live,
            dead_letter_setter=dead_letter_setter,
            installation=installation,
            runtime_id=runtime_id,
            partition_count=partition_count,
            taken_over=False,
            refresh_trust_fn=refresh_trust_fn,
            on_stopped=self._on_stopped,
            on_started=self._on_started,
            is_closing=is_closing,
        )

    async def stop_pool_receiver(self) -> bool:
        """Stop the active protocol 1 pool pull receiver immediately (F8 / CON-3)."""

        with self._pool_rx_lock:
            self._pool_stopped = True
            pool_rx = self._active_pool_rx
            pool_loop = self._active_pool_loop
            self._active_pool_rx = None
            self._active_pool_loop = None
        if pool_rx is None:
            return False
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if pool_loop is not None and pool_loop.is_running() and pool_loop is not running:
            fut = asyncio.run_coroutine_threadsafe(pool_rx.stop(), pool_loop)
            await asyncio.wrap_future(fut)
            return True
        await pool_rx.stop()
        return True

    def _match_pending_access_request(self, decoded_decision: DecodedAccessDecision) -> Optional[str]:
        if decoded_decision.request_id in self._pending_access_request_events:
            return decoded_decision.request_id
        # Crash-window reuse on team_services may reply with the reused WAITING
        # card's request_id for the same task_id; match a unique in-flight waiter
        # for that task strictly on state=="waiting" (never on terminal admin
        # decisions for an earlier card on the same task) so the caller binds its
        # blocker to the reused card without hijacking unrelated decisions.
        if decoded_decision.state == "waiting":
            matches = [
                req_id
                for req_id, task_id in self._pending_access_request_tasks.items()
                if task_id == decoded_decision.task_id and req_id in self._pending_access_request_events
            ]
            if len(matches) == 1:
                return matches[0]
        return None

    def _notify_pending_access_request(
        self,
        request_id: str,
        status_payload: dict[str, Any],
    ) -> bool:
        self._pending_access_request_tasks.pop(request_id, None)
        waiter = self._pending_access_request_events.pop(request_id, None)
        if waiter is None:
            return False
        loop, event, result_box = waiter
        if not result_box:
            result_box.append(dict(status_payload))
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            event.set()
        elif not loop.is_closed():
            # C36: Wake the agent loop's selector from the host loop thread immediately.
            loop.call_soon_threadsafe(event.set)
        return True

    async def send_access_request(
        self,
        *,
        request_id: str,
        task_id: str,
        target_kind: str,
        target_id: str,
        level: str,
        lifetime: str,
        reason: str,
        hand_on: bool = False,
        hours: Optional[int] = None,
        action_digest: Optional[str] = None,
        authority: Optional[Mapping[str, Any]] = None,
        wait_timeout_seconds: float = 5.0,
    ) -> Optional[dict[str, Any]]:
        """Send a signed durable ``access.request`` to ``team_services`` and wait boundedly for ``access.decision`` (A4, C03)."""

        identity = self._identity_provider()
        what: dict[str, Any] = {
            "type": "access",
            "target": {"kind": str(target_kind).strip(), "id": str(target_id).strip()},
            "level": str(level).strip().lower(),
            "lifetime": str(lifetime).strip().lower(),
            "hand_on": bool(hand_on),
        }
        if what["lifetime"] == "until" and hours is not None:
            what["hours"] = int(hours)
        if action_digest and str(action_digest).strip():
            what["action_digest"] = str(action_digest).strip()
        body: dict[str, Any] = {
            "request_id": str(request_id).strip(),
            "task_id": str(task_id).strip(),
            "reason": str(reason or "").strip() or "Access requested by task.",
            "what": what,
        }
        adapter, _ = body_model("access.request")
        validated = cast(dict[str, Any], adapter.validate_python(body).model_dump(mode="json", exclude_none=True))

        loop = asyncio.get_running_loop()
        event = asyncio.Event()
        result_box: list[dict[str, Any]] = []
        self._pending_access_request_events[validated["request_id"]] = (loop, event, result_box)
        self._pending_access_request_tasks[validated["request_id"]] = validated["task_id"]
        try:
            await self._enqueue_and_publish_checked(
                kind="access.request",
                team=self.team_id,
                body=validated,
                audience={
                    "installation": identity.certificate.installation,
                    "team": self.team_id,
                    "target": "team_services",
                    "id": self.team_id,
                },
                agent=self.agent_id,
                authority=dict(authority) if isinstance(authority, Mapping) else None,
                correlation={"request_id": validated["request_id"], "task_id": validated["task_id"]},
            )
            timeout = max(0.05, float(wait_timeout_seconds))
            try:
                await asyncio.wait_for(event.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                return None
            return result_box[0] if result_box else None
        finally:
            self._pending_access_request_events.pop(validated["request_id"], None)
            self._pending_access_request_tasks.pop(validated["request_id"], None)

    async def send_change_review_request(
        self,
        *,
        request_id: str,
        task_id: str,
        case_id: str,
        question: str,
        authority: Optional[Mapping[str, Any]] = None,
        wait_timeout_seconds: float = 5.0,
    ) -> Optional[dict[str, Any]]:
        """Send a signed durable ``access.request`` (``what.type == "change_review"``) and wait boundedly for ``access.decision``."""

        identity = self._identity_provider()
        body: dict[str, Any] = {
            "request_id": str(request_id).strip(),
            "task_id": str(task_id).strip(),
            "what": {
                "type": "change_review",
                "case_id": str(case_id).strip(),
                "question": str(question or "").strip(),
            },
        }
        adapter, _ = body_model("access.request")
        validated = cast(dict[str, Any], adapter.validate_python(body).model_dump(mode="json", exclude_none=True))

        loop = asyncio.get_running_loop()
        event = asyncio.Event()
        result_box: list[dict[str, Any]] = []
        self._pending_access_request_events[validated["request_id"]] = (loop, event, result_box)
        self._pending_access_request_tasks[validated["request_id"]] = validated["task_id"]
        try:
            await self._enqueue_and_publish_checked(
                kind="access.request",
                team=self.team_id,
                body=validated,
                audience={
                    "installation": identity.certificate.installation,
                    "team": self.team_id,
                    "target": "team_services",
                    "id": self.team_id,
                },
                agent=self.agent_id,
                authority=dict(authority) if isinstance(authority, Mapping) else None,
                correlation={"request_id": validated["request_id"], "task_id": validated["task_id"]},
            )
            timeout = max(0.05, float(wait_timeout_seconds))
            try:
                await asyncio.wait_for(event.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                return None
            return result_box[0] if result_box else None
        finally:
            self._pending_access_request_events.pop(validated["request_id"], None)
            self._pending_access_request_tasks.pop(validated["request_id"], None)

    async def send_access_withdraw(
        self,
        *,
        access_request_id: str,
        reason: Optional[str] = None,
        authority: Optional[Mapping[str, Any]] = None,
        timeout: float = 10.0,
    ) -> dict[str, Any]:
        """Send a signed lead ``access.withdraw`` request to ``svc.team`` (A4)."""

        if self._access_withdraw_sender is None:
            raise RuntimeError(
                f"Cannot send protocol 1 access.withdraw for agent {self.agent_id} without a team request sender."
            )
        body: dict[str, Any] = {
            "request_id": new_id("aw"),
            "access_request_id": str(access_request_id).strip(),
        }
        cleaned_reason = str(reason or "").strip()
        if cleaned_reason:
            body["reason"] = cleaned_reason[:500]
        adapter, _ = body_model("access.withdraw")
        validated = cast(dict[str, Any], adapter.validate_python(body).model_dump(mode="json", exclude_none=True))
        return dict(await self._access_withdraw_sender(validated, authority, float(timeout)))

    async def request_custody_decide(
        self,
        *,
        task_id: str,
        seen_custody_token: int,
        target_agent_id: Optional[str] = None,
        target_pool: Optional[str] = None,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        """Send a signed ``custody.decide`` reassignment request to ``svc.team`` (Step 7b, A4)."""

        if self._custody_decide_sender is None:
            raise RuntimeError(
                f"Cannot send protocol 1 custody.decide for agent {self.agent_id} without a team request sender."
            )
        to_clause: dict[str, Any]
        if target_pool:
            to_clause = {"target": "pool", "pool": str(target_pool)}
        else:
            to_clause = {"target": "agent", "agent": str(target_agent_id or self.agent_id)}
        body: dict[str, Any] = {
            "request_id": new_id("custody_decide"),
            "task_id": str(task_id),
            "seen_custody_token": max(1, int(seen_custody_token)),
            "decision": {
                "type": "reassign",
                "to": to_clause,
            },
        }
        return dict(await self._custody_decide_sender(body, float(timeout)))

    async def rearm_awaiting_tasks_if_ready(self) -> int:
        """Re-arm recovered ``awaiting_custody`` tasks and start pending ``custody.decide`` takeovers once session is open (F10, A4)."""

        coordinator = self._custody_coordinator
        if coordinator is None or not self._session_ready:
            return 0
        try:
            identity = self._identity_provider()
        except Exception:
            return 0
        if self.agent_id not in getattr(identity, "sessions", ()):
            return 0

        async def _send_recovered_claim(
            tid: str,
            r_target: str,
            r_id: str,
            p_tid: Optional[str],
        ) -> None:
            await self.send_task_claimed(
                task_id=tid,
                reply_target=r_target,
                reply_id=r_id,
                parent_task_id=p_tid,
                recovered=True,
            )

        send_decide: Optional[Callable[[str, int], Awaitable[dict[str, Any]]]] = None
        if self._custody_decide_sender is not None:
            async def _send_decide(tid: str, seen_tok: int) -> dict[str, Any]:
                return await self.request_custody_decide(
                    task_id=tid,
                    seen_custody_token=seen_tok,
                    target_agent_id=self.agent_id,
                )

            send_decide = _send_decide

        adopt_on_approved = None
        if self._adopt_approved_takeover is not None:
            adopt_cb = self._adopt_approved_takeover

            async def _adopt_on_approved(
                takeover: Any,
                new_custody_token: int,
                already_ours: bool,
                *,
                allow_while_draining: bool = False,
            ) -> str:
                return await adopt_cb(
                    takeover,
                    int(new_custody_token),
                    bool(already_ours),
                    _send_recovered_claim,
                    allow_while_draining=allow_while_draining,
                )

            adopt_on_approved = _adopt_on_approved

        return await self._invoke_on_agent_loop(
            lambda: coordinator.rearm_awaiting_tasks_on_startup(
                send_recovered_claim=_send_recovered_claim,
                send_custody_decide=send_decide,
                lookup_custody_row=self._custody_row_lookup,
                adopt_on_approved=adopt_on_approved,
            )
        )

    def build_pool_receiver(
        self,
        *,
        js: Any,
        live: Any,
        dead_letter_setter: DeadLetterSetter,
        installation: str,
        runtime_id: str,
        refresh_trust_fn: Optional[Callable[[], Any]] = None,
        is_closing: Optional[Callable[[], bool]] = None,
    ) -> Optional[Protocol1DurableReceiver]:
        """Build the worker's ``pool~<team>~<agent_type>`` pull receiver on ``UA1_POOL_WORK_<team>`` (C09)."""

        if not self._pool_agent_type:
            return None
        transport = contract_transport()
        pool_qc = pool_consumer(transport, self.team_id, self._pool_agent_type)
        receiver = Receiver(
            installation,
            self.team_id,
            "pool",
            self._pool_agent_type,
            runtime_id,
            agent_role=self._agent_role,
        )
        pool_spec = DurableConsumerSpec.from_queue_consumer(
            pool_qc,
            name=f"p1:pool:{self.team_id}:{self._pool_agent_type}:{self.agent_id}",
            policy=FetchPolicy.WHEN_READY,
            ready=self._check_pool_ready,
        )
        closing_fn: Callable[[], bool] = (
            is_closing
            if is_closing is not None
            else (self._is_closing if self._is_closing is not None else (lambda: False))
        )
        return Protocol1DurableReceiver(
            spec=pool_spec,
            js=js,
            live=live,
            receiver=receiver,
            handler=self.handle_pool_delivery,
            replay_ledger=self._replay_ledger,
            dead_letter_setter=dead_letter_setter,
            outbox=self._outbox,
            signer_agent_id=self.agent_id,
            is_draining=self._is_host_draining,
            refresh_trust_fn=refresh_trust_fn,
            on_stopped=self._on_stopped,
            on_started=self._on_started,
            is_closing=closing_fn,
            logger=self._logger,
        )

    def _current_partition_tracker(self) -> Any:
        provider = self._partition_tracker_provider
        return provider() if callable(provider) else None

    def _wake_partition_waiters(self) -> None:
        for waiter in list(self._partition_waiters):
            if not waiter.done():
                waiter.set_result(None)
        self._partition_waiters.clear()

    async def _wait_for_partition_change(
        self,
        *,
        stop: asyncio.Event,
        drain_stop: asyncio.Event,
        tracker: Any = None,
        timeout: Optional[float] = None,
    ) -> None:
        """Wait until a partition/credential change, stop event, tracker readiness, or timeout fires."""

        if stop.is_set() or drain_stop.is_set():
            return
        loop = asyncio.get_running_loop()
        waiter: asyncio.Future[None] = loop.create_future()
        self._partition_waiters.add(waiter)
        event_tasks: list[asyncio.Task[Any]] = [asyncio.create_task(stop.wait())]
        if drain_stop is not stop:
            event_tasks.append(asyncio.create_task(drain_stop.wait()))
        ready_ev = getattr(tracker, "ready", None) if tracker is not None else None
        if isinstance(ready_ev, asyncio.Event) and not ready_ev.is_set():
            event_tasks.append(asyncio.create_task(ready_ev.wait()))
        waitables: set[asyncio.Future[Any]] = {waiter, *event_tasks}
        try:
            await asyncio.wait(waitables, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        finally:
            self._partition_waiters.discard(waiter)
            for task in event_tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*event_tasks, return_exceptions=True)

    def _record_deferred_unowned_gone_drain(
        self,
        old_agent_id: str,
        partition: int,
        *,
        log_skip: bool,
    ) -> bool:
        """Defer an unowned gone-agent drain in memory and exclude it from ``active_gone_agent_drains()``."""

        with self._gone_drains_lock:
            if old_agent_id in self._completed_gone_drains:
                return False
            self._deferred_unowned_gone_drains[old_agent_id] = partition
        if log_skip and (old_agent_id, partition) not in self._logged_unowned_gone_drains:
            self._logged_unowned_gone_drains.add((old_agent_id, partition))
            self._logger.warning(
                "Skipping gone-agent protocol 1 consumer drain because this host lacks NATS permissions "
                "for its partition; it will drain automatically only if this process later acquires the "
                "partition (any non-empty leftover consumers remain observable via installation_authority "
                "event=agent_consumers_kept). event=agent_gone_lead_drain_skipped_unowned_partition "
                "team_id=%s old_agent_id=%s partition=%d new_agent_id=%s",
                self.team_id,
                old_agent_id,
                partition,
                self.agent_id,
            )
        return True

    async def drain_gone_agent_consumers(
        self,
        old_agent_id: str,
        *,
        js: Any,
        live: Any,
        dead_letter_setter: DeadLetterSetter,
        installation: str,
        runtime_id: str,
        stop: Optional[asyncio.Event] = None,
        partition_count: int = DEFAULT_PARTITION_COUNT,
        poll_interval: Optional[float] = None,
        quiescence_seconds: Optional[float] = None,
        refresh_trust_fn: Optional[Callable[[], Any]] = None,
    ) -> bool:
        """Run a gone lead's ``control~<old>`` and ``agent~<old>`` as ordinary receivers until empty past quiescence (decision 92, C30, F16).

        Returns ``True`` when both consumers genuinely drained to empty/missing, or ``False`` when stopped early.
        """

        if not old_agent_id or old_agent_id == self.agent_id:
            return True
        drain_stop = stop if stop is not None else asyncio.Event()
        interval = self._drain_poll_interval if poll_interval is None else max(0.01, float(poll_interval))
        quiescence = (
            self._drain_quiescence_seconds if quiescence_seconds is None else max(0.0, float(quiescence_seconds))
        )
        control_rx, inbox_rx = self._build_pair(
            target_agent_id=old_agent_id,
            js=js,
            live=live,
            dead_letter_setter=dead_letter_setter,
            installation=installation,
            runtime_id=runtime_id,
            partition_count=partition_count,
            taken_over=True,
            refresh_trust_fn=refresh_trust_fn,
        )
        child_stop = asyncio.Event()
        if drain_stop.is_set():
            child_stop.set()

        async def _forward_drain_stop() -> None:
            await drain_stop.wait()
            child_stop.set()

        forward_task: Optional[asyncio.Task[None]] = (
            None if child_stop.is_set() else asyncio.create_task(_forward_drain_stop())
        )
        control_task = asyncio.create_task(
            control_rx.run_until_empty(child_stop, poll_interval=interval, quiescence_seconds=quiescence),
            name=f"gone_drain_control_{old_agent_id}",
        )
        inbox_task = asyncio.create_task(
            inbox_rx.run_until_empty(child_stop, poll_interval=interval, quiescence_seconds=quiescence),
            name=f"gone_drain_inbox_{old_agent_id}",
        )
        pair_tasks = (control_task, inbox_task)
        try:
            results = await asyncio.gather(*pair_tasks)
        except BaseException:
            # F1: Ensure a partial failure or cancellation stops and unsubscribes the sibling
            # receiver before returning/raising so no consumer leaks across handover/key rotation.
            child_stop.set()
            for rx in (control_rx, inbox_rx):
                mark_stopping = getattr(rx, "mark_stopping", None)
                if callable(mark_stopping):
                    mark_stopping()
            pending = [task for task in pair_tasks if not task.done()]
            if pending:
                current = asyncio.current_task()
                if current is not None and current.cancelling():
                    for task in pending:
                        task.cancel()
                try:
                    await asyncio.gather(*pending, return_exceptions=True)
                except asyncio.CancelledError:
                    for task in pending:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    raise
            raise
        finally:
            if forward_task is not None:
                if not forward_task.done():
                    forward_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await forward_task
        completed = all(res is not False for res in results) and (
            any(res is True for res in results) or not drain_stop.is_set()
        )
        if completed:
            self._logger.info(
                "Finished draining taken-over gone-agent protocol 1 consumers. "
                "event=agent_gone_lead_consumers_drained team_id=%s old_agent_id=%s new_agent_id=%s",
                self.team_id,
                old_agent_id,
                self.agent_id,
            )
        return completed

    async def _wait_for_drain_stop(
        self,
        *,
        stop: asyncio.Event,
        drain_stop: asyncio.Event,
        timeout: Optional[float] = None,
    ) -> None:
        """Wait for bridge ``stop``, per-drain ``drain_stop``, or ``timeout`` without waking on unrelated partition churn."""

        if stop.is_set() or drain_stop.is_set():
            return
        event_tasks: list[asyncio.Task[Any]] = [asyncio.create_task(stop.wait())]
        if drain_stop is not stop:
            event_tasks.append(asyncio.create_task(drain_stop.wait()))
        try:
            await asyncio.wait(event_tasks, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in event_tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*event_tasks, return_exceptions=True)

    def _consume_gone_drain_stop_reason(
        self,
        handle: Optional[_GoneDrainHandle],
        old_agent_id: str,
        partition: int,
    ) -> Optional[str]:
        """Handle a pending ``stop_reason`` on ``handle``; returns ``'continue'``, ``'return'``, or ``None``."""

        if handle is None or handle.stop_reason is None:
            return None
        if handle.stop_reason == _GONE_DRAIN_STOP_DEFERRED:
            self._record_deferred_unowned_gone_drain(old_agent_id, partition, log_skip=False)
            return "return"
        if handle.stop_reason == _GONE_DRAIN_STOP_RECLASSIFY:
            handle.stop_reason = None
            handle.drain_stop = asyncio.Event()
            return "continue"
        return None

    async def _run_gone_agent_drain(
        self,
        old_agent_id: str,
        *,
        js: Any,
        live: Any,
        dead_letter_setter: DeadLetterSetter,
        installation: str,
        runtime_id: str,
        stop: asyncio.Event,
        partition_count: int,
        refresh_trust_fn: Optional[Callable[[], Any]] = None,
        host: Any = None,
        handle: Optional[_GoneDrainHandle] = None,
    ) -> None:
        """Run one gone-agent drain gated on partition ownership with bounded backoff retry until drained or stopped (C47, F16)."""

        partition = agent_partition(self.team_id, old_agent_id, partition_count)
        with self._gone_drains_lock:
            self._active_gone_drains.add(old_agent_id)
        attempt = 0
        try:
            while not stop.is_set():
                action = self._consume_gone_drain_stop_reason(handle, old_agent_id, partition)
                if action == "return":
                    return
                tracker = self._current_partition_tracker()
                state = classify_gone_drain_partition(host, partition, tracker=tracker)
                if state == GONE_DRAIN_PARTITION_UNOWNED:
                    self._record_deferred_unowned_gone_drain(old_agent_id, partition, log_skip=True)
                    return
                if state == GONE_DRAIN_PARTITION_PENDING:
                    drain_stop = handle.drain_stop if handle is not None else stop
                    await self._wait_for_partition_change(
                        stop=stop,
                        drain_stop=drain_stop,
                        tracker=tracker,
                    )
                    continue

                attempt_stop = handle.drain_stop if handle is not None else stop
                if attempt_stop.is_set():
                    action = self._consume_gone_drain_stop_reason(handle, old_agent_id, partition)
                    if action == "continue":
                        continue
                    return

                try:
                    if handle is not None:
                        handle.in_drain = True
                    try:
                        drained = await self.drain_gone_agent_consumers(
                            old_agent_id,
                            js=js,
                            live=live,
                            dead_letter_setter=dead_letter_setter,
                            installation=installation,
                            runtime_id=runtime_id,
                            stop=attempt_stop,
                            partition_count=partition_count,
                            refresh_trust_fn=refresh_trust_fn,
                        )
                    finally:
                        if handle is not None:
                            handle.in_drain = False
                    completed = (
                        bool(drained)
                        if drained is not None
                        else (not stop.is_set() and not attempt_stop.is_set())
                    )
                    if completed:
                        with self._gone_drains_lock:
                            self._completed_gone_drains.add(old_agent_id)
                            self._deferred_unowned_gone_drains.pop(old_agent_id, None)
                        return
                    is_closing = bool(
                        (self._is_closing is not None and self._is_closing())
                        or (self._active_drain_ctx is not None and self._active_drain_ctx.get("closing"))
                    )
                    if stop.is_set() or is_closing:
                        return
                    action = self._consume_gone_drain_stop_reason(handle, old_agent_id, partition)
                    if action == "return":
                        return
                    if action == "continue":
                        continue
                    if attempt_stop.is_set():
                        return
                    # F2: drain_gone_agent_consumers returned False unexpectedly while neither
                    # stopped, closing, nor reclassified/deferred; retry via bounded backoff.
                    raise RuntimeError(
                        f"Gone-agent consumer drain for {old_agent_id} exited early before completing"
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001 - retry transient drain failures with bounded backoff (F16)
                    if stop.is_set():
                        return
                    action = self._consume_gone_drain_stop_reason(handle, old_agent_id, partition)
                    if action == "return":
                        return
                    if action == "continue":
                        continue
                    next_state = classify_gone_drain_partition(
                        host, partition, tracker=self._current_partition_tracker()
                    )
                    if next_state == GONE_DRAIN_PARTITION_UNOWNED:
                        self._record_deferred_unowned_gone_drain(old_agent_id, partition, log_skip=True)
                        return
                    if next_state == GONE_DRAIN_PARTITION_PENDING:
                        continue
                    delay = self._drain_retry_backoff[min(attempt, len(self._drain_retry_backoff) - 1)]
                    attempt += 1
                    self._logger.warning(
                        "Taken-over gone-agent protocol 1 drain failed; retrying after backoff. "
                        "event=agent_gone_lead_drain_failed team_id=%s old_agent_id=%s new_agent_id=%s "
                        "attempt=%d retry_in_seconds=%.1f",
                        self.team_id,
                        old_agent_id,
                        self.agent_id,
                        attempt,
                        delay,
                        exc_info=True,
                    )
                    if handle is not None:
                        handle.in_backoff = True
                    try:
                        await self._wait_for_drain_stop(
                            stop=stop,
                            drain_stop=attempt_stop,
                            timeout=delay,
                        )
                    finally:
                        if handle is not None:
                            handle.in_backoff = False
        finally:
            if handle is not None and self._gone_drain_handles.get(old_agent_id) is handle:
                self._gone_drain_handles.pop(old_agent_id, None)
            with self._gone_drains_lock:
                self._active_gone_drains.discard(old_agent_id)
                completed_now = old_agent_id in self._completed_gone_drains
                if not completed_now:
                    self._started_gone_drains.discard(old_agent_id)
            if (
                not completed_now
                and handle is not None
                and handle.stop_reason == _GONE_DRAIN_STOP_DEFERRED
            ):
                self._record_deferred_unowned_gone_drain(old_agent_id, partition, log_skip=False)
                # C11: If the partition was already re-granted while a shielded drain finished
                # unsubscribing, schedule one re-check now that the handle and _started_gone_drains
                # are cleared so it resumes without waiting for another tracker/credential event.
                live_ctx = self._active_drain_ctx
                if (
                    live_ctx is not None
                    and not live_ctx.get("closing")
                    and not stop.is_set()
                    and not live_ctx["loop"].is_closed()
                ):
                    live_ctx["loop"].call_soon(self._on_partition_state_changed_on_host_loop)

    def _spawn_gone_agent_drains(
        self,
        *,
        js: Any,
        live: Any,
        dead_letter_setter: DeadLetterSetter,
        installation: str,
        runtime_id: str,
        partition_count: int,
        stop: asyncio.Event,
        agent_ids: Optional[Sequence[str]] = None,
        refresh_trust_fn: Optional[Callable[[], Any]] = None,
        host: Any = None,
    ) -> list[asyncio.Task[None]]:
        with self._gone_drains_lock:
            targets = self._gone_agent_ids if agent_ids is None else tuple(agent_ids)
        tracker = self._current_partition_tracker()
        tasks: list[asyncio.Task[None]] = []
        for old_agent_id in targets:
            if not old_agent_id or old_agent_id == self.agent_id:
                continue
            with self._gone_drains_lock:
                if (
                    old_agent_id in self._started_gone_drains
                    or old_agent_id in self._completed_gone_drains
                ):
                    continue
            partition = agent_partition(self.team_id, old_agent_id, partition_count)
            state = classify_gone_drain_partition(host, partition, tracker=tracker)
            if state == GONE_DRAIN_PARTITION_UNOWNED:
                self._record_deferred_unowned_gone_drain(old_agent_id, partition, log_skip=True)
                continue
            with self._gone_drains_lock:
                if (
                    old_agent_id in self._started_gone_drains
                    or old_agent_id in self._completed_gone_drains
                ):
                    continue
                self._started_gone_drains.add(old_agent_id)
                self._deferred_unowned_gone_drains.pop(old_agent_id, None)
            drain_stop = asyncio.Event()
            handle = _GoneDrainHandle(
                old_agent_id=old_agent_id,
                partition=partition,
                drain_stop=drain_stop,
                task=cast(asyncio.Task[None], None),
            )
            task = asyncio.create_task(
                self._run_gone_agent_drain(
                    old_agent_id,
                    js=js,
                    live=live,
                    dead_letter_setter=dead_letter_setter,
                    installation=installation,
                    runtime_id=runtime_id,
                    stop=stop,
                    partition_count=partition_count,
                    refresh_trust_fn=refresh_trust_fn,
                    host=host,
                    handle=handle,
                ),
                name=f"agent_p1_gone_drain_{self.team_id}_{old_agent_id}",
            )
            handle.task = task
            self._gone_drain_handles[old_agent_id] = handle
            tasks.append(task)
        return tasks

    def request_gone_agent_drains(self, gone_agent_ids: Sequence[str]) -> tuple[str, ...]:
        """Record gone lead IDs recovered after attach and trigger their consumer drains (C42).

        Safe to call from any thread/event loop before or after ``run()`` has started.
        Returns the newly scheduled gone agent IDs.
        """

        cleaned = tuple(
            aid for aid in dict.fromkeys(gone_agent_ids) if aid and aid != self.agent_id
        )
        if not cleaned:
            return ()
        with self._gone_drains_lock:
            existing = set(self._gone_agent_ids)
            added = tuple(aid for aid in cleaned if aid not in existing)
            if added:
                self._gone_agent_ids = (*self._gone_agent_ids, *added)
            pending = tuple(
                aid
                for aid in cleaned
                if aid not in self._started_gone_drains and aid not in self._completed_gone_drains
            )
        ctx = self._active_drain_ctx
        if ctx is None or not pending:
            return added

        def _spawn_on_host_loop() -> None:
            live_ctx = self._active_drain_ctx
            if live_ctx is None or live_ctx.get("closing") or live_ctx["stop"].is_set():
                return
            live_ctx["gone_tasks"][:] = [t for t in live_ctx["gone_tasks"] if not t.done()]
            spawned = self._spawn_gone_agent_drains(
                js=live_ctx["js"],
                live=live_ctx["live"],
                dead_letter_setter=live_ctx["setter"],
                installation=live_ctx["installation"],
                runtime_id=live_ctx["runtime_id"],
                partition_count=live_ctx["partition_count"],
                stop=live_ctx["stop"],
                agent_ids=pending,
                refresh_trust_fn=live_ctx.get("refresh_trust_fn"),
                host=live_ctx.get("host"),
            )
            live_ctx["gone_tasks"].extend(spawned)

        host_loop: asyncio.AbstractEventLoop = ctx["loop"]
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is host_loop:
            _spawn_on_host_loop()
        elif not host_loop.is_closed():
            host_loop.call_soon_threadsafe(_spawn_on_host_loop)
        return added

    async def stop_gone_agent_drains_for_partitions(self, partitions: Collection[int]) -> tuple[str, ...]:
        """Stop active/pending gone-agent drains on ``partitions`` and await clean receiver unsubscribe.

        Moves non-completed drains on ``partitions`` into the in-memory deferred unowned map so they
        stop touching JetStream before NATS key rotation and can resume if this process later
        acquires the partition. Safe to await from any event loop.
        """

        target_partitions = frozenset(int(p) for p in partitions)
        if not target_partitions:
            return ()
        ctx = self._active_drain_ctx
        if ctx is None:
            return ()
        host_loop: asyncio.AbstractEventLoop = ctx["loop"]
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if host_loop.is_running() and host_loop is not running_loop:
            fut = asyncio.run_coroutine_threadsafe(
                self._stop_gone_agent_drains_on_host_loop(target_partitions),
                host_loop,
            )
            return await asyncio.wrap_future(fut)
        return await self._stop_gone_agent_drains_on_host_loop(target_partitions)

    async def _stop_gone_agent_drains_on_host_loop(self, target_partitions: frozenset[int]) -> tuple[str, ...]:
        matching = [
            handle
            for handle in list(self._gone_drain_handles.values())
            if handle.partition in target_partitions
        ]
        for handle in matching:
            handle.stop_reason = _GONE_DRAIN_STOP_DEFERRED
            handle.drain_stop.set()
        self._wake_partition_waiters()
        if matching:
            # Shield drain tasks so an outer handover timeout lets receivers finish unsubscribing
            # cleanly rather than cancelling them mid-unsubscribe (C08).
            await asyncio.gather(*(asyncio.shield(handle.task) for handle in matching), return_exceptions=True)

        stopped_ids: list[str] = []
        for handle in matching:
            stopped_ids.append(handle.old_agent_id)
            if handle.old_agent_id in self._gone_drain_handles:
                continue
            if self._record_deferred_unowned_gone_drain(
                handle.old_agent_id,
                handle.partition,
                log_skip=False,
            ):
                self._logger.info(
                    "Stopped gone-agent protocol 1 consumer drain for partition handover or drop. "
                    "event=agent_gone_lead_drain_stopped_for_handover team_id=%s old_agent_id=%s "
                    "partition=%d new_agent_id=%s",
                    self.team_id,
                    handle.old_agent_id,
                    handle.partition,
                    self.agent_id,
                )

        ctx = self._active_drain_ctx
        if ctx is not None:
            partition_count = int(ctx["partition_count"])
            with self._gone_drains_lock:
                known_ids = self._gone_agent_ids
            for old_agent_id in known_ids:
                if old_agent_id in self._gone_drain_handles:
                    continue
                part = agent_partition(self.team_id, old_agent_id, partition_count)
                if part in target_partitions:
                    self._record_deferred_unowned_gone_drain(old_agent_id, part, log_skip=False)

        return tuple(stopped_ids)

    def notify_credential_partitions_changed(
        self,
        credential_partitions: Optional[Collection[int]] = None,
    ) -> None:
        """Notify the bridge that host NATS credential partitions or tracker ownership changed.

        Always consults live ``host.credential_partitions`` and tracker snapshots on the host loop
        (``credential_partitions`` is accepted for caller clarity/compatibility without duplicating
        state): wakes pending drains, stops any active drain whose partition is no longer granted,
        and resumes deferred drains whose partition is now granted or pending.
        """

        _ = credential_partitions
        ctx = self._active_drain_ctx
        if ctx is None:
            return
        host_loop: asyncio.AbstractEventLoop = ctx["loop"]
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is host_loop:
            self._on_partition_state_changed_on_host_loop()
        elif not host_loop.is_closed():
            host_loop.call_soon_threadsafe(self._on_partition_state_changed_on_host_loop)

    def _on_partition_state_changed_on_host_loop(self) -> None:
        live_ctx = self._active_drain_ctx
        if live_ctx is None or live_ctx.get("closing") or live_ctx["stop"].is_set():
            return
        host = live_ctx.get("host")
        tracker = self._current_partition_tracker()
        self._wake_partition_waiters()

        for handle in list(self._gone_drain_handles.values()):
            state = classify_gone_drain_partition(host, handle.partition, tracker=tracker)
            if (handle.in_drain or handle.in_backoff) and state != GONE_DRAIN_PARTITION_GRANTED:
                if handle.stop_reason != _GONE_DRAIN_STOP_DEFERRED:
                    handle.stop_reason = (
                        _GONE_DRAIN_STOP_DEFERRED
                        if state == GONE_DRAIN_PARTITION_UNOWNED
                        else _GONE_DRAIN_STOP_RECLASSIFY
                    )
                handle.drain_stop.set()

        with self._gone_drains_lock:
            deferred_snapshot = list(self._deferred_unowned_gone_drains.items())
            completed = set(self._completed_gone_drains)
            started = set(self._started_gone_drains)

        resumable = [
            old_agent_id
            for old_agent_id, part in deferred_snapshot
            if old_agent_id not in completed
            and old_agent_id not in started
            and classify_gone_drain_partition(host, part, tracker=tracker)
            in (GONE_DRAIN_PARTITION_GRANTED, GONE_DRAIN_PARTITION_PENDING)
        ]
        if resumable:
            live_ctx["gone_tasks"][:] = [t for t in live_ctx["gone_tasks"] if not t.done()]
            spawned = self._spawn_gone_agent_drains(
                js=live_ctx["js"],
                live=live_ctx["live"],
                dead_letter_setter=live_ctx["setter"],
                installation=live_ctx["installation"],
                runtime_id=live_ctx["runtime_id"],
                partition_count=live_ctx["partition_count"],
                stop=live_ctx["stop"],
                agent_ids=resumable,
                refresh_trust_fn=live_ctx.get("refresh_trust_fn"),
                host=host,
            )
            live_ctx["gone_tasks"].extend(spawned)

    async def run(
        self,
        host: Any,
        stop: asyncio.Event,
        *,
        run_on_agent_loop: Optional[AgentLoopRunner] = None,
        host_accepting_work: Optional[Callable[[], bool]] = None,
        partition_tracker_provider: Optional[Callable[[], Any]] = None,
    ) -> None:
        """Start own control before inbox (decision 54), run gone-lead consumers beside them (C30), and drain outbox."""

        assert host.live is not None
        js = jetstream_for_host(host)
        setter = DeadLetterSetter(host.live)
        partition_count = self._partition_count_for(host)
        installation = host.identity.installation
        runtime_id = host.identity.runtime
        refresh_trust = getattr(host, "refresh_trust", None)
        refresh_trust_fn = refresh_trust if callable(refresh_trust) else None

        previous_loop_runner = self._run_on_agent_loop
        previous_host_accepting = self._host_accepting_work
        previous_tracker_provider = self._partition_tracker_provider
        if run_on_agent_loop is not None:
            self._run_on_agent_loop = run_on_agent_loop
        if host_accepting_work is not None:
            self._host_accepting_work = host_accepting_work
        if partition_tracker_provider is not None:
            self._partition_tracker_provider = partition_tracker_provider

        drain_task: Optional[asyncio.Task[None]] = None
        if self._owns_outbox_drainer:
            drain_task = asyncio.create_task(
                self._outbox.run_drainer(stop),
                name=f"agent_p1_outbox_drain_{self.team_id}_{self.agent_id}",
            )
        def _receiver_is_closing() -> bool:
            return bool(stop.is_set() or (self._is_closing is not None and self._is_closing()))

        control_rx, inbox_rx = self.build_receivers(
            js=js,
            live=host.live,
            dead_letter_setter=setter,
            installation=installation,
            runtime_id=runtime_id,
            partition_count=partition_count,
            refresh_trust_fn=refresh_trust_fn,
            is_closing=_receiver_is_closing,
        )
        pool_rx = self.build_pool_receiver(
            js=js,
            live=host.live,
            dead_letter_setter=setter,
            installation=installation,
            runtime_id=runtime_id,
            refresh_trust_fn=refresh_trust_fn,
            is_closing=_receiver_is_closing,
        )
        started_control = False
        started_inbox = False
        started_pool = False
        gone_tasks: list[asyncio.Task[None]] = []
        with self._gone_drains_lock:
            self._started_gone_drains.clear()
        self._gone_drain_handles.clear()
        try:
            if not stop.is_set():
                # Decision 54 & C30: start own control queue FIRST, then own inbox, then pool, then gone-lead drains.
                await control_rx.start()
                started_control = True
                await inbox_rx.start()
                started_inbox = True
                if pool_rx is not None and not self._pool_stopped:
                    await pool_rx.start()
                    stop_pool_now = False
                    with self._pool_rx_lock:
                        if self._pool_stopped:
                            # C46: stop_pool_receiver() fired while pool_rx.start() was suspended;
                            # stop it immediately instead of recording it as active.
                            stop_pool_now = True
                        else:
                            started_pool = True
                            self._active_pool_rx = pool_rx
                            self._active_pool_loop = asyncio.get_running_loop()
                    if stop_pool_now:
                        await pool_rx.stop()
                self._session_ready = True
                # F10 (FA-1/CON-6): Re-arm recovered awaiting_custody tasks after host join/session open
                # and receiver bind so recovered claims and timeout handbacks have a live identity.
                try:
                    await self.rearm_awaiting_tasks_if_ready()
                except Exception:
                    self._logger.exception(
                        "Failed to re-arm awaiting_custody protocol 1 tasks after bridge start. "
                        "event=agent_p1_startup_rearm_failed team_id=%s agent_id=%s",
                        self.team_id,
                        self.agent_id,
                    )
                self._active_drain_ctx = {
                    "loop": asyncio.get_running_loop(),
                    "host": host,
                    "js": js,
                    "live": host.live,
                    "setter": setter,
                    "installation": installation,
                    "runtime_id": runtime_id,
                    "partition_count": partition_count,
                    "stop": stop,
                    "gone_tasks": gone_tasks,
                    "refresh_trust_fn": refresh_trust_fn,
                }
                gone_tasks.extend(
                    self._spawn_gone_agent_drains(
                        js=js,
                        live=host.live,
                        dead_letter_setter=setter,
                        installation=installation,
                        runtime_id=runtime_id,
                        partition_count=partition_count,
                        stop=stop,
                        refresh_trust_fn=refresh_trust_fn,
                        host=host,
                    )
                )
                await stop.wait()
        finally:
            self._session_ready = False
            if self._active_drain_ctx is not None:
                self._active_drain_ctx["closing"] = True
            for handle in list(self._gone_drain_handles.values()):
                handle.drain_stop.set()
            self._wake_partition_waiters()
            if gone_tasks:
                for task in gone_tasks:
                    task.cancel()
                await asyncio.gather(*gone_tasks, return_exceptions=True)
            self._active_drain_ctx = None
            self._gone_drain_handles.clear()
            with self._pool_rx_lock:
                active_pool = self._active_pool_rx
                self._active_pool_rx = None
                self._active_pool_loop = None
            receivers_to_stop: list[Protocol1DurableReceiver] = []
            if started_pool and active_pool is not None:
                receivers_to_stop.append(active_pool)
            if started_inbox:
                receivers_to_stop.append(inbox_rx)
            if started_control:
                receivers_to_stop.append(control_rx)
            for rx in receivers_to_stop:
                mark_stopping = getattr(rx, "mark_stopping", None)
                if callable(mark_stopping):
                    mark_stopping()
            cancelled_stop: Optional[asyncio.CancelledError] = None
            for rx in receivers_to_stop:
                try:
                    await rx.stop()
                except asyncio.CancelledError as exc:
                    cancelled_stop = exc
                except Exception:
                    self._logger.debug(
                        "Error stopping agent protocol 1 durable receiver during shutdown. "
                        "event=agent_protocol1_receiver_stop_failed receiver=%s",
                        rx.spec.name,
                        exc_info=True,
                    )
            # F21 (FA-7): Only close the custody coordinator (cancelling armed confirmation timers)
            # on true shutdown, never on transient receiver bind errors that _supervise will retry.
            if stop.is_set() and self._custody_coordinator is not None:
                coordinator = self._custody_coordinator
                with contextlib.suppress(Exception):
                    await self._invoke_on_agent_loop(coordinator.close)
            if drain_task is not None:
                # Wait briefly for in-flight publishes to finish cleanly instead of aborting them (F7).
                await self._outbox.wait_in_flight(timeout=5.0)
                drain_task.cancel()
                await asyncio.gather(drain_task, return_exceptions=True)
            self._run_on_agent_loop = previous_loop_runner
            self._host_accepting_work = previous_host_accepting
            self._partition_tracker_provider = previous_tracker_provider
            if cancelled_stop is not None:
                raise cancelled_stop


def _select_live_signer_agent(
    identity: HostIdentity,
    *,
    source_agent_id: Optional[str],
    owner_agent: Any,
) -> Optional[str]:
    """Choose an agent id that currently holds an open session on ``identity`` (F14 / C76)."""

    sessions = identity.sessions
    if not sessions:
        return None
    if source_agent_id and source_agent_id in sessions:
        return source_agent_id
    owner_id = str(getattr(owner_agent, "id", "") or "").strip() or None
    if owner_id and owner_id in sessions:
        return owner_id
    return sorted(sessions)[0]


def _unexpired_authority(
    raw_authority: Any,
    *,
    now: datetime,
) -> Optional[Mapping[str, Any]]:
    """Keep an expired frame's authority token on the follow-up notice only while still valid (C76)."""

    if not isinstance(raw_authority, Mapping):
        return None
    raw_expires = raw_authority.get("expires_at")
    if not isinstance(raw_expires, str) or not raw_expires.strip():
        return None
    try:
        expires_at = parse_timestamp(raw_expires)
    except Exception:  # noqa: BLE001 - treat unparseable authority expiry as expired
        return None
    return raw_authority if expires_at > now else None


ExpiredToolSetupHandler = Callable[[Any, ToolSetupResultV1, str], Awaitable[None]]
ExpiredDelegationHandler = Callable[..., Any]
PoolRootFinalizer = Callable[[Any, str], Awaitable[bool]]
ConfirmationTimeoutHandbackHandler = Callable[..., Awaitable[Any]]
Protocol1TaskHandbackHandler = Callable[..., Awaitable[Any]]
PoolReadyChecker = Callable[[Any], bool]
_EXPIRED_TOOL_SETUP_HANDLER: Optional[ExpiredToolSetupHandler] = None
_EXPIRED_DELEGATION_HANDLER: Optional[ExpiredDelegationHandler] = None
_POOL_ROOT_FINALIZER: Optional[PoolRootFinalizer] = None
_CONFIRMATION_TIMEOUT_HANDBACK_HANDLER: Optional[ConfirmationTimeoutHandbackHandler] = None
_PROTOCOL1_TASK_HANDBACK_HANDLER: Optional[Protocol1TaskHandbackHandler] = None
_POOL_READY_CHECKER: Optional[PoolReadyChecker] = None
_FAIL_STALE_AFTER_CONFIRM_HANDLER: Optional[Callable[[Any, str], Awaitable[bool]]] = None
_ADOPT_APPROVED_TAKEOVER_HANDLER: Optional[Callable[..., Awaitable[str]]] = None
_TAKEOVER_SETTLED_HANDLER: Optional[Callable[[Any, Any, str], Awaitable[None]]] = None
_ADOPTED_TASK_GONE_HANDLER: Optional[Callable[[Any, Any, int], Awaitable[None]]] = None
_ADOPTED_TASK_DRAINING_HANDLER: Optional[Callable[[Any, Any, int], Awaitable[str]]] = None
_CONFIRMED_REDISPATCH_TAKEOVER_HANDLER: Optional[Callable[[Any, str], Awaitable[bool]]] = None
_MISSING_RUNTIME_LOOP = object()


def register_expired_tool_setup_handler(handler: Optional[ExpiredToolSetupHandler]) -> None:
    """Register the higher-layer setup-run handler invoked when an outbound ``tool.setup.request`` expires."""

    global _EXPIRED_TOOL_SETUP_HANDLER
    _EXPIRED_TOOL_SETUP_HANDLER = handler


def register_expired_delegation_handler(handler: Optional[ExpiredDelegationHandler]) -> None:
    """Register the higher-layer handler invoked when an outbound delegated ``task.request`` expires."""

    global _EXPIRED_DELEGATION_HANDLER
    _EXPIRED_DELEGATION_HANDLER = handler


def register_pool_root_finalizer(handler: Optional[PoolRootFinalizer]) -> None:
    """Register the higher-layer finalizer invoked after a pool root task receives ``custody.confirmed``."""

    global _POOL_ROOT_FINALIZER
    _POOL_ROOT_FINALIZER = handler


def register_confirmation_timeout_handback_handler(
    handler: Optional[ConfirmationTimeoutHandbackHandler],
) -> None:
    """Register the higher-layer handler invoked when a requester receives a confirmation-timeout handback."""

    global _CONFIRMATION_TIMEOUT_HANDBACK_HANDLER
    _CONFIRMATION_TIMEOUT_HANDBACK_HANDLER = handler


def register_protocol1_task_handback_handler(
    handler: Optional[Protocol1TaskHandbackHandler],
) -> None:
    """Register the higher-layer handler invoked for lease-loss / drain protocol 1 ``task.handback`` frames."""

    global _PROTOCOL1_TASK_HANDBACK_HANDLER
    _PROTOCOL1_TASK_HANDBACK_HANDLER = handler


def register_confirmed_redispatch_takeover_handler(
    handler: Optional[Callable[[Any, str], Awaitable[bool]]],
) -> None:
    """Register the higher-layer handler that moves a rerun's ``schedule_occurrences`` receipt after ``custody.confirmed`` (FA-6)."""

    global _CONFIRMED_REDISPATCH_TAKEOVER_HANDLER
    _CONFIRMED_REDISPATCH_TAKEOVER_HANDLER = handler


def register_pool_ready_checker(checker: Optional[PoolReadyChecker]) -> None:
    """Register the higher-layer predicate determining whether a worker may pull from its pool consumer."""

    global _POOL_READY_CHECKER
    _POOL_READY_CHECKER = checker


def register_protocol1_recovery_handlers(
    *,
    fail_stale_after_confirm: Optional[Callable[[Any, str], Awaitable[bool]]],
    adopt_approved_takeover: Optional[Callable[..., Awaitable[str]]],
    on_takeover_settled: Optional[Callable[[Any, Any, str], Awaitable[None]]] = None,
    on_adopted_task_gone: Optional[Callable[[Any, Any, int], Awaitable[None]]] = None,
    on_adopted_task_draining: Optional[Callable[[Any, Any, int], Awaitable[str]]] = None,
) -> None:
    """Register higher-layer ``runtime_recovery`` callbacks for custody confirmation and pre-adoption takeover (C36, C44)."""

    global _FAIL_STALE_AFTER_CONFIRM_HANDLER, _ADOPT_APPROVED_TAKEOVER_HANDLER
    global _TAKEOVER_SETTLED_HANDLER, _ADOPTED_TASK_GONE_HANDLER, _ADOPTED_TASK_DRAINING_HANDLER
    _FAIL_STALE_AFTER_CONFIRM_HANDLER = fail_stale_after_confirm
    _ADOPT_APPROVED_TAKEOVER_HANDLER = adopt_approved_takeover
    _TAKEOVER_SETTLED_HANDLER = on_takeover_settled
    _ADOPTED_TASK_GONE_HANDLER = on_adopted_task_gone
    _ADOPTED_TASK_DRAINING_HANDLER = on_adopted_task_draining


def _resolve_expired_tool_setup_handler() -> ExpiredToolSetupHandler:
    """Return the registered setup-run expiry handler, raising a retryable error if unregistered (F7)."""

    handler = _EXPIRED_TOOL_SETUP_HANDLER
    if handler is None:
        raise RuntimeError(
            "Expired tool.setup.request handler is not registered yet; deferring expiry recovery for retry."
        )
    return handler


def _resolve_expired_delegation_handler() -> ExpiredDelegationHandler:
    """Return the registered delegated ``task.request`` expiry handler, raising a retryable error if unregistered."""

    handler = _EXPIRED_DELEGATION_HANDLER
    if handler is None:
        raise RuntimeError(
            "Expired delegated task.request handler is not registered yet; deferring expiry recovery for retry."
        )
    return handler


def _resolve_pool_root_finalizer() -> PoolRootFinalizer:
    """Return the registered confirmed pool root-task finalizer."""

    handler = _POOL_ROOT_FINALIZER
    if handler is None:
        raise RuntimeError("Confirmed pool root-task finalizer is not registered yet.")
    return handler


def _resolve_confirmation_timeout_handback_handler() -> ConfirmationTimeoutHandbackHandler:
    """Return the registered protocol 1 confirmation-timeout handback handler."""

    handler = _CONFIRMATION_TIMEOUT_HANDBACK_HANDLER
    if handler is None:
        raise RuntimeError("Protocol 1 confirmation-timeout handback handler is not registered yet.")
    return handler


def _resolve_protocol1_task_handback_handler() -> Protocol1TaskHandbackHandler:
    """Return the registered protocol 1 lease-loss / drain ``task.handback`` handler."""

    handler = _PROTOCOL1_TASK_HANDBACK_HANDLER
    if handler is None:
        raise RuntimeError("Protocol 1 task.handback handler is not registered yet.")
    return handler


def _resolve_fail_stale_after_confirm_handler() -> Callable[[Any, str], Awaitable[bool]]:
    handler = _FAIL_STALE_AFTER_CONFIRM_HANDLER
    if handler is None:
        raise RuntimeError("Protocol 1 fail-stale-after-confirm handler is not registered yet.")
    return handler


def _resolve_adopt_approved_takeover_handler() -> Callable[..., Awaitable[str]]:
    handler = _ADOPT_APPROVED_TAKEOVER_HANDLER
    if handler is None:
        raise RuntimeError("Protocol 1 adopt-approved-takeover handler is not registered yet.")
    return handler


async def _run_task_manager_op(
    task_manager: Any,
    fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Execute one ``TaskManager`` operation through ``operations_runtime`` (``BlockingIOLane``) when available (F7 / CON-2)."""

    ops_runtime = getattr(task_manager, "operations_runtime", None)
    run_op = getattr(ops_runtime, "run", None)
    if callable(run_op):
        return await run_op(fn, *args, **kwargs)
    return fn(*args, **kwargs)


async def _run_on_owner_agent_loop(
    owner_agent: Any,
    coro_factory: Callable[[], Coroutine[Any, Any, Any]],
    *,
    kind: str,
    task_id: str,
    request_id: str,
    logger: logging.Logger,
) -> Any:
    """Run ``coro_factory`` on ``owner_agent._runtime_loop``; raise retryable ``RuntimeError`` when unavailable (F6, F7)."""

    if owner_agent is None:
        raise RuntimeError(
            f"No live agent is available to handle expired {kind} "
            f"(task_id={task_id}, request_id={request_id})."
        )
    raw_loop: Any = getattr(owner_agent, "_runtime_loop", _MISSING_RUNTIME_LOOP)
    current_loop = asyncio.get_running_loop()
    if raw_loop is _MISSING_RUNTIME_LOOP or raw_loop is current_loop:
        return await coro_factory()
    if raw_loop is None or raw_loop.is_closed() or not raw_loop.is_running():
        logger.warning(
            "Deferring expired %s recovery because the agent's event loop is not running. "
            "event=agent_protocol1_outbox_expired_setup_loop_stopped kind=%s task_id=%s request_id=%s",
            kind,
            kind,
            task_id,
            request_id,
        )
        raise RuntimeError(
            f"Agent event loop is not running for expired {kind} "
            f"(task_id={task_id}, request_id={request_id})."
        )
    future: Any = asyncio.run_coroutine_threadsafe(coro_factory(), raw_loop)
    try:
        return await asyncio.wrap_future(future)
    except asyncio.CancelledError:
        current_task = asyncio.current_task()
        if current_task is not None and current_task.cancelling():
            future.cancel()
            raise
        logger.warning(
            "Agent event loop cancelled expired %s recovery; will retry on backoff. "
            "event=agent_protocol1_outbox_expired_loop_cancelled kind=%s task_id=%s request_id=%s",
            kind,
            kind,
            task_id,
            request_id,
        )
        raise RuntimeError(
            f"Agent event loop cancelled expired {kind} recovery "
            f"(task_id={task_id}, request_id={request_id})."
        ) from None


async def _fail_expired_tool_setup_run_piece(
    owner_agent: Any,
    *,
    body: Mapping[str, Any],
    task_id: str,
    setup_request_id: str,
    logger: logging.Logger,
) -> None:
    """Fail any waiting ``ToolSetupRunV1`` piece whose outbound ``tool.setup.request`` expired unsent (C06, F7)."""

    if not task_id or not setup_request_id:
        return
    setup = body.get("setup")
    if not isinstance(setup, Mapping):
        return
    tool_id = str(body.get("tool_id") or "").strip()
    kind = str(setup.get("type") or "").strip()
    owner = str(setup.get("owner") or "").strip()
    if not tool_id or not kind or not owner:
        return
    handler = _resolve_expired_tool_setup_handler()
    expired_result = ToolSetupResultV1(
        setup_request_id=setup_request_id,
        status=TOOL_SETUP_UNAVAILABLE,
        parent_task_id=task_id,
        tool_id=tool_id,
        kind=kind,
        owner=owner,
        source=TOOL_SETUP_SOURCE_TASK,
        attempt=1,
        needs_administrator=False,
        reason_code="delivery_expired",
        message="The tool setup request expired before reaching the gateway.",
        step_id=_optional_str(setup, "step_id"),
    )

    async def _advance_setup_run() -> None:
        await handler(owner_agent, expired_result, task_id)

    try:
        await _run_on_owner_agent_loop(
            owner_agent,
            _advance_setup_run,
            kind="tool.setup.request",
            task_id=task_id,
            request_id=setup_request_id,
            logger=logger,
        )
    except Exception:
        logger.warning(
            "Could not advance ToolSetupRunV1 after expired tool.setup.request outbox entry; will retry. "
            "event=agent_protocol1_outbox_expired_setup_update_failed task_id=%s setup_request_id=%s",
            task_id,
            setup_request_id,
            exc_info=True,
        )
        raise


def _internal_flow_for_wire_credential_form(flow: Any) -> str:
    raw = str(flow.get("type") or "").strip().lower() if isinstance(flow, Mapping) else ""
    if raw == "delete":
        return "credential_deletion"
    if raw == "manual_signup":
        return "manual_signup"
    return "credential_collection"


async def _fail_expired_credential_form_request(
    owner_agent: Any,
    *,
    entry: DurableOutboxEntry,
    body: Mapping[str, Any],
    task_id: str,
    form_id: str,
    source_agent_id: Optional[str],
    logger: logging.Logger,
) -> None:
    """Admit or apply a synthetic ``credential_unavailable`` outcome when ``credential.form.request`` expires unsent (F6 / FA-1)."""

    if not task_id or not form_id:
        return
    flow = body.get("flow")
    service_name = str(flow.get("service_name") or "").strip() if isinstance(flow, Mapping) else ""
    credential_key = str(flow.get("credential_key") or "").strip() if isinstance(flow, Mapping) else ""
    display_name = _optional_str(flow, "display_name") if isinstance(flow, Mapping) else None
    internal_flow = _internal_flow_for_wire_credential_form(flow)
    continue_task = bool(body.get("continue_task", False))
    expired_message = "The credential form request expired before reaching the gateway."
    expired_result = SecureCredentialCollectionResult(
        credential_request_id=form_id,
        status="credential_unavailable",
        credential_key=credential_key or "unknown",
        service_name=service_name or "credential service",
        display_name=display_name,
        parent_task_id=task_id,
        message=expired_message,
        error=expired_message,
        metadata={"flow": internal_flow, "reason_code": "delivery_expired"},
        continue_task=continue_task,
    )
    target_agent_id = str(getattr(owner_agent, "id", "") or source_agent_id or "").strip()
    synthetic_id = f"outbox_expired:{entry.message_id}"
    synthetic_envelope = MessageEnvelope(
        msg_header=MessageHeader(
            message_id=synthetic_id,
            from_agent_id="gateway",
            to_routing_path=target_agent_id,
            idempotency_key=synthetic_id,
            verified_issuer_kind="gateway",
        ),
        msg_meta=MessageMeta(
            from_agent_name="gateway",
            requester_type=RequesterType.USER_REQUESTER,
            is_response_requested=False,
        ),
        msg_content=expired_result,
    )

    async def _deliver_expired_credential_result() -> None:
        deferred_inbox = getattr(owner_agent, "deferred_inbox", None)
        admit = getattr(deferred_inbox, "admit", None)
        if callable(admit):
            await admit(synthetic_envelope)
            if hasattr(owner_agent, "_pending_work_requested") and hasattr(owner_agent, "_should_exit"):
                from custom_agents.pending_work_runtime import schedule_pending_work

                schedule_pending_work(owner_agent)
            return
        handle_result = getattr(owner_agent, "_handle_secure_credential_collection_result", None)
        if callable(handle_result):
            await handle_result(
                credential_result=expired_result,
                incoming_msg_header=synthetic_envelope.msg_header,
                incoming_msg_meta=synthetic_envelope.msg_meta,
            )
            return
        logger.warning(
            "Skipped applying synthetic credential_unavailable outcome because the owner agent exposes neither deferred_inbox nor _handle_secure_credential_collection_result. "
            "event=agent_protocol1_outbox_expired_credential_handler_missing task_id=%s form_id=%s",
            task_id,
            form_id,
        )

    try:
        await _run_on_owner_agent_loop(
            owner_agent,
            _deliver_expired_credential_result,
            kind="credential.form.request",
            task_id=task_id,
            request_id=form_id,
            logger=logger,
        )
    except Exception:
        logger.warning(
            "Could not apply expired credential.form.request failure outcome on agent loop; will retry. "
            "event=agent_protocol1_outbox_expired_credential_update_failed task_id=%s form_id=%s",
            task_id,
            form_id,
            exc_info=True,
        )
        raise

    # C68: close the lead's display-only credential_form / other_request_form wait when outbox expires it.
    try:
        tm = getattr(owner_agent, "task_manager", None)
        runtime_store = getattr(tm, "runtime_state_store", None) if tm is not None else None
        team_id_val = str(getattr(owner_agent, "team_id", "") or "").strip()
        agent_id_val = str(getattr(owner_agent, "id", "") or source_agent_id or "").strip()
        if runtime_store is not None and team_id_val and agent_id_val:
            from custom_agents.work_ledger import WorkLedger

            ledger = WorkLedger(
                repository=runtime_store,
                team_id=team_id_val,
                owner_agent_id=agent_id_val,
            )
            await asyncio.to_thread(
                ledger.close_credential_form_wait,
                form_id=form_id,
                status="expired",
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Could not close expired credential form wait in WorkLedger. "
            "event=agent_protocol1_outbox_expired_credential_wait_close_failed task_id=%s form_id=%s error=%s",
            task_id,
            form_id,
            exc,
        )


_EXPIRED_AGENT_OUTBOX_KINDS = frozenset(
    {"task.request", "task.result", "task.question", "credential.form.request", "tool.setup.request"}
)
_EXPIRED_OUTBOX_NOTICE_TEXT: Mapping[str, str] = {
    "task.result": "The final answer for your task could not be delivered before it expired.",
    "task.question": "A question for your task could not be delivered before it expired.",
    "credential.form.request": "A secure credential form request for your task could not be delivered before it expired.",
    "tool.setup.request": "A tool setup request for your task could not be delivered before it expired.",
}


async def _fail_expired_delegated_task_request(
    owner_agent: Any,
    *,
    entry: DurableOutboxEntry,
    body: Mapping[str, Any],
    task_id: str,
    team_id: str,
    logger: logging.Logger,
) -> None:
    """Close an expired unsent delegated ``task.request`` via ``end_unpublished_delegation`` (Step 1 / C27)."""

    raw_work = body.get("work")
    work: Mapping[str, Any] = raw_work if isinstance(raw_work, Mapping) else {}
    parent_task_id = str(
        work.get("parent_task_id") or entry.correlation.get("parent_task_id") or ""
    ).strip()
    copy_published = entry.copy_published_at_utc is not None
    logger.warning(
        "Delegated protocol 1 task.request expired unsent before reaching its target. "
        "event=agent_protocol1_delegated_task_expired_unsent team_id=%s task_id=%s "
        "parent_task_id=%s message_id=%s copy_published=%s reason=%s",
        team_id,
        task_id or "-",
        parent_task_id or "-",
        entry.message_id,
        copy_published,
        entry.last_error or "expired",
    )
    if not task_id or not parent_task_id:
        return
    end_unpublished_delegation = _resolve_expired_delegation_handler()

    async def _close_delegation() -> None:
        task_manager = getattr(owner_agent, "task_manager", None)
        if task_manager is None:
            raise RuntimeError(
                f"Owner agent has no task_manager to handle expired task.request "
                f"(task_id={task_id}, parent_task_id={parent_task_id})."
            )
        outcome = await _run_task_manager_op(
            task_manager,
            lambda: end_unpublished_delegation(
                owner_agent,
                subtask_id=task_id,
                parent_task_id=parent_task_id,
                error=entry.last_error or "expired",
            ),
        )
        ended = bool(getattr(outcome, "ended", False))
        logger.info(
            "Processed expired unsent delegated task.request locally. "
            "event=agent_protocol1_delegated_task_expired_settled team_id=%s task_id=%s "
            "parent_task_id=%s copy_published=%s ended=%s claimed_by=%s",
            team_id,
            task_id,
            parent_task_id,
            copy_published,
            ended,
            getattr(outcome, "claimed_by", None) or "-",
        )
        if ended:
            resume_parent = getattr(owner_agent, "_resume_parent_task_if_ready", None)
            if callable(resume_parent):
                if hasattr(owner_agent, "_owned_tasks") and hasattr(owner_agent, "_should_exit"):
                    from custom_agents.pending_work_runtime import start_owned_task

                    async def _run_parent_resume() -> None:
                        result = resume_parent(parent_task_id)
                        if inspect.isawaitable(result):
                            await result

                    start_owned_task(
                        owner_agent,
                        _run_parent_resume,
                        name=f"expired-delegation-resume:{parent_task_id}",
                    )
                else:
                    result = resume_parent(parent_task_id)
                    if inspect.isawaitable(result):
                        await result
            elif hasattr(owner_agent, "_pending_work_requested") and hasattr(owner_agent, "_should_exit"):
                from custom_agents.pending_work_runtime import schedule_pending_work

                schedule_pending_work(owner_agent)

    try:
        await _run_on_owner_agent_loop(
            owner_agent,
            _close_delegation,
            kind=entry.kind,
            task_id=task_id,
            request_id=entry.message_id,
            logger=logger,
        )
    except Exception:
        logger.warning(
            "Could not process expired delegated task.request on owner agent loop; will retry. "
            "event=agent_protocol1_delegated_task_expired_retry team_id=%s task_id=%s "
            "parent_task_id=%s message_id=%s",
            team_id,
            task_id,
            parent_task_id,
            entry.message_id,
            exc_info=True,
        )
        raise


async def handle_agent_outbox_expired(
    entry: DurableOutboxEntry,
    *,
    team_id: str,
    outbox_provider: Callable[[], Optional[Protocol1DurableOutbox]],
    agent_lookup: Callable[[Optional[str]], Any],
    logger: logging.Logger = _LOGGER,
) -> None:
    """Record failed delivery on task state, close unsent waiting questions/setups, and enqueue ``person.notify`` (F14, C06)."""

    logger.error(
        "Agent protocol 1 durable outbox entry expired unsent. "
        "event=agent_protocol1_outbox_expired team_id=%s kind=%s message_id=%s task_id=%s reason=%s",
        team_id,
        entry.kind,
        entry.message_id,
        entry.task_id or "-",
        entry.last_error or "expired",
    )
    if entry.kind not in _EXPIRED_AGENT_OUTBOX_KINDS:
        return

    parsed_frame: Optional[Mapping[str, Any]] = None
    body = entry.body_dict() if hasattr(entry, "body_dict") else None
    if not isinstance(body, Mapping):
        try:
            raw_parsed = json.loads(entry.primary_frame_text)
        except Exception:  # noqa: BLE001 - malformed saved frame cannot be parsed further
            return
        if not isinstance(raw_parsed, Mapping):
            return
        parsed_frame = raw_parsed
        raw_body = parsed_frame.get("body")
        if not isinstance(raw_body, Mapping):
            return
        body = raw_body
    task_id = str(entry.task_id or body.get("task_id") or "").strip()
    question_id = str(body.get("question_id") or entry.correlation.get("question_id") or "").strip()
    setup_request_id = str(body.get("setup_request_id") or entry.correlation.get("setup_request_id") or "").strip()
    form_id = str(body.get("form_id") or entry.correlation.get("form_id") or "").strip()
    source_agent_id = str(entry.correlation.get("agent_id") or "").strip() or None
    reply_edge = str(entry.correlation.get("reply_edge") or "").strip()
    if not reply_edge and entry.primary_subject.startswith(f"ua.v1.{team_id}."):
        parts = entry.primary_subject.split(".")
        if len(parts) >= 7 and parts[4] == "work" and parts[5] == "edge":
            reply_edge = parts[6]

    unrecoverable_pending_sign = entry.last_error_code == REASON_PENDING_SIGN_UNRECOVERABLE
    owner_agent = agent_lookup(source_agent_id)
    if entry.kind == "task.request":
        if owner_agent is None and unrecoverable_pending_sign:
            logger.warning(
                "Skipping local delegation cleanup for unrecoverable pending_sign task.request because "
                "no owner agent or team lead is hosted on this process. "
                "event=agent_protocol1_outbox_expired_owner_absent team_id=%s kind=%s task_id=%s "
                "message_id=%s source_agent_id=%s",
                team_id,
                entry.kind,
                task_id or "-",
                entry.message_id,
                source_agent_id or "-",
            )
            return
        await _fail_expired_delegated_task_request(
            owner_agent,
            entry=entry,
            body=body,
            task_id=task_id,
            team_id=team_id,
            logger=logger,
        )
        return
    if entry.kind == "tool.setup.request":
        if owner_agent is None and unrecoverable_pending_sign:
            logger.warning(
                "Skipping local tool setup cleanup for unrecoverable pending_sign tool.setup.request "
                "because no owner agent or team lead is hosted on this process. "
                "event=agent_protocol1_outbox_expired_owner_absent team_id=%s kind=%s task_id=%s "
                "message_id=%s source_agent_id=%s",
                team_id,
                entry.kind,
                task_id or "-",
                entry.message_id,
                source_agent_id or "-",
            )
        else:
            await _fail_expired_tool_setup_run_piece(
                owner_agent,
                body=body,
                task_id=task_id,
                setup_request_id=setup_request_id,
                logger=logger,
            )
    elif entry.kind == "credential.form.request":
        if owner_agent is None and unrecoverable_pending_sign:
            logger.warning(
                "Skipping local credential form cleanup for unrecoverable pending_sign credential.form.request "
                "because no owner agent or team lead is hosted on this process. "
                "event=agent_protocol1_outbox_expired_owner_absent team_id=%s kind=%s task_id=%s "
                "message_id=%s source_agent_id=%s",
                team_id,
                entry.kind,
                task_id or "-",
                entry.message_id,
                source_agent_id or "-",
            )
        else:
            await _fail_expired_credential_form_request(
                owner_agent,
                entry=entry,
                body=body,
                task_id=task_id,
                form_id=form_id,
                source_agent_id=source_agent_id,
                logger=logger,
            )

    task_manager = getattr(owner_agent, "task_manager", None) if owner_agent is not None else None
    if task_manager is not None and task_id:
        async def _update_local_task_state() -> None:
            note = (
                f"Protocol 1 {entry.kind} (message_id={entry.message_id}) expired before reaching the gateway."
            )
            if entry.kind == "task.question" and question_id:
                pending_q = await _run_task_manager_op(
                    task_manager, task_manager.get_latest_pending_task_query, task_id
                )
                if pending_q is not None and pending_q.task_query_id == question_id:
                    await _run_task_manager_op(
                        task_manager,
                        task_manager.add_task_query,
                        task_id,
                        TaskQuery(
                            task_query_id=question_id,
                            parent_task_id=task_id,
                            query_type=MessageMetaType.RESPONSE,
                            message="This question could not be delivered before it expired.",
                        ),
                    )
            if await _run_task_manager_op(task_manager, task_manager.get_task_info, task_id) is not None:
                details: dict[str, Any] = {
                    "event": "agent_protocol1_outbox_expired",
                    "kind": entry.kind,
                    "message_id": entry.message_id,
                }
                if form_id:
                    details["form_id"] = form_id
                if setup_request_id:
                    details["setup_request_id"] = setup_request_id
                await _run_task_manager_op(
                    task_manager, task_manager.log_agent_note, task_id, note, details=details
                )

        try:
            raw_loop: Any = getattr(owner_agent, "_runtime_loop", _MISSING_RUNTIME_LOOP)
            current_loop = asyncio.get_running_loop()
            if raw_loop is _MISSING_RUNTIME_LOOP or raw_loop is None or raw_loop is current_loop:
                await _update_local_task_state()
            elif not raw_loop.is_closed() and raw_loop.is_running():
                await _run_on_owner_agent_loop(
                    owner_agent,
                    _update_local_task_state,
                    kind=entry.kind,
                    task_id=task_id,
                    request_id=entry.message_id,
                    logger=logger,
                )
        except Exception:  # noqa: BLE001 - best-effort local task state update
            logger.debug(
                "Could not update local task state for expired protocol 1 outbox entry. "
                "event=agent_protocol1_outbox_expired_task_update_failed task_id=%s message_id=%s",
                task_id,
                entry.message_id,
                exc_info=True,
            )

    recipient = body.get("recipient")
    raw_dref = body.get("delivery_ref")
    if not (isinstance(raw_dref, str) and raw_dref.strip()) and isinstance(recipient, Mapping):
        raw_dref = recipient.get("delivery_ref")
    delivery_ref = str(raw_dref or "").strip()
    conversation_id = str(body.get("conversation_id") or "").strip() or None
    outbox = outbox_provider()
    if (
        outbox is None
        or getattr(outbox, "_identity_provider", None) is None
        or not delivery_ref
        or not reply_edge
    ):
        return
    identity = outbox._require_identity()
    signer_agent = _select_live_signer_agent(
        identity,
        source_agent_id=source_agent_id,
        owner_agent=owner_agent,
    )
    if signer_agent is None:
        if unrecoverable_pending_sign:
            logger.warning(
                "Skipping person expiry notice for unrecoverable pending_sign entry because no agent "
                "on this host holds a live session. "
                "event=agent_protocol1_outbox_expired_no_live_signer team_id=%s kind=%s task_id=%s "
                "message_id=%s runtime=%s",
                team_id,
                entry.kind,
                task_id or "-",
                entry.message_id,
                identity.runtime,
            )
            return
        # Host has joined but not opened any agent session yet; raise so _report_expired retries with backoff (C76).
        raise RuntimeError(
            f"Host {identity.runtime!r} holds no live agent session to sign expiry notice for {entry.message_id}"
        )
    clock = getattr(outbox, "_clock", utc_now)
    raw_authority = (
        entry.authority_dict()
        if hasattr(entry, "authority_dict")
        else (parsed_frame.get("authority") if isinstance(parsed_frame, Mapping) else None)
    )
    notice_authority = _unexpired_authority(raw_authority, now=clock())
    notice_id = f"outbox_expired:{entry.message_id}"
    text = _EXPIRED_OUTBOX_NOTICE_TEXT.get(
        entry.kind,
        "A message for your task could not be delivered before it expired.",
    )
    notify_body = build_person_notify_body(
        notification=UserNotification(
            notification_id=notice_id,
            title="Delivery expired",
            text=text,
            source_task_id=task_id or None,
            reason_code="task_failed",
        ),
        delivery_ref=delivery_ref,
        for_administrators=False,
        conversation_id=conversation_id,
    )
    outbox.enqueue(
        kind="person.notify",
        team=team_id,
        body=notify_body,
        audience={
            "installation": identity.installation,
            "team": team_id,
            "target": "edge",
            "id": reply_edge,
        },
        agent=signer_agent,
        authority=notice_authority,
        correlation={
            "notice_id": notice_id,
            "task_id": task_id or None,
            "agent_id": signer_agent,
            "reply_edge": reply_edge,
            "expired_message_id": entry.message_id,
        },
        deduplicate_unsent=True,
    )


def create_agent_protocol1_work_bridge(
    *,
    team_id: str,
    agent_id: str,
    outbox_repository: Protocol1DurableOutboxRepository,
    replay_ledger: Protocol1ReplayLedger,
    js: Any,
    owner_scope: str,
    identity_provider: Callable[[], HostIdentity],
    on_task_request: TaskRequestAdmissionHandler,
    agent_role: Optional[str] = None,
    pool_agent_type: Optional[str] = None,
    pool_ready: Optional[Callable[[], Any]] = None,
    custody_coordinator: Optional[Protocol1CustodyCoordinator] = None,
    control_coordinator: Optional[Protocol1ControlCoordinator] = None,
    team_custody_repo: Optional[TeamCustodyRepository] = None,
    emit_claim_on_admit: Optional[bool] = None,
    on_task_answer: Optional[TaskAnswerAdmissionHandler] = None,
    validate_task_answer: Optional[TaskAnswerAuthorizer] = None,
    on_credential_form_result: Optional[CredentialFormResultAdmissionHandler] = None,
    on_tool_setup_result: Optional[ToolSetupResultAdmissionHandler] = None,
    on_task_result: Optional[DelegatedTaskResultHandler] = None,
    on_task_question: Optional[AgentTaskQuestionHandler] = None,
    on_task_claimed: Optional[TaskClaimedHandler] = None,
    on_task_handback: Optional[TaskHandbackHandler] = None,
    on_task_report: Optional[TaskReportHandler] = None,
    on_task_progress: Optional[TaskProgressHandler] = None,
    on_task_account: Optional[TaskAccountHandler] = None,
    on_custody_confirmed: Optional[CustodyConfirmedHandler] = None,
    on_custody_moved: Optional[CustodyMovedHandler] = None,
    on_task_stop: Optional[TaskStopHandler] = None,
    on_task_steer: Optional[TaskSteerHandler] = None,
    on_access_decision: Optional[AccessDecisionHandler] = None,
    on_ledger_fact: Optional[LedgerFactHandler] = None,
    on_wait_ended: Optional[WaitEndedHandler] = None,
    on_question_closed: Optional[QuestionClosedHandler] = None,
    validate_question_closed: Optional[QuestionClosedValidator] = None,
    on_control_delivery: Optional[ControlDeliveryHandler] = None,
    on_terminal_result_task_closed: Optional[Callable[[str, Optional[str]], Awaitable[Any]]] = None,
    custody_decide_sender: Optional[Callable[[dict[str, Any], float], Awaitable[dict[str, Any]]]] = None,
    access_withdraw_sender: Optional[
        Callable[[dict[str, Any], Optional[Mapping[str, Any]], float], Awaitable[dict[str, Any]]]
    ] = None,
    custody_row_lookup: Optional[Callable[[str], Optional[Any]]] = None,
    adopt_approved_takeover: Optional[Callable[..., Awaitable[str]]] = None,
    inbox_ready: Optional[Callable[[], Any]] = None,
    person_resolver: Optional[Callable[[str], Optional[str]]] = None,
    gone_agent_ids: Sequence[str] = (),
    partitions: Optional[int] = None,
    run_on_agent_loop: Optional[AgentLoopRunner] = None,
    run_on_js_loop: Optional[Callable[[Awaitable[Any]], Awaitable[Any]]] = None,
    host_accepting_work: Optional[Callable[[], bool]] = None,
    blob_store: Optional[BlobStore] = None,
    outgoing_attachment_loader: Optional[
        Callable[[UserNotificationAttachment, Optional[str]], tuple[bytes, str, str, str]]
    ] = None,
    outbox: Optional[Protocol1DurableOutbox] = None,
    on_expired: Optional[ExpiredCallback] = None,
    on_stopped: Optional[Callable[[str, Optional[BaseException]], None]] = None,
    on_started: Optional[Callable[[str], None]] = None,
    is_closing: Optional[Callable[[], bool]] = None,
    owns_outbox_drainer: bool = True,
    drain_poll_interval: float = 0.25,
    drain_quiescence_seconds: float = DEFAULT_GONE_DRAIN_QUIESCENCE_SECONDS,
    drain_retry_backoff_seconds: Sequence[float] = OUTBOX_BACKOFF_SECONDS,
    allowed_topologies: Sequence[str] = ("hub_and_spoke",),
    allowed_topologies_provider: Optional[Callable[[], Sequence[str]]] = None,
    runtime_state_store: Optional[Any] = None,
    team_view_reader: Optional[Any] = None,
    team_view_reader_provider: Optional[Callable[[], Any]] = None,
    team_lead_id_provider: Optional[Callable[[], Optional[str]]] = None,
    task_info_lookup: Optional[Callable[[str], Any]] = None,
    handlers_apply_ledger_effects: bool = False,
    clock: Callable[[], datetime] = utc_now,
    logger: logging.Logger = _LOGGER,
) -> AgentProtocol1WorkBridge:
    """Convenience constructor wiring a ``Protocol1DurableOutbox`` into ``AgentProtocol1WorkBridge``."""

    resolved_outbox = outbox
    if resolved_outbox is None:
        outbox_holder: list[Protocol1DurableOutbox] = []

        async def _default_on_expired(entry: DurableOutboxEntry) -> None:
            await handle_agent_outbox_expired(
                entry,
                team_id=team_id,
                outbox_provider=lambda: outbox_holder[0] if outbox_holder else None,
                agent_lookup=lambda _aid: None,
                logger=logger,
            )

        resolved_outbox = Protocol1DurableOutbox(
            outbox_repository,
            js,
            owner_scope=owner_scope,
            identity_provider=identity_provider,
            on_expired=on_expired if on_expired is not None else _default_on_expired,
            clock=clock,
            partitions=partitions,
            run_on_js_loop=run_on_js_loop,
            logger=logger,
        )
        outbox_holder.append(resolved_outbox)
    return AgentProtocol1WorkBridge(
        team_id=team_id,
        agent_id=agent_id,
        outbox=resolved_outbox,
        run_on_js_loop=run_on_js_loop,
        replay_ledger=replay_ledger,
        identity_provider=identity_provider,
        on_task_request=on_task_request,
        agent_role=agent_role,
        pool_agent_type=pool_agent_type,
        pool_ready=pool_ready,
        custody_coordinator=custody_coordinator,
        control_coordinator=control_coordinator,
        team_custody_repo=team_custody_repo,
        emit_claim_on_admit=emit_claim_on_admit,
        on_task_answer=on_task_answer,
        validate_task_answer=validate_task_answer,
        on_credential_form_result=on_credential_form_result,
        on_tool_setup_result=on_tool_setup_result,
        on_task_result=on_task_result,
        on_task_question=on_task_question,
        on_task_claimed=on_task_claimed,
        on_task_handback=on_task_handback,
        on_task_report=on_task_report,
        on_task_progress=on_task_progress,
        on_task_account=on_task_account,
        on_custody_confirmed=on_custody_confirmed,
        on_custody_moved=on_custody_moved,
        on_task_stop=on_task_stop,
        on_task_steer=on_task_steer,
        on_access_decision=on_access_decision,
        on_ledger_fact=on_ledger_fact,
        on_wait_ended=on_wait_ended,
        on_question_closed=on_question_closed,
        validate_question_closed=validate_question_closed,
        on_control_delivery=on_control_delivery,
        on_terminal_result_task_closed=on_terminal_result_task_closed,
        custody_decide_sender=custody_decide_sender,
        access_withdraw_sender=access_withdraw_sender,
        custody_row_lookup=custody_row_lookup,
        adopt_approved_takeover=adopt_approved_takeover,
        inbox_ready=inbox_ready,
        person_resolver=person_resolver,
        gone_agent_ids=gone_agent_ids,
        partition_count_provider=(lambda: int(partitions)) if partitions is not None else None,
        run_on_agent_loop=run_on_agent_loop,
        host_accepting_work=host_accepting_work,
        blob_store=blob_store,
        outgoing_attachment_loader=outgoing_attachment_loader,
        owns_outbox_drainer=owns_outbox_drainer,
        on_stopped=on_stopped,
        on_started=on_started,
        is_closing=is_closing,
        drain_poll_interval=drain_poll_interval,
        drain_quiescence_seconds=drain_quiescence_seconds,
        drain_retry_backoff_seconds=drain_retry_backoff_seconds,
        allowed_topologies=allowed_topologies,
        allowed_topologies_provider=allowed_topologies_provider,
        runtime_state_store=runtime_state_store,
        team_view_reader=team_view_reader,
        team_view_reader_provider=team_view_reader_provider,
        team_lead_id_provider=team_lead_id_provider,
        task_info_lookup=task_info_lookup,
        handlers_apply_ledger_effects=handlers_apply_ledger_effects,
        clock=clock,
        logger=logger,
    )


def default_reply_edge_for_team(layout: Any, team_id: str) -> Optional[str]:
    """Return the first configured gateway edge id for ``team_id`` from ``trust/expected-hosts.json``."""

    expected_path = getattr(layout, "trust_expected_hosts_path", None)
    if expected_path is None:
        return None
    from installation_authority.expected_hosts import read_expected_hosts

    hosts = read_expected_hosts(expected_path)
    for host in hosts.values():
        if "gateway" in host.roles:
            edges = host.edges.get(team_id)
            if edges:
                return str(edges[0])
    return None


def _resolve_outbound_reply_edge(agent: Any, routing_key: Optional[str]) -> Optional[str]:
    if isinstance(routing_key, str) and routing_key.startswith(_EDGE_ROUTE_PREFIX):
        edge = routing_key[len(_EDGE_ROUTE_PREFIX) :].strip()
        if edge:
            return edge
    configured = getattr(agent, "_protocol1_default_edge", None)
    if isinstance(configured, str) and configured.strip():
        return configured.strip()
    return None


def _configured_gateway_response_route(agent: Any) -> Optional[str]:
    direct = getattr(agent, "gateway_response_queue_name", None)
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    config_path = str(getattr(agent, "instance_config_path", "") or "").strip()
    if not config_path:
        return None
    cache = getattr(agent, "_protocol1_gateway_route_cache", None)
    if isinstance(cache, tuple) and len(cache) == 2 and cache[0] == config_path:
        cached_route = cache[1]
        return cached_route if isinstance(cached_route, str) else None
    try:
        from runtime_settings.instance_config import GatewayInstanceConfig

        cfg = GatewayInstanceConfig.load_for_process(config_path)
        route = str(cfg.manager.response_queue_name or "").strip() or None
    except Exception:  # noqa: BLE001 - fall back to pattern matching when config is unavailable
        route = None
    try:
        agent._protocol1_gateway_route_cache = (config_path, route)
    except Exception:  # noqa: BLE001
        pass
    return route


def _is_gateway_outbound_route(agent: Any, routing_key: Optional[str]) -> bool:
    """Return True when ``routing_key`` targets a gateway edge or response route."""

    if not isinstance(routing_key, str):
        return False
    route = routing_key.strip()
    if not route:
        return False
    if route.startswith(_EDGE_ROUTE_PREFIX):
        return True
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    user_postfix = str(getattr(agent, "user_queue_postfix", "") or "").strip() or "user_queue"
    if team_id and route in (f"{team_id}_{user_postfix}", f"{team_id}_user_queue"):
        return True
    if team_id and route.startswith(f"{team_id}_") and (
        "gateway" in route or "_user_interact_queue" in route
    ):
        return True
    configured = _configured_gateway_response_route(agent)
    if configured and route == configured:
        return True
    return False


def _task_custody_version_for(agent: Any, task_id: str) -> int:
    task_manager = getattr(agent, "task_manager", None)
    if task_manager is not None:
        try:
            info = task_manager.get_task_info(task_id)
            if info is not None:
                token = getattr(info, "custody_token", None)
                if isinstance(token, int) and not isinstance(token, bool) and token >= 1:
                    return token
        except Exception:  # noqa: BLE001 - fall through to coordinator token cache
            pass
    custody_coord = getattr(agent, "_protocol1_custody_coordinator", None)
    if custody_coord is None:
        bridge = getattr(agent, "_protocol1_work_bridge", None)
        custody_coord = getattr(bridge, "custody_coordinator", None)
    last_token_fn = getattr(custody_coord, "last_custody_token", None)
    if callable(last_token_fn):
        try:
            cached = last_token_fn(task_id)
            if isinstance(cached, int) and not isinstance(cached, bool) and cached >= 1:
                return cached
        except Exception:  # noqa: BLE001
            pass
    return 1


async def _root_already_forwarded_by_decision_ahead(
    bridge: Any,
    root_task_id: str,
) -> bool:
    """Return True when ``decisions_ahead`` already forwarded and closed ``root_task_id``."""

    if not root_task_id:
        return False
    custody_repo = getattr(bridge, "team_custody_repo", None)
    team_id = str(getattr(bridge, "team_id", "") or "")
    if custody_repo is not None and team_id:
        root_row = await asyncio.to_thread(custody_repo.get, team_id, root_task_id)
        if root_row is not None and bool(getattr(root_row, "decision_ahead_result_forwarded", False)):
            return True
    work_ledger_fn = getattr(bridge, "_work_ledger", None)
    ledger = work_ledger_fn() if callable(work_ledger_fn) else None
    if ledger is not None:
        from custom_agents.work_ledger import LABEL_KIND_SUBTASK

        labels = await asyncio.to_thread(ledger.list_labels, task_id=root_task_id)
        forward_decision_ids: set[str] = set()
        for lbl in labels:
            if getattr(lbl, "label_kind", None) != LABEL_KIND_SUBTASK:
                continue
            raw_da = (getattr(lbl, "metadata", None) or {}).get("decisions_ahead")
            if isinstance(raw_da, list):
                for entry in raw_da:
                    if isinstance(entry, Mapping) and entry.get("kind") == "forward_result_to_person":
                        did = str(entry.get("decision_id") or "").strip()
                        if did:
                            forward_decision_ids.add(did)
        if forward_decision_ids:
            # C14/C19/C21: Page task-scoped events in ascending event_seq order so neither
            # unrelated-task ledger growth nor >50 post-fact events on a busy root task
            # can push this root task's decision_ahead_used fact out of reach. Log a
            # warning if the page cap is exhausted without reaching the end of the stream.
            cursor = 0
            hit_page_cap = True
            for _ in range(20):
                page = await asyncio.to_thread(
                    ledger.query_events_since,
                    after_seq=cursor,
                    limit=200,
                    task_id=root_task_id,
                    newest_first=False,
                )
                if not page.events:
                    hit_page_cap = False
                    break
                for ev in page.events:
                    if getattr(ev, "task_id", None) != root_task_id:
                        continue
                    ev_details = getattr(ev, "details", None)
                    if not isinstance(ev_details, Mapping):
                        continue
                    if ev_details.get("fact_type") != "decision_ahead_used":
                        continue
                    did = str(ev_details.get("decision_id") or "").strip()
                    if did in forward_decision_ids:
                        return True
                next_cursor = max((int(getattr(ev, "event_seq", 0) or 0) for ev in page.events), default=cursor)
                if len(page.events) < 200 or next_cursor <= cursor:
                    hit_page_cap = False
                    break
                cursor = next_cursor
            if hit_page_cap:
                _LOGGER.warning(
                    "Stopped scanning WorkLedger for decision_ahead_used after reaching the 20-page cap. "
                    "event=decision_ahead_lookup_page_cap root_task_id=%s cursor=%s",
                    root_task_id,
                    cursor,
                )
    return False


async def dispatch_gateway_protocol1_outbound(
    agent: Any,
    *,
    envelope: MessageEnvelope,
    routing_key: Optional[str],
    for_administrators: bool = False,
    custody_token: Optional[int] = None,
) -> bool:
    """Route gateway-bound moved kinds (step 6a + 6b) over protocol 1.

    Handles ``Task`` responses, ``TaskQuery`` requests, ``UserNotification``,
    ``SecureCredentialCollectionRequest`` / ``SignupAutomationRequest``
    (``credential.form.request``), and ``ToolSetupRequestV1``
    (``tool.setup.request``). Returns ``True`` when the frame was enqueued on
    ``agent._protocol1_work_bridge`` and ``False`` when the message belongs to
    a non-moved agent-to-agent / step-7/8 path. Raises ``RuntimeError`` when a
    moved gateway kind has no attached protocol 1 bridge or lacks required
    protocol 1 context.
    """

    content = envelope.msg_content
    meta = envelope.msg_meta or MessageMeta()
    gateway_target = _is_gateway_outbound_route(agent, routing_key)

    is_gateway_result = (
        isinstance(content, Task)
        and content.task_type == MessageMetaType.RESPONSE
        and content.parent_task_id is None
        and gateway_target
    )
    is_gateway_question = (
        isinstance(content, TaskQuery)
        and content.query_type == MessageMetaType.REQUEST
        and gateway_target
    )
    is_gateway_notify = isinstance(content, UserNotification)
    is_gateway_credential_form = (
        isinstance(content, (SecureCredentialCollectionRequest, SignupAutomationRequest))
        and content.request_type == MessageMetaType.REQUEST
        and gateway_target
    )
    is_gateway_tool_setup = (
        isinstance(content, ToolSetupRequestV1)
        and content.request_type == MessageMetaType.REQUEST
    )

    if not (
        is_gateway_result
        or is_gateway_question
        or is_gateway_notify
        or is_gateway_credential_form
        or is_gateway_tool_setup
    ):
        return False

    bridge = getattr(agent, "_protocol1_work_bridge", None)
    if bridge is None:
        raise RuntimeError(
            f"Cannot send protocol 1 {type(content).__name__} for agent {getattr(agent, 'id', '-')} "
            f"without an attached protocol 1 work bridge."
        )

    reply_edge = _resolve_outbound_reply_edge(agent, routing_key)
    if not reply_edge:
        raise RuntimeError(
            f"Cannot send protocol 1 {type(content).__name__} for agent {getattr(agent, 'id', '-')} "
            f"without a configured gateway reply edge."
        )
    gw_ctx = getattr(meta, "gateway_context", None)
    delivery_ref = getattr(gw_ctx, "delivery_ref", None)
    conversation_id = getattr(meta, "conversation_id", None)

    if is_gateway_result:
        assert isinstance(content, Task)
        if not delivery_ref:
            raise RuntimeError(
                f"Cannot send protocol 1 task.result for task {content.task_id} without a delivery_ref."
            )
        if (
            _latest_progress_state(content) in {ProgressState.COMPLETED, ProgressState.PARTIAL}
            and await _root_already_forwarded_by_decision_ahead(bridge, content.task_id)
        ):
            _LOGGER.info(
                "Suppressed outbound root task.result because decisions_ahead already forwarded this root task. "
                "event=protocol1_root_result_suppressed_by_decision_ahead agent_id=%s team_id=%s task_id=%s",
                getattr(agent, "id", "-"),
                getattr(bridge, "team_id", "-"),
                content.task_id,
            )
            coordinator = getattr(agent, "_protocol1_custody_coordinator", None) or getattr(
                bridge, "custody_coordinator", None
            )
            if coordinator is not None:
                coordinator.record_task_closed(content.task_id)
            return True
        token = getattr(gw_ctx, "task_context", None)
        authority = token.model_dump(mode="json", exclude_none=True) if isinstance(token, AuthorityTokenRecord) else None
        schedule_run = getattr(gw_ctx, "schedule_run", None)
        await bridge.send_task_result(
            task=content,
            reply_edge=reply_edge,
            delivery_ref=delivery_ref,
            conversation_id=conversation_id,
            custody_version=custody_token if custody_token is not None else _task_custody_version_for(agent, content.task_id),
            authority=authority,
            schedule_run=schedule_run,
            person_id=getattr(gw_ctx, "canonical_user_id", None),
        )
        coordinator = getattr(agent, "_protocol1_custody_coordinator", None) or getattr(
            bridge, "custody_coordinator", None
        )
        if coordinator is not None:
            coordinator.record_task_closed(content.task_id)
        return True

    if is_gateway_question:
        assert isinstance(content, TaskQuery)
        if not delivery_ref:
            raise RuntimeError(
                f"Cannot send protocol 1 task.question {content.task_query_id} without a delivery_ref."
            )
        await bridge.send_task_question(
            query=content,
            reply_edge=reply_edge,
            delivery_ref=delivery_ref,
            task_id=content.parent_task_id,
            conversation_id=conversation_id,
        )
        return True

    if is_gateway_credential_form:
        assert isinstance(content, (SecureCredentialCollectionRequest, SignupAutomationRequest))
        if not delivery_ref:
            raise RuntimeError(
                f"Cannot send protocol 1 credential.form.request {content.get_id()} without a delivery_ref."
            )
        token = getattr(gw_ctx, "task_context", None)
        authority = token.model_dump(mode="json", exclude_none=True) if isinstance(token, AuthorityTokenRecord) else None
        if authority is None:
            raise RuntimeError(
                f"Cannot send protocol 1 credential.form.request {content.get_id()} without a root_task authority token."
            )
        schedule_run = getattr(gw_ctx, "schedule_run", None)
        await bridge.send_credential_form_request(
            request=content,
            reply_edge=reply_edge,
            delivery_ref=delivery_ref,
            authority=authority,
            task_id=content.parent_task_id,
            schedule_run=schedule_run,
        )
        return True

    if is_gateway_tool_setup:
        assert isinstance(content, ToolSetupRequestV1)
        if not delivery_ref:
            raise RuntimeError(
                f"Cannot send protocol 1 tool.setup.request {content.setup_request_id} without a delivery_ref."
            )
        token = getattr(gw_ctx, "task_context", None)
        authority = token.model_dump(mode="json", exclude_none=True) if isinstance(token, AuthorityTokenRecord) else None
        if authority is None:
            raise RuntimeError(
                f"Cannot send protocol 1 tool.setup.request {content.setup_request_id} without a root_task authority token."
            )
        await bridge.send_tool_setup_request(
            request=content,
            reply_edge=reply_edge,
            delivery_ref=delivery_ref,
            authority=authority,
            task_id=content.parent_task_id,
        )
        return True

    assert isinstance(content, UserNotification)
    token = getattr(gw_ctx, "task_context", None)
    authority = token.model_dump(mode="json", exclude_none=True) if isinstance(token, AuthorityTokenRecord) else None
    schedule_run = getattr(gw_ctx, "schedule_run", None)
    if schedule_run is None and gw_ctx is not None and token is None:
        raw_sched_job = str(getattr(gw_ctx, "scheduled_job_id", "") or "").strip()
        if raw_sched_job:
            schedule_run = {"schedule_id": raw_sched_job}
    await bridge.send_person_notify(
        notification=content,
        reply_edge=reply_edge,
        delivery_ref=None if for_administrators else delivery_ref,
        for_administrators=for_administrators,
        conversation_id=conversation_id,
        authority=authority,
        schedule_run=schedule_run,
        person_id=getattr(gw_ctx, "canonical_user_id", None),
        notice_id=getattr(envelope.msg_header, "idempotency_key", None),
    )
    return True


def _is_pool_queue_route(agent: Any, route: str) -> Optional[str]:
    """Return the worker pool ``agent_type`` when ``route`` names a type queue, else None."""

    cleaned = route.strip()
    if not cleaned:
        return None
    queue_map = getattr(agent, "named_agent_type_queue_map", None) or {}
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    user_postfix = str(getattr(agent, "user_name_postfix", "") or "user").strip()
    user_key = f"{team_id}_{user_postfix}" if team_id else ""
    for agent_type, mapped_queue in queue_map.items():
        if agent_type == user_key or not isinstance(mapped_queue, str):
            continue
        if mapped_queue.strip() == cleaned:
            return str(agent_type).strip() or None
    return None


def _resolve_team_lead_agent_id(
    agent: Any,
    *,
    routing_key: Optional[str],
    fallback_task_id: Optional[str] = None,
    fallback_task_info: Any = None,
) -> str:
    """Resolve the concrete live TeamLead ``agent_id`` for worker-to-lead protocol 1 frames."""

    from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE

    team_id = str(getattr(agent, "team_id", "") or "").strip()
    route = str(routing_key or "").strip()
    lead_type_queues = {TEAM_ARCHITECT_AGENT_TYPE}
    if team_id:
        lead_type_queues.add(f"{team_id}_{TEAM_ARCHITECT_AGENT_TYPE}")
    mapped_lead = (getattr(agent, "named_agent_type_queue_map", None) or {}).get(TEAM_ARCHITECT_AGENT_TYPE)
    if isinstance(mapped_lead, str) and mapped_lead.strip():
        lead_type_queues.add(mapped_lead.strip())

    if route and route not in lead_type_queues and _is_pool_queue_route(agent, route) is None:
        return route

    known = getattr(getattr(agent, "known_agents", None), "agent_map", None)
    if isinstance(known, Mapping):
        for candidate_id, entry in sorted(known.items()):
            if getattr(entry, "is_team_lead", False) or getattr(entry, "named_agent_type", None) == TEAM_ARCHITECT_AGENT_TYPE:
                cleaned = str(candidate_id).strip()
                if cleaned:
                    return cleaned

    try:
        from custom_agents.agent_requests import process_host

        host = process_host()
        team_agents = getattr(host, "team_agents", None) if host is not None else None
        if team_agents is not None:
            for item_id, item in sorted(team_agents.live().items()):
                if getattr(item, "is_lead", False) or getattr(item, "agent_type", None) == TEAM_ARCHITECT_AGENT_TYPE:
                    cleaned = str(item_id).strip()
                    if cleaned:
                        return cleaned
    except Exception:  # noqa: BLE001 - fall through to task header lookup
        pass

    info = fallback_task_info
    if info is None and fallback_task_id:
        task_manager = getattr(agent, "task_manager", None)
        if task_manager is not None:
            info = task_manager.get_task_info(fallback_task_id)
    if info is not None:
        for candidate in (
            getattr(getattr(info, "header", None), "response_routing_key", None),
            getattr(getattr(info, "header", None), "from_agent_id", None),
        ):
            cleaned = str(candidate or "").strip()
            if (
                cleaned
                and cleaned != str(getattr(agent, "id", "") or "")
                and cleaned not in lead_type_queues
                and _is_pool_queue_route(agent, cleaned) is None
            ):
                return cleaned

    raise RuntimeError(
        f"Cannot resolve a live team lead agent_id for protocol 1 routing (routing_key={routing_key!r})."
    )


def _resolve_agent_or_pool_target(
    agent: Any,
    *,
    routing_key: Optional[str],
    meta: MessageMeta,
) -> tuple[str, str]:
    """Resolve ``('agent', agent_id)`` or ``('pool', agent_type)`` for an outbound ``task.request``."""

    from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE

    route = str(routing_key or "").strip()
    to_type = str(getattr(meta, "to_named_agent_type", "") or "").strip()
    to_name = str(getattr(meta, "to_agent_name", "") or "").strip()
    team_id = str(getattr(agent, "team_id", "") or "").strip()

    pool_type = _is_pool_queue_route(agent, route) if route else None
    if pool_type is None and to_type and (not route or (team_id and route == f"{team_id}_{to_type}") or route == to_type):
        if not to_name:
            pool_type = to_type

    if pool_type is not None:
        if pool_type == TEAM_ARCHITECT_AGENT_TYPE:
            return "agent", _resolve_team_lead_agent_id(agent, routing_key=None)
        return "pool", pool_type

    if route:
        return "agent", route

    if to_name:
        by_name = getattr(agent, "_agent_id_by_name", None) or {}
        resolved = by_name.get(to_name)
        if isinstance(resolved, str) and resolved.strip():
            return "agent", resolved.strip()

    raise RuntimeError(
        f"Cannot resolve protocol 1 task.request target from routing_key={route!r}, "
        f"to_named_agent_type={to_type!r}, to_agent_name={to_name!r}."
    )


def _resolve_direct_agent_id(
    agent: Any,
    *,
    routing_key: Optional[str],
    header: MessageHeader,
    fallback_task_id: Optional[str] = None,
) -> str:
    """Resolve a concrete agent id for direct agent-to-agent frames (``task.result``, ``task.report``, ``task.question``, ``task.answer``)."""

    from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE

    route = str(routing_key or getattr(header, "to_routing_path", "") or "").strip()
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    pool_type = _is_pool_queue_route(agent, route) if route else None
    if pool_type == TEAM_ARCHITECT_AGENT_TYPE or (team_id and route == f"{team_id}_{TEAM_ARCHITECT_AGENT_TYPE}") or route == TEAM_ARCHITECT_AGENT_TYPE:
        return _resolve_team_lead_agent_id(agent, routing_key=None, fallback_task_id=fallback_task_id)
    if route:
        return route
    raise RuntimeError("Cannot resolve protocol 1 recipient agent_id.")


async def _ensure_host_pool_type_granted(agent: Any, agent_type: str) -> None:
    """Proactively rejoin when delegating to a catalog pool type missing from this host's certificate (C10)."""

    try:
        from custom_agents.agent_requests import process_host

        host = getattr(agent, "_protocol1_host", None) or process_host()
        ensure_fn = getattr(host, "ensure_pool_type_granted", None) if host is not None else None
        if callable(ensure_fn):
            await ensure_fn(agent_type)
    except Exception:  # noqa: BLE001 - outbox retry handles transient authority blips
        _LOGGER.debug(
            "Proactive host pool-type rejoin check skipped or failed; continuing with outbox publish. "
            "agent_type=%s",
            agent_type,
            exc_info=True,
        )


async def _resolve_delegated_task_authority(
    agent: Any,
    *,
    task: Task,
    meta: MessageMeta,
) -> tuple[Optional[dict[str, Any]], str, str]:
    """Resolve ``(authority_dict, root_task_id, origin)`` for an outbound protocol 1 ``task.request``."""

    from custom_messages.wire.authority_bindings import (
        SCHEDULE_OWNER_PERMIT_PREFIX,
        is_schedule_permit_binding,
    )

    gw_ctx = getattr(meta, "gateway_context", None)
    token = getattr(gw_ctx, "task_context", None)
    authority: Optional[dict[str, Any]] = None
    root_task_id: Optional[str] = None

    if isinstance(token, AuthorityTokenRecord):
        bound_id = str(token.bound_to.id or "").strip()
        if is_schedule_permit_binding(bound_id):
            raise RuntimeError(
                f"Cannot send protocol 1 task.request for task {task.task_id} using standing schedule permit {bound_id!r}."
            )
        authority = token.model_dump(mode="json", exclude_none=True)
        root_task_id = bound_id
    elif gw_ctx is not None and getattr(gw_ctx, "schedule_run", None) is not None:
        # Local permit-backed lead tasks must obtain a real per-run root_task token before
        # dispatching protocol 1 task.request across NATS (C04 / C30).
        # Only maintenance tasks carrying an explicit schedule_owner_permit:<id> may exchange
        # their permit via lead_owner_escalation; regular schedule_permit:<id> runs (including
        # no-person system-work runs) must never be escalated to an administrator owner or
        # misattributed to a memory-review schedule.
        sched_run = gw_ctx.schedule_run
        permit = getattr(sched_run, "permit", None)
        permit_bound_id = str(getattr(getattr(permit, "bound_to", None), "id", "") or "").strip()
        raw_permit_sched = getattr(permit, "schedule_id", None)
        permit_schedule_id = raw_permit_sched.strip() if isinstance(raw_permit_sched, str) else ""
        is_owner_permit = permit_bound_id.startswith(SCHEDULE_OWNER_PERMIT_PREFIX)
        owner_permit_sched_id = (
            permit_bound_id[len(SCHEDULE_OWNER_PERMIT_PREFIX) :].strip()
            if is_owner_permit
            else ""
        )
        sched_id = (
            owner_permit_sched_id
            or permit_schedule_id
            or str(getattr(sched_run, "schedule_id", "") or getattr(gw_ctx, "scheduled_job_id", "") or "").strip()
        )
        task_manager = getattr(agent, "task_manager", None)
        candidate_root = (
            task_manager.runtime_operations_coordinator.resolve_root_task_id(task.parent_task_id)
            if task_manager is not None and task.parent_task_id
            else task.task_id
        ) or task.task_id
        permit_matches_schedule = not permit_schedule_id or permit_schedule_id == sched_id
        if is_owner_permit and sched_id and permit_matches_schedule and getattr(agent, "is_team_lead", False):
            from custom_agents.scheduled_run_contexts import sign_owner_escalation_for_protocol1

            signed_meta = await sign_owner_escalation_for_protocol1(
                agent,
                meta,
                schedule_id=sched_id,
                root_task_id=candidate_root,
                task_id=task.task_id,
            )
            signed_token = (
                getattr(getattr(signed_meta, "gateway_context", None), "task_context", None)
                if signed_meta is not None
                else None
            )
            if isinstance(signed_token, AuthorityTokenRecord):
                authority = signed_token.model_dump(mode="json", exclude_none=True)
                root_task_id = str(signed_token.bound_to.id)
        if authority is None:
            raise RuntimeError(
                f"Cannot send protocol 1 task.request for task {task.task_id} with a standing schedule permit "
                f"without a per-run root_task authority token (schedule_id={sched_id or '-'})."
            )

    if not root_task_id:
        task_manager = getattr(agent, "task_manager", None)
        if task_manager is not None and task.parent_task_id:
            root_task_id = task_manager.runtime_operations_coordinator.resolve_root_task_id(task.parent_task_id)
        root_task_id = root_task_id or task.task_id

    if authority is None:
        origin = "system_work"
    elif task.parent_task_id is None and (
        meta.requester_type == RequesterType.TIMER_REQUESTER
        or bool(getattr(gw_ctx, "scheduled_job_id", None))
    ):
        origin = "system_work" if not authority.get("person") else "schedule_run"
    else:
        origin = "delegation"
    return authority, root_task_id, origin


def _valid_protocol1_delivery_mode(raw: Any) -> Optional[str]:
    from custom_agents.protocol1_delegation import _VALID_DELIVERY_MODES

    if isinstance(raw, str) and raw.strip() in _VALID_DELIVERY_MODES:
        return raw.strip()
    return None


async def dispatch_agent_protocol1_outbound(
    agent: Any,
    *,
    envelope: MessageEnvelope,
    routing_key: Optional[str],
    ttl_seconds: Optional[float] = None,
    require_bridge: bool = False,
    custody_token: Optional[int] = None,
    deadline_at: Optional[datetime | str] = None,
    deadline_rule: Optional[str] = None,
    expected_offline_until: Optional[datetime | str] = None,
) -> bool:
    """Route Step 7a agent-to-agent and pool kinds over protocol 1.

    Handles:
    - ``Task(REQUEST)``: ``worker_result`` -> ``task.report``; blocking ``manager_escalation``
      -> ``task.question``; delegated agent/pool tasks -> ``task.request`` (with Decision 43
      ``copy_authority`` for pools and proactive catalog ``rejoin``).
    - ``Task(RESPONSE)``: lead reply to a blocking escalation -> ``task.answer``; delegated
      subtask response -> ``task.result`` (closing custody coordinator state).
    - ``AfterActionReport`` -> ``task.report`` (``lessons``).
    - ``TaskQuery(REQUEST/RESPONSE)`` (non-gateway) -> ``task.question`` / ``task.answer``.
    - Worker ``SecureCredentialCollectionRequest`` / ``SignupAutomationRequest`` (non-gateway)
      -> ``task.question`` (``setup``).
    - ``DelegatedTaskClaimedV1`` -> ``task.claimed``.
    """

    from custom_agents.worker_result_reports import is_worker_result_report
    from custom_messages.contracts.delegated_work_v1 import DelegatedTaskClaimedV1

    content = envelope.msg_content
    meta = envelope.msg_meta or MessageMeta()
    header = envelope.msg_header
    gateway_target = _is_gateway_outbound_route(agent, routing_key)

    is_task_request = isinstance(content, Task) and content.task_type == MessageMetaType.REQUEST
    is_task_response = (
        isinstance(content, Task)
        and content.task_type == MessageMetaType.RESPONSE
        and not (content.parent_task_id is None and gateway_target)
    )
    is_aar = isinstance(content, AfterActionReport)
    is_agent_query_request = (
        isinstance(content, TaskQuery)
        and content.query_type == MessageMetaType.REQUEST
        and not gateway_target
    )
    is_agent_query_response = (
        isinstance(content, TaskQuery)
        and content.query_type == MessageMetaType.RESPONSE
        and not gateway_target
    )
    is_worker_setup_request = (
        isinstance(content, (SecureCredentialCollectionRequest, SignupAutomationRequest))
        and content.request_type == MessageMetaType.REQUEST
        and not gateway_target
    )
    is_claim = isinstance(content, DelegatedTaskClaimedV1)

    if not (
        is_task_request
        or is_task_response
        or is_aar
        or is_agent_query_request
        or is_agent_query_response
        or is_worker_setup_request
        or is_claim
    ):
        return False

    bridge = getattr(agent, "_protocol1_work_bridge", None)
    if bridge is None:
        has_real_nats = getattr(getattr(agent, "team_comms", None), "nats_adapter", None) is not None
        if require_bridge or has_real_nats:
            raise RuntimeError(
                f"Cannot send protocol 1 {type(content).__name__} for agent {getattr(agent, 'id', '-')} "
                "without an attached protocol 1 work bridge."
            )
        return False

    gw_ctx = getattr(meta, "gateway_context", None)
    token = getattr(gw_ctx, "task_context", None)
    authority = token.model_dump(mode="json", exclude_none=True) if isinstance(token, AuthorityTokenRecord) else None
    schedule_run = getattr(gw_ctx, "schedule_run", None)
    person_id = getattr(gw_ctx, "canonical_user_id", None)

    if is_task_request:
        assert isinstance(content, Task)
        if is_worker_result_report(meta):
            esc = getattr(meta, "manager_escalation", None)
            lead_id = _resolve_team_lead_agent_id(
                agent,
                routing_key=routing_key,
                fallback_task_id=getattr(esc, "source_task_id", None) or content.parent_task_id,
            )
            await bridge.send_task_report(
                recipient_agent_id=lead_id,
                worker_result_task=content,
                source_task_id=getattr(esc, "source_task_id", None) or content.parent_task_id,
                summary=str(content.problem_statement or "")[:_SHORT_TEXT_MAX],
                authority=authority,
                schedule_run=schedule_run,
                person_id=person_id,
            )
            return True

        esc = getattr(meta, "manager_escalation", None)
        if esc is not None:
            lead_id = _resolve_team_lead_agent_id(
                agent,
                routing_key=routing_key,
                fallback_task_id=getattr(esc, "source_task_id", None) or content.parent_task_id,
            )
            # F7: Non-blocking for_person notices travel on task.report(kind='notice') rather than task.question.
            if bool(getattr(esc, "for_person", False)) and not bool(getattr(meta, "is_response_requested", True)):
                await bridge.send_task_report(
                    recipient_agent_id=lead_id,
                    notice_task=content,
                    notice_urgency=str(getattr(esc, "notice_urgency", None) or "normal"),
                    source_task_id=getattr(esc, "source_task_id", None) or content.parent_task_id,
                    summary=str(content.problem_statement or "")[:_SHORT_TEXT_MAX],
                    for_person=True,
                    authority=authority,
                    schedule_run=schedule_run,
                    person_id=person_id,
                )
                return True
            await bridge.send_agent_task_question(
                recipient_agent_id=lead_id,
                escalation_task=content,
                escalation_context=esc,
                task_id=getattr(esc, "source_task_id", None) or content.parent_task_id,
                conversation_id=getattr(meta, "conversation_id", None),
            )
            return True

        target_kind, target_id = _resolve_agent_or_pool_target(agent, routing_key=routing_key, meta=meta)
        if target_kind == "pool":
            await _ensure_host_pool_type_granted(agent, target_id)
        req_authority, root_task_id, origin = await _resolve_delegated_task_authority(
            agent,
            task=content,
            meta=meta,
        )
        reply_route = str(getattr(header, "response_routing_key", "") or "").strip()
        if reply_route and _is_gateway_outbound_route(agent, reply_route):
            reply_edge = _resolve_outbound_reply_edge(agent, reply_route)
            reply_target = "edge" if reply_edge else "agent"
            reply_id = reply_edge or str(getattr(agent, "id", ""))
        else:
            reply_target = "agent"
            # Protocol 1 (SEC-2) requires reply_to.id == issuer_agent for agent-bound
            # requests, so replacement leads redispatching a dead lead's delegated task
            # must address replies to themselves rather than the gone agent.
            reply_id = str(getattr(agent, "id", "") or "").strip() or reply_route
        lifetime_seconds = int(ttl_seconds) if isinstance(ttl_seconds, (int, float)) and ttl_seconds >= 1 else None
        propagated_root_blob = getattr(meta, "root_request_blob_ref", None)
        root_info = None
        tm = getattr(agent, "task_manager", None)
        get_info = getattr(tm, "get_task_info", None) if tm is not None else None
        if callable(get_info):
            for candidate_tid in (content.parent_task_id, root_task_id):
                if not candidate_tid:
                    continue
                candidate_info = get_info(candidate_tid)
                if candidate_info is None:
                    continue
                if root_info is None and candidate_tid == root_task_id:
                    root_info = candidate_info
                if not isinstance(propagated_root_blob, Mapping):
                    parent_blob = getattr(getattr(candidate_info, "meta", None), "root_request_blob_ref", None)
                    if isinstance(parent_blob, Mapping):
                        propagated_root_blob = dict(parent_blob)
        if not isinstance(propagated_root_blob, Mapping) and root_task_id:
            # C21 / C26 / F6 / C50: Read persisted work.root_request ref from the root task's
            # durable ThreadRecordStore (survives restarts with zero unbounded process-local cache).
            # If absent, materialize root_request.json once and persist it onto the root thread
            # record; if UA1_BLOBS is transiently unavailable for a short root, log and continue
            # delegating instead of stalling every delegation in outbox recovery.
            thread_store = bridge._thread_record_store() if callable(getattr(bridge, "_thread_record_store", None)) else None
            owner_agent_id = str(getattr(bridge, "agent_id", None) or getattr(agent, "id", "") or "").strip()
            bridge_team_id = str(getattr(bridge, "team_id", None) or getattr(agent, "team_id", "") or "").strip()
            if thread_store is not None:
                try:
                    raw_ref_json = await asyncio.to_thread(
                        thread_store.get_root_request_ref_json,
                        root_task_id,
                    )
                    if isinstance(raw_ref_json, str) and raw_ref_json.strip():
                        parsed_ref = json.loads(raw_ref_json)
                        if isinstance(parsed_ref, Mapping):
                            propagated_root_blob = dict(parsed_ref)
                except Exception:
                    _LOGGER.warning(
                        "Failed to read persisted root_request_ref_json from thread record; will re-materialize if needed. "
                        "event=protocol1_root_request_ref_read_failed team_id=%s agent_id=%s root_task_id=%s",
                        bridge_team_id,
                        owner_agent_id,
                        root_task_id,
                        exc_info=True,
                    )
            if not isinstance(propagated_root_blob, Mapping) and getattr(bridge, "_blob_store", None) is not None and root_info is not None:
                root_task_obj = getattr(root_info, "task", None)
                root_text = str(getattr(root_task_obj, "problem_statement", "") or "").strip()
                if root_text:
                    root_owner = blob_owner_from_authority(
                        req_authority,
                        schedule_run=schedule_run,
                        fallback_agent_id=owner_agent_id or None,
                    )
                    try:
                        # Lead-made delegation context blobs omit knowledge_view: the view travels
                        # only with the person's own words (their request, their answer to whoever
                        # asked, and their steering guidance, including guidance relayed to held
                        # workers) and is never copied into work the lead creates (C03, C38, C42).
                        stored_ref = await store_root_request_blob(
                            bridge._blob_store,
                            owner=root_owner,
                            instructions=root_text,
                            replied_message=getattr(root_task_obj, "replied_message", None),
                        )
                    except Exception as exc:
                        _LOGGER.warning(
                            "Could not store short root_request.json blob in UA1_BLOBS; continuing delegation without work.root_request (C26). "
                            "event=protocol1_root_request_blob_store_failed team_id=%s agent_id=%s root_task_id=%s error=%s",
                            bridge_team_id or "-",
                            owner_agent_id or "-",
                            root_task_id,
                            exc,
                        )
                    else:
                        propagated_root_blob = dict(stored_ref)
                        if thread_store is not None:
                            serialized_ref = json.dumps(stored_ref, sort_keys=True, separators=(",", ":"))
                            try:
                                await asyncio.to_thread(
                                    thread_store.set_root_request_ref,
                                    root_task_id,
                                    serialized_ref,
                                )
                            except Exception:
                                _LOGGER.warning(
                                    "Could not persist root_request_ref_json onto thread record (C26). "
                                    "event=protocol1_root_request_ref_persist_failed team_id=%s agent_id=%s root_task_id=%s",
                                    bridge_team_id,
                                    owner_agent_id,
                                    root_task_id,
                                    exc_info=True,
                                )
                        root_meta = getattr(root_info, "meta", None)
                        if root_meta is not None and hasattr(root_meta, "root_request_blob_ref"):
                            try:
                                root_meta.root_request_blob_ref = dict(stored_ref)
                            except Exception:
                                pass
        raw_decisions_ahead = getattr(meta, "decisions_ahead", None)
        if raw_decisions_ahead and not (
            getattr(agent, "is_team_lead", False)
            or getattr(agent, "named_agent_type", None) == "TeamArchitect"
        ):
            raise RuntimeError("Only the team lead may attach decisions_ahead to a delegated task.request.")
        # A4: Propagate the root request's current shared intent (version, text) on delegation.
        propagated_intent_version: Optional[int] = None
        propagated_intent_text: Optional[str] = None
        if root_task_id:
            from custom_messages.contracts.routing_v1 import normalize_intent_text

            bridge_team_id_for_intent = str(
                getattr(bridge, "team_id", "") or getattr(agent, "team_id", "") or ""
            ).strip()
            custody_repo_for_intent = getattr(bridge, "team_custody_repo", None) or getattr(
                agent, "_team_custody_repository", None
            )
            if (
                custody_repo_for_intent is not None
                and bridge_team_id_for_intent
                and hasattr(custody_repo_for_intent, "get_request_intent")
            ):
                try:
                    intent_rec = await asyncio.to_thread(
                        custody_repo_for_intent.get_request_intent,
                        bridge_team_id_for_intent,
                        root_task_id,
                    )
                    if intent_rec is not None:
                        propagated_intent_version = max(0, int(intent_rec.version))
                        propagated_intent_text = normalize_intent_text(intent_rec.text)
                except Exception:  # noqa: BLE001
                    pass
            if propagated_intent_text is None:
                work_ledger_for_intent = bridge._work_ledger() if hasattr(bridge, "_work_ledger") else None
                if work_ledger_for_intent is not None:
                    try:
                        ledger_root = await asyncio.to_thread(
                            work_ledger_for_intent.get_task, root_task_id
                        )
                        if ledger_root is not None:
                            if propagated_intent_version is None or int(ledger_root.intent_version or 0) > propagated_intent_version:
                                propagated_intent_version = max(0, int(ledger_root.intent_version or 0))
                            if ledger_root.intent_text:
                                propagated_intent_text = normalize_intent_text(ledger_root.intent_text)
                    except Exception:  # noqa: BLE001
                        pass
            if propagated_intent_text is None:
                tm_for_intent = getattr(agent, "task_manager", None)
                root_info_for_intent = (
                    tm_for_intent.get_task_info(root_task_id)
                    if tm_for_intent is not None and callable(getattr(tm_for_intent, "get_task_info", None))
                    else None
                )
                root_stmt = getattr(getattr(root_info_for_intent, "task", None), "problem_statement", None)
                if isinstance(root_stmt, str) and root_stmt.strip():
                    propagated_intent_version = propagated_intent_version if propagated_intent_version is not None else 0
                    propagated_intent_text = normalize_intent_text(root_stmt)
        from custom_agents.subtask_watchdog_runtime import resolve_cutoff_waiting_settings
        from custom_agents.work_ledger import resolve_delegation_deadline

        _, _, default_cutoff_rule = resolve_cutoff_waiting_settings(agent)
        standin_ledger = bridge._work_ledger() if hasattr(bridge, "_work_ledger") else None
        resolved_deadline_at, resolved_deadline_rule, resolved_expected_offline = await asyncio.to_thread(
            resolve_delegation_deadline,
            standin_ledger,
            parent_task_id=content.parent_task_id,
            subtask_id=content.task_id,
            deadline_at=deadline_at,
            deadline_rule=deadline_rule,
            expected_offline_until=expected_offline_until,
            default_deadline_rule=default_cutoff_rule,
            read_existing_standin=True,
            logger=_LOGGER,
        )
        await bridge.send_delegated_task_request(
            task=content,
            target_kind=target_kind,
            target_id=target_id,
            root_task_id=root_task_id,
            origin=origin,
            reply_target=reply_target,
            reply_id=reply_id,
            authority=req_authority,
            parent_task_id=content.parent_task_id,
            conversation_id=getattr(meta, "conversation_id", None),
            follows_task_id=getattr(meta, "followup_to_task_id", None),
            objective_id=getattr(meta, "objective_id", None),
            delivery_ref=getattr(gw_ctx, "delivery_ref", None),
            delivery_mode=_valid_protocol1_delivery_mode(getattr(gw_ctx, "delivery_mode", None)),
            time_zone=getattr(meta, "request_timezone", None),
            reassignment_notice=getattr(meta, "redispatch_notice", None),
            root_request_blob_ref=propagated_root_blob,
            decisions_ahead=raw_decisions_ahead or (),
            intent_version=propagated_intent_version,
            intent_text=propagated_intent_text,
            deadline_at=resolved_deadline_at,
            deadline_rule=resolved_deadline_rule,
            expected_offline_until=resolved_expected_offline,
            schedule_run=schedule_run,
            person_id=person_id,
            lifetime_seconds=lifetime_seconds,
        )
        return True

    if is_task_response:
        assert isinstance(content, Task)
        # Check if this lead turn was admitted for a worker's blocking task.question (C03):
        # if so, reply with task.answer(question_id, task_id) instead of task.result.
        task_manager = getattr(agent, "task_manager", None)
        task_info = task_manager.get_task_info(content.task_id) if task_manager is not None else None
        esc_meta = getattr(getattr(task_info, "meta", None), "manager_escalation", None)
        if esc_meta is None:
            esc_meta = getattr(meta, "manager_escalation", None)
        reply_q_id = getattr(esc_meta, "reply_question_id", None) if esc_meta is not None else None
        reply_worker_id = getattr(esc_meta, "reply_worker_agent_id", None) if esc_meta is not None else None
        reply_worker_task = getattr(esc_meta, "reply_worker_task_id", None) if esc_meta is not None else None
        if reply_q_id and reply_worker_id and reply_worker_task:
            answer_text = _answer_text_from_task(content)
            if not answer_text.strip() and content.errors:
                answer_text = "; ".join(str(err) for err in content.errors if str(err).strip())
            if not answer_text.strip() and getattr(content, "failure", None) is not None:
                failure_cat = getattr(content.failure, "category", None)
                cat_label = (
                    failure_cat.value
                    if failure_cat is not None and hasattr(failure_cat, "value")
                    else str(failure_cat or "error")
                )
                answer_text = f"Escalation failed ({cat_label})."
            answer_attachments = list(content.attachments or ())
            if not answer_text.strip() and not answer_attachments:
                answer_state = _latest_progress_state(content)
                answer_text = f"Escalation ended ({answer_state.value})."
            from custom_agents.worker_mediation import _bridge_thread_store, resolve_current_subtask_holder

            resolved_holder = await asyncio.to_thread(
                resolve_current_subtask_holder,
                team_id=str(getattr(bridge, "team_id", "") or getattr(agent, "team_id", "") or ""),
                subtask_id=str(reply_worker_task),
                root_task_id=getattr(esc_meta, "root_task_id", None) or getattr(meta, "root_task_id", None),
                custody_repo=getattr(bridge, "team_custody_repo", None),
                thread_store=_bridge_thread_store(bridge),
            )
            target_holder_id = resolved_holder.holder_agent_id or str(reply_worker_id)
            await bridge.send_task_answer(
                recipient_agent_id=target_holder_id,
                question_id=str(reply_q_id),
                task_id=str(reply_worker_task),
                text=answer_text,
                attachments=answer_attachments,
                authority=authority,
                schedule_run=schedule_run,
                person_id=person_id,
            )
            return True

        requester_agent_id = _resolve_direct_agent_id(
            agent,
            routing_key=routing_key,
            header=header,
            fallback_task_id=content.task_id,
        )
        # A4: Tag delegated task.result with the worker's latest intent_version and steering_seen.
        result_intent_version: Optional[int] = None
        work_ledger_for_result = bridge._work_ledger() if hasattr(bridge, "_work_ledger") else None
        if work_ledger_for_result is not None:
            try:
                worker_ledger_row = await asyncio.to_thread(
                    work_ledger_for_result.get_task, content.task_id
                )
                if worker_ledger_row is not None:
                    result_intent_version = max(0, int(worker_ledger_row.intent_version or 0))
            except Exception:  # noqa: BLE001
                pass
        if result_intent_version is None:
            thread_store_for_result = getattr(bridge, "thread_record_store", None)
            if thread_store_for_result is not None and callable(
                getattr(thread_store_for_result, "get_record", None)
            ):
                try:
                    t_rec = await asyncio.to_thread(
                        thread_store_for_result.get_record, content.task_id
                    )
                    if t_rec is not None:
                        result_intent_version = max(0, int(getattr(t_rec, "intent_version", 0) or 0))
                except Exception:  # noqa: BLE001
                    pass
        from custom_agents.worker_steering_hold import (
            extract_last_steering_seen_from_history,
            get_worker_hold_registry,
        )

        result_steering_seen = get_worker_hold_registry(agent).last_steering_seen(content.task_id)
        if not result_steering_seen:
            history_source = (
                getattr(getattr(task_info, "task", None), "execution_history", None)
                or getattr(content, "execution_history", None)
                or ()
            )
            result_steering_seen = extract_last_steering_seen_from_history(history_source)
        from custom_agents.shared_work_context import build_task_result_coordination

        result_coordination = build_task_result_coordination(
            agent,
            content.task_id,
            task_info=task_info,
        )
        await bridge.send_delegated_task_result(
            task=content,
            requester_agent_id=requester_agent_id,
            conversation_id=getattr(meta, "conversation_id", None),
            custody_version=custody_token if custody_token is not None else _task_custody_version_for(agent, content.task_id),
            authority=authority,
            schedule_run=schedule_run,
            person_id=person_id,
            intent_version=result_intent_version,
            steering_seen=result_steering_seen,
            coordination=result_coordination,
        )
        coordinator = getattr(agent, "_protocol1_custody_coordinator", None) or getattr(
            bridge, "custody_coordinator", None
        )
        if coordinator is not None:
            coordinator.record_task_closed(content.task_id)
        return True

    if is_aar:
        assert isinstance(content, AfterActionReport)
        recipient_id = _resolve_direct_agent_id(
            agent,
            routing_key=routing_key,
            header=header,
            fallback_task_id=content.source_task_id,
        )
        await bridge.send_task_report(
            recipient_agent_id=recipient_id,
            lessons_report=content,
        )
        return True

    if is_agent_query_request:
        assert isinstance(content, TaskQuery)
        recipient_id = _resolve_direct_agent_id(
            agent,
            routing_key=routing_key,
            header=header,
            fallback_task_id=content.parent_task_id,
        )
        await bridge.send_agent_task_question(
            recipient_agent_id=recipient_id,
            query=content,
            task_id=content.parent_task_id,
            conversation_id=getattr(meta, "conversation_id", None),
        )
        return True

    if is_agent_query_response:
        assert isinstance(content, TaskQuery)
        recipient_id = _resolve_direct_agent_id(
            agent,
            routing_key=routing_key,
            header=header,
            fallback_task_id=content.parent_task_id,
        )
        await bridge.send_task_answer(
            recipient_agent_id=recipient_id,
            question_id=content.task_query_id,
            task_id=str(content.parent_task_id or ""),
            text=str(content.message or ""),
            selected_choice_ids=list(content.selected_choice_ids or ()),
            decision=None,
            attachments=list(content.attachments or ()),
            authority=authority,
            schedule_run=schedule_run,
            person_id=person_id,
        )
        return True

    if is_worker_setup_request:
        assert isinstance(content, (SecureCredentialCollectionRequest, SignupAutomationRequest))
        lead_id = _resolve_team_lead_agent_id(
            agent,
            routing_key=routing_key,
            fallback_task_id=content.parent_task_id,
        )
        setup_q_id = (
            content.credential_request_id
            if isinstance(content, SecureCredentialCollectionRequest)
            else content.signup_request_id
        )
        pending_map = getattr(agent, "_protocol1_pending_setup_requests", None)
        if isinstance(pending_map, dict) and content.parent_task_id:
            pending_map[(str(content.parent_task_id), str(setup_q_id))] = (
                str(content.service_name or content.credential_key or "requested_service"),
                str(content.credential_key or "unavailable"),
            )
        await bridge.send_agent_task_question(
            recipient_agent_id=lead_id,
            setup_request=content,
            task_id=content.parent_task_id,
            conversation_id=getattr(meta, "conversation_id", None),
        )
        return True

    assert isinstance(content, DelegatedTaskClaimedV1)
    requester_id = _resolve_direct_agent_id(
        agent,
        routing_key=routing_key,
        header=header,
        fallback_task_id=content.task_id,
    )
    await bridge.send_task_claimed(
        task_id=content.task_id,
        reply_target="agent",
        reply_id=requester_id,
        parent_task_id=content.parent_task_id,
        recovered=content.recovered,
        claim_id=content.claim_id,
    )
    return True


async def dispatch_protocol1_outbound(
    agent: Any,
    *,
    envelope: MessageEnvelope,
    routing_key: Optional[str],
    ttl_seconds: Optional[float] = None,
    for_administrators: bool = False,
    require_bridge: bool = False,
    custody_token: Optional[int] = None,
    deadline_at: Optional[datetime | str] = None,
    deadline_rule: Optional[str] = None,
    expected_offline_until: Optional[datetime | str] = None,
) -> bool:
    """Combined protocol 1 outbound dispatcher covering Step 6a/6b gateway kinds and Step 7a agent/pool kinds."""

    if await dispatch_gateway_protocol1_outbound(
        agent,
        envelope=envelope,
        routing_key=routing_key,
        for_administrators=for_administrators,
        custody_token=custody_token,
    ):
        return True
    return await dispatch_agent_protocol1_outbound(
        agent,
        envelope=envelope,
        routing_key=routing_key,
        ttl_seconds=ttl_seconds,
        require_bridge=require_bridge,
        custody_token=custody_token,
        deadline_at=deadline_at,
        deadline_rule=deadline_rule,
        expected_offline_until=expected_offline_until,
    )


async def close_suppressed_protocol1_task_if_needed(
    agent: Any,
    *,
    incoming_content: Any,
    incoming_meta: Any,
    response_task: Any,
    response_header: MessageHeader,
    response_meta: MessageMeta,
    routing_key: Optional[str],
) -> bool:
    """Close protocol 1 custody via ``task.result`` when a fire-and-forget memory review finishes locally.

    Suppressing the outbound response avoids an ordinary agent reply on legacy
    transport, but on protocol 1 every pool ``task.request`` opens a custody
    record in ``team_services_task_custody`` and ``UA1_TEAM_VIEW_<team>``.
    Emitting the delegated ``task.result`` (copy-first to ``work.team``) and
    closing the local custody coordinator transitions that record to terminal;
    the team lead's ``_admit_delegated_result`` closes it quietly at debug.
    """
    if getattr(agent, "_protocol1_work_bridge", None) is None:
        return False
    if not (
        isinstance(incoming_content, Task)
        and isinstance(response_task, Task)
        and response_task.task_type == MessageMetaType.RESPONSE
        and response_task.task_id == incoming_content.task_id
        and incoming_content.parent_task_id is None
    ):
        return False
    delivery_mode = str(
        getattr(getattr(incoming_meta, "gateway_context", None), "delivery_mode", "") or ""
    ).strip().lower()
    if delivery_mode != MEMORY_REVIEW_DELIVERY_MODE:
        return False
    route = str(routing_key or getattr(response_header, "to_routing_path", "") or "").strip()
    own_agent_id = str(getattr(agent, "id", "") or "").strip()
    if not route or route in {RoutingType.SELF_ROUTE.value, own_agent_id}:
        return False
    if _is_gateway_outbound_route(agent, route):
        return False
    dispatched = await dispatch_agent_protocol1_outbound(
        agent,
        envelope=MessageEnvelope(
            msg_content=response_task,
            msg_meta=response_meta,
            msg_header=response_header,
        ),
        routing_key=route,
    )
    if dispatched:
        _LOGGER.debug(
            "Closed protocol 1 custody for suppressed memory review task via task.result. "
            "event=protocol1_suppressed_memory_review_custody_closed agent_id=%s task_id=%s route=%s",
            own_agent_id or "-",
            response_task.task_id,
            route,
        )
    return dispatched


async def send_agent_outbound(
    agent: Any,
    *,
    message: Any,
    routing_key: Optional[str] = None,
    ttl_seconds: Optional[float] = None,
    for_administrators: bool = False,
    custody_token: Optional[int] = None,
    deadline_at: Optional[datetime | str] = None,
    deadline_rule: Optional[str] = None,
    expected_offline_until: Optional[datetime | str] = None,
) -> Optional[int]:
    """Shared agent outbound send boundary: dispatches through protocol 1 when a bridge is attached.

    When a protocol 1 work bridge is attached and declines ``message``, raises ``RuntimeError``
    directly instead of re-entering ``team_comms.send_message``. Falls back to
    ``team_comms.send_message`` only when no protocol 1 bridge is attached (for unit-test stubs).
    """

    msg_header = getattr(message, "msg_header", None)
    effective_route = routing_key or getattr(msg_header, "to_routing_path", None)
    has_bridge = getattr(agent, "_protocol1_work_bridge", None) is not None
    if isinstance(message, MessageEnvelope) and await dispatch_protocol1_outbound(
        agent,
        envelope=message,
        routing_key=str(effective_route) if effective_route else None,
        ttl_seconds=ttl_seconds,
        for_administrators=for_administrators,
        custody_token=custody_token,
        deadline_at=deadline_at,
        deadline_rule=deadline_rule,
        expected_offline_until=expected_offline_until,
    ):
        return None
    if has_bridge:
        content_name = type(getattr(message, "msg_content", message)).__name__
        raise RuntimeError(
            f"Protocol 1 outbound dispatcher declined {content_name} "
            f"for routing_key={effective_route!r}."
        )
    team_comms = getattr(agent, "team_comms", None)
    send_message = getattr(team_comms, "send_message", None)
    if not callable(send_message):
        return None
    result = await send_message(message=message, routing_key=routing_key)
    return int(result) if isinstance(result, int) else None


def _derive_escalation_provenance_meta(
    agent: Any,
    *,
    team_id: str,
    worker_task_id: str,
    provenance: Any,
    team_custody_repo: Any,
    person_resolver: Callable[[str], Optional[str]],
    base_meta: MessageMeta,
) -> MessageMeta:
    """Populate verified ``GatewayContext`` / schedule provenance on a lead turn for a worker report or question (C03)."""

    meta = base_meta.model_copy(deep=True)
    task_manager = getattr(agent, "task_manager", None)

    # 1. Prefer the lead's own live parent/subtask TaskInfo when it holds the work locally.
    candidate_ids: list[str] = [worker_task_id]
    if getattr(provenance, "parent_task_id", None):
        candidate_ids.append(str(provenance.parent_task_id))
    if getattr(provenance, "root_task_id", None):
        candidate_ids.append(str(provenance.root_task_id))
    if task_manager is not None:
        parent_id = task_manager.get_parent_task_id(worker_task_id)
        if parent_id:
            candidate_ids.insert(0, parent_id)
        for cid in candidate_ids:
            info = task_manager.get_task_info(cid)
            if info is None:
                continue
            src_meta = info.meta
            if getattr(src_meta, "gateway_context", None) is not None:
                meta.gateway_context = src_meta.gateway_context.model_copy(deep=True)
                if not meta.conversation_id:
                    meta.conversation_id = getattr(src_meta, "conversation_id", None)
                if not meta.objective_id:
                    meta.objective_id = getattr(src_meta, "objective_id", None)
                if not meta.request_timezone:
                    meta.request_timezone = getattr(src_meta, "request_timezone", None)
                return meta

    # 2. Fall back to team_services_task_custody provenance (including terminal rows after scrubbing).
    gw_ctx = meta.gateway_context.model_copy(deep=True) if meta.gateway_context is not None else GatewayContext()
    custody_row = team_custody_repo.get(team_id, worker_task_id)
    if custody_row is not None:
        if not meta.conversation_id and custody_row.conversation_id:
            meta.conversation_id = custody_row.conversation_id
        if not meta.objective_id and custody_row.objective_id:
            meta.objective_id = custody_row.objective_id
        if custody_row.delivery_ref and not gw_ctx.delivery_ref:
            gw_ctx.delivery_ref = custody_row.delivery_ref
        if custody_row.schedule_id and not gw_ctx.scheduled_job_id:
            gw_ctx.scheduled_job_id = custody_row.schedule_id
        if custody_row.person_ref and not gw_ctx.canonical_user_id:
            gw_ctx.canonical_user_id = person_resolver(custody_row.person_ref)
        if custody_row.authority_token_json and gw_ctx.task_context is None:
            try:
                gw_ctx.task_context = AuthorityTokenRecord.model_validate_json(custody_row.authority_token_json)
            except Exception:  # noqa: BLE001 - fall through to schedule permit
                pass

    # 3. For scheduled runs (including local permit-backed worker schedules or scrubbed terminal
    #    schedule custody rows), attach the schedule's standing permit so sign_system_escalation
    #    or person identity verification succeeds on lead admission.
    sched_id = str(getattr(provenance, "schedule_id", "") or gw_ctx.scheduled_job_id or "").strip()
    if sched_id:
        gw_ctx.scheduled_job_id = sched_id
        meta.gateway_context = gw_ctx
        schedule_store = getattr(agent, "_schedule_store", None)
        schedule = schedule_store.get_scheduled_message(sched_id) if schedule_store is not None else None
        if schedule is not None and gw_ctx.task_context is None and gw_ctx.schedule_run is None:
            from custom_agents.schedule_permits import attach_run_permit
            from custom_messages.contracts.routing_v1 import PERSON_GATEWAY_FIELDS

            stored_ctx = getattr(getattr(schedule, "payload_meta", None), "gateway_context", None)
            origin = str(getattr(provenance, "origin", "") or "")
            is_system = origin == "system_work" or not gw_ctx.canonical_user_id
            if not is_system and stored_ctx is not None:
                for field_name in PERSON_GATEWAY_FIELDS:
                    if getattr(gw_ctx, field_name, None) is None:
                        setattr(gw_ctx, field_name, getattr(stored_ctx, field_name, None))
            attach_run_permit(
                agent,
                meta,
                schedule_id=sched_id,
                person_id=None if is_system else gw_ctx.canonical_user_id,
            )
    else:
        meta.gateway_context = gw_ctx
    return meta


def build_agent_protocol1_work_bridge(
    agent: Any,
    host: Any,
    *,
    inbox_ready: Callable[[], Any],
    on_admitted: Callable[[], None],
    gone_agent_ids: Sequence[str] = (),
    emit_claim_on_admit: bool = True,
    on_stopped: Optional[Callable[[str, Optional[BaseException]], None]] = None,
    on_started: Optional[Callable[[str], None]] = None,
    is_closing: Optional[Callable[[], bool]] = None,
    clock: Callable[[], datetime] = utc_now,
) -> AgentProtocol1WorkBridge:
    """Build an ``AgentProtocol1WorkBridge`` wired to ``agent``'s direct task admission, custody, and ``host``'s identity."""

    try:
        setattr(agent, "_agent_host", host)
    except Exception:  # noqa: BLE001
        pass
    from assistant_gateway.attachments import read_outgoing_attachment_bytes
    from runtime_settings.instance_config import GatewayInstanceConfig
    from custom_agents.agent_requests import agent_blob_store, blob_store_for_host, host_loop_runner
    from custom_agents.contract_drain_state import is_contract_draining
    from custom_agents.protocol1_custody_runtime import (
        CONFIRMATION_TIMEOUT_REASON,
        verify_report_or_question_holder,
        verify_requester_task_claimed,
        verify_requester_task_result_holder,
    )
    from custom_messages.contracts.routing_v1 import ManagerEscalationContext
    from storage.access_repository import AccessRepository
    from storage.delegated_task_repository import DelegatedTaskRepository
    from storage.team_custody_repository import TeamCustodyRepository

    team_id = str(getattr(agent, "team_id", "") or host.team)
    agent_id = str(agent.id)
    storage_settings = agent.task_manager.storage_settings
    access_repo = AccessRepository(storage_settings)
    team_custody_repo = TeamCustodyRepository(storage_settings)
    delegated_repo = DelegatedTaskRepository(storage_settings)
    is_lead = bool(getattr(agent, "is_team_lead", False))
    # F8 (FA-2 / DI-3): Team leads use the durable role scope lead:<team> so replacement leads
    # share one replay ledger across arbitrary restarts and gone-lead drains.
    replay_scope = f"lead:{team_id}" if is_lead else f"agent:{team_id}:{agent_id}"
    replay_ledger = Protocol1ReplayLedger(storage_settings, receiver_scope=replay_scope)
    runtime_name = str(getattr(getattr(host, "profile", None), "runtime", "") or "").strip() or agent_id
    outbox_scope = f"host:{team_id}:{runtime_name}"
    agent_logger = getattr(agent, "_logger", _LOGGER)
    deferred_pool_root_tasks: set[str] = set()
    bridge_holder: list[AgentProtocol1WorkBridge] = []

    def _load_outgoing_attachment(
        item: UserNotificationAttachment,
        person_id: Optional[str],
    ) -> tuple[bytes, str, str, str]:
        config_path = getattr(agent, "instance_config_path", None)
        if not config_path:
            raise RuntimeError(
                "Cannot load outgoing attachment bytes without instance_config_path on this agent."
            )
        config = GatewayInstanceConfig.load_for_process(config_path)
        return read_outgoing_attachment_bytes(item, config=config, person_id=person_id)

    def _identity_provider() -> HostIdentity:
        msg_host = getattr(host, "host", None)
        if msg_host is None or (hasattr(msg_host, "live") and msg_host.live is None):
            raise RuntimeError(f"Agent process host {host.profile.runtime!r} has not joined yet.")
        identity = getattr(msg_host, "identity", None)
        if not isinstance(identity, HostIdentity):
            raise RuntimeError(f"Agent process host {host.profile.runtime!r} has not joined yet.")
        return identity

    def _js_provider() -> Any:
        msg_host = getattr(host, "host", None)
        if msg_host is None or getattr(msg_host, "nc", None) is None:
            return None
        return jetstream_for_host(msg_host)

    def _person_resolver(person_ref: str) -> Optional[str]:
        person = access_repo.team_person_by_ref(team_id, person_ref)
        return person.person_id if person is not None else None

    async def _send_timeout_handback(tid: str, r_target: str, r_id: str) -> None:
        if bridge_holder:
            await bridge_holder[0].send_task_handback(
                task_id=tid,
                disposition="not_started",
                reason=CONFIRMATION_TIMEOUT_REASON,
                reply_target=r_target,
                reply_id=r_id,
                launch_id=getattr(getattr(agent, "_worker_launch", None), "launch_id", None),
            )

    async def _send_compensating_handback(tid: str, r_target: str, r_id: str, token: int) -> None:
        if bridge_holder:
            await bridge_holder[0].send_task_handback(
                task_id=tid,
                disposition="not_started",
                reason=CONFIRMATION_TIMEOUT_REASON,
                reply_target=r_target,
                reply_id=r_id,
                custody_token=token,
                launch_id=getattr(getattr(agent, "_worker_launch", None), "launch_id", None),
            )

    async def _on_before_custody_confirmed(tid: str) -> bool:
        """Finalize Decision 43 pool root tasks while ``awaiting_custody`` is still True (F22 / CON-8)."""

        needs_root_finalize = tid in deferred_pool_root_tasks
        if not needs_root_finalize:
            info = await _run_task_manager_op(agent.task_manager, agent.task_manager.get_task_info, tid)
            if (
                info is not None
                and not agent.task_manager.is_terminal_state(info.state)
                and info.task.parent_task_id is None
                and info.protocol1_origin != "system_work"
                and getattr(agent, "_conversation_store", None) is not None
            ):
                get_turn = getattr(agent._conversation_store, "get_turn_by_task_id", None)
                if callable(get_turn):
                    existing = await _run_task_manager_op(agent.task_manager, get_turn, tid)
                    if existing is None:
                        needs_root_finalize = True
        if needs_root_finalize:
            finalize_confirmed_pool_root_task = _resolve_pool_root_finalizer()
            ok = await finalize_confirmed_pool_root_task(agent, tid)
            deferred_pool_root_tasks.discard(tid)
            if not ok:
                return False
        # FA-6: Apply deferred schedule_occurrences takeover only once custody is confirmed so
        # claim-race losers never mutate schedule_occurrences.agent_id before custody.confirmed.
        takeover_handler = _CONFIRMED_REDISPATCH_TAKEOVER_HANDLER
        if takeover_handler is not None:
            if not await takeover_handler(agent, tid):
                return False
        return True

    async def _on_custody_confirmed(tid: str) -> None:
        from custom_agents.task_terminalization_runtime import (
            finish_terminal_task_after_custody_confirmed,
        )

        deferred_pool_root_tasks.discard(tid)
        finished_terminal = await finish_terminal_task_after_custody_confirmed(agent, tid)
        fail_stale = _resolve_fail_stale_after_confirm_handler()
        failed_stale = False if finished_terminal else await fail_stale(agent, tid)
        refresh = getattr(agent, "_refresh_self_agent_state", None)
        if callable(refresh):
            should_exit = getattr(agent, "_should_exit", None)
            await refresh(is_exiting=bool(should_exit.is_set()) if should_exit is not None else False)
        if not finished_terminal and not failed_stale:
            on_admitted()

    async def _on_terminal_custody_lost(tid: str, outcome: str) -> bool:
        from custom_agents.task_terminalization_runtime import finish_terminal_task_without_reply

        return await finish_terminal_task_without_reply(agent, tid, outcome=outcome)

    async def _on_late_terminal_custody_confirmed(
        task: Any,
        header: Any,
        meta: Any,
        reason: str,
        terminal_state: Any,
        custody_token: int,
    ) -> None:
        from custom_messages.enums import ProgressState

        if terminal_state == ProgressState.CANCELLED:
            from custom_agents.control_runtime import send_task_cancel_response
            from custom_agents.task_terminalization_runtime import mark_requester_notified_best_effort

            await send_task_cancel_response(
                agent, task, header, meta, reason, custody_token=custody_token
            )
            control_coordinator.record_task_stopped(task.task_id, response_sent=True)
            await mark_requester_notified_best_effort(
                agent,
                agent.task_manager,
                task.task_id,
                finish_archive=True,
                clear_awaiting_custody=True,
            )
            return
        if terminal_state == ProgressState.FAILED and callable(
            getattr(agent, "_send_task_error_response", None)
        ):
            await agent._send_task_error_response(
                task, header, meta, reason, custody_token=custody_token
            )
            return
        from types import SimpleNamespace
        from custom_agents.protocol1_custody_runtime import _reply_target_from_task_info

        reply_target, reply_id = _reply_target_from_task_info(
            SimpleNamespace(task=task, header=header, meta=meta)
        )
        if reply_target:
            await _send_compensating_handback(task.task_id, reply_target, reply_id, custody_token)

    async def _on_terminal_result_task_closed(tid: str, refused_message_id: Optional[str]) -> bool:
        from custom_agents.task_terminalization_runtime import handle_terminal_reply_task_closed

        return await handle_terminal_reply_task_closed(
            agent, tid, refused_message_id=refused_message_id
        )

    async def _on_confirmed_custody_released(tid: str, reason: str) -> None:
        from custom_agents.protocol1_custody_runtime import CUSTODY_MOVED_RELEASE_REASONS

        if reason in CUSTODY_MOVED_RELEASE_REASONS and getattr(agent, "_custody_release", None) is not None:
            from custom_agents.custody_loss import release_tasks

            release_tasks(agent, (tid,))

    async def _on_custody_dropped(tid: str, reason: str) -> None:
        deferred_pool_root_tasks.discard(tid)
        # Decision 51 / C39: Drop held outward actions on this holder's WorkLedger as soon as
        # custody moves away so at most one outward effect can occur.
        from custom_agents.pending_report_runtime import drop_held_actions_for_custody_loss

        drop_held_actions_for_custody_loss(agent, tid, reason=reason)
        refresh = getattr(agent, "_refresh_self_agent_state", None)
        if callable(refresh):
            should_exit = getattr(agent, "_should_exit", None)
            await refresh(is_exiting=bool(should_exit.is_set()) if should_exit is not None else False)

    async def _on_takeover_settled_cb(takeover: Any, outcome: str) -> None:
        handler = _TAKEOVER_SETTLED_HANDLER
        if handler is not None:
            await handler(agent, takeover, outcome)

    async def _on_adopted_task_gone_cb(takeover: Any, new_custody_token: int) -> None:
        handler = _ADOPTED_TASK_GONE_HANDLER
        if handler is not None:
            await handler(agent, takeover, new_custody_token)

    async def _on_adopted_task_draining_cb(takeover: Any, new_custody_token: int) -> str:
        handler = _ADOPTED_TASK_DRAINING_HANDLER
        if handler is not None:
            return await handler(agent, takeover, new_custody_token)
        return "handed_back"

    ack_wait = float(getattr(getattr(agent, "team_comms", None), "nats_ack_wait_seconds", 60.0) or 60.0)
    shared_task_locks = PerTaskLockRegistry()
    control_coordinator = Protocol1ControlCoordinator(
        agent_id=agent_id,
        task_lock_registry=shared_task_locks,
        clock=clock,
        logger=agent_logger,
    )
    def _lookup_custody_row(tid: str) -> Optional[Any]:
        return team_custody_repo.get(team_id, tid)

    custody_coordinator = Protocol1CustodyCoordinator(
        agent_id=agent_id,
        task_manager=agent.task_manager,
        on_timeout_handback=_send_timeout_handback,
        on_compensating_handback=_send_compensating_handback,
        on_before_confirm=_on_before_custody_confirmed,
        on_confirmed=_on_custody_confirmed,
        on_dropped=_on_custody_dropped,
        on_confirmed_released=_on_confirmed_custody_released,
        is_draining=lambda: is_contract_draining(agent),
        is_task_stopped=control_coordinator.is_task_stopped,
        task_lock_registry=shared_task_locks,
        on_takeover_settled=_on_takeover_settled_cb,
        on_adopted_task_gone=_on_adopted_task_gone_cb,
        on_adopted_task_draining=_on_adopted_task_draining_cb,
        on_terminal_custody_lost=_on_terminal_custody_lost,
        on_late_terminal_custody_confirmed=_on_late_terminal_custody_confirmed,
        custody_row_lookup=_lookup_custody_row,
        ack_wait_seconds=ack_wait,
        clock=clock,
        logger=agent_logger,
    )
    pending_setup_requests: dict[tuple[str, str], tuple[str, str]] = {}
    try:
        agent._protocol1_custody_coordinator = custody_coordinator
        agent._protocol1_control_coordinator = control_coordinator
        agent._protocol1_host = host
        agent._protocol1_pending_setup_requests = pending_setup_requests
    except Exception:  # noqa: BLE001 - lightweight read-only stubs
        pass

    async def _admit_request(
        decoded: DecodedProtocol1TaskRequest,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        """Admit protocol 1 ``task.request`` directly into ``TaskManager`` (C41 / Step 7a)."""

        envelope = decoded.envelope
        task_request = envelope.msg_content
        assert isinstance(task_request, Task)
        msg_meta = envelope.msg_meta or MessageMeta()
        source_queue = f"protocol1:{'pool' if decoded.from_pool else (decoded.reply_edge or 'inbox')}"
        admit_ledger = (
            replay_ledger
            if replay_admission.receiver_scope == replay_ledger.receiver_scope
            else Protocol1ReplayLedger(storage_settings, receiver_scope=replay_admission.receiver_scope)
        )
        # CON-2 / CON-4: Serialize request admission with task.stop, task.steer, and custody
        # registration on the ONE shared per-task lock so early steers/stops cannot race admission.
        async with shared_task_locks.lock(task_request.task_id):
            # CON-3 / FA-5: Refuse admitting new tasks on a draining or winding-down non-lead worker
            # so in-flight PullRunner deliveries NAK back to JetStream instead of hanging drain.
            if not getattr(agent, "is_team_lead", False) and (
                is_contract_draining(agent) or getattr(agent, "_lease_loss_wind_down", None) is not None
            ):
                raise DeferDelivery(
                    delay_seconds=1.0,
                    reason="agent_draining_or_winding_down",
                )
            early_stop = control_coordinator.consume_early_stop(task_request.task_id)
            if early_stop is not None or control_coordinator.is_task_stopped(task_request.task_id):
                sent = control_coordinator.has_sent_stop_response(task_request.task_id)
                if not sent:
                    row = await asyncio.to_thread(team_custody_repo.get, team_id, task_request.task_id)
                    sent = await send_compensating_cancelled_result(
                        agent,
                        row=row,
                        task_id=task_request.task_id,
                        reason=(early_stop.reason if early_stop is not None and early_stop.reason else "Task stopped by requester."),
                        agent_id=agent_id,
                        logger=agent_logger,
                    )
                control_coordinator.record_task_stopped(task_request.task_id, response_sent=sent)
                agent_logger.info(
                    "Dropped protocol 1 task.request because an early task.stop already arrived for it. "
                    "event=protocol1_task_request_dropped_by_early_stop agent_id=%s task_id=%s stop_id=%s",
                    agent_id,
                    task_request.task_id,
                    early_stop.stop_id if early_stop is not None else "-",
                )
                return await asyncio.to_thread(admit_ledger.record_standalone, replay_admission)
            # Only pass Step 7a kwargs when _handle_task_request supports them (lightweight test fakes may not).
            handle_req = agent._handle_task_request
            req_kwargs: dict[str, Any] = {
                "task_request": task_request,
                "msg_header": envelope.msg_header,
                "msg_meta": msg_meta,
                "message_handled_at": utc_now().isoformat(),
                "source_queue_name": source_queue,
                "message_stored_at": decoded.stored_at,
                "replay_admission": replay_admission,
                "replay_ledger": admit_ledger,
            }
            try:
                sig = inspect.signature(handle_req)
                param_names = frozenset(sig.parameters.keys())
                accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            except (TypeError, ValueError):
                param_names = frozenset()
                accepts_var_kw = True
            if accepts_var_kw or "protocol1_custody" in param_names:
                req_kwargs.update(
                    {
                        "protocol1_custody": True,
                        "awaiting_custody": emit_claim_on_admit,
                        "protocol1_root_task_id": decoded.root_task_id,
                        "protocol1_origin": decoded.origin,
                        "from_pool": decoded.from_pool,
                    }
                )
            if (accepts_var_kw or "thread_record" in param_names) and decoded.thread_record is not None:
                req_kwargs["thread_record"] = decoded.thread_record
            if (accepts_var_kw or "request_intent_text" in param_names) and decoded.intent_text:
                req_kwargs["request_intent_text"] = decoded.intent_text
            if (accepts_var_kw or "request_deadline_at" in param_names) and decoded.deadline_at:
                req_kwargs["request_deadline_at"] = decoded.deadline_at
            if (accepts_var_kw or "request_deadline_rule" in param_names) and decoded.deadline_rule:
                req_kwargs["request_deadline_rule"] = decoded.deadline_rule
            status = await handle_req(**req_kwargs)
            refresh = getattr(agent, "_refresh_self_agent_state", None)
            if callable(refresh):
                should_exit = getattr(agent, "_should_exit", None)
                await refresh(is_exiting=bool(should_exit.is_set()) if should_exit is not None else False)
            if not isinstance(status, ReplayStatus):
                raise TypeError(
                    "Protocol 1 task.request admission did not return a ReplayStatus "
                    f"(task_id={task_request.task_id!r}, message_id={replay_admission.message_id!r}, "
                    f"got={status!r})"
                )
            if status is ReplayStatus.NEW:
                gw_ctx = getattr(msg_meta, "gateway_context", None)
                if (
                    emit_claim_on_admit
                    and decoded.from_pool
                    and task_request.parent_task_id is None
                    and decoded.origin != "system_work"
                    and getattr(gw_ctx, "task_context", None) is None
                ):
                    deferred_pool_root_tasks.add(task_request.task_id)
                early_steers = control_coordinator.consume_early_steers(task_request.task_id)
                if early_steers:
                    admitted_info = await _run_task_manager_op(
                        agent.task_manager, agent.task_manager.get_task_info, task_request.task_id
                    )
                    if admitted_info is not None:
                        # Unlike runtime_recovery's C41 catch-all, unexpected replay exceptions propagate here (A1).
                        for buffered_steer in early_steers:
                            try:
                                await apply_protocol1_task_steer(
                                    agent,
                                    task_info=admitted_info,
                                    decoded=buffered_steer,
                                    blob_store=resolved_blob_store,
                                    logger=agent_logger,
                                )
                            except DeliveryRefused as exc:
                                agent_logger.warning(
                                    "Early buffered task.steer was refused on task admission. "
                                    "event=protocol1_admit_early_steer_refused agent_id=%s task_id=%s steer_id=%s reason=%s",
                                    agent.id,
                                    task_request.task_id,
                                    getattr(buffered_steer, "steer_id", "-"),
                                    exc,
                                )
                            except DeferDelivery as exc:
                                agent_logger.warning(
                                    "Early buffered task.steer deferred during task admission; keeping task admitted. "
                                    "event=protocol1_admit_early_steer_deferred agent_id=%s task_id=%s steer_id=%s reason=%s",
                                    agent.id,
                                    task_request.task_id,
                                    getattr(buffered_steer, "steer_id", "-"),
                                    exc,
                                )
                if not emit_claim_on_admit:
                    on_admitted()
            return status

    def _open_blocking_escalation_subtask(task_id: str, question_id: str) -> Any:
        sub_info = agent.task_manager.get_task_info(question_id)
        if (
            sub_info is not None
            and sub_info.task.parent_task_id == task_id
            and getattr(sub_info.meta, "manager_escalation", None) is not None
            and not agent.task_manager.is_terminal_state(sub_info.state)
        ):
            return sub_info
        return None

    def _is_waiting_worker_setup_answer(parent_task_info: Any, task_id: str, question_id: str) -> bool:
        """Whether ``(task_id, question_id)`` matches a worker waiting on a credential/signup setup refusal."""
        if (
            parent_task_info is None
            or getattr(agent, "is_team_lead", False)
            or getattr(parent_task_info.meta, "requester_type", None) == RequesterType.USER_REQUESTER
            or getattr(parent_task_info, "state", None) != ProgressState.WAITING
        ):
            return False
        if agent.task_manager.get_pending_recoverable_pause(task_id) is not None:
            return False
        return question_id.startswith(("cred_req_", "signup_req_")) or (
            (task_id, question_id) in pending_setup_requests
        )

    def _validate_task_answer(
        verified: VerifiedFrame,
        decoded: DecodedProtocol1TaskAnswer,
    ) -> None:
        """Enforce gateway authority for person questions/pauses and open-question/escalation matching for agent answers (F3 / Step 7a)."""

        sender_is_gateway, issuer_agent = _verified_sender_gateway_info(verified)
        parent_task_info = agent.task_manager.get_task_info(decoded.task_id)

        if sender_is_gateway:
            authority = verified.authority
            bound_to = getattr(getattr(authority, "token", None), "bound_to", None) if authority is not None else None
            authority_root = str(getattr(bound_to, "id", "") or "").strip()
            if authority is None or getattr(bound_to, "type", None) != "root_task" or not authority_root:
                raise DeliveryRefused("not_holder", task_id=decoded.task_id)
            if parent_task_info is None and (
                custody_coordinator.has_pending_pre_adoption_takeover(decoded.task_id)
                or custody_coordinator.has_pending_pre_adoption_takeover(authority_root)
            ):
                # C43 (Probe Q): Keep gateway task.answer durable in JetStream while takeover is pending!
                raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")
            if parent_task_info is not None:
                if parent_task_info.owner_person_id and decoded.canonical_user_id != parent_task_info.owner_person_id:
                    agent_logger.warning(
                        "Agent refused gateway task.answer whose authority person disagreed with task owner. "
                        "event=agent_task_answer_owner_mismatch agent_id=%s task_id=%s "
                        "expected_owner=%s actual_owner=%s message_id=%s",
                        agent_id,
                        decoded.task_id,
                        parent_task_info.owner_person_id,
                        decoded.canonical_user_id or "-",
                        verified.frame.message_id,
                    )
                    raise DeliveryRefused("not_holder", task_id=decoded.task_id)
                task_gw_ctx = getattr(parent_task_info.meta, "gateway_context", None)
                task_token = getattr(task_gw_ctx, "task_context", None)
                task_bound = getattr(task_token, "bound_to", None)
                expected_root = str(getattr(task_bound, "id", "") or "").strip()
                if not expected_root and parent_task_info.task.parent_task_id is None:
                    expected_root = parent_task_info.task.task_id
                if expected_root and authority_root != expected_root:
                    agent_logger.warning(
                        "Agent refused gateway task.answer whose authority root_task_id disagreed with task. "
                        "event=agent_task_answer_root_task_mismatch agent_id=%s task_id=%s "
                        "expected_root=%s actual_root=%s message_id=%s",
                        agent_id,
                        decoded.task_id,
                        expected_root,
                        authority_root,
                        verified.frame.message_id,
                    )
                    raise DeliveryRefused("not_holder", task_id=decoded.task_id)
            return

        if not issuer_agent or parent_task_info is None or issuer_agent == agent_id:
            if (
                parent_task_info is None
                and issuer_agent
                and issuer_agent != agent_id
                and custody_coordinator.has_pending_pre_adoption_takeover(decoded.task_id)
            ):
                raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")
            agent_logger.warning(
                "Agent refused non-gateway task.answer for unknown task or invalid issuer. "
                "event=agent_task_answer_not_holder agent_id=%s task_id=%s issuer_agent=%s message_id=%s",
                agent_id,
                decoded.task_id,
                issuer_agent or "-",
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=decoded.task_id)

        # Step 7a (C03): Check pending blocking manager_escalation subtasks FIRST (works even on
        # top-level scheduled worker tasks whose parent_task_id is None).
        session_role = getattr(verified.session, "agent_role", None) if verified.session is not None else None
        cert_roles = frozenset(getattr(verified.certificate, "roles", ()) or ())
        is_lead_sender = session_role == "lead" and "lead_host" in cert_roles
        escalation_sub = _open_blocking_escalation_subtask(decoded.task_id, decoded.question_id)
        if escalation_sub is not None:
            expected_route = str(getattr(escalation_sub.header, "to_routing_path", "") or "").strip()
            if is_lead_sender or (expected_route and expected_route == issuer_agent):
                return
            agent_logger.warning(
                "Agent refused non-lead task.answer targeting a pending manager_escalation subtask. "
                "event=agent_task_answer_escalation_non_lead agent_id=%s task_id=%s question_id=%s "
                "issuer_agent=%s session_role=%s message_id=%s",
                agent_id,
                decoded.task_id,
                decoded.question_id,
                issuer_agent,
                session_role or "-",
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=decoded.task_id)

        # Step 7a (C32): Accept a requester or TeamLead refusal task.answer for a worker task
        # waiting on a stray SecureCredentialCollectionRequest / SignupAutomationRequest.
        if _is_waiting_worker_setup_answer(parent_task_info, decoded.task_id, decoded.question_id):
            asked_agent = str(getattr(parent_task_info.header, "from_agent_id", "") or "").strip()
            if is_lead_sender or (asked_agent and asked_agent == issuer_agent):
                return
            agent_logger.warning(
                "Agent refused task.answer for a waiting setup request from non-requester/non-lead issuer. "
                "event=agent_task_answer_setup_non_requester agent_id=%s task_id=%s question_id=%s "
                "issuer_agent=%s expected_agent=%s message_id=%s",
                agent_id,
                decoded.task_id,
                decoded.question_id,
                issuer_agent,
                asked_agent or "-",
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=decoded.task_id)

        if (
            parent_task_info.meta.requester_type == RequesterType.USER_REQUESTER
            or parent_task_info.task.parent_task_id is None
        ):
            agent_logger.warning(
                "Agent refused non-gateway task.answer on a top-level person task. "
                "event=agent_task_answer_person_task_forged agent_id=%s task_id=%s issuer_agent=%s message_id=%s",
                agent_id,
                decoded.task_id,
                issuer_agent,
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=decoded.task_id)
        if agent.task_manager.get_pending_recoverable_pause(decoded.task_id) is not None:
            agent_logger.warning(
                "Agent refused non-gateway task.answer while task has a pending recoverable runtime pause. "
                "event=agent_task_answer_pause_forged agent_id=%s task_id=%s issuer_agent=%s message_id=%s",
                agent_id,
                decoded.task_id,
                issuer_agent,
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=decoded.task_id)
        queries = list(agent.task_manager.get_task_queries(decoded.task_id))
        open_request = _find_open_question_request(queries, decoded.question_id)
        asked_agent = str(getattr(parent_task_info.header, "from_agent_id", "") or "").strip()
        if (
            open_request is None
            or open_request.query_reason == TaskQueryReason.RECOVERABLE_RUNTIME_PAUSE
            or not asked_agent
            or asked_agent != issuer_agent
        ):
            agent_logger.warning(
                "Agent refused non-gateway task.answer that did not match an open agent question to issuer. "
                "event=agent_task_answer_agent_mismatch agent_id=%s task_id=%s question_id=%s "
                "issuer_agent=%s expected_agent=%s message_id=%s",
                agent_id,
                decoded.task_id,
                decoded.question_id,
                issuer_agent,
                asked_agent or "-",
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=decoded.task_id)

    def _find_open_question_request(
        queries: Sequence[TaskQuery],
        question_id: str,
    ) -> Optional[TaskQuery]:
        open_request: Optional[TaskQuery] = None
        for query in queries:
            if query.task_query_id != question_id:
                continue
            if query.query_type == MessageMetaType.REQUEST:
                open_request = query
            elif query.query_type == MessageMetaType.RESPONSE:
                open_request = None
        return open_request

    def _validate_question_closed(
        verified: VerifiedFrame,
        decoded: DecodedQuestionClosed,
    ) -> bool:
        """Validate ``question.closed`` against trusted open-question state before waking (C22).

        Returns ``True`` when the question is still open and sender is authorized to close it;
        returns ``False`` (without waking) when the question is unknown, already answered, or
        already closed; raises ``DeliveryRefused('not_holder')`` on forged senders or attempts
        to close a ``RECOVERABLE_RUNTIME_PAUSE`` wait.
        """

        parent_task_info = agent.task_manager.get_task_info(decoded.task_id)
        if parent_task_info is None:
            if custody_coordinator.has_pending_pre_adoption_takeover(decoded.task_id):
                raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")
            agent_logger.info(
                "Ignored stale question.closed for absent task without waking. "
                "event=agent_question_closed_stale agent_id=%s task_id=%s question_id=%s reason=%s detail=task_absent",
                agent_id,
                decoded.task_id,
                decoded.question_id,
                decoded.reason,
            )
            return False

        if agent.task_manager.is_terminal_state(parent_task_info.state):
            agent_logger.info(
                "Ignored stale question.closed for already-terminal task without waking. "
                "event=agent_question_closed_stale agent_id=%s task_id=%s question_id=%s reason=%s detail=task_terminal",
                agent_id,
                decoded.task_id,
                decoded.question_id,
                decoded.reason,
            )
            return False

        pending_pause = agent.task_manager.get_pending_recoverable_pause(decoded.task_id)
        queries = list(agent.task_manager.get_task_queries(decoded.task_id))
        open_request = _find_open_question_request(queries, decoded.question_id)

        # C22 / C29: Never allow question.closed to forge a resume of a RECOVERABLE_RUNTIME_PAUSE
        # when the incoming question_id targets that pause wait itself (while still allowing a
        # legitimate close of a separate open question on the same task).
        is_pause_target = (
            (open_request is not None and open_request.query_reason == TaskQueryReason.RECOVERABLE_RUNTIME_PAUSE)
            or (
                pending_pause is not None
                and getattr(pending_pause, "query_id", None) == decoded.question_id
            )
        )
        if is_pause_target:
            agent_logger.warning(
                "Agent refused question.closed targeting or colliding with a recoverable runtime pause. "
                "event=agent_question_closed_pause_forged agent_id=%s task_id=%s question_id=%s "
                "sender_kind=%s sender_agent=%s message_id=%s",
                agent_id,
                decoded.task_id,
                decoded.question_id,
                decoded.sender_kind,
                decoded.sender_agent_id or "-",
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=decoded.task_id)

        escalation_sub = _open_blocking_escalation_subtask(decoded.task_id, decoded.question_id)
        if escalation_sub is not None:
            if decoded.sender_kind in ("lead_host", "team_services"):
                return True
            agent_logger.warning(
                "Agent refused gateway question.closed targeting an agent-to-lead escalation. "
                "event=agent_question_closed_escalation_sender_refused agent_id=%s task_id=%s "
                "question_id=%s sender_kind=%s message_id=%s",
                agent_id,
                decoded.task_id,
                decoded.question_id,
                decoded.sender_kind,
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=decoded.task_id)

        if _is_waiting_worker_setup_answer(parent_task_info, decoded.task_id, decoded.question_id):
            if decoded.sender_kind in ("lead_host", "team_services"):
                return True
            agent_logger.warning(
                "Agent refused gateway question.closed targeting a worker setup wait. "
                "event=agent_question_closed_setup_sender_refused agent_id=%s task_id=%s "
                "question_id=%s sender_kind=%s message_id=%s",
                agent_id,
                decoded.task_id,
                decoded.question_id,
                decoded.sender_kind,
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=decoded.task_id)

        if open_request is None:
            agent_logger.info(
                "Ignored stale or already-answered question.closed without waking. "
                "event=agent_question_closed_stale agent_id=%s task_id=%s question_id=%s reason=%s detail=not_open",
                agent_id,
                decoded.task_id,
                decoded.question_id,
                decoded.reason,
            )
            return False

        is_person_task = (
            parent_task_info.meta.requester_type == RequesterType.USER_REQUESTER
            or parent_task_info.task.parent_task_id is None
        )
        if is_person_task:
            if decoded.sender_kind in ("gateway", "team_services"):
                return True
            agent_logger.warning(
                "Agent refused lead_host question.closed on a top-level person task. "
                "event=agent_question_closed_person_task_forged agent_id=%s task_id=%s "
                "question_id=%s sender_agent=%s message_id=%s",
                agent_id,
                decoded.task_id,
                decoded.question_id,
                decoded.sender_agent_id or "-",
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=decoded.task_id)

        # C29: Delegated agent task: allow team_services, the asking agent
        # (parent_task_info.header.from_agent_id), or the verified team lead (which sends
        # question.closed(request_ended) when a root request stops across delegated subtasks).
        if decoded.sender_kind == "team_services":
            return True
        asked_agent = str(getattr(parent_task_info.header, "from_agent_id", "") or "").strip()
        resolved_lead = _resolve_team_lead_id()
        if (
            decoded.sender_kind == "lead_host"
            and decoded.sender_agent_id
            and decoded.sender_agent_id != agent_id
            and (
                (asked_agent and decoded.sender_agent_id == asked_agent)
                or (resolved_lead and decoded.sender_agent_id == resolved_lead)
            )
        ):
            return True
        agent_logger.warning(
            "Agent refused question.closed from unauthorized sender for delegated agent question. "
            "event=agent_question_closed_sender_refused agent_id=%s task_id=%s question_id=%s "
            "sender_kind=%s sender_agent=%s message_id=%s",
            agent_id,
            decoded.task_id,
            decoded.question_id,
            decoded.sender_kind,
            decoded.sender_agent_id or "-",
            verified.frame.message_id,
        )
        raise DeliveryRefused("not_holder", task_id=decoded.task_id)

    async def _admit_answer(
        decoded: DecodedProtocol1TaskAnswer,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        # C43 (Probe Q): Never acknowledge/admit a protocol 1 task.answer while its target task has
        # a pending pre-adoption takeover; keep it durable in JetStream until adoption completes.
        if custody_coordinator.has_pending_pre_adoption_takeover(decoded.task_id):
            raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")
        # Resolve pending blocking manager_escalation subtask first (C03), else TaskQuery wait.
        escalation_sub = _open_blocking_escalation_subtask(decoded.task_id, decoded.question_id)
        if escalation_sub is not None:
            query_msg = decoded.envelope.msg_content
            assert isinstance(query_msg, TaskQuery)
            answer_text = str(query_msg.message or "")
            attachments = list(query_msg.attachments or ())
            sub_response = Task(
                task_id=decoded.question_id,
                parent_task_id=decoded.task_id,
                task_type=MessageMetaType.RESPONSE,
                problem_statement=escalation_sub.task.problem_statement,
                answer=answer_text,
                attachments=attachments,
            )
            synth_envelope = MessageEnvelope(
                msg_content=sub_response,
                msg_header=decoded.envelope.msg_header,
                msg_meta=decoded.envelope.msg_meta,
            )
            status: ReplayStatus = await agent.deferred_inbox.admit_with_replay(
                synth_envelope,
                replay_admission=replay_admission,
            )
            if status is ReplayStatus.NEW:
                on_admitted()
            return status

        # Translate a requester/lead refusal task.answer for a worker credential/signup request
        # into SecureCredentialCollectionResult so _handle_secure_credential_collection_result
        # resumes the waiting specialist with escalation guidance (C32).
        parent_task_info = agent.task_manager.get_task_info(decoded.task_id)
        if _is_waiting_worker_setup_answer(parent_task_info, decoded.task_id, decoded.question_id):
            query_msg = decoded.envelope.msg_content
            assert isinstance(query_msg, TaskQuery)
            answer_text = str(query_msg.message or "").strip() or DELEGATE_CREDENTIAL_REQUEST_REFUSAL
            setup_meta = pending_setup_requests.pop((decoded.task_id, decoded.question_id), None)
            service_name = setup_meta[0] if setup_meta else "requested_service"
            credential_key = setup_meta[1] if setup_meta else "unavailable"
            cred_result = SecureCredentialCollectionResult(
                credential_request_id=decoded.question_id,
                status="credential_unavailable",
                credential_key=credential_key,
                service_name=service_name,
                parent_task_id=decoded.task_id,
                error=answer_text,
                continue_task=True,
            )
            cred_envelope = MessageEnvelope(
                msg_content=cred_result,
                msg_header=decoded.envelope.msg_header,
                msg_meta=decoded.envelope.msg_meta,
            )
            status = await agent.deferred_inbox.admit_with_replay(
                cred_envelope,
                replay_admission=replay_admission,
            )
            if status is ReplayStatus.NEW:
                on_admitted()
            return status

        status = await agent.deferred_inbox.admit_with_replay(
            decoded.envelope,
            replay_admission=replay_admission,
        )
        if status is ReplayStatus.NEW:
            on_admitted()
        return status

    _DECISION_AHEAD_DEFER_DELAY_SECONDS = 0.5
    _DECISION_AHEAD_MAX_DEFER_ATTEMPTS = 12
    _DECISION_AHEAD_MAX_DEFER_SECONDS = 10.0
    _DECISION_AHEAD_DEFERRAL_CACHE_LIMIT = 1024
    decision_ahead_deferrals: dict[str, tuple[int, datetime]] = {}

    async def _admit_delegated_result(
        decoded: DecodedDelegatedTaskResult,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        is_cancelled_result = decoded.outcome_state == "cancelled"
        sender_is_ts = bool(
            verified.certificate is not None
            and "team_services" in verified.certificate.roles
            and not (isinstance(verified.frame.issuer.agent, str) and verified.frame.issuer.agent.strip())
        )
        try:
            verified_holder = await asyncio.to_thread(
                verify_requester_task_result_holder,
                team_custody_repo,
                delegated_repo,
                team_id=team_id,
                task_id=decoded.task_id,
                sender_agent_id=decoded.sender_agent_id,
                custody_token=decoded.custody_token,
                receiver_agent_id=agent_id,
                receiver_is_lead=is_lead,
                allow_cancelled_terminal=is_cancelled_result,
                sender_is_team_services=sender_is_ts,
                logger=agent_logger,
            )
        except DeliveryRefused:
            from custom_agents.pending_report_runtime import resolve_cutoff_waiting_settings
            from custom_agents.protocol1_late_work import handle_requester_late_work_arrival

            late_decision = await asyncio.to_thread(
                handle_requester_late_work_arrival,
                work_ledger=bridge_holder[0]._work_ledger() if bridge_holder else None,
                team_custody_repo=team_custody_repo,
                team_id=team_id,
                task_id=decoded.task_id,
                sender_agent_id=decoded.sender_agent_id,
                kind="task.result",
                verified=verified,
                custody_token=decoded.custody_token,
                receiver_agent_id=agent_id,
                receiver_is_lead=is_lead,
                now=clock(),
                unreachable_overdue_seconds=resolve_cutoff_waiting_settings(agent)[0],
                logger=agent_logger,
            )
            if late_decision.action == "refuse_not_holder":
                raise
            return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)
        # C16(2): requester closes its local delegated subtask on stop and treats any later
        # cancelled task.result as optional/idempotent without failing or dead-lettering.
        if is_cancelled_result:
            local_info = await _run_task_manager_op(
                agent.task_manager, agent.task_manager.get_task_info, decoded.task_id
            )
            local_cancelled = await _run_task_manager_op(
                agent.task_manager, agent.task_manager.is_execution_cancelled, decoded.task_id
            )
            if local_info is None or local_cancelled or agent.task_manager.is_terminal_state(local_info.state):
                return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)
        envelope = decoded.envelope
        if sender_is_ts and verified_holder and verified_holder != "team_services":
            # C37: Preserve the adopted former holder's identity on the admitted response envelope.
            env_updates: dict[str, Any] = {
                "msg_header": envelope.msg_header.model_copy(
                    update={"from_agent_id": verified_holder}
                )
            }
            if envelope.msg_meta is not None:
                env_updates["msg_meta"] = envelope.msg_meta.model_copy(
                    update={"from_agent_name": verified_holder}
                )
            envelope = envelope.model_copy(update=env_updates)
        custody_rec = None
        parent_task_id: Optional[str] = (
            str(envelope.msg_content.parent_task_id)
            if isinstance(envelope.msg_content, Task) and envelope.msg_content.parent_task_id
            else None
        )
        root_task_id: Optional[str] = None
        if not parent_task_id:
            parent_task_id = await _run_task_manager_op(
                agent.task_manager, agent.task_manager.get_parent_task_id, decoded.task_id
            )
        if not parent_task_id and delegated_repo is not None:
            delegated_rec = await asyncio.to_thread(delegated_repo.get, team_id, decoded.task_id)
            if delegated_rec is not None and delegated_rec.parent_task_id:
                parent_task_id = delegated_rec.parent_task_id
        if team_custody_repo is not None:
            custody_rec = await asyncio.to_thread(team_custody_repo.get, team_id, decoded.task_id)
            if custody_rec is not None:
                if not parent_task_id and custody_rec.parent_task_id:
                    parent_task_id = custody_rec.parent_task_id
                if custody_rec.root_task_id:
                    root_task_id = custody_rec.root_task_id
        # C43: Keep protocol 1 task.result durable in JetStream while the task or its parent/root
        # has a pending pre-adoption takeover instead of acknowledging into an in-memory buffer.
        if (
            custody_coordinator.has_pending_pre_adoption_takeover(decoded.task_id)
            or (parent_task_id and custody_coordinator.has_pending_pre_adoption_takeover(parent_task_id))
            or (root_task_id and custody_coordinator.has_pending_pre_adoption_takeover(root_task_id))
        ):
            raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")
        # A3 / C01 / C23: When this subtask carries forward_result_to_person, team_services'
        # verdict on work.team is the single authority. If the lead receives the worker's
        # primary task.result before team_services has closed the subtask copy, defer delivery
        # cleanly (bounded) BEFORE any WorkLedger/relay/inbox side effects so the lead never
        # starts a model turn while team_services is still forwarding the result.
        owner_root_tid = root_task_id or parent_task_id
        has_forward_decision = False
        if owner_root_tid and decoded.outcome_state in ("completed", "partial"):
            has_forward_decision = bool(
                custody_rec is not None
                and any(d.get("kind") == "forward_result_to_person" for d in custody_rec.decisions_ahead)
            )
            if not has_forward_decision and bridge_holder and parent_task_id:
                ledger = bridge_holder[0]._work_ledger()
                if ledger is not None:
                    sub_lbl = await asyncio.to_thread(
                        ledger.get_label_by_record_id,
                        label_kind="subtask",
                        record_id=decoded.task_id,
                        task_id=parent_task_id,
                    )
                    raw_da = (sub_lbl.metadata or {}).get("decisions_ahead") if sub_lbl is not None else None
                    if isinstance(raw_da, list):
                        has_forward_decision = any(
                            isinstance(d, Mapping) and d.get("kind") == "forward_result_to_person"
                            for d in raw_da
                        )
        root_already_closed_by_da = False
        if has_forward_decision and owner_root_tid:
            now_dt = clock()
            subtask_still_open_in_custody = False
            if team_custody_repo is not None:
                if custody_rec is not None and custody_rec.is_open:
                    subtask_still_open_in_custody = True
                else:
                    # F3: Trust ONLY the explicit atomic decision_ahead_result_forwarded marker
                    # written by team_services when forward_specs were actually enqueued, never
                    # inferring forwarding from terminal state alone (a lead-reporting schedule_run
                    # whose forward declined still marks state='completed' and MUST be admitted).
                    root_custody = await asyncio.to_thread(team_custody_repo.get, team_id, owner_root_tid)
                    if (
                        (custody_rec is not None and bool(getattr(custody_rec, "decision_ahead_result_forwarded", False)))
                        or (
                            root_custody is not None
                            and bool(getattr(root_custody, "decision_ahead_result_forwarded", False))
                        )
                    ):
                        root_already_closed_by_da = True
            else:
                local_root_info = await _run_task_manager_op(
                    agent.task_manager, agent.task_manager.get_task_info, owner_root_tid
                )
                if local_root_info is not None and agent.task_manager.is_terminal_state(local_root_info.state):
                    root_already_closed_by_da = True
                else:
                    subtask_still_open_in_custody = True
            if subtask_still_open_in_custody:
                attempts, first_at = decision_ahead_deferrals.get(decoded.task_id, (0, now_dt))
                elapsed_s = max(0.0, (now_dt - first_at).total_seconds())
                if attempts < _DECISION_AHEAD_MAX_DEFER_ATTEMPTS and elapsed_s < _DECISION_AHEAD_MAX_DEFER_SECONDS:
                    if len(decision_ahead_deferrals) >= _DECISION_AHEAD_DEFERRAL_CACHE_LIMIT and decoded.task_id not in decision_ahead_deferrals:
                        oldest_key = next(iter(decision_ahead_deferrals))
                        decision_ahead_deferrals.pop(oldest_key, None)
                    decision_ahead_deferrals[decoded.task_id] = (attempts + 1, first_at)
                    raise DeferDelivery(
                        delay_seconds=_DECISION_AHEAD_DEFER_DELAY_SECONDS,
                        reason="awaiting_decision_ahead_verdict",
                    )
                decision_ahead_deferrals.pop(decoded.task_id, None)
                if bridge_holder and await _root_already_forwarded_by_decision_ahead(
                    bridge_holder[0], owner_root_tid
                ):
                    root_already_closed_by_da = True
                else:
                    agent_logger.warning(
                        "Timed out waiting for team_services decisions_ahead verdict on subtask result; "
                        "admitting to lead normally (C23). event=protocol1_decision_ahead_verdict_timeout "
                        "team_id=%s task_id=%s root_task_id=%s attempts=%d elapsed_s=%.2f",
                        team_id,
                        decoded.task_id,
                        owner_root_tid,
                        attempts,
                        elapsed_s,
                    )
            else:
                decision_ahead_deferrals.pop(decoded.task_id, None)
        if bridge_holder:
            await bridge_holder[0]._apply_registry_ledger_effect(
                "task.result",
                verified,
                event_id=f"task.result:{decoded.task_id}:{verified.frame.message_id}",
                task_id=parent_task_id,
            )
            from custom_agents.worker_mediation import (
                close_open_relays_for_subtask,
                deliver_coordination_waits_for_subtask,
            )

            await close_open_relays_for_subtask(
                bridge=bridge_holder[0],
                subtask_id=decoded.task_id,
                reason="request_ended",
            )
            await deliver_coordination_waits_for_subtask(
                bridge=bridge_holder[0],
                subtask_id=decoded.task_id,
                outcome_state=decoded.outcome_state,
                verified=verified,
                custody_repo=team_custody_repo,
            )
        if root_already_closed_by_da and owner_root_tid:
            from custom_agents.task_terminalization_runtime import (
                silent_complete_root_for_decision_ahead,
            )

            await silent_complete_root_for_decision_ahead(
                agent,
                root_task_id=owner_root_tid,
                now_iso=clock().isoformat(),
                logger=agent_logger,
            )
            agent_logger.info(
                "Skipped deferred_inbox admission for subtask result already forwarded by decisions_ahead. "
                "event=protocol1_delegated_result_closed_by_decision_ahead team_id=%s task_id=%s root_task_id=%s",
                team_id,
                decoded.task_id,
                owner_root_tid,
            )
            return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)
        if isinstance(envelope.msg_content, Task) and not envelope.msg_content.parent_task_id:
            if parent_task_id:
                envelope = envelope.model_copy(
                    update={
                        "msg_content": envelope.msg_content.model_copy(
                            update={"parent_task_id": parent_task_id}
                        )
                    }
                )
            elif (
                custody_rec is not None
                and custody_rec.parent_task_id is None
                and custody_rec.origin in {"schedule_run", "system_work"}
                and (
                    (custody_rec.target_kind == "pool" and custody_rec.target_id == MEM_REVIEW_AGENT_TYPE)
                    or custody_rec.holder_agent_type == MEM_REVIEW_AGENT_TYPE
                )
            ):
                agent_logger.debug(
                    "Accepted protocol 1 completion result for fire-and-forget memory review task. "
                    "event=protocol1_memory_review_result_closed team_id=%s task_id=%s sender=%s state=%s",
                    team_id,
                    decoded.task_id,
                    decoded.sender_agent_id,
                    decoded.outcome_state,
                )
                return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)
        status: ReplayStatus = await agent.deferred_inbox.admit_with_replay(
            envelope,
            replay_admission=replay_admission,
        )
        if status is ReplayStatus.NEW:
            on_admitted()
        return status

    async def _handle_task_claimed(
        decoded: DecodedTaskClaimed,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        _ = verified
        outcome = await asyncio.to_thread(
            verify_requester_task_claimed,
            team_custody_repo,
            delegated_repo,
            team_id=team_id,
            decoded=decoded,
            logger=agent_logger,
        )
        if outcome is not None and outcome.moved:
            agent_logger.info(
                "Delegated task moved to a new authoritative holder. "
                "event=protocol1_delegated_task_holder_moved team_id=%s task_id=%s "
                "new_holder=%s handed_over=%s",
                team_id,
                decoded.task_id,
                decoded.claimant_agent_id,
                outcome.handed_over,
            )
        # C16: Update delegation holder ONLY when team_services custody confirmed this claimant
        # as the active holder (non-None outcome with open record), taking the holder from outcome.record.
        authoritative_holder = (
            outcome.record.holder_agent_id
            if outcome is not None and outcome.record is not None and not outcome.already_closed
            else None
        )
        runtime_store = getattr(agent.task_manager, "runtime_state_store", None)
        # C18: Deliver pending mediation answers BEFORE committing the claim replay so a
        # transient publish failure lets JetStream redelivery retry instead of losing the answer.
        if authoritative_holder and bridge_holder:
            from custom_agents.worker_mediation import deliver_pending_mediation_answers_for_subtask

            await deliver_pending_mediation_answers_for_subtask(
                bridge=bridge_holder[0],
                subtask_id=decoded.task_id,
                holder_agent_id=authoritative_holder,
            )
        if (
            authoritative_holder
            and runtime_store is not None
            and hasattr(runtime_store, "commit_protocol1_replay_with_thread_changes")
        ):
            from storage.thread_record_sql import ThreadDelegationHolderUpdate, ThreadRecordChanges

            return await asyncio.to_thread(
                runtime_store.commit_protocol1_replay_with_thread_changes,
                team_id=team_id,
                owner_agent_id=agent_id,
                replay_admission=replay_admission,
                thread_changes=ThreadRecordChanges(
                    holder_updates=(
                        ThreadDelegationHolderUpdate(
                            child_task_id=decoded.task_id,
                            holder_agent_id=authoritative_holder,
                        ),
                    )
                ),
            )
        return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)

    async def _handle_task_handback(
        decoded: DecodedTaskHandback,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        from custom_agents.protocol1_custody_runtime import (
            CONFIRMATION_TIMEOUT_REASON,
            verify_requester_task_handback_details,
        )

        _ = verified
        # GEN-2: Defer handbacks whose task/parent/root is pending pre-adoption custody takeover
        # BEFORE verify_requester_task_handback_details mutates delegated_repo or closes custody.
        related_ids = [decoded.task_id]
        row_hint, del_hint = await asyncio.to_thread(
            lambda: (
                team_custody_repo.get(team_id, decoded.task_id),
                delegated_repo.get(team_id, decoded.task_id) if delegated_repo is not None else None,
            )
        )
        for candidate in (
            getattr(row_hint, "parent_task_id", None),
            getattr(row_hint, "root_task_id", None),
            getattr(del_hint, "parent_task_id", None),
        ):
            if isinstance(candidate, str) and candidate and candidate not in related_ids:
                related_ids.append(candidate)
        if any(custody_coordinator.has_pending_pre_adoption_takeover(cid) for cid in related_ids):
            raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")
        # C16(3): check local stop state before redispatching and drop handbacks for stopped tasks.
        local_cancelled = await _run_task_manager_op(
            agent.task_manager, agent.task_manager.is_execution_cancelled, decoded.task_id
        )
        if local_cancelled:
            agent_logger.info(
                "Dropped task.handback because this requester already stopped the task locally. "
                "event=protocol1_handback_dropped_for_stopped_task team_id=%s task_id=%s handback_id=%s",
                team_id,
                decoded.task_id,
                decoded.handback_id,
            )
            return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)
        decision = await asyncio.to_thread(
            verify_requester_task_handback_details,
            team_custody_repo,
            delegated_repo,
            team_id=team_id,
            decoded=decoded,
            schedule_store=getattr(agent, "_schedule_store", None),
            logger=agent_logger,
        )
        if decision.should_process:
            parent_id = await _run_task_manager_op(
                agent.task_manager, agent.task_manager.get_parent_task_id, decoded.task_id
            )
            if (
                decoded.disposition == "not_started"
                and decoded.reason == CONFIRMATION_TIMEOUT_REASON
                and parent_id is not None
            ):
                handle_protocol1_confirmation_timeout_handback = (
                    _resolve_confirmation_timeout_handback_handler()
                )
                await handle_protocol1_confirmation_timeout_handback(
                    agent,
                    task_id=decoded.task_id,
                    handback_id=decoded.handback_id,
                    prior_holder_agent_id=decoded.sender_agent_id,
                    reason=decoded.reason,
                    already_requeued=decision.delegated_requeued,
                )
            else:
                handle_protocol1_task_handback = _resolve_protocol1_task_handback_handler()
                await handle_protocol1_task_handback(
                    agent,
                    decoded=decoded,
                    custody_row=decision.custody_row,
                    delegated_already_requeued=decision.delegated_requeued,
                )
        # C16: Clear delegation holder ONLY when the handback is authoritative (should_process or
        # delegated_requeued) AND only if the current holder matches the handback's sender.
        runtime_store = getattr(agent.task_manager, "runtime_state_store", None)
        if (
            (decision.should_process or decision.delegated_requeued)
            and runtime_store is not None
            and hasattr(runtime_store, "commit_protocol1_replay_with_thread_changes")
        ):
            from storage.thread_record_sql import ThreadDelegationHolderUpdate, ThreadRecordChanges

            return await asyncio.to_thread(
                runtime_store.commit_protocol1_replay_with_thread_changes,
                team_id=team_id,
                owner_agent_id=agent_id,
                replay_admission=replay_admission,
                thread_changes=ThreadRecordChanges(
                    holder_updates=(
                        ThreadDelegationHolderUpdate(
                            child_task_id=decoded.task_id,
                            holder_agent_id=None,
                            expected_holder_agent_id=decoded.sender_agent_id,
                        ),
                    )
                ),
            )
        return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)

    async def _handle_task_report(
        decoded: DecodedTaskReport,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        is_lessons_report = decoded.kind_type == "lessons" and decoded.lessons_envelope is not None
        require_lead = not is_lessons_report
        try:
            provenance = await asyncio.to_thread(
                verify_report_or_question_holder,
                team_custody_repo,
                getattr(agent, "_schedule_store", None),
                team_id=team_id,
                task_id=decoded.task_id,
                sender_agent_id=decoded.sender_agent_id,
                receiver_agent_id=agent_id,
                receiver_is_lead=is_lead,
                require_lead_receiver=require_lead,
                logger=agent_logger,
            )
        except DeliveryRefused:
            if require_lead and not is_lead:
                raise
            from custom_agents.pending_report_runtime import resolve_cutoff_waiting_settings
            from custom_agents.protocol1_late_work import handle_requester_late_work_arrival

            late_decision = await asyncio.to_thread(
                handle_requester_late_work_arrival,
                work_ledger=bridge_holder[0]._work_ledger() if bridge_holder else None,
                team_custody_repo=team_custody_repo,
                team_id=team_id,
                task_id=decoded.task_id,
                sender_agent_id=decoded.sender_agent_id,
                kind="task.report",
                verified=verified,
                receiver_agent_id=agent_id,
                receiver_is_lead=is_lead,
                now=clock(),
                unreachable_overdue_seconds=resolve_cutoff_waiting_settings(agent)[0],
                logger=agent_logger,
            )
            if late_decision.action == "refuse_not_holder":
                raise
            return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)
        if is_lessons_report and decoded.lessons_envelope is not None:
            handler = getattr(agent, "_handle_after_action_report", None)
            lessons_content = decoded.lessons_envelope.msg_content
            if callable(handler) and isinstance(lessons_content, AfterActionReport):
                if not lessons_content.parent_task_id:
                    parent_id = await _run_task_manager_op(
                        agent.task_manager, agent.task_manager.get_parent_task_id, decoded.task_id
                    )
                    if not parent_id and getattr(provenance, "parent_task_id", None):
                        parent_id = str(provenance.parent_task_id)
                    if not parent_id and delegated_repo is not None:
                        delegated_rec = await asyncio.to_thread(delegated_repo.get, team_id, decoded.task_id)
                        if delegated_rec is not None and delegated_rec.parent_task_id:
                            parent_id = delegated_rec.parent_task_id
                    if parent_id:
                        lessons_content = lessons_content.model_copy(
                            update={"parent_task_id": parent_id}
                        )
                if (
                    lessons_content.parent_task_id
                    and custody_coordinator.has_pending_pre_adoption_takeover(lessons_content.parent_task_id)
                ):
                    raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")
                enriched_lessons_meta = _derive_escalation_provenance_meta(
                    agent,
                    team_id=team_id,
                    worker_task_id=decoded.task_id,
                    provenance=provenance,
                    team_custody_repo=team_custody_repo,
                    person_resolver=_person_resolver,
                    base_meta=decoded.lessons_envelope.msg_meta or MessageMeta(),
                )
                res = handler(
                    report=lessons_content,
                    msg_header=decoded.lessons_envelope.msg_header,
                    msg_meta=enriched_lessons_meta,
                )
                if inspect.isawaitable(res):
                    await res
            if bridge_holder:
                await bridge_holder[0]._apply_registry_ledger_effect(
                    "task.report",
                    verified,
                    event_id=f"task.report:{decoded.report_id}",
                    task_id=decoded.task_id,
                )
            return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)

        # worker_result escalation: admit a no-reply lead review turn carrying verified provenance.
        report_task = Task(
            task_id=decoded.report_id,
            parent_task_id=decoded.task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement=decoded.worker_result_text or decoded.summary,
            attachments=list(decoded.decoded_attachments or ()),
        )
        esc_ctx = ManagerEscalationContext(
            escalation_id=decoded.report_id,
            escalation_type="worker_result",
            source_task_id=decoded.task_id,
            source_schedule_id=provenance.schedule_id,
            source_agent_id=decoded.sender_agent_id,
            source_agent_name=decoded.sender_agent_id,
            source_named_agent_type=decoded.sender_agent_type,
            original_requester="worker_schedule" if provenance.schedule_id else "worker_task",
            for_person=decoded.for_person,
            notice_urgency=(
                "urgent"
                if decoded.notice_urgency == "urgent"
                else ("normal" if decoded.notice_urgency == "normal" else None)
            ),
        )
        base_meta = MessageMeta(
            from_agent_name=decoded.sender_agent_id,
            requester_type=RequesterType.AGENT_REQUESTER,
            is_response_requested=False,
            manager_escalation=esc_ctx,
        )
        enriched_meta = _derive_escalation_provenance_meta(
            agent,
            team_id=team_id,
            worker_task_id=decoded.task_id,
            provenance=provenance,
            team_custody_repo=team_custody_repo,
            person_resolver=_person_resolver,
            base_meta=base_meta,
        )
        report_envelope = MessageEnvelope(
            msg_content=report_task,
            msg_header=MessageHeader(
                message_id=verified.frame.message_id,
                idempotency_key=verified.frame.idempotency_key,
                from_agent_id=decoded.sender_agent_id,
                to_routing_path=agent_id,
                response_routing_key=decoded.sender_agent_id,
                agent_signature="",
                verified_issuer_kind="agent",
            ),
            msg_meta=enriched_meta,
        )
        if bridge_holder:
            await bridge_holder[0]._apply_registry_ledger_effect(
                "task.report",
                verified,
                event_id=f"task.report:{decoded.report_id}",
                task_id=decoded.task_id,
            )
        status: ReplayStatus = await agent.deferred_inbox.admit_with_replay(
            report_envelope,
            replay_admission=replay_admission,
        )
        if status is ReplayStatus.NEW:
            on_admitted()
        return status

    async def _handle_task_question(
        decoded: DecodedAgentTaskQuestion,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        # C43 / C50.3: Defer direct task.question durably while target task, parent, or root has
        # a pending pre-adoption takeover (matching _admit_delegated_result).
        envelope_parent_id = getattr(
            getattr(decoded.task_query_envelope, "msg_content", None), "parent_task_id", None
        )
        if custody_coordinator.has_pending_pre_adoption_takeover(decoded.task_id) or (
            isinstance(envelope_parent_id, str)
            and envelope_parent_id
            and custody_coordinator.has_pending_pre_adoption_takeover(envelope_parent_id)
        ):
            raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")
        # TaskQuery clarification / runtime_pause / recovery_checkpoint from a delegated worker:
        # Real TaskQuery ids default to 'task_query_id_<hex>' (plus 'query_' in tests, C32).
        task_info_for_query = (
            await _run_task_manager_op(agent.task_manager, agent.task_manager.get_task_info, decoded.task_id)
            if (
                decoded.purpose_type == "input"
                and decoded.task_query_envelope is not None
                and decoded.question_id.startswith(("task_query_id_", "query_"))
            )
            else None
        )
        is_direct_task_query = decoded.purpose_type in {"runtime_pause", "recovery_checkpoint"} or (
            decoded.purpose_type == "input"
            and decoded.task_query_envelope is not None
            and decoded.question_id.startswith(("task_query_id_", "query_"))
            and task_info_for_query is not None
        )
        from custom_agents.worker_mediation import is_direct_worker_credential_request_id

        is_direct_setup_refusal = (
            decoded.purpose_type == "setup"
            and is_direct_worker_credential_request_id(decoded.question_id)
        )
        provenance = await asyncio.to_thread(
            verify_report_or_question_holder,
            team_custody_repo,
            getattr(agent, "_schedule_store", None),
            team_id=team_id,
            task_id=decoded.task_id,
            sender_agent_id=decoded.sender_agent_id,
            receiver_agent_id=agent_id,
            receiver_is_lead=is_lead,
            require_lead_receiver=not (is_direct_setup_refusal or is_direct_task_query),
            logger=agent_logger,
        )
        if (
            provenance.parent_task_id
            and custody_coordinator.has_pending_pre_adoption_takeover(provenance.parent_task_id)
        ) or (
            provenance.root_task_id
            and custody_coordinator.has_pending_pre_adoption_takeover(provenance.root_task_id)
        ):
            raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")
        # Raw worker credential/signup form requests (cred_req_/signup_req_) are refused directly
        # with DELEGATE_CREDENTIAL_REQUEST_REFUSAL (C32); Phase 4 mediated setup task.question
        # turns proceed to the lead so the lead opens the form while secrets stay person->gateway->broker.
        if is_direct_setup_refusal:
            existing_digest = await asyncio.to_thread(replay_ledger.lookup, replay_admission.replay_key)
            if existing_digest is not None:
                return (
                    ReplayStatus.DUPLICATE
                    if existing_digest == replay_admission.frame_digest
                    else ReplayStatus.CONFLICT
                )
            if bridge_holder:
                await bridge_holder[0].send_task_answer(
                    recipient_agent_id=decoded.sender_agent_id,
                    question_id=decoded.question_id,
                    task_id=decoded.task_id,
                    text=DELEGATE_CREDENTIAL_REQUEST_REFUSAL,
                )
            agent_logger.info(
                "Refused worker setup task.question with DELEGATE_CREDENTIAL_REQUEST_REFUSAL. "
                "event=agent_setup_question_refused agent_id=%s task_id=%s question_id=%s sender_agent_id=%s",
                agent_id,
                decoded.task_id,
                decoded.question_id,
                decoded.sender_agent_id,
            )
            return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)

        if is_direct_task_query and decoded.task_query_envelope is not None:
            if bridge_holder:
                await bridge_holder[0]._apply_registry_ledger_effect(
                    "task.question",
                    verified,
                    event_id=f"task.question:{decoded.question_id}",
                    task_id=decoded.task_id,
                )
            status: ReplayStatus = await agent.deferred_inbox.admit_with_replay(
                decoded.task_query_envelope,
                replay_admission=replay_admission,
            )
            if status is ReplayStatus.NEW:
                on_admitted()
            return status

        # Blocking manager_escalation / setup question: check question_id idempotency and admit a
        # lead model turn carrying reply_question_id so its terminal response emits task.answer (C03).
        existing_q = await _run_task_manager_op(
            agent.task_manager, agent.task_manager.get_task_info, decoded.question_id
        )
        if existing_q is not None:
            return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)

        esc_ctx = (
            decoded.escalation_context.model_copy(
                update={
                    "source_schedule_id": provenance.schedule_id,
                    "original_requester": "worker_schedule" if provenance.schedule_id else "worker_task",
                    "reply_question_id": decoded.question_id,
                    "reply_worker_agent_id": decoded.sender_agent_id,
                    "reply_worker_task_id": decoded.task_id,
                },
                deep=True,
            )
            if decoded.escalation_context is not None
            else ManagerEscalationContext(
                escalation_id=decoded.question_id,
                escalation_type="needs_user_input",
                source_task_id=decoded.task_id,
                source_schedule_id=provenance.schedule_id,
                source_agent_id=decoded.sender_agent_id,
                source_agent_name=decoded.sender_agent_id,
                source_named_agent_type=decoded.sender_agent_type,
                original_requester="worker_schedule" if provenance.schedule_id else "worker_task",
                reply_question_id=decoded.question_id,
                reply_worker_agent_id=decoded.sender_agent_id,
                reply_worker_task_id=decoded.task_id,
            )
        )
        escalation_task = Task(
            task_id=decoded.question_id,
            parent_task_id=decoded.task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement=decoded.text,
        )
        base_meta = MessageMeta(
            from_agent_name=decoded.sender_agent_id,
            requester_type=RequesterType.AGENT_REQUESTER,
            is_response_requested=True,
            manager_escalation=esc_ctx,
        )
        enriched_meta = _derive_escalation_provenance_meta(
            agent,
            team_id=team_id,
            worker_task_id=decoded.task_id,
            provenance=provenance,
            team_custody_repo=team_custody_repo,
            person_resolver=_person_resolver,
            base_meta=base_meta,
        )
        question_envelope = MessageEnvelope(
            msg_content=escalation_task,
            msg_header=MessageHeader(
                message_id=verified.frame.message_id,
                idempotency_key=verified.frame.idempotency_key,
                from_agent_id=decoded.sender_agent_id,
                to_routing_path=agent_id,
                response_routing_key=decoded.sender_agent_id,
                agent_signature="",
                verified_issuer_kind="agent",
            ),
            msg_meta=enriched_meta,
        )
        if bridge_holder:
            await bridge_holder[0]._apply_registry_ledger_effect(
                "task.question",
                verified,
                event_id=f"task.question:{decoded.question_id}",
                task_id=decoded.task_id,
            )
        status = await agent.deferred_inbox.admit_with_replay(
            question_envelope,
            replay_admission=replay_admission,
        )
        if status is ReplayStatus.NEW:
            on_admitted()
        return status

    async def _handle_task_progress(
        decoded: DecodedTaskProgress,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        _ = verified
        await asyncio.to_thread(
            verify_requester_task_result_holder,
            team_custody_repo,
            delegated_repo,
            team_id=team_id,
            task_id=decoded.task_id,
            sender_agent_id=decoded.sender_agent_id,
            custody_token=decoded.custody_token,
            receiver_agent_id=agent_id,
            receiver_is_lead=is_lead,
            logger=agent_logger,
        )
        if bridge_holder:
            await bridge_holder[0]._apply_registry_ledger_effect(
                "task.progress",
                verified,
                event_id=f"task.progress:{decoded.task_id}:{decoded.custody_token}:{decoded.sequence}",
                task_id=decoded.task_id,
            )
        agent_logger.debug(
            "Recorded protocol 1 task.progress update from authoritative holder. "
            "event=protocol1_task_progress_received team_id=%s task_id=%s sender=%s state=%s",
            team_id,
            decoded.task_id,
            decoded.sender_agent_id,
            decoded.state,
        )
        return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)

    async def _handle_task_account(
        decoded: DecodedTaskAccount,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        await asyncio.to_thread(
            verify_requester_task_result_holder,
            team_custody_repo,
            delegated_repo,
            team_id=team_id,
            task_id=decoded.task_id,
            sender_agent_id=decoded.sender_agent_id,
            custody_token=None,
            receiver_agent_id=agent_id,
            receiver_is_lead=is_lead,
            logger=agent_logger,
        )
        if bridge_holder:
            await bridge_holder[0]._apply_registry_ledger_effect(
                "task.account",
                verified,
                event_id=f"task.account:{decoded.task_id}:{verified.frame.message_id}",
                task_id=decoded.task_id,
            )
        agent_logger.debug(
            "Recorded protocol 1 task.account update from authoritative holder. "
            "event=protocol1_task_account_received team_id=%s task_id=%s sender=%s",
            team_id,
            decoded.task_id,
            decoded.sender_agent_id,
        )
        return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)

    async def _read_open_inbound_questions_for_task(task_id: str) -> list[Any]:
        """Load open inbound thread questions for ``task_id`` and its delegated children BEFORE stop closes rows (C21)."""

        store = getattr(agent.task_manager, "runtime_state_store", None)
        list_questions = getattr(store, "list_task_thread_questions", None)
        if not callable(list_questions):
            agent_logger.warning(
                "Skipped question.closed lookup because runtime_state_store lacks list_task_thread_questions. "
                "event=protocol1_question_closed_lookup_unavailable agent_id=%s task_id=%s",
                agent_id,
                task_id,
            )
            return []
        candidate_task_ids: list[str] = [task_id]
        list_delegations = getattr(store, "list_task_thread_delegations", None)
        if callable(list_delegations):
            try:
                delegations = await asyncio.to_thread(
                    list_delegations,
                    team_id=team_id,
                    owner_agent_id=agent_id,
                    parent_task_id=task_id,
                )
                for del_row in delegations or ():
                    child_id = str(getattr(del_row, "child_task_id", "") or "").strip()
                    if child_id and child_id not in candidate_task_ids:
                        candidate_task_ids.append(child_id)
            except Exception as exc:
                agent_logger.warning(
                    "Failed to list delegated subtasks when scanning inbound questions for question.closed. "
                    "event=protocol1_question_closed_delegation_lookup_failed agent_id=%s task_id=%s error=%s",
                    agent_id,
                    task_id,
                    exc,
                )
        matched: list[Any] = []
        seen_qids: set[str] = set()
        for tid in candidate_task_ids:
            try:
                open_questions = await asyncio.to_thread(
                    list_questions,
                    team_id=team_id,
                    owner_agent_id=agent_id,
                    task_id=tid,
                    status="open",
                )
            except Exception as exc:
                agent_logger.warning(
                    "Failed to read open thread questions for question.closed trigger. "
                    "event=protocol1_question_closed_lookup_failed agent_id=%s task_id=%s error=%s",
                    agent_id,
                    tid,
                    exc,
                )
                continue
            local_queries = list(
                await _run_task_manager_op(agent.task_manager, agent.task_manager.get_task_queries, tid)
            )
            local_pause = await _run_task_manager_op(
                agent.task_manager, agent.task_manager.get_pending_recoverable_pause, tid
            )
            local_info = await _run_task_manager_op(
                agent.task_manager, agent.task_manager.get_task_info, tid
            )
            for q_row in open_questions or ():
                if q_row.direction != "inbound":
                    continue
                if q_row.peer_target not in ("agent", "edge") or not q_row.peer_id:
                    continue
                if q_row.question_id in seen_qids:
                    continue
                # C29: Skip RECOVERABLE_RUNTIME_PAUSE and setup waits (task.stop ends those directly).
                local_open = _find_open_question_request(local_queries, str(q_row.question_id))
                if (
                    (local_open is not None and local_open.query_reason == TaskQueryReason.RECOVERABLE_RUNTIME_PAUSE)
                    or (local_pause is not None and getattr(local_pause, "query_id", None) == q_row.question_id)
                    or (
                        local_info is not None
                        and _is_waiting_worker_setup_answer(local_info, tid, str(q_row.question_id))
                    )
                ):
                    continue
                seen_qids.add(q_row.question_id)
                matched.append(q_row)
        return matched

    async def _emit_question_closed_for_rows(
        rows: Sequence[Any],
        *,
        reason: str = "request_ended",
    ) -> int:
        if not bridge_holder or not is_lead or not rows:
            return 0
        closed_sent = 0
        for q_row in rows:
            try:
                await bridge_holder[0].send_question_closed(
                    question_id=str(q_row.question_id),
                    task_id=str(q_row.task_id),
                    reason=reason,
                    recipient_target=str(q_row.peer_target),
                    recipient_id=str(q_row.peer_id),
                    deduplicate_unsent=True,
                )
                closed_sent += 1
            except Exception as exc:
                agent_logger.warning(
                    "Failed to emit question.closed while closing task. "
                    "event=protocol1_question_closed_send_failed task_id=%s question_id=%s reason=%s error=%s",
                    getattr(q_row, "task_id", "-"),
                    getattr(q_row, "question_id", "-"),
                    reason,
                    exc,
                )
        return closed_sent

    async def _handle_task_stop(
        decoded: DecodedTaskStop,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        # C21: Capture open inbound worker questions BEFORE handle_task_stop clears thread rows,
        # and emit question.closed(request_ended) only when this agent is an allowed sender (lead).
        open_inbound = (
            await _read_open_inbound_questions_for_task(decoded.task_id) if is_lead else []
        )
        await control_coordinator.handle_task_stop(
            decoded,
            verified,
            agent=agent,
            team_custody_repo=team_custody_repo,
            team_id=team_id,
        )
        await _emit_question_closed_for_rows(open_inbound, reason="request_ended")
        return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)

    async def _handle_task_steer(
        decoded: DecodedTaskSteer,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        await control_coordinator.handle_task_steer(
            decoded,
            verified,
            agent=agent,
            team_custody_repo=team_custody_repo,
            team_id=team_id,
            blob_store=resolved_blob_store,
        )
        return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)

    async def _handle_access_decision(
        decoded: DecodedAccessDecision,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
        taken_over_from_agent_id: Optional[str] = None,
    ) -> ReplayStatus:
        await control_coordinator.handle_access_decision(
            decoded,
            verified,
            agent=agent,
            team_id=team_id,
            team_custody_repo=team_custody_repo,
            taken_over_from_agent_id=taken_over_from_agent_id,
        )
        return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)

    async def _handle_ledger_fact(
        decoded: DecodedLedgerFact,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
        taken_over_from_agent_id: Optional[str] = None,
    ) -> ReplayStatus:
        from custom_agents.task_terminalization_runtime import (
            silent_complete_root_for_decision_ahead,
        )

        status: ReplayStatus = await control_coordinator.handle_ledger_fact(
            agent,
            decoded=decoded,
            verified=verified,
            replay_admission=replay_admission,
            taken_over_from_agent_id=taken_over_from_agent_id,
            on_decision_ahead_root_closed=lambda root_tid: silent_complete_root_for_decision_ahead(
                agent,
                root_task_id=root_tid,
                now_iso=clock().isoformat(),
                logger=agent_logger,
            ),
        )
        return status

    async def _handle_wait_ended(
        decoded: DecodedWaitEnded,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
        taken_over_from_agent_id: Optional[str] = None,
    ) -> ReplayStatus:
        await control_coordinator.handle_wait_ended(
            decoded,
            verified,
            agent=agent,
            team_id=team_id,
            taken_over_from_agent_id=taken_over_from_agent_id,
        )
        return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)

    async def _admit_credential_form_result(
        decoded: DecodedProtocol1CredentialFormResult,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        status: ReplayStatus = await agent.deferred_inbox.admit_with_replay(
            decoded.envelope,
            replay_admission=replay_admission,
        )
        if status is ReplayStatus.NEW:
            on_admitted()
        return status

    async def _admit_tool_setup_result(
        decoded: DecodedProtocol1ToolSetupResult,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        status: ReplayStatus = await agent.deferred_inbox.admit_with_replay(
            decoded.envelope,
            replay_admission=replay_admission,
        )
        if status is ReplayStatus.NEW:
            on_admitted()
        return status

    resolved_blob_store = blob_store_for_host(host, team=team_id)
    if resolved_blob_store is None:
        resolved_blob_store = agent_blob_store(agent)

    outbox_holder: list[Protocol1DurableOutbox] = []

    def _lookup_live_agent(target_id: Optional[str]) -> Any:
        hosted_map = getattr(host, "agents", None)
        if isinstance(hosted_map, Mapping):
            if target_id and target_id in hosted_map:
                return getattr(hosted_map[target_id], "agent", None)
            for item in hosted_map.values():
                candidate = getattr(item, "agent", None)
                if getattr(candidate, "is_team_lead", False):
                    return candidate
            return None
        return agent

    async def _on_expired(entry: DurableOutboxEntry) -> None:
        await handle_agent_outbox_expired(
            entry,
            team_id=team_id,
            outbox_provider=lambda: outbox_holder[0] if outbox_holder else None,
            agent_lookup=_lookup_live_agent,
            logger=agent_logger,
        )

    shared_host_outbox: Optional[Protocol1DurableOutbox] = None
    owns_drainer = True
    ensure_work_outbox = getattr(host, "ensure_work_outbox", None)
    if callable(ensure_work_outbox):
        shared_host_outbox = ensure_work_outbox(storage_settings, on_expired=_on_expired)
        owns_drainer = False
        if shared_host_outbox is not None:
            outbox_holder.append(shared_host_outbox)

    worker_pool_type: Optional[str] = None
    pool_ready_fn: Optional[Callable[[], bool]] = None
    if not is_lead:
        raw_pool_type = str(getattr(agent, "named_agent_type", "") or "").strip()
        if raw_pool_type:
            worker_pool_type = raw_pool_type

            def _pool_ready() -> bool:
                if is_contract_draining(agent):
                    return False
                checker = _POOL_READY_CHECKER
                return bool(checker(agent)) if checker is not None else bool(inbox_ready())

            pool_ready_fn = _pool_ready

    async def _send_custody_decide_body(body: dict[str, Any], timeout: float) -> dict[str, Any]:
        host_ask_team = getattr(host, "ask_team", None)
        if callable(host_ask_team):
            return dict(
                await host_ask_team("custody.decide", body, sender_agent=agent_id, timeout=timeout)
            )
        inner_host = getattr(host, "host", None)
        inner_ask_team = getattr(inner_host, "ask_team", None)
        if callable(inner_ask_team):
            return dict(
                await inner_ask_team("custody.decide", body, sender_agent=agent_id, timeout=timeout)
            )
        from custom_agents.agent_requests import ask_team

        return await ask_team(agent, "custody.decide", body, timeout=timeout)

    async def _send_access_withdraw_body(
        body: dict[str, Any],
        authority: Optional[Mapping[str, Any]],
        timeout: float,
    ) -> dict[str, Any]:
        host_ask_team = getattr(host, "ask_team", None)
        if callable(host_ask_team):
            return dict(
                await host_ask_team(
                    "access.withdraw",
                    body,
                    sender_agent=agent_id,
                    authority=authority,
                    timeout=timeout,
                )
            )
        inner_host = getattr(host, "host", None)
        inner_ask_team = getattr(inner_host, "ask_team", None)
        if callable(inner_ask_team):
            return dict(
                await inner_ask_team(
                    "access.withdraw",
                    body,
                    sender_agent=agent_id,
                    authority=authority,
                    timeout=timeout,
                )
            )
        from custom_agents.agent_requests import ask_team

        return await ask_team(agent, "access.withdraw", body, authority=authority, timeout=timeout)

    async def _adopt_approved_takeover(
        takeover: Any,
        new_custody_token: int,
        already_ours: bool,
        send_recovered_claim: Any,
        *,
        allow_while_draining: bool = False,
    ) -> str:
        adopt_approved = _resolve_adopt_approved_takeover_handler()
        return await adopt_approved(
            agent,
            source_owner_agent_id=str(takeover.source_owner_agent_id or ""),
            task_id=str(takeover.task_id),
            from_holder_agent_id=str(takeover.from_holder_agent_id),
            custody_token=int(new_custody_token),
            already_ours=bool(already_ours),
            send_recovered_claim=send_recovered_claim,
            allow_while_draining=allow_while_draining,
        )

    # C19: Load configured allowed_topologies once at bridge build time and log clearly on failure.
    configured_allowed_topologies: tuple[str, ...] = ("hub_and_spoke",)
    config_path = getattr(agent, "instance_config_path", None)
    if config_path:
        try:
            cfg = GatewayInstanceConfig.load_for_process(config_path)
            raw_topos = getattr(getattr(cfg, "agent", None), "allowed_topologies", None)
            if raw_topos:
                configured_allowed_topologies = tuple(
                    dict.fromkeys(str(t).strip() for t in raw_topos if str(t).strip())
                ) or ("hub_and_spoke",)
        except Exception as exc:
            agent_logger.warning(
                "Could not load agent.allowed_topologies from instance config; falling back to ['hub_and_spoke'] (C19). "
                "event=protocol1_allowed_topologies_config_fallback agent_id=%s config_path=%s error=%s",
                agent_id,
                config_path,
                exc,
            )

    def _resolve_allowed_topologies() -> Sequence[str]:
        from custom_agents.agent_requests import process_host

        reader = getattr(host, "team_view_reader", None)
        if reader is None:
            reader = getattr(agent, "_team_view_reader", None)
        if reader is None:
            active_host = process_host()
            reader = getattr(active_host, "team_view_reader", None) if active_host is not None else None
        if reader is not None:
            snap = reader.snapshot()
            topo_entry = getattr(snap, "topologies", None)
            if topo_entry is not None and getattr(topo_entry, "allowed", None):
                return tuple(topo_entry.allowed)
        return configured_allowed_topologies

    def _resolve_team_view_reader() -> Any:
        from custom_agents.agent_requests import team_view

        return team_view()

    def _resolve_team_lead_id() -> Optional[str]:
        from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE

        known = getattr(getattr(agent, "known_agents", None), "agent_map", None)
        if isinstance(known, Mapping):
            for candidate_id, entry in sorted(known.items()):
                if getattr(entry, "is_team_lead", False) or getattr(entry, "named_agent_type", None) == TEAM_ARCHITECT_AGENT_TYPE:
                    cleaned = str(candidate_id).strip()
                    if cleaned:
                        return cleaned
        team_agents = getattr(host, "team_agents", None)
        if team_agents is not None and hasattr(team_agents, "live"):
            try:
                for item_id, item in sorted(team_agents.live().items()):
                    if getattr(item, "is_lead", False) or getattr(item, "agent_type", None) == TEAM_ARCHITECT_AGENT_TYPE:
                        cleaned = str(item_id).strip()
                        if cleaned:
                            return cleaned
            except Exception as exc:
                _LOGGER.warning(
                    "[%s] Failed to read live team agents while resolving team lead id. "
                    "event=protocol1_team_lead_id_lookup_failed source=team_agents error=%s",
                    agent_id,
                    exc,
                )
        return None

    bridge = create_agent_protocol1_work_bridge(
        team_id=team_id,
        agent_id=agent_id,
        outbox_repository=Protocol1DurableOutboxRepository(storage_settings),
        replay_ledger=replay_ledger,
        js=_js_provider,
        owner_scope=outbox_scope,
        identity_provider=_identity_provider,
        on_task_request=_admit_request,
        agent_role="lead" if is_lead else "worker",
        pool_agent_type=worker_pool_type,
        pool_ready=pool_ready_fn,
        custody_coordinator=custody_coordinator,
        control_coordinator=control_coordinator,
        team_custody_repo=team_custody_repo,
        emit_claim_on_admit=emit_claim_on_admit,
        on_task_answer=_admit_answer,
        validate_task_answer=_validate_task_answer,
        on_credential_form_result=_admit_credential_form_result if is_lead else None,
        on_tool_setup_result=_admit_tool_setup_result if is_lead else None,
        on_task_result=_admit_delegated_result,
        on_task_question=_handle_task_question,
        on_task_claimed=_handle_task_claimed,
        on_task_handback=_handle_task_handback,
        on_task_report=_handle_task_report,
        on_task_progress=_handle_task_progress,
        on_task_account=_handle_task_account,
        on_task_stop=_handle_task_stop,
        on_task_steer=_handle_task_steer,
        on_access_decision=_handle_access_decision,
        on_ledger_fact=_handle_ledger_fact,
        on_wait_ended=_handle_wait_ended,
        validate_question_closed=_validate_question_closed,
        handlers_apply_ledger_effects=True,
        on_terminal_result_task_closed=_on_terminal_result_task_closed,
        custody_decide_sender=_send_custody_decide_body,
        access_withdraw_sender=_send_access_withdraw_body,
        custody_row_lookup=_lookup_custody_row,
        adopt_approved_takeover=_adopt_approved_takeover,
        inbox_ready=inbox_ready,
        person_resolver=_person_resolver,
        gone_agent_ids=gone_agent_ids,
        run_on_js_loop=host_loop_runner(host),
        blob_store=resolved_blob_store,
        outgoing_attachment_loader=_load_outgoing_attachment,
        outbox=shared_host_outbox,
        on_expired=_on_expired,
        on_stopped=on_stopped,
        on_started=on_started,
        is_closing=is_closing,
        owns_outbox_drainer=owns_drainer,
        allowed_topologies=configured_allowed_topologies,
        allowed_topologies_provider=_resolve_allowed_topologies,
        runtime_state_store=getattr(agent.task_manager, "runtime_state_store", None),
        team_view_reader_provider=_resolve_team_view_reader,
        team_lead_id_provider=_resolve_team_lead_id,
        task_info_lookup=getattr(agent.task_manager, "get_task_info", None),
        clock=clock,
        logger=agent_logger,
    )
    bridge_holder.append(bridge)
    from custom_agents.protocol1_reconnect_barrier import attach_reconnect_barrier, get_reconnect_barrier

    shared_barrier = get_reconnect_barrier(agent, create=True)
    if shared_barrier is not None:
        shared_barrier.set_js_loop_runner(host_loop_runner(host))
        attach_reconnect_barrier(agent, shared_barrier)
        bridge._reconnect_barrier = shared_barrier
    if not outbox_holder:
        outbox_holder.append(bridge._outbox)
    return bridge


__all__ = [
    "AccessDecisionHandler",
    "AgentLoopRunner",
    "AgentProtocol1WorkBridge",
    "AgentTaskQuestionHandler",
    "ControlDeliveryHandler",
    "LedgerFactHandler",
    "WaitEndedHandler",
    "QuestionClosedHandler",
    "CredentialFormResultAdmissionHandler",
    "CustodyConfirmedHandler",
    "CustodyMovedHandler",
    "DEFAULT_GONE_DRAIN_QUIESCENCE_SECONDS",
    "DecodedProtocol1CredentialFormResult",
    "DecodedProtocol1TaskAnswer",
    "DecodedProtocol1TaskRequest",
    "DecodedProtocol1ToolSetupResult",
    "DelegatedTaskResultHandler",
    "PROTOCOL1_CREDENTIAL_FIELD_KINDS",
    "PROTOCOL1_CREDENTIAL_VALUE_SOURCES",
    "PROTOCOL1_CREDENTIAL_VISIBLE_KINDS",
    "PROTOCOL1_NOTIFY_REASON_CODES",
    "TaskAccountHandler",
    "TaskAnswerAdmissionHandler",
    "TaskClaimedHandler",
    "TaskHandbackHandler",
    "TaskProgressHandler",
    "TaskReportHandler",
    "TaskRequestAdmissionHandler",
    "TaskSteerHandler",
    "TaskStopHandler",
    "ToolSetupResultAdmissionHandler",
    "UnknownPersonRefError",
    "build_agent_protocol1_work_bridge",
    "build_credential_form_request_body",
    "build_person_notify_body",
    "build_task_question_body",
    "build_task_result_body",
    "build_tool_setup_request_body",
    "close_suppressed_protocol1_task_if_needed",
    "create_agent_protocol1_work_bridge",
    "decode_credential_form_result_envelope",
    "decode_task_answer_envelope",
    "decode_task_request_envelope",
    "decode_tool_setup_result_envelope",
    "default_reply_edge_for_team",
    "dispatch_agent_protocol1_outbound",
    "dispatch_gateway_protocol1_outbound",
    "dispatch_protocol1_outbound",
    "handle_agent_outbox_expired",
    "send_agent_outbound",
    "signup_request_to_credential_collection_request",
]

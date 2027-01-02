"""Gateway-side protocol 1 durable work bridge (task.request outbox + edge-queue task.result receiver).

This module translates between the gateway's application state (sessions, requests,
scheduled targets, and ``GatewayManagerClient``) and protocol 1 durable frames:

- **Outbound ``task.request``:** carries only the gateway-signed root-task authority
  token, ``work.delivery_ref`` (opaque ``dr_`` token), ``work.delivery_mode``,
  ``work.reply_to = {"target": "edge", "id": <edge>}``, ``work.conversation_id``,
  ``work.follows_task_id``, ``work.time_zone``, ``work.parallel_thread``, and
  ``work.private_chat`` (only when nobody else reads the chat). No chat
  fields (``session_key``, ``channel_name``, ``user_id``, ``chat_id``, ``thread_id``,
  ``original_message_id``) ever leave the gateway.
- **Lead-change resends (#164):** each dispatch calls ``Protocol1DurableOutbox.enqueue_and_publish``,
  which generates a fresh ``message_id`` and therefore a distinct contract ``idempotency_key``
  (``[/body/task_id, /message_id]``) addressed to ``work.agent.<manager_id>``, while retries of
  the same dispatch republish the exact saved bytes unchanged.
- **Inbound ``task.result`` on ``UA1_EDGE_WORK_<team>``:** verified by
  ``Protocol1DurableReceiver`` bound to ``edge~<team>~<edge>``. The gateway resolves
  ``body.delivery_ref`` strictly from its own ``gateway_requests``,
  ``gateway_scheduled_targets``, and ``gateway_sessions`` (``GatewayDeliveryProjection``).
  An unknown reference or person mismatch is logged and refused with ``delivery.refused``,
  never guessed or sent to a default session. Verified results feed directly into
  ``GatewayManagerClient.handle_response``, keeping ``response_channel``,
  ``ReplyLeftovers`` (setup-incident fix 1), late interactive replies, quiet hours,
  deferred deliveries, and scheduled deliveries unchanged.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import logging
import re
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Awaitable, Callable, Literal, Mapping, Optional, Sequence, get_args, get_origin

from nats.errors import (
    ConnectionClosedError as NatsConnectionClosedError,
    ConnectionDrainingError as NatsConnectionDrainingError,
    ConnectionReconnectingError as NatsConnectionReconnectingError,
    NoRespondersError as NatsNoRespondersError,
    NoServersError as NatsNoServersError,
    OutboundBufferLimitError as NatsOutboundBufferLimitError,
    StaleConnectionError as NatsStaleConnectionError,
    TimeoutError as NatsTimeoutError,
)
from nats.js.errors import (
    NoStreamResponseError as NatsNoStreamResponseError,
    ServiceUnavailableError as NatsServiceUnavailableError,
)

from assistant_gateway.application.archived_thread_redirect import (
    append_archived_chat_footer,
    is_web_chat_session,
)
from assistant_gateway.application.delivery_projection import (
    DeliveryPersonMismatch,
    GatewayDeliveryProjection,
    ResolvedProtocol1Delivery,
    UnknownDeliveryRefError,
)
from assistant_gateway.application.manager_client import GatewayManagerClient
from assistant_gateway.application.ports import GatewayMessageServerReconnecting
from assistant_gateway.application.team_commands import TeamServicesNoAnswer
from ua_kernel.team_services_errors import TeamServicesUnavailable
from ua_kernel.gateway_domain.protocol1_ports import (
    AccessDecisionPersonRefMissing,
    AdminNotifyNoTarget,
    GatewayAccessResolvedDispatch,
    GatewayCredentialFormResultDispatch,
    GatewayDeliveryReceiptDispatch,
    GatewayDirectPublishResult,
    GatewayTaskAnswerDispatch,
    GatewayTaskRequestDispatch,
    GatewayToolSetupResultDispatch,
    TargetWorkerEndedError,
    deterministic_access_decision_id,
)
from ua_kernel.gateway_domain.request_state import RequestRecord
from assistant_gateway.application.request_service import GatewayRequestService, request_task_ended
from assistant_gateway.message_host import GatewayHostUnavailable
from ua_kernel.gateway_domain.repositories import ToolSetupRepository
from assistant_gateway.team_view_tasks import GatewayTeamViewTasks, VerifiedTeamViewTask
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.credentials_v1 import (
    CREDENTIAL_DELETION_FLOWS,
    CredentialFormFieldSpec,
    CredentialTemplateReference,
    CredentialTemplateVariant,
    SecureCredentialCollectionRequest,
    SecureCredentialCollectionResult,
    SecureCredentialFieldSpec,
    TOOL_SETUP_ACCOUNT_LINK,
    TOOL_SETUP_EXTERNAL_STEP,
    TOOL_SETUP_OWNER_PERSON,
    TOOL_SETUP_OWNER_TEAM,
    TOOL_SETUP_SIGN_IN,
    TOOL_SETUP_TEAM_SIGN_IN_APP,
    ToolSetupRequestV1,
    ToolSetupResultV1,
)
from custom_messages.contracts.delivery_v1 import UserNotification, UserNotificationAttachment
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.conversation_reference_v1 import (
    ConversationReferenceV1,
    encode_referenced_conversations,
)
from custom_messages.contracts.knowledge_view_v1 import (
    KnowledgeView,
    encode_knowledge_view,
)
from custom_messages.contracts.replied_message_v1 import (
    RepliedMessage,
    encode_replied_message,
)
from custom_messages.contracts.routing_v1 import (
    DELIVERY_MODE_INTERACTIVE,
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import (
    Task,
    TaskAnswer,
    TaskQuery,
    TaskQueryChoiceOption,
)
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    RecoverablePauseTrigger,
    RequesterType,
    TaskQueryDecision,
    TaskQueryReason,
)
from pydantic import MISSING

from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import (
    Receiver,
    VerifiedFrame,
    body_model,
    idempotency_key,
    wire_dump,
    wire_optional,
)
from custom_messages.wire.models import (
    AccessResolvedBody,
    AccessReviewBody,
    AnswerFile,
    CredentialFieldKind,
    CredentialFormRequestBody,
    CredentialVisibleKind,
    DeliveryReceiptBody,
    PersonNotifyBody,
    PersonNotifyBodyReasonCode,
    RecipientAdministrators,
    RecipientPerson,
    TaskQuestionBody,
    TaskResultBody,
    TaskResultBodyOutcomeCompleted,
    TaskResultBodyOutcomePartial,
    ToolSetupRequestBody,
)
from custom_messages.wire.queues import edge_consumer
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.values import parse_timestamp
from custom_transport.protocol1.authority_tokens import access_request_token, root_task_token
from custom_transport.protocol1.blobs import (
    BlobCorrupted,
    BlobDeleted,
    BlobNotFound,
    BlobOwner,
    BlobTooLarge,
    BlobWriteTimedOut,
    sha256_unpadded,
)
from custom_transport.protocol1.dead_letters import DeadLetterSetter
from protocol1_durable.durable_outbox import (
    ExpiredCallback,
    OUTBOX_BACKOFF_SECONDS,
    Protocol1DurableOutbox,
    PublishAttemptResult,
    jetstream_for_host,
    sign_durable_frame,
)
from storage.protocol1_durable_types import IdempotentOutboxEntry
from protocol1_durable.durable_receiver import DurableConsumerSpec, Protocol1DurableReceiver
from storage.protocol1_durable_types import DeliveryRefusalReason, DeliveryRefused, DurableDelivery
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.knowledge_blobs import BlobStore
from custom_transport.protocol1.live import ServiceUnavailable, utc_now
from custom_transport.protocol1.contract_files import transport as contract_transport
from custom_transport.protocol1.work_blobs import (
    MAX_OUTGOING_BLOB_BYTES,
    canonical_sha256_b64url,
    decode_long_text_blob,
    decode_template_variant_blob,
    encode_long_text_blob,
    encode_protocol1_attachment,
    encode_root_request_text,
    fetch_verified_blob,
    needs_answer_text_blob,
    needs_root_request_blob,
    normalize_blob_name,
    validate_protocol1_media_type,
)
from storage.protocol1_durable_repository import DurableOutboxEntry, Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus

_LOGGER = logging.getLogger(__name__)

# Valid protocol 1 work_context.delivery_mode enum values (common.schema.json).
PROTOCOL1_DELIVERY_MODES = frozenset(
    {
        "interactive",
        "cron",
        "deferred",
        "heartbeat",
        "memory_review",
        "internal_improvement",
        "knowledge_curation",
    }
)
# Valid protocol 1 work_context.origin values a gateway may emit (C29).
PROTOCOL1_GATEWAY_ORIGINS = frozenset(
    {
        "person_request",
        "schedule_run",
        "system_work",
    }
)
PROTOCOL1_ANSWER_DECISIONS = frozenset(decision.value for decision in TaskQueryDecision)
PROTOCOL1_DELIVERY_RECEIPT_VIA: frozenset[str] = frozenset(
    str(via) for via in get_args(DeliveryReceiptBody.model_fields["via"].annotation)
)
PROTOCOL1_ACCESS_RESOLVED_CHOICES: frozenset[str] = frozenset(
    str(choice) for choice in get_args(AccessResolvedBody.model_fields["choice"].annotation)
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
_BROKER_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{16,128}$")
_DELIVERY_REF_RE = re.compile(r"^dr_[A-Za-z0-9_-]{16,124}$")
_STEP_ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
_REASON_CODE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$")
def _annotated_metadata(annotation: Any) -> tuple[Any, ...]:
    """Flatten ``Annotated`` and ``FieldInfo`` metadata from a generated Pydantic field annotation."""

    collected: list[Any] = []
    stack = [annotation]
    while stack:
        current = stack.pop()
        origin = get_origin(current)
        if origin is Annotated:
            args = get_args(current)
            stack.append(args[0])
            for meta in args[1:]:
                collected.append(meta)
                nested = getattr(meta, "metadata", None)
                if nested:
                    collected.extend(nested)
        elif origin is not None:
            stack.extend(get_args(current))
    return tuple(collected)


def _access_resolved_bounds() -> tuple[int, int, int, int]:
    """Derive ``(note_max, kept_items_max, keep_hours_min, keep_hours_max)`` from ``AccessResolvedBody``."""

    note_max = next(
        int(meta.max_length)
        for meta in _annotated_metadata(AccessResolvedBody.model_fields["note"].annotation)
        if getattr(meta, "max_length", None) is not None
    )
    kept_max = next(
        int(meta.max_length)
        for meta in _annotated_metadata(AccessResolvedBody.model_fields["kept_item_ids"].annotation)
        if getattr(meta, "max_length", None) is not None
    )
    hours_meta = _annotated_metadata(AccessResolvedBody.model_fields["keep_hours"].annotation)
    hours_min = next(int(meta.ge) for meta in hours_meta if getattr(meta, "ge", None) is not None)
    hours_max = next(int(meta.le) for meta in hours_meta if getattr(meta, "le", None) is not None)
    return note_max, kept_max, hours_min, hours_max


_NOTE_TEXT_MAX, _ACCESS_RESOLVED_KEPT_ITEMS_MAX, _ACCESS_RESOLVED_KEEP_HOURS_MIN, _ACCESS_RESOLVED_KEEP_HOURS_MAX = (
    _access_resolved_bounds()
)
_CREDENTIAL_VALUE_MAX = 1000
_DELEGATED_SETUP_CORR_PREFIX = "p1_setup:"

_BLOB_UPLOAD_RECONNECT_ERRORS: tuple[type[BaseException], ...] = (
    NatsConnectionClosedError,
    NatsConnectionDrainingError,
    NatsConnectionReconnectingError,
    NatsNoRespondersError,
    NatsNoServersError,
    NatsOutboundBufferLimitError,
    NatsStaleConnectionError,
    NatsTimeoutError,
    NatsNoStreamResponseError,
    NatsServiceUnavailableError,
    TimeoutError,
    ConnectionError,
    BlobWriteTimedOut,
    ServiceUnavailable,
    GatewayHostUnavailable,
    TeamServicesNoAnswer,
)


def _is_blob_upload_reconnect_error(exc: BaseException) -> bool:
    """Whether a pre-enqueue ``UA1_BLOBS`` upload failure indicates a disconnected/reconnecting/timed-out server."""

    if isinstance(exc, _BLOB_UPLOAD_RECONNECT_ERRORS):
        return True
    if isinstance(exc, TeamServicesUnavailable):
        # Reply signature/schema refusals (FrameRefused) are integrity failures, not reconnects.
        return not isinstance(exc.__cause__, FrameRefused)
    return False


def default_origin_for_delivery_mode(delivery_mode: str) -> str:
    """Choose the protocol 1 ``work.origin`` matching ``delivery_mode`` when not explicitly set (C29)."""

    normalized = str(delivery_mode or DELIVERY_MODE_INTERACTIVE).strip().lower()
    if normalized == DELIVERY_MODE_INTERACTIVE:
        return "person_request"
    if normalized == "cron":
        return "schedule_run"
    return "system_work"


def _validate_task_request_inputs(
    *,
    delivery_ref: str,
    reply_edge: str,
    delivery_mode: str,
    origin: Optional[str],
) -> tuple[str, str]:
    if not delivery_ref or not delivery_ref.strip():
        raise ValueError("task.request requires a non-empty opaque delivery_ref")
    if not reply_edge or not reply_edge.strip():
        raise ValueError("task.request requires a non-empty reply_edge id")
    normalized_mode = str(delivery_mode or DELIVERY_MODE_INTERACTIVE).strip().lower()
    if normalized_mode not in PROTOCOL1_DELIVERY_MODES:
        raise ValueError(f"Unsupported protocol 1 delivery_mode {delivery_mode!r}")
    resolved_origin = (
        str(origin).strip().lower()
        if origin is not None and str(origin).strip()
        else default_origin_for_delivery_mode(normalized_mode)
    )
    if resolved_origin not in PROTOCOL1_GATEWAY_ORIGINS:
        raise ValueError(f"Unsupported gateway protocol 1 work.origin {origin!r}")
    return normalized_mode, resolved_origin


def build_task_request_body(
    *,
    task_id: str,
    instructions: str,
    delivery_ref: str,
    reply_edge: str,
    target_agent_id: Optional[str] = None,
    delivery_mode: str = DELIVERY_MODE_INTERACTIVE,
    origin: Optional[str] = None,
    conversation_id: Optional[str] = None,
    follows_task_id: Optional[str] = None,
    time_zone: Optional[str] = None,
    parallel_thread: bool = False,
    private_chat: bool = False,
    topology: str = "hub_and_spoke",
    replied_message: Optional[RepliedMessage] = None,
    knowledge_view: Optional[KnowledgeView] = None,
    referenced_conversations: Sequence[ConversationReferenceV1 | Mapping[str, Any]] = (),
    attachments: Sequence[Mapping[str, Any]] = (),
    root_request_blob: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build a protocol 1 ``task.request`` body from the gateway (no chat fields, C29)."""

    normalized_mode, resolved_origin = _validate_task_request_inputs(
        delivery_ref=delivery_ref,
        reply_edge=reply_edge,
        delivery_mode=delivery_mode,
        origin=origin,
    )
    encoded_view = encode_knowledge_view(knowledge_view)
    if encoded_view is not None and resolved_origin != "person_request":
        raise ValueError("knowledge_view on task.request is allowed only when work.origin is person_request")
    encoded_refs = encode_referenced_conversations(referenced_conversations)
    if encoded_refs and resolved_origin != "person_request":
        raise ValueError(
            "referenced_conversations on task.request is allowed only when work.origin is person_request"
        )
    work: dict[str, Any] = {
        "origin": resolved_origin,
        "reply_to": {"target": "edge", "id": reply_edge},
        "root_task_id": task_id,
        "delivery_ref": delivery_ref,
        "delivery_mode": normalized_mode,
        "topology": topology,
    }
    if conversation_id:
        work["conversation_id"] = conversation_id
    if follows_task_id:
        work["follows_task_id"] = follows_task_id
    if time_zone:
        work["time_zone"] = time_zone
    if parallel_thread:
        work["parallel_thread"] = True
    if private_chat and resolved_origin == "person_request":
        work["private_chat"] = True
    if root_request_blob is not None:
        work["root_request"] = dict(root_request_blob)

    body: dict[str, Any] = {
        "task_id": task_id,
        "work": work,
        "instructions": instructions,
    }
    if target_agent_id:
        body["target"] = {"kind": "agent", "id": target_agent_id}
    encoded_replied = encode_replied_message(replied_message)
    if encoded_replied is not None:
        body["replied_message"] = encoded_replied
    if encoded_view is not None:
        body["knowledge_view"] = encoded_view
    if encoded_refs:
        body["referenced_conversations"] = encoded_refs
    if attachments:
        body["attachments"] = [dict(item) for item in attachments]
    return body


def _extract_answer_text(answer: Mapping[str, Any]) -> str:
    form = str(answer.get("form") or "")
    if form == "text":
        return str(answer.get("text") or "")
    note = str(answer.get("note") or "").strip()
    if note:
        return note
    return ""


def _render_failure_message(failure: Mapping[str, Any]) -> str:
    message = str(failure.get("message") or "").strip()
    if message:
        return message
    category = str(failure.get("category") or "error")
    if category == "provider_limited":
        return "The model provider is temporarily rate-limited or unavailable. Please try again shortly."
    if category == "deadline_reached":
        return "The request reached its deadline before finishing."
    if category == "budget_exhausted":
        return "The request stopped because it reached its execution budget."
    if category == "not_allowed":
        return "This request could not be completed because the required access was not allowed."
    if category == "worker_lost":
        return "The worker handling this task stopped before completing it."
    return "The task failed before producing an answer."


def _apply_answer_note(answer: Any, text: str) -> str:
    """Prepend ``answer.note`` when a forwarded ``task.result`` carries both a short lead note and answer body (A2)."""

    if not isinstance(answer, Mapping):
        return text
    note = str(answer.get("note") or "").strip()
    if not note:
        return text
    cleaned_text = text.strip()
    if not cleaned_text or cleaned_text == note:
        return note
    return f"{note}\n\n{cleaned_text}"


def _render_completed(
    outcome: Mapping[str, Any],
    summary: str,
    answer_text_override: Optional[str] = None,
) -> tuple[str, ProgressState, Optional[str]]:
    answer = outcome.get("answer")
    text = (
        answer_text_override
        if answer_text_override is not None
        else (_extract_answer_text(answer) if isinstance(answer, Mapping) else "")
    )
    rendered = _apply_answer_note(answer, text)
    return rendered or summary, ProgressState.COMPLETED, None


def _render_partial(
    outcome: Mapping[str, Any],
    summary: str,
    answer_text_override: Optional[str] = None,
) -> tuple[str, ProgressState, Optional[str]]:
    answer = outcome.get("answer")
    text = (
        answer_text_override
        if answer_text_override is not None
        else (_extract_answer_text(answer) if isinstance(answer, Mapping) else "")
    )
    rendered = _apply_answer_note(answer, text)
    missing = str(outcome.get("missing") or "").strip()
    if rendered and missing:
        return f"{rendered}\n\n(Incomplete: {missing})", ProgressState.PARTIAL, None
    return rendered or missing or summary, ProgressState.PARTIAL, None


def _render_failed(
    outcome: Mapping[str, Any],
    summary: str,
    answer_text_override: Optional[str] = None,
) -> tuple[str, ProgressState, Optional[str]]:
    del answer_text_override
    failure = outcome.get("failure")
    err = _render_failure_message(failure) if isinstance(failure, Mapping) else (summary or "Task failed.")
    return err, ProgressState.FAILED, err


def _render_cancelled(
    outcome: Mapping[str, Any],
    summary: str,
    answer_text_override: Optional[str] = None,
) -> tuple[str, ProgressState, Optional[str]]:
    del answer_text_override
    reason = str(outcome.get("reason") or "stopped")
    return summary or f"Task was cancelled ({reason}).", ProgressState.CANCELLED, None


def _render_paused(
    outcome: Mapping[str, Any],
    summary: str,
    answer_text_override: Optional[str] = None,
) -> tuple[str, ProgressState, Optional[str]]:
    del answer_text_override
    detail = str(outcome.get("detail") or "").strip()
    trigger = str(outcome.get("trigger") or "paused")
    return detail or summary or f"Task paused ({trigger}).", ProgressState.PAUSED, None


def _render_yielded(
    outcome: Mapping[str, Any],
    summary: str,
    answer_text_override: Optional[str] = None,
) -> tuple[str, ProgressState, Optional[str]]:
    del answer_text_override
    reason = str(outcome.get("reason") or "").strip()
    return reason or summary or "Task yielded.", ProgressState.PAUSED, None


def _render_rejected(
    outcome: Mapping[str, Any],
    summary: str,
    answer_text_override: Optional[str] = None,
) -> tuple[str, ProgressState, Optional[str]]:
    del answer_text_override
    detail = str(outcome.get("detail") or "").strip()
    reason = str(outcome.get("reason") or "not_allowed")
    err = detail or summary or f"Task was rejected ({reason})."
    return err, ProgressState.FAILED, err


_OUTCOME_RENDERERS: Mapping[
    str, Callable[[Mapping[str, Any], str, Optional[str]], tuple[str, ProgressState, Optional[str]]]
] = {
    "completed": _render_completed,
    "partial": _render_partial,
    "failed": _render_failed,
    "cancelled": _render_cancelled,
    "paused": _render_paused,
    "yielded": _render_yielded,
    "rejected": _render_rejected,
}


def render_task_result_outcome(
    body: Mapping[str, Any],
    *,
    answer_text_override: Optional[str] = None,
) -> tuple[str, ProgressState, Optional[str]]:
    """Map protocol 1 ``task.result.outcome`` to ``(rendered_text, progress_state, error)``."""

    outcome = body.get("outcome")
    if not isinstance(outcome, Mapping):
        return "", ProgressState.FAILED, "Task result had no outcome."
    state = str(outcome.get("state") or "")
    summary = str(body.get("summary") or "").strip()
    renderer = _OUTCOME_RENDERERS.get(state)
    if renderer is None:
        return summary, ProgressState.FAILED, f"Unknown task outcome state {state!r}."
    return renderer(outcome, summary, answer_text_override)


# Request kinds originating from timers/schedules/background triggers (parity row 12 / C26).
_TIMER_REQUEST_KINDS = frozenset(
    {
        "cron",
        "heartbeat",
        "automation",
        "deferred",
        "memory_review",
        "internal_improvement",
        "knowledge_curation",
        "autonomous",
    }
)
_MAX_UNRECORDED_DELIVERIES = 1024


def _resolve_envelope_origin(resolved: ResolvedProtocol1Delivery) -> tuple[RequesterType, str]:
    """Derive ``(requester_type, delivery_mode)`` strictly from gateway records (C26)."""

    if resolved.request_record is not None:
        kind = str(resolved.request_record.request_kind or "").strip().lower()
        if kind in _TIMER_REQUEST_KINDS:
            return RequesterType.TIMER_REQUESTER, kind
        return RequesterType.USER_REQUESTER, DELIVERY_MODE_INTERACTIVE
    if resolved.scheduled_job_id:
        return RequesterType.TIMER_REQUESTER, "cron"
    return RequesterType.AGENT_REQUESTER, "autonomous"


def _sender_id_from_frame(verified: VerifiedFrame) -> str:
    issuer_agent = verified.frame.issuer.agent
    return issuer_agent if isinstance(issuer_agent, str) and issuer_agent else verified.frame.issuer.runtime


def _gateway_context_for_resolved(
    resolved: ResolvedProtocol1Delivery,
    *,
    delivery_mode: str,
) -> GatewayContext:
    return GatewayContext(
        delivery_ref=resolved.delivery_ref or None,
        canonical_user_id=resolved.owner_canonical_user_id,
        delivery_mode=delivery_mode,
        scheduled_job_id=resolved.scheduled_job_id,
        original_message_id=resolved.original_message_id,
    )


def decode_task_result_envelope(
    verified: VerifiedFrame,
    *,
    resolved: ResolvedProtocol1Delivery,
    answer_text_override: Optional[str] = None,
    attachments: Sequence[UserNotificationAttachment] = (),
) -> MessageEnvelope:
    """Translate a verified protocol 1 ``task.result`` frame into a gateway-internal ``MessageEnvelope``.

    Every chat field on the returned ``GatewayContext`` comes strictly from ``resolved.session``
    and ``resolved.request_record`` on the gateway side, never from the wire frame.
    ``requester_type`` and ``delivery_mode`` also come strictly from gateway records (C26).
    """

    body = verified.require_body(TaskResultBody)
    task_id = body.task_id
    rendered_text, progress_state, error_text = render_task_result_outcome(
        wire_dump(body),
        answer_text_override=answer_text_override,
    )
    if resolved.redirected_from_session_key and is_web_chat_session(resolved.session):
        rendered_text = append_archived_chat_footer(
            rendered_text,
            archived_session_key=resolved.redirected_from_session_key,
            archived_title=resolved.redirected_from_title,
        )

    issued_at_iso = str(verified.frame.issued_at or format_timestamp(utc_now()))
    staged_attachments = list(attachments)
    task = Task(
        task_id=task_id,
        task_type=MessageMetaType.RESPONSE,
        problem_statement="",
        task_state=[(progress_state, issued_at_iso)],
        answer=(
            TaskAnswer(answer=rendered_text, attachments=staged_attachments)
            if (rendered_text or staged_attachments)
            else None
        ),
        errors=[error_text] if error_text else None,
    )
    requester_type, delivery_mode = _resolve_envelope_origin(resolved)
    gateway_context = _gateway_context_for_resolved(resolved, delivery_mode=delivery_mode)
    sender_id = _sender_id_from_frame(verified)
    return MessageEnvelope(
        msg_content=task,
        msg_header=MessageHeader(
            message_id=verified.frame.message_id,
            idempotency_key=verified.frame.idempotency_key,
            from_agent_id=sender_id,
            to_routing_path=resolved.session_key,
            agent_signature="",
        ),
        msg_meta=MessageMeta(
            from_agent_name=sender_id,
            msg_correlation_id=resolved.correlation_id,
            conversation_id=resolved.conversation_id,
            requester_type=requester_type,
            is_response_requested=False,
            gateway_context=gateway_context,
        ),
    )


def _decode_question_choices(raw_choices: Any) -> list[TaskQueryChoiceOption]:
    if not isinstance(raw_choices, Sequence) or isinstance(raw_choices, (str, bytes)):
        return []
    choices: list[TaskQueryChoiceOption] = []
    for item in raw_choices:
        if not isinstance(item, Mapping):
            continue
        choice_id = str(item.get("choice_id") or "").strip()
        label = str(item.get("label") or "").strip()
        if not choice_id or not label:
            continue
        description = str(item["description"]) if item.get("description") else None
        choices.append(
            TaskQueryChoiceOption(
                option_id=choice_id,
                label=label,
                description=description,
                recommended=bool(item.get("recommended", False)),
            )
        )
    return choices


def _decode_question_purpose(
    purpose: Mapping[str, Any],
) -> tuple[
    TaskQueryReason,
    list[TaskQueryDecision],
    Optional[RecoverablePauseTrigger],
    Optional[Literal["single", "multiple"]],
    list[TaskQueryChoiceOption],
    bool,
]:
    purpose_type = str(purpose.get("type") or "input")
    if purpose_type == "runtime_pause":
        raw_trigger = str(purpose.get("trigger") or "")
        trigger = RecoverablePauseTrigger(raw_trigger) if raw_trigger else None
        decisions = [TaskQueryDecision(str(item)) for item in (purpose.get("allowed_decisions") or ())]
        return TaskQueryReason.RECOVERABLE_RUNTIME_PAUSE, decisions, trigger, None, [], True
    if purpose_type == "recovery_checkpoint":
        return (
            TaskQueryReason.RECOVERY_CHECKPOINT,
            [],
            None,
            None,
            _decode_question_choices(purpose.get("choices")),
            True,
        )
    if purpose_type == "input":
        raw_mode = purpose.get("choice_mode")
        choice_mode: Optional[Literal["single", "multiple"]] = (
            "single" if raw_mode == "single" else ("multiple" if raw_mode == "multiple" else None)
        )
        return (
            TaskQueryReason.CLARIFICATION,
            [],
            None,
            choice_mode,
            _decode_question_choices(purpose.get("choices")),
            bool(purpose.get("allow_free_text", True)),
        )
    return TaskQueryReason.CLARIFICATION, [], None, None, [], True


def decode_task_question_envelope(
    verified: VerifiedFrame,
    *,
    resolved: ResolvedProtocol1Delivery,
) -> MessageEnvelope:
    """Translate a verified protocol 1 ``task.question`` frame into a gateway-internal ``MessageEnvelope``."""

    body = verified.require_body(TaskQuestionBody)
    query_reason, allowed_decisions, pause_trigger, choice_mode, choices, allow_free_text = (
        _decode_question_purpose(wire_dump(body.purpose))
    )
    question_text = body.text
    if resolved.redirected_from_session_key and is_web_chat_session(resolved.session):
        question_text = append_archived_chat_footer(
            question_text,
            archived_session_key=resolved.redirected_from_session_key,
            archived_title=resolved.redirected_from_title,
        )
    query = TaskQuery(
        task_query_id=body.question_id,
        query_type=MessageMetaType.REQUEST,
        message=question_text,
        parent_task_id=body.task_id,
        query_reason=query_reason,
        allowed_decisions=allowed_decisions,
        recoverable_pause_trigger=pause_trigger,
        choice_mode=choice_mode,
        choices=choices,
        allow_free_text=allow_free_text,
    )
    requester_type, delivery_mode = _resolve_envelope_origin(resolved)
    gateway_context = _gateway_context_for_resolved(resolved, delivery_mode=delivery_mode)
    sender_id = _sender_id_from_frame(verified)
    asking_agent_role = (
        str(verified.session.agent_role)
        if verified.session is not None and getattr(verified.session, "agent_role", None)
        else None
    )
    return MessageEnvelope(
        msg_content=query,
        msg_header=MessageHeader(
            message_id=verified.frame.message_id,
            idempotency_key=verified.frame.idempotency_key,
            from_agent_id=sender_id,
            to_routing_path=resolved.session_key,
            agent_signature="",
            asking_agent_role=asking_agent_role,
        ),
        msg_meta=MessageMeta(
            from_agent_name=sender_id,
            msg_correlation_id=resolved.correlation_id,
            conversation_id=resolved.conversation_id,
            requester_type=requester_type,
            is_response_requested=True,
            gateway_context=gateway_context,
        ),
    )


def _decode_notify_reason(raw_reason: Any) -> Optional[str]:
    if not isinstance(raw_reason, Mapping):
        return None
    if raw_reason.get("source") == "code":
        code = str(raw_reason.get("code") or "").strip()
        return code or None
    note = str(raw_reason.get("note") or "").strip()
    return note or None


def decode_person_notify_envelope(
    verified: VerifiedFrame,
    *,
    resolved: ResolvedProtocol1Delivery,
    attachments: Sequence[UserNotificationAttachment] = (),
) -> MessageEnvelope:
    """Translate a verified protocol 1 ``person.notify`` frame into a gateway-internal ``MessageEnvelope``."""

    body = verified.require_body(PersonNotifyBody)
    sender_id = _sender_id_from_frame(verified)
    urgency: Literal["normal", "urgent"] = "urgent" if body.urgency == "urgent" else "normal"
    task_id = body.task_id if body.task_id is not MISSING and body.task_id else None
    notice_text = body.text
    if resolved.redirected_from_session_key and is_web_chat_session(resolved.session):
        notice_text = append_archived_chat_footer(
            notice_text,
            archived_session_key=resolved.redirected_from_session_key,
            archived_title=resolved.redirected_from_title,
        )
    notification = UserNotification(
        notification_id=body.notice_id,
        text=notice_text,
        urgency=urgency,
        attachments=list(attachments),
        reason=_decode_notify_reason(wire_dump(body.reason)),
        source_task_id=task_id,
        source_agent_id=sender_id,
        source_agent_name=sender_id,
    )
    targets_other_session = (
        resolved.request_record is not None
        and bool(resolved.request_record.session_key)
        and resolved.session_key != resolved.request_record.session_key
    )
    effective_resolved = (
        ResolvedProtocol1Delivery(
            session_key=resolved.session_key,
            session=resolved.session,
            delivery_ref=resolved.delivery_ref,
            conversation_id=resolved.session.conversation_id,
            correlation_id=None,
            scheduled_job_id=None,
            original_message_id=None,
            owner_canonical_user_id=resolved.owner_canonical_user_id,
            request_record=None,
            redirected_from_session_key=resolved.redirected_from_session_key,
            redirected_from_title=resolved.redirected_from_title,
        )
        if targets_other_session
        else resolved
    )
    requester_type, delivery_mode = (
        _resolve_envelope_origin(effective_resolved)
        if effective_resolved.request_record is not None or effective_resolved.scheduled_job_id
        else (RequesterType.AGENT_REQUESTER, "agent_notification")
    )
    gateway_context = _gateway_context_for_resolved(effective_resolved, delivery_mode=delivery_mode)
    return MessageEnvelope(
        msg_content=notification,
        msg_header=MessageHeader(
            message_id=verified.frame.message_id,
            idempotency_key=verified.frame.idempotency_key,
            from_agent_id=sender_id,
            to_routing_path=effective_resolved.session_key,
            agent_signature="",
        ),
        msg_meta=MessageMeta(
            from_agent_name=sender_id,
            # Notifications are unsolicited; reusing the active request's correlation_id
            # would prematurely satisfy an in-flight synchronous send_user_message wait.
            msg_correlation_id=body.notice_id,
            conversation_id=effective_resolved.conversation_id,
            requester_type=requester_type,
            is_response_requested=False,
            gateway_context=gateway_context,
        ),
    )


def _validated_answer_decision(decision: Optional[str]) -> Optional[str]:
    if decision is None or not str(decision).strip():
        return None
    normalized = str(decision).strip().lower()
    if normalized not in PROTOCOL1_ANSWER_DECISIONS:
        raise ValueError(f"Unsupported task.answer decision {decision!r}")
    return normalized


def build_task_answer_body(
    *,
    question_id: str,
    task_id: str,
    text: Optional[str] = None,
    text_file: Optional[Mapping[str, Any]] = None,
    attachments: Sequence[Mapping[str, Any]] = (),
    selected_choice_ids: Sequence[str] = (),
    decision: Optional[str] = None,
    replied_message: Optional[RepliedMessage] = None,
    knowledge_view: Optional[KnowledgeView] = None,
    referenced_conversations: Sequence[ConversationReferenceV1 | Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Build a protocol 1 ``task.answer`` body from a person's answer (no chat fields)."""

    clean_q = str(question_id or "").strip()
    clean_t = str(task_id or "").strip()
    if not clean_q or not clean_t:
        raise ValueError("task.answer requires non-empty question_id and task_id")
    body: dict[str, Any] = {"question_id": clean_q, "task_id": clean_t}
    if text:
        body["text"] = text
    if text_file is not None:
        body["text_file"] = dict(text_file)
    if attachments:
        body["attachments"] = [dict(item) for item in attachments]
    deduped = list(dict.fromkeys(str(item).strip() for item in selected_choice_ids if str(item).strip()))
    if deduped:
        body["selected_choice_ids"] = deduped
    valid_decision = _validated_answer_decision(decision)
    if valid_decision is not None:
        body["decision"] = valid_decision
    if not any(key in body for key in ("text", "text_file", "selected_choice_ids", "decision", "attachments")):
        raise ValueError("task.answer requires text, text_file, selected_choice_ids, decision, or attachments")
    encoded_replied = encode_replied_message(replied_message)
    if encoded_replied is not None:
        body["replied_message"] = encoded_replied
    encoded_view = encode_knowledge_view(knowledge_view)
    if encoded_view is not None:
        body["knowledge_view"] = encoded_view
    encoded_refs = encode_referenced_conversations(referenced_conversations)
    if encoded_refs:
        body["referenced_conversations"] = encoded_refs
    return body


def _optional_nonempty_str(mapping: Mapping[str, Any], key: str) -> Optional[str]:
    raw = mapping.get(key)
    if not isinstance(raw, str):
        return None
    stripped = raw.strip()
    return stripped or None


_MANUAL_SIGNUP_RESULT_FLOWS = frozenset(
    {"manual_signup", "signup_manual_fallback", "manual_signup_fallback", "approved_signup"}
)


def _wire_flow_for_credential_result(result: SecureCredentialCollectionResult) -> str:
    raw_flow = str((result.metadata or {}).get("flow") or "").strip().lower()
    if raw_flow:
        if raw_flow in CREDENTIAL_DELETION_FLOWS or raw_flow == "delete":
            return "delete"
        if raw_flow in _MANUAL_SIGNUP_RESULT_FLOWS:
            return "manual_signup"
        if raw_flow in {"credential_collection", "collect", "signup"}:
            return "collect"
        _LOGGER.warning(
            "Normalized unrecognized credential.form.result flow using status fallback. "
            "event=gateway_protocol1_credential_result_flow_normalized raw_flow=%s status=%s",
            raw_flow,
            result.status,
        )
    if result.status == "credential_deleted":
        return "delete"
    if result.status in {"manual_signup_required", "manual_signup_collected", "signup_completed", "signup_failed"}:
        return "manual_signup"
    return "collect"


def _format_optional_timestamp(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return format_timestamp(dt.astimezone(timezone.utc))
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return format_timestamp(parsed.astimezone(timezone.utc))
    raise ValueError(f"Unsupported timestamp value {value!r}")


def _encode_result_credential_field(name: str, spec: Mapping[str, Any]) -> dict[str, Any]:
    clean_name = name.strip()
    if not clean_name or len(clean_name) > 120:
        raise ValueError(f"Invalid credential.form.result field name {name!r}")
    raw_visibility = str(spec.get("visibility") or "").strip()
    raw_kind = str(spec.get("kind") or "").strip()
    explicitly_visible = raw_visibility == "metadata_visible" and not bool(spec.get("secret"))
    if raw_kind in PROTOCOL1_CREDENTIAL_FIELD_KINDS:
        is_secret = not explicitly_visible or raw_kind not in PROTOCOL1_CREDENTIAL_VISIBLE_KINDS
        kind = raw_kind
    else:
        is_secret = not explicitly_visible
        kind = "secret" if is_secret else "custom"
        if raw_kind:
            _LOGGER.warning(
                "Normalized unrecognized credential.form.result field kind for wire encoding. "
                "event=gateway_protocol1_credential_result_kind_normalized field_name=%s raw_kind=%s normalized_kind=%s",
                clean_name,
                raw_kind,
                kind,
            )
    raw_source = str(spec.get("value_source") or "").strip()
    if raw_source in PROTOCOL1_CREDENTIAL_VALUE_SOURCES:
        value_source = raw_source
    else:
        value_source = "user_input" if is_secret else "user_or_agent_supplied_metadata"
        if raw_source:
            _LOGGER.warning(
                "Normalized broker-internal credential.form.result value_source for wire encoding. "
                "event=gateway_protocol1_credential_result_source_normalized "
                "field_name=%s raw_value_source=%s normalized_value_source=%s",
                clean_name,
                raw_source,
                value_source,
            )
    if is_secret:
        leaked = spec.get("value")
        if leaked is not None and str(leaked) != "":
            raise ValueError(f"Secret credential field {clean_name!r} must not carry a value on the wire.")
        return {
            "name": clean_name,
            "kind": kind,
            "visibility": "secret",
            "value_source": value_source,
        }
    encoded: dict[str, Any] = {
        "name": clean_name,
        "kind": kind,
        "visibility": "metadata_visible",
        "value_source": value_source,
    }
    raw_val = spec.get("value")
    if raw_val is not None:
        val_text = str(raw_val)
        if val_text:
            encoded["value"] = val_text[:_CREDENTIAL_VALUE_MAX]
    return encoded


def _encode_result_credential_object(result: SecureCredentialCollectionResult) -> Optional[dict[str, Any]]:
    metadata = result.metadata if isinstance(result.metadata, Mapping) else {}
    raw_fields = metadata.get("fields")
    purpose = _optional_nonempty_str(metadata, "purpose")
    expires_at = _format_optional_timestamp(
        result.expires_at if result.expires_at is not None else metadata.get("expires_at")
    )
    if raw_fields is None and purpose is None and expires_at is None:
        return None
    encoded_fields: list[dict[str, Any]] = []
    if isinstance(raw_fields, Mapping):
        for field_name, spec in raw_fields.items():
            if isinstance(spec, Mapping):
                encoded_fields.append(_encode_result_credential_field(str(field_name), spec))
    elif isinstance(raw_fields, Sequence) and not isinstance(raw_fields, (str, bytes)):
        for spec in raw_fields:
            if isinstance(spec, Mapping) and spec.get("name"):
                encoded_fields.append(_encode_result_credential_field(str(spec["name"]), spec))
    if len(encoded_fields) > 20:
        raise ValueError(f"credential.form.result carries {len(encoded_fields)} fields, exceeding limit of 20")
    credential: dict[str, Any] = {"fields": encoded_fields}
    if purpose is not None:
        credential["purpose"] = purpose[:_NOTE_TEXT_MAX]
    if expires_at is not None:
        credential["expires_at"] = expires_at
    return credential


def build_credential_form_result_body(
    result: SecureCredentialCollectionResult,
    *,
    delivery_ref: Optional[str] = None,
) -> dict[str, Any]:
    """Build a schema-valid protocol 1 ``credential.form.result`` body from ``SecureCredentialCollectionResult``."""

    form_id = str(result.credential_request_id or "").strip()
    task_id = str(result.parent_task_id or "").strip()
    credential_key = str(result.credential_key or "").strip()
    service_name = str(result.service_name or "").strip()
    if not form_id or not task_id or not credential_key or not service_name:
        raise ValueError(
            "credential.form.result requires non-empty credential_request_id, parent_task_id, "
            "credential_key, and service_name"
        )
    body: dict[str, Any] = {
        "form_id": form_id,
        "task_id": task_id,
        "status": str(result.status),
        "continue_task": bool(result.continue_task),
        "credential_key": credential_key,
        "service_name": service_name[:200],
        "flow": _wire_flow_for_credential_result(result),
    }
    clean_delivery_ref = str(delivery_ref or "").strip()
    if clean_delivery_ref:
        if not _DELIVERY_REF_RE.match(clean_delivery_ref):
            raise ValueError(f"Invalid credential.form.result delivery_ref {clean_delivery_ref!r}")
        body["delivery_ref"] = clean_delivery_ref
    if result.display_name and result.display_name.strip():
        body["display_name"] = result.display_name.strip()[:200]
    bsid = str(result.broker_session_id or "").strip()
    if bsid and _BROKER_SESSION_ID_RE.match(bsid):
        body["broker_session_id"] = bsid
    msg = str(result.message or "").strip()
    if msg:
        body["message"] = msg[:_NOTE_TEXT_MAX]
    err = str(result.error or "").strip()
    if err:
        body["error"] = err[:_NOTE_TEXT_MAX]
    credential = _encode_result_credential_object(result)
    if credential is not None:
        body["credential"] = credential
    return body


def _encode_tool_setup_variant(*, kind: str, owner: str, step_id: Optional[str]) -> dict[str, Any]:
    if kind == TOOL_SETUP_SIGN_IN:
        if owner != TOOL_SETUP_OWNER_PERSON:
            raise ValueError(f"sign_in setup requires owner='person', got {owner!r}")
        return {"type": TOOL_SETUP_SIGN_IN, "owner": TOOL_SETUP_OWNER_PERSON}
    if kind == TOOL_SETUP_TEAM_SIGN_IN_APP:
        if owner != TOOL_SETUP_OWNER_TEAM:
            raise ValueError(f"team_sign_in_app setup requires owner='team', got {owner!r}")
        return {"type": TOOL_SETUP_TEAM_SIGN_IN_APP, "owner": TOOL_SETUP_OWNER_TEAM}
    if kind == TOOL_SETUP_ACCOUNT_LINK:
        if owner not in {TOOL_SETUP_OWNER_TEAM, TOOL_SETUP_OWNER_PERSON}:
            raise ValueError(f"account_link setup requires owner 'team' or 'person', got {owner!r}")
        return {"type": TOOL_SETUP_ACCOUNT_LINK, "owner": owner}
    if kind == TOOL_SETUP_EXTERNAL_STEP:
        if owner not in {TOOL_SETUP_OWNER_TEAM, TOOL_SETUP_OWNER_PERSON}:
            raise ValueError(f"external_step setup requires owner 'team' or 'person', got {owner!r}")
        clean_step = str(step_id or "").strip()
        if not clean_step or not _STEP_ID_RE.match(clean_step):
            raise ValueError(f"external_step setup requires a valid step_id, got {step_id!r}")
        return {"type": TOOL_SETUP_EXTERNAL_STEP, "owner": owner, "step_id": clean_step}
    raise ValueError(f"Unsupported tool setup kind {kind!r}")


def build_tool_setup_result_body(
    result: ToolSetupResultV1,
    *,
    delivery_ref: Optional[str] = None,
) -> dict[str, Any]:
    """Build a schema-valid protocol 1 ``tool.setup.result`` body from ``ToolSetupResultV1`` (no bearer ids)."""

    setup_request_id = str(result.setup_request_id or "").strip()
    task_id = str(result.parent_task_id or "").strip()
    tool_id = str(result.tool_id or "").strip()
    if not setup_request_id or not task_id or not tool_id:
        raise ValueError("tool.setup.result requires non-empty setup_request_id, parent_task_id, and tool_id")
    attempt = int(result.attempt)
    if attempt < 0 or attempt > 3:
        raise ValueError(f"tool.setup.result attempt must be between 0 and 3, got {attempt}")
    setup = _encode_tool_setup_variant(kind=str(result.kind), owner=str(result.owner), step_id=result.step_id)
    body: dict[str, Any] = {
        "setup_request_id": setup_request_id,
        "task_id": task_id,
        "status": str(result.status),
        "tool_id": tool_id,
        "setup": setup,
        "source": str(result.source),
        "attempt": attempt,
        "needs_administrator": bool(result.needs_administrator),
    }
    clean_delivery_ref = str(delivery_ref or "").strip()
    if clean_delivery_ref:
        if not _DELIVERY_REF_RE.match(clean_delivery_ref):
            raise ValueError(f"Invalid tool.setup.result delivery_ref {clean_delivery_ref!r}")
        body["delivery_ref"] = clean_delivery_ref
    if result.account_label and result.account_label.strip():
        body["account_label"] = result.account_label.strip()[:200]
    if result.reason_code and result.reason_code.strip():
        code = result.reason_code.strip()
        if not _REASON_CODE_RE.match(code):
            raise ValueError(f"Invalid tool.setup.result reason_code {code!r}")
        body["reason_code"] = code
    msg = str(result.message or "").strip()
    if msg:
        body["message"] = msg[:_NOTE_TEXT_MAX]
    if result.link_id and result.link_id.strip():
        body["link_id"] = result.link_id.strip()
    return body


def _decode_credential_form_field_spec(raw: Mapping[str, Any]) -> SecureCredentialFieldSpec:
    raw_form = raw.get("form")
    form_spec: Optional[CredentialFormFieldSpec] = None
    if isinstance(raw_form, Mapping):
        raw_accept = raw_form.get("accept")
        accept_list = (
            [part.strip() for part in str(raw_accept).split(",") if part.strip()]
            if isinstance(raw_accept, str) and raw_accept.strip()
            else []
        )
        form_spec = CredentialFormFieldSpec(
            input_control=raw_form["input_control"],
            autocomplete=_optional_nonempty_str(raw_form, "autocomplete"),
            accept=accept_list,
            help_text=_optional_nonempty_str(raw_form, "help_text"),
        )
    visibility = str(raw["visibility"])
    if visibility == "secret" and raw.get("value") is not None:
        raise ValueError(f"Secret field {raw.get('name')!r} cannot carry a value.")
    return SecureCredentialFieldSpec(
        name=str(raw["name"]),
        kind=str(raw["kind"]),
        visibility=visibility,
        value_source=str(raw["value_source"]),
        required=bool(raw["required"]),
        value=str(raw["value"]) if visibility == "metadata_visible" and raw.get("value") is not None else None,
        generation_policy=_optional_nonempty_str(raw, "generation_policy"),
        label=_optional_nonempty_str(raw, "label"),
        description=_optional_nonempty_str(raw, "description"),
        placeholder=_optional_nonempty_str(raw, "placeholder"),
        form=form_spec,
    )


def _decode_credential_form_body(
    body: Mapping[str, Any],
    *,
    template_variant_template: Optional[dict[str, Any]] = None,
) -> SecureCredentialCollectionRequest:
    flow_obj = body.get("flow")
    if not isinstance(flow_obj, Mapping):
        raise ValueError("credential.form.request body must include flow")
    flow_type = str(flow_obj.get("type") or "")
    template_ref_raw = body.get("template_reference")
    template_reference = (
        CredentialTemplateReference(
            template_id=str(template_ref_raw["template_id"]),
            template_source=template_ref_raw["template_source"],
            base_template_id=_optional_nonempty_str(template_ref_raw, "base_template_id"),
            template_version=int(template_ref_raw["template_version"]),
        )
        if isinstance(template_ref_raw, Mapping)
        else None
    )
    template_variant_raw = body.get("template_variant")
    template_variant: Optional[CredentialTemplateVariant] = None
    if isinstance(template_variant_raw, Mapping):
        if template_variant_template is None:
            raise ValueError("credential.form.request template_variant requires decoded template bytes")
        template_variant = CredentialTemplateVariant(
            template_id=_optional_nonempty_str(template_variant_raw, "template_id"),
            base_template_id=_optional_nonempty_str(template_variant_raw, "base_template_id"),
            template=dict(template_variant_template),
            augmentation_summary=_optional_nonempty_str(template_variant_raw, "augmentation_summary"),
        )
    common_kwargs: dict[str, Any] = {
        "credential_request_id": str(body["form_id"]),
        "parent_task_id": str(body["task_id"]),
        "continue_task": bool(body["continue_task"]),
        "user_approved": bool(body["user_approved"]),
        "template_reference": template_reference,
        "template_variant": template_variant,
        "save_template_variant_on_approval": bool(body.get("save_template_variant_on_approval", False)),
    }
    if flow_type == "delete":
        return SecureCredentialCollectionRequest(
            **common_kwargs,
            flow="credential_deletion",
            service_name=str(flow_obj["service_name"]),
            credential_key=str(flow_obj["credential_key"]),
            purpose="Credential deletion requested by the user.",
            source=_optional_nonempty_str(flow_obj, "source"),
            source_item_id=_optional_nonempty_str(flow_obj, "source_item_id"),
            source_item_name=_optional_nonempty_str(flow_obj, "source_item_name"),
            fields=[],
        )
    if flow_type in {"collect", "manual_signup"}:
        raw_fields = flow_obj.get("fields")
        if not isinstance(raw_fields, Sequence) or isinstance(raw_fields, (str, bytes)) or not raw_fields:
            raise ValueError(f"credential.form.request flow {flow_type!r} requires at least one field")
        fields = [_decode_credential_form_field_spec(item) for item in raw_fields if isinstance(item, Mapping)]
        raw_expires = flow_obj.get("expires_at")
        expires_at = parse_timestamp(str(raw_expires)) if isinstance(raw_expires, str) and raw_expires else None
        raw_steps = flow_obj.get("automation_steps")
        automation_steps = (
            [str(step) for step in raw_steps]
            if isinstance(raw_steps, Sequence) and not isinstance(raw_steps, (str, bytes))
            else []
        )
        return SecureCredentialCollectionRequest(
            **common_kwargs,
            flow="credential_collection" if flow_type == "collect" else "manual_signup",
            service_name=str(flow_obj["service_name"]),
            credential_key=str(flow_obj["credential_key"]),
            display_name=_optional_nonempty_str(flow_obj, "display_name"),
            purpose=str(flow_obj["purpose"]),
            store_target=str(flow_obj["store_target"]),
            signup_url=_optional_nonempty_str(flow_obj, "signup_url"),
            expires_at=expires_at,
            fields=fields,
            automation_steps=automation_steps,
        )
    raise ValueError(f"Unsupported credential.form.request flow type {flow_type!r}")


def decode_credential_form_request_envelope(
    verified: VerifiedFrame,
    *,
    resolved: ResolvedProtocol1Delivery,
    template_variant_template: Optional[dict[str, Any]] = None,
    correlation_id_override: Optional[str] = None,
) -> MessageEnvelope:
    """Translate a verified protocol 1 ``credential.form.request`` into a gateway-internal ``MessageEnvelope``."""

    body = verified.require_body(CredentialFormRequestBody)
    request_content = _decode_credential_form_body(
        wire_dump(body), template_variant_template=template_variant_template
    )
    requester_type, delivery_mode = _resolve_envelope_origin(resolved)
    gateway_context = _gateway_context_for_resolved(resolved, delivery_mode=delivery_mode)
    sender_id = _sender_id_from_frame(verified)
    conversation_id = resolved.conversation_id or resolved.session.conversation_id
    correlation_id = correlation_id_override or resolved.correlation_id or request_content.credential_request_id
    return MessageEnvelope(
        msg_content=request_content,
        msg_header=MessageHeader(
            message_id=verified.frame.message_id,
            idempotency_key=verified.frame.idempotency_key,
            from_agent_id=sender_id,
            to_routing_path=resolved.session_key,
            agent_signature="",
        ),
        msg_meta=MessageMeta(
            from_agent_name=sender_id,
            msg_correlation_id=correlation_id,
            conversation_id=conversation_id,
            requester_type=requester_type,
            is_response_requested=True,
            gateway_context=gateway_context,
        ),
    )


def decode_tool_setup_request_envelope(
    verified: VerifiedFrame,
    *,
    resolved: ResolvedProtocol1Delivery,
    correlation_id_override: Optional[str] = None,
) -> MessageEnvelope:
    """Translate a verified protocol 1 ``tool.setup.request`` into a gateway-internal ``MessageEnvelope``."""

    body = verified.require_body(ToolSetupRequestBody)
    raw_step_id = wire_optional(getattr(body.setup, "step_id", MISSING))
    step_id = str(raw_step_id).strip() or None if isinstance(raw_step_id, str) else None
    request_content = ToolSetupRequestV1(
        setup_request_id=body.setup_request_id,
        parent_task_id=body.task_id,
        tool_id=body.tool_id,
        kind=body.setup.type,
        owner=body.setup.owner,
        reason=body.reason,
        step_id=step_id,
    )
    requester_type, delivery_mode = _resolve_envelope_origin(resolved)
    gateway_context = _gateway_context_for_resolved(resolved, delivery_mode=delivery_mode)
    sender_id = _sender_id_from_frame(verified)
    conversation_id = resolved.conversation_id or resolved.session.conversation_id
    correlation_id = (
        correlation_id_override
        or resolved.correlation_id
        or f"{_DELEGATED_SETUP_CORR_PREFIX}{request_content.parent_task_id}"
    )
    return MessageEnvelope(
        msg_content=request_content,
        msg_header=MessageHeader(
            message_id=verified.frame.message_id,
            idempotency_key=verified.frame.idempotency_key,
            from_agent_id=sender_id,
            to_routing_path=resolved.session_key,
            agent_signature="",
        ),
        msg_meta=MessageMeta(
            from_agent_name=sender_id,
            msg_correlation_id=correlation_id,
            conversation_id=conversation_id,
            requester_type=requester_type,
            is_response_requested=True,
            gateway_context=gateway_context,
        ),
    )


def build_delivery_receipt_body(
    *,
    receipt_id: str,
    delivered_message_id: str,
    task_id: str,
    conversation_id: str,
    via: str,
    schedule_id: Optional[str] = None,
) -> dict[str, Any]:
    """Build a protocol 1 ``delivery.receipt`` body (no chat fields)."""

    clean_receipt = str(receipt_id or "").strip()
    clean_msg = str(delivered_message_id or "").strip()
    clean_task = str(task_id or "").strip()
    clean_conv = str(conversation_id or "").strip()
    if not clean_receipt or not clean_msg or not clean_task or not clean_conv:
        raise ValueError(
            "delivery.receipt requires non-empty receipt_id, delivered_message_id, task_id, and conversation_id"
        )
    normalized_via = str(via or "").strip().lower()
    if normalized_via not in PROTOCOL1_DELIVERY_RECEIPT_VIA:
        raise ValueError(f"Unsupported delivery.receipt via value {via!r}")
    body: dict[str, Any] = {
        "receipt_id": clean_receipt,
        "delivered_message_id": clean_msg,
        "task_id": clean_task,
        "conversation_id": clean_conv,
        "via": normalized_via,
    }
    if schedule_id and str(schedule_id).strip():
        body["schedule_id"] = str(schedule_id).strip()
    return body


def _require_access_resolved_id(value: str, *, field_name: str) -> str:
    cleaned = str(value or "").strip()
    if not cleaned or not _RECORD_ID_RE.match(cleaned):
        raise ValueError(f"Invalid access.resolved {field_name} {value!r}")
    return cleaned


def _normalize_kept_item_ids(kept_item_ids: Sequence[str]) -> list[str]:
    cleaned_items = list(dict.fromkeys(str(item).strip() for item in kept_item_ids if str(item).strip()))
    if len(cleaned_items) > _ACCESS_RESOLVED_KEPT_ITEMS_MAX:
        raise ValueError(
            f"access.resolved kept_item_ids has {len(cleaned_items)} items, "
            f"exceeding limit of {_ACCESS_RESOLVED_KEPT_ITEMS_MAX}"
        )
    for item_id in cleaned_items:
        if not _RECORD_ID_RE.match(item_id):
            raise ValueError(f"Invalid access.resolved kept_item_id {item_id!r}")
    return cleaned_items


def _validate_optional_keep_hours(keep_hours: Optional[int]) -> Optional[int]:
    if keep_hours is None:
        return None
    if isinstance(keep_hours, bool) or not isinstance(keep_hours, int):
        raise ValueError(f"access.resolved keep_hours must be an integer, got {keep_hours!r}")
    if keep_hours < _ACCESS_RESOLVED_KEEP_HOURS_MIN or keep_hours > _ACCESS_RESOLVED_KEEP_HOURS_MAX:
        raise ValueError(
            f"access.resolved keep_hours must be between {_ACCESS_RESOLVED_KEEP_HOURS_MIN} "
            f"and {_ACCESS_RESOLVED_KEEP_HOURS_MAX}, got {keep_hours}"
        )
    return keep_hours


def _validate_optional_bool(value: Optional[bool], *, field_name: str) -> Optional[bool]:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ValueError(f"access.resolved {field_name} must be a boolean, got {value!r}")
    return value


def build_access_resolved_body(
    *,
    request_id: str,
    decision_id: str,
    choice: str,
    note: Optional[str] = None,
    kept_item_ids: Sequence[str] = (),
    keep_hours: Optional[int] = None,
    keep: Optional[bool] = None,
    hand_on: Optional[bool] = None,
) -> dict[str, Any]:
    """Build a schema-valid protocol 1 ``access.resolved`` body (no chat fields)."""

    clean_request_id = _require_access_resolved_id(request_id, field_name="request_id")
    clean_decision_id = _require_access_resolved_id(decision_id, field_name="decision_id")
    clean_choice = str(choice or "").strip()
    if clean_choice not in PROTOCOL1_ACCESS_RESOLVED_CHOICES:
        raise ValueError(f"Unsupported access.resolved choice {choice!r}")

    body: dict[str, Any] = {
        "request_id": clean_request_id,
        "decision_id": clean_decision_id,
        "choice": clean_choice,
    }
    clean_note = str(note).strip() if note is not None else ""
    if clean_note:
        body["note"] = clean_note[:_NOTE_TEXT_MAX]

    cleaned_items = _normalize_kept_item_ids(kept_item_ids)
    if cleaned_items:
        body["kept_item_ids"] = cleaned_items

    validated_hours = _validate_optional_keep_hours(keep_hours)
    if validated_hours is not None:
        body["keep_hours"] = validated_hours

    validated_keep = _validate_optional_bool(keep, field_name="keep")
    if validated_keep is not None:
        body["keep"] = validated_keep

    validated_hand_on = _validate_optional_bool(hand_on, field_name="hand_on")
    if validated_hand_on is not None:
        body["hand_on"] = validated_hand_on

    return body


def _issuer_agent_id(verified: VerifiedFrame) -> Optional[str]:
    raw_agent = verified.frame.issuer.agent
    if isinstance(raw_agent, str) and raw_agent.strip():
        return raw_agent.strip()
    return None


def _sender_role_flags(verified: VerifiedFrame) -> tuple[bool, bool, bool]:
    """Derive ``(is_lead, is_team_services, is_worker)`` from verified certificate + session (F1, F2, F12)."""

    cert_roles = set(verified.certificate.roles) if verified.certificate is not None else set()
    session = verified.session
    issuer_agent = _issuer_agent_id(verified)
    is_team_services = "team_services" in cert_roles and issuer_agent is None
    is_lead = "lead_host" in cert_roles and session is not None and session.agent_role == "lead"
    is_worker = "worker_host" in cert_roles and session is not None and session.agent_role == "worker"
    return is_lead, is_team_services, is_worker


_TERMINAL_RESULT_OUTCOME_STATES = frozenset({"completed", "partial", "failed", "cancelled", "rejected"})


class _PerTaskLockRegistry:
    """Refcounted per-task ``asyncio.Lock`` registry that drops idle entries immediately (C09)."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[asyncio.Lock, int]] = {}

    @contextlib.asynccontextmanager
    async def lock(self, task_id: str) -> Any:
        if not task_id:
            yield
            return
        lock_obj, waiters = self._entries.get(task_id, (asyncio.Lock(), 0))
        self._entries[task_id] = (lock_obj, waiters + 1)
        try:
            async with lock_obj:
                yield
        finally:
            current = self._entries.get(task_id)
            if current is not None:
                cur_lock, cur_waiters = current
                if cur_waiters <= 1:
                    self._entries.pop(task_id, None)
                else:
                    self._entries[task_id] = (cur_lock, cur_waiters - 1)


class GatewayProtocol1WorkBridge:
    """Own protocol 1 durable ``task.request`` sending and ``edge~<team>~<edge>`` receiving."""

    def __init__(
        self,
        *,
        team_id: str,
        edge_ids: Sequence[str],
        outbox: Protocol1DurableOutbox,
        replay_ledger: Protocol1ReplayLedger,
        projection: GatewayDeliveryProjection,
        requests: GatewayRequestService,
        manager_client: GatewayManagerClient,
        identity_provider: Callable[[], HostIdentity],
        admin_targets_resolver: Callable[[], Sequence[ResolvedProtocol1Delivery]],
        person_id_resolver: Optional[Callable[[str], Optional[str]]] = None,
        tool_setup_repository: Optional[ToolSetupRepository] = None,
        team_view_tasks: Optional[GatewayTeamViewTasks] = None,
        blob_store: Optional[BlobStore] = None,
        attachment_bytes_loader: Optional[Callable[[UserTaskAttachment], bytes]] = None,
        outbound_attachment_stager: Optional[Callable[..., UserNotificationAttachment]] = None,
        on_access_review: Optional[Callable[[Mapping[str, Any]], Awaitable[Any]]] = None,
        on_stopped: Optional[Callable[[str, Optional[BaseException]], None]] = None,
        on_started: Optional[Callable[[str], None]] = None,
        is_closing: Optional[Callable[[], bool]] = None,
        clock: Callable[[], datetime] = utc_now,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        if not edge_ids:
            raise ValueError("GatewayProtocol1WorkBridge requires at least one configured edge id")
        if admin_targets_resolver is None:
            raise ValueError("GatewayProtocol1WorkBridge requires admin_targets_resolver")
        self.team_id = team_id
        self.edge_ids = tuple(edge_ids)
        self._outbox = outbox
        self._replay_ledger = replay_ledger
        self._projection = projection
        self._requests = requests
        self._manager_client = manager_client
        self._identity_provider = identity_provider
        self._admin_targets_resolver = admin_targets_resolver
        self._person_id_resolver = person_id_resolver
        self._tool_setup_repository = tool_setup_repository
        self._team_view_tasks = team_view_tasks
        self._blob_store = blob_store
        self._attachment_bytes_loader = attachment_bytes_loader
        self._outbound_attachment_stager = outbound_attachment_stager
        self._on_access_review = on_access_review
        self._on_stopped = on_stopped
        self._on_started = on_started
        self._is_closing = is_closing
        self._clock = clock
        self._logger = logger
        # Keys of frames whose chat delivery already succeeded while the subsequent
        # replay-ledger write failed, so redeliveries never send a duplicate reply (C27).
        self._delivered_unrecorded: dict[tuple[str, str, str, int, str], None] = {}
        # Per-frame set of administrator session keys already delivered across retries (C33).
        self._delivered_admin_targets: dict[tuple[str, str, str, int, str], set[str]] = {}
        # Bounded recent record of admin notices arriving on an edge with no admin session (C36).
        self._admin_notify_no_target_events: deque[AdminNotifyNoTarget] = deque(maxlen=64)
        # Last outbox pending_unsigned_generation cleanly observed empty by flush_pending_unsigned_receipts (C29).
        self._flushed_unsigned_generation: Optional[int] = None
        # Self-reaping per-task locks serializing terminal task.result dedupe checks (C01, C09).
        self._task_result_locks = _PerTaskLockRegistry()

    @property
    def blob_store(self) -> Optional[BlobStore]:
        """Read-only access to the Protocol 1 blob store bound to this gateway work bridge."""

        return self._blob_store

    def _clear_admin_notify_no_target(self, edge_id: Optional[str] = None) -> None:
        """Remove recorded AdminNotifyNoTarget events once admin targets exist or deliver (C44)."""

        if not self._admin_notify_no_target_events:
            return
        if edge_id is None:
            self._admin_notify_no_target_events.clear()
            return
        remaining = [
            event for event in self._admin_notify_no_target_events if event.edge_id != edge_id
        ]
        self._admin_notify_no_target_events.clear()
        self._admin_notify_no_target_events.extend(remaining)

    def admin_notify_no_target_events(self) -> tuple[AdminNotifyNoTarget, ...]:
        """Recent administrator notices acknowledged on an edge with no admin session (Status/Inbox, C36, C44)."""

        if self._admin_notify_no_target_events:
            try:
                if tuple(self._admin_targets_resolver()):
                    self._admin_notify_no_target_events.clear()
            except Exception as exc:  # noqa: BLE001 - keep existing events visible if admin lookup fails
                _LOGGER.debug("Admin targets lookup failed while refreshing notices: %s", exc)
        return tuple(self._admin_notify_no_target_events)

    @property
    def primary_edge(self) -> str:
        return self.edge_ids[0]

    def _is_live_connection_disconnected(self) -> bool:
        """Whether the live NATS client backing this bridge is known to be disconnected or closed."""

        raw_js = getattr(self._outbox, "_js", None)
        if callable(raw_js):
            try:
                js = raw_js()
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("Outbox JetStream accessor raised; treating connection as disconnected: %s", exc)
                return True
            if js is None:
                return True
        else:
            js = raw_js
        if js is None:
            return False
        nc = getattr(js, "_nc", None)
        if nc is None:
            nc = getattr(js, "nc", None)
        if nc is None:
            return False
        if bool(getattr(nc, "is_closed", False)):
            return True
        return not bool(getattr(nc, "is_connected", True))

    @property
    def connected(self) -> bool:
        """Whether the live NATS connection backing protocol 1 work is currently connected."""

        return not self._is_live_connection_disconnected()

    async def _run_pre_enqueue_blob_upload(
        self,
        upload: Callable[[], Any],
        *,
        context: str,
    ) -> Any:
        """Run a pre-enqueue ``UA1_BLOBS`` upload, translating disconnect/timeout failures to ``GatewayMessageServerReconnecting``."""

        if self._blob_store is not None and self._is_live_connection_disconnected():
            self._logger.warning(
                "Skipped pre-enqueue UA1_BLOBS upload because the message server is disconnected or reconnecting. "
                "event=gateway_protocol1_blob_upload_reconnecting team=%s context=%s",
                self.team_id,
                context,
            )
            raise GatewayMessageServerReconnecting()
        try:
            return await upload()
        except GatewayMessageServerReconnecting:
            raise
        except Exception as exc:
            if _is_blob_upload_reconnect_error(exc):
                self._logger.warning(
                    "Pre-enqueue UA1_BLOBS upload failed while the message server is unavailable or reconnecting. "
                    "event=gateway_protocol1_blob_upload_reconnecting team=%s context=%s error_type=%s error=%s",
                    self.team_id,
                    context,
                    type(exc).__name__,
                    exc,
                )
                raise GatewayMessageServerReconnecting() from exc
            raise

    async def _upload_source_attachments(
        self,
        source_attachments: Sequence[Any],
        *,
        owner: BlobOwner,
    ) -> list[dict[str, Any]]:
        if not source_attachments:
            return []
        if self._blob_store is None:
            raise RuntimeError(
                "Sending attachments on protocol 1 requires UA1_BLOBS, which is not configured on this gateway."
            )
        if self._attachment_bytes_loader is None:
            raise RuntimeError(
                "Sending attachments on protocol 1 requires an attachment bytes loader on this gateway."
            )
        blob_store = self._blob_store
        encoded: list[dict[str, Any]] = []
        for raw_attachment in source_attachments:
            if not isinstance(raw_attachment, UserTaskAttachment):
                raise TypeError(
                    f"source_attachments must contain UserTaskAttachment records, got {type(raw_attachment).__name__}"
                )
            data = bytes(await asyncio.to_thread(self._attachment_bytes_loader, raw_attachment))
            expected_sha = canonical_sha256_b64url(raw_attachment.sha256)
            actual_sha = sha256_unpadded(data)
            if len(data) != int(raw_attachment.size_bytes) or not hmac.compare_digest(actual_sha, expected_sha):
                raise BlobCorrupted(
                    f"Local attachment {raw_attachment.attachment_id!r} changed before upload to UA1_BLOBS."
                )
            media_type = validate_protocol1_media_type(raw_attachment.content_type)
            filename = normalize_blob_name(raw_attachment.filename, fallback=raw_attachment.attachment_id)

            async def _put_attachment(
                payload: bytes = data,
                media: str = media_type,
                blob_name: str = filename,
            ) -> dict[str, Any]:
                return await blob_store.put(
                    payload,
                    media_type=media,
                    owner=owner,
                    name=blob_name,
                )

            blob_ref = await self._run_pre_enqueue_blob_upload(
                _put_attachment,
                context="attachment",
            )
            encoded.append(encode_protocol1_attachment(raw_attachment, blob_ref))
        return encoded

    async def upload_guidance_attachments(
        self,
        source_attachments: Sequence[UserTaskAttachment],
        *,
        request_id: str,
        person_ref: str,
    ) -> list[dict[str, Any]]:
        """Upload follow-up guidance (``TaskSteering``) attachments to ``UA1_BLOBS`` with owner headers (C61)."""

        if not source_attachments:
            return []
        owner = BlobOwner(request_id=request_id, person_ref=person_ref)
        return await self._upload_source_attachments(source_attachments, owner=owner)

    async def send_task_request(self, dispatch: GatewayTaskRequestDispatch) -> PublishAttemptResult:
        """Sign and enqueue a protocol 1 ``task.request`` (copy-first) and publish to ``manager_id``.

        Resending to a new lead after a lead change (#164) produces a fresh ``message_id`` and
        distinct ``idempotency_key`` so neither JetStream nor the new lead drops it as a duplicate.
        """

        identity = self._identity_provider()
        reply_edge = dispatch.reply_edge or self.primary_edge
        if reply_edge not in self.edge_ids:
            raise ValueError(
                f"reply_edge {reply_edge!r} is not owned by this gateway's edges {self.edge_ids!r}"
            )
        owner = BlobOwner(request_id=dispatch.request_id, person_ref=dispatch.person_ref)
        wire_attachments: Sequence[Mapping[str, Any]] = dispatch.attachments
        if not wire_attachments and dispatch.source_attachments:
            wire_attachments = await self._upload_source_attachments(
                dispatch.source_attachments,
                owner=owner,
            )
        instructions = dispatch.instructions
        replied_message = dispatch.replied_message
        knowledge_view = dispatch.knowledge_view
        referenced_conversations = dispatch.referenced_conversations
        root_request_blob = dispatch.root_request_blob
        if knowledge_view is not None or referenced_conversations:
            _normalized_mode, resolved_origin = _validate_task_request_inputs(
                delivery_ref=dispatch.delivery_ref,
                reply_edge=reply_edge,
                delivery_mode=dispatch.delivery_mode,
                origin=dispatch.origin,
            )
            if resolved_origin != "person_request":
                if knowledge_view is not None:
                    raise ValueError(
                        "knowledge_view on task.request is allowed only when work.origin is person_request"
                    )
                raise ValueError(
                    "referenced_conversations on task.request is allowed only when work.origin is person_request"
                )
        if root_request_blob is None and needs_root_request_blob(
            instructions,
            replied_message,
            attachments=wire_attachments,
            knowledge_view=knowledge_view,
            referenced_conversations=referenced_conversations,
        ):
            encoded_root = await self._run_pre_enqueue_blob_upload(
                lambda: encode_root_request_text(
                    self._blob_store,
                    owner=owner,
                    instructions=instructions,
                    replied_message=replied_message,
                    knowledge_view=knowledge_view,
                    referenced_conversations=referenced_conversations,
                    attachments=wire_attachments,
                ),
                context="task.request root_request",
            )
            instructions = encoded_root.instructions
            replied_message = encoded_root.replied_message
            knowledge_view = encoded_root.knowledge_view
            referenced_conversations = encoded_root.referenced_conversations
            root_request_blob = encoded_root.root_request_blob
        body = build_task_request_body(
            task_id=dispatch.task_id,
            instructions=instructions,
            delivery_ref=dispatch.delivery_ref,
            reply_edge=reply_edge,
            target_agent_id=dispatch.manager_id,
            delivery_mode=dispatch.delivery_mode,
            origin=dispatch.origin,
            conversation_id=dispatch.conversation_id,
            follows_task_id=dispatch.follows_task_id,
            time_zone=dispatch.time_zone,
            parallel_thread=dispatch.parallel_thread,
            private_chat=dispatch.private_chat,
            replied_message=replied_message,
            knowledge_view=knowledge_view,
            referenced_conversations=referenced_conversations,
            attachments=wire_attachments,
            root_request_blob=root_request_blob,
        )
        authority = root_task_token(
            identity,
            team=self.team_id,
            person_ref=dispatch.person_ref,
            root_task_id=dispatch.task_id,
            request_id=dispatch.request_id,
            issued=self._clock(),
        )
        audience = {
            "installation": identity.installation,
            "team": self.team_id,
            "target": "agent",
            "id": dispatch.manager_id,
        }
        return await self._outbox.enqueue_and_publish(
            kind="task.request",
            team=self.team_id,
            body=body,
            audience=audience,
            authority=authority,
            correlation={
                "correlation_id": dispatch.correlation_id,
                "task_id": dispatch.task_id,
                "manager_id": dispatch.manager_id,
                "reply_edge": reply_edge,
            },
        )

    async def send_delivery_receipt(
        self,
        dispatch: GatewayDeliveryReceiptDispatch,
    ) -> Optional[PublishAttemptResult]:
        """Sign and durably enqueue a protocol 1 ``delivery.receipt`` to ``work.team`` (parity row 12, B2, C26, C27).

        Uses deterministic ``idempotency_key("delivery.receipt", dispatch.receipt_id)`` so retries
        across transient NATS disconnects and gateway restarts never duplicate the receipt.
        - When disconnected/reconnecting (``self.connected is False``), persists the signed outbox row
          immediately without waiting on a JetStream publish timeout (C27).
        - When called before the gateway has joined (``GatewayHostUnavailable``), persists the
          unsigned dispatch in ``protocol1_pending_unsigned_receipts`` keyed by ``receipt_id`` so
          it is signed and enqueued as soon as the host joins without aborting remaining receipts (C26).
        """

        body = build_delivery_receipt_body(
            receipt_id=dispatch.receipt_id,
            delivered_message_id=dispatch.delivered_message_id,
            task_id=dispatch.task_id,
            conversation_id=dispatch.conversation_id,
            via=dispatch.via,
            schedule_id=dispatch.schedule_id,
        )
        idem_key = idempotency_key("delivery.receipt", dispatch.receipt_id)

        def _build_entry() -> IdempotentOutboxEntry:
            identity = self._identity_provider()
            audience = {
                "installation": identity.installation,
                "team": self.team_id,
                "target": "team_services",
                "id": self.team_id,
            }
            return IdempotentOutboxEntry(
                team=self.team_id,
                body=body,
                audience=audience,
                correlation={
                    "receipt_id": dispatch.receipt_id,
                    "task_id": dispatch.task_id,
                    "conversation_id": dispatch.conversation_id,
                },
            )

        try:
            return await self._outbox.publish_or_enqueue_idempotent(
                kind="delivery.receipt",
                idempotency_key=idem_key,
                build_entry=_build_entry,
                publish_now=self.connected,
            )
        except GatewayHostUnavailable:
            await asyncio.to_thread(
                self._outbox.save_pending_unsigned_receipt,
                dispatch.receipt_id,
                {
                    "receipt_id": dispatch.receipt_id,
                    "delivered_message_id": dispatch.delivered_message_id,
                    "task_id": dispatch.task_id,
                    "conversation_id": dispatch.conversation_id,
                    "via": dispatch.via,
                    "schedule_id": dispatch.schedule_id,
                },
                now_utc=self._clock(),
            )
            self._logger.warning(
                "Deferred unsigned delivery receipt until the gateway joins the installation. "
                "event=gateway_delivery_receipt_deferred_pre_join team=%s receipt_id=%s "
                "task_id=%s conversation_id=%s via=%s",
                self.team_id,
                dispatch.receipt_id,
                dispatch.task_id,
                dispatch.conversation_id,
                dispatch.via,
            )
            return None

    async def flush_pending_unsigned_receipts(self, *, page_size: int = 100) -> int:
        """Sign and enqueue all unsigned ``delivery.receipt`` dispatches persisted pre-join (C26, C29)."""

        limit = max(1, int(page_size))
        flushed = 0
        while True:
            gen_before = self._outbox.pending_unsigned_generation
            pending = await asyncio.to_thread(
                self._outbox.list_pending_unsigned_receipts,
                limit=limit,
            )
            if not pending:
                if self._outbox.pending_unsigned_generation == gen_before:
                    self._flushed_unsigned_generation = gen_before
                    break
                continue
            page_flushed = 0
            for receipt_id, payload in pending:
                dispatch = GatewayDeliveryReceiptDispatch(
                    receipt_id=str(payload["receipt_id"]),
                    delivered_message_id=str(payload["delivered_message_id"]),
                    task_id=str(payload["task_id"]),
                    conversation_id=str(payload["conversation_id"]),
                    via=str(payload["via"]),
                    schedule_id=payload.get("schedule_id"),
                )
                result = await self.send_delivery_receipt(dispatch)
                if result is None:
                    return flushed
                await asyncio.to_thread(
                    self._outbox.delete_pending_unsigned_receipt,
                    receipt_id,
                )
                flushed += 1
                page_flushed += 1
            if page_flushed == 0:
                break
        return flushed

    async def _flush_pending_unsigned_receipts_on_drain(self) -> None:
        """Recurring drainer hook: flush any late pre-join unsigned receipts without steady-state DB polling (C29)."""

        if self._flushed_unsigned_generation == self._outbox.pending_unsigned_generation:
            return
        try:
            await self.flush_pending_unsigned_receipts()
        except Exception:
            self._logger.warning(
                "Could not flush pre-join pending delivery receipts during outbox drain tick. "
                "event=gateway_pending_unsigned_receipts_flush_failed team=%s",
                self.team_id,
                exc_info=True,
            )

    async def send_access_resolved(
        self,
        dispatch: GatewayAccessResolvedDispatch,
    ) -> PublishAttemptResult:
        """Sign and enqueue a protocol 1 ``access.resolved`` frame to ``work.team`` (Step 9 A1, C07, F10)."""

        body = build_access_resolved_body(
            request_id=dispatch.request_id,
            decision_id=dispatch.decision_id,
            choice=dispatch.choice,
            note=dispatch.note,
            kept_item_ids=dispatch.kept_item_ids,
            keep_hours=dispatch.keep_hours,
            keep=dispatch.keep,
            hand_on=dispatch.hand_on,
        )
        idem_key = idempotency_key("access.resolved", body["request_id"], body["decision_id"])

        async def _build_entry() -> IdempotentOutboxEntry:
            person_ref = dispatch.person_ref
            if not person_ref and dispatch.person_ref_resolver is not None:
                person_ref = await asyncio.to_thread(dispatch.person_ref_resolver)
            if not person_ref:
                raise AccessDecisionPersonRefMissing(
                    f"Deciding person for access request {body['request_id']!r} has no recorded person_ref"
                )
            identity = self._identity_provider()
            issued = self._clock()
            authority = access_request_token(
                identity,
                team=self.team_id,
                person_ref=person_ref,
                request_id=body["request_id"],
                issued=issued,
            )
            audience = {
                "installation": identity.installation,
                "team": self.team_id,
                "target": "team_services",
                "id": self.team_id,
            }
            return IdempotentOutboxEntry(
                team=self.team_id,
                body=body,
                audience=audience,
                authority=authority,
                correlation={
                    "request_id": body["request_id"],
                    "decision_id": body["decision_id"],
                    "task_id": dispatch.task_id or "",
                },
            )

        return await self._outbox.publish_or_enqueue_idempotent(
            kind="access.resolved",
            idempotency_key=idem_key,
            build_entry=_build_entry,
        )

    async def send_task_answer(
        self,
        dispatch: GatewayTaskAnswerDispatch,
        *,
        current_lead_id: Optional[str],
        is_agent_live: Callable[[str], bool],
    ) -> PublishAttemptResult:
        """Sign and enqueue a protocol 1 ``task.answer`` to the asking agent (C06, C35).

        Questions asked by the team lead route to ``current_lead_id`` (so answers survive a
        lead restart). Questions asked by a non-lead worker route only to that worker while it
        is still live; if ``asking_agent_id`` is missing or that worker has ended, raises
        ``TargetWorkerEndedError`` instead of redirecting to the team lead.
        """

        role = str(dispatch.asking_agent_role or "").strip().lower()
        if not role:
            raise ValueError("GatewayTaskAnswerDispatch requires a non-empty asking_agent_role")
        if role == "lead":
            if not current_lead_id or not current_lead_id.strip():
                raise RuntimeError("No live team lead is currently available to receive task.answer.")
            target_agent_id = current_lead_id.strip()
        else:
            target_agent_id = str(dispatch.asking_agent_id or "").strip()
            if not target_agent_id:
                raise TargetWorkerEndedError(
                    f"Question {dispatch.question_id!r} came from a non-lead worker with no recorded agent id, "
                    "so this answer cannot be routed safely."
                )
            if not is_agent_live(target_agent_id):
                raise TargetWorkerEndedError(
                    f"The worker ({target_agent_id}) that asked question {dispatch.question_id!r} "
                    "is no longer running, so this answer cannot be delivered to it."
                )
            raise PermissionError(
                f"Refusing to mint a root_task authority token for non-lead worker {target_agent_id!r} "
                f"on task {dispatch.task_id!r} without verified worker custody."
            )

        identity = self._identity_provider()
        owner = BlobOwner(request_id=dispatch.request_id, person_ref=dispatch.person_ref)
        wire_attachments: Sequence[Mapping[str, Any]] = dispatch.attachments
        if not wire_attachments and dispatch.source_attachments:
            wire_attachments = await self._upload_source_attachments(
                dispatch.source_attachments,
                owner=owner,
            )
        answer_text = dispatch.text
        text_file = dispatch.text_file
        if text_file is None and needs_answer_text_blob(
            answer_text,
            replied_message=dispatch.replied_message,
            attachments=wire_attachments,
            knowledge_view=dispatch.knowledge_view,
            referenced_conversations=dispatch.referenced_conversations,
        ):
            assert answer_text is not None
            raw_answer_text = answer_text
            text_file = await self._run_pre_enqueue_blob_upload(
                lambda: encode_long_text_blob(
                    self._blob_store,
                    raw_answer_text,
                    owner=owner,
                    name="answer.txt",
                ),
                context="task.answer text_file",
            )
            answer_text = None
        body = build_task_answer_body(
            question_id=dispatch.question_id,
            task_id=dispatch.task_id,
            text=answer_text,
            text_file=text_file,
            attachments=wire_attachments,
            selected_choice_ids=dispatch.selected_choice_ids,
            decision=dispatch.decision,
            replied_message=dispatch.replied_message,
            knowledge_view=dispatch.knowledge_view,
            referenced_conversations=dispatch.referenced_conversations,
        )
        authority = root_task_token(
            identity,
            team=self.team_id,
            person_ref=dispatch.person_ref,
            root_task_id=dispatch.root_task_id,
            request_id=dispatch.request_id,
            issued=self._clock(),
        )
        audience = {
            "installation": identity.installation,
            "team": self.team_id,
            "target": "agent",
            "id": target_agent_id,
        }
        return await self._outbox.enqueue_and_publish(
            kind="task.answer",
            team=self.team_id,
            body=body,
            audience=audience,
            authority=authority,
            correlation={
                "correlation_id": dispatch.correlation_id,
                "question_id": dispatch.question_id,
                "task_id": dispatch.task_id,
                "target_agent_id": target_agent_id,
            },
        )

    async def _publish_kept_result_direct(
        self,
        *,
        kind: str,
        body: Mapping[str, Any],
        manager_id: str,
        result_id: str,
        task_id: str,
    ) -> GatewayDirectPublishResult:
        """Sign and publish a kept form/setup result directly to JetStream without an outbox row (C02).

        ``GatewayToolSetups`` and ``GatewayCredentialWorkflow`` own durable retries and lead-change
        re-addressing (#164). Signing directly per attempt gives each lead its own ``Nats-Msg-Id``
        (via ``/audience/id``) and prevents stale outbox rows from flushing to a replaced lead.
        """

        target_lead = str(manager_id or "").strip()
        if not target_lead:
            raise ValueError(f"Sending protocol 1 {kind} requires a non-empty manager_id")
        try:
            identity = self._identity_provider()
        except GatewayHostUnavailable as exc:
            self._logger.warning(
                "Skipped protocol 1 %s direct publish because the gateway host identity is unavailable. "
                "event=gateway_protocol1_kept_result_publish_failed team=%s kind=%s result_id=%s task_id=%s "
                "lead_id=%s reason=host_unavailable error=%s",
                kind,
                self.team_id,
                kind,
                result_id,
                task_id,
                target_lead,
                exc,
            )
            return GatewayDirectPublishResult(
                published=False,
                message_id="",
                idempotency_key="",
                subject="",
                reason="host_unavailable",
            )
        audience = {
            "installation": identity.installation,
            "team": self.team_id,
            "target": "agent",
            "id": target_lead,
        }
        signed = sign_durable_frame(
            identity=identity,
            kind=kind,
            team=self.team_id,
            body=body,
            audience=audience,
            issued_at=self._clock(),
        )
        if self._is_live_connection_disconnected():
            self._logger.warning(
                "Skipped protocol 1 %s direct publish because the message server is disconnected or reconnecting. "
                "event=gateway_protocol1_kept_result_publish_failed team=%s kind=%s result_id=%s task_id=%s "
                "lead_id=%s message_id=%s reason=transport_disconnected",
                kind,
                self.team_id,
                kind,
                result_id,
                task_id,
                target_lead,
                signed.message_id,
            )
            return GatewayDirectPublishResult(
                published=False,
                message_id=signed.message_id,
                idempotency_key=signed.idempotency_key,
                subject=signed.subject,
                reason="transport_disconnected",
            )
        try:
            await self._outbox.publish_signed_frame(signed)
        except Exception as exc:  # noqa: BLE001 - kept-result owner retries on PUBLISH_FAILED
            self._logger.warning(
                "Protocol 1 %s direct publish failed; kept-result owner will retry. "
                "event=gateway_protocol1_kept_result_publish_failed team=%s kind=%s result_id=%s task_id=%s "
                "lead_id=%s message_id=%s error_type=%s error=%s",
                kind,
                self.team_id,
                kind,
                result_id,
                task_id,
                target_lead,
                signed.message_id,
                type(exc).__name__,
                exc,
            )
            return GatewayDirectPublishResult(
                published=False,
                message_id=signed.message_id,
                idempotency_key=signed.idempotency_key,
                subject=signed.subject,
                reason=type(exc).__name__,
            )
        return GatewayDirectPublishResult(
            published=True,
            message_id=signed.message_id,
            idempotency_key=signed.idempotency_key,
            subject=signed.subject,
        )

    @staticmethod
    def validate_secure_result(
        result: SecureCredentialCollectionResult | ToolSetupResultV1,
    ) -> None:
        """Validate secure page result encoding and wire schema before recording a wait (C10)."""

        if isinstance(result, SecureCredentialCollectionResult):
            body = build_credential_form_result_body(result)
            model, _shape = body_model("credential.form.result")
            model.validate_python(body)
        else:
            body = build_tool_setup_result_body(result)
            model, _shape = body_model("tool.setup.result")
            model.validate_python(body)

    def _delivery_ref_for_result(
        self,
        *,
        delivery_ref: Optional[str],
        session_key: Optional[str],
    ) -> Optional[str]:
        clean_ref = str(delivery_ref or "").strip()
        if clean_ref:
            return clean_ref
        clean_session = str(session_key or "").strip()
        if not clean_session:
            return None
        refs = getattr(self._projection, "_delivery_refs", None)
        if refs is None:
            return None
        return str(refs.ref(clean_session))

    async def send_credential_form_result(
        self,
        dispatch: GatewayCredentialFormResultDispatch,
    ) -> GatewayDirectPublishResult:
        """Sign and publish a protocol 1 ``credential.form.result`` directly to ``dispatch.manager_id``."""

        if not isinstance(dispatch.result, SecureCredentialCollectionResult):
            raise TypeError(
                f"send_credential_form_result expects SecureCredentialCollectionResult, "
                f"got {type(dispatch.result).__name__}"
            )
        delivery_ref = self._delivery_ref_for_result(
            delivery_ref=dispatch.delivery_ref,
            session_key=dispatch.session_key,
        )
        body = build_credential_form_result_body(dispatch.result, delivery_ref=delivery_ref)
        return await self._publish_kept_result_direct(
            kind="credential.form.result",
            body=body,
            manager_id=dispatch.manager_id,
            result_id=body["form_id"],
            task_id=body["task_id"],
        )

    async def send_tool_setup_result(
        self,
        dispatch: GatewayToolSetupResultDispatch,
    ) -> GatewayDirectPublishResult:
        """Sign and publish a protocol 1 ``tool.setup.result`` directly to ``dispatch.manager_id``."""

        if not isinstance(dispatch.result, ToolSetupResultV1):
            raise TypeError(
                f"send_tool_setup_result expects ToolSetupResultV1, got {type(dispatch.result).__name__}"
            )
        delivery_ref = self._delivery_ref_for_result(
            delivery_ref=dispatch.delivery_ref,
            session_key=dispatch.session_key,
        )
        body = build_tool_setup_result_body(dispatch.result, delivery_ref=delivery_ref)
        return await self._publish_kept_result_direct(
            kind="tool.setup.result",
            body=body,
            manager_id=dispatch.manager_id,
            result_id=body["setup_request_id"],
            task_id=body["task_id"],
        )

    async def handle_edge_delivery(self, delivery: DurableDelivery) -> ReplayStatus:
        """Admit one verified protocol 1 frame from ``UA1_EDGE_WORK_<team>``."""

        from custom_agents.protocol1_routing import enforce_inbound_topology_on_gateway

        kind = delivery.verified.frame.kind
        raw_tid = wire_optional(getattr(delivery.verified.body, "task_id", MISSING), "")
        body_task_id = str(raw_tid or "").strip()
        if kind in {"task.result", "task.question", "person.notify", "credential.form.request", "tool.setup.request"}:
            await enforce_inbound_topology_on_gateway(
                verified=delivery.verified,
                kind=kind,
                task_id=body_task_id or None,
                team_view_tasks=self._team_view_tasks,
                is_gateway_request=lambda tid: self._requests.get_by_task_id(tid) is not None,
                is_registered_scheduled_target=lambda ref, conv: (
                    self._projection.is_registered_scheduled_target(
                        delivery_ref=ref,
                        conversation_id=conv,
                    )
                    if hasattr(self._projection, "is_registered_scheduled_target")
                    else False
                ),
                logger=self._logger,
            )
        if kind == "task.result":
            return await self._handle_task_result(delivery)
        if kind == "task.question":
            return await self._handle_task_question(delivery)
        if kind == "person.notify":
            return await self._handle_person_notify(delivery)
        if kind == "credential.form.request":
            return await self._handle_credential_form_request(delivery)
        if kind == "tool.setup.request":
            return await self._handle_tool_setup_request(delivery)
        if kind == "access.review":
            return await self._handle_access_review(delivery)
        if kind == "task.report":
            report_task_id = body_task_id
            if report_task_id:
                await self._enforce_team_view_holder(
                    verified=delivery.verified,
                    kind="task.report",
                    task_id=report_task_id,
                    known_request_exists=self._requests.get_by_task_id(report_task_id) is not None,
                )
        self._logger.warning(
            "Gateway edge receiver refused unsupported protocol 1 kind on this step. "
            "event=gateway_edge_unsupported_kind kind=%s message_id=%s",
            kind,
            delivery.verified.frame.message_id,
        )
        raise DeliveryRefused("edge_not_allowed")

    @staticmethod
    def _team_view_entry_matches_issuer(
        entry: VerifiedTeamViewTask,
        issuer_agent: Optional[str],
        *,
        allow_requester: bool = False,
    ) -> bool:
        if not issuer_agent:
            return False
        if entry.holder == issuer_agent:
            return True
        if allow_requester and entry.requester == issuer_agent:
            return True
        return False

    async def _lookup_team_view_entry(
        self,
        task_id: str,
        *,
        issuer_agent: Optional[str],
        custody_token: Optional[int],
        check_token: bool,
        allow_omitted_custody_token: bool,
        allow_requester: bool = False,
    ) -> Optional[VerifiedTeamViewTask]:
        """Read ``UA1_TEAM_VIEW_<team>`` for ``task_id``; refresh directly on cache miss or mismatch."""

        if self._team_view_tasks is None or not task_id:
            return None
        entry = await self._team_view_tasks.lookup_task(task_id, refresh=False)
        if entry is None:
            return None
        holder_mismatch = not self._team_view_entry_matches_issuer(
            entry,
            issuer_agent,
            allow_requester=allow_requester,
        )
        token_mismatch = False
        if check_token and entry.custody_token is not None:
            if custody_token is None:
                token_mismatch = not allow_omitted_custody_token
            else:
                token_mismatch = int(custody_token) != entry.custody_token
        if holder_mismatch or token_mismatch:
            entry = await self._team_view_tasks.lookup_task(task_id, refresh=True)
        return entry

    def _team_view_active(self) -> bool:
        return self._team_view_tasks is not None and self._team_view_tasks.is_connected

    async def _enforce_team_view_holder(
        self,
        *,
        verified: VerifiedFrame,
        kind: str,
        task_id: Optional[str],
        known_request_exists: bool,
        custody_token: Optional[int] = None,
        check_token: bool = False,
        allow_omitted_custody_token: bool = False,
        allow_requester: bool = False,
    ) -> Optional[VerifiedTeamViewTask]:
        """Enforce ``UA1_TEAM_VIEW_<team>`` holder and optional ``custody_token`` invariants (A3)."""

        if not self._team_view_active():
            return None
        _, is_team_services, _ = _sender_role_flags(verified)
        if is_team_services:
            return None
        issuer_agent = _issuer_agent_id(verified)
        entry = (
            await self._lookup_team_view_entry(
                task_id,
                issuer_agent=issuer_agent,
                custody_token=custody_token,
                check_token=check_token,
                allow_omitted_custody_token=allow_omitted_custody_token,
                allow_requester=allow_requester,
            )
            if task_id
            else None
        )
        if entry is not None:
            if not self._team_view_entry_matches_issuer(
                entry,
                issuer_agent,
                allow_requester=allow_requester,
            ):
                self._logger.warning(
                    "Gateway refused protocol 1 %s because sender is not the task's UA1_TEAM_VIEW holder. "
                    "event=gateway_edge_holder_refused kind=%s task_id=%s message_id=%s "
                    "issuer_runtime=%s issuer_agent=%s expected_holder=%s expected_requester=%s reason=not_holder",
                    kind,
                    kind,
                    task_id or "-",
                    verified.frame.message_id,
                    verified.frame.issuer.runtime,
                    issuer_agent or "-",
                    entry.holder or "-",
                    entry.requester or "-",
                )
                raise DeliveryRefused(
                    "not_holder",
                    task_id=task_id or None,
                    current_custody_token=entry.custody_token,
                )
            if check_token and entry.custody_token is not None:
                if custody_token is None:
                    if not allow_omitted_custody_token:
                        self._logger.warning(
                            "Gateway refused protocol 1 %s missing custody_token against UA1_TEAM_VIEW entry. "
                            "event=gateway_edge_holder_refused kind=%s task_id=%s message_id=%s "
                            "issuer_runtime=%s issuer_agent=%s expected_custody_token=%d reason=stale_custody",
                            kind,
                            kind,
                            task_id or "-",
                            verified.frame.message_id,
                            verified.frame.issuer.runtime,
                            issuer_agent,
                            entry.custody_token,
                        )
                        raise DeliveryRefused(
                            "stale_custody",
                            task_id=task_id or None,
                            current_custody_token=entry.custody_token,
                        )
                elif int(custody_token) != entry.custody_token:
                    self._logger.warning(
                        "Gateway refused protocol 1 %s with stale custody_token against UA1_TEAM_VIEW entry. "
                        "event=gateway_edge_holder_refused kind=%s task_id=%s message_id=%s "
                        "issuer_runtime=%s issuer_agent=%s sent_custody_token=%d "
                        "expected_custody_token=%d reason=stale_custody",
                        kind,
                        kind,
                        task_id or "-",
                        verified.frame.message_id,
                        verified.frame.issuer.runtime,
                        issuer_agent,
                        int(custody_token),
                        entry.custody_token,
                    )
                    raise DeliveryRefused(
                        "stale_custody",
                        task_id=task_id or None,
                        current_custody_token=entry.custody_token,
                    )
            return entry

        if known_request_exists:
            self._logger.warning(
                "Gateway refused protocol 1 %s for a gateway request with no active UA1_TEAM_VIEW holder entry. "
                "event=gateway_edge_holder_refused kind=%s task_id=%s message_id=%s "
                "issuer_runtime=%s issuer_agent=%s expected_holder=- reason=not_holder",
                kind,
                kind,
                task_id or "-",
                verified.frame.message_id,
                verified.frame.issuer.runtime,
                issuer_agent or "-",
            )
            raise DeliveryRefused("not_holder", task_id=task_id or None)
        return None

    @staticmethod
    def _delivery_key(delivery: DurableDelivery) -> tuple[str, str, str, int, str]:
        admission = delivery.admission
        return (
            admission.receiver_scope,
            admission.installation,
            admission.runtime,
            admission.membership_epoch,
            admission.message_id,
        )

    def _record_delivered_replay(
        self,
        delivery: DurableDelivery,
        *,
        task_id: str,
        delivery_ref: Optional[str],
    ) -> ReplayStatus:
        """Persist replay after successful user delivery; never trigger redelivery spam on write failure (C27)."""

        key = self._delivery_key(delivery)
        try:
            status = self._replay_ledger.record_standalone(delivery.admission)
        except Exception as exc:  # noqa: BLE001 - user delivery already succeeded; log and ack
            if len(self._delivered_unrecorded) >= _MAX_UNRECORDED_DELIVERIES:
                oldest = next(iter(self._delivered_unrecorded))
                self._delivered_unrecorded.pop(oldest, None)
            self._delivered_unrecorded[key] = None
            self._logger.error(
                "Gateway delivered protocol 1 %s but failed to write its replay record; "
                "acknowledging to prevent duplicate delivery to the person. "
                "event=gateway_edge_replay_write_failed kind=%s task_id=%s message_id=%s delivery_ref=%s error=%s",
                delivery.verified.frame.kind,
                delivery.verified.frame.kind,
                task_id or "-",
                delivery.verified.frame.message_id,
                delivery_ref or "-",
                exc,
            )
            return ReplayStatus.NEW
        self._delivered_unrecorded.pop(key, None)
        self._delivered_admin_targets.pop(key, None)
        return status

    def _authority_context(
        self,
        verified: VerifiedFrame,
        *,
        kind: str,
        task_id: Optional[str],
    ) -> tuple[Optional[str], Optional[str]]:
        """Extract verified ``(canonical_user_id, root_task_id)`` from ``verified.authority`` (C53).

        When a verified authority token names a person via ``person_ref``, resolve it to
        ``canonical_user_id`` through the gateway's people directory and refuse delivery
        if unknown so cross-person notices cannot bypass owner binding even when
        ``gateway_requests`` has no row for ``task_id``.
        """

        authority = verified.authority
        if authority is None:
            return None, None
        token = authority.token
        root_task_id: Optional[str] = None
        bound_to = getattr(token, "bound_to", None)
        if getattr(bound_to, "type", None) == "root_task":
            raw_root = getattr(bound_to, "id", None)
            if isinstance(raw_root, str) and raw_root.strip():
                root_task_id = raw_root.strip()
        raw_person = getattr(token, "person", None)
        if not isinstance(raw_person, str) or not raw_person.strip():
            return None, root_task_id
        person_ref = raw_person.strip()
        resolved_person = (
            self._person_id_resolver(person_ref)
            if self._person_id_resolver is not None
            else None
        )
        if not resolved_person or not resolved_person.strip():
            self._logger.warning(
                "Gateway refused protocol 1 %s because its verified authority token named an unknown person_ref. "
                "event=gateway_edge_authority_person_unknown kind=%s task_id=%s root_task_id=%s "
                "message_id=%s person_ref=%s",
                kind,
                kind,
                task_id or "-",
                root_task_id or "-",
                verified.frame.message_id,
                person_ref,
            )
            raise DeliveryRefused("task_unknown", task_id=task_id or None)
        return resolved_person.strip(), root_task_id

    def _resolve_delivery_or_refuse(
        self,
        *,
        kind: str,
        delivery_ref: Optional[str],
        task_id: Optional[str],
        conversation_id: Optional[str],
        message_id: str,
        require_request_session_match: bool = True,
        person_id: Optional[str] = None,
        root_task_id: Optional[str] = None,
        request_record_override: Optional[RequestRecord] = None,
        use_request_record_override: bool = False,
        scheduled_targets_only: bool = False,
        refusal_reason: DeliveryRefusalReason = "task_unknown",
    ) -> ResolvedProtocol1Delivery:
        if use_request_record_override:
            request_record = request_record_override
        else:
            request_record = self._requests.get_by_task_id(task_id) if task_id else None
            if request_record is None and root_task_id and root_task_id != task_id:
                request_record = self._requests.get_by_task_id(root_task_id)
        try:
            return self._projection.resolve_protocol1_delivery(
                delivery_ref=delivery_ref,
                task_id=task_id or None,
                conversation_id=conversation_id,
                request_record=request_record,
                person_id=person_id,
                message_id=message_id,
                require_request_session_match=require_request_session_match,
                scheduled_targets_only=scheduled_targets_only,
                allow_default_target_routing=kind in {"task.result", "task.question"},
            )
        except (UnknownDeliveryRefError, DeliveryPersonMismatch) as exc:
            self._logger.warning(
                "Gateway refused protocol 1 %s because its delivery reference could not be resolved safely. "
                "event=gateway_edge_delivery_refused kind=%s task_id=%s message_id=%s delivery_ref=%s error=%s",
                kind,
                kind,
                task_id or "-",
                message_id,
                delivery_ref or "-",
                exc,
            )
            raise DeliveryRefused(refusal_reason, task_id=task_id or None) from exc

    async def _download_and_stage_blob_attachments(
        self,
        raw_items: Any,
        *,
        person_id: Optional[str],
        frame_kind: str,
        task_id: str,
        message_id: str,
    ) -> list[UserNotificationAttachment]:
        if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)) or not raw_items:
            return []
        if self._blob_store is None:
            self._logger.warning(
                "Gateway refused protocol 1 %s carrying blob attachments because UA1_BLOBS is not configured. "
                "event=gateway_edge_blob_store_unavailable kind=%s task_id=%s message_id=%s",
                frame_kind,
                frame_kind,
                task_id or "-",
                message_id,
            )
            raise DeliveryRefused("task_unknown", task_id=task_id or None)
        if self._outbound_attachment_stager is None:
            self._logger.error(
                "Gateway cannot stage protocol 1 %s blob attachments because outbound_attachment_stager is not configured. "
                "event=gateway_edge_attachment_stager_unavailable kind=%s task_id=%s message_id=%s",
                frame_kind,
                frame_kind,
                task_id or "-",
                message_id,
            )
            raise RuntimeError(
                f"Gateway cannot stage protocol 1 {frame_kind} blob attachments without an outbound_attachment_stager."
            )
        staged: list[UserNotificationAttachment] = []
        for item in raw_items:
            if not isinstance(item, Mapping):
                continue
            blob = item.get("blob")
            if not isinstance(blob, Mapping):
                raise DeliveryRefused("task_unknown", task_id=task_id or None)
            try:
                data = await fetch_verified_blob(
                    self._blob_store,
                    blob,
                    max_bytes=MAX_OUTGOING_BLOB_BYTES,
                )
            except (BlobCorrupted, BlobTooLarge, BlobDeleted, BlobNotFound) as exc:
                self._logger.warning(
                    "Gateway refused protocol 1 %s because an attachment blob failed verification. "
                    "event=gateway_edge_blob_refused kind=%s task_id=%s message_id=%s sha256=%s error=%s",
                    frame_kind,
                    frame_kind,
                    task_id or "-",
                    message_id,
                    blob.get("sha256", "-"),
                    exc,
                )
                raise DeliveryRefused("task_unknown", task_id=task_id or None) from exc
            staged_item = await asyncio.to_thread(
                self._outbound_attachment_stager,
                data,
                filename=blob.get("name"),
                content_type=blob.get("media_type"),
                kind=str(item.get("kind") or "auto"),
                caption=item.get("caption"),
                person_id=person_id,
            )
            staged.append(staged_item)
        return staged

    async def _resolve_result_blobs(
        self,
        body: TaskResultBody,
        *,
        person_id: Optional[str],
        task_id: str,
        message_id: str,
    ) -> tuple[Optional[str], list[UserNotificationAttachment]]:
        outcome = body.outcome
        if not isinstance(outcome, (TaskResultBodyOutcomeCompleted, TaskResultBodyOutcomePartial)):
            return None, []
        answer_text_override: Optional[str] = None
        answer = outcome.answer
        if isinstance(answer, AnswerFile):
            text_file = wire_dump(answer.text_file)
            if self._blob_store is None:
                self._logger.warning(
                    "Gateway refused protocol 1 task.result file answer because UA1_BLOBS or text_file is missing. "
                    "event=gateway_edge_blob_store_unavailable kind=task.result task_id=%s message_id=%s",
                    task_id or "-",
                    message_id,
                )
                raise DeliveryRefused("task_unknown", task_id=task_id or None)
            try:
                answer_text_override = await decode_long_text_blob(self._blob_store, text_file)
            except (BlobCorrupted, BlobTooLarge, BlobDeleted, BlobNotFound) as exc:
                self._logger.warning(
                    "Gateway refused protocol 1 task.result because its answer text_file blob failed verification. "
                    "event=gateway_edge_blob_refused kind=task.result task_id=%s message_id=%s sha256=%s error=%s",
                    task_id or "-",
                    message_id,
                    text_file.get("sha256", "-"),
                    exc,
                )
                raise DeliveryRefused("task_unknown", task_id=task_id or None) from exc
        raw_artifacts = wire_optional(outcome.artifacts)
        staged_artifacts = await self._download_and_stage_blob_attachments(
            [wire_dump(item) for item in raw_artifacts] if raw_artifacts is not None else None,
            person_id=person_id,
            frame_kind="task.result",
            task_id=task_id,
            message_id=message_id,
        )
        return answer_text_override, staged_artifacts

    async def _handle_task_result(self, delivery: DurableDelivery) -> ReplayStatus:
        verified = delivery.verified
        if not isinstance(verified.body, TaskResultBody):
            raise DeliveryRefused("task_unknown")
        typed_body = verified.body
        task_id = typed_body.task_id
        delivery_ref = (
            typed_body.delivery_ref
            if typed_body.delivery_ref is not MISSING and typed_body.delivery_ref
            else None
        )
        async with self._task_result_locks.lock(task_id):
            if self._delivery_key(delivery) in self._delivered_unrecorded:
                return self._record_delivered_replay(delivery, task_id=task_id, delivery_ref=delivery_ref)

            is_lead, is_team_services, _ = _sender_role_flags(verified)
            request_record = self._requests.get_by_task_id(task_id) if task_id else None
            if not (is_lead or is_team_services) and request_record is not None:
                self._logger.warning(
                    "Gateway refused protocol 1 task.result for a gateway-originated request from non-lead sender. "
                    "event=gateway_edge_result_not_holder task_id=%s message_id=%s issuer_runtime=%s issuer_agent=%s",
                    task_id or "-",
                    verified.frame.message_id,
                    verified.frame.issuer.runtime,
                    verified.frame.issuer.agent or "-",
                )
                raise DeliveryRefused("not_holder", task_id=task_id or None)
            outcome_state = typed_body.outcome.state
            raw_token = wire_optional(getattr(typed_body.outcome, "custody_token", MISSING))
            outcome_token = int(raw_token) if isinstance(raw_token, int) else None
            view_entry = await self._enforce_team_view_holder(
                verified=verified,
                kind="task.result",
                task_id=task_id or None,
                known_request_exists=request_record is not None,
                custody_token=outcome_token,
                check_token=True,
                allow_omitted_custody_token=(outcome_state == "rejected"),
            )
            if self._team_view_active() and not is_team_services and view_entry is None:
                scheduled_targets_only = True
            else:
                scheduled_targets_only = not (is_lead or is_team_services)

            conversation_id = (
                typed_body.conversation_id
                if typed_body.conversation_id is not MISSING and typed_body.conversation_id
                else None
            )
            resolved = self._resolve_delivery_or_refuse(
                kind="task.result",
                delivery_ref=delivery_ref,
                task_id=task_id or None,
                conversation_id=conversation_id,
                message_id=verified.frame.message_id,
                scheduled_targets_only=scheduled_targets_only,
                refusal_reason="not_holder" if scheduled_targets_only else "task_unknown",
            )
            terminal_check_required = (
                request_record is not None
                and bool(task_id)
                and outcome_state in _TERMINAL_RESULT_OUTCOME_STATES
            )
            # C13: Fast read-only check before staging blob attachments so a different-message
            # duplicate for an already-answered root task leaves zero staged files behind.
            if terminal_check_required:
                existing_msg_id = await asyncio.to_thread(
                    self._requests.get_terminal_result_message_id,
                    active_task_id=task_id,
                )
                if existing_msg_id is not None and existing_msg_id != verified.frame.message_id:
                    self._logger.info(
                        "Gateway suppressed duplicate terminal protocol 1 task.result for an already-answered root task. "
                        "event=gateway_edge_duplicate_terminal_result_suppressed task_id=%s message_id=%s "
                        "answered_message_id=%s outcome_state=%s",
                        task_id,
                        verified.frame.message_id,
                        existing_msg_id,
                        outcome_state,
                    )
                    self._record_delivered_replay(delivery, task_id=task_id, delivery_ref=delivery_ref)
                    return ReplayStatus.DUPLICATE
            answer_text_override, staged_artifacts = await self._resolve_result_blobs(
                typed_body,
                person_id=resolved.owner_canonical_user_id,
                task_id=task_id,
                message_id=verified.frame.message_id,
            )
            # C01/C13/C16: Atomically claim the one durable terminal task.result marker for this
            # root task before handing the envelope to manager_client (never reusing status/run_state,
            # which other flows overwrite). Claiming with the same message_id is idempotent so a
            # failed handle_response or crash before _record_delivered_replay retries on JetStream
            # redelivery without losing the answer (at worst re-rendering once if a crash occurs after
            # display and before replay recording), while any different-message terminal result is
            # always suppressed across >6s team_services outages or restarts.
            if terminal_check_required:
                claimed, existing_msg_id = await asyncio.to_thread(
                    self._requests.claim_terminal_result_delivery,
                    active_task_id=task_id,
                    message_id=verified.frame.message_id,
                    answered_at=format_timestamp(self._clock()),
                )
                if not claimed:
                    self._logger.info(
                        "Gateway suppressed duplicate terminal protocol 1 task.result for an already-answered root task. "
                        "event=gateway_edge_duplicate_terminal_result_suppressed task_id=%s message_id=%s "
                        "answered_message_id=%s outcome_state=%s",
                        task_id,
                        verified.frame.message_id,
                        existing_msg_id or "-",
                        outcome_state,
                    )
                    self._record_delivered_replay(delivery, task_id=task_id, delivery_ref=delivery_ref)
                    return ReplayStatus.DUPLICATE
            envelope = decode_task_result_envelope(
                verified,
                resolved=resolved,
                answer_text_override=answer_text_override,
                attachments=staged_artifacts,
            )
            await self._manager_client.handle_response(envelope)
            return self._record_delivered_replay(delivery, task_id=task_id, delivery_ref=delivery_ref)

    def _active_root_task_id_for_question(
        self,
        *,
        delivery_ref: Optional[str],
        conversation_id: Optional[str],
    ) -> Optional[str]:
        """Resolve an active non-ended root task id on the gateway session named by ``delivery_ref`` (F14)."""

        if not delivery_ref:
            return None
        peek_fn = getattr(self._projection, "peek_session_for_delivery_ref", None)
        if not callable(peek_fn):
            return None
        session = peek_fn(delivery_ref=delivery_ref)
        if session is None:
            return None
        target_conv = conversation_id or session.conversation_id
        running_fn = getattr(self._requests, "running_request", None)
        if callable(running_fn):
            running = running_fn(session_key=session.session_key, conversation_id=target_conv)
            if (
                running is not None
                and getattr(running, "active_task_id", None)
                and not request_task_ended(running)
            ):
                return str(running.active_task_id)
        list_fn = getattr(self._requests, "list_for_session", None)
        if callable(list_fn):
            for rec in list_fn(session.session_key, limit=5):
                if request_task_ended(rec) or not getattr(rec, "active_task_id", None):
                    continue
                if target_conv and rec.conversation_id and rec.conversation_id != target_conv:
                    continue
                return str(rec.active_task_id)
        return None

    async def _handle_task_question(self, delivery: DurableDelivery) -> ReplayStatus:
        verified = delivery.verified
        if not isinstance(verified.body, TaskQuestionBody):
            raise DeliveryRefused("task_unknown")
        typed_body = verified.body
        task_id = typed_body.task_id
        delivery_ref = (
            typed_body.delivery_ref
            if typed_body.delivery_ref is not MISSING and typed_body.delivery_ref
            else None
        )
        if self._delivery_key(delivery) in self._delivered_unrecorded:
            return self._record_delivered_replay(delivery, task_id=task_id, delivery_ref=delivery_ref)

        is_lead, _, _ = _sender_role_flags(verified)
        if not is_lead:
            self._logger.warning(
                "Gateway refused protocol 1 task.question from non-lead sender to prevent unauthorized "
                "question injection and root_task authority minting. "
                "event=gateway_edge_question_not_holder task_id=%s message_id=%s issuer_runtime=%s issuer_agent=%s",
                task_id or "-",
                verified.frame.message_id,
                verified.frame.issuer.runtime,
                verified.frame.issuer.agent or "-",
            )
            raise DeliveryRefused("not_holder", task_id=task_id or None)

        conversation_id = (
            typed_body.conversation_id
            if typed_body.conversation_id is not MISSING and typed_body.conversation_id
            else None
        )
        _, auth_root_task_id = self._authority_context(
            verified,
            kind="task.question",
            task_id=task_id or None,
        )
        view_entry: Optional[VerifiedTeamViewTask] = None
        if auth_root_task_id:
            view_entry = await self._enforce_team_view_holder(
                verified=verified,
                kind="task.question",
                task_id=auth_root_task_id,
                known_request_exists=self._requests.get_by_task_id(auth_root_task_id) is not None,
            )
        if view_entry is None:
            request_record = self._requests.get_by_task_id(task_id) if task_id else None
            view_entry = await self._enforce_team_view_holder(
                verified=verified,
                kind="task.question",
                task_id=task_id or None,
                known_request_exists=request_record is not None,
            )
        if self._team_view_active() and view_entry is None and delivery_ref:
            # F14: During a worker blocking escalation, TeamLead admits a synthetic escalation turn
            # (no UA1_TEAM_VIEW entry for task_id). Verify the lead holds the session's active root task.
            active_root_id = self._active_root_task_id_for_question(
                delivery_ref=delivery_ref,
                conversation_id=conversation_id,
            )
            if active_root_id and active_root_id != task_id:
                view_entry = await self._enforce_team_view_holder(
                    verified=verified,
                    kind="task.question",
                    task_id=active_root_id,
                    known_request_exists=True,
                )
        scheduled_targets_only = self._team_view_active() and view_entry is None

        resolved = self._resolve_delivery_or_refuse(
            kind="task.question",
            delivery_ref=delivery_ref,
            task_id=task_id or None,
            conversation_id=conversation_id,
            message_id=verified.frame.message_id,
            scheduled_targets_only=scheduled_targets_only,
            refusal_reason="not_holder" if scheduled_targets_only else "task_unknown",
        )
        envelope = decode_task_question_envelope(verified, resolved=resolved)
        await self._manager_client.handle_response(envelope)
        return self._record_delivered_replay(delivery, task_id=task_id, delivery_ref=delivery_ref)

    async def _record_admin_notify_no_target(
        self,
        delivery: DurableDelivery,
        *,
        body: PersonNotifyBody,
        task_id: str,
    ) -> ReplayStatus:
        """Handle an administrator notice on an edge with no admin session without retrying to DLQ (C36)."""

        notice_id = body.notice_id or delivery.verified.frame.message_id
        edge_id = str(delivery.verified.frame.audience.id or self.primary_edge)
        event = AdminNotifyNoTarget(
            team_id=self.team_id,
            edge_id=edge_id,
            notice_id=notice_id,
            message_id=delivery.verified.frame.message_id,
            reason=_decode_notify_reason(wire_dump(body.reason)),
            text=body.text,
            observed_at_utc=self._clock(),
        )
        self._admin_notify_no_target_events.append(event)
        self._logger.error(
            "Gateway received an administrator person.notify with no resolvable administrator session on "
            "this edge; recording Status event and acknowledging without setting aside. "
            "event=gateway_admin_notify_no_target team=%s edge_id=%s notice_id=%s message_id=%s",
            self.team_id,
            edge_id,
            notice_id,
            delivery.verified.frame.message_id,
        )
        return self._record_delivered_replay(delivery, task_id=task_id, delivery_ref=None)

    async def _deliver_admin_notify(
        self,
        delivery: DurableDelivery,
        *,
        body: PersonNotifyBody,
        task_id: str,
    ) -> ReplayStatus:
        targets = list(self._admin_targets_resolver())
        if not targets:
            return await self._record_admin_notify_no_target(delivery, body=body, task_id=task_id)
        key = self._delivery_key(delivery)
        already_sent = self._delivered_admin_targets.get(key)
        if already_sent is None:
            if len(self._delivered_admin_targets) >= _MAX_UNRECORDED_DELIVERIES:
                oldest = next(iter(self._delivered_admin_targets))
                self._delivered_admin_targets.pop(oldest, None)
            already_sent = set()
            self._delivered_admin_targets[key] = already_sent
        delivery_refs = getattr(self._projection, "_delivery_refs", None)
        raw_attachments = wire_optional(body.attachments)
        staged_attachments = await self._download_and_stage_blob_attachments(
            [wire_dump(item) for item in raw_attachments] if raw_attachments is not None else None,
            person_id=None,
            frame_kind="person.notify",
            task_id=task_id,
            message_id=delivery.verified.frame.message_id,
        )
        for target in targets:
            if target.session_key in already_sent:
                continue
            effective_target = target
            if not target.delivery_ref and delivery_refs is not None and target.session_key:
                effective_target = ResolvedProtocol1Delivery(
                    session_key=target.session_key,
                    session=target.session,
                    delivery_ref=delivery_refs.ref(target.session_key),
                    conversation_id=target.conversation_id,
                    correlation_id=target.correlation_id,
                    scheduled_job_id=target.scheduled_job_id,
                    original_message_id=target.original_message_id,
                    owner_canonical_user_id=target.owner_canonical_user_id,
                    request_record=target.request_record,
                )
            envelope = decode_person_notify_envelope(
                delivery.verified,
                resolved=effective_target,
                attachments=staged_attachments,
            )
            await self._manager_client.handle_response(envelope)
            already_sent.add(target.session_key)
        edge_id = str(delivery.verified.frame.audience.id or self.primary_edge)
        self._clear_admin_notify_no_target(edge_id)
        return self._record_delivered_replay(delivery, task_id=task_id, delivery_ref=None)

    async def _handle_person_notify(self, delivery: DurableDelivery) -> ReplayStatus:
        verified = delivery.verified
        if not isinstance(verified.body, PersonNotifyBody):
            raise DeliveryRefused("task_unknown")
        typed_body = verified.body
        task_id = typed_body.task_id if typed_body.task_id is not MISSING else ""
        delivery_ref = (
            typed_body.recipient.delivery_ref
            if isinstance(typed_body.recipient, RecipientPerson) and typed_body.recipient.delivery_ref
            else None
        )
        if self._delivery_key(delivery) in self._delivered_unrecorded:
            return self._record_delivered_replay(delivery, task_id=task_id, delivery_ref=delivery_ref)
        notice_id = typed_body.notice_id.strip()
        notice_admission: Optional[ReplayAdmission] = None
        if notice_id:
            # C38: Deduplicate person.notify by deterministic notice_id across retried frames
            # (e.g. team_services crash between outbox enqueue and update_after_fire).
            notice_admission = ReplayAdmission(
                receiver_scope=delivery.admission.receiver_scope,
                installation=delivery.admission.installation,
                runtime="notice_dedupe",
                membership_epoch=0,
                message_id=f"person.notify:notice:{notice_id}",
                kind="person.notify.notice",
                frame_digest=delivery.admission.frame_digest,
                idempotency_key=f"person.notify:notice:{notice_id}",
                admitted_at_utc=delivery.admission.admitted_at_utc,
                keep_until_utc=delivery.admission.keep_until_utc,
            )
            if self._replay_ledger.lookup(notice_admission.replay_key) is not None:
                self._logger.info(
                    "Gateway skipped duplicate person.notify with already-delivered notice_id. "
                    "event=gateway_edge_person_notify_duplicate_notice notice_id=%s message_id=%s",
                    notice_id,
                    verified.frame.message_id,
                )
                self._record_delivered_replay(delivery, task_id=task_id, delivery_ref=delivery_ref)
                return ReplayStatus.DUPLICATE
        is_lead, is_team_services, _ = _sender_role_flags(verified)
        if (
            isinstance(typed_body.reason, PersonNotifyBodyReasonCode)
            and typed_body.reason.code == "fixed_reminder"
        ):
            # A5 / C12 (B13): Only team_services may send code-generated fixed_reminder notifications.
            if not is_team_services:
                self._logger.warning(
                    "Gateway refused person.notify(fixed_reminder) from unauthorized non-team_services sender. "
                    "event=gateway_edge_fixed_reminder_sender_refused task_id=%s message_id=%s issuer_runtime=%s",
                    task_id or "-",
                    verified.frame.message_id,
                    verified.frame.issuer.runtime,
                )
                raise DeliveryRefused("edge_not_allowed", task_id=task_id or None)
            if not delivery_ref:
                raise DeliveryRefused("task_unknown", task_id=task_id or None)
        if isinstance(typed_body.recipient, RecipientAdministrators):
            if not (is_team_services or is_lead):
                self._logger.warning(
                    "Gateway refused administrator person.notify from unauthorized sender role. "
                    "event=gateway_edge_admin_notify_not_allowed task_id=%s message_id=%s "
                    "issuer_runtime=%s issuer_agent=%s",
                    task_id or "-",
                    verified.frame.message_id,
                    verified.frame.issuer.runtime,
                    verified.frame.issuer.agent or "-",
                )
                raise DeliveryRefused("edge_not_allowed", task_id=task_id or None)
            if task_id and not is_team_services:
                await self._enforce_team_view_holder(
                    verified=verified,
                    kind="person.notify",
                    task_id=task_id,
                    known_request_exists=self._requests.get_by_task_id(task_id) is not None,
                )
            return await self._deliver_admin_notify(delivery, body=typed_body, task_id=task_id)
        person_id, root_task_id = self._authority_context(
            verified,
            kind="person.notify",
            task_id=task_id or None,
        )
        if verified.authority is not None and task_id and root_task_id and task_id != root_task_id:
            task_req = self._requests.get_by_task_id(task_id)
            if task_req is not None and task_req.owner_canonical_user_id != person_id:
                self._logger.warning(
                    "Gateway refused protocol 1 person.notify whose task_id named another request than its "
                    "verified authority. event=gateway_edge_notify_task_authority_mismatch task_id=%s "
                    "root_task_id=%s person_id=%s request_owner=%s message_id=%s",
                    task_id,
                    root_task_id,
                    person_id or "-",
                    task_req.owner_canonical_user_id or "-",
                    verified.frame.message_id,
                )
                raise DeliveryRefused("task_unknown", task_id=task_id)
        worker_without_person_authority = person_id is None and not (is_lead or is_team_services)
        if worker_without_person_authority and (
            (task_id and self._requests.get_by_task_id(task_id) is not None)
            or (root_task_id and self._requests.get_by_task_id(root_task_id) is not None)
        ):
            self._logger.warning(
                "Gateway refused worker_host person.notify without person-scoped authority referencing a gateway request. "
                "event=gateway_edge_worker_notify_not_holder task_id=%s root_task_id=%s message_id=%s "
                "issuer_runtime=%s issuer_agent=%s",
                task_id or "-",
                root_task_id or "-",
                verified.frame.message_id,
                verified.frame.issuer.runtime,
                verified.frame.issuer.agent or "-",
            )
            raise DeliveryRefused("not_holder", task_id=task_id or root_task_id or None)
        lookup_task_id = task_id or root_task_id or ""
        view_entry: Optional[VerifiedTeamViewTask] = None
        if not is_team_services:
            if is_lead and root_task_id:
                view_entry = await self._enforce_team_view_holder(
                    verified=verified,
                    kind="person.notify",
                    task_id=root_task_id,
                    known_request_exists=self._requests.get_by_task_id(root_task_id) is not None,
                )
                if view_entry is None and task_id and task_id != root_task_id:
                    view_entry = await self._enforce_team_view_holder(
                        verified=verified,
                        kind="person.notify",
                        task_id=task_id,
                        known_request_exists=self._requests.get_by_task_id(task_id) is not None,
                        allow_requester=True,
                    )
            elif lookup_task_id:
                view_entry = await self._enforce_team_view_holder(
                    verified=verified,
                    kind="person.notify",
                    task_id=lookup_task_id,
                    known_request_exists=self._requests.get_by_task_id(lookup_task_id) is not None,
                )
        restrict_scheduled_only = worker_without_person_authority or (
            self._team_view_active()
            and not is_team_services
            and bool(lookup_task_id)
            and view_entry is None
        )
        raw_conv = wire_optional(typed_body.conversation_id)
        resolved = self._resolve_delivery_or_refuse(
            kind="person.notify",
            delivery_ref=delivery_ref,
            task_id=task_id or None,
            conversation_id=str(raw_conv) if isinstance(raw_conv, str) and raw_conv else None,
            message_id=verified.frame.message_id,
            require_request_session_match=False,
            person_id=person_id,
            root_task_id=root_task_id,
            scheduled_targets_only=restrict_scheduled_only,
            refusal_reason="not_holder" if restrict_scheduled_only else "task_unknown",
        )
        raw_attachments = wire_optional(typed_body.attachments)
        staged_attachments = await self._download_and_stage_blob_attachments(
            [wire_dump(item) for item in raw_attachments] if raw_attachments is not None else None,
            person_id=resolved.owner_canonical_user_id,
            frame_kind="person.notify",
            task_id=task_id,
            message_id=verified.frame.message_id,
        )
        envelope = decode_person_notify_envelope(
            verified,
            resolved=resolved,
            attachments=staged_attachments,
        )
        await self._manager_client.handle_response(envelope)
        if notice_admission is not None:
            self._replay_ledger.record_standalone(notice_admission)
        return self._record_delivered_replay(delivery, task_id=task_id, delivery_ref=delivery_ref)

    def _verify_lead_person_request(
        self,
        verified: VerifiedFrame,
        *,
        kind: str,
        task_id: str,
        root_task_id: str,
    ) -> tuple[str, Optional[RequestRecord]]:
        """Require a live ``lead_host`` lead sender and a person-bound ``root_task`` authority token (A3, F3)."""

        is_lead, _, _ = _sender_role_flags(verified)
        if not is_lead:
            self._logger.warning(
                "Gateway refused protocol 1 %s from non-lead sender. "
                "event=gateway_edge_lead_request_not_holder kind=%s task_id=%s root_task_id=%s "
                "message_id=%s issuer_runtime=%s issuer_agent=%s",
                kind,
                kind,
                task_id or "-",
                root_task_id or "-",
                verified.frame.message_id,
                verified.frame.issuer.runtime,
                verified.frame.issuer.agent or "-",
            )
            raise DeliveryRefused("not_holder", task_id=task_id or None)
        person_id, authority_root_task_id = self._authority_context(
            verified,
            kind=kind,
            task_id=task_id or None,
        )
        if (
            verified.authority is None
            or not person_id
            or not authority_root_task_id
            or not root_task_id
            or authority_root_task_id != root_task_id
        ):
            self._logger.warning(
                "Gateway refused protocol 1 %s without a matching person-scoped root_task authority token. "
                "event=gateway_edge_lead_request_authority_invalid kind=%s task_id=%s root_task_id=%s "
                "authority_root_task_id=%s person_id=%s message_id=%s",
                kind,
                kind,
                task_id or "-",
                root_task_id or "-",
                authority_root_task_id or "-",
                person_id or "-",
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=task_id or None)
        root_record = self._requests.get_by_task_id(root_task_id) if root_task_id else None
        if root_record is not None and root_record.owner_canonical_user_id and root_record.owner_canonical_user_id != person_id:
            self._logger.warning(
                "Gateway refused protocol 1 %s whose root_task_id named another person's request. "
                "event=gateway_edge_lead_request_owner_mismatch kind=%s task_id=%s root_task_id=%s "
                "person_id=%s request_owner=%s message_id=%s",
                kind,
                kind,
                task_id or "-",
                root_task_id,
                person_id,
                root_record.owner_canonical_user_id,
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=task_id or None)
        if task_id and task_id != root_task_id:
            task_req = self._requests.get_by_task_id(task_id)
            if task_req is not None:
                same_as_root = root_record is not None and task_req.correlation_id == root_record.correlation_id
                is_delegated_setup_wait = (
                    task_req.correlation_id == f"{_DELEGATED_SETUP_CORR_PREFIX}{task_id}"
                    and (not task_req.owner_canonical_user_id or task_req.owner_canonical_user_id == person_id)
                    and (root_record is None or task_req.session_key == root_record.session_key)
                )
                if not same_as_root and not is_delegated_setup_wait:
                    self._logger.warning(
                        "Gateway refused protocol 1 %s whose task_id targeted a separate gateway request (F3). "
                        "event=gateway_edge_lead_request_sibling_root_refused kind=%s task_id=%s root_task_id=%s "
                        "person_id=%s target_correlation_id=%s message_id=%s",
                        kind,
                        kind,
                        task_id,
                        root_task_id,
                        person_id,
                        task_req.correlation_id,
                        verified.frame.message_id,
                    )
                    raise DeliveryRefused("not_holder", task_id=task_id)
        return person_id, root_record

    async def _resolve_template_variant_blob(
        self,
        body: CredentialFormRequestBody,
        *,
        task_id: str,
        message_id: str,
    ) -> Optional[dict[str, Any]]:
        raw_variant = wire_optional(body.template_variant)
        if raw_variant is None:
            return None
        template_blob = wire_dump(raw_variant.template)
        if self._blob_store is None:
            self._logger.warning(
                "Gateway refused protocol 1 credential.form.request with template_variant because UA1_BLOBS is missing. "
                "event=gateway_edge_blob_store_unavailable kind=credential.form.request task_id=%s message_id=%s",
                task_id or "-",
                message_id,
            )
            raise DeliveryRefused("task_unknown", task_id=task_id or None)
        try:
            return await decode_template_variant_blob(self._blob_store, template_blob)
        except (BlobCorrupted, BlobTooLarge, BlobDeleted, BlobNotFound, ValueError) as exc:
            self._logger.warning(
                "Gateway refused protocol 1 credential.form.request because its template_variant blob failed verification. "
                "event=gateway_edge_blob_refused kind=credential.form.request task_id=%s message_id=%s "
                "sha256=%s error=%s",
                task_id or "-",
                message_id,
                template_blob.get("sha256", "-"),
                exc,
            )
            raise DeliveryRefused("task_unknown", task_id=task_id or None) from exc

    async def _handle_credential_form_request(self, delivery: DurableDelivery) -> ReplayStatus:
        verified = delivery.verified
        if not isinstance(verified.body, CredentialFormRequestBody):
            raise DeliveryRefused("task_unknown")
        typed_body = verified.body
        task_id = typed_body.task_id.strip()
        root_task_id = typed_body.root_task_id.strip()
        delivery_ref = (
            typed_body.delivery_ref.strip() or None
            if typed_body.delivery_ref is not MISSING
            else None
        )
        if self._delivery_key(delivery) in self._delivered_unrecorded:
            return self._record_delivered_replay(delivery, task_id=task_id, delivery_ref=delivery_ref)

        person_id, root_record = self._verify_lead_person_request(
            verified,
            kind="credential.form.request",
            task_id=task_id,
            root_task_id=root_task_id,
        )
        root_entry = await self._enforce_team_view_holder(
            verified=verified,
            kind="credential.form.request",
            task_id=root_task_id or task_id or None,
            known_request_exists=root_record is not None,
        )
        if root_entry is None and task_id and task_id != root_task_id:
            root_entry = await self._enforce_team_view_holder(
                verified=verified,
                kind="credential.form.request",
                task_id=task_id,
                known_request_exists=self._requests.get_by_task_id(task_id) is not None,
                allow_requester=True,
            )
        if root_record is not None and request_task_ended(root_record):
            self._logger.warning(
                "Gateway refused protocol 1 credential.form.request because its root task already ended (F4). "
                "event=gateway_edge_lead_request_root_closed kind=credential.form.request task_id=%s "
                "root_task_id=%s correlation_id=%s status=%s run_state=%s message_id=%s",
                task_id or "-",
                root_task_id or "-",
                root_record.correlation_id,
                root_record.status,
                root_record.run_state or "-",
                verified.frame.message_id,
            )
            raise DeliveryRefused("task_closed", task_id=task_id or None)
        scheduled_targets_only = self._team_view_active() and root_entry is None
        resolved = self._resolve_delivery_or_refuse(
            kind="credential.form.request",
            delivery_ref=delivery_ref,
            task_id=task_id or None,
            conversation_id=None,
            message_id=verified.frame.message_id,
            require_request_session_match=True,
            person_id=person_id,
            root_task_id=root_task_id or None,
            request_record_override=root_record,
            use_request_record_override=True,
            scheduled_targets_only=scheduled_targets_only,
            refusal_reason="not_holder" if scheduled_targets_only else "task_unknown",
        )
        template_dict = await self._resolve_template_variant_blob(
            typed_body,
            task_id=task_id,
            message_id=verified.frame.message_id,
        )
        try:
            envelope = decode_credential_form_request_envelope(
                verified,
                resolved=resolved,
                template_variant_template=template_dict,
            )
        except ValueError as exc:
            self._logger.warning(
                "Gateway refused protocol 1 credential.form.request because its body could not be decoded. "
                "event=gateway_edge_form_decode_refused task_id=%s message_id=%s error=%s",
                task_id or "-",
                verified.frame.message_id,
                exc,
            )
            raise DeliveryRefused("task_unknown", task_id=task_id or None) from exc
        await self._manager_client.handle_response(envelope)
        return self._record_delivered_replay(delivery, task_id=task_id, delivery_ref=delivery_ref)

    def _existing_tool_setup_correlation(
        self,
        *,
        task_id: str,
        session_key: Optional[str],
        person_id: Optional[str],
    ) -> Optional[str]:
        """Return the correlation id already recorded on a prior ``ToolSetupRecord`` for ``task_id`` in the same session/person."""

        repo = self._tool_setup_repository
        if repo is None or not task_id:
            return None
        records = repo.list_tool_setups(parent_task_id=task_id)
        for rec in reversed(records):
            corr = str(getattr(rec, "correlation_id", "") or "").strip()
            if not corr:
                continue
            if session_key and getattr(rec, "session_key", None) != session_key:
                continue
            if person_id and getattr(rec, "person_id", None) != person_id:
                continue
            return corr
        return None

    def _correlation_for_tool_setup_request(
        self,
        *,
        task_id: str,
        root_task_id: str,
        root_record: Optional[RequestRecord],
        resolved: ResolvedProtocol1Delivery,
        person_id: Optional[str] = None,
    ) -> Optional[str]:
        """Choose correlation id for ``tool.setup.request`` while keeping root-request lineage (C05, C13, F2).

        For a delegated/escalated subtask (``task_id != root_task_id``):
        - If ``task_id`` already has a matching gateway request record (same as ``root_record`` or an
          existing ``p1_setup:<task_id>`` delegated wait for a sibling page), reuse its correlation id.
        - Else if ``task_id`` already opened a ``ToolSetupRecord`` in this session/person (for example,
          during an earlier clarification-answer turn on ``root_record.correlation_id``), reuse that
          recorded correlation id so one task's setup pages never split across two correlations.
        - Else if ``root_record`` is active and has an open reply wait for ``(root_record.correlation_id, task_id)``
          (such as an active clarification answer turn), route to ``root_record.correlation_id``.
        - Otherwise use ``p1_setup:<task_id>`` so ``ToolSetupHandoffs._admit_delegated_request``
          admits the escalated subtask cleanly without colliding with the root request's wait.
        Ended root tasks are refused before this helper runs (F4).
        """

        if task_id and task_id != root_task_id:
            task_record = self._requests.get_by_task_id(task_id)
            if task_record is not None:
                return task_record.correlation_id
            existing_setup_corr = self._existing_tool_setup_correlation(
                task_id=task_id,
                session_key=resolved.session_key,
                person_id=person_id,
            )
            if existing_setup_corr is not None:
                return existing_setup_corr
            if root_record is not None:
                has_wait = getattr(self._manager_client, "has_reply_wait", None)
                if callable(has_wait) and has_wait(root_record.correlation_id, task_id=task_id):
                    return root_record.correlation_id
            return f"{_DELEGATED_SETUP_CORR_PREFIX}{task_id}"
        if root_record is not None:
            return root_record.correlation_id
        if resolved.correlation_id:
            return resolved.correlation_id
        return f"{_DELEGATED_SETUP_CORR_PREFIX}{task_id}" if task_id else None

    def set_access_review_handler(
        self,
        handler: Optional[Callable[[Mapping[str, Any]], Awaitable[Any]]],
    ) -> None:
        """Attach or replace the gateway Access Inbox handler for wire ``access.review`` frames (A4)."""

        self._on_access_review = handler

    async def _handle_access_review(self, delivery: DurableDelivery) -> ReplayStatus:
        """Admit a verified ``access.review`` frame from ``team_services`` (A4, C04)."""

        verified = delivery.verified
        _, is_team_services, _ = _sender_role_flags(verified)
        if not is_team_services or verified.session is not None:
            self._logger.warning(
                "Gateway refused protocol 1 access.review from unauthorized sender. "
                "event=gateway_edge_access_review_sender_refused message_id=%s",
                verified.frame.message_id,
            )
            raise DeliveryRefused("edge_not_allowed")
        if not isinstance(verified.body, AccessReviewBody):
            raise DeliveryRefused("edge_not_allowed")
        typed_body = verified.body
        raw_tid = wire_optional(getattr(typed_body.state, "task_id", MISSING), "")
        task_id = str(raw_tid or "").strip()
        if self._delivery_key(delivery) in self._delivered_unrecorded:
            return self._record_delivered_replay(delivery, task_id=task_id, delivery_ref=None)
        if self._on_access_review is not None:
            await self._on_access_review(wire_dump(typed_body))
        return self._record_delivered_replay(delivery, task_id=task_id, delivery_ref=None)

    async def _handle_tool_setup_request(self, delivery: DurableDelivery) -> ReplayStatus:
        verified = delivery.verified
        if not isinstance(verified.body, ToolSetupRequestBody):
            raise DeliveryRefused("task_unknown")
        typed_body = verified.body
        task_id = typed_body.task_id.strip()
        root_task_id = typed_body.root_task_id.strip()
        delivery_ref = (
            typed_body.delivery_ref.strip() or None
            if typed_body.delivery_ref is not MISSING
            else None
        )
        if self._delivery_key(delivery) in self._delivered_unrecorded:
            return self._record_delivered_replay(delivery, task_id=task_id, delivery_ref=delivery_ref)

        person_id, root_record = self._verify_lead_person_request(
            verified,
            kind="tool.setup.request",
            task_id=task_id,
            root_task_id=root_task_id,
        )
        root_entry = await self._enforce_team_view_holder(
            verified=verified,
            kind="tool.setup.request",
            task_id=root_task_id or task_id or None,
            known_request_exists=root_record is not None,
        )
        if root_entry is None and task_id and task_id != root_task_id:
            root_entry = await self._enforce_team_view_holder(
                verified=verified,
                kind="tool.setup.request",
                task_id=task_id,
                known_request_exists=self._requests.get_by_task_id(task_id) is not None,
                allow_requester=True,
            )
        if root_record is not None and request_task_ended(root_record):
            self._logger.warning(
                "Gateway refused protocol 1 tool.setup.request because its root task already ended (F4). "
                "event=gateway_edge_lead_request_root_closed kind=tool.setup.request task_id=%s "
                "root_task_id=%s correlation_id=%s status=%s run_state=%s message_id=%s",
                task_id or "-",
                root_task_id or "-",
                root_record.correlation_id,
                root_record.status,
                root_record.run_state or "-",
                verified.frame.message_id,
            )
            raise DeliveryRefused("task_closed", task_id=task_id or None)
        scheduled_targets_only = self._team_view_active() and root_entry is None
        resolved = self._resolve_delivery_or_refuse(
            kind="tool.setup.request",
            delivery_ref=delivery_ref,
            task_id=task_id or None,
            conversation_id=None,
            message_id=verified.frame.message_id,
            require_request_session_match=True,
            person_id=person_id,
            root_task_id=root_task_id or None,
            request_record_override=root_record,
            use_request_record_override=True,
            scheduled_targets_only=scheduled_targets_only,
            refusal_reason="not_holder" if scheduled_targets_only else "task_unknown",
        )
        correlation_id = self._correlation_for_tool_setup_request(
            task_id=task_id,
            root_task_id=root_task_id,
            root_record=root_record,
            resolved=resolved,
            person_id=person_id,
        )
        try:
            envelope = decode_tool_setup_request_envelope(
                verified,
                resolved=resolved,
                correlation_id_override=correlation_id,
            )
        except ValueError as exc:
            self._logger.warning(
                "Gateway refused protocol 1 tool.setup.request because its body could not be decoded. "
                "event=gateway_edge_setup_decode_refused task_id=%s message_id=%s error=%s",
                task_id or "-",
                verified.frame.message_id,
                exc,
            )
            raise DeliveryRefused("task_unknown", task_id=task_id or None) from exc
        await self._manager_client.handle_response(envelope)
        return self._record_delivered_replay(delivery, task_id=task_id, delivery_ref=delivery_ref)

    def build_edge_receivers(
        self,
        *,
        js: Any,
        live: Any,
        dead_letter_setter: DeadLetterSetter,
        installation: str,
        runtime_id: str,
        refresh_trust_fn: Optional[Callable[[], Any]] = None,
        stop: Optional[asyncio.Event] = None,
    ) -> tuple[Protocol1DurableReceiver, ...]:
        """Build one ``Protocol1DurableReceiver`` per configured gateway edge on ``UA1_EDGE_WORK_<team>``."""

        def _receiver_is_closing() -> bool:
            return bool(
                (stop is not None and stop.is_set())
                or (self._is_closing is not None and self._is_closing())
            )

        transport = contract_transport()
        receivers: list[Protocol1DurableReceiver] = []
        for edge_id in self.edge_ids:
            qc = edge_consumer(transport, self.team_id, edge_id)
            spec = DurableConsumerSpec.from_queue_consumer(
                qc,
                name=f"p1:edge:{self.team_id}:{edge_id}",
            )
            receivers.append(
                Protocol1DurableReceiver(
                    spec=spec,
                    js=js,
                    live=live,
                    receiver=Receiver(installation, self.team_id, "edge", edge_id, runtime_id),
                    handler=self.handle_edge_delivery,
                    replay_ledger=self._replay_ledger,
                    dead_letter_setter=dead_letter_setter,
                    outbox=self._outbox,
                    refresh_trust_fn=refresh_trust_fn,
                    on_stopped=self._on_stopped,
                    on_started=self._on_started,
                    is_closing=_receiver_is_closing,
                    logger=self._logger,
                )
            )
        return tuple(receivers)

    async def handle_outbox_expired(self, entry: DurableOutboxEntry) -> None:
        """Fail pending gateway requests and tell the person when an outbound frame expires unsent (F14)."""

        now = self._clock()
        self._logger.error(
            "Gateway protocol 1 durable outbox entry expired unsent. "
            "event=gateway_protocol1_outbox_expired team=%s kind=%s message_id=%s task_id=%s reason=%s",
            self.team_id,
            entry.kind,
            entry.message_id,
            entry.task_id or "-",
            entry.last_error or "expired",
        )
        if entry.kind == "task.request":
            corr_id = str(entry.correlation.get("correlation_id") or "")
            req = self._requests.get(corr_id) if corr_id else None
            if req is None and entry.task_id:
                req = self._requests.get_by_task_id(entry.task_id)
            if req is None or request_task_ended(req):
                return
            task_id = req.active_task_id or entry.task_id or req.correlation_id
            error_text = (
                "Your request could not be delivered to the team before it expired. "
                "Please try sending it again."
            )
            refs = getattr(self._projection, "_delivery_refs", None)
            delivery_ref = str(entry.correlation.get("delivery_ref") or "").strip() or (
                refs.ref(req.session_key) if refs is not None and req.session_key else None
            )
            envelope = MessageEnvelope(
                msg_header=MessageHeader(
                    from_agent_id="gateway",
                    to_routing_path=req.session_key,
                    team_id=self.team_id,
                ),
                msg_content=Task(
                    task_id=task_id,
                    task_type=MessageMetaType.RESPONSE,
                    problem_statement="",
                    task_state=[(ProgressState.FAILED, format_timestamp(now))],
                    errors=[error_text],
                ),
                msg_meta=MessageMeta(
                    msg_correlation_id=req.correlation_id,
                    conversation_id=req.conversation_id,
                    requester_type=RequesterType.USER_REQUESTER,
                    gateway_context=GatewayContext(
                        delivery_ref=delivery_ref,
                        canonical_user_id=req.owner_canonical_user_id,
                        delivery_mode=DELIVERY_MODE_INTERACTIVE,
                    ),
                ),
            )
            # Notify the person first so a transient delivery error can be retried by _report_expired
            # without request_task_ended(req) permanently skipping the retry (F14 / C76).
            await self._manager_client.handle_response(envelope)
            self._requests.update_status(req.correlation_id, "failed")
            return

        if entry.kind == "task.answer":
            req = None
            if entry.root_task_id:
                req = self._requests.get_by_task_id(entry.root_task_id)
            if req is None and entry.task_id:
                req = self._requests.get_by_task_id(entry.task_id)
            if req is None:
                return
            refs = getattr(self._projection, "_delivery_refs", None)
            delivery_ref = str(entry.correlation.get("delivery_ref") or "").strip() or (
                refs.ref(req.session_key) if refs is not None and req.session_key else None
            )
            envelope = MessageEnvelope(
                msg_header=MessageHeader(
                    from_agent_id="gateway",
                    to_routing_path=req.session_key,
                    team_id=self.team_id,
                ),
                msg_content=UserNotification(
                    notification_id=f"outbox_expired:{entry.message_id}",
                    title="Reply could not be delivered",
                    text=(
                        "Your answer could not be delivered to the team before it expired. "
                        "Please try sending it again."
                    ),
                    source_task_id=entry.task_id or req.active_task_id,
                ),
                msg_meta=MessageMeta(
                    msg_correlation_id=req.correlation_id,
                    conversation_id=req.conversation_id,
                    requester_type=RequesterType.USER_REQUESTER,
                    gateway_context=GatewayContext(
                        delivery_ref=delivery_ref,
                        canonical_user_id=req.owner_canonical_user_id,
                        delivery_mode=DELIVERY_MODE_INTERACTIVE,
                    ),
                ),
            )
            await self._manager_client.handle_response(envelope)

    def prune_durable_state(
        self,
        *,
        outbox_retention: timedelta = timedelta(days=1),
    ) -> tuple[int, int]:
        """Prune completed outbox rows and expired replay-ledger entries (F14 / DI-8)."""

        now = self._clock()
        pruned_outbox = self._outbox.repository.prune_completed(older_than_utc=now - outbox_retention)
        pruned_replay = self._replay_ledger.prune(now_utc=now)
        return pruned_outbox, pruned_replay

    async def _run_prune_loop(
        self,
        stop: asyncio.Event,
        *,
        interval_seconds: float = 3600.0,
    ) -> None:
        while not stop.is_set():
            try:
                await asyncio.to_thread(self.prune_durable_state)
            except Exception:
                self._logger.exception(
                    "Gateway protocol 1 durable state pruning failed; trying again later. "
                    "event=gateway_protocol1_prune_failed team=%s",
                    self.team_id,
                )
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=max(1.0, float(interval_seconds)))

    async def run(
        self,
        host: Any,
        stop: asyncio.Event,
        *,
        bind_retry_seconds: Sequence[float] = OUTBOX_BACKOFF_SECONDS,
        prune_interval_seconds: float = 3600.0,
    ) -> None:
        """Start all configured edge receivers (with cleanup and bind retry, F15), outbox drainer, and pruning until ``stop``."""

        assert host.live is not None
        if self._team_view_tasks is not None:
            self._team_view_tasks.bind_host(host)
        try:
            await self.flush_pending_unsigned_receipts()
        except Exception:
            self._logger.warning(
                "Could not flush pre-join pending delivery receipts at bridge startup. "
                "event=gateway_pending_unsigned_receipts_flush_failed team=%s",
                self.team_id,
                exc_info=True,
            )
        js = jetstream_for_host(host)
        refresh_trust = getattr(host, "refresh_trust", None)
        receivers = self.build_edge_receivers(
            js=js,
            live=host.live,
            dead_letter_setter=DeadLetterSetter(host.live),
            installation=host.identity.installation,
            runtime_id=host.identity.runtime,
            refresh_trust_fn=refresh_trust if callable(refresh_trust) else None,
            stop=stop,
        )
        drain_task = asyncio.create_task(
            self._outbox.run_drainer(
                stop,
                on_drain_tick=self._flush_pending_unsigned_receipts_on_drain,
            ),
            name=f"gateway_p1_outbox_drain_{self.team_id}",
        )
        prune_task = asyncio.create_task(
            self._run_prune_loop(stop, interval_seconds=prune_interval_seconds),
            name=f"gateway_p1_prune_{self.team_id}",
        )
        started_receivers: list[Protocol1DurableReceiver] = []
        retries = tuple(bind_retry_seconds) or (1.0,)
        try:
            attempt = 0
            while not stop.is_set():
                try:
                    for receiver in receivers:
                        if receiver in started_receivers:
                            continue
                        await receiver.start()
                        started_receivers.append(receiver)
                    break
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    for started in reversed(started_receivers):
                        with contextlib.suppress(Exception):
                            await started.stop()
                    started_receivers.clear()
                    if stop.is_set():
                        break
                    delay = retries[min(attempt, len(retries) - 1)]
                    attempt += 1
                    self._logger.warning(
                        "Gateway protocol 1 edge consumer bind failed; retrying after backoff. "
                        "event=gateway_protocol1_edge_bind_failed team=%s attempt=%d retry_in_seconds=%.1f error=%s",
                        self.team_id,
                        attempt,
                        delay,
                        exc,
                    )
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(stop.wait(), timeout=delay)
            if not stop.is_set():
                await stop.wait()
        finally:
            for started in started_receivers:
                mark_stopping = getattr(started, "mark_stopping", None)
                if callable(mark_stopping):
                    mark_stopping()
            cancelled: Optional[asyncio.CancelledError] = None
            for started in reversed(started_receivers):
                try:
                    await started.stop()
                except asyncio.CancelledError as exc:
                    cancelled = exc
                except Exception:
                    self._logger.debug(
                        "Error stopping gateway protocol 1 edge receiver during shutdown. "
                        "event=gateway_protocol1_edge_stop_failed receiver=%s",
                        started.spec.name,
                        exc_info=True,
                    )
            prune_task.cancel()
            await asyncio.gather(prune_task, return_exceptions=True)
            await self._outbox.wait_in_flight(timeout=5.0)
            drain_task.cancel()
            await asyncio.gather(drain_task, return_exceptions=True)
            if cancelled is not None:
                raise cancelled


def publish_owner_default_delivery_ref(
    layout: Any,
    *,
    team_id: str,
    owner_canonical_user_id: Optional[str],
    proactive_base_session_key: Optional[str],
    interactive_default_session_key: Optional[str],
    delivery_refs: Any,
    logger: logging.Logger = _LOGGER,
) -> Optional[str]:
    """Compute the owner's proactive default session key and publish its opaque delivery_ref."""

    from custom_transport.protocol1.delivery_refs import (
        default_target_session_key,
        write_owner_default_delivery_ref,
    )

    proactive_default_key = default_target_session_key(
        proactive_base_session_key=proactive_base_session_key or "",
        interactive_default_session_key=interactive_default_session_key or "",
    )
    if delivery_refs is not None and proactive_default_key:
        try:
            write_owner_default_delivery_ref(
                layout,
                team_id=team_id,
                owner_canonical_user_id=owner_canonical_user_id or "",
                default_session_key=proactive_default_key,
                delivery_refs=delivery_refs,
            )
        except OSError as exc:
            logger.warning(
                "Could not publish owner default delivery_ref on gateway startup. "
                "event=gateway_default_delivery_ref_write_failed team=%s error=%s",
                team_id,
                exc,
            )
    return proactive_default_key


def jetstream_provider_for_message_host(message_host: Any) -> Callable[[], Any]:
    """Return a lazy JetStream resolver for a gateway's ``GatewayMessageHost``."""

    def _js_provider() -> Any:
        host = getattr(message_host, "host", None)
        if host is None or getattr(host, "nc", None) is None:
            return None
        return jetstream_for_host(host)

    return _js_provider


def create_gateway_protocol1_work_bridge(
    *,
    team_id: str,
    edge_ids: Sequence[str],
    outbox_repository: Protocol1DurableOutboxRepository,
    replay_ledger: Protocol1ReplayLedger,
    js: Any,
    owner_scope: str,
    projection: GatewayDeliveryProjection,
    requests: GatewayRequestService,
    manager_client: GatewayManagerClient,
    identity_provider: Callable[[], HostIdentity],
    admin_targets_resolver: Callable[[], Sequence[ResolvedProtocol1Delivery]],
    person_id_resolver: Optional[Callable[[str], Optional[str]]] = None,
    tool_setup_repository: Optional[ToolSetupRepository] = None,
    team_view_tasks: Optional[GatewayTeamViewTasks] = None,
    blob_store: Optional[BlobStore] = None,
    attachment_bytes_loader: Optional[Callable[[UserTaskAttachment], bytes]] = None,
    outbound_attachment_stager: Optional[Callable[..., UserNotificationAttachment]] = None,
    on_access_review: Optional[Callable[[Mapping[str, Any]], Awaitable[Any]]] = None,
    on_stopped: Optional[Callable[[str, Optional[BaseException]], None]] = None,
    on_started: Optional[Callable[[str], None]] = None,
    is_closing: Optional[Callable[[], bool]] = None,
    on_expired: Optional[ExpiredCallback] = None,
    partitions: Optional[int] = None,
    clock: Callable[[], datetime] = utc_now,
    logger: logging.Logger = _LOGGER,
) -> GatewayProtocol1WorkBridge:
    """Convenience constructor wiring a ``Protocol1DurableOutbox`` into ``GatewayProtocol1WorkBridge``."""

    bridge_holder: list[GatewayProtocol1WorkBridge] = []

    async def _default_on_expired(entry: DurableOutboxEntry) -> None:
        if bridge_holder:
            await bridge_holder[0].handle_outbox_expired(entry)

    outbox = Protocol1DurableOutbox(
        outbox_repository,
        js,
        owner_scope=owner_scope,
        identity_provider=identity_provider,
        on_expired=on_expired if on_expired is not None else _default_on_expired,
        clock=clock,
        partitions=partitions,
        logger=logger,
    )
    bridge = GatewayProtocol1WorkBridge(
        team_id=team_id,
        edge_ids=edge_ids,
        outbox=outbox,
        replay_ledger=replay_ledger,
        projection=projection,
        requests=requests,
        manager_client=manager_client,
        identity_provider=identity_provider,
        admin_targets_resolver=admin_targets_resolver,
        person_id_resolver=person_id_resolver,
        tool_setup_repository=tool_setup_repository,
        team_view_tasks=team_view_tasks,
        blob_store=blob_store,
        attachment_bytes_loader=attachment_bytes_loader,
        outbound_attachment_stager=outbound_attachment_stager,
        on_access_review=on_access_review,
        on_stopped=on_stopped,
        on_started=on_started,
        is_closing=is_closing,
        clock=clock,
        logger=logger,
    )
    bridge_holder.append(bridge)
    return bridge


__all__ = [
    "AdminNotifyNoTarget",
    "GatewayAccessResolvedDispatch",
    "GatewayCredentialFormResultDispatch",
    "GatewayDeliveryReceiptDispatch",
    "GatewayDirectPublishResult",
    "GatewayProtocol1WorkBridge",
    "GatewayTaskAnswerDispatch",
    "GatewayTaskRequestDispatch",
    "GatewayToolSetupResultDispatch",
    "PROTOCOL1_ACCESS_RESOLVED_CHOICES",
    "PROTOCOL1_ANSWER_DECISIONS",
    "PROTOCOL1_CREDENTIAL_FIELD_KINDS",
    "PROTOCOL1_CREDENTIAL_VALUE_SOURCES",
    "PROTOCOL1_CREDENTIAL_VISIBLE_KINDS",
    "PROTOCOL1_DELIVERY_MODES",
    "PROTOCOL1_DELIVERY_RECEIPT_VIA",
    "PROTOCOL1_GATEWAY_ORIGINS",
    "TargetWorkerEndedError",
    "build_access_resolved_body",
    "build_credential_form_result_body",
    "build_delivery_receipt_body",
    "build_task_answer_body",
    "build_task_request_body",
    "build_tool_setup_result_body",
    "create_gateway_protocol1_work_bridge",
    "decode_credential_form_request_envelope",
    "decode_person_notify_envelope",
    "decode_task_question_envelope",
    "decode_task_result_envelope",
    "decode_tool_setup_request_envelope",
    "default_origin_for_delivery_mode",
    "deterministic_access_decision_id",
    "jetstream_provider_for_message_host",
    "publish_owner_default_delivery_ref",
    "render_task_result_outcome",
]

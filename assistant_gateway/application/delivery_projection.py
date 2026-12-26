"""Application-owned projection of manager envelopes to delivery events."""

from __future__ import annotations

import hmac
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from assistant_gateway.application.delivery_presentation import (
    GatewayDeliveryAttachmentResolver,
    GatewayDeliveryPresentation,
)
from assistant_gateway.application.archived_thread_redirect import (
    append_archived_chat_footer,
    is_archived_web_chat_session,
    is_web_chat_session,
    resolve_archived_web_chat_updates_session,
    resolve_web_chat_session_title,
)
from assistant_gateway.application.delivery_service import GatewayDeliveryService
from assistant_gateway.application.gateway_application import GatewayDeliveryEvent
from assistant_gateway.application.person_maintenance import is_person_maintenance_session_key
from assistant_gateway.application.ports import GatewayIdGenerator
from assistant_gateway.application.saved_ask_redirect import (
    resolve_unlocked_saved_ask_redirect,
)
from ua_kernel.gateway_domain.request_state import RequestRecord
from ua_kernel.gateway_domain.sessions import SessionRecord
from ua_kernel.gateway_domain.repositories import SessionRepository
from custom_messages.contracts.delivery_v1 import UserNotificationAttachment
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import DELIVERY_MODE_INTERACTIVE, GatewayContext
from custom_messages.contracts.task_v1 import Task, TaskQuery


class GatewayDeliveryRefResolver(Protocol):
    """Opaque delivery references of gateway sessions (``custom_transport.protocol1.delivery_refs``)."""

    def ref(self, session_key: str) -> str: ...


@dataclass(frozen=True)
class GatewayDeliveryProjectionSettings:
    """Stable fallback settings for inbound delivery projection."""

    default_session_key: str
    default_target_session_key: str | None = None
    default_owner_canonical_user_id: str | None = None
    proactive_base_session_key: str | None = None


@dataclass(frozen=True)
class _DeliveryMetadata:
    gateway_context: GatewayContext | None
    conversation_id: str | None
    scheduled_job_id: str | None
    correlation_id: str | None
    session_key: str | None
    delivery_ref: str | None = None


@dataclass(frozen=True)
class _DeliveryRoute:
    channel_name: str | None = None
    user_id: str | None = None
    chat_id: str | None = None
    thread_id: str | None = None


class DeliveryPersonMismatch(RuntimeError):
    """A message for one person would have been delivered to another person's session."""


class UnknownDeliveryRefError(RuntimeError):
    """A protocol 1 delivery reference could not be resolved from gateway records (A2).

    Never guesses a chat or falls back to the default session: callers log the identifiers
    and refuse/report the frame.
    """

    def __init__(
        self,
        message: str,
        *,
        delivery_ref: str | None = None,
        task_id: str | None = None,
        conversation_id: str | None = None,
        message_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.delivery_ref = delivery_ref
        self.task_id = task_id
        self.conversation_id = conversation_id
        self.message_id = message_id


@dataclass(frozen=True)
class ResolvedProtocol1Delivery:
    """Gateway-owned chat target resolved strictly from a protocol 1 delivery reference."""

    session_key: str
    session: SessionRecord
    delivery_ref: str
    conversation_id: str | None
    correlation_id: str | None
    scheduled_job_id: str | None
    original_message_id: str | None
    owner_canonical_user_id: str | None
    request_record: RequestRecord | None
    redirected_from_session_key: str | None = None
    redirected_from_title: str | None = None


_DELIVERY_REF_SCAN_LIMIT = 10_000
_SCHEDULED_DELIVERY_KINDS = frozenset(
    {
        "cron",
        "heartbeat",
        "automation",
        "deferred",
        "internal_improvement",
        "knowledge_curation",
        "autonomous",
    }
)
_NOTIFICATION_ROUTING_MODE_DEFAULT_TARGET = "default_target"


class GatewayDeliveryProjection:
    """Resolve trusted gateway state into a channel-neutral delivery event."""

    def __init__(
        self,
        *,
        settings: GatewayDeliveryProjectionSettings,
        sessions: SessionRepository,
        delivery: GatewayDeliveryService,
        presentation: GatewayDeliveryPresentation,
        attachments: GatewayDeliveryAttachmentResolver,
        delivery_refs: GatewayDeliveryRefResolver | None = None,
        resolve_default_target_session: Callable[[], SessionRecord | None] | None = None,
        resolve_default_target_session_for_owner: Callable[[str], SessionRecord | None] | None = None,
        notification_routing_mode: Callable[[], str] | None = None,
        id_generator: GatewayIdGenerator | None = None,
        resolve_display_name: Callable[[str], str | None] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._sessions = sessions
        self._delivery = delivery
        self._presentation = presentation
        self._attachments = attachments
        self._delivery_refs = delivery_refs
        self._resolve_default_target_session = resolve_default_target_session
        self._resolve_default_target_session_for_owner = resolve_default_target_session_for_owner
        self._notification_routing_mode = notification_routing_mode
        self._ids = id_generator
        self._resolve_display_name = resolve_display_name
        self._logger = logger or logging.getLogger(__name__)

    def _proactive_base_session_key(self) -> str:
        return str(
            self._settings.proactive_base_session_key
            or self._settings.default_target_session_key
            or ""
        ).strip()

    def _is_default_target_routing_mode(self) -> bool:
        if self._notification_routing_mode is None:
            return False
        mode = str(self._notification_routing_mode() or "").strip().lower()
        return mode == _NOTIFICATION_ROUTING_MODE_DEFAULT_TARGET

    def _resolve_owner_default_target_session(self, owner: str | None) -> SessionRecord | None:
        normalized_owner = str(owner or "").strip()
        if normalized_owner and self._resolve_default_target_session_for_owner is not None:
            resolved = self._resolve_default_target_session_for_owner(normalized_owner)
            if resolved is not None:
                return resolved
        default_owner = str(self._settings.default_owner_canonical_user_id or "").strip()
        if (
            self._resolve_default_target_session is not None
            and (not normalized_owner or not default_owner or normalized_owner == default_owner)
        ):
            candidate = self._resolve_default_target_session()
            if candidate is None:
                return None
            candidate_owner = str(getattr(candidate, "owner_canonical_user_id", "") or "").strip()
            if normalized_owner and candidate_owner and candidate_owner != normalized_owner:
                self._logger.warning(
                    "Refused scheduled default-target redirect because the default target belongs to another person. "
                    "event=gateway_scheduled_delivery_default_target_owner_mismatch "
                    "person_id=%s target_owner=%s target_session_key=%s",
                    normalized_owner,
                    candidate_owner,
                    candidate.session_key,
                )
                return None
            return candidate
        return None

    def _ensure_active_if_archived_web_chat(self, session: SessionRecord) -> SessionRecord:
        if not is_archived_web_chat_session(session):
            return session
        set_status = getattr(self._sessions, "set_session_status", None)
        if callable(set_status):
            set_status(session.session_key, "active")
        return self._sessions.get_session(session.session_key) or session

    @staticmethod
    def _is_scheduled_protocol1_delivery(
        *,
        request_record: RequestRecord | None,
        scheduled_job_id: str | None,
        scheduled_targets_only: bool,
    ) -> bool:
        if request_record is not None:
            kind = str(request_record.request_kind or "").strip().lower()
            return kind in _SCHEDULED_DELIVERY_KINDS
        return bool(scheduled_job_id or scheduled_targets_only)

    @staticmethod
    def _is_scheduled_envelope_delivery(
        *,
        envelope: MessageEnvelope,
        metadata: _DeliveryMetadata,
        request_record: RequestRecord | None,
        scheduled_job_id: str | None,
    ) -> bool:
        if not isinstance(envelope.msg_content, (Task, TaskQuery)):
            return False
        if request_record is not None:
            kind = str(request_record.request_kind or "").strip().lower()
            return kind in _SCHEDULED_DELIVERY_KINDS
        delivery_mode = str(
            getattr(metadata.gateway_context, "delivery_mode", "") or ""
        ).strip().lower()
        if delivery_mode == DELIVERY_MODE_INTERACTIVE:
            return False
        return bool(scheduled_job_id or delivery_mode in _SCHEDULED_DELIVERY_KINDS)

    def _redirect_scheduled_to_default_target(
        self,
        session: SessionRecord,
        *,
        proactive_base: str,
        scheduled_job_id: str | None,
        correlation_id: str | None,
    ) -> tuple[SessionRecord, str | None, str | None, bool] | None:
        owner = session.owner_canonical_user_id or self._settings.default_owner_canonical_user_id
        default_target = self._resolve_owner_default_target_session(owner)
        if default_target is None:
            return None
        target_owner = str(getattr(default_target, "owner_canonical_user_id", "") or "").strip()
        if owner and target_owner and target_owner != owner:
            self._logger.warning(
                "Refused scheduled default-target redirect because the resolved target belongs to another person. "
                "event=gateway_scheduled_delivery_default_target_owner_mismatch "
                "person_id=%s target_owner=%s target_session_key=%s",
                owner,
                target_owner,
                default_target.session_key,
            )
            return None
        default_target = self._ensure_active_if_archived_web_chat(default_target)
        if default_target.session_key == session.session_key:
            return None
        archived_origin_key: str | None = None
        archived_origin_title: str | None = None
        if is_archived_web_chat_session(session) and is_web_chat_session(default_target):
            archived_origin_key = session.session_key
            archived_origin_title = resolve_web_chat_session_title(
                self._sessions,
                session,
                proactive_base_session_key=proactive_base,
            )
        self._logger.info(
            "Routed scheduled delivery to the configured default target. "
            "event=gateway_scheduled_delivery_routed_to_default_target "
            "old_session_key=%s new_session_key=%s scheduled_job_id=%s correlation_id=%s",
            session.session_key,
            default_target.session_key,
            scheduled_job_id or "-",
            correlation_id or "-",
        )
        return default_target, archived_origin_key, archived_origin_title, True

    def _apply_delivery_redirect(
        self,
        session: SessionRecord | None,
        *,
        allow_default_target_routing: bool,
        is_scheduled_delivery: bool,
        scheduled_job_id: str | None = None,
        correlation_id: str | None = None,
    ) -> tuple[SessionRecord | None, str | None, str | None, bool]:
        """Apply default-target routing for scheduled runs and Updates redirect for archived Web Chat threads.

        Returns ``(target_session, archived_origin_session_key, archived_origin_title, redirected)``.
        """

        if session is None:
            return None, None, None, False
        proactive_base = self._proactive_base_session_key()

        if (
            allow_default_target_routing
            and is_scheduled_delivery
            and self._is_default_target_routing_mode()
            and not is_person_maintenance_session_key(session.session_key)
        ):
            routed = self._redirect_scheduled_to_default_target(
                session,
                proactive_base=proactive_base,
                scheduled_job_id=scheduled_job_id,
                correlation_id=correlation_id,
            )
            if routed is not None:
                return routed

        if proactive_base and is_archived_web_chat_session(session):
            redirected = resolve_archived_web_chat_updates_session(
                self._sessions,
                session,
                proactive_base_session_key=proactive_base,
                default_owner_canonical_user_id=self._settings.default_owner_canonical_user_id,
                ids=self._ids,
                logger=self._logger,
            )
            if redirected is not None:
                return (
                    redirected.target_session,
                    redirected.origin_session_key,
                    redirected.origin_title,
                    redirected.target_session.session_key != session.session_key,
                )

        return session, None, None, False

    def project(
        self,
        *,
        envelope: MessageEnvelope,
        rendered_text: str,
        request_record: RequestRecord | None,
    ) -> GatewayDeliveryEvent:
        """Project one envelope using persisted route fallbacks when required."""

        metadata = self._metadata(envelope)
        session_key, session = self._resolve_session(
            metadata,
            request_record=request_record,
        )
        scheduled_job_id = self._resolve_scheduled_job_id(metadata, session_key=session_key)
        is_scheduled = self._is_scheduled_envelope_delivery(
            envelope=envelope,
            metadata=metadata,
            request_record=request_record,
            scheduled_job_id=scheduled_job_id,
        )
        target_session, archived_origin_key, archived_origin_title, redirected = (
            self._apply_delivery_redirect(
                session,
                allow_default_target_routing=isinstance(envelope.msg_content, (Task, TaskQuery)),
                is_scheduled_delivery=is_scheduled,
                scheduled_job_id=scheduled_job_id,
                correlation_id=metadata.correlation_id,
            )
        )
        effective_conversation_id = metadata.conversation_id
        effective_text = rendered_text
        if target_session is not None:
            session = target_session
            session_key = target_session.session_key
            if redirected:
                effective_conversation_id = target_session.conversation_id
            if archived_origin_key and is_web_chat_session(target_session):
                effective_text = append_archived_chat_footer(
                    effective_text,
                    archived_session_key=archived_origin_key,
                    archived_title=archived_origin_title,
                )
        session_route = self._session_route(session)
        return GatewayDeliveryEvent(
            text=effective_text,
            session_key=session_key,
            channel_name=session_route.channel_name,
            user_id=session_route.user_id,
            chat_id=session_route.chat_id,
            thread_id=session_route.thread_id,
            conversation_id=effective_conversation_id,
            scheduled_job_id=scheduled_job_id,
            correlation_id=metadata.correlation_id,
            original_message_id=(
                metadata.gateway_context.original_message_id
                if metadata.gateway_context
                else None
            ),
            message_type=self._presentation.message_type(envelope.msg_content),
            message_level=self._presentation.message_level(envelope.msg_content),
            attachments=self._attachments.resolve(
                envelope.msg_content,
                person_id=(
                    metadata.gateway_context.canonical_user_id
                    if metadata.gateway_context
                    else None
                ),
            ),
            event_id=(
                envelope.msg_header.idempotency_key or envelope.msg_header.message_id
            ),
        )

    def _resolve_session(
        self,
        metadata: _DeliveryMetadata,
        *,
        request_record: RequestRecord | None,
    ) -> tuple[str, SessionRecord | None]:
        session_key = metadata.session_key
        self._log_missing_route_context(
            gateway_context=metadata.gateway_context,
            session_key=session_key,
            delivery_ref=metadata.delivery_ref,
            correlation_id=metadata.correlation_id,
            conversation_id=metadata.conversation_id,
            scheduled_job_id=metadata.scheduled_job_id,
        )
        if session_key is None and request_record and request_record.session_key:
            session_key = request_record.session_key
            self._logger.warning(
                "Gateway reply routing fell back to request-record session mapping "
                "(correlation_id=%s, conversation_id=%s, session_key=%s).",
                metadata.correlation_id,
                metadata.conversation_id,
                session_key,
            )
        existing_target = None
        target_checked = False
        if session_key is None and metadata.scheduled_job_id:
            existing_target = self._delivery.get_scheduled_target(metadata.scheduled_job_id)
            target_checked = True
            if existing_target is not None and existing_target.session_key:
                person = (
                    getattr(metadata.gateway_context, "canonical_user_id", None)
                    if metadata.gateway_context
                    else None
                )
                if not person or not existing_target.owner_canonical_user_id or person == existing_target.owner_canonical_user_id:
                    session_key = existing_target.session_key
        session = self._sessions.get_session(session_key) if session_key else None
        if session is None and metadata.delivery_ref:
            if self._delivery_refs is not None:
                session = self._session_by_delivery_ref(metadata)
                if session is not None:
                    if getattr(session, "saved_knowledge_page", None) is not None:
                        redirected = self._redirect_locked_saved_ask(session, metadata=metadata)
                        if redirected is not None:
                            session = redirected
                    session_key = session.session_key
                    if metadata.scheduled_job_id:
                        self._record_scheduled_target(
                            metadata=metadata,
                            session=session,
                            existing_target=existing_target,
                            target_checked=target_checked,
                        )
            if session is None:
                self._logger.warning(
                    "Gateway could not resolve delivery_ref from its session records; refusing delivery. "
                    "event=gateway_unknown_delivery_ref delivery_ref=%s correlation_id=%s "
                    "conversation_id=%s scheduled_job_id=%s",
                    metadata.delivery_ref,
                    metadata.correlation_id or "-",
                    metadata.conversation_id or "-",
                    metadata.scheduled_job_id or "-",
                )
                raise UnknownDeliveryRefError(
                    f"Unknown delivery reference {metadata.delivery_ref!r}.",
                    delivery_ref=metadata.delivery_ref,
                    conversation_id=metadata.conversation_id,
                )
        if session is None and metadata.conversation_id:
            session = self._sessions.get_session_by_conversation_id(
                metadata.conversation_id
            )
            if session is not None:
                session_key = session.session_key
                self._logger.warning(
                    "Gateway reply routing fell back to conversation_id -> session mapping "
                    "(correlation_id=%s, conversation_id=%s, session_key=%s).",
                    metadata.correlation_id,
                    metadata.conversation_id,
                    session_key,
                )
        if session_key is None:
            session_key = self._settings.default_session_key
            session = self._sessions.get_session(session_key)
            self._refuse_other_persons_session(metadata, session)
            self._logger.warning(
                "Gateway reply routing fell back to default session "
                "(correlation_id=%s, conversation_id=%s, session_key=%s).",
                metadata.correlation_id,
                metadata.conversation_id,
                session_key,
            )
        # Never deliver an envelope for one person into another person's session,
        # regardless of which fallback path (request record, conversation id, or
        # default session) resolved it.
        self._refuse_other_persons_session(metadata, session)
        if session is not None and getattr(session, "saved_knowledge_page", None) is not None:
            redirected = self._redirect_locked_saved_ask(session, metadata=metadata)
            if redirected is not None:
                session = redirected
                session_key = redirected.session_key
                if metadata.scheduled_job_id:
                    self._record_scheduled_target(
                        metadata=metadata,
                        session=session,
                        existing_target=existing_target,
                        target_checked=target_checked,
                    )
        return session_key, session

    def _redirect_locked_saved_ask(
        self,
        locked: SessionRecord,
        *,
        metadata: _DeliveryMetadata,
    ) -> SessionRecord | None:
        """Redirect a delivery targeting a locked saved Ask thread to the owner's unlocked Ask thread."""

        return self._redirect_locked_saved_ask_session(
            locked,
            scheduled_job_id=metadata.scheduled_job_id,
            correlation_id=metadata.correlation_id,
        )

    def _redirect_locked_saved_ask_session(
        self,
        locked: SessionRecord,
        *,
        scheduled_job_id: str | None = None,
        correlation_id: str | None = None,
    ) -> SessionRecord | None:
        """Resolve or allocate an unlocked replacement session for a locked saved Ask thread."""

        replacement = resolve_unlocked_saved_ask_redirect(
            self._sessions,
            locked,
            ids=self._ids,
            resolve_display_name=self._resolve_display_name,
            logger=self._logger,
            create_if_missing=True,
        )
        self._logger.warning(
            "Gateway delivery redirected away from a locked saved Ask thread. "
            "event=gateway_delivery_redirected_from_locked_ask_session "
            "old_session_key=%s new_session_key=%s scheduled_job_id=%s correlation_id=%s",
            locked.session_key,
            replacement.session_key if replacement is not None else "-",
            scheduled_job_id or "-",
            correlation_id or "-",
        )
        return replacement

    def _record_scheduled_target(
        self,
        *,
        metadata: _DeliveryMetadata,
        session: SessionRecord,
        existing_target: object,
        target_checked: bool,
    ) -> None:
        """Record a schedule's resolved chat in gateway_scheduled_targets (plan 13C.6) without
        overwriting another person's existing target or letting a write error break delivery."""

        scheduled_job_id = metadata.scheduled_job_id
        if not scheduled_job_id:
            return
        person_id = (
            getattr(metadata.gateway_context, "canonical_user_id", None)
            if metadata.gateway_context is not None
            else None
        )
        reply_owner = person_id or session.owner_canonical_user_id
        try:
            existing = existing_target if target_checked else self._delivery.get_scheduled_target(scheduled_job_id)
        except Exception as exc:
            self._logger.warning(
                "Could not read existing scheduled target before recording resolved chat "
                "(event=gateway_scheduled_target_record_failed scheduled_job_id=%s session_key=%s "
                "correlation_id=%s error=%s).",
                scheduled_job_id,
                session.session_key,
                metadata.correlation_id,
                exc,
            )
            return
        if existing is not None:
            existing_owner = getattr(existing, "owner_canonical_user_id", None)
            if existing_owner and existing_owner != reply_owner:
                self._logger.warning(
                    "Refused to overwrite another person's scheduled target from reply delivery_ref "
                    "(event=gateway_scheduled_target_owner_mismatch scheduled_job_id=%s "
                    "target_owner=%s reply_person=%s correlation_id=%s).",
                    scheduled_job_id,
                    existing_owner,
                    reply_owner or "",
                    metadata.correlation_id,
                )
                return
        try:
            self._delivery.upsert_scheduled_target(
                scheduled_job_id=scheduled_job_id,
                session_key=session.session_key,
                conversation_id=metadata.conversation_id or session.conversation_id,
                owner_canonical_user_id=reply_owner,
            )
        except Exception as exc:
            self._logger.warning(
                "Failed to record resolved chat in gateway_scheduled_targets; continuing delivery "
                "(event=gateway_scheduled_target_record_failed scheduled_job_id=%s session_key=%s "
                "correlation_id=%s error=%s).",
                scheduled_job_id,
                session.session_key,
                metadata.correlation_id,
                exc,
            )

    def _session_by_delivery_ref(self, metadata: _DeliveryMetadata) -> SessionRecord | None:
        """Resolve an opaque ``delivery_ref`` against the person's own gateway sessions."""

        if not metadata.delivery_ref or self._delivery_refs is None:
            return None
        default_session = self._match_default_target_session_ref(metadata.delivery_ref)
        if default_session is not None:
            self._refuse_other_persons_session(metadata, default_session)
            return default_session
        person_id = (
            getattr(metadata.gateway_context, "canonical_user_id", None)
            if metadata.gateway_context is not None
            else None
        )
        matched_target = self._match_scheduled_target_session_ref(
            delivery_ref=metadata.delivery_ref,
            scheduled_job_id=metadata.scheduled_job_id,
            conversation_id=metadata.conversation_id,
            expected_owner=person_id,
        )
        if matched_target is not None:
            return matched_target
        candidates = self._sessions.list_sessions(
            limit=_DELIVERY_REF_SCAN_LIMIT,
            owner_canonical_user_id=person_id,
        )
        for candidate in candidates:
            if hmac.compare_digest(
                self._delivery_refs.ref(candidate.session_key),
                metadata.delivery_ref,
            ):
                return candidate
        if len(candidates) >= _DELIVERY_REF_SCAN_LIMIT:
            self._logger.warning(
                "Delivery reference lookup reached the person session scan limit without a match. "
                "event=gateway_delivery_ref_scan_limit_reached scope=person person_id=%s "
                "limit=%d scheduled_job_id=%s correlation_id=%s",
                person_id,
                _DELIVERY_REF_SCAN_LIMIT,
                metadata.scheduled_job_id,
                metadata.correlation_id,
            )
        if person_id is not None and self._can_match_unowned_session(person_id):
            # Legacy single-user sessions may have owner_canonical_user_id=None;
            # match them only for the configured instance owner (F13).
            unowned = self._sessions.list_unowned_sessions(limit=_DELIVERY_REF_SCAN_LIMIT)
            for candidate in unowned:
                if hmac.compare_digest(
                    self._delivery_refs.ref(candidate.session_key),
                    metadata.delivery_ref,
                ):
                    return candidate
            if len(unowned) >= _DELIVERY_REF_SCAN_LIMIT:
                self._logger.warning(
                    "Delivery reference lookup reached the unowned session scan limit without a match. "
                    "event=gateway_delivery_ref_scan_limit_reached scope=unowned person_id=%s "
                    "limit=%d scheduled_job_id=%s correlation_id=%s",
                    person_id,
                    _DELIVERY_REF_SCAN_LIMIT,
                    metadata.scheduled_job_id,
                    metadata.correlation_id,
                )
        return None

    def _refuse_other_persons_session(self, metadata: _DeliveryMetadata, session: SessionRecord | None) -> None:
        """The default session belongs to its owner: never deliver another person's message there."""

        person = getattr(metadata.gateway_context, "canonical_user_id", None) if metadata.gateway_context else None
        owner = getattr(session, "owner_canonical_user_id", None) if session is not None else None
        if person and owner and person != owner:
            self._logger.error(
                "A message for one person had no route to them and would have gone to another person's "
                "default session; it was not delivered. event=gateway_delivery_person_mismatch "
                "person_id=%s session_owner=%s correlation_id=%s",
                person,
                owner,
                metadata.correlation_id,
            )
            raise DeliveryPersonMismatch(person)

    def _resolve_scheduled_job_id(
        self,
        metadata: _DeliveryMetadata,
        *,
        session_key: str | None = None,
    ) -> str | None:
        scheduled_job_id = metadata.scheduled_job_id
        scheduled_target = (
            self._delivery.get_scheduled_target(scheduled_job_id)
            if scheduled_job_id
            else None
        )
        if scheduled_target is None and metadata.conversation_id:
            candidate = self._delivery.get_scheduled_target_by_conversation_id(
                metadata.conversation_id
            )
            if candidate is not None and (
                session_key is None
                or not candidate.session_key
                or candidate.session_key == session_key
            ):
                scheduled_target = candidate
                self._logger.warning(
                    "Gateway reply routing fell back to conversation_id -> scheduled target mapping "
                    "(correlation_id=%s, conversation_id=%s, scheduled_job_id=%s).",
                    metadata.correlation_id,
                    metadata.conversation_id,
                    scheduled_target.scheduled_job_id,
                )
        if scheduled_job_id is None and scheduled_target is not None:
            scheduled_job_id = scheduled_target.scheduled_job_id
        return scheduled_job_id

    @staticmethod
    def _metadata(envelope: MessageEnvelope) -> _DeliveryMetadata:
        msg_meta = envelope.msg_meta
        if msg_meta is None:
            return _DeliveryMetadata(
                gateway_context=None,
                conversation_id=None,
                scheduled_job_id=None,
                correlation_id=None,
                session_key=None,
            )
        gateway_context = msg_meta.gateway_context
        return _DeliveryMetadata(
            gateway_context=gateway_context,
            conversation_id=msg_meta.conversation_id,
            scheduled_job_id=(
                gateway_context.scheduled_job_id if gateway_context else None
            ),
            correlation_id=msg_meta.msg_correlation_id,
            session_key=None,
            delivery_ref=gateway_context.delivery_ref if gateway_context else None,
        )

    @staticmethod
    def _session_route(session: SessionRecord | None) -> _DeliveryRoute:
        if session is None:
            return _DeliveryRoute()
        return _DeliveryRoute(
            channel_name=session.channel_name,
            user_id=session.user_id,
            chat_id=session.chat_id,
            thread_id=session.thread_id,
        )

    def _log_missing_route_context(
        self,
        *,
        gateway_context: object | None,
        session_key: str | None,
        delivery_ref: str | None,
        correlation_id: str | None,
        conversation_id: str | None,
        scheduled_job_id: str | None,
    ) -> None:
        if gateway_context is None:
            self._logger.warning(
                "Gateway reply missing gateway_context; attempting fallback routing via persisted state "
                "(correlation_id=%s, conversation_id=%s).",
                correlation_id,
                conversation_id,
            )
        elif session_key is None and not delivery_ref:
            self._logger.warning(
                "Gateway reply gateway_context missing delivery_ref; attempting fallback routing via persisted state "
                "(correlation_id=%s, conversation_id=%s, scheduled_job_id=%s).",
                correlation_id,
                conversation_id,
                scheduled_job_id,
            )

    def resolve_protocol1_delivery(
        self,
        *,
        delivery_ref: str | None,
        task_id: str | None,
        conversation_id: str | None,
        request_record: RequestRecord | None = None,
        scheduled_job_id: str | None = None,
        person_id: str | None = None,
        message_id: str | None = None,
        require_request_session_match: bool = True,
        scheduled_targets_only: bool = False,
        allow_default_target_routing: bool = False,
    ) -> ResolvedProtocol1Delivery:
        """Resolve a protocol 1 edge delivery strictly from gateway-owned records (A2).

        Never guesses a chat and never falls back to ``default_session_key``.
        Raises ``UnknownDeliveryRefError`` (after logging identifiers) when no gateway
        session or scheduled target matches, or ``DeliveryPersonMismatch`` when the
        resolved session belongs to another person. When ``scheduled_targets_only`` is
        True (authority-less worker_host deliveries, F1/F12), only sessions registered in
        ``gateway_scheduled_targets`` may match.
        """

        if (
            person_id
            and request_record is not None
            and request_record.owner_canonical_user_id
            and request_record.owner_canonical_user_id != person_id
        ):
            self._logger.error(
                "Protocol 1 verified authority person disagreed with stored request owner; refusing delivery. "
                "event=gateway_delivery_request_owner_mismatch person_id=%s request_owner=%s task_id=%s message_id=%s",
                person_id,
                request_record.owner_canonical_user_id,
                task_id or "-",
                message_id or "-",
            )
            raise DeliveryPersonMismatch(person_id)
        expected_owner = person_id or (
            request_record.owner_canonical_user_id if request_record is not None else None
        )
        if not delivery_ref or not delivery_ref.strip():
            self._logger.warning(
                "Gateway protocol 1 delivery carried no delivery_ref; refusing delivery (README Replies rule). "
                "event=gateway_missing_delivery_ref task_id=%s conversation_id=%s scheduled_job_id=%s message_id=%s",
                task_id or "-",
                conversation_id or "-",
                scheduled_job_id or "-",
                message_id or "-",
            )
            raise UnknownDeliveryRefError(
                "Protocol 1 edge delivery requires a delivery reference.",
                delivery_ref=None,
                task_id=task_id,
                conversation_id=conversation_id,
                message_id=message_id,
            )

        session = self._resolve_session_for_delivery_ref(
            delivery_ref=delivery_ref,
            request_record=request_record,
            scheduled_job_id=scheduled_job_id,
            expected_owner=expected_owner,
            task_id=task_id,
            conversation_id=conversation_id,
            message_id=message_id,
            scheduled_targets_only=scheduled_targets_only,
        )

        self._verify_protocol1_session_binding(
            session=session,
            delivery_ref=delivery_ref,
            request_record=request_record,
            expected_owner=expected_owner,
            task_id=task_id,
            conversation_id=conversation_id,
            message_id=message_id,
            require_request_session_match=require_request_session_match,
        )
        if getattr(session, "saved_knowledge_page", None) is not None:
            redirected = self._redirect_locked_saved_ask_session(
                session,
                scheduled_job_id=scheduled_job_id,
                correlation_id=request_record.correlation_id if request_record is not None else None,
            )
            if redirected is not None:
                session = redirected
        resolved_job_id = self._resolve_protocol1_scheduled_job_id(
            scheduled_job_id=scheduled_job_id,
            conversation_id=conversation_id,
            session=session,
            expected_owner=expected_owner,
        )
        if resolved_job_id:
            self._record_scheduled_target_for_session(
                scheduled_job_id=resolved_job_id,
                session=session,
                conversation_id=conversation_id,
                person_id=expected_owner,
                correlation_id=request_record.correlation_id if request_record is not None else None,
            )
        is_scheduled = self._is_scheduled_protocol1_delivery(
            request_record=request_record,
            scheduled_job_id=resolved_job_id,
            scheduled_targets_only=scheduled_targets_only,
        )
        target_session, archived_origin_key, archived_origin_title, redirected = (
            self._apply_delivery_redirect(
                session,
                allow_default_target_routing=allow_default_target_routing,
                is_scheduled_delivery=is_scheduled,
                scheduled_job_id=resolved_job_id,
                correlation_id=request_record.correlation_id if request_record is not None else None,
            )
        )
        effective_session = target_session or session
        effective_delivery_ref = delivery_ref
        effective_conversation_id = conversation_id or (
            request_record.conversation_id if request_record else None
        )
        if redirected:
            effective_conversation_id = effective_session.conversation_id
            if self._delivery_refs is not None:
                effective_delivery_ref = self._delivery_refs.ref(effective_session.session_key)
        return ResolvedProtocol1Delivery(
            session_key=effective_session.session_key,
            session=effective_session,
            delivery_ref=effective_delivery_ref,
            conversation_id=effective_conversation_id,
            correlation_id=request_record.correlation_id if request_record is not None else None,
            scheduled_job_id=resolved_job_id,
            original_message_id=request_record.original_message_id if request_record is not None else None,
            owner_canonical_user_id=expected_owner or effective_session.owner_canonical_user_id,
            request_record=request_record,
            redirected_from_session_key=archived_origin_key,
            redirected_from_title=archived_origin_title,
        )

    def project_protocol1_result(
        self,
        *,
        resolved: ResolvedProtocol1Delivery,
        rendered_text: str,
        event_id: str,
        message_type: str = "task",
        message_level: str = "info",
        attachments: tuple[UserNotificationAttachment, ...] = (),
    ) -> GatewayDeliveryEvent:
        """Build a channel-neutral delivery event strictly from gateway-resolved session state."""

        effective_text = rendered_text
        if resolved.redirected_from_session_key and is_web_chat_session(resolved.session):
            effective_text = append_archived_chat_footer(
                effective_text,
                archived_session_key=resolved.redirected_from_session_key,
                archived_title=resolved.redirected_from_title,
            )
        route = self._session_route(resolved.session)
        return GatewayDeliveryEvent(
            text=effective_text,
            session_key=resolved.session_key,
            channel_name=route.channel_name,
            user_id=route.user_id,
            chat_id=route.chat_id,
            thread_id=route.thread_id,
            conversation_id=resolved.conversation_id,
            scheduled_job_id=resolved.scheduled_job_id,
            correlation_id=resolved.correlation_id,
            original_message_id=resolved.original_message_id,
            message_type=message_type,
            message_level=message_level,
            attachments=attachments,
            event_id=event_id,
        )

    def _resolve_protocol1_scheduled_job_id(
        self,
        *,
        scheduled_job_id: str | None,
        conversation_id: str | None,
        session: SessionRecord,
        expected_owner: str | None = None,
    ) -> str | None:
        """Bind a scheduled job id only when its stored target belongs to the resolved session (C25)."""

        owner = expected_owner or session.owner_canonical_user_id
        if scheduled_job_id:
            target = self._delivery.get_scheduled_target(scheduled_job_id)
            if target is None:
                return scheduled_job_id
            if target.session_key == session.session_key and (
                not owner
                or not target.owner_canonical_user_id
                or target.owner_canonical_user_id == owner
            ):
                return scheduled_job_id
            return None
        if conversation_id:
            target = self._delivery.get_scheduled_target_by_conversation_id(conversation_id)
            if target is not None and target.session_key == session.session_key and (
                not owner
                or not target.owner_canonical_user_id
                or target.owner_canonical_user_id == owner
            ):
                return target.scheduled_job_id
        return None

    def _can_match_unowned_session(self, expected_owner: str | None) -> bool:
        """Allow ownerless legacy sessions only when ``expected_owner`` is None or the configured owner (F13)."""

        if expected_owner is None:
            return True
        default_owner = (self._settings.default_owner_canonical_user_id or "").strip()
        return bool(default_owner and expected_owner == default_owner)

    def _session_if_target_matches_ref(
        self,
        target: object | None,
        delivery_ref: str,
        *,
        expected_owner: str | None = None,
    ) -> SessionRecord | None:
        if target is None:
            return None
        target_owner = getattr(target, "owner_canonical_user_id", None)
        if expected_owner and target_owner and target_owner != expected_owner:
            return None
        target_session_key = getattr(target, "session_key", None)
        matched = self._session_if_ref_matches(target_session_key, delivery_ref)
        if matched is not None:
            return matched
        origin_session_key = getattr(target, "origin_session_key", None)
        if (
            origin_session_key
            and target_session_key
            and self._delivery_refs is not None
            and hmac.compare_digest(self._delivery_refs.ref(origin_session_key), delivery_ref)
        ):
            return self._sessions.get_session(target_session_key)
        return None

    def _match_scheduled_target_session_ref(
        self,
        *,
        delivery_ref: str,
        scheduled_job_id: str | None,
        conversation_id: str | None,
        expected_owner: str | None,
    ) -> SessionRecord | None:
        """Resolve ``delivery_ref`` strictly from registered ``gateway_scheduled_targets`` rows (F1, F12)."""

        if scheduled_job_id:
            matched = self._session_if_target_matches_ref(
                self._delivery.get_scheduled_target(scheduled_job_id),
                delivery_ref,
                expected_owner=expected_owner,
            )
            if matched is not None:
                return matched
        if conversation_id:
            matched = self._session_if_target_matches_ref(
                self._delivery.get_scheduled_target_by_conversation_id(conversation_id),
                delivery_ref,
                expected_owner=expected_owner,
            )
            if matched is not None:
                return matched
        for target in self._delivery.list_scheduled_targets(limit=_DELIVERY_REF_SCAN_LIMIT):
            matched = self._session_if_target_matches_ref(
                target,
                delivery_ref,
                expected_owner=expected_owner,
            )
            if matched is not None:
                return matched
        return None

    def is_registered_scheduled_target(
        self,
        *,
        delivery_ref: str | None,
        conversation_id: str | None = None,
    ) -> bool:
        """Return True iff ``delivery_ref`` matches a registered ``gateway_scheduled_targets`` row."""

        if not delivery_ref or self._delivery_refs is None:
            return False
        return (
            self._match_scheduled_target_session_ref(
                delivery_ref=delivery_ref,
                scheduled_job_id=None,
                conversation_id=conversation_id,
                expected_owner=None,
            )
            is not None
        )

    def peek_session_for_delivery_ref(self, *, delivery_ref: str) -> SessionRecord | None:
        """Read-only lookup of a gateway session matching ``delivery_ref`` without side effects (F14)."""

        if not delivery_ref or self._delivery_refs is None:
            return None
        session = self._match_default_target_session_ref(delivery_ref)
        if session is None:
            session = self._match_direct_session_ref(
                delivery_ref=delivery_ref,
                request_record=None,
                scheduled_job_id=None,
            )
        if session is None:
            session = self._scan_sessions_for_delivery_ref(
                delivery_ref=delivery_ref,
                expected_owner=None,
                scheduled_job_id=None,
                task_id=None,
            )
        if session is None:
            session = self._match_scheduled_target_session_ref(
                delivery_ref=delivery_ref,
                scheduled_job_id=None,
                conversation_id=None,
                expected_owner=None,
            )
        return session

    def _resolve_session_for_delivery_ref(
        self,
        *,
        delivery_ref: str,
        request_record: RequestRecord | None,
        scheduled_job_id: str | None,
        expected_owner: str | None,
        task_id: str | None,
        conversation_id: str | None,
        message_id: str | None,
        scheduled_targets_only: bool = False,
    ) -> SessionRecord:
        if self._delivery_refs is None:
            self._logger.error(
                "Gateway cannot resolve a protocol 1 delivery reference without DeliveryRefs configured. "
                "event=gateway_delivery_ref_resolver_missing delivery_ref=%s task_id=%s "
                "conversation_id=%s message_id=%s",
                delivery_ref,
                task_id or "-",
                conversation_id or "-",
                message_id or "-",
            )
            raise UnknownDeliveryRefError(
                "Gateway has no delivery-reference resolver configured.",
                delivery_ref=delivery_ref,
                task_id=task_id,
                conversation_id=conversation_id,
                message_id=message_id,
            )

        if scheduled_targets_only:
            session = self._match_scheduled_target_session_ref(
                delivery_ref=delivery_ref,
                scheduled_job_id=scheduled_job_id,
                conversation_id=conversation_id,
                expected_owner=expected_owner,
            )
        else:
            session = self._match_default_target_session_ref(delivery_ref)
            if session is None:
                session = self._match_direct_session_ref(
                    delivery_ref=delivery_ref,
                    request_record=request_record,
                    scheduled_job_id=scheduled_job_id,
                    expected_owner=expected_owner,
                )
            if session is None and request_record is None:
                session = self._match_scheduled_target_session_ref(
                    delivery_ref=delivery_ref,
                    scheduled_job_id=scheduled_job_id,
                    conversation_id=conversation_id,
                    expected_owner=expected_owner,
                )
            if session is None:
                session = self._scan_sessions_for_delivery_ref(
                    delivery_ref=delivery_ref,
                    expected_owner=expected_owner,
                    scheduled_job_id=scheduled_job_id,
                    task_id=task_id,
                )
        if session is None:
            self._logger.warning(
                "Gateway could not resolve protocol 1 delivery reference from its session records; refusing delivery. "
                "event=gateway_unknown_delivery_ref delivery_ref=%s task_id=%s conversation_id=%s "
                "scheduled_job_id=%s message_id=%s scheduled_targets_only=%s",
                delivery_ref,
                task_id or "-",
                conversation_id or "-",
                scheduled_job_id or "-",
                message_id or "-",
                scheduled_targets_only,
            )
            raise UnknownDeliveryRefError(
                f"Unknown delivery reference {delivery_ref!r}.",
                delivery_ref=delivery_ref,
                task_id=task_id,
                conversation_id=conversation_id,
                message_id=message_id,
            )
        return session

    def _session_if_ref_matches(self, session_key: str | None, delivery_ref: str) -> SessionRecord | None:
        if not session_key or self._delivery_refs is None:
            return None
        if not hmac.compare_digest(self._delivery_refs.ref(session_key), delivery_ref):
            return None
        return self._sessions.get_session(session_key)

    def _match_default_target_session_ref(self, delivery_ref: str) -> SessionRecord | None:
        """Resolve the owner's configured default target ONLY when ``delivery_ref`` matches its exact HMAC."""

        target_key = self._settings.default_target_session_key
        if self._delivery_refs is None or not target_key:
            return None
        if not hmac.compare_digest(
            self._delivery_refs.ref(target_key),
            delivery_ref,
        ):
            return None
        if self._resolve_default_target_session is not None:
            return self._resolve_default_target_session()
        return self._sessions.get_session(target_key)

    def _match_direct_session_ref(
        self,
        *,
        delivery_ref: str,
        request_record: RequestRecord | None,
        scheduled_job_id: str | None,
        expected_owner: str | None = None,
    ) -> SessionRecord | None:
        if request_record is not None:
            matched = self._session_if_ref_matches(request_record.session_key, delivery_ref)
            if matched is not None:
                return matched
        if scheduled_job_id:
            target = self._delivery.get_scheduled_target(scheduled_job_id)
            if target is not None:
                return self._session_if_target_matches_ref(
                    target,
                    delivery_ref,
                    expected_owner=expected_owner,
                )
        return None

    def _scan_sessions_for_delivery_ref(
        self,
        *,
        delivery_ref: str,
        expected_owner: str | None,
        scheduled_job_id: str | None,
        task_id: str | None,
    ) -> SessionRecord | None:
        assert self._delivery_refs is not None
        candidates = self._sessions.list_sessions(
            limit=_DELIVERY_REF_SCAN_LIMIT,
            owner_canonical_user_id=expected_owner,
        )
        for candidate in candidates:
            if hmac.compare_digest(self._delivery_refs.ref(candidate.session_key), delivery_ref):
                return candidate
        if len(candidates) >= _DELIVERY_REF_SCAN_LIMIT:
            self._logger.warning(
                "Delivery reference lookup reached the session scan limit without a match. "
                "event=gateway_delivery_ref_scan_limit_reached scope=%s person_id=%s limit=%d "
                "scheduled_job_id=%s task_id=%s",
                "person" if expected_owner is not None else "all",
                expected_owner or "-",
                _DELIVERY_REF_SCAN_LIMIT,
                scheduled_job_id or "-",
                task_id or "-",
            )
        if expected_owner is not None and self._can_match_unowned_session(expected_owner):
            unowned = self._sessions.list_unowned_sessions(limit=_DELIVERY_REF_SCAN_LIMIT)
            for candidate in unowned:
                if hmac.compare_digest(self._delivery_refs.ref(candidate.session_key), delivery_ref):
                    return candidate
        return None

    def _verify_protocol1_session_binding(
        self,
        *,
        session: SessionRecord,
        delivery_ref: str | None,
        request_record: RequestRecord | None,
        expected_owner: str | None,
        task_id: str | None,
        conversation_id: str | None,
        message_id: str | None,
        require_request_session_match: bool = True,
    ) -> None:
        if expected_owner:
            if session.owner_canonical_user_id is None:
                if not self._can_match_unowned_session(expected_owner):
                    self._logger.error(
                        "Protocol 1 delivery reference resolved to an unowned legacy session for a non-owner user; "
                        "refusing delivery. event=gateway_delivery_person_mismatch person_id=%s session_owner=- "
                        "task_id=%s message_id=%s",
                        expected_owner,
                        task_id or "-",
                        message_id or "-",
                    )
                    raise DeliveryPersonMismatch(expected_owner)
            elif session.owner_canonical_user_id != expected_owner:
                self._logger.error(
                    "Protocol 1 delivery reference resolved to another person's session; refusing delivery. "
                    "event=gateway_delivery_person_mismatch person_id=%s session_owner=%s task_id=%s message_id=%s",
                    expected_owner,
                    session.owner_canonical_user_id,
                    task_id or "-",
                    message_id or "-",
                )
                raise DeliveryPersonMismatch(expected_owner)
        if (
            require_request_session_match
            and request_record is not None
            and request_record.session_key
            and session.session_key != request_record.session_key
        ):
            self._logger.error(
                "Protocol 1 delivery_ref disagreed with the gateway's stored request session; refusing delivery. "
                "event=gateway_delivery_ref_request_mismatch delivery_ref=%s task_id=%s "
                "request_correlation_id=%s message_id=%s",
                delivery_ref or "-",
                task_id or "-",
                request_record.correlation_id,
                message_id or "-",
            )
            raise UnknownDeliveryRefError(
                "Delivery reference did not match the stored request's session.",
                delivery_ref=delivery_ref,
                task_id=task_id,
                conversation_id=conversation_id,
                message_id=message_id,
            )

    def _record_scheduled_target_for_session(
        self,
        *,
        scheduled_job_id: str,
        session: SessionRecord,
        conversation_id: str | None,
        person_id: str | None,
        correlation_id: str | None,
    ) -> None:
        metadata = _DeliveryMetadata(
            gateway_context=GatewayContext(canonical_user_id=person_id) if person_id else None,
            conversation_id=conversation_id,
            scheduled_job_id=scheduled_job_id,
            correlation_id=correlation_id,
            session_key=session.session_key,
        )
        self._record_scheduled_target(
            metadata=metadata,
            session=session,
            existing_target=None,
            target_checked=False,
        )

"""Show tool setup pages that arrive after the chat response has closed.

An agent task can ask for a setup page (sign-in, account link, team sign-in
app, outside step) after a permission approval ended the Web Chat HTTP
response, after an earlier page of the same ``set_up_tools`` run (including a
page still queued on the live reply's wait when it closed, which
``reply_leftovers`` passes on), or from delegated work that never had one. The gateway then opens the page for the
Web Chat session owner (``tool_setup.GatewayToolSetups``) and keeps the
page's own secret-free line in the transcript (its receipt, such as "Account
link form opened for Portainer (your account)."; an outside step's line also
keeps its catalog title, instructions and link). Bearer page links stay in
gateway memory and are read through the authenticated Website facet (Web
Chat's live events and the workflow page), never through delivery replay.

A page's card stays listed until that page itself ends (its
``ToolSetupRecord`` is no longer waiting), its expiry passes, or its task
ends (``request_service.request_task_ended``: a thread's request ends when its
run finishes, another request at a terminal status). The same rule decides
whether a new page for the task still opens. The pages of one task share a
chat request whose status each page's result changes, and the
team-lead-unavailable transition marks it ``manager_unavailable``, so that
status never decides a thread's card on its own (incident 2026-11-14:
finishing one page removed the other open pages' cards). A card
with a bearer link stays in memory at most ``BEARER_CARD_MAX_LIFETIME``.
Cards live only in gateway memory, so a gateway restart drops them: a broker
page is reported unwatched and offered again with a new card
(``tool_setup.recover_unwatched``), while an outside step keeps waiting with
only its history line and Mark Done on the workflow page.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from assistant_gateway.application.credential_workflow import GatewayCredentialWorkflow
from assistant_gateway.application.secure_results import REQUEST_STATUS_WAITING_FOR_CREDENTIAL
from assistant_gateway.application.request_service import (
    GatewayRequestService,
    request_task_ended,
)
from assistant_gateway.application.tool_setup import SETUP_STATUS_WAITING
from assistant_gateway.application.transcript_service import GatewayTranscriptService
from assistant_gateway.application.transient_presentation import PendingCredentialAction
from ua_kernel.gateway_domain.repositories import SessionRepository
from ua_kernel.gateway_domain.sessions import SessionRecord
from ua_kernel.gateway_domain.request_state import RequestRecord
from custom_messages.contracts.credentials_v1 import TOOL_SETUP_EXTERNAL_STEP, ToolSetupRequestV1
from custom_messages.contracts.envelope_v1 import MessageEnvelope


CREDENTIAL_HANDOFF_SOURCE_KIND = "credential_handoff"

# Why a card left the list (event=gateway_credential_handoff_card_closed reason=...).
CARD_CLOSED_EXPIRED = "expired"
CARD_CLOSED_TASK_ENDED = "task_ended"
CARD_CLOSED_PAGE_ENDED = "page_ended"
# Anomalies: a card is stored only after its chat request and page record exist.
CARD_CLOSED_REQUEST_MISSING = "request_missing"
CARD_CLOSED_PAGE_RECORD_MISSING = "page_record_missing"
_ANOMALOUS_CLOSINGS = frozenset({CARD_CLOSED_REQUEST_MISSING, CARD_CLOSED_PAGE_RECORD_MISSING})

# How long a card may keep a setup page's bearer link (sign-in, account link or
# team sign-in app page) in gateway memory, whatever expiry the broker
# reported. Every kind is bounded by default, so a page kind added later is
# too. Only an outside step is exempt: its card links to the catalog's approved
# https address (ExternalSetupStepV1 refuses sign-in details and key-like
# values) or the workflow page, which needs the owner's session, so it keeps
# its own expiry (tool_setup.EXTERNAL_STEP_ACTION_HOURS) and leaves when the
# person marks the step done or the task ends.
BEARER_CARD_MAX_LIFETIME = timedelta(minutes=31)


class ToolSetupHandoffs:
    """Bounded, process-local cards, one per page (module docstring).

    Request state and the page's transcript receipt prevent reminting a form
    after a restart or a redelivery.
    """

    def __init__(
        self,
        *,
        workflow: GatewayCredentialWorkflow,
        requests: GatewayRequestService,
        sessions: SessionRepository,
        transcript: GatewayTranscriptService,
        delivery_refs: Any = None,
    ) -> None:
        self._workflow = workflow
        self._requests = requests
        self._sessions = sessions
        self._transcript = transcript
        self._delivery_refs = delivery_refs
        self._pending: dict[str, PendingCredentialAction] = {}
        self._lock = asyncio.Lock()
        self._logger = logging.getLogger(__name__)

    def clear(self) -> None:
        """Discard bearer links when the gateway stops its broker pollers."""
        self._pending.clear()

    def pending_for_owner(self, owner: str) -> tuple[PendingCredentialAction, ...]:
        # Live-update reads call this from worker threads while the loop may
        # add forms, so the pending forms are copied before they are read
        # (website_handlers.off_loop).
        self._prune()
        return tuple(item for item in tuple(self._pending.values()) if item.owner == owner)

    def _prune(self) -> None:
        now = datetime.now(timezone.utc)
        for key, item in tuple(self._pending.items()):
            closing = self._closing(item, now)
            # Listings also run in worker threads: only the call that removes
            # the card reports it.
            if closing is not None and self._pending.pop(key, None) is not None:
                self._log_closed(item, *closing)

    def _closing(
        self, item: PendingCredentialAction, now: datetime
    ) -> tuple[str, str | None] | None:
        """Why the card leaves the list, with its page's status; None while its page still waits.

        set_up_tools opens a task's pages together, and they share one chat
        request whose status every page's result changes. So a card follows its
        own page record, and the chat request matters only once its task has
        ended (``request_task_ended``, the rule page admission uses too).
        Before, finishing one page removed every other open page's card
        (incident 2026-11-14), and a page ending while no team lead was known
        removed them too, because ``manager_unavailable`` counted as the end.
        """

        if item.expires_at <= now:
            return CARD_CLOSED_EXPIRED, None
        record = self._requests.get(item.correlation_id)
        if record is None:
            return CARD_CLOSED_REQUEST_MISSING, None
        if request_task_ended(record):
            return CARD_CLOSED_TASK_ENDED, None
        page_status = self._workflow.tool_setups.page_status(item.request_id)
        if page_status is None:
            return CARD_CLOSED_PAGE_RECORD_MISSING, None
        if page_status != SETUP_STATUS_WAITING:
            return CARD_CLOSED_PAGE_ENDED, page_status
        return None

    def _log_closed(self, item: PendingCredentialAction, reason: str, page_status: str | None) -> None:
        anomaly = reason in _ANOMALOUS_CLOSINGS
        self._logger.log(
            logging.WARNING if anomaly else logging.INFO,
            "%s event=gateway_credential_handoff_card_closed request_id=%s correlation_id=%s "
            "session_key=%s reason=%s page_status=%s",
            "Stopped showing a setup page's card because its chat request or page record is missing."
            if anomaly
            else "Stopped showing a setup page's card.",
            item.request_id,
            item.correlation_id,
            item.session_key,
            reason,
            page_status or "-",
        )

    async def try_present(self, envelope: MessageEnvelope) -> bool:
        content = envelope.msg_content
        if not isinstance(content, ToolSetupRequestV1):
            return False
        if not self._workflow.is_manager_sender(envelope):
            self._logger.warning(
                "event=gateway_credential_handoff_sender_rejected request_id=%s",
                content.setup_request_id,
            )
            return False
        # Serializing creation also makes concurrent redelivery idempotent.
        async with self._lock:
            return await self._present_tool_setup(envelope, content)

    async def _present_tool_setup(
        self, envelope: MessageEnvelope, content: ToolSetupRequestV1
    ) -> bool:
        meta = envelope.msg_meta
        if meta is None:
            return False
        correlation_id = str(meta.msg_correlation_id or "")
        record = self._requests.get(correlation_id)
        if record is None:
            record = self._admit_delegated_request(envelope, content)
            if record is None:
                return False
        session = self._validated_session(record, envelope, content)
        if session is None or not session.owner_canonical_user_id:
            self._logger.warning(
                "event=gateway_credential_handoff_lineage_rejected "
                "request_id=%s correlation_id=%s",
                content.setup_request_id,
                correlation_id,
            )
            return False
        self._prune()
        existing = self._pending.get(content.setup_request_id)
        if existing is not None:
            return existing.correlation_id == correlation_id
        # An already-issued form is not recreated after gateway restart. A
        # different request on the same still-waiting task is invalid, except
        # another setup page of a task that waits on its pages: set_up_tools
        # opens them all at once (owner's decision 2026-09-28).
        if record.status == REQUEST_STATUS_WAITING_FOR_CREDENTIAL and not self._workflow.tool_setups.is_new_sibling_page(
            content
        ):
            return False
        if (
            self._transcript.find_system_message(
                session_key=session.session_key,
                owner_canonical_user_id=session.owner_canonical_user_id,
                source_kind=CREDENTIAL_HANDOFF_SOURCE_KIND,
                source_id=content.setup_request_id,
            )
            is not None
        ):
            # A terminal handoff's safe receipt is also its replay tombstone.
            # Never reopen the form or send a second failure for redelivery.
            return True
        if request_task_ended(record):
            return False
        if len(self._pending) >= 256:
            self._logger.error("event=gateway_credential_handoff_capacity_reached")
            return False
        response = await self._workflow.tool_setups.start(
            request_content=content,
            request_envelope=envelope,
            correlation_id=correlation_id,
            conversation_id=record.conversation_id,
            session_key=session.session_key,
        )
        # tool_setups.start sends its own typed result when the page cannot
        # open, and returns the plain-language reason for the person.
        anchor = self._transcript.append_system_message(
            session=session,
            owner_canonical_user_id=session.owner_canonical_user_id,
            conversation_id=record.conversation_id,
            source_kind=CREDENTIAL_HANDOFF_SOURCE_KIND,
            source_id=content.setup_request_id,
            content=response.text,
            message_type=response.message_type,
            transcript_text=response.transcript_text,
        )
        action = response.transient_action
        if action is not None:
            self._pending[content.setup_request_id] = PendingCredentialAction(
                owner=session.owner_canonical_user_id,
                session_key=session.session_key,
                correlation_id=correlation_id,
                request_id=content.setup_request_id,
                anchor=anchor,
                expires_at=_card_expiry(content.kind, action.expires_at_utc or ""),
                action=action,
            )
            self._logger.info(
                "event=gateway_credential_handoff_presented request_id=%s "
                "correlation_id=%s session_key=%s",
                content.setup_request_id,
                correlation_id,
                session.session_key,
            )
        return True

    def _admit_delegated_request(
        self, envelope: MessageEnvelope, content: ToolSetupRequestV1
    ) -> RequestRecord | None:
        """Give delegated work its own wait without changing the chat task.

        The manager sent the request (checked by ``try_present``) for the
        owner of an active Web Chat session in the same conversation. No
        further approval is needed: the person still signs in or chooses the
        credential on the broker's page, and setting a tool up grants no access.
        """
        meta = envelope.msg_meta
        context = meta.gateway_context if meta is not None else None
        if (
            meta is None
            or context is None
            or not meta.msg_correlation_id
            or not meta.conversation_id
        ):
            return None
        session = self._sessions.get_session_by_conversation_id(meta.conversation_id)
        if (
            session is None
            or session.status != "active"
            or session.channel_name != "website"
            or session.chat_id != "web-chat"
            or not session.owner_canonical_user_id
            or context.canonical_user_id != session.owner_canonical_user_id
            or meta.conversation_id != session.conversation_id
            or (
                context.delivery_ref
                and self._delivery_refs is not None
                and not hmac.compare_digest(
                    self._delivery_refs.ref(session.session_key),
                    context.delivery_ref,
                )
            )
        ):
            return None
        self._requests.record(
            correlation_id=meta.msg_correlation_id,
            session_key=session.session_key,
            request_kind=CREDENTIAL_HANDOFF_SOURCE_KIND,
            request_text=content.reason,
            conversation_id=meta.conversation_id,
            followup_to_task_id=content.parent_task_id,
            owner_canonical_user_id=session.owner_canonical_user_id,
        )
        self._logger.info(
            "event=gateway_delegated_credential_handoff_admitted request_id=%s task_id=%s correlation_id=%s",
            content.setup_request_id, content.parent_task_id, meta.msg_correlation_id,
        )
        return self._requests.get(meta.msg_correlation_id)

    def _validated_session(
        self,
        record: RequestRecord,
        envelope: MessageEnvelope,
        content: ToolSetupRequestV1,
    ) -> SessionRecord | None:
        session = self._sessions.get_session(record.session_key)
        meta = envelope.msg_meta
        if meta is None:
            return None
        context = meta.gateway_context
        # Persisted request identity is authoritative; envelope hints may only
        # agree with it.
        if (
            session is None
            or session.status != "active"
            or session.channel_name != "website"
            or session.chat_id != "web-chat"
            or not session.owner_canonical_user_id
            or record.owner_canonical_user_id != session.owner_canonical_user_id
            or record.conversation_id != meta.conversation_id
            or record.conversation_id != session.conversation_id
            or (record.active_task_id or record.followup_to_task_id)
            != content.parent_task_id
            or not content.parent_task_id
            or (
                context
                and context.delivery_ref
                and self._delivery_refs is not None
                and not hmac.compare_digest(
                    self._delivery_refs.ref(session.session_key),
                    context.delivery_ref,
                )
            )
            or (
                context and context.canonical_user_id != session.owner_canonical_user_id
            )
        ):
            return None
        return session


def _card_expiry(kind: str, expires_at_utc: str) -> datetime:
    """When a card leaves the list: its action's expiry, bounded for bearer links (BEARER_CARD_MAX_LIFETIME)."""

    expires_at = datetime.fromisoformat(expires_at_utc)
    if kind == TOOL_SETUP_EXTERNAL_STEP:
        return expires_at
    return min(expires_at, datetime.now(timezone.utc) + BEARER_CARD_MAX_LIFETIME)

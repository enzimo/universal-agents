"""Application-owned terminal-response orchestration.

A request's reply wait ends at the first message that answers it, for example
the first setup page. Messages the team lead already sent behind it are
passed on when the wait closes (``reply_leftovers``).

Guidance for a running request is sent by ``thread_guidance``.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import sqlite3
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol

from assistant_gateway.application.credential_handoff import ToolSetupHandoffs
from assistant_gateway.application.credential_workflow import (
    GatewayCredentialWorkflow,
)
from assistant_gateway.application.delivery_presentation import (
    GatewayDeliveryPresentation,
)
from assistant_gateway.application.manager_client import GatewayManagerClient
from assistant_gateway.application.pending_questions import (
    GatewayPendingQuestions,
    QuestionDisplay,
)
from assistant_gateway.application.reply_leftovers import ArrivalRoute
from assistant_gateway.application.request_context import (
    GatewayAuthorityTokenUnavailable,
    SIGNER_UNAVAILABLE_USER_MESSAGE,
)
from assistant_gateway.application.request_service import GatewayRequestService
from assistant_gateway.application.response_models import GatewayResponse
from ua_kernel.gateway_domain.request_state import (
    RequestRecord,
)
from ua_kernel.gateway_domain.repositories import SessionRepository
from custom_messages.contracts.control_v1 import AgentStatus, SystemStatusMessage
from custom_messages.contracts.credentials_v1 import (
    SecureCredentialCollectionRequest,
    ToolSetupRequestV1,
)
from custom_messages.contracts.delivery_v1 import UserNotification, UserNotificationAttachment
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskQuery
from custom_messages.enums import MessageMetaType, RequesterType, RoutingType
from custom_messages.presentation.task_query import render_task_query_text


QueryHandler = Callable[[TaskQuery], Awaitable[str] | str]
ReplyToTaskQuery = Callable[..., Awaitable[None]]
RenderEnvelope = Callable[[MessageEnvelope], str]
CommitTerminalResponse = Callable[[GatewayResponse, Callable[[], None]], None]

_TERMINAL_COMMIT_ATTEMPTS = 3
_TERMINAL_COMMIT_RETRY_DELAYS = (0.02, 0.05)
_TRANSIENT_POSTGRES_SQLSTATES = frozenset({"40P01", "40001", "55P03"})
_TRANSIENT_POSTGRES_ERROR_NAMES = frozenset(
    {"DeadlockDetected", "SerializationFailure", "LockNotAvailable", "OperationalError"}
)


def _is_transient_db_error(exc: BaseException) -> bool:
    """Whether ``exc`` is a transient SQLite/PostgreSQL lock or serialization error."""

    if isinstance(exc, sqlite3.OperationalError):
        detail = str(exc).lower()
        return "locked" in detail or "busy" in detail
    sqlstate = getattr(exc, "sqlstate", None)
    if isinstance(sqlstate, str) and sqlstate in _TRANSIENT_POSTGRES_SQLSTATES:
        return True
    exc_type = type(exc)
    return (
        exc_type.__module__.startswith("psycopg")
        and exc_type.__name__ in _TRANSIENT_POSTGRES_ERROR_NAMES
    )


class ResolveAttachments(Protocol):
    def __call__(
        self, content: object, *, person_id: str | None
    ) -> tuple[UserNotificationAttachment, ...]: ...


ManagerUnavailableText = Callable[[], str]

# The reply to a message the gateway could not hand to the message server
# because it was reconnecting for longer than a publish waits
# (ports.GatewayMessageServerReconnecting). Nothing was sent, so the
# person sends it again.
MESSAGE_NOT_SENT_RECONNECTING_TEXT = (
    "Your message was not sent because the gateway is reconnecting to the "
    "message server. Please send it again in a moment."
)


@dataclass(frozen=True)
class GatewayResponseCoordinatorSettings:
    """Stable identity and timeout settings for response coordination."""

    gateway_instance_name: str
    user_display_name: str
    response_route: str
    request_timezone: str
    request_timeout_seconds: float


class GatewayResponseCoordinator:
    """Own correlated response interpretation for one waiting request."""

    def __init__(
        self,
        *,
        settings: GatewayResponseCoordinatorSettings,
        manager_client: GatewayManagerClient,
        request_service: GatewayRequestService,
        session_repository: SessionRepository,
        credential_workflow: GatewayCredentialWorkflow,
        credential_handoffs: ToolSetupHandoffs,
        questions: GatewayPendingQuestions,
        reply_to_task_query: ReplyToTaskQuery,
        render_envelope: RenderEnvelope,
        resolve_attachments: ResolveAttachments,
        manager_unavailable_text: ManagerUnavailableText,
        on_request_finished: Callable[[], None] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._manager_client = manager_client
        self._request_service = request_service
        self._session_repository = session_repository
        self._credential_workflow = credential_workflow
        self._credential_handoffs = credential_handoffs
        self._questions = questions
        self._reply_to_task_query = reply_to_task_query
        # Guidance still held for a request is settled when it ends (thread_guidance).
        self._on_request_finished = on_request_finished
        self._render_envelope = render_envelope
        self._resolve_attachments = resolve_attachments
        self._manager_unavailable_text = manager_unavailable_text
        self._logger = logger or logging.getLogger(__name__)

    async def await_terminal_response(
        self,
        *,
        correlation_id: str,
        session_key: str,
        query_handler: QueryHandler | None,
        response_task_id: str | None = None,
        commit_terminal_response: CommitTerminalResponse | None = None,
    ) -> GatewayResponse:
        queue = self._manager_client.get_response_channel(correlation_id, task_id=response_task_id)
        timeout_seconds = self._settings.request_timeout_seconds
        timeout_label = f"{timeout_seconds:g}"
        while True:
            try:
                envelope = await asyncio.wait_for(
                    queue.get(),
                    timeout=timeout_seconds,
                )
            except asyncio.TimeoutError as exc:
                self._request_service.update_task_status(
                    correlation_id,
                    "timed_out",
                    task_id=response_task_id,
                )
                raise TimeoutError(
                    "Timed out after "
                    f"{timeout_label}s waiting for a terminal manager response."
                ) from exc
            content = envelope.msg_content
            conversation_id = (
                envelope.msg_meta.conversation_id if envelope.msg_meta else None
            )

            if (
                isinstance(content, Task)
                and content.task_type == MessageMetaType.RESPONSE
            ):
                return await self._complete_terminal_task_response(
                    envelope=envelope,
                    content=content,
                    correlation_id=correlation_id,
                    conversation_id=conversation_id,
                    session_key=session_key,
                    commit_terminal_response=commit_terminal_response,
                )

            if (
                isinstance(content, TaskQuery)
                and content.query_type == MessageMetaType.REQUEST
            ):
                rendered_query = render_task_query_text(content)
                if query_handler is None:
                    header = getattr(envelope, "msg_header", None)
                    arrival = self._questions.ask(
                        session_key=session_key,
                        correlation_id=correlation_id,
                        conversation_id=conversation_id,
                        query=content,
                        rendered_text=rendered_query,
                        asking_agent_id=getattr(header, "from_agent_id", None),
                        asking_agent_role=getattr(header, "asking_agent_role", None),
                    )
                    if arrival.display == QuestionDisplay.NOTHING:
                        continue  # a repeat of an ended question; keep waiting
                    return GatewayResponse(
                        correlation_id=correlation_id,
                        conversation_id=conversation_id,
                        task_id=content.parent_task_id,
                        message_type=arrival.message_type,
                        text=arrival.text,
                        raw_envelope=envelope,
                        attachments=(
                            self._attachments_for(content, correlation_id)
                            if arrival.display == QuestionDisplay.QUESTION
                            else ()
                        ),
                    )
                response_text = query_handler(content)
                if inspect.isawaitable(response_text):
                    response_text = await response_text
                header = getattr(envelope, "msg_header", None)
                try:
                    await self._reply_to_task_query(
                        content,
                        correlation_id=correlation_id,
                        response_text=str(response_text),
                        session_key=session_key,
                        conversation_id=conversation_id,
                        asking_agent_id=getattr(header, "from_agent_id", None),
                        asking_agent_role=getattr(header, "asking_agent_role", None),
                    )
                except GatewayAuthorityTokenUnavailable:
                    self._logger.warning(
                        "Could not sign an interactive query answer yet; returning starting-up notice. "
                        "event=gateway_query_handler_signer_unavailable correlation_id=%s task_query_id=%s",
                        correlation_id,
                        content.task_query_id,
                    )
                    return GatewayResponse(
                        correlation_id=correlation_id,
                        conversation_id=conversation_id,
                        task_id=content.parent_task_id,
                        message_type="system_status",
                        text=SIGNER_UNAVAILABLE_USER_MESSAGE,
                        raw_envelope=envelope,
                    )
                continue

            if (
                isinstance(content, SecureCredentialCollectionRequest)
                and content.request_type == MessageMetaType.REQUEST
            ):
                return await self._credential_workflow.start_collection(
                    request_content=content,
                    request_envelope=envelope,
                    correlation_id=correlation_id,
                    conversation_id=conversation_id,
                    session_key=session_key,
                )

            if (
                isinstance(content, ToolSetupRequestV1)
                and content.request_type == MessageMetaType.REQUEST
            ):
                return await self._credential_workflow.tool_setups.start(
                    request_content=content,
                    request_envelope=envelope,
                    correlation_id=correlation_id,
                    conversation_id=conversation_id,
                    session_key=session_key,
                )

            if isinstance(content, UserNotification):
                return self._response(
                    correlation_id=correlation_id,
                    conversation_id=conversation_id,
                    task_id=getattr(content, "source_task_id", None),
                    message_type=GatewayDeliveryPresentation.message_type(content),
                    envelope=envelope,
                )

            if isinstance(content, AgentStatus):
                return self._response(
                    correlation_id=correlation_id,
                    conversation_id=conversation_id,
                    task_id=None,
                    message_type="status",
                    envelope=envelope,
                )

            if isinstance(content, SystemStatusMessage):
                return GatewayResponse(
                    correlation_id=correlation_id,
                    conversation_id=conversation_id,
                    task_id=None,
                    message_type="system_status",
                    text=content.system_status,
                    raw_envelope=envelope,
                    attachments=self._attachments_for(content, correlation_id),
                )

    async def handle_unmatched_credential_request(
        self, envelope: MessageEnvelope
    ) -> bool:
        """Show late Website setup pages; fail unreachable requests closed."""

        if await self._credential_handoffs.try_present(envelope):
            return True
        return await self.fail_credential_request_closed(envelope)

    async def fail_lost_credential_request(self, envelope: MessageEnvelope) -> None:
        """Tell the task about a setup, form or signup request that a leftover pass gave up on or shutdown cut off.

        ``reply_leftovers`` calls this for each response-route leftover it did not
        pass on. A setup page that already has a record is not refused: it opened,
        and its own result, expiry or restart recovery reaches the task. Any other
        kind of message is left alone.
        """

        content = envelope.msg_content
        if (
            isinstance(content, ToolSetupRequestV1)
            and self._credential_workflow.tool_setups.page_status(content.setup_request_id) is not None
        ):
            self._logger.info(
                "A setup page that was not fully passed on had already opened; its own result reaches the task. "
                "event=gateway_lost_setup_page_already_open setup_request_id=%s task_id=%s",
                content.setup_request_id,
                content.parent_task_id,
            )
            return
        await self.fail_credential_request_closed(envelope)

    async def fail_credential_request_closed(self, envelope: MessageEnvelope) -> bool:
        """Tell the task its setup or credential form request cannot be shown; False for any other message."""

        content = envelope.msg_content
        if not isinstance(
            content,
            (
                SecureCredentialCollectionRequest,
                ToolSetupRequestV1,
            ),
        ):
            return False
        meta = envelope.msg_meta
        correlation_id = str(getattr(meta, "msg_correlation_id", None) or "").strip()
        conversation_id = getattr(meta, "conversation_id", None)
        request_record = (
            self._request_service.get(correlation_id) if correlation_id else None
        )
        session_key = str(
            (request_record.session_key if request_record is not None else None)
            or ""
        ).strip()
        if not session_key and conversation_id:
            session = self._session_repository.get_session_by_conversation_id(
                conversation_id
            )
            session_key = session.session_key if session is not None else ""
        if not correlation_id or not session_key:
            self._logger.error(
                "Unmatched credential request lacked durable gateway lineage. "
                "event=gateway_unmatched_credential_request_lineage_missing "
                "correlation_id=%s conversation_id=%s content_type=%s",
                correlation_id or "-",
                conversation_id or "-",
                type(content).__name__,
            )
            return True
        self._logger.warning(
            "Failing an unmatched credential request instead of presenting an "
            "unusable form prompt. event=gateway_unmatched_credential_request_failed_closed "
            "correlation_id=%s conversation_id=%s session_key=%s content_type=%s",
            correlation_id,
            conversation_id or "-",
            session_key,
            type(content).__name__,
        )
        if isinstance(content, SecureCredentialCollectionRequest):
            await self._credential_workflow.fail_unmatched_collection_request(
                request_content=content,
                request_envelope=envelope,
                correlation_id=correlation_id,
                conversation_id=conversation_id,
                session_key=session_key,
            )
        else:
            await self._credential_workflow.tool_setups.fail_unmatched(
                request_content=content,
                request_envelope=envelope,
                correlation_id=correlation_id,
                conversation_id=conversation_id,
                session_key=session_key,
            )
        return True

    async def queue_manager_unavailable(
        self, correlation_id: str, *, message: str | None = None
    ) -> None:
        if not self._manager_client.has_pending_response(correlation_id):
            return
        request_record = self._request_service.mark_manager_unavailable(correlation_id)
        await self._queue_system_status(
            correlation_id,
            text=message or self._manager_unavailable_text(),
            request_record=request_record,
        )

    async def queue_not_sent_reconnecting(self, correlation_id: str) -> None:
        """Answer a request the gateway never sent because the message server was reconnecting.

        Like ``queue_manager_unavailable``, the terminal reply reaches every
        channel through the request's own reply wait, so the chat history and
        Web Chat's Retry show it.
        """

        if not self._manager_client.has_pending_response(correlation_id):
            return
        request_record = self._request_service.mark_not_sent(correlation_id)
        await self._queue_system_status(
            correlation_id,
            text=MESSAGE_NOT_SENT_RECONNECTING_TEXT,
            request_record=request_record,
        )

    async def _queue_system_status(
        self,
        correlation_id: str,
        *,
        text: str,
        request_record: RequestRecord | None,
    ) -> None:
        await self._manager_client.queue_response(
            correlation_id,
            MessageEnvelope(
                msg_content=SystemStatusMessage(system_status=text),
                msg_meta=MessageMeta(
                    from_agent_name=(f"{self._settings.gateway_instance_name}_gateway"),
                    msg_correlation_id=correlation_id,
                    conversation_id=(
                        request_record.conversation_id if request_record else None
                    ),
                    requester_type=RequesterType.AGENT_REQUESTER,
                    is_response_requested=False,
                ),
                msg_header=MessageHeader(
                    from_agent_id=self._settings.response_route,
                    to_routing_path=RoutingType.NULL_ROUTE,
                    agent_signature="",
                ),
            ),
            route=ArrivalRoute.GATEWAY,
        )

    async def _complete_terminal_task_response(
        self,
        *,
        envelope: MessageEnvelope,
        content: Task,
        correlation_id: str,
        conversation_id: str | None,
        session_key: str,
        commit_terminal_response: CommitTerminalResponse | None,
    ) -> GatewayResponse:
        """Build, finish, and optionally persist a terminal Task(RESPONSE).

        Once a terminal reply is dequeued and claimed, no redelivery follows.
        Transient lock/deadlock errors during atomic commit are retried briefly
        (handling short contention, not a prolonged database outage). On retry
        exhaustion or cancellation during backoff sleep, one final synchronous
        atomic commit is attempted before falling back to finishing the request
        alone (logging ``reply_omitted=true`` when the reply could not be saved).
        Open questions for the task are always ended and the post-finish
        callback always runs so the thread cannot stay stuck running.
        """

        manager_agent_id = (
            envelope.msg_header.from_agent_id or self._manager_client.manager_id
        )

        def _finish_request() -> None:
            self._request_service.transition_with_session_lineage(
                correlation_id=correlation_id,
                status="completed",
                session_key=session_key,
                conversation_id=conversation_id,
                last_task_id=content.task_id,
                manager_agent_id=manager_agent_id,
                finished_task_id=content.task_id,
            )

        def _run_fallback_finish() -> None:
            try:
                _finish_request()
            except Exception as finish_exc:
                self._logger.error(
                    "Fallback request completion failed after terminal reply error. "
                    "event=gateway_terminal_response_fallback_finish_failed "
                    "correlation_id=%s task_id=%s session_key=%s error=%s",
                    correlation_id,
                    content.task_id or "-",
                    session_key,
                    finish_exc,
                )

        async def _notify_request_finished(*, suppress_errors: bool) -> None:
            try:
                await self._questions.task_finished(
                    correlation_id=correlation_id, task_id=content.task_id
                )
            except (Exception, asyncio.CancelledError) as notify_exc:
                if not suppress_errors:
                    raise
                self._logger.error(
                    "Closing task questions failed after terminal reply error. "
                    "event=gateway_terminal_response_cleanup_failed "
                    "correlation_id=%s task_id=%s session_key=%s error=%s",
                    correlation_id,
                    content.task_id or "-",
                    session_key,
                    notify_exc,
                )
            if self._on_request_finished is not None:
                try:
                    self._on_request_finished()
                except Exception as callback_exc:
                    if not suppress_errors:
                        raise
                    self._logger.error(
                        "Post-finish callback failed after terminal reply error. "
                        "event=gateway_terminal_response_cleanup_failed "
                        "correlation_id=%s task_id=%s session_key=%s error=%s",
                        correlation_id,
                        content.task_id or "-",
                        session_key,
                        callback_exc,
                    )

        request_finished = False
        built_response: GatewayResponse | None = None
        try:
            if commit_terminal_response is None:
                _finish_request()
                request_finished = True
                response = self._response(
                    correlation_id=correlation_id,
                    conversation_id=conversation_id,
                    task_id=content.task_id,
                    message_type="task",
                    envelope=envelope,
                )
                built_response = response
            else:
                response = self._response(
                    correlation_id=correlation_id,
                    conversation_id=conversation_id,
                    task_id=content.task_id,
                    message_type="task",
                    envelope=envelope,
                )
                built_response = response
                await self._commit_terminal_response_with_retry(
                    commit_terminal_response=commit_terminal_response,
                    response=response,
                    finish_request=_finish_request,
                    correlation_id=correlation_id,
                    task_id=content.task_id,
                    session_key=session_key,
                )
                request_finished = True
        except BaseException as exc:
            # On retry exhaustion or cancellation during backoff sleep, try one final
            # synchronous atomic commit so a reply is not omitted unnecessarily.
            final_commit_succeeded = False
            if (
                not request_finished
                and commit_terminal_response is not None
                and built_response is not None
                and (
                    isinstance(exc, asyncio.CancelledError)
                    or (isinstance(exc, Exception) and _is_transient_db_error(exc))
                )
            ):
                try:
                    commit_terminal_response(built_response, _finish_request)
                    request_finished = True
                    final_commit_succeeded = True
                except Exception as final_exc:
                    self._logger.warning(
                        "Final synchronous terminal reply commit before fallback also failed. "
                        "event=gateway_terminal_response_final_commit_failed "
                        "correlation_id=%s task_id=%s session_key=%s error=%s",
                        correlation_id,
                        content.task_id or "-",
                        session_key,
                        final_exc,
                    )
            if final_commit_succeeded and built_response is not None and isinstance(exc, Exception):
                # Final synchronous retry succeeded after transient backoff exhaustion.
                await _notify_request_finished(suppress_errors=False)
                return built_response
            reply_omitted = not request_finished and commit_terminal_response is not None
            if isinstance(exc, Exception):
                self._logger.error(
                    "Failed to build or commit terminal reply with request completion; "
                    "finishing request so the thread does not remain stuck running. "
                    "event=gateway_terminal_response_commit_failed "
                    "reply_omitted=%s correlation_id=%s task_id=%s session_key=%s error=%s",
                    "true" if reply_omitted else "false",
                    correlation_id,
                    content.task_id or "-",
                    session_key,
                    exc,
                )
            else:
                self._logger.warning(
                    "Terminal reply completion interrupted; finishing request so the "
                    "thread does not remain stuck running. "
                    "event=gateway_terminal_response_commit_interrupted "
                    "reply_omitted=%s correlation_id=%s task_id=%s session_key=%s error=%s",
                    "true" if reply_omitted else "false",
                    correlation_id,
                    content.task_id or "-",
                    session_key,
                    type(exc).__name__,
                )
            if not request_finished:
                _run_fallback_finish()
            await _notify_request_finished(suppress_errors=True)
            raise

        await _notify_request_finished(suppress_errors=False)
        return response

    async def _commit_terminal_response_with_retry(
        self,
        *,
        commit_terminal_response: CommitTerminalResponse,
        response: GatewayResponse,
        finish_request: Callable[[], None],
        correlation_id: str,
        task_id: str | None,
        session_key: str,
    ) -> None:
        """Persist reply + finish atomically with bounded retries on transient lock/deadlock errors."""

        for attempt in range(1, _TERMINAL_COMMIT_ATTEMPTS + 1):
            try:
                commit_terminal_response(response, finish_request)
                return
            except Exception as exc:
                if attempt < _TERMINAL_COMMIT_ATTEMPTS and _is_transient_db_error(exc):
                    self._logger.warning(
                        "Transient database error committing terminal reply; retrying. "
                        "event=gateway_terminal_response_commit_retry attempt=%d attempts=%d "
                        "correlation_id=%s task_id=%s session_key=%s error=%s",
                        attempt,
                        _TERMINAL_COMMIT_ATTEMPTS,
                        correlation_id,
                        task_id or "-",
                        session_key,
                        exc,
                    )
                    await asyncio.sleep(_TERMINAL_COMMIT_RETRY_DELAYS[attempt - 1])
                    continue
                raise

    def _response(
        self,
        *,
        correlation_id: str,
        conversation_id: str | None,
        task_id: str | None,
        message_type: str,
        envelope: MessageEnvelope,
    ) -> GatewayResponse:
        return GatewayResponse(
            correlation_id=correlation_id,
            conversation_id=conversation_id,
            task_id=task_id,
            message_type=message_type,
            text=self._render_envelope(envelope),
            raw_envelope=envelope,
            attachments=self._attachments_for(envelope.msg_content, correlation_id),
        )

    def _attachments_for(
        self, content: object, correlation_id: str
    ) -> tuple[UserNotificationAttachment, ...]:
        """Attachments from the folders of the person who made this request.

        The person comes from the gateway's own request record, not from
        metadata in the manager's reply.
        """

        record = self._request_service.get(correlation_id)
        person_id = record.owner_canonical_user_id if record is not None else None
        return self._resolve_attachments(content, person_id=person_id)

"""Interactive user message submission application.

A thread (one session conversation) runs one request at a time. A message in
a thread whose request still runs is guidance for that request
(``thread_guidance``); otherwise it starts the thread's next request. Which
request runs is read from durable request state, never from whether a reply
wait happens to be open.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable

from access_control.ownership import request_context_id
from assistant_gateway.application.local_responses import (
    GatewayLocalResponseFactory,
)
from assistant_gateway.application.manager_client import GatewayManagerClient
from assistant_gateway.application.ports import GatewayIdGenerator
from ua_kernel.gateway_domain.protocol1_ports import (
    GatewayProtocol1WorkPort,
    GatewayTaskRequestDispatch,
)
from assistant_gateway.application.request_context import (
    GatewayAdmissionDecision,
    GatewayAuthorityTokenUnavailable,
    GatewayRequestContextService,
    GatewayRequestRoute,
)
from assistant_gateway.application.request_service import GatewayRequestService
from assistant_gateway.application.response_coordinator import (
    CommitTerminalResponse,
    GatewayResponseCoordinator,
    QueryHandler,
)
from assistant_gateway.application.response_models import GatewayResponse
from assistant_gateway.application.session_service import (
    GatewaySessionRoute,
    GatewaySessionService,
)
from assistant_gateway.application.task_progress import (
    GatewayTaskProgressRequest,
    GatewayTaskProgressService,
)
from assistant_gateway.application.thread_guidance import GatewayThreadGuidance
from assistant_gateway.application.transcript_service import (
    GatewayTranscriptService,
    TranscriptRequestRecord,
    gateway_response_from_transcript,
    record_sent_knowledge_view_summary,
    summarize_knowledge_view,
)
from ua_kernel.gateway_domain.transcript import (
    TRANSCRIPT_SOURCE_GATEWAY_RESPONSE,
    TRANSCRIPT_SOURCE_GUIDANCE_ANSWER,
    GatewayTranscriptMessage,
)
from ua_kernel.gateway_domain.sessions import SavedAskSessionLockedError, SessionRecord
from ua_kernel.gateway_domain.request_state import (
    GUIDANCE_STATUS_HELD,
    REQUEST_KIND_INTERACTIVE,
    REQUEST_KIND_TASK_STEERING,
    RUN_STATE_RUNNING,
    RequestRecord,
    ThreadRequestRunning,
)
from assistant_gateway.inbound_attachments import attachment_debug_summary
from ua_kernel.gateway_domain.repositories import SessionRepository
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from assistant_gateway.application.ports import GatewayMessageServerReconnecting
from custom_messages.contracts.conversation_reference_v1 import ConversationReferenceV1
from custom_messages.contracts.knowledge_view_v1 import KnowledgeView
from custom_messages.contracts.replied_message_v1 import RepliedMessage
from custom_messages.contracts.routing_v1 import DELIVERY_MODE_INTERACTIVE, GatewayContext
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType


@dataclass(frozen=True)
class GatewayInteractiveSubmissionSettings:
    """Stable settings required to submit interactive work."""

    response_route: str
    default_session_key: str
    default_owner_canonical_user_id: str


@dataclass(frozen=True)
class GatewayInteractiveSubmissionRequest:
    """One normalized interactive user message."""

    text: str
    session_key: str | None = None
    conversation_id: str | None = None
    route: GatewayRequestRoute = GatewayRequestRoute()
    query_handler: QueryHandler | None = None
    attachments: tuple[UserTaskAttachment, ...] = ()
    # The chat message this one replies to, for the agent (replied_message_v1).
    replied_message: RepliedMessage | None = None
    # The /knowledge page view the signed-in person sent with this Web Chat message (knowledge_view_v1).
    knowledge_view: KnowledgeView | None = None
    # Prior conversations explicitly referenced by the signed-in person (conversation_reference_v1).
    referenced_conversations: tuple[ConversationReferenceV1, ...] = ()


@dataclass(frozen=True)
class _ThreadMessage:
    """One message after its session, conversation and requester are resolved."""

    request: GatewayInteractiveSubmissionRequest
    session: SessionRecord
    route: GatewayRequestRoute
    conversation_id: str | None
    # The conversation's previous task, which a new request follows up on.
    followup_to_task_id: str | None
    requester_display_name: str
    request_timezone: str


@runtime_checkable
class GatewayPersonalSetupGate(Protocol):
    """A new person's first-time setup (``assistant_gateway.personal_setup``)."""

    async def before_request(self, person_id: str, *, session: SessionRecord) -> str | None:
        """The reply to send instead of running the message, or None to run it (the setup list may be posted)."""


class GatewayInteractiveSubmissionService:
    """Own admission, routing, follow-up, steering, and task publication."""

    def __init__(
        self,
        *,
        settings: GatewayInteractiveSubmissionSettings,
        sessions: GatewaySessionService,
        session_repository: SessionRepository,
        request_context: GatewayRequestContextService,
        requests: GatewayRequestService,
        manager: GatewayManagerClient,
        responses: GatewayResponseCoordinator,
        guidance: GatewayThreadGuidance,
        progress: GatewayTaskProgressService,
        local_responses: GatewayLocalResponseFactory,
        id_generator: GatewayIdGenerator,
        refresh_delivery_preferences: Callable[[], None],
        transcript: GatewayTranscriptService,
        personal_setup: GatewayPersonalSetupGate,
        request_sent: Callable[[str], None] = lambda task_id: None,
        protocol1_work: GatewayProtocol1WorkPort | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._sessions = sessions
        self._session_repository = session_repository
        self._request_context = request_context
        self._requests = requests
        self._manager = manager
        self._responses = responses
        self._guidance = guidance
        self._progress = progress
        self._local_responses = local_responses
        self._id_generator = id_generator
        self._refresh_delivery_preferences = refresh_delivery_preferences
        self._transcript = transcript
        self._personal_setup = personal_setup
        # Told the request's task once the team lead has it (Web Chat's agent trail, request_agents_service).
        self._request_sent = request_sent
        self._protocol1_work = protocol1_work
        self._logger = logger or logging.getLogger(__name__)

    async def submit(
        self,
        request: GatewayInteractiveSubmissionRequest,
    ) -> GatewayResponse:
        self._refresh_delivery_preferences()
        admission = self._request_context.admit_interactive_route(request.route)
        if not admission.allowed:
            self._log_admission_rejection(request.route, admission)
            return self._local_responses.create(
                text=admission.message or "Access denied."
            )
        try:
            session = self._resolve_session(request)
        except PermissionError:
            self._logger.warning(
                "Gateway rejected request for session outside requester owner scope. "
                "event=gateway_session_owner_access_denied session_key=%s "
                "channel_name=%s user_id=%s chat_id=%s",
                request.session_key,
                request.route.channel_name,
                request.route.user_id,
                request.route.chat_id,
            )
            return self._local_responses.create(text="Thread not found.")

        if session.saved_knowledge_page is not None:
            raise SavedAskSessionLockedError(
                "This Ask conversation was saved to a knowledge page and can no longer receive messages.",
                saved_knowledge_page=session.saved_knowledge_page,
            )

        presentation = self._request_context.requester_presentation_for_session(
            session,
            request.route,
        )
        conversation_id, followup_to_task_id = self._resolve_conversation(
            request,
            session,
        )
        resolved_route = self._resolved_route(
            request.route,
            session,
            canonical_user_id=presentation.canonical_user_id,
        )
        if request.knowledge_view is not None and (
            not self._transcript.is_web_chat_route(session, resolved_route)
            or not presentation.canonical_user_id
        ):
            self._logger.warning(
                "Dropping knowledge_view on non-Web-Chat or unsigned interactive submission. "
                "event=gateway_knowledge_view_non_web_chat_dropped session_key=%s channel_name=%s",
                session.session_key,
                resolved_route.channel_name or "-",
            )
            request = replace(request, knowledge_view=None)
        if request.referenced_conversations and (
            not self._transcript.is_web_chat_route(session, resolved_route)
            or not presentation.canonical_user_id
        ):
            self._logger.warning(
                "Dropping referenced_conversations on non-Web-Chat or unsigned interactive submission. "
                "event=gateway_referenced_conversations_non_web_chat_dropped session_key=%s channel_name=%s",
                session.session_key,
                resolved_route.channel_name or "-",
            )
            request = replace(request, referenced_conversations=())
        if self._transcript.is_web_chat_route(session, resolved_route):
            retry = self._transcript.find_retry_exchange(
                session=session,
                route=resolved_route,
            )
            if retry is not None:
                return self._response_for_retry(retry)
        if self._progress.is_progress_request(
            request.text,
            list(request.attachments) or None,
        ):
            accepted = self._accept_user_message(
                request=request,
                session=session,
                route=resolved_route,
                conversation_id=conversation_id,
            )
            response = await self._progress.request(
                GatewayTaskProgressRequest(
                    session_key=session.session_key,
                    conversation_id=conversation_id,
                    route=resolved_route,
                )
            )
            return self._append_response(
                session=session,
                route=resolved_route,
                response=response,
                accepted=accepted,
            )

        if presentation.canonical_user_id:
            # A newly added person first sees what to set up for themselves.
            held = await self._personal_setup.before_request(presentation.canonical_user_id, session=session)
            if held is not None:
                return self._local_responses.create(text=held)
        thread = _ThreadMessage(
            request=request,
            session=session,
            route=resolved_route,
            conversation_id=conversation_id,
            followup_to_task_id=followup_to_task_id,
            requester_display_name=presentation.display_name,
            request_timezone=presentation.timezone,
        )
        running = self._requests.running_request(
            session_key=session.session_key, conversation_id=conversation_id
        )
        if running is not None:
            return await self._submit_guidance(thread, running=running)
        try:
            return await self._submit_new_request(thread)
        except ThreadRequestRunning:
            # Another message in this thread started a request a moment ago;
            # this one is guidance for it.
            running = self._requests.running_request(
                session_key=session.session_key, conversation_id=conversation_id
            )
            if running is None:
                raise
            self._logger.info(
                "Gateway sent a message to the request another message just started in its thread. "
                "event=gateway_thread_request_raced running_correlation_id=%s session_key=%s",
                running.correlation_id,
                session.session_key,
            )
            return await self._submit_guidance(thread, running=running)

    async def _submit_guidance(
        self,
        thread: _ThreadMessage,
        *,
        running: RequestRecord,
    ) -> GatewayResponse:
        """Save the message as guidance for the running request, then send it."""

        request = thread.request
        correlation_id = self._id_generator.new_correlation_id()
        held = self._guidance.held_record(
            correlation_id=correlation_id,
            running=running,
            text=request.text,
            attachments=request.attachments,
            replied_message=request.replied_message,
            knowledge_view=request.knowledge_view,
            referenced_conversations=request.referenced_conversations,
        )
        accepted = self._accept_user_message(
            request=request,
            session=thread.session,
            route=thread.route,
            conversation_id=thread.conversation_id,
            request_record=TranscriptRequestRecord(
                correlation_id=correlation_id,
                request_kind=REQUEST_KIND_TASK_STEERING,
                request_text=request.text,
                followup_to_task_id=running.active_task_id,
                status=GUIDANCE_STATUS_HELD,
                held_guidance=held,
            ),
        )
        if accepted is not None and accepted.correlation_id != correlation_id:
            return self._response_for_concurrent_retry(
                session=thread.session,
                route=thread.route,
                accepted=accepted,
            )
        if accepted is None:
            self._requests.record_guidance(
                correlation_id=correlation_id,
                session_key=thread.session.session_key,
                conversation_id=thread.conversation_id,
                request_text=request.text,
                target=running,
                held=held,
            )
        response = await self._guidance.deliver(correlation_id)
        if accepted is not None and response.knowledge_view_sent and request.knowledge_view is not None:
            view = request.knowledge_view
            record_sent_knowledge_view_summary(
                lambda: self._transcript.set_knowledge_view_summary(
                    session_key=thread.session.session_key,
                    message_id=accepted.message_id,
                    knowledge_view_summary=summarize_knowledge_view(view),
                ),
                message_id=accepted.message_id,
                session_key=thread.session.session_key,
                correlation_id=correlation_id,
                logger=self._logger,
            )
        return self._append_response(
            session=thread.session,
            route=thread.route,
            response=response,
            accepted=accepted,
            # Marks the answer so it does not wake a snoozed thread (domain.sessions).
            source_kind=TRANSCRIPT_SOURCE_GUIDANCE_ANSWER,
        )

    async def _submit_new_request(self, thread: _ThreadMessage) -> GatewayResponse:
        """Admit the thread's next request with its task id, then publish it.

        Raises ``ThreadRequestRunning`` before anything is saved when another
        request already runs in the thread.
        """

        request = thread.request
        correlation_id = self._id_generator.new_correlation_id()
        task = Task(
            task_type=MessageMetaType.REQUEST,
            problem_statement=request.text.strip(),
            attachments=list(request.attachments),
            replied_message=request.replied_message,
            knowledge_view=request.knowledge_view,
            referenced_conversations=list(request.referenced_conversations),
        )
        accepted = self._accept_user_message(
            request=request,
            session=thread.session,
            route=thread.route,
            conversation_id=thread.conversation_id,
            request_record=TranscriptRequestRecord(
                correlation_id=correlation_id,
                request_kind=REQUEST_KIND_INTERACTIVE,
                request_text=request.text,
                followup_to_task_id=thread.followup_to_task_id,
                active_task_id=task.task_id,
                run_state=RUN_STATE_RUNNING,
                original_message_id=thread.route.original_message_id,
            ),
        )
        if accepted is not None and accepted.correlation_id != correlation_id:
            return self._response_for_concurrent_retry(
                session=thread.session,
                route=thread.route,
                accepted=accepted,
            )
        if accepted is None:
            self._requests.record(
                correlation_id=correlation_id,
                session_key=thread.session.session_key,
                request_kind=REQUEST_KIND_INTERACTIVE,
                request_text=request.text,
                conversation_id=thread.conversation_id,
                followup_to_task_id=thread.followup_to_task_id,
                active_task_id=task.task_id,
                run_state=RUN_STATE_RUNNING,
                original_message_id=thread.route.original_message_id,
            )
        # The request takes the thread's Run concurrently setting now that it
        # is recorded as open: the session read above came before awaits
        # (personal setup), and the setting cannot change from here on until
        # the reply (``set_session_parallel`` refuses while a request is open).
        stored = self._session_repository.get_session(thread.session.session_key)
        if stored is None:
            self._logger.warning(
                "A thread's session disappeared while its request was admitted; the request "
                "keeps the Run concurrently setting read before admission. "
                "event=gateway_session_missing_at_admission session_key=%s correlation_id=%s",
                thread.session.session_key,
                correlation_id,
            )
        parallel_thread = (stored or thread.session).parallel_thread
        response_recorded = False

        def _commit_terminal_response(
            terminal_response: GatewayResponse,
            finish_request: Callable[[], None],
        ) -> None:
            nonlocal response_recorded
            self._append_response(
                session=thread.session,
                route=thread.route,
                response=terminal_response,
                accepted=accepted,
                finalize_request=finish_request,
                lock_request_correlation_id=correlation_id,
            )
            response_recorded = True

        response, finish_unsent = await self._submit_new_task(
            thread,
            task=task,
            correlation_id=correlation_id,
            parallel_thread=parallel_thread,
            accepted_message_id=accepted.message_id if accepted is not None else None,
            commit_terminal_response=(
                _commit_terminal_response if accepted is not None else None
            ),
        )
        if response_recorded:
            return response
        if finish_unsent:
            if accepted is None:
                self._requests.finish(correlation_id)
                return response

            def _finish_unsent() -> None:
                self._requests.finish(correlation_id)

            try:
                return self._append_response(
                    session=thread.session,
                    route=thread.route,
                    response=response,
                    accepted=accepted,
                    finalize_request=_finish_unsent,
                    lock_request_correlation_id=correlation_id,
                )
            except Exception:
                self._requests.finish(correlation_id)
                raise
        # Record the reply before this code next pauses (no await in between).
        # Messages still queued when the reply's wait closed are passed on in a
        # task that runs only after that pause (reply_leftovers), so the chat
        # history keeps the order the team lead sent: the first setup page's
        # line, then the next page's
        # (tests/test_gateway_reply_leftovers.py::test_two_setup_pages_through_a_web_chat_send_keep_their_order).
        return self._append_response(
            session=thread.session,
            route=thread.route,
            response=response,
            accepted=accepted,
        )

    def _accept_user_message(
        self,
        *,
        request: GatewayInteractiveSubmissionRequest,
        session: SessionRecord,
        route: GatewayRequestRoute,
        conversation_id: str | None,
        request_record: TranscriptRequestRecord | None = None,
    ) -> GatewayTranscriptMessage | None:
        # Leave knowledge_view_summary empty at acceptance; it is recorded only once
        # the view is actually sent to the lead (publish succeeds or guidance is accepted/held).
        return self._transcript.accept_user_message(
            session=session,
            route=route,
            conversation_id=conversation_id,
            text=request.text,
            attachments=request.attachments,
            request_record=request_record,
        )

    def _response_for_concurrent_retry(
        self,
        *,
        session: SessionRecord,
        route: GatewayRequestRoute,
        accepted: GatewayTranscriptMessage,
    ) -> GatewayResponse:
        retry = self._transcript.find_retry_exchange(session=session, route=route)
        return self._response_for_retry(retry or (accepted, None))

    def _response_for_retry(
        self,
        exchange: tuple[GatewayTranscriptMessage, GatewayTranscriptMessage | None],
    ) -> GatewayResponse:
        user_message, reply = exchange
        if reply is not None:
            template = self._local_responses.create(
                text=reply.content,
                message_type=reply.message_type,
                correlation_id=reply.correlation_id or user_message.correlation_id,
                conversation_id=reply.conversation_id,
            )
            return gateway_response_from_transcript(reply, template=template)
        return self._local_responses.create(
            text="Your earlier request was accepted and is still being processed.",
            correlation_id=user_message.correlation_id,
            conversation_id=user_message.conversation_id,
        )

    def _append_response(
        self,
        *,
        session: SessionRecord,
        route: GatewayRequestRoute,
        response: GatewayResponse,
        accepted: GatewayTranscriptMessage | None,
        source_kind: str = TRANSCRIPT_SOURCE_GATEWAY_RESPONSE,
        finalize_request: Callable[[], None] | None = None,
        lock_request_correlation_id: str | None = None,
    ) -> GatewayResponse:
        if accepted is not None:
            self._transcript.append_gateway_response(
                session=session,
                route=route,
                response=response,
                reply_to=accepted,
                source_kind=source_kind,
                finalize_request=finalize_request,
                lock_request_correlation_id=lock_request_correlation_id,
            )
        elif finalize_request is not None:
            finalize_request()
        return response

    def _resolve_session(
        self,
        request: GatewayInteractiveSubmissionRequest,
    ) -> SessionRecord:
        route = request.route
        return self._sessions.resolve_session(
            requested_session_key=request.session_key,
            default_session_key=self._settings.default_session_key,
            manager_agent_id=self._manager.manager_id,
            owner_canonical_user_id=self._request_context.canonical_user_id(route),
            default_owner_canonical_user_id=(
                self._settings.default_owner_canonical_user_id
            ),
            route=GatewaySessionRoute(
                channel_name=route.channel_name,
                user_id=route.user_id,
                chat_id=route.chat_id,
                thread_id=route.thread_id,
            ),
            enforce_owner_scope=self._request_context.users_enabled,
        )

    def _resolve_conversation(
        self,
        request: GatewayInteractiveSubmissionRequest,
        session: SessionRecord,
    ) -> tuple[str | None, str | None]:
        conversation_id = request.conversation_id or session.conversation_id
        followup_to_task_id = session.last_task_id
        if request.conversation_id is None:
            return conversation_id, followup_to_task_id
        conversation = self._session_repository.get_session_conversation(
            request.conversation_id
        )
        if conversation is None or conversation.session_key != session.session_key:
            raise ValueError(
                f"Conversation {request.conversation_id} is not mapped to "
                f"session {session.session_key}."
            )
        return conversation_id, conversation.last_task_id

    async def _submit_new_task(
        self,
        thread: _ThreadMessage,
        *,
        task: Task,
        correlation_id: str,
        parallel_thread: bool,
        accepted_message_id: str | None = None,
        commit_terminal_response: CommitTerminalResponse | None = None,
    ) -> tuple[GatewayResponse, bool]:
        request = thread.request
        session = thread.session
        manager_id = self._manager.manager_id
        async with self._manager.response_channel(correlation_id, task_id=task.task_id):
            self._log_resolved_request(
                request=request,
                session=session,
                conversation_id=thread.conversation_id,
                correlation_id=correlation_id,
                manager_id=manager_id,
                followup_to_task_id=thread.followup_to_task_id,
            )
            if manager_id is None:
                self._logger.warning(
                    "Gateway cannot publish interactive user request because no "
                    "manager route is currently known. "
                    "event=gateway_user_request_no_manager_route correlation_id=%s "
                    "conversation_id=%s session_key=%s",
                    correlation_id,
                    thread.conversation_id,
                    session.session_key,
                )
                # Never sent: finish atomically with the reply notice (or on error).
                try:
                    await self._responses.queue_manager_unavailable(correlation_id)
                    return (
                        await self._responses.await_terminal_response(
                            correlation_id=correlation_id,
                            session_key=session.session_key,
                            query_handler=request.query_handler,
                            response_task_id=task.task_id,
                        ),
                        True,
                    )
                except BaseException:
                    self._requests.finish(correlation_id)
                    raise
            await self._request_context.ensure_signer_ready()
            source_attachments = tuple(request.attachments)
            if task.attachments:
                task = task.model_copy(
                    update={"attachments": [a.to_blob_attachment() for a in task.attachments]}
                )
            try:
                gateway_context = self._request_context.build_gateway_context(
                    session_key=session.session_key,
                    delivery_mode=DELIVERY_MODE_INTERACTIVE,
                    route=thread.route,
                    manager_agent_id=manager_id,
                    # A request admitted while its thread is set to Run
                    # concurrently may run beside the lead's other work
                    # (runtime_hosting.execution_lanes).
                    parallel_thread=parallel_thread,
                    # Vouches for the request's files (sent_files_access).
                    root_task_id=task.task_id,
                    conversation_id=thread.conversation_id,
                    context_id=request_context_id(task, conversation_id=thread.conversation_id),
                )
            except GatewayAuthorityTokenUnavailable as exc:
                self._logger.warning(
                    "Gateway did not publish interactive user request because its host could not "
                    "sign an authority token yet. event=gateway_user_request_signer_unavailable "
                    "correlation_id=%s task_id=%s conversation_id=%s session_key=%s person_id=%s",
                    correlation_id,
                    task.task_id,
                    thread.conversation_id,
                    session.session_key,
                    thread.route.canonical_user_id or session.owner_canonical_user_id or "",
                )
                try:
                    await self._responses.queue_manager_unavailable(correlation_id, message=str(exc))
                    return (
                        await self._responses.await_terminal_response(
                            correlation_id=correlation_id,
                            session_key=session.session_key,
                            query_handler=request.query_handler,
                            response_task_id=task.task_id,
                        ),
                        True,
                    )
                except BaseException:
                    self._requests.finish(correlation_id)
                    raise
            self._logger.info(
                "Gateway publishing interactive user request. "
                "event=gateway_user_request_publish correlation_id=%s task_id=%s "
                "conversation_id=%s session_key=%s manager_id=%s routing_key=%s "
                "attachment_count=%d",
                correlation_id,
                task.task_id,
                thread.conversation_id,
                session.session_key,
                manager_id,
                manager_id,
                len(request.attachments),
            )
            if not await self._publish_request(
                task,
                gateway_context=gateway_context,
                conversation_id=thread.conversation_id,
                followup_to_task_id=thread.followup_to_task_id,
                request_timezone=thread.request_timezone,
                routing_key=manager_id,
                correlation_id=correlation_id,
                request_id=request_context_id(task, conversation_id=thread.conversation_id),
                parallel_thread=parallel_thread,
                source_attachments=source_attachments,
            ):
                # Never sent: answer like the no-route branch above, so every
                # channel replies and the chat history records the reply (Web
                # Chat's Retry then shows it instead of "still being processed").
                try:
                    await self._responses.queue_not_sent_reconnecting(correlation_id)
                    return (
                        await self._responses.await_terminal_response(
                            correlation_id=correlation_id,
                            session_key=session.session_key,
                            query_handler=request.query_handler,
                            response_task_id=task.task_id,
                        ),
                        True,
                    )
                except BaseException:
                    self._requests.finish(correlation_id)
                    raise
            # The team lead has the request and works on it first; the agent trail shows that at once.
            if accepted_message_id is not None and task.knowledge_view is not None:
                task_view = task.knowledge_view
                record_sent_knowledge_view_summary(
                    lambda: self._transcript.set_knowledge_view_summary(
                        session_key=session.session_key,
                        message_id=accepted_message_id,
                        knowledge_view_summary=summarize_knowledge_view(task_view),
                    ),
                    message_id=accepted_message_id,
                    session_key=session.session_key,
                    correlation_id=correlation_id,
                    logger=self._logger,
                )
            self._request_sent(task.task_id)
            self._logger.info(
                "Gateway published interactive user request. "
                "event=gateway_user_request_published correlation_id=%s "
                "conversation_id=%s session_key=%s manager_id=%s",
                correlation_id,
                thread.conversation_id,
                session.session_key,
                manager_id,
            )
            response = await self._responses.await_terminal_response(
                correlation_id=correlation_id,
                session_key=session.session_key,
                query_handler=request.query_handler,
                response_task_id=task.task_id,
                commit_terminal_response=commit_terminal_response,
            )
            if task.knowledge_view is not None or task.referenced_conversations:
                response = replace(
                    response,
                    knowledge_view_sent=(task.knowledge_view is not None),
                    referenced_conversations_sent=bool(task.referenced_conversations),
                )
            return response, False

    async def _publish_request(
        self,
        task: Task,
        *,
        gateway_context: GatewayContext,
        conversation_id: str | None,
        followup_to_task_id: str | None,
        request_timezone: str | None,
        routing_key: str,
        correlation_id: str,
        request_id: str,
        parallel_thread: bool,
        source_attachments: tuple[UserTaskAttachment, ...] = (),
    ) -> bool:
        """Publish the request; False when it was never sent because the message server is reconnecting."""

        try:
            if self._protocol1_work is None:
                raise RuntimeError(
                    "Gateway protocol 1 work bridge is required to send interactive task.request."
                )
            delivery_ref = getattr(gateway_context, "delivery_ref", None)
            token = getattr(gateway_context, "task_context", None)
            person_ref = getattr(token, "person", None)
            if not delivery_ref or not person_ref:
                raise RuntimeError(
                    "Interactive protocol 1 task.request requires a delivery reference and signed person token."
                )
            await self._protocol1_work.send_task_request(
                GatewayTaskRequestDispatch(
                    task_id=task.task_id,
                    manager_id=routing_key,
                    instructions=str(task.problem_statement or ""),
                    delivery_ref=delivery_ref,
                    person_ref=person_ref,
                    request_id=request_id,
                    correlation_id=correlation_id,
                    delivery_mode=DELIVERY_MODE_INTERACTIVE,
                    origin="person_request",
                    conversation_id=conversation_id,
                    follows_task_id=followup_to_task_id,
                    time_zone=request_timezone,
                    parallel_thread=parallel_thread,
                    private_chat=bool(getattr(gateway_context, "private_chat", False)),
                    replied_message=task.replied_message,
                    knowledge_view=task.knowledge_view,
                    referenced_conversations=tuple(task.referenced_conversations),
                    source_attachments=source_attachments,
                )
            )
        except GatewayMessageServerReconnecting:
            # Raised before the transport accepted the message, so it will not
            # be delivered late; caller finishes the request atomically with
            # the reconnecting reply notice.
            self._logger.warning(
                "Gateway did not send interactive user request while the message server is reconnecting. "
                "event=gateway_user_request_publish_reconnecting correlation_id=%s routing_key=%s",
                correlation_id,
                routing_key,
            )
            return False
        except Exception:
            # A missing publication acknowledgment does not prove the broker
            # refused the request. Keep its identity while it may be running,
            # so a later message cannot start overlapping work in this thread.
            self._logger.exception(
                "Gateway could not confirm publication; the request remains active. "
                "event=gateway_user_request_publish_failed correlation_id=%s routing_key=%s",
                correlation_id,
                routing_key,
            )
            raise
        return True

    def _log_admission_rejection(
        self,
        route: GatewayRequestRoute,
        admission: GatewayAdmissionDecision,
    ) -> None:
        rejection_code = str(admission.rejection_code or "")
        if admission.canonical_user_id:
            # A known person who may not use the team: disabled, or not a
            # member of it (removed).
            self._logger.info(
                "Gateway rejected a known app user before manager admission. "
                "event=gateway_%s_rejected canonical_user_id=%s "
                "status=%s channel_name=%s user_id=%s chat_id=%s thread_id=%s",
                rejection_code,
                admission.canonical_user_id,
                admission.user_status,
                route.channel_name,
                route.user_id,
                route.chat_id,
                route.thread_id,
            )
            return
        self._logger.info(
            "Gateway rejected unregistered app user before manager admission. "
            "event=gateway_unregistered_user_rejected channel_name=%s user_id=%s "
            "chat_id=%s thread_id=%s",
            route.channel_name,
            route.user_id,
            route.chat_id,
            route.thread_id,
        )

    def _log_resolved_request(
        self,
        *,
        request: GatewayInteractiveSubmissionRequest,
        session: SessionRecord,
        conversation_id: str | None,
        correlation_id: str,
        manager_id: str | None,
        followup_to_task_id: str | None,
    ) -> None:
        route = request.route
        self._logger.info(
            "Gateway resolved interactive user request. "
            "event=gateway_user_request_resolved correlation_id=%s "
            "conversation_id=%s session_key=%s manager_id=%s "
            "followup_to_task_id=%s channel_name=%s chat_id=%s thread_id=%s "
            "original_message_id=%s attachment_count=%d attachment_summary=%s",
            correlation_id,
            conversation_id,
            session.session_key,
            manager_id,
            followup_to_task_id,
            route.channel_name or session.channel_name,
            route.chat_id or session.chat_id,
            route.thread_id or session.thread_id,
            route.original_message_id,
            len(request.attachments),
            json.dumps(
                attachment_debug_summary(list(request.attachments) or None),
                sort_keys=True,
            ),
        )

    @staticmethod
    def _resolved_route(
        route: GatewayRequestRoute,
        session: SessionRecord,
        *,
        canonical_user_id: str | None,
    ) -> GatewayRequestRoute:
        return GatewayRequestRoute(
            channel_name=route.channel_name or session.channel_name,
            user_id=route.user_id or session.user_id,
            chat_id=route.chat_id or session.chat_id,
            chat_scope=route.chat_scope,
            thread_id=route.thread_id or session.thread_id,
            original_message_id=route.original_message_id,
            canonical_user_id=canonical_user_id,
            # A session of another chat (opened here with its key) may also be read there.
            private_chat=route.private_chat
            and session.channel_name in (None, "", route.channel_name)
            and session.chat_id in (None, "", route.chat_id),
        )

"""Answering agent questions to people, and the questions' validity checks.

Which question a chat shows, and their order, belong to
``assistant_gateway.application.pending_questions``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from access_control.ownership import answer_context_id

from assistant_gateway.application.local_responses import GatewayLocalResponseFactory
from assistant_gateway.application.manager_client import GatewayManagerClient
from assistant_gateway.application.pending_questions import (
    ALREADY_ANSWERED_TEXT,
    ANSWER_FILES_NOT_SENT_TEXT,
    NO_LONGER_WAITING_TEXT,
    NOTE_MESSAGE_TYPE,
    QUESTION_MESSAGE_TYPE,
    QUESTION_WAITING_INTRO_TEXT,
    GatewayPendingQuestions,
    stored_task_query,
)
from assistant_gateway.application.ports import GatewayIdGenerator
from ua_kernel.gateway_domain.protocol1_ports import (
    GatewayProtocol1WorkPort,
    GatewayTaskAnswerDispatch,
    TargetWorkerEndedError,
)
from assistant_gateway.application.request_context import (
    GatewayAuthorityTokenUnavailable,
    GatewayRequestContextService,
    GatewayRequestRoute,
    SIGNER_UNAVAILABLE_USER_MESSAGE,
)
from assistant_gateway.application.request_service import GatewayRequestService
from assistant_gateway.application.response_coordinator import (
    CommitTerminalResponse,
    MESSAGE_NOT_SENT_RECONNECTING_TEXT,
    GatewayResponseCoordinator,
)
from assistant_gateway.application.response_models import GatewayResponse
from assistant_gateway.application.session_service import (
    GatewaySessionRoute,
    GatewaySessionService,
)
from assistant_gateway.application.team_commands import (
    GatewayTeamCommandService,
    TeamCommandRefused,
)
from assistant_gateway.application.website_application import WEB_CHAT_CHAT_ID
from ua_kernel.team_services_errors import TeamServicesUnavailable
from ua_kernel.gateway_domain.request_state import (
    PendingQueryRecord,
    PendingQueryStatus,
)
from ua_kernel.gateway_domain.repositories import SessionRepository
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.conversation_reference_v1 import ConversationReferenceV1
from custom_messages.contracts.knowledge_view_v1 import KnowledgeView
from custom_messages.contracts.replied_message_v1 import RepliedMessage
from custom_messages.contracts.routing_v1 import DELIVERY_MODE_INTERACTIVE
from custom_messages.contracts.runtime_v1 import DELIVERY_CHANNEL_WEBSITE
from custom_messages.contracts.task_v1 import (
    TaskQuery,
    TaskQueryChoiceOption,
)
from custom_messages.enums import MessageMetaType
from assistant_gateway.application.ports import GatewayMessageServerReconnecting


# Shown after a refused answer when the next question is shown in its reply.
NEXT_QUESTION_INTRO_TEXT = "This question is waiting for your answer:"
WORKER_ENDED_TEXT = "That task is no longer running, so your answer could not be sent."


@dataclass(frozen=True)
class GatewayClarificationSettings:
    """Stable configuration for question validity checks and answers."""

    default_session_key: str
    default_owner_canonical_user_id: str
    manager_unavailable_text: str


def _choice_maps(
    choices: Sequence[TaskQueryChoiceOption],
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    by_id = {choice.option_id.lower(): choice.option_id for choice in choices}
    by_number = {
        str(index): choice.option_id for index, choice in enumerate(choices, start=1)
    }
    by_label = {
        choice.label.lower(): choice.option_id for choice in choices if choice.label
    }
    return by_id, by_number, by_label


def _normalized_choice_token(value: str) -> str:
    return str(value or "").strip().strip("`'\"()[]{}.:").lower()


def _selected_ids_from_tokens(
    response_text: str,
    *,
    by_id: dict[str, str],
    by_number: dict[str, str],
    by_label: dict[str, str],
) -> list[str]:
    selected: list[str] = []
    for raw_token in re.split(r"[\s,;]+", str(response_text or "")):
        token = _normalized_choice_token(raw_token)
        if not token:
            continue
        option_id = by_id.get(token) or by_number.get(token) or by_label.get(token)
        if option_id and option_id not in selected:
            selected.append(option_id)
    return selected


def selected_choice_ids_from_text(
    task_query: TaskQuery,
    response_text: str,
) -> list[str]:
    """Resolve stable choice identifiers from one user response."""

    choices = list(task_query.choices or [])
    if not choices:
        return []
    by_id, by_number, by_label = _choice_maps(choices)
    normalized_response = _normalized_choice_token(response_text)
    if normalized_response in by_id:
        return [by_id[normalized_response]]
    if normalized_response in by_label:
        return [by_label[normalized_response]]
    selected = _selected_ids_from_tokens(
        response_text,
        by_id=by_id,
        by_number=by_number,
        by_label=by_label,
    )
    if task_query.choice_mode != "multiple" and len(selected) > 1:
        return selected[:1]
    return selected


class GatewayClarificationCore:
    """Check that a chat's question still waits, and publish answers."""

    def __init__(
        self,
        *,
        settings: GatewayClarificationSettings,
        requests: GatewayRequestService,
        questions: GatewayPendingQuestions,
        sessions: GatewaySessionService,
        session_repository: SessionRepository,
        request_context: GatewayRequestContextService,
        manager: GatewayManagerClient,
        id_generator: GatewayIdGenerator,
        team_commands: GatewayTeamCommandService | None = None,
        protocol1_work: GatewayProtocol1WorkPort | None = None,
        is_agent_live: Callable[[str], bool] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._requests = requests
        self._questions = questions
        self._sessions = sessions
        self._session_repository = session_repository
        self._request_context = request_context
        self._manager = manager
        self._id_generator = id_generator
        self._team_commands = team_commands
        self._protocol1_work = protocol1_work
        self._is_agent_live = is_agent_live
        self._logger = logger or logging.getLogger(__name__)

    def expire_stale_on_startup(self) -> int:
        expired_count = self._questions.expire_stale()
        if expired_count:
            self._logger.warning(
                "Gateway expired %s waiting question(s) past the question timeout "
                "during startup. event=gateway_questions_expired_on_startup",
                expired_count,
            )
        return expired_count

    async def resolve_waiting_question(
        self,
        session_key: str,
    ) -> PendingQueryRecord | None:
        """The chat's first open question that still waits; ends stale ones.

        A question past the timeout, or whose task the lead no longer knows,
        is ended, and the next one in line is checked in its place.
        """

        while (question := self._questions.current(session_key)) is not None:
            if self._questions.is_expired(question):
                self._questions.close(question, status=PendingQueryStatus.EXPIRED)
                continue
            if not await self._parent_is_active(question):
                self._questions.close(question, status=PendingQueryStatus.REQUEST_ENDED)
                continue
            return question
        return None

    async def _parent_is_active(self, pending_query: PendingQueryRecord) -> bool:
        parent_task_id = pending_query.parent_task_id
        if not parent_task_id:
            return False
        if self._team_commands is None:
            # Conservatively keep waiting questions open when no team_services probe client is wired.
            return True
        session = self._session_repository.get_session(pending_query.session_key)
        canonical_user_id = str(
            getattr(session, "owner_canonical_user_id", "") or ""
        ).strip()
        if not canonical_user_id:
            return True
        try:
            reply = await self._team_commands.request(
                "tasks.probe",
                {"task_id": parent_task_id},
                person_id=canonical_user_id,
                attempts=1,
            )
            if reply.get("outcome") != "ok":
                return True
            return bool(reply.get("known"))
        except (
            asyncio.TimeoutError,
            TeamServicesUnavailable,
            TeamCommandRefused,
            GatewayAuthorityTokenUnavailable,
            RuntimeError,
        ) as exc:
            self._logger.warning(
                "Gateway could not validate parent task %s for pending "
                "TaskQuery %s; preserving pending query: %s",
                parent_task_id,
                pending_query.task_query_id,
                exc,
            )
            return True

    async def reply_to_task_query(
        self,
        task_query: TaskQuery,
        *,
        correlation_id: str,
        response_text: str,
        session_key: str,
        conversation_id: str | None,
        replied_message: RepliedMessage | None = None,
        knowledge_view: KnowledgeView | None = None,
        referenced_conversations: Sequence[ConversationReferenceV1] = (),
        attachments: Sequence[UserTaskAttachment] = (),
        asking_agent_id: str | None = None,
        asking_agent_role: str | None = None,
    ) -> tuple[bool, bool]:
        """Send the person's answer, with the files they sent with it, to the question's task.

        The answer's signed context names the question's task as
        ``root_task_id``, its conversation and an id bound to this answer and
        its files (``access_control.ownership.answer_context_id``); the team
        lead keeps the files only under such a context
        (``access_control.ownership.sent_files_access``).
        """

        manager_id = self._manager.manager_id
        if manager_id is None:
            raise RuntimeError(self._settings.manager_unavailable_text)
        session = self._sessions.resolve_session(
            requested_session_key=session_key,
            default_session_key=self._settings.default_session_key,
            manager_agent_id=manager_id,
            owner_canonical_user_id=(self._settings.default_owner_canonical_user_id),
            default_owner_canonical_user_id=(
                self._settings.default_owner_canonical_user_id
            ),
            route=GatewaySessionRoute(),
            enforce_owner_scope=False,
        )
        effective_view = knowledge_view
        effective_refs = tuple(referenced_conversations)
        is_web_chat = (
            session.channel_name == DELIVERY_CHANNEL_WEBSITE
            and session.chat_id == WEB_CHAT_CHAT_ID
            and bool(str(session.owner_canonical_user_id or "").strip())
        )
        if effective_view is not None and not is_web_chat:
            self._logger.warning(
                "Dropping knowledge_view on non-Web-Chat or unsigned clarification answer. "
                "event=gateway_answer_knowledge_view_non_web_chat_dropped session_key=%s channel_name=%s",
                session.session_key,
                session.channel_name or "-",
            )
            effective_view = None
        if effective_refs and not is_web_chat:
            self._logger.warning(
                "Dropping referenced_conversations on non-Web-Chat or unsigned clarification answer. "
                "event=gateway_answer_referenced_conversations_non_web_chat_dropped session_key=%s channel_name=%s",
                session.session_key,
                session.channel_name or "-",
            )
            effective_refs = ()
        source_attachments = tuple(attachments)
        answer_attachments = [a.to_blob_attachment() for a in source_attachments]
        answer = TaskQuery(
            task_query_id=task_query.task_query_id,
            query_type=MessageMetaType.RESPONSE,
            message=response_text,
            replied_message=replied_message,
            knowledge_view=effective_view,
            referenced_conversations=list(effective_refs),
            attachments=answer_attachments,
            parent_task_id=task_query.parent_task_id,
            choice_mode=task_query.choice_mode,
            choices=task_query.choices,
            allow_free_text=task_query.allow_free_text,
            selected_choice_ids=selected_choice_ids_from_text(
                task_query,
                response_text,
            ),
        )
        await self._request_context.ensure_signer_ready()
        gateway_context = self._request_context.build_gateway_context(
            session_key=session.session_key,
            delivery_mode=DELIVERY_MODE_INTERACTIVE,
            route=GatewayRequestRoute(
                channel_name=session.channel_name,
                user_id=session.user_id,
                chat_id=session.chat_id,
                thread_id=session.thread_id,
                canonical_user_id=session.owner_canonical_user_id,
            ),
            manager_agent_id=manager_id,
            root_task_id=task_query.parent_task_id,
            conversation_id=conversation_id,
            context_id=answer_context_id(answer),
        )
        if self._protocol1_work is None:
            raise RuntimeError(
                "Gateway protocol 1 work bridge is required to send task.answer."
            )
        stored = self._questions.get(task_query.task_query_id)
        resolved_agent_id = asking_agent_id or (stored.asking_agent_id if stored is not None else None)
        resolved_role = asking_agent_role or (stored.asking_agent_role if stored is not None else None)
        if not resolved_role:
            resolved_role = "lead" if (not resolved_agent_id or resolved_agent_id == manager_id) else "worker"
        token = getattr(gateway_context, "task_context", None)
        person_ref = getattr(token, "person", None)
        if not person_ref or not task_query.parent_task_id:
            raise RuntimeError("Protocol 1 task.answer requires a signed person token and parent task id.")
        live_fn = self._is_agent_live or (lambda agent_id: agent_id == manager_id)
        await self._protocol1_work.send_task_answer(
            GatewayTaskAnswerDispatch(
                question_id=answer.task_query_id,
                task_id=task_query.parent_task_id,
                root_task_id=task_query.parent_task_id,
                person_ref=person_ref,
                request_id=answer_context_id(answer),
                correlation_id=correlation_id,
                asking_agent_id=resolved_agent_id,
                asking_agent_role=resolved_role,
                text=response_text,
                source_attachments=source_attachments,
                selected_choice_ids=tuple(answer.selected_choice_ids or ()),
                replied_message=replied_message,
                # The view and thread references travel with the person's own answer to whichever
                # agent asked (lead or worker) and are never copied into work the lead creates.
                knowledge_view=effective_view,
                referenced_conversations=effective_refs,
            ),
            current_lead_id=manager_id,
            is_agent_live=live_fn,
        )
        self._requests.record(
            correlation_id=correlation_id,
            session_key=session.session_key,
            request_kind="interactive_query_response",
            request_text=response_text,
            conversation_id=conversation_id,
            followup_to_task_id=task_query.parent_task_id,
            status="responded",
        )
        return (effective_view is not None), bool(effective_refs)


class GatewayClarificationApplication:
    """Answer the question a chat shows, named by its id, then show the next."""

    def __init__(
        self,
        *,
        core: GatewayClarificationCore,
        questions: GatewayPendingQuestions,
        manager: GatewayManagerClient,
        responses: GatewayResponseCoordinator,
        local_responses: GatewayLocalResponseFactory,
        logger: logging.Logger | None = None,
    ) -> None:
        self._core = core
        self._questions = questions
        self._manager = manager
        self._responses = responses
        self._local_responses = local_responses
        self._logger = logger or logging.getLogger(__name__)

    async def waiting_question_id(self, session_key: str) -> str | None:
        """The question a message in this chat answers, if one waits.

        Callers pass the id back to ``reply``, so the answer goes to the
        question this check found even if another message answers it first.
        """

        question = await self._core.resolve_waiting_question(session_key)
        return question.task_query_id if question is not None else None

    async def reply(
        self,
        *,
        session_key: str,
        task_query_id: str,
        response_text: str,
        replied_message: RepliedMessage | None = None,
        knowledge_view: KnowledgeView | None = None,
        referenced_conversations: Sequence[ConversationReferenceV1] = (),
        attachments: Sequence[UserTaskAttachment] = (),
        commit_terminal_response: CommitTerminalResponse | None = None,
    ) -> GatewayResponse:
        """Send ``response_text``, and the files the person sent with it, as the answer.

        When the message is not sent as the answer, its reply starts by
        saying that its files were not sent either.
        """

        question = self._questions.get(task_query_id)
        if question is None or question.session_key != session_key:
            raise ValueError(
                f"No question {task_query_id} waits in session_key={session_key}"
            )

        def not_sent(response: GatewayResponse) -> GatewayResponse:
            if not attachments:
                return response
            self._logger.info(
                "A message with files was not sent as an answer, and the person is told. "
                "event=gateway_answer_files_not_sent task_query_id=%s session_key=%s attachment_count=%d",
                task_query_id,
                session_key,
                len(attachments),
            )
            return dataclasses.replace(response, text=f"{ANSWER_FILES_NOT_SENT_TEXT}\n\n{response.text}")

        if not question.is_open:
            return not_sent(self._not_sent(question))
        if not question.was_shown:
            # The person has not seen this question (its turn came while they
            # wrote), so their message cannot be its answer.
            self._questions.mark_shown(question)
            return not_sent(self._show(question, intro=QUESTION_WAITING_INTRO_TEXT))

        correlation_id = question.correlation_id
        if self._manager.manager_id is None:
            # Nothing is sent, so the question stays open for a later answer.
            async with self._manager.response_channel(correlation_id, task_id=question.parent_task_id):
                await self._responses.queue_manager_unavailable(correlation_id)
                return not_sent(
                    await self._responses.await_terminal_response(
                        correlation_id=correlation_id,
                        session_key=session_key,
                        query_handler=None,
                        response_task_id=question.parent_task_id,
                    )
                )
        if not self._questions.claim_answer(task_query_id):
            # Another message answered it, or it ended, since the check.
            return not_sent(self._not_sent(self._questions.get(task_query_id) or question))
        published = False
        try:
            async with self._manager.response_channel(correlation_id, task_id=question.parent_task_id):
                sent_view, sent_refs = await self._core.reply_to_task_query(
                    stored_task_query(question),
                    correlation_id=correlation_id,
                    response_text=response_text,
                    session_key=session_key,
                    conversation_id=question.conversation_id,
                    replied_message=replied_message,
                    knowledge_view=knowledge_view,
                    referenced_conversations=referenced_conversations,
                    attachments=attachments,
                    asking_agent_id=question.asking_agent_id,
                    asking_agent_role=question.asking_agent_role,
                )
                published = True
                self._logger.info(
                    "Sent a person's answer to its question. event=gateway_question_answered "
                    "task_query_id=%s parent_task_id=%s correlation_id=%s session_key=%s attachment_count=%d",
                    task_query_id,
                    question.parent_task_id,
                    correlation_id,
                    session_key,
                    len(attachments),
                )
                # Waiting or cancellation after publication cannot send the
                # answer again. Different tasks sharing this correlation
                # have separate reply queues.
                await self._questions.show_next(session_key)

                wrapped_commit: CommitTerminalResponse | None = None
                if commit_terminal_response is not None:
                    def _wrapped_commit(
                        terminal_response: GatewayResponse,
                        finish_request: Callable[[], None],
                    ) -> None:
                        if sent_view or sent_refs:
                            terminal_response = dataclasses.replace(
                                terminal_response,
                                knowledge_view_sent=sent_view,
                                referenced_conversations_sent=sent_refs,
                            )
                        commit_terminal_response(terminal_response, finish_request)

                    wrapped_commit = _wrapped_commit

                response = await self._responses.await_terminal_response(
                    correlation_id=correlation_id,
                    session_key=session_key,
                    query_handler=None,
                    response_task_id=question.parent_task_id,
                    commit_terminal_response=wrapped_commit,
                )
                if sent_view or sent_refs:
                    response = dataclasses.replace(
                        response,
                        knowledge_view_sent=sent_view,
                        referenced_conversations_sent=sent_refs,
                    )
                return response
        except TargetWorkerEndedError:
            return not_sent(
                await self._handle_worker_ended(
                    question=question,
                    published=published,
                    correlation_id=correlation_id,
                    session_key=session_key,
                )
            )
        except GatewayMessageServerReconnecting:
            # The transport refused it before sending anything (the message
            # server is reconnecting), so the question stays open and the
            # person is told to answer again instead of getting no reply.
            if published:
                raise
            self._questions.release_answer(question)
            self._logger.warning(
                "A person's answer was not sent while the message server is reconnecting. "
                "event=gateway_question_answer_reconnecting task_query_id=%s correlation_id=%s session_key=%s",
                task_query_id,
                correlation_id,
                session_key,
            )
            return not_sent(
                self._local_responses.create(
                    text=MESSAGE_NOT_SENT_RECONNECTING_TEXT,
                    message_type=NOTE_MESSAGE_TYPE,
                    conversation_id=question.conversation_id,
                )
            )
        except GatewayAuthorityTokenUnavailable:
            return not_sent(
                self._handle_signer_unavailable(
                    question=question,
                    published=published,
                    correlation_id=correlation_id,
                    session_key=session_key,
                )
            )
        except BaseException:
            # Channel acquisition and cancellation can both fail before the
            # transport sends anything. Neither consumes the person's answer.
            if not published:
                self._questions.release_answer(question)
            raise

    async def _handle_worker_ended(
        self,
        *,
        question: PendingQueryRecord,
        published: bool,
        correlation_id: str,
        session_key: str,
    ) -> GatewayResponse:
        if not published:
            self._questions.release_answer(question)
            self._questions.close(question, status=PendingQueryStatus.REQUEST_ENDED)
        self._logger.warning(
            "Closed question because its asking non-lead worker has ended; did not redirect answer to lead. "
            "event=gateway_question_worker_ended task_query_id=%s asking_agent_id=%s session_key=%s",
            question.task_query_id,
            question.asking_agent_id or "-",
            session_key,
        )
        await self._questions.show_next(session_key)
        return self._local_responses.create(
            text=WORKER_ENDED_TEXT,
            message_type=NOTE_MESSAGE_TYPE,
            correlation_id=correlation_id,
            conversation_id=question.conversation_id,
        )

    def _handle_signer_unavailable(
        self,
        *,
        question: PendingQueryRecord,
        published: bool,
        correlation_id: str,
        session_key: str,
    ) -> GatewayResponse:
        if not published:
            self._questions.release_answer(question)
        self._logger.warning(
            "Could not sign a person's answer to a question yet; leaving the question open. "
            "event=gateway_question_answer_signer_unavailable task_query_id=%s session_key=%s",
            question.task_query_id,
            session_key,
        )
        return self._local_responses.create(
            text=SIGNER_UNAVAILABLE_USER_MESSAGE,
            correlation_id=correlation_id,
            conversation_id=question.conversation_id,
        )

    def _not_sent(self, question: PendingQueryRecord) -> GatewayResponse:
        """Refuse a message for a question that is no longer open.

        When the chat's next question has not been shown yet, the refusal
        shows it, so the person sees what their next reply answers.
        """

        reason = (
            ALREADY_ANSWERED_TEXT
            if question.status == PendingQueryStatus.ANSWERED
            else NO_LONGER_WAITING_TEXT
        )
        following = self._questions.current(question.session_key)
        if (
            following is not None
            and not following.was_shown
            and self._questions.mark_shown(following)
        ):
            return self._show(following, intro=f"{reason}\n\n{NEXT_QUESTION_INTRO_TEXT}")
        return self._local_responses.create(
            text=reason,
            message_type=NOTE_MESSAGE_TYPE,
            conversation_id=question.conversation_id,
        )

    def _show(self, question: PendingQueryRecord, *, intro: str) -> GatewayResponse:
        return self._local_responses.create(
            text=f"{intro}\n\n{question.query_text}",
            message_type=QUESTION_MESSAGE_TYPE,
            correlation_id=question.correlation_id,
            conversation_id=question.conversation_id,
        )

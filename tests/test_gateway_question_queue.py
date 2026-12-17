"""Several agent questions waiting in one chat, through the real gateway.

Two requests can wait on the person in the same chat: a request whose response
wait ended (a timeout, a restart, or a credential form) keeps working while the
person starts another one, and scheduled work asks in the chat it reports to.
These tests drive the real ``UserGateway`` with its real SQLite store, the chat
bridge and Web Chat; only the lead is replaced by a transport that records what
the gateway sends and answers its task-status checks.
"""

from __future__ import annotations

import asyncio

from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer

from assistant_gateway.application.pending_questions import (
    ALREADY_ANSWERED_TEXT,
    QUESTION_WAITS_IN_LINE_TEXT,
)
from assistant_gateway.channel_bridge import ChannelBridge
from runtime_settings.instance_config import GatewayInstanceConfig
from assistant_gateway.gateway import UserGateway
from assistant_gateway.store import GatewayStateStore
from assistant_gateway.translation import ChannelInboundMessage
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task, TaskAnswer, TaskQuery
from custom_messages.enums import MessageMetaType, RequesterType
from custom_messages.wire.authority_bindings import AuthorityTokenRecord
from custom_transport.protocol1.work_blobs import decode_protocol1_attachments
from tests.protocol1_work_support import CapturedProtocol1Frame, attach_gateway_protocol1_work
from tests.test_gateway_website_app import InternalWebsiteInteractiveApp

TELEGRAM_ID = "100200300"


class _RecordingLead:
    """Stands in for the lead: records answers, may reply, answers status checks."""

    # Read by the gateway's manager client: status checks run only while the
    # lead connection is up.
    connected = True

    def __init__(self) -> None:
        self.durable: list[MessageEnvelope] = []
        self.on_answer = None
        self.gateway: UserGateway | None = None
        # Tasks the lead no longer knows (finished and forgotten, or lost).
        self.unknown_tasks: set[str] = set()

    async def publish_durable(self, envelope: MessageEnvelope, *, routing_key: str) -> None:
        self.durable.append(envelope)
        if self.on_answer is not None:
            await self.on_answer(envelope)

    async def on_protocol1_publish(self, captured: CapturedProtocol1Frame) -> None:
        if captured.kind == "task.answer":
            body = captured.body
            question_id = str(body["question_id"])
            task_id = str(body["task_id"])
            pending = (
                self.gateway.state_store.get_pending_query(question_id)
                if self.gateway is not None
                else None
            )
            corr_id = pending.correlation_id if pending is not None else None
            conv_id = pending.conversation_id if pending is not None else None
            answer = TaskQuery(
                task_query_id=question_id,
                parent_task_id=task_id,
                query_type=MessageMetaType.RESPONSE,
                message=str(body.get("text") or body.get("decision") or ""),
                attachments=decode_protocol1_attachments(body.get("attachments")),
                selected_choice_ids=list(body.get("selected_choice_ids") or ()),
            )
            token = (
                AuthorityTokenRecord.model_validate(captured.authority)
                if captured.authority is not None
                else None
            )
            envelope = MessageEnvelope(
                msg_content=answer,
                msg_header=MessageHeader(from_agent_id="gateway"),
                msg_meta=MessageMeta(
                    msg_correlation_id=corr_id,
                    conversation_id=conv_id,
                    requester_type=RequesterType.USER_REQUESTER,
                    gateway_context=GatewayContext(
                        delivery_mode="interactive",
                        task_context=token,
                    ),
                ),
            )
            self.durable.append(envelope)
            if self.on_answer is not None:
                await self.on_answer(envelope)
        elif captured.kind == "task.request":
            body = captured.body
            work = body.get("work") or {}
            task = Task(
                task_id=str(body["task_id"]),
                task_type=MessageMetaType.REQUEST,
                problem_statement=str(body.get("instructions") or ""),
                attachments=decode_protocol1_attachments(body.get("attachments")),
            )
            corr_id = (
                next(
                    (
                        wait_corr
                        for (wait_corr, wait_task_id) in self.gateway._manager_client._response_queues
                        if wait_task_id == task.task_id
                    ),
                    None,
                )
                if self.gateway is not None
                else None
            )
            envelope = MessageEnvelope(
                msg_content=task,
                msg_header=MessageHeader(from_agent_id="gateway"),
                msg_meta=MessageMeta(
                    msg_correlation_id=corr_id,
                    conversation_id=work.get("conversation_id"),
                    requester_type=RequesterType.USER_REQUESTER,
                ),
            )
            self.durable.append(envelope)
            if self.on_answer is not None:
                await self.on_answer(envelope)

    async def command(
        self,
        kind: str,
        body: dict[str, object],
        *,
        person_ref: str,
        request_id: str,
        timeout: object = None,
        attempts: int | None = None,
    ) -> dict[str, object]:
        del person_ref, request_id, timeout, attempts
        if kind == "tasks.probe":
            task_id = str(body.get("task_id") or "")
            return {
                "outcome": "ok",
                "task_id": task_id,
                "known": task_id not in self.unknown_tasks,
            }
        return {"outcome": "ok"}

    def answers(self) -> list[TaskQuery]:
        return [
            envelope.msg_content
            for envelope in self.durable
            if isinstance(envelope.msg_content, TaskQuery)
            and envelope.msg_content.query_type == MessageMetaType.RESPONSE
        ]

    def answer_ids(self) -> list[str]:
        return [answer.task_query_id for answer in self.answers()]


def _config(tmp_path: Path) -> GatewayInstanceConfig:
    config = GatewayInstanceConfig.create(
        instance_name="test_instance",
        instance_root=str(tmp_path / "instance"),
        team_id="team_test",
        timezone="UTC",
        manager_agent_id="manager_1234",
    )
    config.delivery.quiet_hours.enabled = False
    config.save()
    return config


class _Chat:
    """One chat with the real gateway, its store and the recording lead."""

    def __init__(self, tmp_path: Path, *, channel: str = "telegram") -> None:
        self.tmp_path = tmp_path
        self.config = _config(tmp_path)
        self.lead = _RecordingLead()
        self.shown: list = []
        self.gateway = self._start()
        self.session = (
            self.gateway.application.start_new_session(
                channel_name="telegram", user_id=TELEGRAM_ID, chat_id=TELEGRAM_ID
            )
            if channel == "telegram"
            else None
        )

    def _start(self) -> UserGateway:
        from tests.broker_access_support import bind_gateway_test_signer

        gateway = UserGateway(
            self.config,
            output_sink=None,
            state_store=GatewayStateStore(str(self.tmp_path / "state.db")),
            event_sink=self.shown.append,
            team_services=self.lead,
        )
        bind_gateway_test_signer(gateway)
        gateway.state_store.replace_channel_binding(
            canonical_user_id=self.config.user.canonical_user_id,
            channel_name="telegram",
            external_user_id=TELEGRAM_ID,
            chat_scope="",
        )
        gateway._manager_client.set_runtime(self.lead)
        self.lead.gateway = gateway
        self.p1 = attach_gateway_protocol1_work(
            gateway,
            on_publish=self.lead.on_protocol1_publish,
        )
        return gateway

    def restart(self) -> None:
        self.gateway = self._start()

    @property
    def store(self) -> GatewayStateStore:
        return self.gateway.state_store

    def meta(self, correlation_id: str) -> MessageMeta:
        return MessageMeta(
            msg_correlation_id=correlation_id,
            conversation_id=self.session.conversation_id,
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(
                delivery_ref=self.p1.delivery_refs.ref(self.session.session_key),
                canonical_user_id=self.config.user.canonical_user_id,
                delivery_mode="interactive",
            ),
        )

    def record_request(self, correlation_id: str, text: str) -> None:
        # The request's response wait already ended (timeout or restart).
        self.store.record_request(
            correlation_id=correlation_id,
            session_key=self.session.session_key,
            request_kind="interactive",
            request_text=text,
            conversation_id=self.session.conversation_id,
            followup_to_task_id=None,
            status="timed_out",
        )

    async def lead_sends(self, correlation_id: str, content) -> None:
        await self.gateway._manager_client.handle_response(
            MessageEnvelope(
                msg_content=content,
                msg_meta=self.meta(correlation_id),
                msg_header=MessageHeader(from_agent_id=self.config.manager.manager_agent_id),
            )
        )

    async def person_says(self, text: str):
        return await ChannelBridge(self.gateway.application).handle_inbound(
            ChannelInboundMessage(
                channel_name="telegram",
                user_id=TELEGRAM_ID,
                chat_id=TELEGRAM_ID,
                session_key=self.session.session_key,
                text=text,
            )
        )

    def open_question_ids(self) -> list[str]:
        return [
            question.task_query_id
            for question in self.store.list_open_pending_queries(self.session.session_key)
        ]

    def finish_each_answered_task(self) -> None:
        async def finish(envelope: MessageEnvelope) -> None:
            task_id = envelope.msg_content.parent_task_id
            await self.lead_sends(
                envelope.msg_meta.msg_correlation_id, _finished(task_id, f"Done with {task_id}")
            )

        self.lead.on_answer = finish


def _question(parent_task_id: str, text: str) -> TaskQuery:
    return TaskQuery(
        query_type=MessageMetaType.REQUEST,
        parent_task_id=parent_task_id,
        message=text,
    )


def _finished(task_id: str, text: str) -> Task:
    return Task(
        task_id=task_id,
        task_type=MessageMetaType.RESPONSE,
        answer=TaskAnswer(answer=text),
    )


REPORT_QUESTION = "Which folder holds the report?"
TRIP_QUESTION = "Which week should the trip be?"


async def _two_requests_ask(chat: _Chat) -> tuple[TaskQuery, TaskQuery]:
    """Two requests in one chat ask, one after the other, after their waits ended."""

    chat.record_request("corr_report", "Summarize the sales report")
    chat.record_request("corr_trip", "Plan the team trip")
    first = _question("task_report", REPORT_QUESTION)
    second = _question("task_trip", TRIP_QUESTION)
    await chat.lead_sends("corr_report", first)
    await chat.lead_sends("corr_trip", second)
    return first, second


@pytest.mark.asyncio
async def test_a_second_question_waits_and_each_answer_reaches_its_own_question(
    tmp_path: Path,
) -> None:
    chat = _Chat(tmp_path)
    first, second = await _two_requests_ask(chat)
    chat.finish_each_answered_task()

    replies = await chat.person_says("The shared reports folder")

    answers = chat.lead.answers()
    assert [answer.task_query_id for answer in answers] == [first.task_query_id]
    assert answers[0].parent_task_id == "task_report"
    assert answers[0].message == "The shared reports folder"
    assert chat.lead.durable[0].msg_meta.msg_correlation_id == "corr_report"
    assert replies[0].text == "Done with task_report"

    # The person saw the first question, then a note that another one waits,
    # and the second question only once the first was answered.
    assert [event.text for event in chat.shown[:3]] == [
        REPORT_QUESTION,
        QUESTION_WAITS_IN_LINE_TEXT,
        TRIP_QUESTION,
    ]
    assert chat.shown[2].correlation_id == "corr_trip"
    assert chat.shown[2].message_type == "task_query"

    replies = await chat.person_says("The second week of June")
    assert chat.lead.answer_ids() == [first.task_query_id, second.task_query_id]
    assert chat.lead.durable[-1].msg_meta.msg_correlation_id == "corr_trip"
    assert replies[0].text == "Done with task_trip"
    assert chat.open_question_ids() == []


@pytest.mark.asyncio
async def test_a_second_answer_to_the_same_question_is_not_sent(tmp_path: Path) -> None:
    chat = _Chat(tmp_path)
    first, second = await _two_requests_ask(chat)
    chat.finish_each_answered_task()
    application = chat.gateway.application
    # Two messages found the same question before either was answered, as
    # with a double send.
    question_id = await application.waiting_question_id(chat.session.session_key)
    assert question_id == first.task_query_id

    await application.reply_to_pending_query(
        session_key=chat.session.session_key,
        task_query_id=question_id,
        response_text="The shared reports folder",
    )
    duplicate = await application.reply_to_pending_query(
        session_key=chat.session.session_key,
        task_query_id=question_id,
        response_text="The shared reports folder",
    )

    assert duplicate.text == ALREADY_ANSWERED_TEXT
    assert chat.lead.answer_ids() == [first.task_query_id]
    # The second question was shown once, after the first answer.
    assert [event.text for event in chat.shown].count(TRIP_QUESTION) == 1
    assert chat.open_question_ids() == [second.task_query_id]


@pytest.mark.asyncio
async def test_cancelling_before_answer_publication_keeps_the_question_open(tmp_path: Path) -> None:
    chat = _Chat(tmp_path)
    first, second = await _two_requests_ask(chat)
    entered = asyncio.Event()
    send_answer = chat.gateway.protocol1_work_bridge.send_task_answer

    async def wait_before_send(*_args, **_kwargs):
        entered.set()
        await asyncio.Event().wait()

    chat.gateway.protocol1_work_bridge.send_task_answer = wait_before_send  # type: ignore[method-assign]
    answer = asyncio.create_task(chat.gateway.application.reply_to_pending_query(
        session_key=chat.session.session_key,
        task_query_id=first.task_query_id,
        response_text="The shared reports folder",
    ))
    try:
        await asyncio.wait_for(entered.wait(), 10)
    finally:
        answer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await answer
        chat.gateway.protocol1_work_bridge.send_task_answer = send_answer  # type: ignore[method-assign]

    assert chat.lead.answer_ids() == []
    assert chat.open_question_ids() == [first.task_query_id, second.task_query_id]
    assert chat.store.get_pending_query(second.task_query_id).was_shown is False
    chat.finish_each_answered_task()
    await chat.person_says("The shared reports folder")
    assert chat.lead.answer_ids() == [first.task_query_id]


@pytest.mark.asyncio
async def test_cancelling_after_answer_publication_does_not_send_the_answer_twice(tmp_path: Path) -> None:
    chat = _Chat(tmp_path)
    first, _ = await _two_requests_ask(chat)
    sent = asyncio.Event()

    async def answer_sent(envelope):
        sent.set()

    chat.lead.on_answer = answer_sent
    answer = asyncio.create_task(chat.gateway.application.reply_to_pending_query(
        session_key=chat.session.session_key,
        task_query_id=first.task_query_id,
        response_text="The shared reports folder",
    ))
    try:
        await asyncio.wait_for(sent.wait(), 10)
    finally:
        answer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await answer
    response = await chat.gateway.application.reply_to_pending_query(
        session_key=chat.session.session_key,
        task_query_id=first.task_query_id,
        response_text="The shared reports folder",
    )
    assert response.text == ALREADY_ANSWERED_TEXT
    assert chat.lead.answer_ids() == [first.task_query_id]
    assert chat.store.get_pending_query(first.task_query_id).status == "answered"


@pytest.mark.asyncio
async def test_web_chat_answers_questions_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = _Chat(tmp_path, channel="web")
    config = chat.config
    config.network.public_origin = "http://127.0.0.1"
    config.interactive_apps.internal_website.enabled = True
    config.interactive_apps.internal_website.web_chat_enabled = True
    config.interactive_apps.internal_website.web_chat_token_env_var = "WEB_CHAT_AUTH_TOKEN"
    monkeypatch.setenv("WEB_CHAT_AUTH_TOKEN", "uaweb_test_token")
    app = InternalWebsiteInteractiveApp(config, gateway=chat.gateway, bridge=SimpleNamespace())

    async with TestClient(TestServer(app.build_app())) as client:
        auth = await client.post("/api/web-chat/auth", json={"token": "uaweb_test_token"})
        headers = {"Cookie": f"ua_web_chat_session={auth.cookies['ua_web_chat_session'].value}"}
        created = await (await client.post("/api/web-chat/sessions", headers=headers)).json()
        session_key = created["session"]["session_key"]
        chat.session = chat.store.get_session(session_key)
        first, second = await _two_requests_ask(chat)
        chat.finish_each_answered_task()

        async def send(text: str, request_id: str) -> dict:
            response = await client.post(
                "/api/web-chat/chat",
                headers=headers,
                json={"message": text, "session_key": session_key, "client_request_id": request_id},
            )
            assert response.status == 200
            return await response.json()

        answered = await send("The shared reports folder", "answer_1")
        retried = await send("The shared reports folder", "answer_1")  # browser retry
        transcript = await (
            await client.get(f"/api/web-chat/sessions/{session_key}/messages", headers=headers)
        ).json()
        await send("The second week of June", "answer_2")

    assert chat.lead.answer_ids() == [first.task_query_id, second.task_query_id]
    assert answered["messages"][-1]["content"] == "Done with task_report"
    assert retried["messages"][-1]["content"] == "Done with task_report"
    contents = [message["content"] for message in transcript["messages"]]
    assert contents.index(REPORT_QUESTION) < contents.index(QUESTION_WAITS_IN_LINE_TEXT)
    assert contents.index("The shared reports folder") < contents.index(TRIP_QUESTION)

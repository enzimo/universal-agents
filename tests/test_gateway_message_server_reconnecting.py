"""A person's message while the gateway reconnects to the message server, through the real gateway.

When NATS stays down for longer than a publish waits
(``custom_transport.nats_adapter.PUBLISH_RECONNECT_WAIT_SECONDS``), the adapter
raises ``TransportReconnectingError`` (which the gateway's runtime passes on as
``GatewayMessageServerReconnecting``) and never hands the message to nats-py,
so it is not delivered later. These tests drive the real ``UserGateway``, its
SQLite store, the hosted-chat bridge and Web Chat, and check that the person
always gets a reply saying the message was not sent, that the thread is free
for the next message, and that Web Chat's Retry shows that reply instead of
"still being processed".
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer

from assistant_gateway.application.response_coordinator import (
    MESSAGE_NOT_SENT_RECONNECTING_TEXT,
)
from assistant_gateway.domain.request_state import (
    REQUEST_STATUS_NOT_SENT,
    RUN_STATE_FINISHED,
)
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.task_v1 import Task
from assistant_gateway.application.ports import GatewayMessageServerReconnecting
from tests.test_gateway_question_queue import (
    REPORT_QUESTION,
    _Chat,
    _finished,
    _question,
)
from tests.test_gateway_website_app import InternalWebsiteInteractiveApp


def _reconnecting(chat: _Chat) -> None:
    """Every publish fails and connected is False, matching the adapter during a long outage."""

    async def refuse(*_args, **_kwargs) -> None:
        raise GatewayMessageServerReconnecting()

    chat.lead.connected = False
    chat.lead.publish_durable = refuse  # type: ignore[method-assign]
    chat.lead.command = refuse  # type: ignore[method-assign]
    chat.p1.bridge.send_task_request = refuse  # type: ignore[method-assign]
    chat.p1.bridge.send_task_answer = refuse  # type: ignore[method-assign]


def _reconnected(chat: _Chat) -> None:
    """The message server is back: connected is True, publishes succeed and each task is answered."""

    chat.lead.connected = True
    del chat.lead.publish_durable  # the class method again
    del chat.lead.command  # the class method again
    del chat.p1.bridge.send_task_request
    del chat.p1.bridge.send_task_answer

    async def answer(envelope: MessageEnvelope) -> None:
        content = envelope.msg_content
        if isinstance(content, Task):
            await chat.lead_sends(
                envelope.msg_meta.msg_correlation_id,
                _finished(content.task_id, f"Done: {content.problem_statement}"),
            )

    chat.lead.on_answer = answer


def _new_requests(chat: _Chat) -> list[Task]:
    return [envelope.msg_content for envelope in chat.lead.durable if isinstance(envelope.msg_content, Task)]


@pytest.mark.asyncio
async def test_a_hosted_chat_request_not_sent_while_reconnecting_gets_a_reply_and_frees_the_thread(
    tmp_path: Path,
) -> None:
    chat = _Chat(tmp_path)
    # A new request needs an admitted person; linking a Telegram account to a
    # person is covered elsewhere (test_gateway_phase1), so this chat runs
    # without people accounts.
    chat.config.gateway.users.enabled = False
    chat.restart()
    _reconnecting(chat)

    replies = await chat.person_says("Summarize the sales report")

    assert [reply.text for reply in replies] == [MESSAGE_NOT_SENT_RECONNECTING_TEXT]
    request = chat.store.list_requests_for_session(chat.session.session_key, limit=1)[0]
    assert (request.status, request.run_state) == (REQUEST_STATUS_NOT_SENT, RUN_STATE_FINISHED)

    _reconnected(chat)
    replies = await chat.person_says("Summarize the sales report")

    assert [task.problem_statement for task in _new_requests(chat)] == ["Summarize the sales report"]
    assert [reply.text for reply in replies] == ["Done: Summarize the sales report"]


@pytest.mark.asyncio
async def test_a_hosted_chat_answer_not_sent_while_reconnecting_gets_a_reply_and_the_question_stays_open(
    tmp_path: Path,
) -> None:
    chat = _Chat(tmp_path)
    chat.record_request("corr_report", "Summarize the sales report")
    question = _question("task_report", REPORT_QUESTION)
    await chat.lead_sends("corr_report", question)
    before = chat.store.get_request("corr_report")
    assert before is not None
    _reconnecting(chat)

    replies = await chat.person_says("The shared reports folder")

    assert [reply.text for reply in replies] == [MESSAGE_NOT_SENT_RECONNECTING_TEXT]
    assert chat.open_question_ids() == [question.task_query_id]
    # F8: the refused answer must not overwrite the existing gateway_requests row.
    after = chat.store.get_request("corr_report")
    assert after is not None
    assert (after.status, after.request_kind, after.request_text) == (
        before.status,
        before.request_kind,
        before.request_text,
    )

    _reconnected(chat)
    chat.finish_each_answered_task()
    await chat.person_says("The shared reports folder")

    assert chat.lead.answer_ids() == [question.task_query_id]
    assert chat.open_question_ids() == []
    sent = chat.store.get_request("corr_report")
    assert sent is not None and sent.request_kind == "interactive_query_response"
    assert sent.request_text == "The shared reports folder"


@pytest.mark.asyncio
async def test_web_chat_retry_of_a_request_not_sent_while_reconnecting_shows_the_not_sent_reply(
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
    _reconnecting(chat)

    async with TestClient(TestServer(app.build_app())) as client:
        auth = await client.post("/api/web-chat/auth", json={"token": "uaweb_test_token"})
        headers = {"Cookie": f"ua_web_chat_session={auth.cookies['ua_web_chat_session'].value}"}
        created = await (await client.post("/api/web-chat/sessions", headers=headers)).json()
        session_key = created["session"]["session_key"]
        chat.session = chat.store.get_session(session_key)

        async def send(text: str, request_id: str) -> dict:
            response = await client.post(
                "/api/web-chat/chat",
                headers=headers,
                json={"message": text, "session_key": session_key, "client_request_id": request_id},
            )
            assert response.status == 200
            return await response.json()

        not_sent = await send("Plan the team trip", "request_1")
        retried = await send("Plan the team trip", "request_1")  # the browser's Retry
        _reconnected(chat)
        sent = await send("Plan the team trip", "request_2")
        transcript = await (
            await client.get(f"/api/web-chat/sessions/{session_key}/messages", headers=headers)
        ).json()

    assert not_sent["messages"][-1]["content"] == MESSAGE_NOT_SENT_RECONNECTING_TEXT
    assert retried["messages"][-1]["content"] == MESSAGE_NOT_SENT_RECONNECTING_TEXT
    assert sent["messages"][-1]["content"] == "Done: Plan the team trip"
    # Only the message sent after the reconnect reached the lead.
    assert [task.problem_statement for task in _new_requests(chat)] == ["Plan the team trip"]
    contents = [message["content"] for message in transcript["messages"]]
    assert contents.count(MESSAGE_NOT_SENT_RECONNECTING_TEXT) == 1


@pytest.mark.asyncio
async def test_pre_send_close_during_publish_wait_frees_thread_while_in_flight_close_keeps_running(
    tmp_path: Path,
) -> None:
    """F2: TransportClosedBeforeSendError translates to GatewayMessageServerReconnecting and frees run_state,
    while an ambiguous in-flight ConnectionClosedError leaves run_state='running'."""

    from nats.errors import ConnectionClosedError
    from assistant_gateway.nats_manager_runtime import (
        NatsGatewayManagerRuntime,
        NatsGatewayManagerRuntimeSettings,
    )
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType
    from custom_transport.base import TransportClosedBeforeSendError

    # 1. Pre-send close on NatsGatewayManagerRuntime translates to GatewayMessageServerReconnecting,
    #    and interactive submission frees run_state when send_task_request raises it.
    chat = _Chat(tmp_path)
    chat.config.gateway.users.enabled = False
    chat.restart()
    runtime = NatsGatewayManagerRuntime(
        settings=NatsGatewayManagerRuntimeSettings.from_gateway_config(chat.config)
    )
    control_envelope = MessageEnvelope(
        msg_content=ScheduledMessage(
            schedule_id="sched_close_test",
            payload=Task(task_id="t_close_test", task_type=MessageMetaType.REQUEST, problem_statement="run"),
        ),
        msg_header=MessageHeader(
            from_agent_id="gateway",
            to_routing_path="manager_1234",
            idempotency_key="idem_close_test",
        ),
        msg_meta=MessageMeta(msg_correlation_id="corr_close_test"),
    )

    async def _pre_send_close(**_kwargs):
        raise TransportClosedBeforeSendError()

    runtime._adapter.publish = _pre_send_close  # type: ignore[method-assign]
    with pytest.raises(GatewayMessageServerReconnecting):
        await runtime.publish_durable(control_envelope, routing_key="manager_1234")

    async def _send_via_runtime(_dispatch):
        await runtime.publish_durable(control_envelope, routing_key="manager_1234")

    chat.lead.connected = False
    chat.p1.bridge.send_task_request = _send_via_runtime  # type: ignore[method-assign]

    replies = await chat.person_says("Check quarterly totals")

    assert [reply.text for reply in replies] == [MESSAGE_NOT_SENT_RECONNECTING_TEXT]
    req = chat.store.list_requests_for_session(chat.session.session_key, limit=1)[0]
    assert (req.status, req.run_state) == (REQUEST_STATUS_NOT_SENT, RUN_STATE_FINISHED)

    # 2. Ambiguous in-flight ConnectionClosedError is NOT translated and keeps run_state='running'.
    async def _in_flight_close(**_kwargs):
        raise ConnectionClosedError

    runtime._adapter.publish = _in_flight_close  # type: ignore[method-assign]
    with pytest.raises(ConnectionClosedError):
        await chat.person_says("Second request after in-flight failure")
    req2 = chat.store.list_requests_for_session(chat.session.session_key, limit=1)[0]
    assert req2.request_text == "Second request after in-flight failure"
    assert req2.run_state == "running"


@pytest.mark.asyncio
async def test_pre_enqueue_blob_upload_failure_frees_thread_and_pending_question(
    tmp_path: Path,
) -> None:
    """When pre-enqueue UA1_BLOBS put fails with a NATS disconnect/timeout error, both
    task.request (oversized text or attachment) and task.answer (oversized text) translate
    to GatewayMessageServerReconnecting, reply with MESSAGE_NOT_SENT_RECONNECTING_TEXT,
    and leave the thread / question cleanly freed instead of stuck in run_state='running'."""

    import hashlib
    from nats.errors import ConnectionClosedError, TimeoutError as NatsTimeoutError
    from nats.js.errors import NoStreamResponseError

    from assistant_gateway.channel_bridge import ChannelBridge, ChannelInboundMessage
    from custom_messages.contracts.attachments_v1 import UserTaskAttachment
    from custom_messages.wire.sizes import INLINE_TEXT_MAX_CHARS

    chat = _Chat(tmp_path)
    chat.config.gateway.users.enabled = False
    chat.restart()

    original_put = chat.p1.blob_store.put
    oversized_text = "A" * (INLINE_TEXT_MAX_CHARS + 256)

    # 1. Oversized task.request whose pre-enqueue UA1_BLOBS put times out frees the thread.
    async def _timeout_put(*_args, **_kwargs):
        raise NatsTimeoutError()

    chat.p1.blob_store.put = _timeout_put  # type: ignore[method-assign]
    replies = await chat.person_says(oversized_text)

    assert [reply.text for reply in replies] == [MESSAGE_NOT_SENT_RECONNECTING_TEXT]
    req = chat.store.list_requests_for_session(chat.session.session_key, limit=1)[0]
    assert (req.status, req.run_state) == (REQUEST_STATUS_NOT_SENT, RUN_STATE_FINISHED)
    assert chat.p1.captured == []

    # 2. task.request with an attachment whose pre-enqueue UA1_BLOBS put fails with
    #    NoStreamResponseError also frees the thread cleanly.
    payload = b"attachment-payload-bytes"
    att_path = tmp_path / "notes.txt"
    att_path.write_bytes(payload)
    attachment = UserTaskAttachment(
        attachment_id="att_reconnecting_1",
        filename="notes.txt",
        content_type="text/plain",
        size_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        kind="document",
    )
    chat.p1.bridge._attachment_bytes_loader = lambda _att: payload

    async def _no_stream_put(*_args, **_kwargs):
        raise NoStreamResponseError()

    chat.p1.blob_store.put = _no_stream_put  # type: ignore[method-assign]
    replies_att = await ChannelBridge(chat.gateway.application).handle_inbound(
        ChannelInboundMessage(
            channel_name="telegram",
            user_id=chat.session.user_id,
            chat_id=chat.session.chat_id,
            session_key=chat.session.session_key,
            text="Please read this file",
            attachments=(attachment,),
        )
    )

    assert [reply.text for reply in replies_att] == [MESSAGE_NOT_SENT_RECONNECTING_TEXT]
    req_att = chat.store.list_requests_for_session(chat.session.session_key, limit=1)[0]
    assert (req_att.status, req_att.run_state) == (REQUEST_STATUS_NOT_SENT, RUN_STATE_FINISHED)
    assert chat.p1.captured == []

    # 3. Once reconnected, a follow-up request on the freed thread succeeds normally.
    chat.p1.blob_store.put = original_put  # type: ignore[method-assign]

    async def _answer(envelope: MessageEnvelope) -> None:
        content = envelope.msg_content
        if isinstance(content, Task):
            await chat.lead_sends(
                envelope.msg_meta.msg_correlation_id,
                _finished(content.task_id, f"Done: {content.problem_statement}"),
            )

    chat.lead.on_answer = _answer
    ok_replies = await chat.person_says("Follow-up after reconnect")
    assert [reply.text for reply in ok_replies] == ["Done: Follow-up after reconnect"]

    # 4. Oversized task.answer whose pre-enqueue UA1_BLOBS put fails with ConnectionClosedError
    #    leaves the pending question open so the person can answer again after reconnect.
    chat.record_request("corr_blob_q", "Summarize the sales report")
    question = _question("task_blob_q", REPORT_QUESTION)
    await chat.lead_sends("corr_blob_q", question)

    async def _closed_put(*_args, **_kwargs):
        raise ConnectionClosedError()

    chat.p1.blob_store.put = _closed_put  # type: ignore[method-assign]
    ans_replies = await chat.person_says(oversized_text)

    assert [reply.text for reply in ans_replies] == [MESSAGE_NOT_SENT_RECONNECTING_TEXT]
    assert chat.open_question_ids() == [question.task_query_id]

    # Answering again once UA1_BLOBS is reachable succeeds and closes the question.
    chat.p1.blob_store.put = original_put  # type: ignore[method-assign]
    chat.finish_each_answered_task()
    await chat.person_says("The shared reports folder")
    assert chat.open_question_ids() == []
    assert question.task_query_id in chat.lead.answer_ids()


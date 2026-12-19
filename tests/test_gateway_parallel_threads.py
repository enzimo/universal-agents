"""A thread's Run concurrently setting decides how its requests run.

The person sets it per thread with the switch below Send in Web Chat (owner,
2026-10-29): the gateway saves it on the session, refuses a change while a
request is open in the thread's conversation, and gives each request the
setting it has when the request is admitted (``GatewayContext.parallel_thread``).
The team lead runs a request with the setting on beside its other work
(runtime_hosting.execution_lanes). These tests use the real gateway, so they
check what reaches the team lead, not only what the gateway stores.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer

from assistant_gateway.application.website_application import WebChatParallelSettingResult
from ua_kernel.gateway_domain.sessions import ParallelSettingOutcome
from assistant_gateway.gateway import UserGateway
from assistant_gateway.store import GatewayStateStore
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, RequesterType
from tests.protocol1_work_support import CapturedProtocol1Frame, attach_gateway_protocol1_work
from tests.test_gateway_task_steering import _SteeringTeamServices
from tests.test_gateway_task_steering import _config as steering_config
from tests.test_gateway_website_app import InternalWebsiteInteractiveApp

WEB_CHAT_TOKEN = "uaweb_parallel_test"
LOCKED_TEXT = "This chat is working on a request. You can change Run concurrently after it replies."


class _AnsweringTransport(_SteeringTeamServices):
    """The manager: answers each request at once and accepts each piece of guidance."""

    def __init__(self) -> None:
        super().__init__()
        self.gateway: UserGateway | None = None
        self.durable: list[MessageEnvelope] = []
        self.protocol1_requests: list[CapturedProtocol1Frame] = []

    async def publish_durable(self, envelope: MessageEnvelope, *, routing_key: str) -> None:
        del routing_key
        self.durable.append(envelope)
        assert self.gateway is not None
        await self.gateway._manager_client.handle_response(
            MessageEnvelope(
                msg_content=Task(
                    task_id=envelope.msg_content.task_id, task_type=MessageMetaType.RESPONSE, answer="Done."
                ),
                msg_header=MessageHeader(
                    from_agent_id="manager_agent_1", to_routing_path="team_steering_gateway", agent_signature=""
                ),
                msg_meta=envelope.msg_meta.model_copy(
                    update={"requester_type": RequesterType.USER_REQUESTER, "is_response_requested": False}
                ),
            )
        )

    async def on_protocol1_publish(self, captured: CapturedProtocol1Frame) -> None:
        if captured.kind != "task.request":
            return
        self.protocol1_requests.append(captured)
        assert self.gateway is not None
        body = captured.body
        work = body.get("work") or {}
        task_id = str(body["task_id"])
        req_record = self.gateway.state_store.get_request_by_task_id(task_id)
        corr_id = req_record.correlation_id if req_record is not None else None
        await self.gateway._manager_client.handle_response(
            MessageEnvelope(
                msg_content=Task(
                    task_id=task_id, task_type=MessageMetaType.RESPONSE, answer="Done."
                ),
                msg_header=MessageHeader(
                    from_agent_id="manager_agent_1", to_routing_path="team_steering_gateway", agent_signature=""
                ),
                msg_meta=MessageMeta(
                    msg_correlation_id=corr_id,
                    conversation_id=work.get("conversation_id"),
                    requester_type=RequesterType.USER_REQUESTER,
                    is_response_requested=False,
                    gateway_context=GatewayContext(
                        delivery_ref=work.get("delivery_ref"),
                        delivery_mode=work.get("delivery_mode") or "interactive",
                        parallel_thread=bool(work.get("parallel_thread", False)),
                    ),
                ),
            )
        )

    def marks(self) -> list[bool]:
        return [bool((frame.body.get("work") or {}).get("parallel_thread", False)) for frame in self.protocol1_requests]


def _gateway(
    tmp_path: Path,
    *,
    web_chat: bool = False,
    monkeypatch=None,
    token_signer=None,
) -> tuple[UserGateway, _AnsweringTransport]:
    config = steering_config(tmp_path)
    if web_chat:
        config.network.public_origin = "http://127.0.0.1"
        config.interactive_apps.internal_website.enabled = True
        config.interactive_apps.internal_website.web_chat_enabled = True
        config.interactive_apps.internal_website.web_chat_token_env_var = "WEB_CHAT_AUTH_TOKEN"
        monkeypatch.setenv("WEB_CHAT_AUTH_TOKEN", WEB_CHAT_TOKEN)
    transport = _AnsweringTransport()
    gateway = UserGateway(
        config,
        output_sink=None,
        state_store=GatewayStateStore(str(tmp_path / "gateway.db")),
        team_services=transport,
        token_signer=token_signer,
    )
    transport.gateway = gateway
    attach_gateway_protocol1_work(gateway, on_publish=transport.on_protocol1_publish)
    return gateway, transport


def _set(gateway: UserGateway, session, value: bool) -> ParallelSettingOutcome:
    return gateway.session_repository.set_session_parallel(
        session.session_key, conversation_id=session.conversation_id, parallel_thread=value
    )


async def _web_chat_thread(client: TestClient) -> dict:
    await client.post("/api/web-chat/auth", json={"token": WEB_CHAT_TOKEN})
    created = await client.post("/api/web-chat/sessions")
    assert created.status == 201
    return (await created.json())["session"]


async def _send(client: TestClient, thread: dict, text: str, *, request_id: str, with_file: bool = False):
    payload = {
        "session_key": thread["session_key"],
        "conversation_id": thread["conversation_id"],
        "message": text,
        "client_request_id": request_id,
    }
    if not with_file:
        return await client.post("/api/web-chat/chat", json=payload)
    form = FormData()
    for key, value in payload.items():
        form.add_field(key, value)
    form.add_field("attachments[]", b"notes", filename="notes.txt", content_type="text/plain")
    return await client.post("/api/web-chat/chat", data=form)


async def _switch(client: TestClient, thread: dict, value, **extra):
    body = {"parallel_thread": value, "conversation_id": thread["conversation_id"], **extra}
    return await client.patch(f"/api/web-chat/sessions/{thread['session_key']}", json=body)


async def _listed(client: TestClient, thread: dict) -> dict:
    sessions = (await (await client.get("/api/web-chat/sessions")).json())["sessions"]
    return next(item for item in sessions if item["session_key"] == thread["session_key"])


async def _thread_states(client: TestClient) -> dict:
    return await (await client.get("/api/web-chat/events")).json()


@pytest.mark.asyncio
@pytest.mark.parametrize("with_file", [False, True])
async def test_the_switch_keeps_the_conversation_and_later_requests_follow_it(
    tmp_path: Path, monkeypatch, with_file
) -> None:
    """New threads start with Run concurrently on; toggling off and back on continues the thread with its history."""

    gateway, transport = _gateway(tmp_path, web_chat=True, monkeypatch=monkeypatch)
    app = InternalWebsiteInteractiveApp(gateway.config, gateway=gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(app.build_app())) as client:
        thread = await _web_chat_thread(client)
        assert thread["parallel_thread"] is True
        assert (await _send(client, thread, "Message 0", request_id="reply_0")).status == 200
        before = await _thread_states(client)

        switched = await _switch(client, thread, False)
        assert switched.status == 200, await switched.text()
        assert (await switched.json())["parallel_thread"] is False
        assert (await _listed(client, thread))["parallel_thread"] is False
        after = await _thread_states(client)
        assert after["threads_revision"] != before["threads_revision"], "other open pages reload the setting"
        for index in (1, 2):
            response = await _send(client, thread, f"Message {index}", request_id=f"reply_{index}", with_file=with_file)
            assert response.status == 200, await response.text()

        assert (await _switch(client, thread, True)).status == 200
        assert (await _send(client, thread, "Message 3", request_id="reply_3")).status == 200
        history = await (await client.get(f"/api/web-chat/sessions/{thread['session_key']}/messages")).json()

    assert transport.marks() == [True, False, False, True]
    assert {(frame.body.get("work") or {}).get("conversation_id") for frame in transport.protocol1_requests} == {
        thread["conversation_id"]
    }
    first_task = transport.protocol1_requests[0].body["task_id"]
    assert (
        (transport.protocol1_requests[1].body.get("work") or {}).get("follows_task_id") == first_task
    ), "the model keeps the thread's history"
    user_rows = [item["content"] for item in history["messages"] if item["role"] == "user"]
    assert user_rows == ["Message 0", "Message 1", "Message 2", "Message 3"]


@pytest.mark.asyncio
async def test_the_switch_refuses_other_people_stale_pages_and_bad_values(tmp_path: Path, monkeypatch) -> None:
    gateway, _transport = _gateway(tmp_path, web_chat=True, monkeypatch=monkeypatch)
    app = InternalWebsiteInteractiveApp(gateway.config, gateway=gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(app.build_app())) as client:
        thread = await _web_chat_thread(client)
        sessions = app.application.sessions
        assert sessions.set_web_chat_session_parallel(
            session_key=thread["session_key"], conversation_id=thread["conversation_id"],
            parallel_thread=False, owner_canonical_user_id="another-person",
        ) is WebChatParallelSettingResult.NOT_FOUND
        cli = gateway.application.start_new_session(channel_name="cli", user_id="user", chat_id="cli")
        assert cli.parallel_thread is True
        assert sessions.set_web_chat_session_parallel(
            session_key=cli.session_key, conversation_id=cli.conversation_id,
            parallel_thread=False, owner_canonical_user_id=None,
        ) is WebChatParallelSettingResult.NOT_FOUND, "only Web Chat threads have the switch"

        stale = await _switch(client, thread, False, conversation_id="old-conversation")
        assert stale.status == 409
        assert await stale.text() == "This chat moved to another conversation. Reload it and try again."
        missing = await client.patch("/api/web-chat/sessions/no-such-thread",
                                     json={"parallel_thread": False, "conversation_id": "conv"})
        assert missing.status == 404
        for value in ("true", "yes", 1, None):
            assert (await _switch(client, thread, value)).status == 400
        no_conversation = await client.patch(f"/api/web-chat/sessions/{thread['session_key']}",
                                             json={"parallel_thread": False})
        assert no_conversation.status == 400
        both = await _switch(client, thread, False, session_alias="Report")
        assert both.status == 400

        assert (await _listed(client, thread))["parallel_thread"] is True


def test_switch_conversation_preserves_parallel_thread_setting(tmp_path: Path) -> None:
    """Switching conversations keeps the session's parallel_thread setting (default True or explicit False)."""

    gateway, _transport = _gateway(tmp_path)
    default_on = gateway.application.start_new_session(channel_name="cli", user_id="user", chat_id="cli")
    assert default_on.parallel_thread is True
    switched_on = gateway.application._sessions.switch_conversation(
        session_key=default_on.session_key,
        conversation_id="conv_other_1",
        last_task_id="task_1",
    )
    assert switched_on is not None and switched_on.parallel_thread is True

    explicit_off = gateway.application.start_new_session(channel_name="website", user_id="alice", chat_id="web-chat")
    assert _set(gateway, explicit_off, False) is ParallelSettingOutcome.SAVED
    switched_off = gateway.application._sessions.switch_conversation(
        session_key=explicit_off.session_key,
        conversation_id="conv_other_2",
        last_task_id="task_2",
    )
    assert switched_off is not None and switched_off.parallel_thread is False


def test_schedule_saved_from_default_on_thread_stores_parallel_thread_one(tmp_path: Path) -> None:
    """C06: schedules created from a default-on thread inherit parallel_thread=1 in scheduled_messages."""

    from datetime import datetime, timedelta, timezone

    from custom_agents.schedule_store import ScheduleStore
    from custom_messages.contracts.schedule_v1 import ScheduledMessage

    gateway, _transport = _gateway(tmp_path)
    session = gateway.application.start_new_session(channel_name="website", user_id="alice", chat_id="web-chat")
    assert session.parallel_thread is True

    schedule_store = ScheduleStore(str(tmp_path / "schedules.db"))
    schedule = ScheduledMessage(
        schedule_id="sched_from_default_on",
        next_fire_at=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
        payload=Task(task_id="task_sched_1", task_type=MessageMetaType.REQUEST, problem_statement="Check status"),
        payload_meta=MessageMeta(
            conversation_id=session.conversation_id,
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(
                delivery_mode="interactive",
                parallel_thread=session.parallel_thread,
            ),
        ),
        interval_ms=60_000,
    )
    schedule_store.add(schedule)
    # Claiming with parallel_thread=True finds it (scheduled_messages.parallel_thread = 1).
    assert schedule_store.get_next_wake_time(parallel_thread=True) is not None
    assert schedule_store.get_next_wake_time(parallel_thread=False) is None

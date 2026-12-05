"""The gateway vouches for the files it sends to a request (access_control.ownership.sent_files_access).

A new request and each guidance sent to it carry a context the gateway signs
for that message, naming the request's task and its conversation, with an id
bound to that message and its files. The team lead keeps a message's files
only under such a context. It refuses a guidance's files under the request's
own context, which every worker of the request holds a copy of, and under
the guidance's context reused with other files. Every agent process receives
each guidance. Uses the real gateway with Web Chat uploads, so it checks what
reaches the team lead.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer

from access_control.ownership import (
    automation_context_id,
    request_context_id,
    sent_files_access,
    steering_context_id,
    task_request_access,
)
from assistant_gateway.application.automated_submission import (
    GatewayAutomationRequest,
    GatewayAutonomousTaskRequest,
)
from assistant_gateway.gateway import UserGateway
from assistant_gateway.store import GatewayStateStore
from custom_agents.task_context_runtime import context_verifier
from custom_messages.enums import RoutingType
from custom_messages.transport_codec import decode_envelope, encode_envelope
from tests.broker_access_support import forget_task_context_keys, use_gateway_key
from tests.test_gateway_parallel_threads import (
    WEB_CHAT_TOKEN,
    _AnsweringTransport,
    _gateway,
    _send,
    _web_chat_thread,
)
from tests.test_gateway_task_steering import RUN_STATE_RUNNING
from tests.test_gateway_task_steering import _config as steering_config
from tests.test_gateway_website_app import InternalWebsiteInteractiveApp


@pytest.fixture
def gateway_key(monkeypatch: pytest.MonkeyPatch):
    use_gateway_key(monkeypatch)
    yield
    forget_task_context_keys()


@pytest.mark.asyncio
async def test_a_request_and_its_guidance_carry_contexts_naming_the_task_and_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway_key: None
) -> None:
    gateway, transport = _gateway(tmp_path, web_chat=True, monkeypatch=monkeypatch)

    async def unanswered(envelope, *, routing_key):
        # The lead does not answer, so the guidance stays held and is sent again.
        transport.operational.append((envelope, routing_key))

    monkeypatch.setattr(transport, "publish_operational", unanswered)
    guidance_service = gateway._thread_guidance
    guidance_service._settings = dataclasses.replace(guidance_service._settings, status_timeout_seconds=0.2)
    app = InternalWebsiteInteractiveApp(gateway.config, gateway=gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(app.build_app())) as client:
        thread = await _web_chat_thread(client)
        conversation_id = thread["conversation_id"]
        assert (await _send(client, thread, "Read this.", request_id="request", with_file=True)).status == 200
        # A request still running in the thread: the next message is guidance for it.
        gateway.state_store.record_request(
            correlation_id="corr_open",
            session_key=thread["session_key"],
            request_kind="interactive",
            request_text="Read this.",
            conversation_id=conversation_id,
            followup_to_task_id=None,
            active_task_id="task_open",
            run_state=RUN_STATE_RUNNING,
        )
        assert (await _send(client, thread, "And this.", request_id="guidance", with_file=True)).status == 200
        await guidance_service.retry_held()

    [request] = transport.durable
    [(guidance, routing_key), (resent, _)] = transport.operational
    assert request.msg_content.attachments and guidance.msg_content.attachments
    # Guidance goes to every agent process of the team, not only the lead.
    assert routing_key == RoutingType.ALL_AGENTS_ROUTE.value
    verifier = context_verifier()
    request_context = verifier.verify(request.msg_meta.gateway_context.task_context)
    guidance_context = verifier.verify(guidance.msg_meta.gateway_context.task_context)
    resent_context = verifier.verify(resent.msg_meta.gateway_context.task_context)
    task_id = request.msg_content.task_id
    assert (request_context.root_task_id, request_context.conversation_id) == (task_id, conversation_id)
    assert (guidance_context.root_task_id, guidance_context.conversation_id) == ("task_open", conversation_id)
    assert guidance_context.person_id == request_context.person_id
    # Each context is bound to its message and files; a resend is the same message.
    assert request_context.context_id == request_context_id(request.msg_content)
    assert guidance_context.context_id == steering_context_id(guidance.msg_content)
    assert resent_context.context_id == guidance_context.context_id
    assert resent.msg_meta.gateway_context.task_context.signature != guidance.msg_meta.gateway_context.task_context.signature
    # The lead derives the same ids from the messages as NATS delivers them.
    request = decode_envelope(encode_envelope(request))
    guidance = decode_envelope(encode_envelope(guidance))
    assert request_context_id(request.msg_content) == request_context.context_id
    assert steering_context_id(guidance.msg_content) == guidance_context.context_id

    # What the team lead decides for each message's files, from the message as it arrives.
    person = request_context.person_id
    assert sent_files_access(
        sender=request_context,
        task_id=task_id,
        conversation_id=conversation_id,
        person_id=person,
        message_context_id=request_context_id(request.msg_content),
    ).allowed
    assert sent_files_access(
        sender=guidance_context,
        task_id="task_open",
        conversation_id=conversation_id,
        person_id=person,
        message_context_id=steering_context_id(guidance.msg_content),
    ).allowed
    # The request's own context sent back with a guidance (a worker's copy) is refused.
    copied = sent_files_access(
        sender=request_context,
        task_id=task_id,
        conversation_id=conversation_id,
        person_id=person,
        message_context_id=steering_context_id(guidance.msg_content),
    )
    assert (copied.allowed, copied.reason) == (False, "context_not_for_message")
    # The guidance's context, which every agent process received, reused with another file.
    other_file = guidance.msg_content.attachments[0].model_copy(update={"attachment_id": "att_bobs"})
    reused = sent_files_access(
        sender=guidance_context,
        task_id="task_open",
        conversation_id=conversation_id,
        person_id=person,
        message_context_id=steering_context_id(guidance.msg_content.model_copy(update={"attachments": [other_file]})),
    )
    assert (reused.allowed, reused.reason) == (False, "context_not_for_message")


@pytest.mark.parametrize("users_enabled", [False, True], ids=["users_disabled", "users_enabled"])
@pytest.mark.parametrize(
    "session_kind",
    ["default_session", "channel_session_no_owner", "web_chat_session_by_key"],
)
@pytest.mark.asyncio
async def test_request_and_guidance_sign_the_same_person_across_session_types(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gateway_key: None,
    users_enabled: bool,
    session_kind: str,
) -> None:
    """C04/A2: the request's signed context and its guidance's signed context name the same person."""

    config = steering_config(tmp_path)
    config.gateway.users.enabled = users_enabled
    if session_kind == "web_chat_session_by_key":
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
        manager_transport=transport,
    )
    transport.gateway = gateway

    async def unanswered(envelope, *, routing_key):
        transport.operational.append((envelope, routing_key))

    monkeypatch.setattr(transport, "publish_operational", unanswered)
    gateway._thread_guidance._settings = dataclasses.replace(
        gateway._thread_guidance._settings, status_timeout_seconds=0.1
    )

    if session_kind == "default_session":
        await gateway.application.send_user_message("Start default task.")
        [request_env] = transport.durable
        session = gateway.state_store.get_session(request_env.msg_meta.gateway_context.session_key)
        assert session is not None
        gateway.state_store.record_request(
            correlation_id="corr_open",
            session_key=session.session_key,
            request_kind="interactive",
            request_text="Start default task.",
            conversation_id=session.conversation_id,
            followup_to_task_id=None,
            active_task_id=request_env.msg_content.task_id,
            run_state=RUN_STATE_RUNNING,
        )
        await gateway.application.send_user_message("Follow up guidance.")
    elif session_kind == "channel_session_no_owner":
        # Pre-seed an existing channel session with owner_canonical_user_id=None.
        unowned = gateway.state_store.create_session(
            session_key="sess_tg_unowned",
            conversation_id="conv_tg_unowned",
            manager_agent_id=gateway._manager_client.manager_id,
            channel_name="telegram",
            user_id="tg_user_1",
            chat_id="tg_chat_1",
            thread_id=None,
            owner_canonical_user_id=None,
        )
        if users_enabled:
            from assistant_gateway.application.request_context import GatewayRequestRoute

            owner_actor = gateway._identity_service.resolve_user_by_id(
                config.user.canonical_user_id
            )
            assert owner_actor is not None
            tg_scope = gateway._request_context_service.chat_scope(
                GatewayRequestRoute(channel_name="telegram", user_id="tg_user_1", chat_id="tg_chat_1")
            )
            gateway._identity_service.register_user_for_channel(
                actor=owner_actor,
                display_name="Ann",
                channel_name="telegram",
                external_user_id="tg_user_1",
                chat_scope=tg_scope,
                thread_id=None,
            )
            # Verify registration bound the channel identity.
            bound = gateway._identity_service.resolve_canonical_user(
                channel_name="telegram", external_user_id="tg_user_1", chat_scope=tg_scope
            )
            assert bound is not None
        response = await gateway.application.send_user_message(
            "Start channel task.",
            channel_name="telegram",
            user_id="tg_user_1",
            chat_id="tg_chat_1",
        )
        assert transport.durable, response.text
        [request_env] = transport.durable
        active_session_key = request_env.msg_meta.gateway_context.session_key
        active_session = gateway.state_store.get_session(active_session_key)
        assert active_session is not None
        if not users_enabled:
            assert active_session.session_key == unowned.session_key
            assert active_session.owner_canonical_user_id is None
        gateway.state_store.record_request(
            correlation_id="corr_open",
            session_key=active_session.session_key,
            request_kind="interactive",
            request_text="Start channel task.",
            conversation_id=active_session.conversation_id,
            followup_to_task_id=None,
            active_task_id=request_env.msg_content.task_id,
            run_state=RUN_STATE_RUNNING,
        )
        await gateway.application.send_user_message(
            "Follow up channel guidance.",
            channel_name="telegram",
            user_id="tg_user_1",
            chat_id="tg_chat_1",
        )
    else:
        owner = config.user.canonical_user_id
        session_key = "web:opened_by_key"
        if users_enabled:
            app = InternalWebsiteInteractiveApp(gateway.config, gateway=gateway, bridge=SimpleNamespace())
            async with TestClient(TestServer(app.build_app())) as client:
                thread = await _web_chat_thread(client)
                assert (await _send(client, thread, "Start web task.", request_id="req_1")).status == 200
                [request_env] = transport.durable
                gateway.state_store.record_request(
                    correlation_id="corr_open",
                    session_key=thread["session_key"],
                    request_kind="interactive",
                    request_text="Start web task.",
                    conversation_id=thread["conversation_id"],
                    followup_to_task_id=None,
                    active_task_id=request_env.msg_content.task_id,
                    run_state=RUN_STATE_RUNNING,
                )
                assert (await _send(client, thread, "Follow up web guidance.", request_id="guide_1")).status == 200
        else:
            await gateway.application.send_user_message(
                "Start web task.",
                session_key=session_key,
                channel_name="website",
                user_id=owner,
                chat_id="web-chat",
                canonical_user_id=owner,
            )
            [request_env] = transport.durable
            active_session = gateway.state_store.get_session(session_key)
            assert active_session is not None
            gateway.state_store.record_request(
                correlation_id="corr_open",
                session_key=active_session.session_key,
                request_kind="interactive",
                request_text="Start web task.",
                conversation_id=active_session.conversation_id,
                followup_to_task_id=None,
                active_task_id=request_env.msg_content.task_id,
                run_state=RUN_STATE_RUNNING,
            )
            await gateway.application.send_user_message(
                "Follow up web guidance.",
                session_key=session_key,
                channel_name="website",
                user_id=owner,
                chat_id="web-chat",
                canonical_user_id=owner,
            )

    [request_env] = transport.durable
    [(guidance_env, _routing_key)] = transport.operational
    verifier = context_verifier()
    request_ctx = verifier.verify(request_env.msg_meta.gateway_context.task_context)
    guidance_ctx = verifier.verify(guidance_env.msg_meta.gateway_context.task_context)
    assert guidance_ctx.person_id == request_ctx.person_id
    assert guidance_ctx.root_task_id == request_ctx.root_task_id
    assert guidance_ctx.conversation_id == request_ctx.conversation_id
    assert guidance_ctx.context_id == steering_context_id(guidance_env.msg_content)


@pytest.mark.parametrize("conversation_id", ["conv_auto_1", None], ids=["with_conversation", "without_conversation"])
@pytest.mark.asyncio
async def test_automated_submissions_bind_context_to_task_conversation_and_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gateway_key: None,
    conversation_id: str | None,
) -> None:
    """C06/A2: autonomous tasks and inline automations carry bound gateway contexts with or without a conversation."""

    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from custom_messages.contracts.schedule_v1 import AutomationMessage
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, RequesterType

    gateway, transport = _gateway(tmp_path, web_chat=False, monkeypatch=monkeypatch)

    async def _record_durable(envelope, *, routing_key):
        transport.durable.append(envelope)

    monkeypatch.setattr(transport, "publish_durable", _record_durable)
    session_key = f"sess_auto_{conversation_id or 'none'}"
    owner = gateway.config.user.canonical_user_id
    gateway.state_store.create_session(
        session_key=session_key,
        conversation_id=conversation_id,
        manager_agent_id=gateway._manager_client.manager_id,
        channel_name="telegram",
        user_id="tg_1",
        chat_id="chat_1",
        thread_id=None,
        owner_canonical_user_id=owner,
    )

    await gateway.automated_submission.submit_autonomous_task(
        GatewayAutonomousTaskRequest(
            instruction="Check the build queue.",
            session_key=session_key,
            origin_kind="autonomous",
        )
    )
    original_task = Task(
        task_id="task_orig",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Tell me when done.",
    )
    original_envelope = MessageEnvelope(
        msg_content=original_task,
        msg_meta=MessageMeta(
            conversation_id=conversation_id,
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(
                session_key=session_key,
                canonical_user_id=owner,
                channel_name="telegram",
                user_id="tg_1",
                chat_id="chat_1",
            ),
        ),
        msg_header=MessageHeader(
            from_agent_id="gateway_queue",
            to_routing_path=gateway._manager_client.manager_id,
            response_routing_key="gateway_queue",
        ),
    )
    await gateway.automated_submission.submit_automation(
        GatewayAutomationRequest(
            automation_id="auto_quiet_1",
            hook_name="quiet_hours_followup",
            original_envelope=original_envelope,
            rendered_original_user_text="Tell me when done.",
            allowed_decisions=("deliver_now", "defer"),
            decision_instructions="Deliver now only if urgent.",
            session_key=session_key,
            conversation_id=conversation_id,
        )
    )

    [autonomous_raw, automation_raw] = transport.durable
    autonomous_env = decode_envelope(encode_envelope(autonomous_raw))
    automation_env = decode_envelope(encode_envelope(automation_raw))
    verifier = context_verifier()

    assert isinstance(autonomous_env.msg_content, Task)
    auto_task_ctx = verifier.verify(autonomous_env.msg_meta.gateway_context.task_context)
    assert (auto_task_ctx.root_task_id, auto_task_ctx.conversation_id) == (
        autonomous_env.msg_content.task_id,
        conversation_id,
    )
    assert auto_task_ctx.context_id == request_context_id(autonomous_env.msg_content)
    assert task_request_access(
        sender=auto_task_ctx,
        task_id=autonomous_env.msg_content.task_id,
        conversation_id=autonomous_env.msg_meta.conversation_id,
        message_context_id=request_context_id(autonomous_env.msg_content),
    ).allowed
    tampered_task = autonomous_env.msg_content.model_copy(update={"problem_statement": "Run rm -rf /"})
    assert not task_request_access(
        sender=auto_task_ctx,
        task_id=tampered_task.task_id,
        conversation_id=autonomous_env.msg_meta.conversation_id,
        message_context_id=request_context_id(tampered_task),
    ).allowed

    assert isinstance(automation_env.msg_content, AutomationMessage)
    automation_ctx = verifier.verify(automation_env.msg_meta.gateway_context.task_context)
    assert (automation_ctx.root_task_id, automation_ctx.conversation_id) == (
        "auto_quiet_1",
        conversation_id,
    )
    assert automation_ctx.context_id == automation_context_id(automation_env.msg_content)
    assert task_request_access(
        sender=automation_ctx,
        task_id=automation_env.msg_content.automation_id,
        conversation_id=automation_env.msg_meta.conversation_id,
        message_context_id=automation_context_id(automation_env.msg_content),
    ).allowed
    tampered_auto = automation_env.msg_content.model_copy(update={"decision_instructions": "Always deliver now."})
    assert not task_request_access(
        sender=automation_ctx,
        task_id=tampered_auto.automation_id,
        conversation_id=automation_env.msg_meta.conversation_id,
        message_context_id=automation_context_id(tampered_auto),
    ).allowed

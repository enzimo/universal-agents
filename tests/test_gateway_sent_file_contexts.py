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
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer

from access_control.authority_verifier import AuthorityTokenVerifier
from access_control.ownership import request_context_id, sent_files_access, steering_context_id
from access_control.task_identity import resolve_task_identity
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, RoutingType
from custom_messages.transport_codec import decode_envelope, encode_envelope
from custom_messages.wire.authority_bindings import AuthorityTokenRecord
from custom_transport.protocol1.work_blobs import decode_protocol1_attachments
from storage.access_repository import AccessRepository
from tests.broker_access_support import (
    BrokerGatewayTokenSigner,
    broker_trust_store,
    forget_task_context_keys,
)
from tests.test_gateway_parallel_threads import _gateway, _send, _web_chat_thread
from tests.test_gateway_task_steering import RUN_STATE_RUNNING
from tests.test_gateway_website_app import InternalWebsiteInteractiveApp


@pytest.fixture
def gateway_key():
    forget_task_context_keys()
    yield
    forget_task_context_keys()


@pytest.mark.asyncio
async def test_a_request_and_its_guidance_carry_contexts_naming_the_task_and_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway_key: None
) -> None:
    gateway, transport = _gateway(
        tmp_path,
        web_chat=True,
        monkeypatch=monkeypatch,
        token_signer=BrokerGatewayTokenSigner(),
    )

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

    [request_frame] = transport.protocol1_requests
    [(guidance, routing_key), (resent, _)] = transport.operational
    request_body = request_frame.body
    request_work = request_body.get("work") or {}
    request_task = Task(
        task_id=str(request_body["task_id"]),
        task_type=MessageMetaType.REQUEST,
        problem_statement=str(request_body.get("instructions") or ""),
        attachments=decode_protocol1_attachments(request_body.get("attachments")),
    )
    request_token = AuthorityTokenRecord.model_validate(request_frame.authority)
    assert request_task.attachments and guidance.msg_content.attachments
    # Guidance goes to every agent process of the team, not only the lead.
    assert routing_key == RoutingType.ALL_AGENTS_ROUTE.value
    verifier = AuthorityTokenVerifier(
        broker_trust_store(),
        people=AccessRepository(gateway.config.manager_storage_settings),
    )
    team_id = gateway.config.manager.team_id
    request_context = resolve_task_identity(
        verifier=verifier,
        team_id=team_id,
        task_context=request_token,
        schedule_run=None,
        schedule_runs=None,
    )
    guidance_context = resolve_task_identity(
        verifier=verifier,
        team_id=team_id,
        task_context=guidance.msg_meta.gateway_context.task_context,
        schedule_run=None,
        schedule_runs=None,
    )
    resent_context = resolve_task_identity(
        verifier=verifier,
        team_id=team_id,
        task_context=resent.msg_meta.gateway_context.task_context,
        schedule_run=None,
        schedule_runs=None,
    )
    task_id = request_task.task_id
    assert request_context.root_task_id == task_id
    assert guidance_context.root_task_id == "task_open"
    assert guidance_context.person_id == request_context.person_id
    # Each context is bound to its message and files; a resend is the same message.
    assert request_context.context_id == request_context_id(request_task)
    assert guidance_context.context_id == steering_context_id(guidance.msg_content)
    assert resent_context.context_id == guidance_context.context_id
    assert resent.msg_meta.gateway_context.task_context.signature != guidance.msg_meta.gateway_context.task_context.signature
    # The lead derives the same ids from the messages as NATS delivers them.
    wire_frame = json.loads(request_frame.raw.decode("utf-8"))
    wire_body = wire_frame["body"]
    wire_request_task = Task(
        task_id=str(wire_body["task_id"]),
        task_type=MessageMetaType.REQUEST,
        problem_statement=str(wire_body.get("instructions") or ""),
        attachments=decode_protocol1_attachments(wire_body.get("attachments")),
    )
    guidance = decode_envelope(encode_envelope(guidance))
    assert request_context_id(wire_request_task) == request_context.context_id
    assert steering_context_id(guidance.msg_content) == guidance_context.context_id

    # What the team lead decides for each message's files, from the message as it arrives.
    person = request_context.person_id
    assert sent_files_access(
        sender=request_context,
        task_id=task_id,
        conversation_id=conversation_id,
        message_conversation_id=request_work.get("conversation_id"),
        person_id=person,
        message_context_id=request_context_id(wire_request_task),
    ).allowed
    assert sent_files_access(
        sender=guidance_context,
        task_id="task_open",
        conversation_id=conversation_id,
        message_conversation_id=guidance.msg_meta.conversation_id,
        person_id=person,
        message_context_id=steering_context_id(guidance.msg_content),
    ).allowed
    # The request's own context sent back with a guidance (a worker's copy) is refused.
    copied = sent_files_access(
        sender=request_context,
        task_id=task_id,
        conversation_id=conversation_id,
        message_conversation_id=guidance.msg_meta.conversation_id,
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
        message_conversation_id=guidance.msg_meta.conversation_id,
        person_id=person,
        message_context_id=steering_context_id(guidance.msg_content.model_copy(update={"attachments": [other_file]})),
    )
    assert (reused.allowed, reused.reason) == (False, "context_not_for_message")

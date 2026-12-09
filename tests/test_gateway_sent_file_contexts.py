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

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

from access_control.authority_verifier import AuthorityTokenVerifier
from access_control.ownership import request_context_id, sent_files_access
from access_control.task_identity import resolve_task_identity
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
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

    from assistant_gateway.application.team_commands import TeamServicesNoAnswer

    steers: list[tuple[dict[str, Any], str, str]] = []

    async def unanswered(kind, body, *, person_ref, request_id):
        # Team services do not confirm, so the guidance stays held and is sent again.
        assert kind == "tasks.steer"
        steers.append((dict(body), person_ref, request_id))
        raise TeamServicesNoAnswer("unconfirmed")

    monkeypatch.setattr(transport, "command", unanswered)
    guidance_service = gateway._thread_guidance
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
    [(first_steer, first_person_ref, first_req_id), (resent_steer, resent_person_ref, resent_req_id)] = steers
    request_body = request_frame.body
    request_work = request_body.get("work") or {}
    request_task = Task(
        task_id=str(request_body["task_id"]),
        task_type=MessageMetaType.REQUEST,
        problem_statement=str(request_body.get("instructions") or ""),
        attachments=decode_protocol1_attachments(request_body.get("attachments")),
    )
    request_token = AuthorityTokenRecord.model_validate(request_frame.authority)
    first_attachments = decode_protocol1_attachments(first_steer.get("attachments"))
    resent_attachments = decode_protocol1_attachments(resent_steer.get("attachments"))
    assert request_task.attachments and first_attachments and resent_attachments
    # Guidance travels via svc.team.tasks.steer with a stable steer_id across retries.
    assert first_steer["task_id"] == "task_open"
    assert resent_steer["task_id"] == "task_open"
    assert first_steer["steer_id"] == first_req_id == resent_steer["steer_id"] == resent_req_id
    assert first_person_ref == resent_person_ref
    assert [a.attachment_id for a in first_attachments] == [a.attachment_id for a in resent_attachments]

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
    task_id = request_task.task_id
    assert request_context.root_task_id == task_id
    # Request context is bound to its message, conversation, and files.
    assert request_context.context_id == request_context_id(request_task, conversation_id=conversation_id)
    # The lead derives the same id from the message as NATS delivers it.
    wire_frame = json.loads(request_frame.raw.decode("utf-8"))
    wire_body = wire_frame["body"]
    wire_request_task = Task(
        task_id=str(wire_body["task_id"]),
        task_type=MessageMetaType.REQUEST,
        problem_statement=str(wire_body.get("instructions") or ""),
        attachments=decode_protocol1_attachments(wire_body.get("attachments")),
    )
    assert request_context_id(wire_request_task, conversation_id=request_work.get("conversation_id")) == request_context.context_id

    # What the team lead decides for the request's files, from the message as it arrives.
    person = request_context.person_id
    assert sent_files_access(
        sender=request_context,
        task_id=task_id,
        conversation_id=conversation_id,
        message_conversation_id=request_work.get("conversation_id"),
        person_id=person,
        message_context_id=request_context_id(wire_request_task, conversation_id=request_work.get("conversation_id")),
    ).allowed
    # The request's own context reused with a different message or different file is refused.
    other_file = request_task.attachments[0].model_copy(update={"attachment_id": "att_bobs"})
    reused = sent_files_access(
        sender=request_context,
        task_id=task_id,
        conversation_id=conversation_id,
        message_conversation_id=request_work.get("conversation_id"),
        person_id=person,
        message_context_id=request_context_id(
            request_task.model_copy(update={"attachments": [other_file]}),
            conversation_id=conversation_id,
        ),
    )
    assert (reused.allowed, reused.reason) == (False, "context_not_for_message")


@pytest.mark.asyncio
async def test_interactive_submission_with_replied_message_and_file_matches_agent_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gateway_key: None
) -> None:
    """Real gateway interactive submission with a replied_message and file round-trips through wire decode into task_request_access."""
    from access_control.ownership import task_request_access
    from assistant_gateway.application.interactive_submission import GatewayInteractiveSubmissionRequest
    from assistant_gateway.application.request_context import GatewayRequestRoute
    from custom_messages.contracts.attachments_v1 import UserTaskAttachment
    from custom_messages.contracts.replied_message_v1 import RepliedMessage, decode_replied_message

    gateway, transport = _gateway(
        tmp_path,
        web_chat=True,
        monkeypatch=monkeypatch,
        token_signer=BrokerGatewayTokenSigner(),
    )
    app = InternalWebsiteInteractiveApp(gateway.config, gateway=gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(app.build_app())) as client:
        thread = await _web_chat_thread(client)
        session_key = thread["session_key"]

    web_session = gateway.state_store.get_session(session_key)
    assert web_session is not None
    tg_session = gateway.application.start_new_session(
        channel_name="telegram",
        user_id="tg_user_1",
        chat_id="tg_chat_1",
        canonical_user_id=web_session.owner_canonical_user_id,
    )
    conversation_id = tg_session.conversation_id
    reply = RepliedMessage(
        text="Invoice  #104 \n details",
        author="other",
        author_name="Some   Member\tName",
        sent_at="2026-12-01T12:00:00.123456+02:00",
    )
    import hashlib

    invoice_bytes = b"test-attachment-bytes"
    attachment = UserTaskAttachment(
        attachment_id="att_reply_1",
        filename="invoice.txt",
        content_type="text/plain; charset=utf-8",
        size_bytes=len(invoice_bytes),
        sha256=hashlib.sha256(invoice_bytes).hexdigest(),
        kind="document",
    )
    resp = await gateway._interactive_submission_service.submit(
        GatewayInteractiveSubmissionRequest(
            text="Please pay this invoice.",
            session_key=tg_session.session_key,
            conversation_id=conversation_id,
            route=GatewayRequestRoute(
                channel_name="telegram",
                user_id="tg_user_1",
                chat_id="tg_chat_1",
                canonical_user_id=web_session.owner_canonical_user_id,
            ),
            attachments=(attachment,),
            replied_message=reply,
        )
    )
    assert resp is not None

    [request_frame] = transport.protocol1_requests
    wire_frame = json.loads(request_frame.raw.decode("utf-8"))
    wire_body = wire_frame["body"]
    wire_work = wire_body.get("work") or {}
    wire_task = Task(
        task_id=str(wire_body["task_id"]),
        task_type=MessageMetaType.REQUEST,
        problem_statement=str(wire_body.get("instructions") or ""),
        replied_message=decode_replied_message(wire_body.get("replied_message")),
        attachments=decode_protocol1_attachments(wire_body.get("attachments")),
    )
    assert wire_task.replied_message is not None
    assert wire_task.attachments

    verifier = AuthorityTokenVerifier(
        broker_trust_store(),
        people=AccessRepository(gateway.config.manager_storage_settings),
    )
    request_token = AuthorityTokenRecord.model_validate(request_frame.authority)
    request_context = resolve_task_identity(
        verifier=verifier,
        team_id=gateway.config.manager.team_id,
        task_context=request_token,
        schedule_run=None,
        schedule_runs=None,
    )
    admitted = task_request_access(
        sender=request_context,
        task=wire_task,
        conversation_id=wire_work.get("conversation_id"),
    )
    assert admitted.allowed is True

    tampered_reply = wire_task.model_copy(
        update={"replied_message": wire_task.replied_message.model_copy(update={"text": "Altered invoice"})}
    )
    refused = task_request_access(
        sender=request_context,
        task=tampered_reply,
        conversation_id=wire_work.get("conversation_id"),
    )
    assert (refused.allowed, refused.reason) == (False, "context_not_for_message")

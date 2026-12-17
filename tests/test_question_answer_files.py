"""Files a person sends with the answer to a question reach the request, through the real gateway.

A team lead's question (a ``TaskQuery``) waits in the person's chat, and the
person answers it with a file. The gateway sends the file with the answer
(``TaskQuery.attachments``) under a context it signs for that answer, bound
to the question and the file (``access_control.ownership.answer_context_id``).
The team lead keeps the file with the answer's text only when that context
vouches for it, adds it to the request's conversation turn and history,
names it by id under the answer in the model's prompt, and it stays usable
after a restart and in a follow-up turn.

The end-to-end tests run the real gateway (Web Chat, the chat bridge, its
SQLite store and upload storage) against a real team lead
(``UniversalAgent`` with its admission and ``TaskQuery`` handlers, SQLite
task and conversation stores, its context engine and the attachment tools);
envelopes pass through the NATS encoding between them. Covers:

- Web Chat and the chat bridge send an answer with files (no longer refused);
- the lead keeps them: on the turn, among the task's files, named by id in
  the prompt, after a restart and in a follow-up turn;
- an answer to a question a plan step or an isolated recovery task asked
  (each a task with its own conversation id and no turn) keeps its files on
  the step and on the request it runs for, and a follow-up request opens
  them; a request working for someone else gets none (logged);
- an answer deferred while the task's turn runs keeps its files only when it
  is handled from the runtime mailbox, once;
- refused: an answer for a task the lead no longer holds, a context that
  does not vouch for these files (a worker's copy of the request's context,
  or the answer's own context with another file), files on a question an
  agent asks, and a delegated task's answers;
- an answer that does not parse as a pause decision keeps its files with its
  text (the question is asked again);
- when the gateway does not send a message as the answer, its reply says the
  files were not sent.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from aiohttp.test_utils import TestClient, TestServer

from access_control.ownership import answer_context_id, request_context_id
from assistant_gateway.channel_bridge import ChannelBridge
from assistant_gateway.gateway import UserGateway
from assistant_gateway.inbound_attachments import (
    InboundAttachmentStoragePolicy,
    store_inbound_attachment_bytes_with_policy,
)
from assistant_gateway.store import GatewayStateStore
from assistant_gateway.translation import ChannelInboundMessage
from custom_agents import task_message_runtime, task_steering_runtime
from custom_agents.context_engine import ContextAssemblyRequest
from custom_agents.conversation_attachments import QUESTION_ANSWER_MESSAGE_TYPE
from custom_agents.task_context_runtime import context_verifier
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.envelope_v1 import CommsMessage, MessageEnvelope
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    ManagerEscalationContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task, TaskQuery
from custom_messages.enums import (
    MessageMetaType,
    RequesterType,
)
from custom_messages.wire.authority_bindings import AuthorityTokenRecord
from custom_tools.user_attachment_tools import inspect_user_attachment
from custom_transport.protocol1.work_blobs import decode_protocol1_attachments
from runtime_settings.instance_config import GatewayInstanceConfig
from tests.broker_access_support import (
    bind_gateway_test_signer,
    forget_task_context_keys,
    signed_task_token,
    use_broker_authority_verifier,
)
from tests.conversation_attachment_support import (
    ANN,
    CONVERSATION,
    TEAM,
    _admit,
    _answer,
    _lead,
)
from tests.protocol1_work_support import (
    CapturedProtocol1Frame,
    attach_gateway_protocol1_work,
)
from tests.task_work_support import use_agent
from tests.test_gateway_parallel_threads import WEB_CHAT_TOKEN, _send, _web_chat_thread
from tests.test_gateway_question_queue import _Chat
from tests.test_gateway_website_app import InternalWebsiteInteractiveApp
from tests.test_turn_files_recording import (
    ATTACHMENTS_LOGGER,
    TASK,
    _files_entries,
    _messages,
    _outside,
    _own,
    _restarted,
    _turn_files,
    _upload,
)
from ua_kernel.instance_layout import InstanceLayout

pytestmark = pytest.mark.integration

LEAD_ID = "lead"
QUESTION = "Which shopping list should I use?"


@pytest.fixture(autouse=True)
def _keys(monkeypatch: pytest.MonkeyPatch):
    # The gateway signs with the test protocol 1 gateway certificate; agents trust it.
    forget_task_context_keys()
    use_broker_authority_verifier()
    yield
    forget_task_context_keys()


@pytest.fixture(autouse=True)
def _no_background_work(monkeypatch: pytest.MonkeyPatch):
    # Each test plays the model turn itself (``_ModelTurns``).
    monkeypatch.setattr(task_message_runtime, "schedule_pending_work", lambda _agent: None)
    monkeypatch.setattr(task_steering_runtime, "schedule_pending_work", lambda _agent: None)


@pytest.fixture
def layout(tmp_path: Path) -> InstanceLayout:
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    return layout


class _ModelTurns:
    """Stands in for the lead's model: records what each turn would send, then does nothing.

    A task turn's assembled prompt goes to ``prompts``; a question an agent
    asked (the lead answers it with a model turn) goes to ``questions``.
    """

    def __init__(self, agent: Any) -> None:
        self.agent = agent
        self.prompts: list[Any] = []
        self.questions: list[TaskQuery] = []

    async def __call__(self, *, msg_content: Any, msg_header: MessageHeader, msg_meta: MessageMeta) -> Any:
        if isinstance(msg_content, TaskQuery):
            self.questions.append(msg_content)
            return msg_content
        use_agent(self.agent, msg_content.task_id)
        self.prompts.append(_prompt(self.agent, msg_content, msg_header, msg_meta))
        return None


def _prompt(agent: Any, task: Task, header: MessageHeader, meta: MessageMeta) -> Any:
    return agent.strands_runtime.context_engine.assemble(
        ContextAssemblyRequest(
            incoming_content=task,
            incoming_header=header,
            incoming_meta=meta,
            identity_meta=meta,
            execution_task_id=task.task_id,
            incoming_message_json=CommsMessage(msg_content=task, msg_meta=meta).model_dump_json(),
        )
    )


def _sections(assembly: Any) -> dict[str, str]:
    return {section.name: section.text for section in assembly.sections}


def _turn_files_of(agent: Any, task_id: str) -> list[str]:
    return [item["attachment_id"] for item in agent.stores.conversation_store.get_turn_by_task_id(task_id)["attachments"]]


# --- End to end: Web Chat to the team lead ---------------------------------------------------------


class _TeamLead:
    """The gateway's manager transport, delivering each protocol 1 frame to a real team lead.

    A new request gets one question back (asked the way the lead records its
    own questions); an answer and any later request are handled and finished.
    """

    connected = True

    def __init__(self, agent: Any) -> None:
        self.agent = agent
        self.gateway: UserGateway | None = None
        self.durable: list[MessageEnvelope] = []
        self.ask_next_request = True
        self.p1: Any = None

    async def on_protocol1_publish(self, captured: CapturedProtocol1Frame) -> None:
        if captured.kind not in ("task.request", "task.answer"):
            return
        body = captured.body
        token = (
            AuthorityTokenRecord.model_validate(captured.authority)
            if captured.authority is not None
            else None
        )
        assert self.gateway is not None
        if captured.kind == "task.request":
            work = body.get("work") or {}
            task_id = str(body["task_id"])
            req_record = self.gateway.state_store.get_request_by_task_id(task_id)
            corr_id = req_record.correlation_id if req_record is not None else None
            content: Any = Task(
                task_id=task_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement=str(body.get("instructions") or ""),
                attachments=decode_protocol1_attachments(body.get("attachments")),
            )
            envelope = MessageEnvelope(
                msg_content=content,
                msg_header=MessageHeader(from_agent_id="gateway", to_routing_path=LEAD_ID, agent_signature=""),
                msg_meta=MessageMeta(
                    msg_correlation_id=corr_id,
                    conversation_id=work.get("conversation_id"),
                    followup_to_task_id=work.get("follows_task_id"),
                    requester_type=RequesterType.USER_REQUESTER,
                    is_response_requested=True,
                    gateway_context=GatewayContext(
                        delivery_ref=work.get("delivery_ref"),
                        delivery_mode=work.get("delivery_mode") or "interactive",
                        task_context=token,
                    ),
                ),
            )
        else:
            question_id = str(body["question_id"])
            task_id = str(body["task_id"])
            pending = self.gateway.state_store.get_pending_query(question_id)
            corr_id = pending.correlation_id if pending is not None else None
            conv_id = pending.conversation_id if pending is not None else None
            content = TaskQuery(
                task_query_id=question_id,
                parent_task_id=task_id,
                query_type=MessageMetaType.RESPONSE,
                message=str(body.get("text") or body.get("decision") or ""),
                attachments=decode_protocol1_attachments(body.get("attachments")),
                selected_choice_ids=list(body.get("selected_choice_ids") or ()),
            )
            envelope = MessageEnvelope(
                msg_content=content,
                msg_header=MessageHeader(from_agent_id="gateway", to_routing_path=LEAD_ID, agent_signature=""),
                msg_meta=MessageMeta(
                    msg_correlation_id=corr_id,
                    conversation_id=conv_id,
                    requester_type=RequesterType.USER_REQUESTER,
                    is_response_requested=True,
                    gateway_context=GatewayContext(
                        delivery_mode="interactive",
                        task_context=token,
                    ),
                ),
            )
        if self.p1 is not None:
            self.agent._protocol1_blob_store = self.p1.blob_store
        self.durable.append(envelope)
        if isinstance(content, Task):
            await task_message_runtime.handle_task_request(
                self.agent, content, envelope.msg_header, envelope.msg_meta
            )
            if self.ask_next_request:
                self.ask_next_request = False
                question = TaskQuery(
                    query_type=MessageMetaType.REQUEST, parent_task_id=content.task_id, message=QUESTION
                )
                self.agent.task_manager.add_task_query(content.task_id, question, agent_name="Lead", agent_id=LEAD_ID)
                await self._reply(envelope, question)
                return
            await self._reply(envelope, Task(task_id=content.task_id, task_type=MessageMetaType.RESPONSE, answer="Done."))
            return
        await task_message_runtime._handle_task_query_message(
            self.agent, content, envelope.msg_header, envelope.msg_meta
        )
        await self._reply(
            envelope, Task(task_id=content.parent_task_id, task_type=MessageMetaType.RESPONSE, answer="Done.")
        )

    async def command(
        self,
        kind: str,
        body: dict[str, Any],
        *,
        person_ref: str,
        request_id: str,
    ) -> dict[str, Any]:
        del person_ref, request_id
        # Questions' tasks are checked with a tasks.probe command; the lead knows them.
        if kind == "tasks.probe":
            return {"outcome": "ok", "known": True, "active": True}
        raise AssertionError(f"Unexpected team service command {kind!r} in _TeamLead")

    async def _reply(self, envelope: MessageEnvelope, content: Any) -> None:
        assert self.gateway is not None
        await self.gateway._manager_client.handle_response(
            MessageEnvelope(
                msg_content=content,
                msg_header=MessageHeader(from_agent_id=LEAD_ID, agent_signature=""),
                msg_meta=envelope.msg_meta.model_copy(
                    update={"requester_type": RequesterType.USER_REQUESTER, "is_response_requested": False}
                ),
            )
        )


def _web_chat_gateway(tmp_path: Path, layout: InstanceLayout, lead: _TeamLead, monkeypatch) -> UserGateway:
    config = GatewayInstanceConfig.create(
        instance_name="answer_files",
        instance_root=str(layout.root),
        team_id=TEAM,
        timezone="UTC",
        manager_agent_id=LEAD_ID,
        response_queue_name="test_team_gateway",
        heartbeat_enabled=False,
        quiet_hours_enabled=False,
    )
    config.network.public_origin = "http://127.0.0.1"
    config.interactive_apps.internal_website.enabled = True
    config.interactive_apps.internal_website.web_chat_enabled = True
    config.interactive_apps.internal_website.web_chat_token_env_var = "WEB_CHAT_AUTH_TOKEN"
    monkeypatch.setenv("WEB_CHAT_AUTH_TOKEN", WEB_CHAT_TOKEN)
    gateway = UserGateway(
        config,
        output_sink=None,
        state_store=GatewayStateStore(str(tmp_path / "gateway.db")),
        team_services=lead,
    )
    bind_gateway_test_signer(gateway)
    lead.gateway = gateway
    lead.p1 = attach_gateway_protocol1_work(gateway, on_publish=lead.on_protocol1_publish)
    return gateway


@pytest.mark.asyncio
async def test_a_web_chat_answer_with_a_file_reaches_the_request_named_by_id_and_stays_usable(
    tmp_path: Path, layout: InstanceLayout, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _lead(tmp_path, layout)
    turns = _ModelTurns(agent)
    object.__setattr__(agent, "process_llm_interaction", turns)
    lead = _TeamLead(agent)
    gateway = _web_chat_gateway(tmp_path, layout, lead, monkeypatch)
    app = InternalWebsiteInteractiveApp(gateway.config, gateway=gateway, bridge=SimpleNamespace())

    async with TestClient(TestServer(app.build_app())) as client:
        thread = await _web_chat_thread(client)
        asked = await _send(client, thread, "Plan dinner for four.", request_id="request")
        assert asked.status == 200
        assert QUESTION in (await asked.json())["messages"][-1]["content"]
        answered = await _send(client, thread, "Use this list.", request_id="answer", with_file=True)
        assert answered.status == 200, await answered.text()
        assert (await answered.json())["messages"][-1]["content"] == "Done."
        transcript = await (await client.get(f"/api/web-chat/sessions/{thread['session_key']}/messages")).json()

    request_envelope, answer_envelope = lead.durable
    task_id = request_envelope.msg_content.task_id
    answer = answer_envelope.msg_content
    [notes] = answer.attachments
    assert (answer.query_type, answer.parent_task_id, answer.message) == (MessageMetaType.RESPONSE, task_id, "Use this list.")
    # The answer's own context vouches for exactly this answer and file, as the lead derives it.
    signed = context_verifier().verify_root_task(
        answer_envelope.msg_meta.gateway_context.task_context, team_id=TEAM, require_issuer="gateway"
    )
    assert signed.root_task_id == task_id
    assert answer_envelope.msg_meta.conversation_id == thread["conversation_id"]
    assert signed.request_id == answer_context_id(answer)
    assert signed.request_id != request_context_id(request_envelope.msg_content)
    # The person's answer shows its file in Web Chat.
    [shown] = [message for message in transcript["messages"] if message["content"] == "Use this list."]
    assert [item["attachment_id"] for item in shown["attachments"]] == [notes.attachment_id]

    # The lead kept the file: on the turn, among the task's files, and on the stored answer.
    assert notes.attachment_id in _turn_files_of(agent, task_id)
    [entry] = _files_entries(agent.task_manager, task_id)
    assert (entry.details["message_id"], entry.details["message_type"]) == (answer.task_query_id, QUESTION_ANSWER_MESSAGE_TYPE)
    assert notes.attachment_id in _own(agent.task_manager, agent.stores.conversation_store, task_id)
    stored = agent.task_manager.get_task_queries(task_id)[-1]
    assert (stored.query_type, stored.attachments) == (MessageMetaType.RESPONSE, [notes])
    # The model's turn names it by id under the answer, and lists it, never by path.
    [assembly] = turns.prompts
    history = _sections(assembly)["task_history"]
    assert "Use this list." in history
    assert f"`{notes.attachment_id}` notes.txt (text/plain, document, 5 bytes)" in history
    assert notes.attachment_id in _sections(assembly)["conversation_attachments"]
    assert str(layout.uploads_dir) not in assembly.prompt

    # After a restart the file is still the task's own.
    manager, store = _restarted(agent, tmp_path)
    assert notes.attachment_id in _own(manager, store, task_id)

    # A follow-up turn in the same chat, in a restarted lead, lists and opens it by id.
    await _answer(agent, task_id, "Here is the plan.")
    follow_up_agent = _lead(tmp_path, layout)
    lead.agent = follow_up_agent
    app = InternalWebsiteInteractiveApp(gateway.config, gateway=gateway, bridge=SimpleNamespace())
    async with TestClient(TestServer(app.build_app())) as client:
        await client.post("/api/web-chat/auth", json={"token": WEB_CHAT_TOKEN})
        follow_up = await _send(client, thread, "What was on that list?", request_id="follow_up")
        assert follow_up.status == 200
    follow_up_id = lead.durable[-1].msg_content.task_id
    info = follow_up_agent.task_manager.get_task_info(follow_up_id)
    use_agent(follow_up_agent, follow_up_id)
    listed = _sections(_prompt(follow_up_agent, info.task, info.header, info.meta))["conversation_attachments"]
    assert f"`{notes.attachment_id}` notes.txt" in listed
    opened = inspect_user_attachment._tool_func(attachment_id=notes.attachment_id)
    assert opened["status"] == "success", opened
    assert str(layout.uploads_dir) not in opened["content"][0]["text"]


# --- The chat bridge ------------------------------------------------------------------------------


def _chat_upload(chat: _Chat, name: str) -> UserTaskAttachment:
    """A file the chat's adapter stored for the person's message."""

    stored = store_inbound_attachment_bytes_with_policy(
        data=b"\x89PNG\r\n\x1a\n" + name.encode(),
        filename=name,
        content_type="image/png",
        policy=InboundAttachmentStoragePolicy(cache_dir=chat.tmp_path / "uploads"),
        session_key=chat.session.session_key,
        conversation_id=chat.session.conversation_id,
        origin="telegram",
    )
    att = stored.attachment
    chat.store.upsert_attachment(
        attachment_id=att.attachment_id,
        session_key=chat.session.session_key,
        conversation_id=chat.session.conversation_id,
        correlation_id=None,
        filename=att.filename,
        content_type=att.content_type,
        kind=att.kind,
        size_bytes=att.size_bytes,
        sha256=att.sha256,
        local_path=str(stored.local_path),
        owner_canonical_user_id=chat.config.user.canonical_user_id,
    )
    return att


async def _person_says_with(self: _Chat, attachment: UserTaskAttachment, *, text: str):
    return await ChannelBridge(self.gateway.application).handle_inbound(
        ChannelInboundMessage(
            channel_name="telegram",
            user_id=self.session.user_id,
            chat_id=self.session.chat_id,
            session_key=self.session.session_key,
            text=text,
            attachments=[attachment],
        )
    )


_Chat.person_says_with = _person_says_with  # type: ignore[attr-defined]


# --- When the gateway does not send a message as the answer ---------------------------------------


# --- The team lead's decision on an answer's files -----------------------------------------------


@pytest_asyncio.fixture
async def asking_lead(tmp_path: Path, layout: InstanceLayout, monkeypatch: pytest.MonkeyPatch):
    """Ann's team lead with one admitted request (TASK) waiting on its question."""

    agent = _lead(tmp_path, layout)
    await _admit(agent, task_id=TASK, text="Plan dinner.", attachments=[])
    agent.task_manager.add_task_query(TASK, _asked(), agent_name="Lead", agent_id=LEAD_ID)
    object.__setattr__(agent, "process_llm_interaction", _ModelTurns(agent))
    return agent


def _asked(**fields: Any) -> TaskQuery:
    return TaskQuery(
        task_query_id="task_query_list",
        query_type=MessageMetaType.REQUEST,
        parent_task_id=TASK,
        message=QUESTION,
        **fields,
    )


def _answer_to(files: list[UserTaskAttachment], *, text: str = "Use this list.", task_id: str = TASK) -> TaskQuery:
    return TaskQuery(
        task_query_id="task_query_list",
        query_type=MessageMetaType.RESPONSE,
        parent_task_id=task_id,
        message=text,
        attachments=files,
    )


def _answer_meta(signed_for: TaskQuery, *, task_id: str = TASK) -> MessageMeta:
    """Message meta as the gateway sends an answer: a context bound to ``signed_for`` and its files."""

    signed = signed_task_token(
        ANN,
        team_id=TEAM,
        roles=("member",),
        root_task_id=task_id,
        request_id=answer_context_id(signed_for),
    )
    return MessageMeta(
        conversation_id=CONVERSATION,
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(
            canonical_user_id=ANN,
            delivery_ref="dr_" + "A" * 43,
            task_context=signed,
        ),
    )


async def _deliver(agent: Any, query: TaskQuery, meta: MessageMeta, **kwargs: Any) -> None:
    await task_message_runtime._handle_task_query_message(
        agent, query, MessageHeader(from_agent_id="gateway"), meta, **kwargs
    )


@pytest.mark.asyncio
async def test_a_deferred_answer_keeps_its_files_once_when_handled_from_the_runtime_mailbox(
    asking_lead, layout: InstanceLayout, monkeypatch: pytest.MonkeyPatch
) -> None:
    coordinator = asking_lead.get_runtime_coordinator()
    # The task's turn holds the runtime lease, so the answer waits in the mailbox.
    monkeypatch.setattr(coordinator, "should_defer_for_active_lease", lambda **_kw: (True, SimpleNamespace(lease_id="lease_1")))
    monkeypatch.setattr(coordinator, "enforced", lambda: True)
    notes = _upload(layout, "list.png")
    answer = _answer_to([notes])

    await _deliver(asking_lead, answer, _answer_meta(answer))

    assert _files_entries(asking_lead.task_manager) == []
    assert notes.attachment_id not in _turn_files(asking_lead)
    [event] = coordinator.runtime.list_deferred_runtime_events(TASK)

    # Handled from the mailbox (header, meta and answer read back from storage), then delivered again.
    await coordinator._process_mailbox_event(event)
    await coordinator._process_mailbox_event(event)

    assert _turn_files(asking_lead).count(notes.attachment_id) == 1
    assert _own(asking_lead.task_manager, asking_lead.stores.conversation_store).count(notes.attachment_id) == 1
    assert asking_lead.task_manager.get_task_queries(TASK)[-1].attachments == [notes]


@pytest.mark.asyncio
async def test_a_store_error_leaves_the_answer_unrecorded_and_the_resend_records_it_with_its_file(
    asking_lead, layout: InstanceLayout
) -> None:
    # Ported from #137 (test_answer_attachments_runtime): the answer's files are
    # recorded before its text, so a failed save records no answer and resumes no
    # turn; the delivery comes again and is recorded once.
    notes = _upload(layout, "list.png")
    answer = _answer_to([notes])
    store = asking_lead.stores.conversation_store
    failures = iter([OSError("database is locked")])

    def merge_once_failing(**kwargs):
        error = next(failures, None)
        if error is not None:
            raise error
        return store.merge_turn_attachments(**kwargs)

    asking_lead.stores.conversation_store = SimpleNamespace(merge_turn_attachments=merge_once_failing)
    with pytest.raises(OSError):
        await _deliver(asking_lead, answer, _answer_meta(answer))

    answers = lambda: [  # noqa: E731
        query for query in asking_lead.task_manager.get_task_queries(TASK) if query.query_type == MessageMetaType.RESPONSE
    ]
    assert answers() == []
    assert asking_lead.process_llm_interaction.prompts == []

    asking_lead.stores.conversation_store = store
    await _deliver(asking_lead, answer, _answer_meta(answer))

    assert [query.attachments for query in answers()] == [[notes]]
    assert _turn_files(asking_lead).count(notes.attachment_id) == 1
    assert _own(asking_lead.task_manager, store).count(notes.attachment_id) == 1


@pytest.mark.asyncio
async def test_records_outside_the_upload_folders_are_not_kept_with_an_answer(
    asking_lead, layout: InstanceLayout, caplog: pytest.LogCaptureFixture
) -> None:
    notes = _upload(layout, "list.png")
    answer = _answer_to([notes, _outside(layout)])

    with caplog.at_level(logging.WARNING, logger=ATTACHMENTS_LOGGER):
        await _deliver(asking_lead, answer, _answer_meta(answer))

    assert asking_lead.task_manager.get_task_queries(TASK)[-1].attachments == [notes]
    assert _own(asking_lead.task_manager, asking_lead.stores.conversation_store) == [notes.attachment_id]
    assert _messages(caplog, "attachment_missing_blob_ref")


@pytest.mark.asyncio
async def test_an_answer_whose_files_the_gateway_did_not_vouch_for_keeps_none(
    asking_lead, layout: InstanceLayout, caplog: pytest.LogCaptureFixture
) -> None:
    notes = _upload(layout, "list.png")
    bobs = _upload(layout, "bob.png", session_key="web:bob", conversation_id="conv_bob")
    genuine = _answer_to([notes])
    # The answer's own context, sent again with another person's upload.
    swapped = _answer_to([bobs])
    # A worker's copy of the request's context (delegation copies it into every subtask).
    request_meta = asking_lead.task_manager.get_task_info(TASK).meta

    with caplog.at_level(logging.WARNING, logger=ATTACHMENTS_LOGGER):
        await _deliver(asking_lead, swapped, _answer_meta(genuine))
        await _deliver(asking_lead, swapped, request_meta)

    answers = [query for query in asking_lead.task_manager.get_task_queries(TASK) if query.query_type == MessageMetaType.RESPONSE]
    assert [answer.attachments for answer in answers] == [[], []]
    assert [answer.message for answer in answers] == ["Use this list.", "Use this list."]
    assert _files_entries(asking_lead.task_manager) == []
    assert bobs.attachment_id not in _turn_files(asking_lead)
    refused = _messages(caplog, "sent_file_refused")
    assert len(refused) == 2 and all("reason=context_not_for_message" in line for line in refused)


@pytest.mark.parametrize(
    "case",
    [
        # Delegated work that is not an escalation, with no request held here.
        "not_an_escalation",
        # An escalation held by an agent that is not the team lead: only the lead takes escalations.
        "not_the_team_lead",
    ],
)
@pytest.mark.asyncio
async def test_a_delegated_task_keeps_no_files_from_an_answer(
    case: str, tmp_path: Path, layout: InstanceLayout, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    worker = _lead(tmp_path, layout)
    escalation = None
    if case == "not_the_team_lead":
        worker.is_team_lead = False
        escalation = ManagerEscalationContext(escalation_type="needs_user_input")
    worker.task_manager.add_task(
        Task(task_id="task_child", parent_task_id="task_parent", task_type=MessageMetaType.REQUEST, problem_statement="Parse it."),
        MessageHeader(from_agent_id=LEAD_ID),
        MessageMeta(conversation_id=CONVERSATION, manager_escalation=escalation),
        owner_person_id=ANN,
    )
    object.__setattr__(worker, "process_llm_interaction", _ModelTurns(worker))
    notes = _upload(layout, "list.png")
    answer = _answer_to([notes], task_id="task_child")

    with caplog.at_level(logging.WARNING, logger=ATTACHMENTS_LOGGER):
        await _deliver(worker, answer, _answer_meta(answer, task_id="task_child"))

    assert worker.task_manager.get_task_queries("task_child")[-1].attachments == []
    assert _files_entries(worker.task_manager, "task_child") == []
    [refused] = _messages(caplog, "sent_file_refused")
    assert "reason=delegated_task" in refused
    # The gateway did vouch for the file, so the warning says why it was not kept instead.
    assert "is delegated work that keeps no files from this message" in refused
    assert "gateway" not in refused


# --- Questions a plan step or a recovery task asks -------------------------------------------------


def _step_of_a_plan(agent: Any) -> Any:
    """The first step task of a two-step plan for TASK, as the lead runs it (its own conversation id, no turn)."""

    manager = agent.task_manager
    assert manager.plan_coordinator.activate_plan_execution(
        TASK,
        steps=[{"title": "Ask", "objective": "Ask which list."}, {"title": "Cook", "objective": "Cook."}],
        final_review=False,
    )
    [step] = [info for info in manager.task_state.tasks.values() if manager.plan_coordinator.is_plan_step_task(info.task.task_id)]
    return step


def _recovery_of(agent: Any) -> Any:
    """An isolated recovery task for TASK's plan, as the lead starts one (its own conversation id, no turn)."""

    _step_of_a_plan(agent)
    root = agent.task_manager.get_task_info(TASK)
    meta = root.meta.model_copy(update={"conversation_id": "recov_conv_1", "msg_correlation_id": "recovery_corr_1"})
    return agent.task_manager.plan_coordinator.start_isolated_recovery_task(
        TASK,
        failure_type="tool_failure",
        failure_summary="The shop's page did not load.",
        recovery_brief="Find another way to get the list.",
        header=root.header.model_copy(deep=True),
        meta=meta,
        notify_user=False,
    )


async def _answer_the_question_of(agent: Any, asking: Any, files: list[UserTaskAttachment]) -> None:
    """``asking``'s turn asks the person, who answers with ``files``; delivered as the gateway sends it.

    The runtime names the asking task as the question's parent, and the
    gateway signs the answer for that task and the conversation id of the
    question's message (the task's own).
    """

    task_id = asking.task.task_id
    question = _asked().model_copy(update={"parent_task_id": task_id})
    agent.task_manager.add_task_query(task_id, question, agent_name="Lead", agent_id=LEAD_ID)
    answer = _answer_to(files, task_id=task_id)
    signed = signed_task_token(
        ANN,
        team_id=TEAM,
        roles=("member",),
        root_task_id=task_id,
        request_id=answer_context_id(answer),
    )
    meta = MessageMeta(
        conversation_id=asking.meta.conversation_id,
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(canonical_user_id=ANN, task_context=signed),
    )
    await _deliver(agent, answer, meta)


def _point_root_at(manager: Any, step: Any, root_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
    resolve = manager.runtime_operations_coordinator.resolve_root_task_id
    monkeypatch.setattr(
        manager.runtime_operations_coordinator, "resolve_root_task_id", lambda task_id: root_id if task_id == step.task.task_id else resolve(task_id)
    )


def _root_working_for_bob(manager: Any, step: Any, monkeypatch: pytest.MonkeyPatch) -> str:
    """Bob's request, named as the step's root by a patched lookup: a step always works for its request's person."""

    assert manager.add_task(
        Task(task_id="task_bob", task_type=MessageMetaType.REQUEST, problem_statement="Bob's request."),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(conversation_id="conv_bob"),
        owner_person_id="usr_bob",
    )
    _point_root_at(manager, step, "task_bob", monkeypatch)
    return "task_bob"


def _root_delegated(manager: Any, step: Any, monkeypatch: pytest.MonkeyPatch) -> str:
    """A task delegated to this agent, named as the step's root by a patched lookup: plan links end at a request."""

    assert manager.add_task(
        Task(task_id="task_child", parent_task_id="task_parent", task_type=MessageMetaType.REQUEST, problem_statement="Parse it."),
        MessageHeader(from_agent_id="other_lead"),
        MessageMeta(conversation_id=CONVERSATION),
        owner_person_id=ANN,
    )
    _point_root_at(manager, step, "task_child", monkeypatch)
    return "task_child"


def _root_no_longer_held(manager: Any, step: Any, monkeypatch: pytest.MonkeyPatch) -> str:
    """The request itself, gone from the task manager while the step and its plan link remain."""

    del manager.task_state.tasks[TASK]
    assert manager.runtime_operations_coordinator.resolve_root_task_id(step.task.task_id) == TASK
    return TASK


def _entries_end_for(manager: Any, ended_task_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """``ended_task_id`` ends while files are recorded: its history entries are not written (None)."""

    append = manager.append_history_entry
    monkeypatch.setattr(
        manager,
        "append_history_entry",
        lambda task_id, *args, **kwargs: None if task_id == ended_task_id else append(task_id, *args, **kwargs),
    )

"""Files sent with a request, a guidance or an answer are kept for the task and its conversation.

Uses the real admission path, the real protocol 1 steering handler
(``apply_person_task_steer`` + ``verify_and_keep_protocol1_steer_attachments``),
real SQLite task and conversation stores and the gateway's own upload storage,
for a team lead working for Ann (signed task context). Covers:

- the request's own files are kept on its conversation turn at admission,
  and the task keeps the same records (the turn is marked as not knowing
  them all when any was dropped);
- guidance and answer files are verified against ``UA1_BLOBS``, added to the
  turn and recorded in the task's history before the delivery is acknowledged,
  named by id in the text the model reads, and stay the task's own files after
  the guidance is read and after a restart;
- records without a valid ``UA1_BLOBS`` ref are never saved;
- a store error leaves the message unacknowledged, and the resend records
  each file once;
- admission keeps only files the gateway sent with that request for this task;
- the lead sends guidance on to delegated workers without files, saying how
  many came with it;
- an answer refused as stale keeps none of its files, and a guidance or an
  answer refused after its files were kept is logged with those files, also
  when an earlier delivery kept them and the resend is refused (mid-turn
  steering turned off, no live session after a restart), while a late resend of
  a message the task did take is not reported as lost;
- a guidance restored from before the update names only files the task can
  open and says how many others came with it;
- the views that show the task's history to models (the history window, an
  isolated recovery's context and the turn summary prompt) name kept files
  without where their bytes are, while the stored records keep it.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio

from assistant_gateway.inbound_attachments import (
    InboundAttachmentStoragePolicy,
    store_inbound_attachment_bytes_with_policy,
)
from custom_agents import task_message_runtime, task_steering_runtime
from custom_agents.conversation_attachments import (
    TASK_FILES_EVENT,
    TaskAttachments,
    UploadFolder,
    admit_request_files,
    task_files_details,
)
from custom_agents.conversation_store import ConversationStore
from custom_agents.conversation_summary import ConversationSummaryConfig, LLMTurnSummaryGenerator, TurnSummaryRequest
from custom_agents.protocol1_control_work import verify_and_keep_protocol1_steer_attachments
from custom_agents.requester_waits import INTERRUPT_REQUEST_EVENT, INTERRUPT_WAITS_ON_REQUESTER_KEY
from custom_agents.task_manager import TaskManager
from custom_agents.task_steering_runtime import (
    ANSWER_TAKEN_LIVE,
    ANSWER_TAKEN_RECOVERY,
    _build_interrupt_response_blocks,
    _warn_files_kept_for_refused_message,
    apply_person_task_steer,
    consume_pending_proactive_guidance_message,
)
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskHistoryEntry, TaskSteering
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    RequesterType,
    TaskHistoryImportance,
    TaskHistoryType,
    TaskSteeringType,
)
from custom_tools.providers.diagnostics import get_recovery_context
from custom_tools.providers.heartbeat import get_task_history_window
from custom_transport.protocol1.blob_errors import BlobNotFound
from custom_transport.protocol1.durable_receiver import DeliveryRefused
from custom_transport.protocol1.work_blobs import encode_protocol1_attachment
from runtime_settings.instance_layout import InstanceLayout
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_task_token,
    use_broker_authority_verifier,
)
from tests.task_work_support import use_agent
from tests.test_conversation_attachments_regression import ANN, CONVERSATION, SESSION, TEAM, _admit, _lead
from tests.test_conversation_summary import _RecordingSummaryModel

pytestmark = pytest.mark.integration

TASK = "task_recipe"
OUTSIDE = "att_outside"
ATTACHMENTS_LOGGER = "custom_agents.conversation_attachments"
RUNTIME_LOGGER = "custom_agents.conversation_runtime"


class _MemoryBlobStore:
    """In-memory ``UA1_BLOBS`` store for protocol 1 attachment verification in tests."""

    def __init__(self) -> None:
        self.payloads: dict[str, bytes] = {}

    def register(self, attachment: UserTaskAttachment, data: bytes) -> None:
        ref = attachment.blob_ref()
        if ref is not None:
            self.payloads[str(ref["sha256"])] = data

    async def get(self, ref: dict[str, Any], *, max_bytes: int | None = None) -> bytes:
        del max_bytes
        sha = str(ref["sha256"])
        if sha not in self.payloads:
            raise BlobNotFound(f"Blob {sha} not found")
        return self.payloads[sha]


_TEST_BLOBS = _MemoryBlobStore()


@pytest.fixture(autouse=True)
def _verify_keys(monkeypatch: pytest.MonkeyPatch):
    forget_task_context_keys()
    use_broker_authority_verifier()
    _TEST_BLOBS.payloads.clear()
    yield
    forget_task_context_keys()


@pytest.fixture(autouse=True)
def _no_background_work(monkeypatch: pytest.MonkeyPatch):
    # Each test plays the turn itself; admission and accepted answers would
    # otherwise start the queue drain that runs a model turn.
    monkeypatch.setattr(task_message_runtime, "schedule_pending_work", lambda _agent: None)
    monkeypatch.setattr(task_steering_runtime, "schedule_pending_work", lambda _agent: None)


@pytest.fixture
def layout(tmp_path: Path) -> InstanceLayout:
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    return layout


def _upload(
    layout: InstanceLayout, name: str, *, session_key: str = SESSION, conversation_id: str = CONVERSATION
) -> UserTaskAttachment:
    """A file the gateway stored for a session (Ann's unless named), with its record and blob bytes."""

    data = b"\x89PNG\r\n\x1a\n" + name.encode()
    att = store_inbound_attachment_bytes_with_policy(
        data=data,
        filename=name,
        content_type="image/png",
        policy=InboundAttachmentStoragePolicy(cache_dir=layout.uploads_dir),
        session_key=session_key,
        conversation_id=conversation_id,
        origin="web_chat",
    ).attachment
    _TEST_BLOBS.register(att, data)
    return att


def _outside(layout: InstanceLayout) -> UserTaskAttachment:
    """A record lacking a valid UA1_BLOBS reference, as a faulty or legacy sender could send."""

    del layout
    return UserTaskAttachment(
        attachment_id=OUTSIDE,
        filename="tasks.db",
        content_type="application/octet-stream",
        kind="document",
        size_bytes=1,
        sha256="0" * 64,
        storage_refs=[],
    )


@pytest_asyncio.fixture
async def lead(tmp_path: Path, layout: InstanceLayout):
    """Ann's team lead with one admitted request (TASK) in CONVERSATION."""

    agent = _lead(tmp_path, layout)
    await _admit(agent, task_id=TASK, text="Read this recipe.", attachments=[_upload(layout, "page one.png")])
    return agent


def _wire_attachments(attachments: list[UserTaskAttachment]) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    for att in attachments:
        blob = att.blob_ref()
        if blob is not None:
            encoded.append(encode_protocol1_attachment(att, blob))
        else:
            encoded.append({"attachment_id": att.attachment_id, "kind": att.kind})
    return encoded


def _mark_waiting_for_requester(agent: Any, task_id: str = TASK) -> None:
    """Record a requester-wait marker so ``apply_person_task_steer`` routes to ``_take_interrupt_response``."""

    agent.task_manager.append_history_entry(
        task_id,
        "Waiting for requester confirmation.",
        entry_type=TaskHistoryType.QUERY_EVENT,
        importance=TaskHistoryImportance.HIGH,
        details={
            "event": INTERRUPT_REQUEST_EVENT,
            INTERRUPT_WAITS_ON_REQUESTER_KEY: True,
            "steering_id": "ask_1",
        },
    )
    agent.task_manager.update_main_task_state(task_id, ProgressState.WAITING, datetime.now(timezone.utc).isoformat())


def _steering(kind: TaskSteeringType, attachments: list[UserTaskAttachment], key: str, text: str) -> TaskSteering:
    return TaskSteering(
        steering_id=key,
        steering_type=kind,
        target_task_id=TASK,
        conversation_id=CONVERSATION,
        guidance_text=text,
        idempotency_key=key,
        attachments=attachments,
    )


async def _send(agent, steering: TaskSteering, *, blob_store: Any = None) -> str:
    """Deliver ``steering`` through the real protocol 1 ``apply_person_task_steer`` handler."""

    task_id = steering.target_task_id or TASK
    task_info = agent.task_manager.get_task_info(task_id)
    assert task_info is not None
    decoded = SimpleNamespace(
        steer_id=steering.idempotency_key or steering.steering_id,
        guidance_text=steering.guidance_text,
        attachments=_wire_attachments(list(steering.attachments)),
        replied_message=steering.replied_message,
    )
    keep_files = functools.partial(
        verify_and_keep_protocol1_steer_attachments,
        blob_store=blob_store if blob_store is not None else (getattr(agent, "_blob_store", None) or _TEST_BLOBS),
    )
    return await apply_person_task_steer(agent, task_info=task_info, decoded=decoded, keep_files=keep_files)


def _turn_files(agent) -> list[str]:
    return [item["attachment_id"] for item in agent._conversation_store.get_turn_by_task_id(TASK)["attachments"]]


def _files_entries(task_manager: TaskManager, task_id: str = TASK) -> list[Any]:
    history = task_manager.get_task_info(task_id).task.execution_history
    return [entry for entry in history if entry.details.get("event") == TASK_FILES_EVENT]


def _own(task_manager: TaskManager, store: Any, task_id: str = TASK) -> list[str]:
    scope = TaskAttachments.load(task_manager.get_task_info(task_id), store)
    return [attachment.attachment_id for attachment in scope.own]


def _restarted(agent, tmp_path: Path) -> tuple[TaskManager, ConversationStore]:
    """The task and conversation stores as a restarted lead opens them."""

    manager = TaskManager(db_path=agent.task_manager._db_path)
    manager.set_owner_identity("lead", "Lead", TEAM, "TeamArchitect")
    assert manager.restore_runtime_state() is not None
    store = ConversationStore(agent.task_manager._db_path, artifacts_dir=tmp_path / "conversation_artifacts")
    return manager, store


def _messages(caplog: pytest.LogCaptureFixture, event: str) -> list[str]:
    return [record.getMessage() for record in caplog.records if f"event={event}" in record.getMessage()]


# --- The request's own files -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_admission_keeps_the_requests_files_but_not_records_outside_the_upload_folders(
    tmp_path: Path, layout: InstanceLayout, caplog: pytest.LogCaptureFixture
) -> None:
    agent = _lead(tmp_path, layout)
    page = _upload(layout, "page one.png")

    with caplog.at_level(logging.WARNING, logger=ATTACHMENTS_LOGGER):
        await _admit(agent, task_id=TASK, text="Read this recipe.", attachments=[page, _outside(layout)])

    assert _turn_files(agent) == [page.attachment_id]
    assert agent.task_manager.get_task_info(TASK).task.attachments == [page]  # the task keeps what its turn keeps
    assert agent._conversation_store.get_turn_by_task_id(TASK)["attachments_recorded"] is False
    listed = agent._conversation_store.list_turn_attachments(CONVERSATION)
    assert [entry.attachment for entry in listed] == [page]
    assert _messages(caplog, "attachment_missing_blob_ref")[0].endswith(
        f"attachment_id={OUTSIDE} task_id={TASK} conversation_id={CONVERSATION}"
    )


# --- Guidance ----------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_guidance_files_are_kept_before_it_is_acknowledged_and_survive_reading_and_restart(
    lead, layout: InstanceLayout, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    page_two = _upload(layout, "page two.png")
    steering = _steering(TaskSteeringType.PROACTIVE_GUIDANCE, [page_two], "guide_1", "Here is page two.")

    with caplog.at_level(logging.INFO):
        outcome = await _send(lead, steering)

    assert outcome == "guidance_applied"
    first_page = lead.task_manager.get_task_info(TASK).task.attachments[0].attachment_id
    assert _turn_files(lead) == [first_page, page_two.attachment_id]
    [entry] = _files_entries(lead.task_manager)
    assert entry.details["message_id"] == steering.steering_id
    assert [item["attachment_id"] for item in entry.details["task_files"]] == [page_two.attachment_id]
    assert _own(lead.task_manager, lead._conversation_store) == [first_page, page_two.attachment_id]
    assert [att.attachment_id for att in lead._pending_proactive_task_steering[TASK][0].attachments] == [
        page_two.attachment_id
    ]
    assert _messages(caplog, "conversation_turn_attachments_merged")

    # An unbacked attachment without a valid UA1_BLOBS ref is refused cleanly before keeping anything.
    with caplog.at_level(logging.WARNING):
        with pytest.raises(DeliveryRefused):
            await _send(lead, _steering(TaskSteeringType.PROACTIVE_GUIDANCE, [_outside(layout)], "guide_bad", "Bad."))
    assert _messages(caplog, "task_steer_blob_refused")
    assert OUTSIDE not in _own(lead.task_manager, lead._conversation_store)

    # The model reads the guidance with its files named by id, never by path.
    text = await consume_pending_proactive_guidance_message(lead, TASK)
    assert "Here is page two." in text
    assert f"`{page_two.attachment_id}` page two.png (image/png, image," in text
    assert OUTSIDE not in text and str(layout.root) not in text

    manager, store = _restarted(lead, tmp_path)
    assert _own(manager, store) == [first_page, page_two.attachment_id]
    assert [entry.attachment.attachment_id for entry in store.list_turn_attachments(CONVERSATION)] == [
        page_two.attachment_id,
        first_page,
    ]


@pytest.mark.asyncio
async def test_a_store_error_leaves_the_guidance_unacknowledged_and_the_resend_records_each_file_once(
    lead, layout: InstanceLayout
) -> None:
    page_two = _upload(layout, "page two.png")
    steering = _steering(TaskSteeringType.PROACTIVE_GUIDANCE, [page_two], "guide_retry", "Here is page two.")
    store = lead._conversation_store
    failures = iter([OSError("database is locked")])

    def merge_once_failing(**kwargs):
        error = next(failures, None)
        if error is not None:
            raise error
        return store.merge_turn_attachments(**kwargs)

    lead._conversation_store = SimpleNamespace(merge_turn_attachments=merge_once_failing)
    with pytest.raises(OSError):
        await _send(lead, steering)

    assert "guide_retry" not in lead._processed_task_steering_ids
    # The task's files entry is written first and decides; the merge failed after it.
    assert len(_files_entries(lead.task_manager)) == 1
    assert TASK not in lead._pending_proactive_task_steering

    # JetStream redelivers the same task.steer.
    first_ok = await _send(lead, steering)
    second_dup = await _send(lead, steering)

    assert (first_ok, second_dup) == ("guidance_applied", "duplicate_guidance")
    # The resend writes its entry again; the task's files and its turn have the file once.
    assert len(_files_entries(lead.task_manager)) == 2
    lead._conversation_store = store
    assert _own(lead.task_manager, store).count(page_two.attachment_id) == 1
    assert _turn_files(lead).count(page_two.attachment_id) == 1


def _seed_worker_custody_and_steer_bridge(lead: Any, db_path: str, *, task_id: str, worker_id: str) -> list[dict[str, Any]]:
    """Seed ``team_services_task_custody`` for ``worker_id`` and record outbound protocol 1 ``task.steer`` (Step 7b A2/A4)."""
    from datetime import datetime, timedelta, timezone

    from storage.config import SqliteStorageSettings, StorageSettings
    from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository

    now = datetime.now(timezone.utc)
    repo = TeamCustodyRepository(StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=db_path)))
    if repo.get(TEAM, task_id) is None:
        repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id=task_id,
                root_task_id=TASK,
                parent_task_id=TASK,
                request_id=f"req_{task_id}",
                task_number=1,
                origin="delegation",
                requester_id="lead",
                requester_target="agent",
                target_kind="pool",
                target_id="RecipeParser",
                dispatch_message_id=f"msg_{task_id}",
                authority_token=None,
                person_ref=None,
                schedule_id=None,
                objective_id=None,
                copy_expires_at=now + timedelta(hours=1),
                now=now,
                sender_roles=frozenset({"lead_host"}),
                sender_agent_id="lead",
                sender_session_role="lead",
            )
        )
    repo.process_claim(
        team_id=TEAM,
        task_id=task_id,
        claimant_agent_id=worker_id,
        claimant_runtime_id=f"rt_{worker_id}",
        claimant_agent_type="RecipeParser",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"RecipeParser"}),
        claimant_session_role="worker",
        claimant_session_id=f"sess_{worker_id}",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now,
    )
    sent_steers: list[dict[str, Any]] = []

    async def _send_task_steer(**kwargs: Any) -> SimpleNamespace:
        sent_steers.append(dict(kwargs))
        return SimpleNamespace(published=True, entry_id=f"steer_{len(sent_steers)}")

    lead._protocol1_work_bridge = SimpleNamespace(send_task_steer=_send_task_steer)
    return sent_steers


@pytest.mark.asyncio
async def test_the_lead_sends_guidance_on_to_its_workers_without_files(lead, layout: InstanceLayout, tmp_path: Path) -> None:
    # The lead delegated a subtask and worker_1 admitted it, so team-wide task custody
    # names worker_1 as its holder (the real stores; release/0.10 finds the holder there).
    lead.task_manager.add_subtask(
        TASK,
        Task(task_id="task_child", parent_task_id=TASK, task_type=MessageMetaType.REQUEST, problem_statement="Parse."),
        MessageHeader(from_agent_id="lead", to_routing_path=f"{TEAM}_RecipeParser"),
        MessageMeta(msg_correlation_id="corr_child", to_named_agent_type="RecipeParser"),
    )
    db_path = str(tmp_path / "tasks.db")
    worker = TaskManager(db_path=db_path)
    worker.set_owner_identity("worker_1", "worker_1", TEAM, "RecipeParser")
    assert worker.add_task(
        Task(task_id="task_child", parent_task_id=TASK, task_type=MessageMetaType.REQUEST),
        MessageHeader(from_agent_id="lead"),
        MessageMeta(),
        owner_person_id=None,
    )
    forwarded = _seed_worker_custody_and_steer_bridge(lead, db_path, task_id="task_child", worker_id="worker_1")
    page_two = _upload(layout, "page two.png")

    await _send(lead, _steering(TaskSteeringType.PROACTIVE_GUIDANCE, [page_two], "guide_on", "Use page two too."))
    await _send(lead, _steering(TaskSteeringType.PROACTIVE_GUIDANCE, [], "guide_plain", "And keep it short."))

    # Each copy goes durably via protocol 1 task.steer to the holder; status replies go to the gateway.
    assert [sent["holder_agent_id"] for sent in forwarded] == ["worker_1", "worker_1"]
    with_file, without = forwarded
    assert with_file["action_type"] == "guidance"
    # The worker learns a file came with it and who has it (review GEN-5), but gets none.
    assert with_file["guidance_text"] == "Use page two too.\n\n1 file(s) came with this guidance; the team lead has them."
    assert list(with_file["attachments"]) == []
    assert without["guidance_text"] == "And keep it short."
    # The lead itself keeps the file; it can name it in a new delegation.
    assert page_two.attachment_id in _own(lead.task_manager, lead._conversation_store)


@pytest.mark.asyncio
@pytest.mark.parametrize("restarted", [False, True], ids=["in_memory", "after_restart"])
async def test_guidance_sent_again_counts_only_the_files_the_lead_kept(
    lead, layout: InstanceLayout, tmp_path: Path, restarted: bool
) -> None:
    """F12 (CONC-3): the gateway's resend carries every file the person sent, refused ones too.

    The copy the lead passes on again names only the files it kept, as the first copy does. With
    ``restarted`` the lead forgot the keys it saw, so the task's history finds the repeat.
    """

    lead.task_manager.add_subtask(
        TASK,
        Task(task_id="task_child", parent_task_id=TASK, task_type=MessageMetaType.REQUEST, problem_statement="Parse."),
        MessageHeader(from_agent_id="lead", to_routing_path=f"{TEAM}_RecipeParser"),
        MessageMeta(msg_correlation_id="corr_child", to_named_agent_type="RecipeParser"),
    )
    db_path = str(tmp_path / "tasks.db")
    worker = TaskManager(db_path=db_path)
    worker.set_owner_identity("worker_1", "worker_1", TEAM, "RecipeParser")
    assert worker.add_task(
        Task(task_id="task_child", parent_task_id=TASK, task_type=MessageMetaType.REQUEST),
        MessageHeader(from_agent_id="lead"),
        MessageMeta(),
        owner_person_id=None,
    )
    copies = _seed_worker_custody_and_steer_bridge(lead, db_path, task_id="task_child", worker_id="worker_1")
    page_two = _upload(layout, "page two.png")
    guidance = _steering(TaskSteeringType.PROACTIVE_GUIDANCE, [page_two], "guide_twice", "Use it.")

    await _send(lead, guidance)
    if restarted:
        lead._processed_task_steering_ids.clear()
    await _send(lead, guidance)

    assert [copy["guidance_text"] for copy in copies] == [
        "Use it.\n\n1 file(s) came with this guidance; the team lead has them."
    ] * 2
    assert [list(copy["attachments"]) for copy in copies] == [[], []]


# --- Answers -----------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_answer_files_without_a_conversation_record_stay_the_tasks_own_after_restart(
    lead, layout: InstanceLayout, tmp_path: Path
) -> None:
    # No conversation store: the task's history is the only place the answer's files are kept.
    lead._conversation_store = None
    _mark_waiting_for_requester(lead)
    photo = _upload(layout, "pan.png")
    answer = _steering(TaskSteeringType.INTERRUPT_RESPONSE, [photo], "answer_1", "This pan.")

    outcome = await _send(lead, answer)

    assert outcome == ANSWER_TAKEN_RECOVERY
    [entry] = _files_entries(lead.task_manager)
    assert entry.details["message_type"] == "task.steer"
    # The restart path's resume note names the file by id.
    directive = lead.task_manager.read_runtime_resume_directive(TASK)
    assert "This pan." in directive and f"`{photo.attachment_id}` pan.png" in directive
    assert OUTSIDE not in directive and str(layout.root) not in directive

    manager, _store = _restarted(lead, tmp_path)
    own = _own(manager, None)
    assert photo.attachment_id in own and OUTSIDE not in own


@pytest.mark.asyncio
async def test_a_live_answer_names_its_files_and_adds_them_to_the_turn(lead, layout: InstanceLayout) -> None:
    session = SimpleNamespace(interrupts=[SimpleNamespace(interrupt_id="interrupt_1", reason={"kind": "question"})])
    lead._interrupted_turn_sessions[TASK] = session
    photo = _upload(layout, "pan.png")
    answer = _steering(TaskSteeringType.INTERRUPT_RESPONSE, [photo], "answer_live", "This pan.")

    outcome = await _send(lead, answer)

    assert outcome == ANSWER_TAKEN_LIVE
    assert photo.attachment_id in _turn_files(lead)
    assert len(_files_entries(lead.task_manager)) == 1
    [block] = _build_interrupt_response_blocks(session, lead._pending_interrupt_responses[TASK])
    response = block["interruptResponse"]["response"]
    assert response.startswith("This pan.")
    assert f"`{photo.attachment_id}` pan.png" in response and "attachment_id" in response


# --- Only files the gateway sent for the task are kept ------------------------------------------

BOB = "usr_bob"
OTHER_CONVERSATION = "conv_other"


def _copied_task_context(agent) -> MessageMeta:
    """What every worker of TASK holds: delegation deep-copies the task's admitted gateway context
    into each subtask's meta (``delegation_runtime._create_subtask_request``). Its signature is valid
    for Ann and it names TASK and CONVERSATION."""

    admitted = agent.task_manager.get_task_info(TASK).meta.gateway_context
    assert admitted.task_context.bound_to.id == TASK
    return MessageMeta(
        conversation_id=CONVERSATION, is_response_requested=True, gateway_context=admitted.model_copy(deep=True)
    )


def _foreign_files(layout: InstanceLayout) -> list[UserTaskAttachment]:
    """(i) Bob's upload in Bob's session folder; (ii) Ann's upload from another conversation of the same session."""

    return [
        _upload(layout, "bobs scan.png", session_key="web:bob-session", conversation_id="conv_bob"),
        _upload(layout, "anns other.png", conversation_id=OTHER_CONVERSATION),
    ]


async def _model_text(agent, kind: TaskSteeringType) -> str:
    if kind == TaskSteeringType.PROACTIVE_GUIDANCE:
        return await consume_pending_proactive_guidance_message(agent, TASK)
    return agent.task_manager.read_runtime_resume_directive(TASK)


@pytest.mark.parametrize("kind", [TaskSteeringType.PROACTIVE_GUIDANCE, TaskSteeringType.INTERRUPT_RESPONSE])
@pytest.mark.asyncio
async def test_files_the_gateway_sent_for_the_task_are_kept(lead, layout: InstanceLayout, kind) -> None:
    if kind == TaskSteeringType.INTERRUPT_RESPONSE:
        _mark_waiting_for_requester(lead)
    page = _upload(layout, "page two.png")

    await _send(lead, _steering(kind, [page], f"gateway_{kind.value}", "Here it is."))

    assert page.attachment_id in _turn_files(lead)
    assert page.attachment_id in _own(lead.task_manager, lead._conversation_store)
    assert f"`{page.attachment_id}` page two.png" in await _model_text(lead, kind)


@pytest.mark.asyncio
async def test_a_request_keeps_only_files_the_gateway_sent_for_it(
    lead, layout: InstanceLayout, caplog: pytest.LogCaptureFixture
) -> None:
    """A faulty agent process starts a new request for Ann with a worker's copy of TASK's context."""

    bobs = _foreign_files(layout)[0]
    forged = Task(
        task_id="task_forged",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Describe this.",
        attachments=[bobs],
        # A files entry naming Bob's scan, shaped as if this runtime had written it.
        execution_history=[
            TaskHistoryEntry(
                summary="Files sent with a guidance accepted: bobs scan.png",
                details=task_files_details([bobs], message_id="s", message_type="proactive_guidance"),
            )
        ],
    )
    meta = _copied_task_context(lead).model_copy(
        update={"msg_correlation_id": "corr_forged", "requester_type": RequesterType.USER_REQUESTER}
    )

    with caplog.at_level(logging.WARNING):
        await task_message_runtime._handle_task_request(
            lead, forged, MessageHeader(from_agent_id="worker", response_routing_key="worker_route"), meta
        )

    assert lead.task_manager.get_task_info("task_forged") is None
    assert lead._conversation_store.get_turn_by_task_id("task_forged") is None
    listed = lead._conversation_store.list_turn_attachments(CONVERSATION)
    assert bobs.attachment_id not in [entry.attachment.attachment_id for entry in listed]
    assert "event=task_request_context_rejected" in caplog.text
    assert "task_id=task_forged" in caplog.text
    assert "reason=another_task" in caplog.text
    assert _messages(caplog, "incoming_task_files_entries_dropped")


def test_a_copy_of_the_request_with_other_files_keeps_none(
    lead, layout: InstanceLayout, caplog: pytest.LogCaptureFixture
) -> None:
    """A copy of TASK's own request under its own context, with Bob's upload instead of its files.

    Admission drops a copy while TASK is held or finished; a lead taking over a task whose holder is
    gone admits one, so the files check must hold for it too."""

    bobs = _foreign_files(layout)[0]
    admitted = lead.task_manager.get_task_info(TASK)
    copy = admitted.task.model_copy(update={"attachments": [bobs]})

    def upload_folder() -> UploadFolder:
        return UploadFolder.for_agent(lead)

    with caplog.at_level(logging.WARNING, logger=ATTACHMENTS_LOGGER):
        kept = admit_request_files(copy, _copied_task_context(lead), team_id=TEAM, person_id=ANN, upload_folder=upload_folder)
        unchanged = admit_request_files(
            admitted.task, _copied_task_context(lead), team_id=TEAM, person_id=ANN, upload_folder=upload_folder
        )

    assert (kept.task.attachments, kept.not_kept) == ([], 1)
    assert (unchanged.task.attachments, unchanged.not_kept) == (admitted.task.attachments, 0)
    [refused] = _messages(caplog, "sent_file_refused")
    assert f"reason=context_not_for_message attachment_id={bobs.attachment_id} task_id={TASK}" in refused


@pytest.mark.asyncio
async def test_a_request_with_another_tasks_token_is_refused_at_admission(
    tmp_path: Path, layout: InstanceLayout, caplog: pytest.LogCaptureFixture
) -> None:
    """A new top-level request carrying an authority token bound to another task is refused at admission."""

    agent = _lead(tmp_path, layout)
    photo = _upload(layout, "photo.png")
    task = Task(task_id=TASK, task_type=MessageMetaType.REQUEST, problem_statement="What is in it?", attachments=[photo])
    signed = signed_task_token(ANN, team_id=TEAM, roles=("member",), root_task_id="task_unrelated")
    meta = MessageMeta(
        conversation_id=CONVERSATION,
        msg_correlation_id="corr_queued",
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(canonical_user_id=ANN, session_key=SESSION, task_context=signed),
    )

    with caplog.at_level(logging.WARNING):
        await task_message_runtime._handle_task_request(
            agent, task, MessageHeader(from_agent_id="gateway", response_routing_key="gateway_route"), meta
        )

    assert agent.task_manager.get_task_info(TASK) is None
    assert agent._conversation_store.get_turn_by_task_id(TASK) is None
    assert "event=task_request_context_rejected" in caplog.text
    assert f"task_id={TASK}" in caplog.text
    assert "reason=another_task" in caplog.text


# --- Refused guidance and answers ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_answer_refused_as_stale_keeps_none_of_its_files(
    lead, layout: InstanceLayout, monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(task_steering_runtime, "mid_turn_steering_config", lambda _agent: {"allow_restart_fallback": False})
    _mark_waiting_for_requester(lead)
    before_turn, before_own = _turn_files(lead), _own(lead.task_manager, lead._conversation_store)
    photo = _upload(layout, "pan.png")

    with caplog.at_level(logging.WARNING):
        with pytest.raises(DeliveryRefused) as exc_info:
            await _send(lead, _steering(TaskSteeringType.INTERRUPT_RESPONSE, [photo], "answer_late", "This pan."))

    assert exc_info.value.reason == "task_closed"
    assert _turn_files(lead) == before_turn
    assert _files_entries(lead.task_manager) == []
    assert _own(lead.task_manager, lead._conversation_store) == before_own
    assert _messages(caplog, "sent_files_kept_message_refused") == []  # nothing was kept


def _after_the_turn_merge(monkeypatch: pytest.MonkeyPatch, then) -> None:
    """Run ``then`` once a message's files are merged into the turn, as the lead's other work could
    while the handler waits for the merge."""

    merge = task_steering_runtime.record_turn_attachments

    def merge_then(*args, **kwargs):
        added = merge(*args, **kwargs)
        then()
        return added

    monkeypatch.setattr(task_steering_runtime, "record_turn_attachments", merge_then)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", [TaskSteeringType.PROACTIVE_GUIDANCE, TaskSteeringType.INTERRUPT_RESPONSE])
async def test_a_message_refused_after_its_files_were_kept_is_logged_with_them(
    lead, layout: InstanceLayout, monkeypatch, caplog: pytest.LogCaptureFixture, kind
) -> None:
    # The window: the task's files entry and the turn are written, then the request's turn
    # finishes before the guidance is recorded, or the live session waiting for the answer ends
    # while the restart fallback is off.
    if kind == TaskSteeringType.PROACTIVE_GUIDANCE:
        _after_the_turn_merge(monkeypatch, lambda: lead.task_manager.task_state.tasks.pop(TASK))
    else:
        monkeypatch.setattr(
            task_steering_runtime, "mid_turn_steering_config", lambda _agent: {"allow_restart_fallback": False}
        )
        lead._interrupted_turn_sessions[TASK] = SimpleNamespace(
            interrupts=[SimpleNamespace(interrupt_id="interrupt_1", reason={"kind": "question"})]
        )
        _after_the_turn_merge(monkeypatch, lambda: lead._interrupted_turn_sessions.pop(TASK))
    photo = _upload(layout, "pan.png")
    steering = _steering(kind, [photo], "late", "This pan.")

    with caplog.at_level(logging.WARNING):
        with pytest.raises(DeliveryRefused) as exc_info:
            await _send(lead, steering)

    assert exc_info.value.reason == "task_closed"
    assert photo.attachment_id in _turn_files(lead)
    [warning] = _messages(caplog, "sent_files_kept_message_refused")
    assert warning.endswith(
        f"task_id={TASK} steering_id={steering.steering_id} steering_type={kind.value} attachment_ids={photo.attachment_id}"
    )


async def _first_delivery_stops_after_keeping_files(monkeypatch: pytest.MonkeyPatch, lead, steering: TaskSteering) -> None:
    """The first delivery records the message's files and then stops before the message itself is recorded
    (a store error, or the process stopping), so JetStream redelivers it later."""

    merge = task_steering_runtime.record_turn_attachments

    def merge_then_stop(*args: Any, **kwargs: Any) -> Any:
        merge(*args, **kwargs)
        raise OSError("the process stopped after recording the files")

    monkeypatch.setattr(task_steering_runtime, "record_turn_attachments", merge_then_stop)
    with pytest.raises(OSError):
        await _send(lead, steering)
    monkeypatch.setattr(task_steering_runtime, "record_turn_attachments", merge)
    # A restart: the live session and the handler's memory of seen messages are gone.
    lead._interrupted_turn_sessions.pop(TASK, None)
    lead._processed_task_steering_ids.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize("refused_because", ["steering_turned_off", "no_live_session"])
async def test_a_resend_refused_after_an_earlier_delivery_kept_its_files_is_logged_with_them(
    lead, layout: InstanceLayout, monkeypatch, caplog: pytest.LogCaptureFixture, refused_because: str
) -> None:
    """FAIL-1: the resend of a message whose files an earlier delivery kept is refused; the files stay,
    and the refusal says so with the message and file ids."""

    photo = _upload(layout, "pan.png")
    if refused_because == "no_live_session":
        monkeypatch.setattr(task_steering_runtime, "mid_turn_steering_config", lambda _agent: {"allow_restart_fallback": False})
        _mark_waiting_for_requester(lead)
        lead._interrupted_turn_sessions[TASK] = SimpleNamespace(
            interrupts=[SimpleNamespace(interrupt_id="interrupt_1", reason={"kind": "question"})]
        )
        steering = _steering(TaskSteeringType.INTERRUPT_RESPONSE, [photo], "answer_resent", "This pan.")
    else:
        steering = _steering(TaskSteeringType.PROACTIVE_GUIDANCE, [photo], "guide_resent", "Use this pan.")
    await _first_delivery_stops_after_keeping_files(monkeypatch, lead, steering)
    assert photo.attachment_id in _turn_files(lead)
    if refused_because == "steering_turned_off":
        monkeypatch.setattr(task_steering_runtime, "mid_turn_steering_enabled", lambda _agent: False)

    with caplog.at_level(logging.WARNING):
        with pytest.raises(DeliveryRefused) as exc_info:
            await _send(lead, steering)

    assert exc_info.value.reason == "task_closed"
    assert photo.attachment_id in _turn_files(lead)
    [warning] = _messages(caplog, "sent_files_kept_message_refused")
    assert warning.endswith(
        f"task_id={TASK} steering_id={steering.steering_id} steering_type={steering.steering_type.value} "
        f"attachment_ids={photo.attachment_id}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("taken", ["guidance_then_steering_off", "answer_then_refused_resend"])
async def test_a_late_resend_of_a_message_the_task_took_is_not_reported_as_lost(
    lead, layout: InstanceLayout, monkeypatch, caplog: pytest.LogCaptureFixture, taken: str
) -> None:
    """A resend of an already-taken guidance or answer is deduplicated (and even if refused on a
    closed task, ``_warn_files_kept_for_refused_message`` logs info instead of reporting files lost)."""

    photo = _upload(layout, "pan.png")
    if taken.startswith("answer"):
        _mark_waiting_for_requester(lead)
        steering = _steering(TaskSteeringType.INTERRUPT_RESPONSE, [photo], "answer_taken", "This pan.")
    else:
        steering = _steering(TaskSteeringType.PROACTIVE_GUIDANCE, [photo], "guide_taken", "Use this pan.")
    outcome = await _send(lead, steering)
    assert outcome in {"guidance_applied", ANSWER_TAKEN_RECOVERY}
    lead._processed_task_steering_ids.clear()  # a restart
    if taken.endswith("steering_off"):
        monkeypatch.setattr(task_steering_runtime, "mid_turn_steering_enabled", lambda _agent: False)

    with caplog.at_level(logging.INFO):
        dup_outcome = await _send(lead, steering)
        _warn_files_kept_for_refused_message(lead, lead.task_manager.get_task_info(TASK), steering)

    assert dup_outcome in {"duplicate_guidance", "duplicate_answer"}
    assert _messages(caplog, "sent_files_kept_message_refused") == []
    [noted] = _messages(caplog, "sent_files_taken_message_resend_refused")
    assert f"task_id={TASK} steering_id={steering.steering_id} attachment_ids={photo.attachment_id}" in noted


def _saved_before_the_update(lead, steering: TaskSteering) -> None:
    """Guidance the lead accepted before the update: the whole message saved in its history, files included,
    and no files entry, as the runtime before the update wrote it."""

    lead.task_manager.append_history_entry(
        TASK,
        f"Mid-turn proactive steering accepted: {steering.guidance_text}",
        importance=TaskHistoryImportance.HIGH,
        details={
            "event": task_steering_runtime.GUIDANCE_ACCEPTED_EVENT,
            "steering_id": steering.steering_id,
            "conversation_id": steering.conversation_id,
            "dedupe_key": steering.idempotency_key or steering.steering_id,
            "steering": steering.model_dump(mode="json"),
        },
    )


@pytest.mark.asyncio
async def test_guidance_restored_from_before_the_update_names_only_files_the_task_can_open(
    lead, layout: InstanceLayout
) -> None:
    """GEN-3: a restored guidance names no id the tools refuse, and says how many of its files cannot be opened."""

    old_photo, new_page = _upload(layout, "receipt.png"), _upload(layout, "page two.png")
    _saved_before_the_update(
        lead, _steering(TaskSteeringType.PROACTIVE_GUIDANCE, [old_photo], "guide_old", "Use this receipt instead.")
    )
    await _send(lead, _steering(TaskSteeringType.PROACTIVE_GUIDANCE, [new_page], "guide_new", "Here is page two."))
    # A restart: only the history is left.
    lead._pending_proactive_task_steering.clear()

    text = await consume_pending_proactive_guidance_message(lead, TASK)

    assert "<<<BEGIN STEERING GUIDANCE>>>" in text
    assert "> Use this receipt instead." in text and "> Here is page two." in text
    assert old_photo.attachment_id not in text
    assert "1 file(s) sent with this guidance were saved before files were recorded, so they cannot be opened" in text
    assert f"`{new_page.attachment_id}` page two.png" in text
    assert old_photo.attachment_id not in _own(lead.task_manager, lead._conversation_store)

# --- What models see of the task's history -----------------------------------------------------------


@pytest.mark.asyncio
async def test_history_views_name_kept_files_without_where_their_bytes_are(
    lead, layout: InstanceLayout
) -> None:
    # The history keeps full records (the files entries, and the guidance copy
    # held for a restart), with where the bytes are; models read history through
    # get_task_history_window, get_recovery_context and the turn summary prompt.
    files = [_upload(layout, "page two.png"), _upload(layout, "pan.png")]
    r1 = await _send(lead, _steering(TaskSteeringType.PROACTIVE_GUIDANCE, files[:1], "guide_views", "Here is page two."))
    _mark_waiting_for_requester(lead)
    r2 = await _send(lead, _steering(TaskSteeringType.INTERRUPT_RESPONSE, files[1:], "answer_views", "This pan."))
    assert (r1, r2) == ("guidance_applied", ANSWER_TAKEN_RECOVERY)
    history = lead.task_manager.get_task_info(TASK).task.execution_history
    stored = json.dumps([entry.details for entry in history])
    assert all(str(file.blob_ref()["sha256"]) in stored for file in files)

    use_agent(lead, TASK)
    # Strands runs these synchronous tools off the event loop that owns the task manager.
    window = await asyncio.to_thread(get_task_history_window._tool_func, task_id=TASK, limit=100)
    await lead.task_manager.operations_runtime.run(lead.task_manager.set_task_plan, TASK, "Read both pages.")
    recovery = await lead.task_manager.operations_runtime.run(
        lead.task_manager.start_isolated_recovery_task,
        TASK,
        failure_type="delegated_specialist_timeout",
        failure_summary="A step timed out.",
        recovery_brief="Decide how to finish reading the recipe.",
        recovery_task_id="task_recipe_recovery",
        header=MessageHeader(from_agent_id="lead"),
        meta=MessageMeta(conversation_id=CONVERSATION),
    )
    assert recovery is not None
    use_agent(lead, recovery.task.task_id)
    # "all" covers both history sections: recent_history and failure_window.
    recovery_text = await asyncio.to_thread(get_recovery_context._tool_func, detail_level="all", max_entries=30)
    model = _RecordingSummaryModel()
    generator = LLMTurnSummaryGenerator(
        config=ConversationSummaryConfig(), logger=logging.getLogger("test"), summarization_model=model
    )
    await asyncio.to_thread(generator.summarize_turn, TurnSummaryRequest(task=lead.task_manager.get_task_info(TASK).task))
    [summary_call] = model.calls

    views = {"history window": window, "recovery": recovery_text, "summary prompt": json.dumps(summary_call)}
    showing_paths = [view for view, text in views.items() if str(layout.uploads_dir) in text or "storage_refs" in text]
    assert showing_paths == []
    for view, text in views.items():
        for file in files:
            assert file.sha256 not in text, view
            # The recovery view keeps no runtime ids (its own rule), so it names files by their other fields.
            assert (file.filename if view == "recovery" else file.attachment_id) in text, view
        assert "image/png" in text, view
    # The views filter copies: the stored records still keep their UA1_BLOBS references.
    after = json.dumps([entry.details for entry in lead.task_manager.get_task_info(TASK).task.execution_history])
    assert all(str(file.blob_ref()["sha256"]) in after for file in files)

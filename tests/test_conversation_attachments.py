"""Which uploaded files a task may name, and where their bytes are read from.

Covers ``custom_agents.conversation_attachments`` with a real SQLite
conversation store: a task's own files (its request, plus files recorded with
accepted guidance and answers), the files of earlier turns of its own
conversation for a top-level task that works for the conversation's person,
nothing from the conversation for a delegated task, bounded lists without
storage paths, the note on turns saved before files were recorded, and
reading bytes only from this host's upload folder.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import pytest

from custom_agents.answer_files_helpers import TASK_FILES_KEY
from custom_agents.conversation_attachments import (
    REQUEST_FILES_NOT_KEPT_EVENT,
    REQUEST_FILES_NOT_KEPT_KEY,
    UPLOAD_CORRUPTED,
    UPLOAD_NO_LOCAL_COPY,
    UPLOAD_UNREADABLE,
    AttachmentSelectionError,
    LocatedUpload,
    TaskAttachments,
    has_valid_blob_ref,
    keep_upload_files,
    locate_upload,
    points_into_upload_folder,
    task_files_details,
)
from ua_kernel.ports.conversation import UnavailableUpload
from custom_agents.conversation_store import ConversationStore
from custom_agents.task_manager import TaskManager, TaskResultUpdate
from custom_agents.task_records import TaskInfo
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskHistoryEntry
from custom_messages.enums import MessageMetaType, TaskHistoryImportance
from custom_transport.protocol1.blobs import BlobCorrupted, BlobDeleted, BlobTooLarge
from ua_kernel.instance_layout import InstanceLayout
from storage.sqlite_connection import connect_sqlite
from storage.turn_attachments import TURN_ATTACHMENT_SUMMARY_FIELDS

ANN, BOB = "usr_ann", "usr_bob"
CONVERSATION, OTHER_CONVERSATION = "conv_files", "conv_other"
CURRENT = "task_current"
MODULE_LOGGER = "custom_agents.conversation_attachments"


@pytest.fixture
def layout(tmp_path: Path) -> InstanceLayout:
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    layout.uploads_dir.mkdir(parents=True)
    return layout


@pytest.fixture
def store(tmp_path: Path) -> ConversationStore:
    return ConversationStore(str(tmp_path / "conversations.db"), artifacts_dir=tmp_path / "conversation_artifacts")


def _upload(folder: Path, attachment_id: str, *, name: str = "", data: bytes = b"file bytes") -> UserTaskAttachment:
    """A file backed by a canonical protocol 1 ``UA1_BLOBS`` reference."""

    del folder
    return _record(attachment_id, Path("blob"), name=name, data=data)


def _record(
    attachment_id: str,
    path: Path | None,
    *,
    name: str = "",
    data: bytes = b"file bytes",
) -> UserTaskAttachment:
    att = UserTaskAttachment(
        attachment_id=attachment_id,
        filename=name or f"{attachment_id}.png",
        content_type="image/png",
        kind="image",
        size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        storage_refs=[],
    )
    if path is None:
        return att
    return att.to_blob_attachment()


def _thread(store: ConversationStore, *, conversation_id: str = CONVERSATION, owner: str | None = ANN) -> None:
    store.ensure_thread(
        conversation_id=conversation_id,
        team_id="team",
        owner_agent_id="lead",
        owner_agent_name="Lead",
        requester_name=None,
        requester_id=None,
        root_task_id=f"root_{conversation_id}",
        owner_canonical_user_id=owner,
    )


def _turn(
    store: ConversationStore,
    task_id: str,
    attachments: list[UserTaskAttachment],
    *,
    conversation_id: str = CONVERSATION,
    owner: str | None = ANN,
) -> None:
    store.append_turn(
        conversation_id=conversation_id,
        task_id=task_id,
        followup_to_task_id=None,
        owner_agent_id="lead",
        requester_name=None,
        requester_id=None,
        correlation_id=None,
        problem_text=f"request {task_id}",
        owner_canonical_user_id=owner,
        attachments=attachments,
    )


def saved_before_upgrade(store: ConversationStore, *task_ids: str) -> None:
    """Make the turns of ``task_ids`` look saved before turns kept their files.

    Such rows got the columns when the store was opened after the upgrade: no
    file list, and the request-files marker at its default 0.
    """

    with connect_sqlite(store._db_path) as conn:
        for task_id in task_ids:
            conn.execute(
                "UPDATE conversation_task_links SET attachments_json = NULL, attachments_recorded = 0 WHERE task_id = ?",
                (task_id,),
            )
        conn.commit()


def _task_info(
    *,
    attachments: list[UserTaskAttachment] = (),  # type: ignore[assignment]
    history: list[dict[str, Any]] = (),  # type: ignore[assignment]
    conversation_id: str | None = CONVERSATION,
    person: str | None = ANN,
    parent_task_id: str | None = None,
) -> TaskInfo:
    task = Task(
        task_id=CURRENT,
        task_type=MessageMetaType.REQUEST,
        problem_statement="current request",
        parent_task_id=parent_task_id,
        attachments=list(attachments),
    )
    info = TaskInfo(task, MessageHeader(from_agent_id="gateway"), MessageMeta(conversation_id=conversation_id), owner_person_id=person)
    for details in history:
        info.task.execution_history.append(TaskHistoryEntry(summary="accepted", details=details))
    return info


def _files(*attachments: UserTaskAttachment) -> dict[str, Any]:
    """History details of one accepted guidance's files, as the steering runtime writes them."""

    return task_files_details(list(attachments), message_id="steer_1", message_type="proactive_guidance")


def _ids(records: list[Any]) -> list[str]:
    return [getattr(record, "attachment", record).attachment_id for record in records]


def test_a_top_level_task_uses_its_own_files_and_its_conversations(layout, store) -> None:
    _thread(store)
    photo, notes = _upload(layout.uploads_dir, "att_photo"), _upload(layout.uploads_dir, "att_notes")
    _turn(store, "task_first", [photo])
    _turn(store, "task_second", [notes])
    request_file = _upload(layout.uploads_dir, "att_request")
    guidance_file, answer_file = _upload(layout.uploads_dir, "att_guidance"), _upload(layout.uploads_dir, "att_answer")
    info = _task_info(
        attachments=[request_file],
        history=[{"event": "guidance"}, _files(guidance_file), _files(answer_file, request_file)],
    )

    scope = TaskAttachments.load(info, store)

    # Own files in arrival order, one per id; the conversation is in scope.
    assert _ids(list(scope.own)) == ["att_request", "att_guidance", "att_answer"]
    assert scope.conversation_id == CONVERSATION
    found, unknown = scope.find([" att_photo ", "att_guidance", "att_missing", "att_photo", ""])
    assert (_ids(found), unknown) == (["att_photo", "att_guidance"], ["att_missing"])
    assert found[0] == photo  # the full record, for trusted code to open
    files, more = scope.conversation_files()
    assert [(entry.attachment.attachment_id, entry.turn_index, entry.task_id) for entry in files] == [
        ("att_notes", 2, "task_second"),
        ("att_photo", 1, "task_first"),
    ]
    assert more is False
    # Choices: own files newest first, then the conversation's, described without storage.
    choices = scope.choices()
    assert [choice["attachment_id"] for choice in choices] == [
        "att_answer", "att_guidance", "att_request", "att_notes", "att_photo",
    ]
    assert choices[0]["turn_index"] is None and choices[0]["task_id"] == CURRENT
    assert set(choices[-1]) == {*TURN_ATTACHMENT_SUMMARY_FIELDS, "turn_index", "task_id"}
    assert str(layout.root) not in repr(choices)


def test_a_delegated_task_uses_only_the_files_it_was_given(layout, store) -> None:
    _thread(store)
    _turn(store, "task_first", [_upload(layout.uploads_dir, "att_photo")])
    given = _upload(layout.uploads_dir, "att_given")
    info = _task_info(attachments=[given], parent_task_id="task_parent")

    scope = TaskAttachments.load(info, store)

    assert scope.conversation_id is None
    assert scope.find(["att_photo", "att_given"]) == ([given], ["att_photo"])
    assert scope.conversation_files() == ([], False)
    assert [choice["attachment_id"] for choice in scope.choices()] == ["att_given"]


@pytest.mark.parametrize(
    ("person", "owner", "allowed"),
    [
        (ANN, ANN, True),
        (None, None, True),  # work for no person, in an ownerless conversation
        (ANN, BOB, False),  # signed for Ann, in Bob's conversation
        (None, ANN, False),  # unsigned work in Ann's conversation
        (ANN, None, False),  # Ann's work in a conversation that belongs to nobody
    ],
)
def test_only_work_for_the_conversations_person_sees_its_files(
    layout, store, caplog, person: str | None, owner: str | None, allowed: bool
) -> None:
    _thread(store, owner=owner)
    _turn(store, "task_first", [_upload(layout.uploads_dir, "att_photo")], owner=owner)

    with caplog.at_level(logging.WARNING, logger=MODULE_LOGGER):
        scope = TaskAttachments.load(_task_info(person=person), store)

    assert (scope.conversation_id == CONVERSATION) is allowed
    assert (scope.find(["att_photo"])[1] == []) is allowed
    mismatch = [record for record in caplog.records if "event=conversation_files_owner_mismatch" in record.getMessage()]
    assert bool(mismatch) is not allowed
    if mismatch:
        assert f"task_id={CURRENT}" in mismatch[0].getMessage()


def test_a_task_never_reaches_another_conversations_files(layout, store) -> None:
    _thread(store)
    _thread(store, conversation_id=OTHER_CONVERSATION)
    _turn(store, "task_first", [_upload(layout.uploads_dir, "att_mine")])
    _turn(store, "task_elsewhere", [_upload(layout.uploads_dir, "att_elsewhere")], conversation_id=OTHER_CONVERSATION)

    scope = TaskAttachments.load(_task_info(), store)

    assert scope.find(["att_mine", "att_elsewhere"])[1] == ["att_elsewhere"]
    assert _ids(scope.conversation_files()[0]) == ["att_mine"]
    with pytest.raises(AttachmentSelectionError) as refused:
        scope.require(["att_elsewhere"])
    assert "att_elsewhere" in str(refused.value) and "att_mine" in str(refused.value)


class _CountingStore:
    """The conversation store, recording the limits the scope asks for."""

    def __init__(self, store: ConversationStore) -> None:
        self._store = store
        self.limits: list[int | None] = []

    def get_thread(self, conversation_id: str) -> Any:
        return self._store.get_thread(conversation_id)

    def list_turn_attachments(self, conversation_id: str, **kwargs: Any) -> Any:
        self.limits.append(kwargs.get("limit"))
        return self._store.list_turn_attachments(conversation_id, **kwargs)


def _not_kept(count: Any) -> dict[str, Any]:
    """History details of a request's count of files not kept, as admission writes them."""

    return {"event": REQUEST_FILES_NOT_KEPT_EVENT, REQUEST_FILES_NOT_KEPT_KEY: count}


def test_a_workers_returned_files_entry_does_not_become_its_leads_file(tmp_path: Path, layout, store) -> None:
    """A worker's answer carries its history; the lead keeps copies of its important entries."""

    manager = TaskManager(db_path=str(tmp_path / "lead.db"))
    manager.set_owner_identity("lead_1", "lead", "team", "TeamArchitect")
    manager.add_task(
        Task(task_id="run_1", task_type=MessageMetaType.REQUEST, problem_statement="Ann's request."),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(conversation_id=CONVERSATION),
        owner_person_id=ANN,
    )
    manager.add_subtask(
        "run_1",
        Task(task_id="child", parent_task_id="run_1", task_type=MessageMetaType.REQUEST),
        MessageHeader(),
        MessageMeta(),
    )
    # Another person's upload, in a session folder of the same upload folder.
    bobs = _upload(layout.uploads_dir / "bob_session", "att_bobs_scan", name="passport.png")
    returned = [TaskHistoryEntry(summary="accepted guidance", importance=TaskHistoryImportance.HIGH, details=_files(bobs))]
    manager.update_task_result("child", TaskResultUpdate(execution_history=returned))

    manager.bubble_subtask_result("run_1", "child")

    lead = manager.get_task_info("run_1")
    copies = [entry for entry in lead.task.execution_history if entry.details.get(TASK_FILES_KEY)]
    assert len(copies) == 1  # the copy is in the lead's history ...
    scope = TaskAttachments.load(lead, store)
    assert scope.own == ()  # ... but is not one of its files
    assert scope.find(["att_bobs_scan"]) == ([], ["att_bobs_scan"])


# --- Reading bytes exclusively from UA1_BLOBS with SHA-256 verification ------------------------


class _InMemoryBlobStore:
    def __init__(self, payloads: dict[str, bytes] | None = None) -> None:
        self.payloads: dict[str, bytes] = dict(payloads or {})

    async def get(self, ref: dict[str, Any], *, max_bytes: int | None = None) -> bytes:
        del max_bytes
        sha = str(ref["sha256"])
        if sha not in self.payloads:
            raise BlobDeleted(f"Blob {sha} was deleted.")
        return self.payloads[sha]


def test_only_files_with_valid_blob_refs_are_kept(layout, caplog) -> None:
    valid = _upload(layout.uploads_dir, "att_valid", data=b"photo bytes")
    no_blob = _record("att_no_blob", None)
    valid_ref = valid.blob_ref()
    assert valid_ref is not None
    mismatched_sha = valid.model_copy(update={"attachment_id": "att_bad_sha", "sha256": "0" * 64})
    mismatched_size = valid.model_copy(update={"attachment_id": "att_bad_size", "size_bytes": 999})

    with caplog.at_level(logging.WARNING, logger=MODULE_LOGGER):
        kept = keep_upload_files(
            [valid, no_blob, mismatched_sha, mismatched_size],
            task_id=CURRENT,
            conversation_id=CONVERSATION,
        )

    assert _ids(kept) == ["att_valid"]
    assert has_valid_blob_ref(valid) and points_into_upload_folder(valid)
    assert not has_valid_blob_ref(no_blob)
    assert not has_valid_blob_ref(mismatched_sha)
    assert not has_valid_blob_ref(mismatched_size)
    refused = [record.getMessage() for record in caplog.records if "event=attachment_missing_blob_ref" in record.getMessage()]
    assert len(refused) == 3
    assert any(
        f"attachment_id=att_no_blob task_id={CURRENT} conversation_id={CONVERSATION}" in message
        for message in refused
    )


def test_a_blob_upload_is_located_and_verified_by_sha256(layout) -> None:
    photo = _upload(layout.uploads_dir, "att_photo", data=b"photo bytes")
    blob_ref = photo.blob_ref()
    assert blob_ref is not None
    blobs = _InMemoryBlobStore({str(blob_ref["sha256"]): b"photo bytes"})

    located = locate_upload(photo, task_id=CURRENT, conversation_id=CONVERSATION, blob_store=blobs)

    assert isinstance(located, LocatedUpload)
    assert located.path == Path("att_photo.png")
    assert located.size_bytes == len(b"photo bytes")
    assert located.read_bytes(max_bytes=100) == b"photo bytes"
    with located.reader() as reader:
        assert reader.read() == b"photo bytes"


def test_a_blob_upload_with_tampered_bytes_is_refused_by_sha256_check(layout) -> None:
    photo = _upload(layout.uploads_dir, "att_photo", data=b"photo bytes")
    blob_ref = photo.blob_ref()
    assert blob_ref is not None
    blobs = _InMemoryBlobStore({str(blob_ref["sha256"]): b"TAMPERED!!!"})
    located = locate_upload(photo, task_id=CURRENT, conversation_id=CONVERSATION, blob_store=blobs)
    assert isinstance(located, LocatedUpload)

    with pytest.raises(BlobCorrupted, match="SHA-256"):
        located.read_bytes(max_bytes=100)
    with pytest.raises(BlobCorrupted, match="SHA-256"):
        with located.reader():
            pass


def test_a_located_blob_upload_over_the_limit_is_refused(layout) -> None:
    photo = _upload(layout.uploads_dir, "att_photo", data=b"photo bytes")
    blob_ref = photo.blob_ref()
    assert blob_ref is not None
    blobs = _InMemoryBlobStore({str(blob_ref["sha256"]): b"photo bytes"})
    located = locate_upload(photo, task_id=CURRENT, conversation_id=None, blob_store=blobs)
    assert isinstance(located, LocatedUpload)

    with pytest.raises(BlobTooLarge):
        located.read_bytes(max_bytes=4)


def test_a_deleted_blob_raises_blob_deleted(layout) -> None:
    photo = _upload(layout.uploads_dir, "att_photo")
    blobs = _InMemoryBlobStore()
    located = locate_upload(photo, task_id=CURRENT, conversation_id=CONVERSATION, blob_store=blobs)
    assert isinstance(located, LocatedUpload)

    with pytest.raises(BlobDeleted):
        located.read_bytes(max_bytes=100)


def test_locate_upload_without_blob_store_reports_unreadable(layout, caplog) -> None:
    photo = _upload(layout.uploads_dir, "att_photo")

    with caplog.at_level(logging.WARNING, logger=MODULE_LOGGER):
        result = locate_upload(photo, task_id=CURRENT, conversation_id=CONVERSATION, blob_store=None)

    assert isinstance(result, UnavailableUpload) and result.reason == UPLOAD_UNREADABLE
    assert f"event=attachment_blob_store_unavailable attachment_id=att_photo task_id={CURRENT}" in caplog.text


def test_a_record_without_a_blob_ref_is_reported(layout) -> None:
    no_blob = _record("att_no_blob", None)

    result = locate_upload(no_blob, task_id=CURRENT, conversation_id=None, blob_store=_InMemoryBlobStore())

    assert isinstance(result, UnavailableUpload) and result.reason == UPLOAD_NO_LOCAL_COPY


def test_a_record_with_inconsistent_blob_digest_metadata_is_refused(layout, caplog) -> None:
    photo = _upload(layout.uploads_dir, "att_forged", data=b"photo bytes")
    forged = photo.model_copy(update={"sha256": "0" * 64})

    with caplog.at_level(logging.WARNING, logger=MODULE_LOGGER):
        result = locate_upload(forged, task_id=CURRENT, conversation_id=CONVERSATION, blob_store=_InMemoryBlobStore())

    assert isinstance(result, UnavailableUpload) and result.reason == UPLOAD_CORRUPTED
    assert (
        f"event=attachment_blob_digest_refused attachment_id=att_forged task_id={CURRENT} "
        f"conversation_id={CONVERSATION}"
    ) in caplog.text

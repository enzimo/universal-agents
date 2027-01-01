"""Who may see or change a person's private records (access_control.ownership)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from access_control.ownership import (
    CONTEXT_NAMES_NO_TASK,
    PRIVATE_CREATE,
    PRIVATE_DELETE,
    PRIVATE_READ,
    PRIVATE_UPDATE,
    REQUEST_RUNTIME_ONLY_FIELDS,
    RESOURCE_CONVERSATION,
    RESOURCE_FILE_PATH,
    RESOURCE_SCHEDULE,
    RESOURCE_TEAM_MEMORY,
    WORKSPACE_FILE_READ,
    answer_context_id,
    named_task_access,
    objective_access,
    private_access,
    request_context_id,
    scheduler_request_access,
    sent_files_access,
    task_request_access,
)
from custom_messages.contracts.access_v2 import MESSAGE_CONTEXT_ID_PREFIX, TaskContextV1
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.delegated_work_v1 import TaskFailureCategory, TaskFailureV1
from custom_messages.contracts.replied_message_v1 import (
    RepliedMessage,
    decode_replied_message,
    encode_replied_message,
)
from custom_messages.contracts.task_v1 import (
    ExecutionDigest,
    Task,
    TaskAnswer,
    TaskHistoryEntry,
    TaskQuery,
)
from custom_messages.enums import MessageMetaType, ProgressState


@pytest.mark.parametrize("action", [PRIVATE_READ, PRIVATE_UPDATE, PRIVATE_DELETE])
def test_only_the_owner_may_act_on_a_private_record(action: str) -> None:
    mine = private_access(person_id="usr_a", owner_id="usr_a", resource_type=RESOURCE_SCHEDULE, action=action)
    theirs = private_access(person_id="usr_b", owner_id="usr_a", resource_type=RESOURCE_SCHEDULE, action=action)
    nobody = private_access(person_id=None, owner_id="usr_a", resource_type=RESOURCE_SCHEDULE, action=action)
    unowned = private_access(person_id="usr_a", owner_id=None, resource_type=RESOURCE_SCHEDULE, action=action)

    assert (mine.allowed, mine.reason) == (True, "resource_owner")
    assert [d.allowed for d in (theirs, nobody, unowned)] == [False, False, False]
    assert theirs.reason == "resource_owner_required"


def test_administrators_have_no_special_access_to_someone_elses_records() -> None:
    decision = private_access(
        person_id="usr_admin",
        owner_id="usr_a",
        resource_type=RESOURCE_CONVERSATION,
        team_id="team_1",
        roles=("admin",),
    )

    assert decision.allowed is False


def test_team_memory_is_read_by_members_and_managed_by_administrators() -> None:
    def team_memory(person: str, roles: tuple[str, ...], action: str):
        return private_access(
            person_id=person,
            owner_id=None,
            resource_type=RESOURCE_TEAM_MEMORY,
            resource_id="coremem:team_1",
            action=action,
            team_id="team_1",
            roles=roles,
        )

    assert team_memory("usr_member", ("member",), PRIVATE_READ).reason == "same_team_member"
    member_update = team_memory("usr_member", ("member",), PRIVATE_UPDATE)
    assert (member_update.allowed, member_update.reason) == (False, "team_admin_required")
    assert all(
        team_memory("usr_admin", ("admin",), action).allowed
        for action in (PRIVATE_CREATE, PRIVATE_UPDATE, PRIVATE_DELETE)
    )
    outsider = team_memory("usr_unknown", (), PRIVATE_READ)
    assert (outsider.allowed, outsider.reason) == (False, "same_team_member_required")


def test_members_browse_their_own_folder_and_team_while_administrators_also_see_agents() -> None:
    def browse(path: str, roles: tuple[str, ...], person: str = "usr_x"):
        return private_access(
            person_id=person,
            owner_id=None,
            resource_type=RESOURCE_FILE_PATH,
            resource_id=f"workspace/{path}",
            action=WORKSPACE_FILE_READ,
            team_id="team_1",
            roles=roles,
        )

    assert browse("users/usr_x/notes.md", ("member",)).reason == "own_workspace_folder"
    assert browse("users", ("member",)).allowed and browse(".", ("member",)).allowed
    assert (browse("team", ("member",)).allowed, browse("team", ("member",)).reason) == (
        True,
        "team_workspace_folder",
    )
    assert (browse("team/plan.md", ("member",)).allowed, browse("team/plan.md", ("member",)).reason) == (
        True,
        "team_workspace_folder",
    )
    assert (browse("agents/run.log", ("member",)).allowed, browse("agents/run.log", ("member",)).reason) == (
        False,
        "own_folder_only",
    )
    assert not browse("users/usr_y/diary.md", ("member",)).allowed
    assert browse("team/plan.md", ("admin",)).reason == "team_workspace_folder"
    assert browse("agents/run.log", ("admin",)).reason == "team_admin_workspace_read"
    assert not browse("users/usr_y/diary.md", ("admin",)).allowed, "administrators cannot open other people's folders"
    assert browse("users/usr_x/notes.md", ()).reason == "team_member_required"
    assert browse("team/plan.md", ()).reason == "team_member_required"

    # F10: Traversal segments, backslashes, and NUL bytes are refused directly.
    for bad_path in (
        "team/../users/usr_y/diary.md",
        "users/usr_x/../usr_y/diary.md",
        "..",
        "team\\plan.md",
        "team/plan.md\x00.txt",
    ):
        for role in (("member",), ("admin",)):
            decision = browse(bad_path, role)
            assert (decision.allowed, decision.reason) == (False, "invalid_workspace_path")


@pytest.mark.parametrize("action", [PRIVATE_READ, PRIVATE_CREATE, PRIVATE_UPDATE])
def test_every_member_reads_and_edits_team_knowledge(action: str) -> None:
    from access_control.ownership import RESOURCE_KNOWLEDGE_TEAM_PAGE

    member = private_access(
        person_id="usr_m", owner_id=None, resource_type=RESOURCE_KNOWLEDGE_TEAM_PAGE, team_id="team_1",
        roles=("member",), action=action,
    )
    outsider = private_access(
        person_id="usr_x", owner_id=None, resource_type=RESOURCE_KNOWLEDGE_TEAM_PAGE, action=action,
    )
    assert member.allowed and not outsider.allowed


def test_nobody_deletes_team_knowledge() -> None:
    from access_control.ownership import RESOURCE_KNOWLEDGE_TEAM_PAGE

    decision = private_access(
        person_id="usr_o", owner_id=None, resource_type=RESOURCE_KNOWLEDGE_TEAM_PAGE, team_id="team_1",
        roles=("owner",), action=PRIVATE_DELETE,
    )
    assert (decision.allowed, decision.reason) == (False, "team_knowledge_never_deleted")


@pytest.mark.parametrize("action", [PRIVATE_READ, PRIVATE_UPDATE])
def test_personal_knowledge_and_contributions_are_their_owners_alone(action: str) -> None:
    from access_control.ownership import RESOURCE_KNOWLEDGE_CONTRIBUTION, RESOURCE_KNOWLEDGE_PERSONAL_PAGE

    for resource in (RESOURCE_KNOWLEDGE_PERSONAL_PAGE, RESOURCE_KNOWLEDGE_CONTRIBUTION):
        mine = private_access(person_id="usr_a", owner_id="usr_a", resource_type=resource, action=action)
        admin = private_access(
            person_id="usr_admin", owner_id="usr_a", resource_type=resource, team_id="team_1", roles=("admin",),
            action=action,
        )
        assert mine.allowed and not admin.allowed


def test_a_task_sees_its_persons_objectives_and_the_teams_never_anothers() -> None:
    def objective(person: str | None, owner: str | None, action: str, roles: tuple[str, ...] = ("member",)):
        return objective_access(person_id=person, owner_id=owner, objective_id="objective_1", action=action, roles=roles)

    for action in (PRIVATE_READ, PRIVATE_UPDATE, PRIVATE_DELETE):
        assert objective("usr_a", "usr_a", action).reason == "resource_owner"
        theirs = objective("usr_a", "usr_b", action)
        assert (theirs.allowed, theirs.reason) == (False, "resource_owner_required")
        # Administrators and work for no person get no view of a person's Objectives.
        assert objective("usr_admin", "usr_b", action, roles=("admin",)).allowed is False
        assert objective(None, "usr_b", action, roles=()).allowed is False

    # Every task reads the team's Objectives (no owner, also an empty owner).
    assert objective("usr_a", None, PRIVATE_READ).reason == "team_objective"
    assert objective("usr_a", "  ", PRIVATE_READ).reason == "team_objective"
    assert objective(None, None, PRIVATE_READ, roles=()).reason == "team_objective"


def test_team_objectives_change_only_in_work_for_no_person_or_an_administrator() -> None:
    def change(person: str | None, roles: tuple[str, ...]):
        return objective_access(
            person_id=person, owner_id=None, objective_id="objective_team", action=PRIVATE_UPDATE, roles=roles
        )

    member = change("usr_member", ("member",))
    assert (member.allowed, member.reason) == (False, "team_objective_admin_required")
    assert change("usr_admin", ("admin",)).reason == "team_objective_admin"
    assert change("usr_owner", ("owner",)).reason == "team_objective_admin"  # an owner is an administrator
    assert change(None, ()).reason == "team_objective_system_work"
    unknown = objective_access(person_id="usr_a", owner_id="usr_a", objective_id="objective_1", action="private.share")
    assert (unknown.allowed, unknown.reason) == (False, "unknown_private_action")


def test_a_task_names_only_tasks_that_work_for_the_same_person() -> None:
    assert named_task_access(person_id="usr_a", owner_id="usr_a", task_id="task_1").reason == "same_person_task"
    assert named_task_access(person_id=None, owner_id=None, task_id="task_1").reason == "no_person_task"
    for person, owner in (("usr_a", "usr_b"), ("usr_a", None), (None, "usr_a")):
        refused = named_task_access(person_id=person, owner_id=owner, task_id="task_1")
        assert (refused.allowed, refused.reason) == (False, "same_person_task_required")


def _file(attachment_id: str = "att_1", sha256: str = "a" * 64) -> UserTaskAttachment:
    return UserTaskAttachment(
        attachment_id=attachment_id,
        filename="page.png",
        content_type="image/png",
        kind="image",
        size_bytes=3,
        sha256=sha256,
        created_at="2026-11-12T00:00:00+00:00",
        storage_refs=[],
    ).to_blob_attachment()


def _answer(task_query_id: str = "task_query_1", files: list[UserTaskAttachment] | None = None) -> TaskQuery:
    return TaskQuery(
        task_query_id=task_query_id,
        query_type=MessageMetaType.RESPONSE,
        parent_task_id="task_1",
        message="This one.",
        attachments=[_file()] if files is None else files,
    )


def _request(files: list[UserTaskAttachment] | None = None, task_id: str = "task_1") -> Task:
    return Task(
        task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="Read it.", attachments=files or []
    )


ANSWER_CONTEXT_ID = answer_context_id(_answer())


def _sent(**changes) -> TaskContextV1:
    """The context the gateway signed for ``_answer()`` to task_1 in c1, for usr_a."""

    now = datetime.now(timezone.utc)
    fields = {
        "context_id": ANSWER_CONTEXT_ID,
        "issuer": "gateway",
        "team_id": "team",
        "person_id": "usr_a",
        "root_task_id": "task_1",
        "conversation_id": "c1",
        "issued_at_utc": now,
        "expires_at_utc": now + timedelta(days=1),
    }
    return TaskContextV1(**{**fields, **changes})


@pytest.mark.parametrize(
    ("sender", "reason"),
    [
        (_sent(), "sent_by_gateway_for_task"),
        (None, "gateway_context_required"),
        (_sent(issuer="scheduler"), "sender_not_gateway"),
        (_sent(person_id="usr_b"), "another_person"),
        (_sent(root_task_id=None), "another_task"),
        (_sent(root_task_id="task_2"), "another_task"),
        (_sent(conversation_id=None), "another_conversation"),
        (_sent(conversation_id="c2"), "another_conversation"),
        # The request's own context: every worker of the task holds a copy.
        (_sent(context_id=request_context_id(_request())), "context_not_for_message"),
        # A random id, as for contexts not bound to a message.
        (_sent(context_id="task_context_other"), "context_not_for_message"),
    ],
)
def test_a_messages_files_are_kept_only_when_the_gateway_sent_them_for_the_task(sender, reason) -> None:
    decision = sent_files_access(
        sender=sender,
        task_id="task_1",
        conversation_id="c1",
        person_id="usr_a",
        message_context_id=ANSWER_CONTEXT_ID,
    )
    assert (decision.allowed, decision.reason) == (reason == "sent_by_gateway_for_task", reason)


def test_an_answer_context_id_names_the_question_it_answers_and_its_files_exactly() -> None:
    """An answer's id differs from any request's, and from another answer's or files'."""

    request = _request([_file()])
    answer_id = answer_context_id(_answer())
    ids = {
        answer_id,
        answer_context_id(_answer("task_query_2")),  # an answer to another question
        answer_context_id(_answer(files=[])),  # its files left out
        answer_context_id(_answer(files=[_file(), _file("att_2")])),  # a file added
        answer_context_id(_answer(files=[_file("att_bob")])),  # another file id
        answer_context_id(_answer(files=[_file(sha256="b" * 64)])),  # same id, other bytes
        answer_context_id(_answer(files=[_file().model_copy(update={"filename": "other.png"})])),  # renamed file
        request_context_id(request),
        # A request keyed on the question's id: the kinds still differ.
        request_context_id(request.model_copy(update={"task_id": "task_query_1"})),
    }
    assert len(ids) == 9
    assert all(value.startswith(f"{MESSAGE_CONTEXT_ID_PREFIX}_") and len(value) <= 120 for value in ids)
    # The answer's text is not part of it; the answer as the lead parses it gets the same id.
    assert answer_context_id(_answer().model_copy(update={"message": "Another text."})) == answer_id
    assert answer_context_id(TaskQuery.model_validate_json(_answer().model_dump_json())) == answer_id


def test_request_context_id_covers_text_replied_message_and_files() -> None:
    """Changing task_id, text, replied_message, or files changes request_context_id."""

    base = _request([_file()], task_id="task_req_1")
    replied = RepliedMessage(
        author="assistant",
        text="Earlier summary",
        quoted_text="summary",
        sent_at="2026-10-22T06:00:00+02:00",
    )
    variants = {
        request_context_id(base),
        request_context_id(base, conversation_id="conv_1"),
        request_context_id(base, conversation_id="conv_2"),
        request_context_id(base.model_copy(update={"task_id": "task_req_2"})),
        request_context_id(base.model_copy(update={"problem_statement": "Different text."})),
        request_context_id(base.model_copy(update={"attachments": []})),
        request_context_id(base.model_copy(update={"replied_message": replied})),
        request_context_id(
            base.model_copy(
                update={
                    "replied_message": replied.model_copy(update={"text": "Injected reply"}),
                }
            )
        ),
        request_context_id(
            base.model_copy(
                update={
                    "replied_message": replied.model_copy(update={"author": "requester"}),
                }
            )
        ),
        request_context_id(
            base.model_copy(
                update={
                    "replied_message": replied.model_copy(update={"quoted_text": "other quote"}),
                }
            )
        ),
        request_context_id(
            base.model_copy(
                update={
                    "replied_message": replied.model_copy(update={"shortened": True}),
                }
            )
        ),
    }
    assert len(variants) == 11
    assert all(value.startswith(f"{MESSAGE_CONTEXT_ID_PREFIX}_") and len(value) <= 120 for value in variants)


def test_replied_message_canonical_codec_and_request_digest_edge_cases() -> None:
    """C03: empty text/author, image-only reply, naive/offset/unparseable sent_at match across encode/decode."""

    base = _request(task_id="task_edge")

    # Empty text (for example a photo-only reply) and empty/invalid author collapse to None on both sides.
    empty_text = RepliedMessage.model_construct(author="assistant", text="", shortened=False)
    empty_author = RepliedMessage.model_construct(author="", text="hi", shortened=False)
    invalid_author = {"author": "system", "text": "hi"}
    assert encode_replied_message(empty_text) is None
    assert encode_replied_message(empty_author) is None
    assert encode_replied_message(invalid_author) is None
    assert decode_replied_message({"author": "assistant", "text": ""}) is None
    assert decode_replied_message({"author": "", "text": "hi"}) is None
    assert request_context_id(base.model_copy(update={"replied_message": empty_text})) == request_context_id(base)
    assert request_context_id(base.model_copy(update={"replied_message": empty_author})) == request_context_id(base)

    # Naive UTC timestamp, explicit +02:00 offset, and canonical Z timestamp produce the exact same digest.
    naive = RepliedMessage(
        author="other",
        author_name="  Sam \n Doe  ",
        text="Check this",
        quoted_text="",
        sent_at="2026-10-22T04:00:00",
    )
    offset = RepliedMessage(
        author="other",
        author_name="Sam Doe",
        text="Check this",
        quoted_text=None,
        sent_at="2026-10-22T06:00:00+02:00",
    )
    canonical = RepliedMessage(
        author="other",
        author_name="Sam Doe",
        text="Check this",
        quoted_text=None,
        sent_at="2026-10-22T04:00:00.000Z",
    )
    assert encode_replied_message(naive) == encode_replied_message(offset) == encode_replied_message(canonical)
    assert decode_replied_message(encode_replied_message(naive)) == canonical
    assert (
        request_context_id(base.model_copy(update={"replied_message": naive}))
        == request_context_id(base.model_copy(update={"replied_message": offset}))
        == request_context_id(base.model_copy(update={"replied_message": canonical}))
    )

    # Unparseable sent_at is dropped identically on encode, decode, and digest.
    bad_sent = RepliedMessage(author="assistant", text="Check this", sent_at="not-a-timestamp")
    no_sent = RepliedMessage(author="assistant", text="Check this", sent_at=None)
    assert encode_replied_message(bad_sent) == encode_replied_message(no_sent)
    assert decode_replied_message(encode_replied_message(bad_sent)) == no_sent
    assert request_context_id(base.model_copy(update={"replied_message": bad_sent})) == request_context_id(
        base.model_copy(update={"replied_message": no_sent})
    )


@pytest.mark.asyncio
async def test_replied_message_roundtrip_preserves_request_context_id_inline_and_blob() -> None:
    """C03: gateway inline task.request and work.root_request blob paths yield the exact same digest on decode."""

    from assistant_gateway.protocol1_work import build_task_request_body
    from custom_transport.protocol1.blobs import BlobOwner
    from custom_transport.protocol1.work_blobs import decode_root_request_blob, encode_root_request_text

    class _MemBlobs:
        def __init__(self) -> None:
            self.items: dict[str, bytes] = {}

        async def put(self, data: bytes, *, media_type: str, owner: BlobOwner, name: str) -> dict[str, object]:
            from custom_transport.protocol1.blobs import sha256_unpadded

            digest = sha256_unpadded(data)
            self.items[digest] = data
            return {"sha256": digest, "size": len(data), "media_type": media_type, "name": name}

        async def get(self, ref: dict[str, object], *, max_bytes: int) -> bytes:
            return self.items[str(ref["sha256"])]

    blobs = _MemBlobs()
    cases = [
        RepliedMessage(author="assistant", text="Short note", sent_at="2026-10-22T04:00:00"),
        RepliedMessage(
            author="other",
            author_name="  Alex ",
            text="Offset note",
            quoted_text="",
            sent_at="2026-10-22T06:00:00+02:00",
        ),
        RepliedMessage(author="requester", text="Unparseable time", sent_at="yesterday"),
        RepliedMessage.model_construct(author="assistant", text="", shortened=False),
        RepliedMessage.model_construct(author="", text="No author", shortened=False),
    ]

    for idx, replied in enumerate(cases):
        # 1. Inline task.request path.
        inline_task = Task(
            task_id=f"task_inline_{idx}",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Summarize this",
            replied_message=replied,
        )
        inline_body = build_task_request_body(
            task_id=inline_task.task_id,
            instructions=str(inline_task.problem_statement),
            delivery_ref="dref_1",
            reply_edge="gw_1",
            replied_message=replied,
        )
        decoded_inline = Task(
            task_id=inline_task.task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement=inline_body["instructions"],
            replied_message=decode_replied_message(inline_body.get("replied_message")),
        )
        assert request_context_id(decoded_inline) == request_context_id(inline_task)

        # 2. Offloaded work.root_request blob path (> INLINE_TEXT_MAX_CHARS).
        long_text = "A" * 40_000
        blob_task = Task(
            task_id=f"task_blob_{idx}",
            task_type=MessageMetaType.REQUEST,
            problem_statement=long_text,
            replied_message=replied,
        )
        encoded_root = await encode_root_request_text(
            blobs,  # type: ignore[arg-type]
            owner=BlobOwner(request_id=request_context_id(blob_task), person_ref="pref_1"),
            instructions=long_text,
            replied_message=replied,
        )
        assert encoded_root.replied_message is None and encoded_root.root_request_blob is not None
        decoded_blob_payload = await decode_root_request_blob(blobs, encoded_root.root_request_blob)  # type: ignore[arg-type]
        decoded_blob = Task(
            task_id=blob_task.task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement=decoded_blob_payload.instructions,
            replied_message=decode_replied_message(decoded_blob_payload.replied_message),
        )
        assert request_context_id(decoded_blob) == request_context_id(blob_task)


def test_task_request_access_binds_gateway_token_to_task_digest_and_clean_fields() -> None:
    task = _request([_file()], task_id="task_req_1")
    ctx_id = request_context_id(task, conversation_id="conv_1")
    # Protocol 1 gateway authority token carries no conversation_id (conversation_id=None),
    # while request_context_id binds work.conversation_id into the digest (C08).
    valid_p1 = _sent(
        context_id=ctx_id,
        issuer="gateway",
        issuer_roles=("gateway",),
        root_task_id="task_req_1",
        conversation_id=None,
    )
    assert task_request_access(sender=valid_p1, task=task, conversation_id="conv_1").allowed
    swapped_conv = task_request_access(sender=valid_p1, task=task, conversation_id="conv_2")
    assert (swapped_conv.allowed, swapped_conv.reason) == (False, "context_not_for_message")
    dropped_conv = task_request_access(sender=valid_p1, task=task, conversation_id=None)
    assert (dropped_conv.allowed, dropped_conv.reason) == (False, "context_not_for_message")
    no_conv_token = valid_p1.model_copy(update={"context_id": request_context_id(task, conversation_id=None)})
    assert task_request_access(sender=no_conv_token, task=task, conversation_id=None).allowed

    # Explicit conversation_id on TaskContextV1 is enforced when present.
    with_conv = valid_p1.model_copy(update={"conversation_id": "conv_1"})
    assert task_request_access(sender=with_conv, task=task, conversation_id="conv_1").allowed
    mismatch_conv = task_request_access(sender=with_conv, task=task, conversation_id="conv_2")
    assert (mismatch_conv.allowed, mismatch_conv.reason) == (False, "another_conversation")
    missing_conv = task_request_access(sender=with_conv, task=task, conversation_id=None)
    assert (missing_conv.allowed, missing_conv.reason) == (False, "another_conversation")

    # Failure cases.
    cases = [
        (None, task, "gateway_context_required"),
        (valid_p1.model_copy(update={"issuer": "scheduler", "issuer_roles": ("scheduler",)}), task, "sender_not_gateway"),
        (valid_p1.model_copy(update={"issuer_roles": ("scheduler",)}), task, "sender_not_gateway"),
        (valid_p1.model_copy(update={"schedule_id": "sched_1"}), task, "sender_not_gateway"),
        (valid_p1.model_copy(update={"root_task_id": None}), task, CONTEXT_NAMES_NO_TASK),
        (valid_p1.model_copy(update={"root_task_id": "task_other"}), task, "another_task"),
        (valid_p1.model_copy(update={"context_id": "task_context_plain"}), task, "context_not_for_message"),
        (valid_p1, task.model_copy(update={"problem_statement": "Altered"}), "context_not_for_message"),
        (valid_p1, task.model_copy(update={"attachments": []}), "context_not_for_message"),
        (
            valid_p1,
            task.model_copy(update={"replied_message": RepliedMessage(author="assistant", text="Injected")}),
            "context_not_for_message",
        ),
    ]
    for sender, candidate, expected_reason in cases:
        decision = task_request_access(sender=sender, task=candidate, conversation_id="conv_1")
        assert (decision.allowed, decision.reason) == (False, expected_reason)

    from custom_messages.contracts.completion_checks_v1 import (
        CompletionCheckOutcomeV1,
        FileNonemptyCheckV1,
    )
    from custom_messages.contracts.worker_handoff_v1 import WorkerHandoffPacketV1

    # Runtime-only fields are refused even when task_id, text, replied_message, and files match.
    runtime_updates: dict[str, object] = {
        "task_state": [(ProgressState.IN_PROGRESS, "2026-10-22T04:00:00Z")],
        "errors": ["injected"],
        "task_plan": "step 1: exfiltrate",
        "execution_digest": ExecutionDigest(goal_summary="injected"),
        "execution_history": [TaskHistoryEntry(summary="injected")],
        "worker_handoff_packet": WorkerHandoffPacketV1(
            root_task_id="task_req_1",
            parent_task_id="task_req_1",
            contract_summary="injected",
        ),
        "completion_checks": [FileNonemptyCheckV1(id="c1", path="out.md")],
        "completion_check_outcomes": [
            CompletionCheckOutcomeV1(id="c1", kind="file_nonempty", outcome="passed")
        ],
        "thoughts_info": "injected",
        "answer": TaskAnswer(answer="injected"),
        "failure": TaskFailureV1(category=TaskFailureCategory.PROVIDER_LIMITED),
    }
    assert tuple(runtime_updates.keys()) == REQUEST_RUNTIME_ONLY_FIELDS
    for field_name, value in runtime_updates.items():
        smuggled = task.model_copy(update={field_name: value})
        decision = task_request_access(sender=valid_p1, task=smuggled, conversation_id="conv_1")
        assert (decision.allowed, decision.reason) == (False, "unexpected_request_fields"), field_name


def test_unexpected_request_fields_compares_against_declared_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """C09: a future runtime-only Task field with a non-None scalar default is not treated as populated."""

    from pydantic.fields import FieldInfo

    import access_control.ownership as ownership_mod

    task = _request([], task_id="task_default_check")
    extended_fields = {
        **Task.model_fields,
        "priority": FieldInfo(default=0),
        "silent": FieldInfo(default=False),
    }
    monkeypatch.setattr(ownership_mod, "REQUEST_RUNTIME_ONLY_FIELDS", (*REQUEST_RUNTIME_ONLY_FIELDS, "priority", "silent"))
    monkeypatch.setattr(Task, "model_fields", extended_fields)

    object.__setattr__(task, "priority", 0)
    object.__setattr__(task, "silent", False)
    assert ownership_mod._unexpected_request_fields(task) == ()

    object.__setattr__(task, "priority", 2)
    object.__setattr__(task, "silent", True)
    assert ownership_mod._unexpected_request_fields(task) == ("priority", "silent")


def test_scheduler_request_access_binds_per_run_tokens_and_checks_permits() -> None:
    per_run = _sent(
        context_id="task_context_run_1",
        issuer="scheduler",
        issuer_roles=("scheduler",),
        root_task_id="task_sched_1",
        conversation_id=None,
        schedule_id="sched_1",
    )
    ok_run = scheduler_request_access(sender=per_run, task_id="task_sched_1", conversation_id="conv_1", from_permit=False)
    assert (ok_run.allowed, ok_run.reason) == (True, "signed_by_scheduler_for_task")

    # Per-run token reused on another task id or without root_task_id is refused.
    assert (
        scheduler_request_access(sender=per_run, task_id="task_sched_2", conversation_id="conv_1", from_permit=False).reason
        == "another_task"
    )
    assert (
        scheduler_request_access(
            sender=per_run.model_copy(update={"root_task_id": None}),
            task_id="task_sched_1",
            conversation_id="conv_1",
            from_permit=False,
        ).reason
        == CONTEXT_NAMES_NO_TASK
    )
    assert (
        scheduler_request_access(sender=None, task_id="task_sched_1", conversation_id=None, from_permit=False).reason
        == "scheduler_context_required"
    )
    assert (
        scheduler_request_access(
            sender=per_run.model_copy(update={"issuer": "gateway", "issuer_roles": ("gateway",)}),
            task_id="task_sched_1",
            conversation_id=None,
            from_permit=False,
        ).reason
        == "sender_not_scheduler"
    )
    assert (
        scheduler_request_access(
            sender=per_run.model_copy(update={"issuer_roles": ("gateway",)}),
            task_id="task_sched_1",
            conversation_id=None,
            from_permit=False,
        ).reason
        == "sender_not_scheduler"
    )

    # Permit-backed runs (in-process only; bare permits are refused on wire by verify_frame).
    permit = _sent(
        context_id="schedule_run_abc",
        issuer="scheduler",
        issuer_roles=("scheduler",),
        root_task_id=None,
        conversation_id="conv_sched",
        schedule_id="sched_1",
    )
    ok_permit = scheduler_request_access(
        sender=permit, task_id="task_any_run", conversation_id="conv_sched", from_permit=True
    )
    assert (ok_permit.allowed, ok_permit.reason) == (True, "scheduled_run_permit")
    assert (
        scheduler_request_access(
            sender=permit.model_copy(update={"schedule_id": None}),
            task_id="task_any_run",
            conversation_id="conv_sched",
            from_permit=True,
        ).reason
        == "schedule_id_required"
    )
    assert (
        scheduler_request_access(
            sender=permit,
            task_id="task_any_run",
            conversation_id="conv_other",
            from_permit=True,
        ).reason
        == "another_conversation"
    )
    assert (
        scheduler_request_access(
            sender=permit.model_copy(update={"conversation_id": None}),
            task_id="task_any_run",
            conversation_id="conv_other",
            from_permit=True,
        ).reason
        == "another_conversation"
    )
    assert scheduler_request_access(
        sender=permit.model_copy(update={"conversation_id": None}),
        task_id="task_any_run",
        conversation_id=None,
        from_permit=True,
    ).allowed
    assert (
        scheduler_request_access(
            sender=permit.model_copy(update={"root_task_id": "task_other"}),
            task_id="task_any_run",
            conversation_id="conv_sched",
            from_permit=True,
        ).reason
        == "another_task"
    )


@pytest.mark.parametrize(
    ("person", "owner", "reason"),
    [
        ("usr_a", "usr_a", "same_person_proposal"),
        (" usr_a ", "usr_a", "same_person_proposal"),
        (None, None, "no_person_proposal"),
        (" ", None, "no_person_proposal"),
        ("usr_b", "usr_a", "same_person_proposal_required"),
        (None, "usr_a", "same_person_proposal_required"),
        ("usr_a", None, "same_person_proposal_required"),
    ],
)
def test_access_proposal_status_is_scoped_to_the_same_person(
    person, owner, reason, caplog: pytest.LogCaptureFixture
) -> None:
    from access_control.ownership import RESOURCE_ACCESS_PROPOSAL, access_proposal_access

    with caplog.at_level("INFO", logger="access_control.ownership"):
        decision = access_proposal_access(person_id=person, owner_id=owner, proposal_id="prop_1")

    allowed = reason != "same_person_proposal_required"
    assert (decision.allowed, decision.reason) == (allowed, reason)
    refusals = [record.getMessage() for record in caplog.records if "event=private_access_refused" in record.getMessage()]
    if allowed:
        assert refusals == []
    else:
        [refused] = refusals
        assert "reason=same_person_proposal_required" in refused
        assert f"resource_type={RESOURCE_ACCESS_PROPOSAL}" in refused
        assert "resource_id=prop_1" in refused


def test_knowledge_view_digest_is_additive_and_handback_fields_match_allowed_request_fields() -> None:
    """A4 + C04 + C06: request_context_id and answer_context_id stay unchanged without knowledge_view and change with it."""

    import hashlib
    import json

    import access_control.ownership as ownership_mod
    from custom_messages.contracts.access_v2 import MESSAGE_CONTEXT_ID_PREFIX
    from custom_messages.contracts.knowledge_view_v1 import (
        KnowledgeView,
        KnowledgeViewBlock,
        KnowledgeViewSelection,
    )
    from custom_messages.contracts.worker_handback_v1 import (
        HANDBACK_DELEGATION_ONLY_FIELDS,
        HANDBACK_REQUEST_FIELDS,
    )

    # Handback request fields stay locked to ownership._ALLOWED_REQUEST_FIELDS plus delegation-only fields.
    assert HANDBACK_REQUEST_FIELDS - HANDBACK_DELEGATION_ONLY_FIELDS == ownership_mod._ALLOWED_REQUEST_FIELDS
    assert "knowledge_view" in HANDBACK_REQUEST_FIELDS
    assert "worker_handoff_packet" in HANDBACK_REQUEST_FIELDS
    assert "worker_handoff_packet" in ownership_mod.REQUEST_RUNTIME_ONLY_FIELDS

    base = _request([_file()], task_id="task_kv_1")
    # Exact pre-1.4 payload shape without a knowledge_view key produces the identical digest.
    expected_pre14_payload = {
        "kind": "request",
        "key": base.task_id,
        "files": [ownership_mod._vouched_attachment_fields(a) for a in base.attachments],
        "text": str(base.problem_statement or ""),
        "replied_message": None,
        "conversation_id": "conv_1",
    }
    expected_pre14 = (
        f"{MESSAGE_CONTEXT_ID_PREFIX}_"
        + hashlib.sha256(json.dumps(expected_pre14_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    )
    assert request_context_id(base, conversation_id="conv_1") == expected_pre14

    view = KnowledgeView(
        page="team/release-process",
        revision=7,
        title="Release Process",
        section_heading="Canary rollout",
        section_slug="canary-rollout",
        section_pinned=True,
        blocks_in_view=[KnowledgeViewBlock(id="b-1", label="Start at 5%.")],
        selection=KnowledgeViewSelection(text="5%", block_id="b-1", char_count=2, shortened=False),
    )
    variants = [
        request_context_id(base, conversation_id="conv_1"),
        request_context_id(base.model_copy(update={"knowledge_view": view}), conversation_id="conv_1"),
        request_context_id(
            base.model_copy(update={"knowledge_view": view.model_copy(update={"revision": 8})}),
            conversation_id="conv_1",
        ),
        request_context_id(
            base.model_copy(update={"knowledge_view": view.model_copy(update={"page": "personal/notes"})}),
            conversation_id="conv_1",
        ),
        request_context_id(
            base.model_copy(update={"knowledge_view": view.model_copy(update={"section_pinned": False})}),
            conversation_id="conv_1",
        ),
        request_context_id(
            base.model_copy(
                update={
                    "knowledge_view": view.model_copy(
                        update={"selection": KnowledgeViewSelection(text="10%", block_id="b-1", char_count=3, shortened=False)}
                    )
                }
            ),
            conversation_id="conv_1",
        ),
    ]
    assert len(set(variants)) == len(variants)

    # Tampering with knowledge_view breaks task_request_access.
    with_view = base.model_copy(update={"knowledge_view": view})
    valid_ctx = _sent(
        context_id=request_context_id(with_view, conversation_id="conv_1"),
        issuer="gateway",
        issuer_roles=("gateway",),
        root_task_id=with_view.task_id,
        conversation_id=None,
    )
    assert task_request_access(sender=valid_ctx, task=with_view, conversation_id="conv_1").allowed
    tampered = with_view.model_copy(update={"knowledge_view": view.model_copy(update={"revision": 99})})
    tampered_decision = task_request_access(sender=valid_ctx, task=tampered, conversation_id="conv_1")
    assert (tampered_decision.allowed, tampered_decision.reason) == (False, "context_not_for_message")
    stripped_decision = task_request_access(sender=valid_ctx, task=base, conversation_id="conv_1")
    assert (stripped_decision.allowed, stripped_decision.reason) == (False, "context_not_for_message")

    # C06: answer_context_id is unchanged without knowledge_view and changes when present or modified.
    ans_base = _answer("q_kv_1", [_file()])
    expected_ans_pre14_payload = {
        "kind": "question_answer",
        "key": ans_base.task_query_id,
        "files": [ownership_mod._vouched_attachment_fields(a) for a in ans_base.attachments],
    }
    expected_ans_pre14 = (
        f"{MESSAGE_CONTEXT_ID_PREFIX}_"
        + hashlib.sha256(
            json.dumps(expected_ans_pre14_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
    )
    assert answer_context_id(ans_base) == expected_ans_pre14
    ans_with_view = ans_base.model_copy(update={"knowledge_view": view})
    ans_other_rev = ans_base.model_copy(update={"knowledge_view": view.model_copy(update={"revision": 8})})
    assert len({answer_context_id(ans_base), answer_context_id(ans_with_view), answer_context_id(ans_other_rev)}) == 3


@pytest.mark.asyncio
async def test_request_context_id_matches_inline_and_root_request_blob_with_knowledge_view() -> None:
    """A4: inline task.request and work.root_request blob paths with knowledge_view yield identical digests."""

    from assistant_gateway.protocol1_work import build_task_request_body
    from custom_messages.contracts.knowledge_view_v1 import (
        KnowledgeView,
        KnowledgeViewBlock,
        KnowledgeViewSelection,
        decode_knowledge_view,
    )
    from custom_transport.protocol1.blobs import BlobOwner, sha256_unpadded
    from custom_transport.protocol1.work_blobs import decode_root_request_blob, encode_root_request_text

    class _MemBlobs:
        def __init__(self) -> None:
            self.items: dict[str, bytes] = {}

        async def put(self, data: bytes, *, media_type: str, owner: BlobOwner, name: str) -> dict[str, object]:
            digest = sha256_unpadded(data)
            self.items[digest] = data
            return {"sha256": digest, "size": len(data), "media_type": media_type, "name": name}

        async def get(self, ref: dict[str, object], *, max_bytes: int) -> bytes:
            return self.items[str(ref["sha256"])]

    blobs = _MemBlobs()
    view = KnowledgeView(
        page="team/release-process",
        revision=7,
        title="Release Process",
        section_heading="Canary rollout",
        section_slug="canary-rollout",
        section_pinned=True,
        blocks_in_view=[KnowledgeViewBlock(id="b-1", label="Start at 5%.")],
        selection=KnowledgeViewSelection(text="5%", block_id="b-1", char_count=2, shortened=False),
    )

    inline_task = Task(
        task_id="task_kv_inline",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Explain the canary rollout",
        knowledge_view=view,
    )
    inline_body = build_task_request_body(
        task_id=inline_task.task_id,
        instructions=str(inline_task.problem_statement),
        delivery_ref="dref_kv_1",
        reply_edge="gw_1",
        knowledge_view=view,
    )
    decoded_inline = Task(
        task_id=inline_task.task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement=inline_body["instructions"],
        knowledge_view=decode_knowledge_view(inline_body.get("knowledge_view")),
    )
    assert request_context_id(decoded_inline, conversation_id="conv_kv") == request_context_id(
        inline_task, conversation_id="conv_kv"
    )

    long_text = "Q" * 40_000
    blob_task = Task(
        task_id="task_kv_blob",
        task_type=MessageMetaType.REQUEST,
        problem_statement=long_text,
        knowledge_view=view,
    )
    encoded_root = await encode_root_request_text(
        blobs,  # type: ignore[arg-type]
        owner=BlobOwner(request_id=request_context_id(blob_task, conversation_id="conv_kv"), person_ref="pref_1"),
        instructions=long_text,
        knowledge_view=view,
    )
    assert encoded_root.knowledge_view is None and encoded_root.root_request_blob is not None
    decoded_payload = await decode_root_request_blob(blobs, encoded_root.root_request_blob)  # type: ignore[arg-type]
    decoded_blob = Task(
        task_id=blob_task.task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement=decoded_payload.instructions,
        knowledge_view=decode_knowledge_view(decoded_payload.knowledge_view),
    )
    assert decoded_blob.knowledge_view == view
    assert request_context_id(decoded_blob, conversation_id="conv_kv") == request_context_id(
        blob_task, conversation_id="conv_kv"
    )


@pytest.mark.asyncio
async def test_request_and_answer_context_id_vouch_referenced_conversations_and_preserve_empty_digest() -> None:
    """Protocol 1.7: referenced_conversations is vouched only when non-empty and matches inline vs blob."""

    import hashlib
    import json

    from access_control import ownership as ownership_mod
    from custom_messages.contracts.access_v2 import MESSAGE_CONTEXT_ID_PREFIX
    from assistant_gateway.protocol1_work import build_task_request_body
    from custom_messages.contracts.conversation_reference_v1 import (
        ConversationReferenceV1,
        ConversationReferenceValidationError,
        decode_referenced_conversations,
        parse_referenced_conversations,
    )
    from custom_transport.protocol1.blobs import BlobOwner, sha256_unpadded
    from custom_transport.protocol1.work_blobs import decode_root_request_blob, encode_root_request_text

    # Validation bounds: cap 5, unique conversation_id, non-empty.
    with pytest.raises(ConversationReferenceValidationError):
        parse_referenced_conversations([{"conversation_id": f"conv_{i}"} for i in range(6)])
    with pytest.raises(ConversationReferenceValidationError):
        parse_referenced_conversations([{"conversation_id": "conv_dup"}, {"conversation_id": "conv_dup"}])
    with pytest.raises(ConversationReferenceValidationError):
        parse_referenced_conversations([{"conversation_id": "   "}])

    refs_a = [ConversationReferenceV1(conversation_id="conv_prev_1"), ConversationReferenceV1(conversation_id="conv_prev_2")]
    refs_b = [ConversationReferenceV1(conversation_id="conv_prev_2"), ConversationReferenceV1(conversation_id="conv_prev_1")]

    from custom_messages.contracts.worker_handback_v1 import (
        HANDBACK_DELEGATION_ONLY_FIELDS,
        HANDBACK_REQUEST_FIELDS,
    )
    from custom_messages.contracts.worker_handoff_v1 import WorkerHandoffPacketV1

    assert HANDBACK_REQUEST_FIELDS - HANDBACK_DELEGATION_ONLY_FIELDS == ownership_mod._ALLOWED_REQUEST_FIELDS
    assert "referenced_conversations" in HANDBACK_REQUEST_FIELDS
    assert "worker_handoff_packet" in ownership_mod.REQUEST_RUNTIME_ONLY_FIELDS
    assert "worker_handoff_packet" not in ownership_mod._ALLOWED_REQUEST_FIELDS

    # A top-level person request carrying worker_handoff_packet must be refused by gateway admission.
    smuggled_req = _request([_file()], task_id="task_smuggled_handoff").model_copy(
        update={
            "worker_handoff_packet": WorkerHandoffPacketV1(
                root_task_id="task_smuggled_handoff",
                parent_task_id="task_smuggled_handoff",
                contract_summary="Smuggled handoff packet",
            )
        }
    )
    smuggled_sender = _sent(
        context_id=request_context_id(smuggled_req, conversation_id="conv_1"),
        issuer="gateway",
        issuer_roles=("gateway",),
        root_task_id="task_smuggled_handoff",
        conversation_id=None,
    )
    smuggled_decision = task_request_access(sender=smuggled_sender, task=smuggled_req, conversation_id="conv_1")
    assert (smuggled_decision.allowed, smuggled_decision.reason) == (False, "unexpected_request_fields")

    # Empty referenced_conversations preserves exact pre-1.7 digest.
    req_base = _request([_file()], task_id="task_ref_1")
    expected_req_payload = {
        "kind": "request",
        "key": req_base.task_id,
        "files": [ownership_mod._vouched_attachment_fields(a) for a in req_base.attachments],
        "text": str(req_base.problem_statement or ""),
        "replied_message": None,
        "conversation_id": "conv_cur",
    }
    expected_req_digest = (
        f"{MESSAGE_CONTEXT_ID_PREFIX}_"
        + hashlib.sha256(
            json.dumps(expected_req_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
    )
    assert request_context_id(req_base, conversation_id="conv_cur") == expected_req_digest

    req_a = req_base.model_copy(update={"referenced_conversations": refs_a})
    req_b = req_base.model_copy(update={"referenced_conversations": refs_b})
    assert len(
        {
            request_context_id(req_base, conversation_id="conv_cur"),
            request_context_id(req_a, conversation_id="conv_cur"),
            request_context_id(req_b, conversation_id="conv_cur"),
        }
    ) == 3

    ans_base = _answer("q_ref_1", [_file()])
    ans_a = ans_base.model_copy(update={"referenced_conversations": refs_a})
    ans_b = ans_base.model_copy(update={"referenced_conversations": refs_b})
    assert len({answer_context_id(ans_base), answer_context_id(ans_a), answer_context_id(ans_b)}) == 3

    # Inline and root_request.json blob paths yield identical request_context_id.
    class _MemBlobs:
        def __init__(self) -> None:
            self.items: dict[str, bytes] = {}

        async def put(self, data: bytes, *, media_type: str, owner: BlobOwner, name: str) -> dict[str, object]:
            digest = sha256_unpadded(data)
            self.items[digest] = data
            return {"sha256": digest, "size": len(data), "media_type": media_type, "name": name}

        async def get(self, ref: dict[str, object], *, max_bytes: int) -> bytes:
            return self.items[str(ref["sha256"])]

    blobs = _MemBlobs()
    inline_task = Task(
        task_id="task_ref_inline",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Compare decisions",
        referenced_conversations=refs_a,
    )
    inline_body = build_task_request_body(
        task_id=inline_task.task_id,
        instructions=str(inline_task.problem_statement),
        delivery_ref="dref_ref_1",
        reply_edge="gw_1",
        referenced_conversations=refs_a,
    )
    decoded_inline = Task(
        task_id=inline_task.task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement=inline_body["instructions"],
        referenced_conversations=list(decode_referenced_conversations(inline_body.get("referenced_conversations"))),
    )
    assert request_context_id(decoded_inline, conversation_id="conv_cur") == request_context_id(
        inline_task, conversation_id="conv_cur"
    )

    long_text = "R" * 40_000
    blob_task = Task(
        task_id="task_ref_blob",
        task_type=MessageMetaType.REQUEST,
        problem_statement=long_text,
        referenced_conversations=refs_a,
    )
    encoded_root = await encode_root_request_text(
        blobs,  # type: ignore[arg-type]
        owner=BlobOwner(request_id=request_context_id(blob_task, conversation_id="conv_cur"), person_ref="pref_1"),
        instructions=long_text,
        referenced_conversations=refs_a,
    )
    assert encoded_root.referenced_conversations == () and encoded_root.root_request_blob is not None
    decoded_payload = await decode_root_request_blob(blobs, encoded_root.root_request_blob)  # type: ignore[arg-type]
    decoded_blob = Task(
        task_id=blob_task.task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement=decoded_payload.instructions,
        referenced_conversations=list(decode_referenced_conversations(decoded_payload.referenced_conversations)),
    )
    assert decoded_blob.referenced_conversations == refs_a
    assert request_context_id(decoded_blob, conversation_id="conv_cur") == request_context_id(
        blob_task, conversation_id="conv_cur"
    )

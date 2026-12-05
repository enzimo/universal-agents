"""Who may see or change a person's private records (access_control.ownership)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from access_control.identity import ContextSigner, ISSUER_GATEWAY, generate_signing_key
from access_control.ownership import (
    PRIVATE_CREATE,
    PRIVATE_DELETE,
    PRIVATE_READ,
    PRIVATE_UPDATE,
    RESOURCE_ACCESS_PROPOSAL,
    RESOURCE_CONVERSATION,
    RESOURCE_FILE_PATH,
    RESOURCE_SCHEDULE,
    RESOURCE_TASK,
    RESOURCE_TEAM_MEMORY,
    RESOURCE_USER_MEMORY,
    WORKSPACE_FILE_READ,
    access_proposal_access,
    answer_context_id,
    automation_context_id,
    conversation_continuation,
    conversation_files_access,
    escalation_result_files_access,
    guidance_message_intact,
    guidance_message_integrity_reason,
    named_task_access,
    objective_access,
    private_access,
    request_context_id,
    request_files_access,
    scheduler_request_access,
    sent_files_access,
    steering_context_id,
    task_guidance_access,
    task_request_access,
)
from custom_messages.contracts.access_v2 import MESSAGE_CONTEXT_ID_PREFIX, TaskContextV1
from custom_messages.contracts.attachments_v1 import AttachmentStorageRef, UserTaskAttachment
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.replied_message_v1 import RepliedMessage
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import (
    AutomationDeliveryPreferenceSnapshot,
    AutomationEnvelopeSnapshot,
    AutomationMessage,
    AutomationQuietHoursWindow,
)
from custom_messages.contracts.task_v1 import Task, TaskQuery, TaskSteering
from custom_messages.enums import MessageMetaType, RequesterType, TaskSteeringType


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


def test_only_memory_records_are_created_through_the_check() -> None:
    conversation = private_access(
        person_id="usr_a", owner_id="usr_a", resource_type=RESOURCE_CONVERSATION, action=PRIVATE_CREATE
    )
    memory = private_access(person_id="usr_a", owner_id="usr_a", resource_type=RESOURCE_USER_MEMORY, action=PRIVATE_CREATE)

    assert (conversation.allowed, conversation.reason) == (False, "private_create_resource_unsupported")
    assert memory.allowed is True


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


def test_unknown_actions_are_refused() -> None:
    decision = private_access(person_id="usr_a", owner_id="usr_a", resource_type=RESOURCE_SCHEDULE, action="schedule.update")

    assert (decision.allowed, decision.reason) == (False, "unknown_private_action")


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


@pytest.mark.parametrize(
    ("person", "owner", "allowed"),
    [
        ("usr_a", "usr_a", True),
        (None, None, True),
        (" ", None, True),  # blank is no person
        ("usr_b", "usr_a", False),
        (None, "usr_a", False),
        ("usr_a", None, False),
    ],
)
def test_a_conversations_files_follow_the_same_rule_as_continuing_it(person, owner, allowed) -> None:
    files = conversation_files_access(person_id=person, owner_id=owner, conversation_id="c1")
    continuation = conversation_continuation(person_id=person, owner_id=owner, conversation_id="c1")
    assert (files.allowed, files.reason) == (continuation.allowed, continuation.reason)
    assert files.allowed is allowed


@pytest.mark.parametrize(
    ("person", "request_person", "reason"),
    [
        ("usr_a", "usr_a", "same_person_request"),
        (None, None, "no_person_request"),
        (" ", None, "no_person_request"),  # blank is no person
        ("usr_b", "usr_a", "same_person_request_required"),
        (None, "usr_a", "same_person_request_required"),
        ("usr_a", None, "same_person_request_required"),
    ],
)
def test_work_for_a_request_shares_its_files_only_when_it_works_for_the_same_person(
    person, request_person, reason, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("INFO", logger="access_control.ownership"):
        decision = request_files_access(person_id=person, request_person_id=request_person, request_task_id="task_req")

    assert (decision.allowed, decision.reason) == (reason != "same_person_request_required", reason)
    refusals = [record.getMessage() for record in caplog.records if "event=private_access_refused" in record.getMessage()]
    if decision.allowed:
        assert refusals == []
    else:
        [refused] = refusals
        assert "reason=same_person_request_required" in refused and "resource_id=task_req" in refused


@pytest.mark.parametrize(("person", "allowed"), [("usr_a", True), (None, False), ("  ", False)])
def test_only_work_for_a_person_keeps_the_files_its_escalations_answers_brought(
    person, allowed, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("INFO", logger="access_control.ownership"):
        decision = escalation_result_files_access(person_id=person, task_id="task_run")

    assert decision.allowed is allowed
    assert decision.reason == ("work_for_a_person" if allowed else "work_for_a_person_required")
    refused = [record.getMessage() for record in caplog.records if "event=private_access_refused" in record.getMessage()]
    assert bool(refused) is not allowed
    assert all("resource_id=task_run" in message for message in refused)


def _file(attachment_id: str = "att_1", path: str = "/uploads/web/att_1.png") -> UserTaskAttachment:
    return UserTaskAttachment(
        attachment_id=attachment_id,
        filename="page.png",
        content_type="image/png",
        kind="image",
        size_bytes=3,
        sha256="a" * 64,
        created_at="2026-11-12T00:00:00+00:00",
        storage_refs=[AttachmentStorageRef(storage_type="local", path=path)],
    )


def _guidance(
    key: str = "corr_guidance",
    files: list[UserTaskAttachment] | None = None,
    text: str | None = "Use the updated figures.",
    replied_message: RepliedMessage | None = None,
) -> TaskSteering:
    return TaskSteering(
        steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
        steering_id="task_steer_id_1",
        idempotency_key=key,
        guidance_text=text,
        attachments=[_file()] if files is None else files,
        replied_message=replied_message,
    )


def _request(
    files: list[UserTaskAttachment] | None = None,
    task_id: str = "task_1",
    text: str | None = "Read it.",
    replied_message: RepliedMessage | None = None,
) -> Task:
    return Task(
        task_id=task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement=text,
        attachments=files or [],
        replied_message=replied_message,
    )


def _automation(
    automation_id: str = "auto_1",
    *,
    hook_name: str = "quiet_hours_followup",
    rendered_text: str = "Original user request",
    decision_instructions: str = "Decide whether to deliver now or defer.",
    allowed_decisions: list[str] | None = None,
    suggested_later_time: str | None = "2026-12-06T08:00:00-06:00",
    snapshot_content: dict[str, object] | None = None,
    snapshot_meta: MessageMeta | None = None,
    preferred_channel: str = "telegram",
    quiet_enabled: bool = True,
) -> AutomationMessage:
    return AutomationMessage(
        automation_id=automation_id,
        hook_name=hook_name,
        original_envelope_snapshot=AutomationEnvelopeSnapshot(
            msg_header=MessageHeader(
                from_agent_id="gateway_queue",
                to_routing_path="manager_queue",
                response_routing_key="gateway_queue",
                timestamp="2026-12-05T00:00:00+00:00",
                message_id="msg_id_fixed",
            ),
            msg_meta=snapshot_meta
            or MessageMeta(
                conversation_id="c1",
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(session_key="sess_1", canonical_user_id="usr_a"),
            ),
            msg_content=snapshot_content if snapshot_content is not None else {"task_id": "orig_1", "text": "hello"},
        ),
        rendered_original_user_text=rendered_text,
        delivery_preference_snapshot=AutomationDeliveryPreferenceSnapshot(
            preferred_channel=preferred_channel,
            preferred_output_chat_id="chat_1",
        ),
        requester_local_time="2026-12-05T22:00:00-06:00",
        quiet_hours_window=AutomationQuietHoursWindow(
            timezone_name="America/Chicago",
            enabled=quiet_enabled,
            start_hour_local=22,
            end_hour_local=7,
            currently_within_quiet_hours=True,
        ),
        suggested_later_time=suggested_later_time,
        allowed_decisions=["deliver_now", "defer"] if allowed_decisions is None else allowed_decisions,
        decision_instructions=decision_instructions,
    )


GUIDANCE_CONTEXT_ID = steering_context_id(_guidance())


def _sent(**changes) -> TaskContextV1:
    """The context the gateway signed for ``_guidance()`` to task_1 in c1, for usr_a."""

    now = datetime.now(timezone.utc)
    fields = {
        "context_id": GUIDANCE_CONTEXT_ID,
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
        # As the gateway signed a request before the update: no task named.
        (_sent(root_task_id=None), "context_names_no_task"),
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
        message_context_id=GUIDANCE_CONTEXT_ID,
    )
    assert (decision.allowed, decision.reason) == (reason == "sent_by_gateway_for_task", reason)


def test_work_for_no_person_matches_only_a_context_for_no_person() -> None:
    nobody = sent_files_access(
        sender=_sent(person_id=None), task_id="task_1", conversation_id="c1", person_id=" ",
        message_context_id=GUIDANCE_CONTEXT_ID,
    )
    assert nobody.allowed


def test_a_message_context_id_names_one_message_and_its_files_exactly() -> None:
    """A context overheard on one message vouches for no other message and no other file."""

    request = _request([_file()])
    ids = {
        GUIDANCE_CONTEXT_ID,
        steering_context_id(_guidance(key="corr_other")),  # another message
        steering_context_id(_guidance(files=[])),  # its files left out
        steering_context_id(_guidance(files=[_file(), _file("att_2")])),  # a file added
        steering_context_id(_guidance(files=[_file("att_bob")])),  # another file id
        steering_context_id(_guidance(files=[_file(path="/uploads/web/bobs.png")])),  # same id, other bytes
        steering_context_id(_guidance(files=[_file().model_copy(update={"filename": "other.png"})])),
        request_context_id(request),
        # A request whose task id is the guidance's key: the kinds still differ.
        request_context_id(request.model_copy(update={"task_id": "corr_guidance"})),
    }
    assert len(ids) == 9
    assert all(value.startswith(f"{MESSAGE_CONTEXT_ID_PREFIX}_") and len(value) <= 120 for value in ids)
    # Every resend of the same held message, and the message as the lead parses it, gets the same id.
    resent = TaskSteering.model_validate_json(_guidance().model_dump_json())
    assert steering_context_id(resent) == GUIDANCE_CONTEXT_ID
    # Without an idempotency key the lead deduplicates on the steering id, and so does the id.
    unkeyed = _guidance().model_copy(update={"idempotency_key": None})
    assert steering_context_id(unkeyed) == steering_context_id(_guidance(key="task_steer_id_1"))


def _answer(task_query_id: str = "task_query_1", files: list[UserTaskAttachment] | None = None) -> TaskQuery:
    return TaskQuery(
        task_query_id=task_query_id,
        query_type=MessageMetaType.RESPONSE,
        parent_task_id="task_1",
        message="This one.",
        attachments=[_file()] if files is None else files,
    )


def test_an_answer_context_id_names_the_question_it_answers_and_its_files_exactly() -> None:
    """An answer's id differs from any guidance's or request's, and from another answer's or files'."""

    answer_id = answer_context_id(_answer())
    ids = {
        answer_id,
        answer_context_id(_answer("task_query_2")),  # an answer to another question
        answer_context_id(_answer(files=[])),  # its files left out
        answer_context_id(_answer(files=[_file("att_bob")])),  # another file
        # A guidance and a request keyed on the question's id: the kinds still differ.
        steering_context_id(_guidance(key="task_query_1")),
        request_context_id(_request([_file()], task_id="task_query_1")),
    }
    assert len(ids) == 6
    assert answer_id.startswith(f"{MESSAGE_CONTEXT_ID_PREFIX}_") and len(answer_id) <= 120
    # The answer's text is not part of it; the answer as the lead parses it gets the same id.
    assert answer_context_id(_answer().model_copy(update={"message": "Another text."})) == answer_id
    assert answer_context_id(TaskQuery.model_validate_json(_answer().model_dump_json())) == answer_id


def test_message_context_id_known_answers_are_pinned() -> None:
    """Known-answer digests computed independently by gateway and agent runtime processes.

    Changing any of these values breaks mixed gateway/runtime versions: requests,
    quiet-hours automations, or answers signed by a gateway on one version fail
    verification on a runtime on another. In particular, ``automation_context_id``
    digests every nested routing model in ``original_envelope_snapshot``
    (``MessageHeader``, ``MessageMeta``, ``GatewayContext``), so adding even an
    optional field to any of them changes the digest.
    """

    assert answer_context_id(_answer()) == (
        "message_context_e6c095c8e1b1d44551b6d4e6eb958f32a385156e5321e9540b41e18097f1402d"
    )
    assert request_context_id(_request([_file()])) == (
        "message_context_bb58ace4cc9a8bf9c8bbc9b34cac5de59fe4dbaac470d59018003a4268f718f6"
    )
    assert automation_context_id(_automation()) == (
        "message_context_f740a53ee93ceb35108d7af7b760759277a9dcb41bbaada9050fe70cd734c603"
    )


def test_request_context_id_binds_task_id_text_replied_message_and_files() -> None:
    """A gateway request context id changes whenever task id, text, replied message, or files change."""

    reply = RepliedMessage(author="assistant", text="Earlier report.")
    base = _request([_file()], task_id="task_1", text="Summarize Q2.", replied_message=reply)
    base_id = request_context_id(base)
    ids = {
        base_id,
        request_context_id(_request([_file()], task_id="task_2", text="Summarize Q2.", replied_message=reply)),
        request_context_id(_request([_file()], task_id="task_1", text="Summarize Q3.", replied_message=reply)),
        request_context_id(_request([_file()], task_id="task_1", text=None, replied_message=reply)),
        request_context_id(_request([_file()], task_id="task_1", text="Summarize Q2.", replied_message=None)),
        request_context_id(
            _request(
                [_file()],
                task_id="task_1",
                text="Summarize Q2.",
                replied_message=RepliedMessage(author="requester", text="Earlier report."),
            )
        ),
        request_context_id(
            _request(
                [_file()],
                task_id="task_1",
                text="Summarize Q2.",
                replied_message=RepliedMessage(author="assistant", text="Different report."),
            )
        ),
        request_context_id(_request([], task_id="task_1", text="Summarize Q2.", replied_message=reply)),
        request_context_id(
            _request([_file(), _file("att_2")], task_id="task_1", text="Summarize Q2.", replied_message=reply)
        ),
        request_context_id(
            _request([_file("att_other")], task_id="task_1", text="Summarize Q2.", replied_message=reply)
        ),
        steering_context_id(_guidance(key="task_1", files=[_file()], text="Summarize Q2.", replied_message=reply)),
        answer_context_id(_answer(task_query_id="task_1", files=[_file()])),
    }
    assert len(ids) == 12
    assert base_id.startswith(f"{MESSAGE_CONTEXT_ID_PREFIX}_") and len(base_id) <= 120
    round_tripped = Task.model_validate_json(base.model_dump_json())
    assert request_context_id(round_tripped) == base_id


def test_automation_context_id_binds_full_payload_and_survives_envelope_round_trip() -> None:
    """Automation context ids cover all rendered automation fields and stay stable across NATS JSON codec."""

    private_value, _public_entry = generate_signing_key(ISSUER_GATEWAY)
    signer = ContextSigner.from_value(ISSUER_GATEWAY, private_value)
    embedded_signed = signer.issue(
        team_id="team",
        person_id="usr_a",
        person_roles=("member",),
        root_task_id="orig_1",
        conversation_id="c1",
    )
    snapshot_meta = MessageMeta(
        conversation_id="c1",
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(
            session_key="sess_1",
            canonical_user_id="usr_a",
            task_context=embedded_signed,
        ),
    )
    base = _automation("auto_1", snapshot_meta=snapshot_meta)
    base_id = automation_context_id(base)
    ids = {
        base_id,
        automation_context_id(_automation("auto_2", snapshot_meta=snapshot_meta)),
        automation_context_id(_automation("auto_1", hook_name="other_hook", snapshot_meta=snapshot_meta)),
        automation_context_id(_automation("auto_1", rendered_text="Changed text", snapshot_meta=snapshot_meta)),
        automation_context_id(_automation("auto_1", decision_instructions="Always send.", snapshot_meta=snapshot_meta)),
        automation_context_id(_automation("auto_1", allowed_decisions=["deliver_now"], snapshot_meta=snapshot_meta)),
        automation_context_id(_automation("auto_1", suggested_later_time=None, snapshot_meta=snapshot_meta)),
        automation_context_id(
            _automation("auto_1", snapshot_content={"task_id": "orig_1", "text": "tampered"}, snapshot_meta=snapshot_meta)
        ),
        automation_context_id(_automation("auto_1", preferred_channel="web", snapshot_meta=snapshot_meta)),
        automation_context_id(_automation("auto_1", quiet_enabled=False, snapshot_meta=snapshot_meta)),
        request_context_id(_request([], task_id="auto_1")),
    }
    assert len(ids) == 11
    assert base_id.startswith(f"{MESSAGE_CONTEXT_ID_PREFIX}_") and len(base_id) <= 120

    envelope = MessageEnvelope(
        msg_content=base,
        msg_meta=MessageMeta(
            conversation_id="c1",
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(
                session_key="sess_1",
                canonical_user_id="usr_a",
                task_context=signer.issue(
                    team_id="team",
                    person_id="usr_a",
                    person_roles=("member",),
                    root_task_id=base.automation_id,
                    conversation_id="c1",
                    context_id=base_id,
                ),
            ),
        ),
        msg_header=MessageHeader(
            from_agent_id="gateway_queue",
            to_routing_path="manager_queue",
            response_routing_key="gateway_queue",
        ),
    )
    decoded = MessageEnvelope.model_validate_json(envelope.model_dump_json())
    assert isinstance(decoded.msg_content, AutomationMessage)
    assert automation_context_id(decoded.msg_content) == base_id


REQUEST_CONTEXT_ID = request_context_id(_request())


@pytest.mark.parametrize(
    ("sender", "task_id", "conversation_id", "message_context_id", "reason"),
    [
        (_sent(context_id=REQUEST_CONTEXT_ID), "task_1", "c1", REQUEST_CONTEXT_ID, "sent_by_gateway_for_task"),
        (
            _sent(context_id=REQUEST_CONTEXT_ID, conversation_id=None),
            "task_1",
            None,
            REQUEST_CONTEXT_ID,
            "sent_by_gateway_for_task",
        ),
        (
            _sent(context_id=REQUEST_CONTEXT_ID, person_id=None),
            "task_1",
            "c1",
            REQUEST_CONTEXT_ID,
            "sent_by_gateway_for_task",
        ),
        (None, "task_1", "c1", REQUEST_CONTEXT_ID, "gateway_context_required"),
        (_sent(issuer="scheduler", context_id=REQUEST_CONTEXT_ID), "task_1", "c1", REQUEST_CONTEXT_ID, "sender_not_gateway"),
        (_sent(root_task_id=None, context_id=REQUEST_CONTEXT_ID), "task_1", "c1", REQUEST_CONTEXT_ID, "context_names_no_task"),
        (_sent(root_task_id="task_2", context_id=REQUEST_CONTEXT_ID), "task_1", "c1", REQUEST_CONTEXT_ID, "another_task"),
        (_sent(context_id=REQUEST_CONTEXT_ID), "", "c1", REQUEST_CONTEXT_ID, "another_task"),
        (_sent(conversation_id=None, context_id=REQUEST_CONTEXT_ID), "task_1", "c1", REQUEST_CONTEXT_ID, "another_conversation"),
        (_sent(conversation_id="c1", context_id=REQUEST_CONTEXT_ID), "task_1", None, REQUEST_CONTEXT_ID, "another_conversation"),
        (_sent(conversation_id="c2", context_id=REQUEST_CONTEXT_ID), "task_1", "c1", REQUEST_CONTEXT_ID, "another_conversation"),
        (_sent(context_id=GUIDANCE_CONTEXT_ID), "task_1", "c1", REQUEST_CONTEXT_ID, "context_not_for_message"),
        (_sent(context_id="task_context_other"), "task_1", "c1", REQUEST_CONTEXT_ID, "context_not_for_message"),
        (_sent(context_id=REQUEST_CONTEXT_ID), "task_1", "c1", "", "context_not_for_message"),
    ],
)
def test_task_request_access_requires_gateway_context_bound_to_task_conversation_and_message(
    sender, task_id, conversation_id, message_context_id, reason, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("INFO", logger="access_control.ownership"):
        decision = task_request_access(
            sender=sender,
            task_id=task_id,
            conversation_id=conversation_id,
            message_context_id=message_context_id,
        )
    assert (decision.allowed, decision.reason) == (reason == "sent_by_gateway_for_task", reason)
    refusals = [record.getMessage() for record in caplog.records if "event=private_access_refused" in record.getMessage()]
    if decision.allowed:
        assert refusals == []
    else:
        [refused] = refusals
        assert f"reason={reason}" in refused
        assert f"resource_type={RESOURCE_TASK}" in refused
        assert f"resource_id={task_id}" in refused


@pytest.mark.parametrize(
    ("sender", "task_id", "conversation_id", "from_permit", "reason"),
    [
        # Manager-signed scheduler contexts must bind root_task_id and conversation_id.
        (
            _sent(issuer="scheduler", schedule_id="sched_1", root_task_id="task_1", conversation_id="c1"),
            "task_1",
            "c1",
            False,
            "issued_by_scheduler_for_task",
        ),
        (
            _sent(issuer="scheduler", schedule_id="sched_1", root_task_id="task_1", conversation_id=None),
            "task_1",
            None,
            False,
            "issued_by_scheduler_for_task",
        ),
        (
            _sent(issuer="scheduler", person_id=None, schedule_id="sched_maint", root_task_id="task_1", conversation_id="c1"),
            "task_1",
            "c1",
            False,
            "issued_by_scheduler_for_task",
        ),
        (None, "task_1", "c1", False, "scheduler_context_required"),
        (_sent(issuer="gateway", root_task_id="task_1", conversation_id="c1"), "task_1", "c1", False, "sender_not_scheduler"),
        (
            _sent(issuer="scheduler", schedule_id="sched_1", root_task_id=None, conversation_id="c1"),
            "task_1",
            "c1",
            False,
            "context_names_no_task",
        ),
        (
            _sent(issuer="scheduler", schedule_id="sched_1", root_task_id="task_2", conversation_id="c1"),
            "task_1",
            "c1",
            False,
            "another_task",
        ),
        (
            _sent(issuer="scheduler", schedule_id="sched_1", root_task_id="task_1", conversation_id="c1"),
            "",
            "c1",
            False,
            "another_task",
        ),
        (
            _sent(issuer="scheduler", schedule_id="sched_1", root_task_id="task_1", conversation_id="c2"),
            "task_1",
            "c1",
            False,
            "another_conversation",
        ),
        (
            _sent(issuer="scheduler", schedule_id="sched_1", root_task_id="task_1", conversation_id=None),
            "task_1",
            "c1",
            False,
            "another_conversation",
        ),
        (
            _sent(issuer="scheduler", schedule_id="sched_1", root_task_id="task_1", conversation_id="c1"),
            "task_1",
            None,
            False,
            "another_conversation",
        ),
        # Permit-backed schedule runs are the documented exception to per-task root_task_id binding.
        # A permit run's conversation_id is not signed, so comparing it here checks consistency with
        # meta.conversation_id only; the permit's real limits are the live schedule and active owner
        # checks in resolve_task_identity plus person-ownership checks on the conversation.
        (
            _sent(issuer="scheduler", schedule_id="sched_1", root_task_id=None, conversation_id="c1"),
            "task_1",
            "c1",
            True,
            "issued_by_schedule_permit",
        ),
        (
            _sent(issuer="scheduler", schedule_id="sched_1", root_task_id=None, conversation_id=None),
            "task_1",
            None,
            True,
            "issued_by_schedule_permit",
        ),
        (
            _sent(issuer="scheduler", schedule_id=None, root_task_id=None, conversation_id="c1"),
            "task_1",
            "c1",
            True,
            "schedule_id_required",
        ),
        (
            _sent(issuer="scheduler", schedule_id="sched_1", root_task_id="task_2", conversation_id="c1"),
            "task_1",
            "c1",
            True,
            "another_task",
        ),
        (
            _sent(issuer="scheduler", schedule_id="sched_1", root_task_id=None, conversation_id="c2"),
            "task_1",
            "c1",
            True,
            "another_conversation",
        ),
        (
            _sent(issuer="scheduler", schedule_id="sched_1", root_task_id=None, conversation_id=None),
            "task_1",
            "c1",
            True,
            "another_conversation",
        ),
        (
            _sent(issuer="gateway", schedule_id="sched_1", root_task_id=None, conversation_id="c1"),
            "task_1",
            "c1",
            True,
            "sender_not_scheduler",
        ),
    ],
)
def test_scheduler_request_access_binds_signed_contexts_and_scopes_schedule_permits(
    sender, task_id, conversation_id, from_permit, reason, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("INFO", logger="access_control.ownership"):
        decision = scheduler_request_access(
            sender=sender,
            task_id=task_id,
            conversation_id=conversation_id,
            from_permit=from_permit,
        )
    allowed = reason in {"issued_by_scheduler_for_task", "issued_by_schedule_permit"}
    assert (decision.allowed, decision.reason) == (allowed, reason)
    refusals = [record.getMessage() for record in caplog.records if "event=private_access_refused" in record.getMessage()]
    if decision.allowed:
        assert refusals == []
    else:
        [refused] = refusals
        assert f"reason={reason}" in refused
        assert f"resource_type={RESOURCE_TASK}" in refused
        assert f"resource_id={task_id}" in refused


def test_steering_context_id_binds_guidance_text_and_replied_message() -> None:
    """An overheard guidance context cannot be replayed with altered text or reply context."""

    reply = RepliedMessage(author="assistant", text="Earlier report.")
    base = _guidance(files=[], text="Focus on Q2.", replied_message=reply)
    base_id = steering_context_id(base)
    ids = {
        base_id,
        steering_context_id(_guidance(files=[], text="Focus on Q3.", replied_message=reply)),
        steering_context_id(_guidance(files=[], text=None, replied_message=reply)),
        steering_context_id(_guidance(files=[], text="Focus on Q2.", replied_message=None)),
        steering_context_id(
            _guidance(files=[], text="Focus on Q2.", replied_message=RepliedMessage(author="requester", text="Earlier report."))
        ),
        steering_context_id(
            _guidance(files=[], text="Focus on Q2.", replied_message=RepliedMessage(author="assistant", text="Different report."))
        ),
    }
    assert len(ids) == 6
    round_tripped = TaskSteering.model_validate_json(base.model_dump_json())
    assert steering_context_id(round_tripped) == base_id


@pytest.mark.parametrize(
    ("sender", "reason"),
    [
        (_sent(), "sent_by_gateway_for_task"),
        (None, "gateway_context_required"),
        (_sent(issuer="scheduler"), "sender_not_gateway"),
        (_sent(person_id="usr_b"), "another_person"),
        (_sent(root_task_id=None), "context_names_no_task"),
        (_sent(root_task_id="task_2"), "another_task"),
        (_sent(conversation_id=None), "another_conversation"),
        (_sent(conversation_id="c2"), "another_conversation"),
        (_sent(context_id=request_context_id(_request())), "context_not_for_message"),
        (_sent(context_id="task_context_other"), "context_not_for_message"),
    ],
)
def test_task_guidance_access_requires_a_gateway_context_bound_to_the_task_and_message(
    sender, reason, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("INFO", logger="access_control.ownership"):
        decision = task_guidance_access(
            sender=sender,
            task_id="task_1",
            conversation_id="c1",
            person_id="usr_a",
            message_context_id=GUIDANCE_CONTEXT_ID,
        )
    assert (decision.allowed, decision.reason) == (reason == "sent_by_gateway_for_task", reason)
    refusals = [record.getMessage() for record in caplog.records if "event=private_access_refused" in record.getMessage()]
    if decision.allowed:
        assert refusals == []
    else:
        [refused] = refusals
        assert f"reason={reason}" in refused
        assert f"resource_type={RESOURCE_TASK}" in refused
        assert "resource_id=task_1" in refused


def test_task_guidance_access_matches_no_person_with_no_person() -> None:
    decision = task_guidance_access(
        sender=_sent(person_id=None),
        task_id="task_1",
        conversation_id="c1",
        person_id=" ",
        message_context_id=GUIDANCE_CONTEXT_ID,
    )
    assert (decision.allowed, decision.reason) == (True, "sent_by_gateway_for_task")


def _addressed_guidance(**updates) -> TaskSteering:
    return _guidance().model_copy(
        update={
            "target_task_id": "task_1",
            "conversation_id": "c1",
            **updates,
        }
    )


@pytest.mark.parametrize(
    ("sender", "steering", "correlation_id", "expected_reason"),
    [
        (_sent(), _addressed_guidance(), "corr_guidance", None),
        # Another person still passes integrity (so genuine another_person refusals get signed).
        (_sent(person_id="usr_b"), _addressed_guidance(), "corr_guidance", None),
        (_sent(person_id=None), _addressed_guidance(), "corr_guidance", None),
        (None, _addressed_guidance(), "corr_guidance", "gateway_context_required"),
        (_sent(issuer="scheduler"), _addressed_guidance(), "corr_guidance", "sender_not_gateway"),
        (_sent(root_task_id=None), _addressed_guidance(), "corr_guidance", "context_names_no_task"),
        (_sent(root_task_id="task_2"), _addressed_guidance(), "corr_guidance", "another_task"),
        (_sent(), _addressed_guidance(target_task_id=None), "corr_guidance", "another_task"),
        (_sent(), _addressed_guidance(target_task_id="task_terminal"), "corr_guidance", "another_task"),
        (_sent(conversation_id=None), _addressed_guidance(), "corr_guidance", "another_conversation"),
        (_sent(conversation_id="c2"), _addressed_guidance(), "corr_guidance", "another_conversation"),
        (_sent(), _addressed_guidance(conversation_id=None), "corr_guidance", "another_conversation"),
        (_sent(), _addressed_guidance(guidance_text="Tampered text."), "corr_guidance", "context_not_for_message"),
        (_sent(context_id=request_context_id(_request())), _addressed_guidance(), "corr_guidance", "context_not_for_message"),
        # Re-addressed to another held message's correlation id or blank correlation id.
        (_sent(), _addressed_guidance(), "corr_other_held", "correlation_id_mismatch"),
        (_sent(), _addressed_guidance(), "", "correlation_id_mismatch"),
        (_sent(), _addressed_guidance(), "   ", "correlation_id_mismatch"),
        (_sent(), _addressed_guidance(), " corr_guidance ", "correlation_id_mismatch"),
        (_sent(), _addressed_guidance(), None, "correlation_id_mismatch"),
    ],
)
def test_guidance_message_intact_checks_gateway_bindings_and_correlation_id(
    sender: TaskContextV1 | None,
    steering: TaskSteering,
    correlation_id: str | None,
    expected_reason: str | None,
) -> None:
    assert guidance_message_integrity_reason(sender, steering, correlation_id) == expected_reason
    assert guidance_message_intact(sender, steering, correlation_id) is (expected_reason is None)


@pytest.mark.parametrize(
    ("sender_conversation_id", "steering_conversation_id", "expected_reason"),
    [
        (None, None, "another_conversation"),
        ("  ", "  ", "another_conversation"),
        ("c2", "c1", "another_conversation"),
        ("c1", "c1", None),
    ],
)
def test_guidance_integrity_and_task_guidance_access_agree_on_conversation_binding(
    sender_conversation_id: str | None,
    steering_conversation_id: str | None,
    expected_reason: str | None,
) -> None:
    steering = _addressed_guidance(conversation_id=steering_conversation_id)
    sender = _sent(conversation_id=sender_conversation_id)
    integrity_reason = guidance_message_integrity_reason(sender, steering, "corr_guidance")
    access_decision = task_guidance_access(
        sender=sender,
        task_id="task_1",
        conversation_id=steering_conversation_id,
        person_id="usr_a",
        message_context_id=steering_context_id(steering),
    )
    assert integrity_reason == expected_reason
    assert guidance_message_intact(sender, steering, "corr_guidance") is (expected_reason is None)
    assert access_decision.allowed is (expected_reason is None)
    if expected_reason is None:
        assert access_decision.reason == "sent_by_gateway_for_task"
    else:
        assert access_decision.reason == expected_reason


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

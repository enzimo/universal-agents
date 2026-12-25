"""Who may see or change a person's private records.

Private records (a person's schedules, conversations, tasks, objectives,
memory, personal knowledge pages and pending knowledge contributions, gateway
sessions, workflows) belong to one person, and only that person may read or
change them. Three exceptions: every team member may read team memory and
administrators manage it; every team member may read and edit team knowledge
pages; and in the gateway's workspace
browser every member may read their own folder (``users/<their folder>``) and
the shared ``team/`` folder, while administrators also see ``agents/``. Nobody
browses another person's folder there. Agents reach files through folder decisions
instead (``access_control.folders``, ``AccessService.decide_folder``).

After-action report reviews (lessons from one person's work) follow the
same rule inside their storage queries: a review task sees only reviews
recorded for its verified person, and work for no person only reviews of work
for no person (``custom_agents.after_action_report_identity``).

This limits which stored records are in view; it is not a grant. Grants decide
what an agent may do (``access_control.decisions``); this decides whose data a
request may touch. The person comes from trusted identity only: the verified
signed task context on the agent side (``custom_agents.access_runtime``), the
signed-in session in the gateway. Keeping it in one place replaces the
earlier local Cedar evaluator (``authorize_private_owner_access``) at every
call site with the same rules.

System work (a built-in system agent's task that works for no person, such as
InternalImprovementAgent's maintenance run) touches no person's records. Its
one exception is ``system_work_schedule_access``: the run may read and record
the run of the schedule its signed context names, when the runtime manages
that schedule (access plan 7c).

A new task continues an existing conversation only when it works for the
person the conversation belongs to, and work for no person only an ownerless
one (``conversation_continuation``), because the earlier turns go into the
task's prompt. The files earlier turns received follow the same rule
(``conversation_files_access``): a task lists and opens them only while it
works for the conversation's person.

Which files become a task's and its conversation's in the first place is
decided by ``sent_files_access``: only files the gateway vouches it sent for
that task, in that conversation, for that person, with a signed context
bound to that one message and its files (``request_context_id``,
``answer_context_id``; see its docstring for why a context another agent
process holds or overheard cannot pass; guidance and interrupt-answer files
arrive only via signed protocol 1 ``task.steer``, where team services check
each file against the person in ``team_services.tasks.TaskOperations._attachments_owned``
/ ``team_services.blobs.BlobService.attachment_owned_by`` before signing
``task.steer``, and the agent then verifies blob integrity in
``custom_agents.protocol1_control_work.verify_and_keep_protocol1_steer_attachments``).
For a new top-level request, ``request_context_id`` covers the task id, text
(``problem_statement``), canonical ``replied_message``
(``custom_messages.contracts.replied_message_v1``), ``conversation_id``, and
file records; top-level admission enforces ``task_request_access`` (exact
``root_task_id == task.task_id``, matching ``request_context_id``, clean
runtime-only ``Task`` fields) for gateway tokens and ``scheduler_request_access``
(exact ``root_task_id == task_id`` for per-run ``svc.scheduler`` tokens; standing
schedule permits are not run-bound and cannot cross a frame boundary because
``verify_frame`` refuses bare permits on the wire) for scheduler identities.
Work done for
a request (a plan step, an isolated recovery task, work the team lead does
for an escalation) shares the request's files only when both work for the
same person (``request_files_access``), and the files people's answers bring
back to a worker with its escalation's result stay only with work for a
person (``escalation_result_files_access``). Access proposals follow the same
person-scoped rule when their status is read (``access_proposal_access``).

Objectives are the team lead's records, all kept in its one durable scope, so
its Objective tools ask ``objective_access`` which ones a task may reach: the
Objectives of the person the task works for, and the team's Objectives (those
with no owner, made by work for no person). Every task reads team Objectives;
only work for no person or for an administrator changes them, the same rule
as team memory. A tool that takes another task's id as the source of new work
(an Objective made from it, a task continuing it) asks ``named_task_access``,
because that work then belongs to the named task's person. So does a tool
that reads another task's records, such as its execution digest.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from pydantic_core import PydanticUndefined

from ua_kernel.agent_constants import AGENT_ROLE_SYSTEM
from ua_kernel.person_roles import is_administrator, normalized_roles
from custom_messages.contracts.access_v2 import MESSAGE_CONTEXT_ID_PREFIX, TaskContextV1
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.conversation_reference_v1 import (
    ConversationReferenceV1,
    encode_referenced_conversations,
)
from custom_messages.contracts.knowledge_view_v1 import (
    KnowledgeView,
    encode_knowledge_view,
)
from custom_messages.contracts.replied_message_v1 import (
    RepliedMessage,
    decode_replied_message,
    encode_replied_message,
)
from custom_messages.contracts.task_v1 import Task, TaskQuery
from custom_messages.wire.authority_bindings import (
    GATEWAY_ISSUER_ROLE,
    SCHEDULER_ISSUER_ROLE,
)

logger = logging.getLogger(__name__)

PRIVATE_CREATE = "private.create"
PRIVATE_READ = "private.read"
PRIVATE_UPDATE = "private.update"
PRIVATE_DELETE = "private.delete"
PRIVATE_ACTIONS = frozenset({PRIVATE_CREATE, PRIVATE_READ, PRIVATE_UPDATE, PRIVATE_DELETE})

RESOURCE_ACCESS_PROPOSAL = "AccessProposal"
RESOURCE_CONVERSATION = "Conversation"
# A memory review job: made for one person (its source's canonical_user_id)
# and holding that person's conversation turns or memory facts.
RESOURCE_MEMORY_REVIEW = "MemoryReview"
RESOURCE_OBJECTIVE = "Objective"
RESOURCE_SCHEDULE = "Schedule"
RESOURCE_TASK = "Task"
RESOURCE_USER_MEMORY = "UserMemory"
RESOURCE_TEAM_MEMORY = "TeamMemory"
RESOURCE_FILE_PATH = "FilePath"
# Knowledge base (``knowledge_base``): a person's own pages, the team's pages,
# and a team change proposed from a person's work (private to that person
# until the curator or the person publishes it).
RESOURCE_KNOWLEDGE_PERSONAL_PAGE = "KnowledgePersonalPage"
RESOURCE_KNOWLEDGE_TEAM_PAGE = "KnowledgeTeamPage"
RESOURCE_KNOWLEDGE_CONTRIBUTION = "KnowledgeContribution"
WORKSPACE_FILE_READ = "tool.file.read"  # the gateway's workspace browser
# Memory and knowledge pages are created through this check; other records
# are created by trusted code for the signed-in or verified person.
_CREATABLE = frozenset(
    {RESOURCE_USER_MEMORY, RESOURCE_TEAM_MEMORY, RESOURCE_KNOWLEDGE_PERSONAL_PAGE, RESOURCE_KNOWLEDGE_TEAM_PAGE}
)
# The kinds of message a signed context can be bound to (``task_request_access``,
# ``sent_files_access``); an id of one kind never equals an id of another.
_REQUEST_MESSAGE = "request"
_ANSWER_MESSAGE = "question_answer"
# Reason when a non-permit signed context names no ``root_task_id``
# (``task_request_access``, ``scheduler_request_access``).
CONTEXT_NAMES_NO_TASK = "context_names_no_task"
# Top-level gateway ``Task`` fields covered by ``request_context_id`` or structural
# identity; every other field on ``Task`` is runtime-only and refused at top-level
# gateway admission so a replayed context with identical text cannot smuggle
# model-visible state such as ``task_plan`` or ``execution_digest``.
_ALLOWED_REQUEST_FIELDS = frozenset(
    {
        "message_class",
        "task_id",
        "parent_task_id",
        "task_type",
        "problem_statement",
        "attachments",
        "replied_message",
        "knowledge_view",
        "referenced_conversations",
    }
)
REQUEST_RUNTIME_ONLY_FIELDS: tuple[str, ...] = tuple(
    name for name in Task.model_fields if name not in _ALLOWED_REQUEST_FIELDS
)
# ``escalation_result_files_access``'s reason for work for no person; the
# worker's log explains it (``custom_agents.sent_files_runtime``).
WORK_FOR_A_PERSON_REQUIRED = "work_for_a_person_required"


@dataclass(frozen=True)
class OwnershipDecision:
    allowed: bool
    reason: str


def private_access(
    *,
    person_id: str | None,
    owner_id: str | None,
    resource_type: str,
    resource_id: str = "",
    action: str = PRIVATE_READ,
    team_id: str | None = None,
    roles: Iterable[str] = (),
) -> OwnershipDecision:
    """Whether a person may act on one private record.

    ``team_id`` and ``roles`` are the person's current team and roles; they
    matter only for team memory and workspace browsing. Denials are logged
    with the record id.
    """

    role_set = normalized_roles(roles)
    # Owners are administrators too (access_control.people).
    administrator = is_administrator(role_set)
    if action == WORKSPACE_FILE_READ and resource_type == RESOURCE_FILE_PATH:
        return _workspace_read(person_id, team_id, role_set, administrator, resource_id)
    if action not in PRIVATE_ACTIONS:
        return _denied("unknown_private_action", person_id, resource_type, resource_id, action)
    if action == PRIVATE_CREATE and resource_type not in _CREATABLE:
        return _denied("private_create_resource_unsupported", person_id, resource_type, resource_id, action)
    if resource_type == RESOURCE_TEAM_MEMORY:
        member = bool(person_id and team_id and role_set)
        if member and action == PRIVATE_READ:
            return OwnershipDecision(True, "same_team_member")
        if member and administrator:
            return OwnershipDecision(True, "team_admin")
        return _denied(
            "team_admin_required" if member else "same_team_member_required",
            person_id,
            resource_type,
            resource_id,
            action,
        )
    if resource_type == RESOURCE_KNOWLEDGE_TEAM_PAGE:
        return _team_knowledge(person_id, team_id, role_set, resource_id, action)
    if person_id and owner_id and person_id == owner_id:
        return OwnershipDecision(True, "resource_owner")
    return _denied("resource_owner_required", person_id, resource_type, resource_id, action)


def _team_knowledge(
    person_id: str | None, team_id: str | None, role_set: frozenset[str], resource_id: str, action: str
) -> OwnershipDecision:
    """Team knowledge pages: every member reads and edits them (owner's decision 2026-10-10).

    Nobody deletes a team page; archiving is an edit and keeps every revision.
    """

    if not (person_id and team_id and role_set):
        return _denied("same_team_member_required", person_id, RESOURCE_KNOWLEDGE_TEAM_PAGE, resource_id, action)
    if action == PRIVATE_DELETE:
        return _denied("team_knowledge_never_deleted", person_id, RESOURCE_KNOWLEDGE_TEAM_PAGE, resource_id, action)
    return OwnershipDecision(True, "same_team_member")


def conversation_continuation(
    *, person_id: str | None, owner_id: str | None, conversation_id: str
) -> OwnershipDecision:
    """Whether a new task may continue an existing conversation.

    A task that continues a conversation adds its turn to it, and the earlier
    turns are shown to its model (``custom_agents.context_engine``). So only the
    person the conversation belongs to continues it, and work for no person
    continues only a conversation that belongs to nobody: a missing person and
    a person are different in both directions. Unlike ``private_access``, two
    missing ones match, because system work keeps its own conversations.
    ``person_id`` is whom the task verifiably works for; ``owner_id`` is the
    conversation's recorded owner.
    """

    return _conversation_person(person_id, owner_id, conversation_id, PRIVATE_UPDATE)


def conversation_files_access(
    *, person_id: str | None, owner_id: str | None, conversation_id: str
) -> OwnershipDecision:
    """Whether a task may list and open the files earlier turns of its conversation received.

    The same rule as ``conversation_continuation``: those files are part of the
    conversation's history, so only a task working for the conversation's
    person sees them, and work for no person only those of an ownerless
    conversation. ``person_id`` is whom the task verifiably works for
    (``TaskInfo.owner_person_id``, decided at admission from its signed
    context); ``owner_id`` is the conversation's recorded owner. The caller
    (``custom_agents.conversation_attachments``) asks only for the task's own
    conversation.
    """

    return _conversation_person(person_id, owner_id, conversation_id, PRIVATE_READ)


def sent_files_access(
    *,
    sender: TaskContextV1 | None,
    task_id: str,
    conversation_id: str | None,
    person_id: str | None,
    message_context_id: str,
    message_conversation_id: str | None = None,
) -> OwnershipDecision:
    """Whether the gateway vouches for the files on a message a person sent to one task.

    Uploads are the person's private records, and the agent side cannot read
    the gateway's upload records, so it keeps a message's files only when the
    gateway vouches that it sent exactly those files with this message, for
    this task: ``sender`` is the message's own verified gateway authority token
    (None when missing, forged or expired). It must be signed by a gateway host
    certificate (never a scheduler certificate), name the person the task
    verifiably works for (``person_id``, decided at admission), bind
    ``root_task_id`` to ``task_id``, match the task's admitted conversation
    (``message_conversation_id == conversation_id`` since protocol 1 authority
    tokens carry no conversation field, C05), and have ``context_id`` equal to
    the digest derived from the message and its files (``request_context_id``
    or ``answer_context_id``).
    """

    sender_is_gateway = (
        sender is not None
        and sender.issuer == GATEWAY_ISSUER_ROLE
        and (not sender.issuer_roles or GATEWAY_ISSUER_ROLE in sender.issuer_roles)
        and sender.schedule_id is None
    )
    sender_conversation = (
        sender.conversation_id
        if (sender is not None and sender.conversation_id is not None)
        else message_conversation_id
    )
    if sender is None:
        reason = "gateway_context_required"
    elif not sender_is_gateway:
        reason = "sender_not_gateway"
    elif _person(sender.person_id) != _person(person_id):
        reason = "another_person"
    elif not task_id or not sender.root_task_id or sender.root_task_id != task_id:
        reason = "another_task"
    elif not conversation_id or not sender_conversation or sender_conversation != conversation_id:
        reason = "another_conversation"
    elif sender.context_id != message_context_id:
        reason = "context_not_for_message"
    else:
        return OwnershipDecision(True, "sent_by_gateway_for_task")
    return _denied(reason, person_id, RESOURCE_CONVERSATION, conversation_id or "", PRIVATE_UPDATE)


def _unexpected_request_fields(task: Task) -> tuple[str, ...]:
    """Return runtime-only ``Task`` fields populated on a top-level gateway request."""

    found: list[str] = []
    for name in REQUEST_RUNTIME_ONLY_FIELDS:
        field_info = Task.model_fields.get(name)
        default = field_info.get_default(call_default_factory=True) if field_info is not None else None
        if default is PydanticUndefined:
            default = None
        value = getattr(task, name, default)
        if value != default:
            found.append(name)
    return tuple(found)


def task_request_access(
    *,
    sender: TaskContextV1 | None,
    task: Task,
    conversation_id: str | None,
    message_context_id: str | None = None,
) -> OwnershipDecision:
    """Whether the gateway vouches for a new top-level request ``task``.

    ``sender`` is the request's verified protocol 1 authority token
    (``resolve_task_identity``). It must be signed by a gateway host
    certificate (never a scheduler certificate, and with no ``schedule_id``),
    bind ``root_task_id`` to ``task.task_id``, carry ``context_id`` equal to
    ``message_context_id`` (default ``request_context_id(task, conversation_id=conversation_id)``),
    and carry no populated runtime-only ``Task`` fields (``REQUEST_RUNTIME_ONLY_FIELDS``).
    Protocol 1 authority tokens carry no ``conversation_id`` field, so the digest
    binds ``conversation_id`` directly and ``sender.conversation_id`` is also
    checked whenever set; conversation ownership is additionally checked by
    ``conversation_continuation``.
    """

    sender_is_gateway = (
        sender is not None
        and sender.issuer == GATEWAY_ISSUER_ROLE
        and (not sender.issuer_roles or GATEWAY_ISSUER_ROLE in sender.issuer_roles)
        and sender.schedule_id is None
    )
    expected_context_id = (
        message_context_id
        if message_context_id is not None
        else request_context_id(task, conversation_id=conversation_id)
    )
    if sender is None:
        reason = "gateway_context_required"
    elif not sender_is_gateway:
        reason = "sender_not_gateway"
    elif not _optional_id(sender.root_task_id):
        reason = CONTEXT_NAMES_NO_TASK
    elif not _optional_id(task.task_id) or sender.root_task_id != task.task_id:
        reason = "another_task"
    elif sender.conversation_id is not None and _optional_id(sender.conversation_id) != _optional_id(conversation_id):
        reason = "another_conversation"
    elif not _optional_id(expected_context_id) or sender.context_id != expected_context_id:
        reason = "context_not_for_message"
    elif _unexpected_request_fields(task):
        reason = "unexpected_request_fields"
    else:
        return OwnershipDecision(True, "sent_by_gateway_for_task")
    return _denied(
        reason,
        _person(sender.person_id) if sender is not None else None,
        RESOURCE_TASK,
        task.task_id,
        PRIVATE_UPDATE,
    )


def scheduler_request_access(
    *,
    sender: TaskContextV1 | None,
    task_id: str,
    conversation_id: str | None,
    from_permit: bool = False,
) -> OwnershipDecision:
    """Whether a scheduler-issued identity may start a new top-level task.

    Every ``svc.scheduler``-signed per-run token (``from_permit=False``) must
    be signed by a scheduler host certificate and bind ``root_task_id`` to
    ``task_id`` (matching ``team_services.scheduler``'s claimed occurrence
    binding). Permit-backed scheduled runs (``ScheduleRunIdentityV1``,
    ``from_permit=True``) are in-process only on release/0.10 (``verify_frame``
    refuses bare schedule permits on the wire) and cannot bind per-task ids;
    they must still carry a ``schedule_id``, match ``conversation_id`` with the
    run payload, and match ``task_id`` if ``root_task_id`` is populated.
    """

    sender_is_scheduler = (
        sender is not None
        and sender.issuer == SCHEDULER_ISSUER_ROLE
        and (not sender.issuer_roles or SCHEDULER_ISSUER_ROLE in sender.issuer_roles)
    )
    if sender is None:
        reason = "scheduler_context_required"
    elif not sender_is_scheduler:
        reason = "sender_not_scheduler"
    elif not _optional_id(task_id):
        reason = "another_task"
    elif from_permit and not _optional_id(sender.schedule_id):
        reason = "schedule_id_required"
    elif not from_permit and not _optional_id(sender.root_task_id):
        reason = CONTEXT_NAMES_NO_TASK
    elif sender.root_task_id is not None and sender.root_task_id != task_id:
        reason = "another_task"
    elif (from_permit or sender.conversation_id is not None) and _optional_id(
        sender.conversation_id
    ) != _optional_id(conversation_id):
        reason = "another_conversation"
    else:
        return OwnershipDecision(
            True,
            "scheduled_run_permit" if from_permit else "signed_by_scheduler_for_task",
        )
    return _denied(
        reason,
        _person(sender.person_id) if sender is not None else None,
        RESOURCE_TASK,
        task_id,
        PRIVATE_UPDATE,
    )


def request_files_access(
    *, person_id: str | None, request_person_id: str | None, request_task_id: str
) -> OwnershipDecision:
    """Whether work done for a request may use the request's files: read, keep and pass them on.

    A plan step, an isolated recovery task, or work the team lead does for a
    worker's escalation runs for a request (found only through the task
    manager's links, ``custom_agents.conversation_attachments.linked_request``).
    The request's files and the files sent to that work are the request's
    person's private records, so the work shares them only when it works for
    that same person (``person_id``, its own verified person recorded at
    admission; ``request_person_id``, the request's). As in
    ``named_task_access``, work for no person shares only with a request for
    no person: a missing person and a person differ in both directions.
    """

    person = _person(person_id)
    owner = _person(request_person_id)
    if person == owner:
        return OwnershipDecision(True, "same_person_request" if person else "no_person_request")
    return _denied("same_person_request_required", person, RESOURCE_TASK, request_task_id, PRIVATE_READ)


def escalation_result_files_access(*, person_id: str | None, task_id: str) -> OwnershipDecision:
    """Whether a worker's task keeps the files the team lead's result for its escalation brought.

    Those files came with people's answers to the escalation's questions, and
    the lead carries only answers the gateway vouched for the escalation's
    person (``sent_files_access``). An escalation from work for a person
    carries that person's signed context, so the files are that person's own
    and stay with the work (``person_id``, whom the waiting task verifiably
    works for). Work for no person keeps none: the lead re-signs its
    escalation for the maintenance schedule's owner, an administrator
    (``custom_agents.task_context_runtime.sign_system_escalation``), so the
    files are that administrator's, while the run's conversation belongs to
    nobody (later runs for no person would list and open them) and its home
    folder, ``workspaces/agents``, is readable by every person's work.
    """

    if _person(person_id):
        return OwnershipDecision(True, "work_for_a_person")
    return _denied(WORK_FOR_A_PERSON_REQUIRED, None, RESOURCE_TASK, task_id, PRIVATE_UPDATE)


def _vouched_replied_message(replied: RepliedMessage | None) -> dict[str, Any] | None:
    """Canonical JSON of ``replied`` via the shared wire encode/decode pair."""

    decoded = decode_replied_message(encode_replied_message(replied))
    return decoded.model_dump(mode="json") if decoded is not None else None


def _vouched_knowledge_view(view: KnowledgeView | None) -> dict[str, Any] | None:
    """Canonical JSON of ``view`` via ``encode_knowledge_view`` (raises on invalid input)."""

    return encode_knowledge_view(view)


def _vouched_referenced_conversations(
    references: Sequence[ConversationReferenceV1] | None,
) -> list[dict[str, str]] | None:
    """Canonical JSON list of ``references`` via ``encode_referenced_conversations`` (None when empty)."""

    return encode_referenced_conversations(references)


def request_context_id(task: Task, *, conversation_id: str | None = None) -> str:
    """The id of the signed context the gateway issues for the new request ``task`` (``task_request_access``, ``sent_files_access``).

    Names the request by ``task.task_id`` and digests its text
    (``problem_statement``), canonical ``replied_message`` (via the shared wire
    encode/decode pair), optional canonical ``knowledge_view`` (included only when
    present so requests without one keep the exact pre-1.4 digest), optional
    canonical ``referenced_conversations`` (included only when non-empty so
    requests without references keep the exact pre-1.7 digest),
    ``conversation_id`` (``work.conversation_id``), and file records as the gateway
    sent them. A context reused on another task id or conversation, or on the same
    task id with altered text, replied message, knowledge view, referenced
    conversations, or files, never matches.
    """

    extra: dict[str, Any] = {
        "text": str(task.problem_statement or ""),
        "replied_message": _vouched_replied_message(task.replied_message),
        "conversation_id": _optional_id(conversation_id),
    }
    vouched_view = _vouched_knowledge_view(task.knowledge_view)
    if vouched_view is not None:
        extra["knowledge_view"] = vouched_view
    vouched_refs = _vouched_referenced_conversations(task.referenced_conversations)
    if vouched_refs is not None:
        extra["referenced_conversations"] = vouched_refs
    return _message_context_id(
        _REQUEST_MESSAGE,
        task.task_id,
        task.attachments,
        extra=extra,
    )


def answer_context_id(answer: TaskQuery) -> str:
    """The id of the signed context the gateway issues for a person's answer to a question (``sent_files_access``).

    It names the message by the question it answers (``task_query_id``): the
    gateway sends at most one answer per question
    (``GatewayPendingQuestions.claim_answer``), and a resend of that answer
    carries the same id and files. Covers canonical ``knowledge_view`` and
    ``referenced_conversations`` only when present so answers without them keep
    their exact prior digest.
    """

    extra_fields: dict[str, Any] = {}
    vouched_view = _vouched_knowledge_view(answer.knowledge_view)
    if vouched_view is not None:
        extra_fields["knowledge_view"] = vouched_view
    vouched_refs = _vouched_referenced_conversations(answer.referenced_conversations)
    if vouched_refs is not None:
        extra_fields["referenced_conversations"] = vouched_refs
    extra = extra_fields or None
    return _message_context_id(_ANSWER_MESSAGE, answer.task_query_id, answer.attachments, extra=extra)


_HEX_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")


def _normalized_attachment_sha256(raw: str) -> str:
    cleaned = str(raw or "").strip()
    if _HEX_SHA256.fullmatch(cleaned):
        return base64.urlsafe_b64encode(bytes.fromhex(cleaned)).rstrip(b"=").decode("ascii")
    return cleaned


def _vouched_attachment_fields(attachment: UserTaskAttachment) -> dict[str, Any]:
    """Fields that identify a vouched file and its bytes across protocol 1 wire encoding."""
    return {
        "attachment_id": attachment.attachment_id,
        "filename": attachment.filename,
        "content_type": attachment.content_type,
        "kind": attachment.kind,
        "size_bytes": attachment.size_bytes,
        "sha256": _normalized_attachment_sha256(attachment.sha256),
        "caption": attachment.caption,
        "storage_refs": [ref.model_dump(mode="json") for ref in attachment.storage_refs],
    }


def _message_context_id(
    kind: str,
    message_key: str,
    attachments: Sequence[UserTaskAttachment],
    *,
    extra: dict[str, Any] | None = None,
) -> str:
    # Canonical JSON of what the message is and every wire-preserved identifying
    # field of each file record, in order; 80 characters, inside TaskContextV1.context_id's 120.
    payload: dict[str, Any] = {
        "kind": kind,
        "key": message_key,
        "files": [_vouched_attachment_fields(a) for a in attachments],
    }
    if extra is not None:
        payload.update(extra)
    material = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    )
    return f"{MESSAGE_CONTEXT_ID_PREFIX}_{hashlib.sha256(material.encode('utf-8')).hexdigest()}"


def _person(person_id: str | None) -> str | None:
    return str(person_id or "").strip() or None


def _optional_id(value: str | None) -> str | None:
    return value if value and value.strip() else None


def access_proposal_access(
    *, person_id: str | None, owner_id: str | None, proposal_id: str
) -> OwnershipDecision:
    """Whether a task may read the status of one access proposal.

    Proposals belong to the person whose work submitted them (``owner_id``),
    so a task reads only proposals from the same person's work, and work for
    no person reads only proposals from work for no person: a missing person
    and a person differ in both directions.
    """

    person = _person(person_id)
    owner = _person(owner_id)
    if person == owner:
        return OwnershipDecision(True, "same_person_proposal" if person else "no_person_proposal")
    return _denied("same_person_proposal_required", person, RESOURCE_ACCESS_PROPOSAL, proposal_id, PRIVATE_READ)


def _conversation_person(
    person_id: str | None, owner_id: str | None, conversation_id: str, action: str
) -> OwnershipDecision:
    person = _person(person_id)
    owner = _person(owner_id)
    if person == owner:
        return OwnershipDecision(True, "conversation_owner" if person else "no_person_conversation")
    return _denied("conversation_owner_required", person, RESOURCE_CONVERSATION, conversation_id, action)


def objective_access(
    *,
    person_id: str | None,
    owner_id: str | None,
    objective_id: str,
    action: str = PRIVATE_READ,
    roles: Iterable[str] = (),
) -> OwnershipDecision:
    """Whether a team lead task may read or change one Objective.

    ``person_id`` and ``roles`` are whom the task verifiably works for (None
    for work for no person); ``owner_id`` is the Objective's recorded owner,
    set from the source task's person when it was created. The person's own
    Objectives are theirs to read and change. An Objective with no owner is
    the team's: every task reads it, and work for no person or for an
    administrator changes it (owner's decision 2026-10-16, like team memory).
    Another person's Objective is out of view. The listing query in
    ``storage.objective_repository`` (``ObjectiveView``) applies the same
    reading rule.
    """

    person = str(person_id or "").strip() or None
    owner = str(owner_id or "").strip() or None
    if action not in PRIVATE_ACTIONS:
        return _denied("unknown_private_action", person, RESOURCE_OBJECTIVE, objective_id, action)
    if owner is None:
        if action == PRIVATE_READ:
            return OwnershipDecision(True, "team_objective")
        if person is None:
            return OwnershipDecision(True, "team_objective_system_work")
        if is_administrator(normalized_roles(roles)):
            return OwnershipDecision(True, "team_objective_admin")
        return _denied("team_objective_admin_required", person, RESOURCE_OBJECTIVE, objective_id, action)
    if person == owner:
        return OwnershipDecision(True, "resource_owner")
    return _denied("resource_owner_required", person, RESOURCE_OBJECTIVE, objective_id, action)


def named_task_access(
    *, person_id: str | None, owner_id: str | None, task_id: str, action: str = PRIVATE_UPDATE
) -> OwnershipDecision:
    """Whether a task may name another task, to read it (``PRIVATE_READ``) or as a source of work.

    An Objective made from a task belongs to that task's person, and a task
    continuing an Objective works for its source task's person, so a task may
    name only a task that works for the same person; reading a task's records
    follows the same rule. As in ``conversation_continuation``, work for no
    person may name only a task for no person: a missing person and a person
    differ in both directions. ``owner_id`` is the named task's person,
    recorded at admission.
    """

    person = str(person_id or "").strip() or None
    owner = str(owner_id or "").strip() or None
    if person == owner:
        return OwnershipDecision(True, "same_person_task" if person else "no_person_task")
    return _denied("same_person_task_required", person, RESOURCE_TASK, task_id, action)


def system_work_schedule_access(
    *,
    agent_role: str,
    signed_schedule_id: str | None,
    schedule_id: str,
    system_managed: bool,
    action: str = PRIVATE_READ,
) -> OwnershipDecision:
    """Whether system work may read, or record the run of, one schedule.

    Only for a task that works for no person (the caller checks that from the
    verified signed context): a built-in system agent (``agent_role``, from
    its own settings) may read the schedule its signed context names
    (``signed_schedule_id``) and update its run record, when the runtime
    manages that schedule. Nothing else: people's schedules are private, and
    changing a system schedule needs a person (``custom_agents.system_schedule_changes``).
    """

    if agent_role != AGENT_ROLE_SYSTEM:
        reason = "system_agent_required"
    elif action not in {PRIVATE_READ, PRIVATE_UPDATE}:
        reason = "read_or_record_only"
    elif not signed_schedule_id or schedule_id != signed_schedule_id:
        reason = "signed_schedule_only"
    elif not system_managed:
        reason = "system_schedule_required"
    else:
        return OwnershipDecision(True, "signed_system_schedule")
    return _denied(reason, None, RESOURCE_SCHEDULE, schedule_id, action)


def _workspace_read(
    person_id: str | None, team_id: str | None, role_set: frozenset[str], administrator: bool, resource_id: str
) -> OwnershipDecision:
    """The workspace browser: every member sees their own folder and ``team/``; administrators also ``agents/``.

    ``resource_id`` is ``workspace/<path below workspaces/>``. The browser
    also refuses other people's folders by path; this is the rule it asks.
    """

    from ua_kernel.instance_layout import TEAM_DIRNAME, USERS_DIRNAME, person_folder_name

    if not (person_id and team_id and role_set):
        return _denied("team_member_required", person_id, RESOURCE_FILE_PATH, resource_id, WORKSPACE_FILE_READ)
    raw_path = resource_id.removeprefix("workspace/")
    if "\x00" in raw_path or "\\" in raw_path:
        return _denied("invalid_workspace_path", person_id, RESOURCE_FILE_PATH, resource_id, WORKSPACE_FILE_READ)
    raw_segments = raw_path.split("/")
    if any(part == ".." for part in raw_segments):
        return _denied("invalid_workspace_path", person_id, RESOURCE_FILE_PATH, resource_id, WORKSPACE_FILE_READ)
    parts = [part for part in raw_segments if part not in {"", "."}]
    own = [USERS_DIRNAME, person_folder_name(person_id)]
    if parts[:2] == own or parts in ([], [USERS_DIRNAME]):
        return OwnershipDecision(True, "own_workspace_folder")
    if parts[:1] == [TEAM_DIRNAME]:
        return OwnershipDecision(True, "team_workspace_folder")
    if administrator and parts[:1] != [USERS_DIRNAME]:
        return OwnershipDecision(True, "team_admin_workspace_read")
    return _denied("own_folder_only", person_id, RESOURCE_FILE_PATH, resource_id, WORKSPACE_FILE_READ)


def _denied(reason: str, person_id: str | None, resource_type: str, resource_id: str, action: str) -> OwnershipDecision:
    logger.info(
        "Private record access refused. event=private_access_refused reason=%s person_id=%s "
        "resource_type=%s resource_id=%s action=%s",
        reason,
        person_id,
        resource_type,
        resource_id,
        action,
    )
    return OwnershipDecision(False, reason)


__all__ = [
    "CONTEXT_NAMES_NO_TASK",
    "OwnershipDecision",
    "PRIVATE_ACTIONS",
    "PRIVATE_CREATE",
    "PRIVATE_DELETE",
    "PRIVATE_READ",
    "PRIVATE_UPDATE",
    "REQUEST_RUNTIME_ONLY_FIELDS",
    "RESOURCE_ACCESS_PROPOSAL",
    "RESOURCE_CONVERSATION",
    "RESOURCE_FILE_PATH",
    "RESOURCE_KNOWLEDGE_CONTRIBUTION",
    "RESOURCE_KNOWLEDGE_PERSONAL_PAGE",
    "RESOURCE_KNOWLEDGE_TEAM_PAGE",
    "RESOURCE_MEMORY_REVIEW",
    "RESOURCE_OBJECTIVE",
    "RESOURCE_SCHEDULE",
    "RESOURCE_TASK",
    "RESOURCE_TEAM_MEMORY",
    "RESOURCE_USER_MEMORY",
    "WORKSPACE_FILE_READ",
    "WORK_FOR_A_PERSON_REQUIRED",
    "access_proposal_access",
    "answer_context_id",
    "conversation_continuation",
    "conversation_files_access",
    "escalation_result_files_access",
    "named_task_access",
    "objective_access",
    "private_access",
    "request_context_id",
    "request_files_access",
    "scheduler_request_access",
    "sent_files_access",
    "system_work_schedule_access",
    "task_request_access",
]

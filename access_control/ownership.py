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

Whether a new top-level request is admitted as a person's work is decided by
``task_request_access`` (for gateway-issued contexts) and
``scheduler_request_access`` (for scheduler-issued contexts and schedule
permits). For a gateway-signed top-level request, the gateway must vouch that
it sent that exact request (``root_task_id == task.task_id``, matching
``conversation_id``, allowing both ``None`` before a conversation exists, and
``context_id`` equal to ``request_context_id(task)`` or
``automation_context_id(message)``). ``request_context_id`` digests
``task_id``, ``problem_statement``, ``replied_message`` and ``attachments``;
non-user-input fields on a top-level gateway ``Task`` (such as ``task_plan``
or ``execution_digest``) are refused at admission instead of hashed. For a
manager-signed scheduler context, ``scheduler_request_access`` requires
``root_task_id == task.task_id`` and matching ``conversation_id``; permit-backed
worker schedule runs (``ScheduleRunIdentityV1``, ``from_permit=True``) are the
one documented exception because a permit is signed once per schedule and
cannot bind per-task ids. A permit run's ``conversation_id`` is not covered by
the permit signature, so ``scheduler_request_access`` only checks consistency
between the run payload and message metadata; a permit's real limits are the
live schedule check, the active owner check in ``resolve_task_identity``, and
the person-ownership check on the conversation (``conversation_continuation``),
so a stolen permit can start top-level tasks as the schedule's owner in any of
that owner's conversations or with no conversation.

On TeamLead, a parented task (``parent_task_id is not None``) carrying a
signed context or schedule run is strictly verified and matched against
TeamLead's admitted parent record (or worker-claimed scheduled run record, or
a bound manager-signed maintenance system-work context with
``root_task_id == parent_task_id`` whose parent run is also on record in
TeamLead's task/conversation store or ``worker_records`` before re-signing —
never permit-only).
Worker-side parent checks and agent-to-agent delegation authentication remain
outside this boundary: workers accept subtasks carrying a valid signed context
unchanged from the parent and rely on ``resolve_task_identity`` and
``AccessService`` scoping rather than checking parent-task lineage on the
worker.

Which files become a task's and its conversation's in the first place is
decided by ``sent_files_access``, and whether a top-level task accepts a
proactive guidance message at all (with or without files) is decided by
``task_guidance_access``: the gateway must vouch that it sent that exact
message for that task, in that conversation, for that person, with a signed
context bound to that one message (``request_context_id``,
``automation_context_id``, ``steering_context_id``, ``answer_context_id``; see
their docstrings for why a context another agent process holds or overheard
cannot pass). Work done for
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

import hashlib
import json
import logging
from dataclasses import dataclass
from typing import Iterable, Sequence

from access_control.entities import AGENT_ROLE_SYSTEM
from access_control.identity import ISSUER_GATEWAY, ISSUER_SCHEDULER
from access_control.people import is_administrator, normalized_roles
from custom_messages.contracts.access_v2 import MESSAGE_CONTEXT_ID_PREFIX, TaskContextV1
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.schedule_v1 import AutomationMessage
from custom_messages.contracts.task_v1 import Task, TaskQuery, TaskSteering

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
# ``sent_files_access``, ``task_guidance_access``); an id of one kind never
# equals an id of another.
_REQUEST_MESSAGE = "request"
_AUTOMATION_MESSAGE = "automation"
_STEERING_MESSAGE = "steering"
_ANSWER_MESSAGE = "question_answer"
# Reason when a non-permit signed context names no ``root_task_id``
# (``task_request_access``, ``scheduler_request_access``, ``sent_files_access``,
# ``task_guidance_access``). For a gateway request this happens when an older
# gateway did not bind ``root_task_id``, or when a context from a non-task
# message (such as a status check or control instruction) is replayed.
CONTEXT_NAMES_NO_TASK = "context_names_no_task"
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


def _gateway_vouched_message_reason(
    *,
    sender: TaskContextV1 | None,
    task_id: str | None,
    conversation_id: str | None,
    message_context_id: str,
    check_person: bool = False,
    person_id: str | None = None,
    allow_no_conversation: bool = False,
) -> str | None:
    if sender is None:
        return "gateway_context_required"
    if sender.issuer != ISSUER_GATEWAY:
        return "sender_not_gateway"
    if check_person and _person(sender.person_id) != _person(person_id):
        return "another_person"
    if not sender.root_task_id:
        return CONTEXT_NAMES_NO_TASK
    if not task_id or sender.root_task_id != task_id:
        return "another_task"
    if (
        _optional_id(sender.conversation_id) != _optional_id(conversation_id)
        if allow_no_conversation
        else (not _optional_id(conversation_id) or sender.conversation_id != conversation_id)
    ):
        return "another_conversation"
    if sender.context_id != message_context_id:
        return "context_not_for_message"
    return None


def _gateway_vouched_message_access(
    *,
    sender: TaskContextV1 | None,
    task_id: str,
    conversation_id: str | None,
    person_id: str | None,
    message_context_id: str,
    resource_type: str,
    resource_id: str,
    allow_no_conversation: bool = False,
) -> OwnershipDecision:
    reason = _gateway_vouched_message_reason(
        sender=sender,
        task_id=task_id,
        conversation_id=conversation_id,
        message_context_id=message_context_id,
        check_person=True,
        person_id=person_id,
        allow_no_conversation=allow_no_conversation,
    )
    if reason is None:
        return OwnershipDecision(True, "sent_by_gateway_for_task")
    return _denied(reason, person_id, resource_type, resource_id, PRIVATE_UPDATE)


def sent_files_access(
    *,
    sender: TaskContextV1 | None,
    task_id: str,
    conversation_id: str | None,
    person_id: str | None,
    message_context_id: str,
    allow_no_conversation: bool = False,
) -> OwnershipDecision:
    """Whether the gateway vouches for the files on a message a person sent to one task.

    Uploads are the person's private records, and the agent side cannot read
    the gateway's upload records, so it keeps a message's files only when the
    gateway vouches that it sent exactly those files with this message, for
    this task: ``sender`` is the message's own signed context, already
    verified by the caller (None when missing, forged or expired). It must be
    the gateway's, name the person the task verifiably works for
    (``person_id``, decided at admission), name the task as ``root_task_id``,
    name its conversation, and have the id the caller derived from the
    message as it arrived (``message_context_id``: ``request_context_id``,
    ``steering_context_id`` or ``answer_context_id``). The gateway signs
    ``root_task_id`` and ``conversation_id``, and an id derived the same way,
    on a new request's context, on the context of each guidance message it
    sends to that request (with or without files), and on the context of each
    answer to a question, which names the task that asked: the request, a plan
    step or isolated recovery task of it, or the team lead's record of a
    worker's escalation (``assistant_gateway.application.request_context``,
    ``assistant_gateway.application.clarification``). A gateway context that
    names no task is refused as ``CONTEXT_NAMES_NO_TASK`` rather than
    ``another_task``, because the gateway never signs one for a request,
    guidance or answer message: on a request it is the context a gateway from
    before this rule signed, for a request still queued when the instance was
    updated, whose files the person must send again. Guidance messages are
    signed again each time they are sent, and that gateway sent no files with
    answers to questions, so on those it is a context taken from another
    message, such as the gateway's status check. This rule decides only
    whether the gateway vouches for the files; which tasks then keep them is
    the agent runtime's decision (``custom_agents.sent_files_runtime``).

    Why the id: other agent processes hold or see valid gateway contexts for
    the task. Delegation copies the request's admitted context into every
    subtask, and guidance and answers travel on the operational subject that
    every agent process of the team receives, so any of them can see each
    guidance's context. Signed contexts are bearer proofs, so a process
    could send one again with other files or text. The id names one message
    (the request's task id, or the key the lead deduplicates guidance and
    answers on) and digests its payload (its file records, and for guidance
    its text and replied message as well) exactly as the gateway sent them. A
    context reused on another message, or with changed text, replied message
    or files, has the wrong id. Sent again on the same message, it carries
    only what the gateway sent for the task, and recording it again adds
    nothing. A request's own context has a request id, so a worker's copy
    never passes for a guidance or an answer.
    """

    return _gateway_vouched_message_access(
        sender=sender,
        task_id=task_id,
        conversation_id=conversation_id,
        person_id=person_id,
        message_context_id=message_context_id,
        resource_type=RESOURCE_CONVERSATION,
        resource_id=conversation_id or "",
        allow_no_conversation=allow_no_conversation,
    )


def task_guidance_access(
    *,
    sender: TaskContextV1 | None,
    task_id: str,
    conversation_id: str | None,
    person_id: str | None,
    message_context_id: str,
) -> OwnershipDecision:
    """Whether the gateway vouches for a guidance message sent to a person's top-level task.

    Applies the same gateway-vouched message check as ``sent_files_access``
    for all top-level proactive guidance (with or without files), logging any
    refusal against the task itself. ``message_context_id`` is
    ``steering_context_id(steering)``, which binds the guidance's key, text,
    replied message and attachments: because guidance travels on
    ``ALL_AGENTS_ROUTE`` and a lead that does not yet hold the task answers
    ``NOT_FOUND`` while the gateway keeps resending, binding the text and
    replied message stops another runtime process from replaying an overheard
    context with altered guidance before the real message is accepted.
    Forwarded guidance from the team lead to delegated workers is outside this
    check.
    """

    return _gateway_vouched_message_access(
        sender=sender,
        task_id=task_id,
        conversation_id=conversation_id,
        person_id=person_id,
        message_context_id=message_context_id,
        resource_type=RESOURCE_TASK,
        resource_id=task_id,
    )


def task_request_access(
    *,
    sender: TaskContextV1 | None,
    task_id: str,
    conversation_id: str | None,
    message_context_id: str,
) -> OwnershipDecision:
    """Whether the gateway vouches for a new top-level request or automation task.

    ``sender`` is the request's own signed context, already verified by the
    caller (signature, expiry and team). It must be issued by the gateway, name
    this exact task as ``root_task_id``, match ``conversation_id`` (both
    ``None`` is allowed for a new request before a conversation exists; ``None``
    vs non-None or mismatched ids are refused), and carry ``context_id`` equal
    to ``message_context_id`` (``request_context_id(task)`` for a ``Task``, or
    ``automation_context_id(message)`` for an ``AutomationMessage``).
    Non-user-input ``Task`` fields (such as ``task_plan`` or
    ``execution_digest``) are refused separately at top-level admission so a
    replayed context with identical text cannot smuggle model-visible state.

    Scope note for parented tasks on TeamLead: parented admission verifies
    that the carried context matches TeamLead's admitted parent record (task
    manager, conversation store, or worker schedule record), not which agent
    process sent the message. Any process holding a request's signed context
    can therefore open parented tasks under that parent for the context's
    lifetime (7 days, including after the parent completes). Late
    ``worker_result`` reports naming an already-archived delegated subtask are
    refused as ``unknown_parent_task`` rather than widening archived-subtask
    lookup.
    """

    if sender is None:
        reason = "gateway_context_required"
    elif sender.issuer != ISSUER_GATEWAY:
        reason = "sender_not_gateway"
    elif not _optional_id(sender.root_task_id):
        reason = CONTEXT_NAMES_NO_TASK
    elif not _optional_id(task_id) or sender.root_task_id != task_id:
        reason = "another_task"
    elif _optional_id(sender.conversation_id) != _optional_id(conversation_id):
        reason = "another_conversation"
    elif not _optional_id(message_context_id) or sender.context_id != message_context_id:
        reason = "context_not_for_message"
    else:
        return OwnershipDecision(True, "sent_by_gateway_for_task")
    return _denied(
        reason,
        _person(sender.person_id) if sender is not None else None,
        RESOURCE_TASK,
        task_id,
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

    Every manager-signed scheduler ``SignedTaskContextV1`` (``from_permit=False``)
    must name ``task_id`` as a non-empty ``root_task_id`` and match
    ``conversation_id`` (both ``None`` is allowed when the task has no
    conversation). Top-level admission additionally requires the receiving
    agent to own that scheduled occurrence in ``worker_records`` (matching
    ``task_id``, ``schedule_id``, and ``agent_id``, or ``prior_worker_agent_id``
    for a worker's redispatched run); the documented exceptions that arrive
    without a ``worker_records`` row are in-process TeamLead worker-pool
    reviews, worker-targeted heartbeat items checked against ``HeartbeatStore``,
    and ownerless (``person_id=None``) maintenance runs dispatched to
    ``InternalImprovementAgent``. Permit-backed scheduled runs
    (``ScheduleRunIdentityV1``, ``from_permit=True``) remain the one documented
    exception to per-task ``root_task_id`` binding: a schedule permit is signed
    once per schedule for 30 days (owner's decision 2026-09-27) and cannot bind
    per-task ids. A permit run's ``conversation_id`` sits outside the permit
    signature, so the comparison with ``conversation_id`` only checks
    consistency between the run payload and message metadata; a permit's real
    limits are the live schedule check, the active owner check in
    ``resolve_task_identity``, the occurrence-ownership check at top-level
    admission, and the person-ownership check on the conversation
    (``conversation_continuation``). The permit must still name its
    ``schedule_id``, and if a ``root_task_id`` is present it must still match
    ``task_id``.
    """

    if sender is None:
        reason = "scheduler_context_required"
    elif sender.issuer != ISSUER_SCHEDULER:
        reason = "sender_not_scheduler"
    elif not _optional_id(task_id):
        reason = "another_task"
    elif from_permit and not _optional_id(sender.schedule_id):
        reason = "schedule_id_required"
    elif not from_permit and not _optional_id(sender.root_task_id):
        reason = CONTEXT_NAMES_NO_TASK
    elif sender.root_task_id is not None and sender.root_task_id != task_id:
        reason = "another_task"
    elif _optional_id(sender.conversation_id) != _optional_id(conversation_id):
        reason = "another_conversation"
    else:
        return OwnershipDecision(
            True,
            "issued_by_schedule_permit" if from_permit else "issued_by_scheduler_for_task",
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


def request_context_id(task: Task) -> str:
    """The id of the signed context the gateway issues for the new request ``task`` (``task_request_access``, ``sent_files_access``).

    It names the request by ``task.task_id`` and digests its text
    (``problem_statement``), ``replied_message`` and file records exactly as
    the gateway sent them, matching ``steering_context_id``. A context reused
    on another task id, or on the same task id with changed text, replied
    message or files, never matches.
    """

    return _message_context_id(
        _REQUEST_MESSAGE,
        task.task_id,
        task.attachments,
        extra={
            "text": task.problem_statement,
            "replied_message": (
                task.replied_message.model_dump(mode="json")
                if task.replied_message is not None
                else None
            ),
        },
    )


def automation_context_id(message: AutomationMessage) -> str:
    """The id of the signed context the gateway issues for one ``AutomationMessage`` (``task_request_access``).

    It names the automation by ``message.automation_id`` under a distinct
    ``automation`` kind and digests the full canonical JSON payload of
    ``message`` (all fields rendered into the model prompt by
    ``custom_agents.automation_prompt_context.build_automation_prompt_context``,
    including ``original_envelope_snapshot``). A context from a ``Task``,
    guidance or answer message, or from another or altered automation payload,
    never matches.
    """

    return _message_context_id(
        _AUTOMATION_MESSAGE,
        message.automation_id,
        (),
        extra={"message": message.model_dump(mode="json")},
    )


def guidance_message_integrity_reason(
    sender: TaskContextV1 | None,
    steering: TaskSteering,
    correlation_id: str | None,
) -> str | None:
    """Why ``steering`` is not an intact gateway-signed guidance message for ``correlation_id``, or None.

    Checks the same gateway issuer, target task, conversation, and
    ``steering_context_id`` bindings as ``task_guidance_access`` (against
    ``steering``'s own fields, without checking task existence or person
    ownership) plus ``steering.idempotency_key == correlation_id``.
    """

    reason = _gateway_vouched_message_reason(
        sender=sender,
        task_id=steering.target_task_id,
        conversation_id=steering.conversation_id,
        message_context_id=steering_context_id(steering),
    )
    if reason is not None:
        return reason
    if not isinstance(correlation_id, str) or not correlation_id.strip() or steering.idempotency_key != correlation_id:
        return "correlation_id_mismatch"
    return None


def guidance_message_intact(
    sender: TaskContextV1 | None,
    steering: TaskSteering,
    correlation_id: str | None,
) -> bool:
    """Whether ``sender`` is an intact gateway context bound to ``steering`` and ``correlation_id``.

    Used by the team lead before signing a ``GuidanceStatusProofV1`` reply so
    genuine gateway-signed refusals (such as ``another_person``,
    ``another_conversation``, ``TARGET_TASK_NOT_FOUND``, ``TARGET_TASK_TERMINAL``,
    or disabled steering) still receive a signed status reply while forged,
    stripped, re-addressed, or tampered copies never obtain a lead signature.
    """

    return guidance_message_integrity_reason(sender, steering, correlation_id) is None


def steering_context_id(steering: TaskSteering) -> str:
    """The id of the signed context the gateway issues for one guidance message (``task_guidance_access``, ``sent_files_access``).

    It names the message by the key the lead deduplicates it on
    (``idempotency_key``, else ``steering_id``) and digests its guidance text,
    replied message and file records; the gateway keeps all of them across
    resends of the same held message, so every resend gets the same id while
    altered text, reply context or files never match an overheard context.
    """

    return _message_context_id(
        _STEERING_MESSAGE,
        steering.idempotency_key or steering.steering_id,
        steering.attachments,
        extra={
            "text": steering.guidance_text,
            "replied_message": (
                steering.replied_message.model_dump(mode="json")
                if steering.replied_message is not None
                else None
            ),
        },
    )


def answer_context_id(answer: TaskQuery) -> str:
    """The id of the signed context the gateway issues for a person's answer to a question (``sent_files_access``).

    It names the message by the question it answers (``task_query_id``): the
    gateway sends at most one answer per question
    (``GatewayPendingQuestions.claim_answer``), and a resend of that answer
    carries the same id and files.
    """

    return _message_context_id(_ANSWER_MESSAGE, answer.task_query_id, answer.attachments)


def _message_context_id(
    kind: str,
    message_key: str,
    attachments: Sequence[UserTaskAttachment],
    *,
    extra: dict[str, object] | None = None,
) -> str:
    # Canonical JSON of what the message is, every field of each file record in
    # order, and any message-kind-specific payload fields; 80 characters,
    # inside TaskContextV1.context_id's 120.
    payload: dict[str, object] = {
        "kind": kind,
        "key": message_key,
        "files": [attachment.model_dump(mode="json") for attachment in attachments],
    }
    if extra:
        payload.update(extra)
    material = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return f"{MESSAGE_CONTEXT_ID_PREFIX}_{hashlib.sha256(material.encode('utf-8')).hexdigest()}"


def _person(person_id: str | None) -> str | None:
    return str(person_id or "").strip() or None


def _optional_id(value: str | None) -> str | None:
    return value if value and value.strip() else None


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

    from runtime_settings.instance_layout import TEAM_DIRNAME, USERS_DIRNAME, person_folder_name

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
    "OwnershipDecision",
    "PRIVATE_ACTIONS",
    "PRIVATE_CREATE",
    "PRIVATE_DELETE",
    "PRIVATE_READ",
    "PRIVATE_UPDATE",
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
    "automation_context_id",
    "conversation_continuation",
    "conversation_files_access",
    "escalation_result_files_access",
    "guidance_message_intact",
    "guidance_message_integrity_reason",
    "named_task_access",
    "objective_access",
    "private_access",
    "request_context_id",
    "request_files_access",
    "scheduler_request_access",
    "sent_files_access",
    "steering_context_id",
    "system_work_schedule_access",
    "task_guidance_access",
    "task_request_access",
]

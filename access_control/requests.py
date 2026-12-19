"""Requests for access, hand-downs by agents, restrictions and revocations.

The access plan's standard flows (section 5.5) F3–F7, on top of the access
service (``access_control.decisions``):

- **An agent asks** (``submit``). When the agent and the person the task works
  for already hold the access, nothing is created. A worker's request is
  handed down at once when the team lead holds an automatic, delegable grant
  covering it, and the person at the root of that grant's chain gets a notice;
  this is trusted code using authority a person gave the team lead, not the
  team lead's model deciding. Everything else waits for a person: the request
  is stored and a review opens in the Inbox. The person must also hold the
  access (agents never exceed their person), so when they do not, the review
  says so and only someone who can give it to both can approve it.
- **A person decides** (``decide``): approve, approve read only, approve for
  this task only, or deny. Approving uses the reviewer's own authority
  (``AccessService.grant_by_person``); a hand-down that waits under an
  "ask me each time" grant is approved in place.
- **An agent hands on access** (``give``), **restricts** it (a block, which
  anyone who could have given the access may add) or **revokes** what its
  agent type handed out. An agent's restriction and revocation reach only the
  request it works on and that request's person (owner's decision
  2026-10-19), like the access agents hand on: a person often has several
  requests open, and one request's turn must not change another's workers.
- **A person blocks** an agent type, an agent or a person from a tool or one
  operation (``block``), and removes a block (``unblock``). A block wins over
  every grant from the next decision on, is recorded in the access store's
  event log, and replaces the old emergency deny (decision D10: immediate and
  audited, no offline signature). Blocking a person also stops every agent
  working for them (agents never exceed their person).

Grants that agents give are recorded under the giver's agent type, because
access goes to agent types and an agent's instance id changes on restart. The
team lead acts under its configured agent type.

The Inbox is reached through ``AccessInbox`` so this module stays free of
gateway and messaging code. Trusted code that shows requests elsewhere (the
access workflows of ``custom_agents.access_workflows``) watches them through
``RequestWatcher``, so this module never imports it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, Protocol

from access_control.decisions import (
    AccessService,
    FolderTargetRefused,
    HandDownBlockedInside,
    HandDownDiskCheck,
    HandDownRefused,
)
from access_control.folders import FOLDER_ROOT_USERS, parent_folder_for_read_check
from access_control.entities import AgentPrincipal, PersonPrincipal, agent_type_id, schedule_subject
from ua_kernel.agent_constants import AGENT_ROLE_TEAM_LEAD, AGENT_ROLE_WORKER
from ua_kernel.person_roles import PERSON_ROLE_ADMIN, PERSON_ROLE_MEMBER, is_administrator
from access_control.standard_grants import is_standard_grant
from access_catalog.catalog import missing_operation
from custom_messages.contracts.access_v2 import (
    TASK_BOUND_LIFETIMES,
    AccessLevel,
    AccessNoticeKind,
    AccessNoticeV1,
    AccessRequestKind,
    AccessRequestStatus,
    AccessRequestV1,
    AccessReviewChoice,
    ChangeProposalV1,
    GrantKind,
    GrantLifetime,
    GrantStatus,
    GrantV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from id_generation import new_id
from storage.access_repository import (
    REQUEST_MOVED_REFUSAL,
    AccessStoreConflict,
    DecisionClaim,
    DecisionInProgress,
    DecisionRecovery,
    store_unavailable,
)

logger = logging.getLogger(__name__)

LEVEL_WORDS = {AccessLevel.READ: "read", AccessLevel.WRITE: "read-and-change", AccessLevel.FULL: "full"}
REQUESTABLE_LIFETIMES = (GrantLifetime.ONE_TIME, GrantLifetime.TASK, GrantLifetime.UNTIL, GrantLifetime.UNTIL_REVOKED)
MAX_REQUEST_HOURS = 24 * 90
# Stored as decision_note when a task moves to another agent (custody.moved 'reassigned'
# or verified new-holder predecessor cleanup on custody.confirmed). Wording is intentionally
# distinct from the pre-fix release note ("The task moved to another agent, which asks again
# if it needs to.") that earlier releases wrote for every release reason including task stops,
# so pre-upgrade stopped-task withdrawals are never misclassified as non-blocking task_moved.
CUSTODY_MOVE_WITHDRAWAL_REASON = (
    "Withdrawn because the task moved to another agent; the new agent asks again if it needs this access."
)
CUSTODY_MOVE_WITHDRAWAL_CODE = "task_moved"
# Stored as decision_note when a set_up_tools call rolls back requests it just submitted
# before persisting its ToolSetupRunV1. Distinct from task-ended withdrawals so an aborted
# setup attempt never permanently blocks an existing or sibling workflow step.
SETUP_ABORTED_WITHDRAWAL_REASON = (
    "Withdrawn because the tool setup call could not start; the agent asks again if it still needs this access."
)
SETUP_ABORTED_WITHDRAWAL_CODE = "setup_aborted"
# Stored as decision_note when a newer set_up_tools run supersedes an orphaned
# WAITING run of the same task and withdraws its unreferenced WAITING request.
# Distinct from task-ended withdrawals so a superseded setup run never permanently
# blocks a shared workflow access step once a replacement request is approved.
SETUP_SUPERSEDED_WITHDRAWAL_REASON = (
    "Withdrawn because a newer tool setup run superseded this request; "
    "the newer setup run asks again if it still needs this access."
)
SETUP_SUPERSEDED_WITHDRAWAL_CODE = "setup_superseded"


def is_custody_move_withdrawal(request: AccessRequestV1) -> bool:
    """Whether ``request`` was withdrawn because its task moved to another agent."""

    return (
        request.status is AccessRequestStatus.WITHDRAWN
        and request.kind in {AccessRequestKind.ACCESS, AccessRequestKind.CHANGE}
        and request.decision_note == CUSTODY_MOVE_WITHDRAWAL_REASON
    )


def is_setup_aborted_withdrawal(request: AccessRequestV1) -> bool:
    """Whether ``request`` was withdrawn because a ``set_up_tools`` call aborted before starting."""

    return (
        request.status is AccessRequestStatus.WITHDRAWN
        and request.kind is AccessRequestKind.ACCESS
        and request.decision_note == SETUP_ABORTED_WITHDRAWAL_REASON
    )


def is_setup_superseded_withdrawal(request: AccessRequestV1) -> bool:
    """Whether ``request`` was withdrawn because a newer ``set_up_tools`` run superseded it."""

    return (
        request.status is AccessRequestStatus.WITHDRAWN
        and request.kind is AccessRequestKind.ACCESS
        and request.decision_note == SETUP_SUPERSEDED_WITHDRAWAL_REASON
    )
# What people may block: an agent type, one agent, a person, a role or the
# whole team, from a tool set, a tool, one of its operations, a folder or a
# file (access plan section 6.7). Blocking the team from the internet set turns
# internet access off for every agent (decision D14).
BLOCKABLE_SUBJECTS = frozenset(
    {SubjectKind.AGENT_TYPE, SubjectKind.AGENT, SubjectKind.USER, SubjectKind.ROLE, SubjectKind.TEAM}
)
# Blocking these affects people, so only owners and administrators may.
PEOPLE_SUBJECTS = frozenset({SubjectKind.USER, SubjectKind.ROLE, SubjectKind.TEAM})
# Changes trusted code applies at the decision itself (ChangeApplier): a file a
# person sends into another person's folder (D15) and an access proposal
# (Phase 6). Deciding them anywhere without their applier would record an
# approval nothing applies, so it is refused.
FILE_DELIVERY_CHANGE = "file_delivery"
ACCESS_PROPOSAL_CHANGE = "access_proposal"
APPLIED_AT_DECISION = frozenset({FILE_DELIVERY_CHANGE, ACCESS_PROPOSAL_CHANGE})
BLOCKABLE_TARGETS = frozenset(
    {TargetKind.TOOL_SET, TargetKind.TOOL, TargetKind.OPERATION, TargetKind.FOLDER, TargetKind.FILE}
)
# How long the claim of a change applied at the decision lasts before another
# decision may take over (``DecisionClaim``; access decisions take no claim,
# they are one transaction). A live decision renews it before and after each
# long step (``renew_claim``): the longest, one program download, ends after
# ``DOWNLOAD_DEADLINE_SECONDS`` (300) from connecting to its last byte
# (``access_control.cli_binaries``). A decision whose process ended keeps the
# request claimed until then; the next decision takes it over.
DECISION_CLAIM_SECONDS = 600
DECISION_NOT_SAVED = (
    "The decision couldn't be saved because the access store was busy or could not be reached. Nothing was "
    "changed; try again."
)
DECISION_UNCONFIRMED = (
    "The access store could not yet confirm this decision. Check its Inbox card after the store is available "
    "again; do not repeat it yet."
)
DECIDING_NOW = (
    "Someone is deciding this request right now; its card shows the outcome when they finish. If that decision "
    f"stopped (for example the gateway restarted), the request can be decided again within "
    f"{DECISION_CLAIM_SECONDS // 60} minutes."
)
SAVED_BEFORE_WORK_IDS = (
    "This request was made before an upgrade, for a task that has ended, so it can only be denied. "
    "The agent asks again if it still needs the access."
)
# Withdrawal reasons written only by AccessRequests when a crash-retry supersedes
# a stale WAITING request. These strings are persisted in ``decision_note`` and
# matched by workflow linking, clearing, and completion checks, so do not reword
# them (if a new reason is ever introduced, keep existing strings in
# ``SUPERSEDED_ACCESS_REQUEST_REASONS``). Unrelated withdrawals (ended tasks,
# custody moves, tool setup runs) are untouched.
SUPERSEDED_PERSON_LACKS_TO_ADMIN_REASON = (
    "The person no longer holds this access; superseded by an administrator review."
)
SUPERSEDED_PERSON_LACKS_TO_PERSON_REASON = (
    "The person now holds this access; superseded by a fresh access request."
)
SUPERSEDED_ALREADY_HELD_REASON = (
    "The agent and person already hold this access; superseded on retry."
)
SUPERSEDED_ACCESS_REQUEST_REASONS = frozenset(
    {
        SUPERSEDED_PERSON_LACKS_TO_ADMIN_REASON,
        SUPERSEDED_PERSON_LACKS_TO_PERSON_REASON,
        SUPERSEDED_ALREADY_HELD_REASON,
    }
)


def is_superseded_withdrawal(request: AccessRequestV1 | None) -> bool:
    """True when ``request`` was withdrawn by crash-retry superseding in ``AccessRequests``."""

    return (
        request is not None
        and request.status is AccessRequestStatus.WITHDRAWN
        and request.kind is AccessRequestKind.ACCESS
        and request.decision_note in SUPERSEDED_ACCESS_REQUEST_REASONS
    )


def before_work_ids(request: AccessRequestV1) -> bool:
    """A request for one task saved before access for one task covered the whole request (v0.6.0).

    It names only the agent's task, whose access ended with that task, so
    nothing can be approved for it; it can still be shown and denied.
    """

    return request.lifetime in TASK_BOUND_LIFETIMES and not request.work_id


REFUSED_WHEN_APPLIED = "Approved, but refused when applied"
# Log event for an approved request closed as refused when applied (the
# request ends; its task is told). A refusal that leaves the request waiting
# logs access_decision_folder_target_refused or access_decision_refused.
CLOSED_REFUSED_EVENT = "access_request_closed_refused"


def refused_when_applied_text(request: AccessRequestV1) -> str:
    """Why an approved request ended REFUSED, as one sentence starting with ``REFUSED_WHEN_APPLIED``.

    A request is REFUSED when a person approved it and the checks run while
    applying it (a folder grant naming a file, a misspelled path) refused it;
    ``apply_error`` holds the reason. Agent tool results, the restart
    directive and ``/access`` use this text, each adding what to do next.
    """

    reason = (request.apply_error or "it could not be applied").strip().rstrip(".")
    return f"{REFUSED_WHEN_APPLIED}: {reason}."


class AccessInbox(Protocol):
    """Where reviews and notices go (the gateway's Inbox, in production)."""

    def open_review(self, request: AccessRequestV1) -> None: ...

    def send_notice(self, notice: AccessNoticeV1) -> None: ...

    def request_finished(self, request: AccessRequestV1) -> None:
        """Close the request's review and wake the task waiting on it."""


@dataclass(frozen=True)
class Decided:
    """What a person decided, before it is stored (see ``AccessRequests.decide``)."""

    reviewer: PersonPrincipal
    choice: AccessReviewChoice
    note: str
    at: datetime
    kept_item_ids: tuple[str, ...] = ()
    keep: bool | None = None
    keep_hours: int | None = None
    hand_on: bool | None = None

    def fields(self) -> dict[str, object]:
        """The request fields that record the decision."""

        return {
            "decided_by": SubjectRefV1(kind=SubjectKind.USER, id=self.reviewer.person_id),
            "decision": self.choice,
            "decision_note": self.note,
            "decided_at_utc": self.at,
            "keep_hours": self.keep_hours,
            "decision_keep": self.keep,
            "decision_hand_on": self.hand_on,
        }


class DecisionRecoveryPending(HandDownRefused):
    """External work needs reconciliation before its claim may be released."""


class DecisionOutcomeUnknown(DecisionRecoveryPending):
    """The store could not prove whether the outcome committed; keep its effects and claim for reconciliation."""


class ChangeApplier(Protocol):
    """Trusted code that applies one kind of change when a person approves it.

    Most staged changes are applied later by the agent that asked
    (``apply_change``). Some are applied at the decision itself, where the
    reviewer's verified roles are known: access proposals (Phase 6) and files
    a person sends into another person's folder (decision D15). ``apply``
    re-checks everything against the reviewer's authority, stores its effects
    together with ``finished`` (the request's outcome) under ``claim`` (the
    decision's claim, so only one approval applies), and returns the stored
    outcome; it raises ``HandDownRefused`` when anything fails, leaving
    nothing applied.
    """

    def apply(
        self, request: AccessRequestV1, reviewer: PersonPrincipal, finished: AccessRequestV1, claim: DecisionClaim
    ) -> AccessRequestV1: ...

    def recover(
        self, requests: AccessRequests, recovery: DecisionRecovery,
        current: AccessRequestV1 | None, claimed_elsewhere: bool,
    ) -> AccessRequestV1 | None:
        """Keep a committed decision's effects or undo only this decision's work, under the access-store lock."""
        ...


@dataclass(frozen=True)
class SupersededAccessKey:
    """Identity of a superseded ACCESS request, shared by durable swap and already-held unlink."""

    team_id: str
    task_id: str
    person_id: str | None
    requester_agent_type: str
    target: TargetRefV1
    level: AccessLevel
    hand_on: bool

    @classmethod
    def from_request(cls, request: AccessRequestV1) -> SupersededAccessKey | None:
        if request.kind is not AccessRequestKind.ACCESS or not request.task_id or not request.requester_agent_type:
            return None
        return cls(
            team_id=request.team_id,
            task_id=request.task_id,
            person_id=request.person_id,
            requester_agent_type=request.requester_agent_type,
            target=request.target,
            level=request.level,
            hand_on=request.hand_on,
        )

    def matches_withdrawn(self, candidate: AccessRequestV1 | None) -> bool:
        """True when ``candidate`` is a superseded WITHDRAWN access request with this exact identity."""

        return (
            is_superseded_withdrawal(candidate)
            and candidate is not None
            and SupersededAccessKey.from_request(candidate) == self
        )


class RequestWatcher(Protocol):
    """Trusted code told about each request an agent makes (see the module docstring).

    Grants nothing and decides nothing about access. ``check`` may only refuse:
    an access workflow refuses a request for a step the person already denied,
    so an agent cannot ask again automatically.
    """

    def check(self, request: AccessRequestV1) -> None:
        """Raise ``HandDownRefused`` to refuse the request before it is stored."""

    def stored(self, request: AccessRequestV1) -> None:
        """The request was stored (waiting, or granted at once by a hand-down)."""

    def clear_superseded(self, key: SupersededAccessKey) -> None:
        """Remove superseded withdrawn requests matching ``key`` when access is already held."""


@dataclass(frozen=True)
class AgentRevocation:
    """What an agent's revocation ended, and the grants in the same entry a person gave for the same work."""

    revoked: list[str]
    kept_by_people: list[str]


@dataclass(frozen=True)
class RequestOutcome:
    """What happened to a request or hand-down, in words the agent can act on."""

    message: str
    request: AccessRequestV1 | None = None
    grant: GrantV1 | None = None
    already_held: bool = False
    reused: bool = False

    @property
    def waiting(self) -> bool:
        return self.request is not None and self.request.status is AccessRequestStatus.WAITING


@dataclass
class AccessRequests:
    service: AccessService
    inbox: AccessInbox
    lead_agent_type: str
    watcher: RequestWatcher | None = None
    # Change kind -> trusted code that applies it at the decision (see ChangeApplier).
    appliers: dict[str, ChangeApplier] = field(default_factory=dict)
    # Optional live team-role lookup (from gateway memberships) so ``may_decide``
    # checks whether ``request.person_id`` still holds reusable access using
    # their current roles even before ``access_people`` syncs.
    person_roles_of: Callable[[str], tuple[str, ...] | None] | None = None

    # -- watching ---------------------------------------------------------------

    def _check(self, request: AccessRequestV1) -> None:
        """Let the watcher refuse a request; its own failure never blocks asking (logged)."""

        if self.watcher is None:
            return
        try:
            self.watcher.check(request)
        except HandDownRefused:
            raise
        except Exception:  # noqa: BLE001 - a view must not stop access requests
            logger.exception(
                "Could not check an access request against its task's workflow; asking anyway. "
                "event=access_request_watch_check_failed request_id=%s task_id=%s",
                request.request_id,
                request.task_id,
            )

    def notify_stored(self, request: AccessRequestV1) -> None:
        """Notify the workflow watcher that ``request`` is stored (idempotent on reuse)."""

        self._stored(request)

    def _stored(self, request: AccessRequestV1) -> None:
        if self.watcher is None:
            return
        try:
            self.watcher.stored(request)
        except Exception:  # noqa: BLE001 - the request stands; only its display is missing
            logger.exception(
                "Could not show an access request on its task's workflow. "
                "event=access_request_watch_link_failed request_id=%s task_id=%s",
                request.request_id,
                request.task_id,
            )

    def _clear_superseded(self, key: SupersededAccessKey) -> None:
        if self.watcher is None:
            return
        try:
            self.watcher.clear_superseded(key)
        except Exception:  # noqa: BLE001 - the access check stands; workflow completion also skips superseded rows
            logger.exception(
                "Could not remove a superseded access request from its task's workflow. "
                "event=access_request_watch_clear_superseded_failed task_id=%s target=%s level=%s",
                key.task_id,
                key.target.id,
                key.level.value,
            )

    # -- descriptions ---------------------------------------------------------

    def target_name(self, target: TargetRefV1, *, for_block: bool = False) -> str:
        catalog = self.service.catalog
        if target.kind is TargetKind.FOLDER:
            return f"the path {target.id}" if for_block else f"the {target.id}/ folder"
        if target.kind is TargetKind.FILE:
            return f"the file {target.id}"
        if target.kind is TargetKind.TOOL_SET and target.id in catalog.tool_sets:
            return catalog.tool_sets[target.id].display_name
        tool_id, _, operation = target.id.partition("#")
        tool = catalog.tools.get(tool_id)
        name = tool.display_name if tool is not None else tool_id
        return f"{name} ({operation})" if operation else name

    def subject_name(self, subject: SubjectRefV1) -> str:
        if subject.kind is SubjectKind.SCHEDULE:
            return f"scheduled job {subject.id.split('/', 1)[-1]}"
        return subject.id.split("/", 1)[-1] if subject.kind in {SubjectKind.AGENT_TYPE, SubjectKind.ROLE} else subject.id

    def lead(self) -> AgentPrincipal:
        return AgentPrincipal(self.lead_agent_type, self.lead_agent_type, AGENT_ROLE_TEAM_LEAD, self.service.team_id)

    # -- asking ---------------------------------------------------------------

    def _spec(
        self,
        *,
        subject: SubjectRefV1,
        target: TargetRefV1,
        level: AccessLevel,
        lifetime: GrantLifetime,
        task_id: str | None,
        granted_by: SubjectRefV1,
        reason: str,
        expires_at: datetime | None = None,
        delegation_depth: int = 0,
        for_person_id: str | None = None,
        for_agent_type: str | None = None,
        action_digest: str | None = None,
        custody_token: int | None = None,
    ) -> GrantV1:
        task_bound = lifetime in {GrantLifetime.TASK, GrantLifetime.ONE_TIME}
        bound_agent = str(for_agent_type or "").strip() or None
        is_one_time = lifetime is GrantLifetime.ONE_TIME
        return GrantV1(
            grant_id="new",
            team_id=self.service.team_id,
            subject=subject,
            target=target,
            level=level,
            lifetime=lifetime,
            expires_at_utc=expires_at if lifetime is GrantLifetime.UNTIL else None,
            task_id=task_id if task_bound else None,
            uses_remaining=1 if is_one_time else None,
            delegation_depth=delegation_depth,
            granted_by=granted_by,
            reason=reason,
            created_at_utc=self.service.clock(),
            for_person_id=for_person_id if subject.kind is not SubjectKind.USER else None,
            for_agent_type=(
                bound_agent
                if subject.kind is SubjectKind.USER and is_one_time
                else None
            ),
            action_digest=action_digest if is_one_time else None,
            custody_token=custody_token if is_one_time else None,
        )

    def approval_specs(
        self,
        request: AccessRequestV1,
        *,
        level: AccessLevel,
        lifetime: GrantLifetime,
        expires_at: datetime | None,
        granted_by: SubjectRefV1,
        hand_on: bool = False,
        person_lacks_access: bool | None = None,
    ) -> list[GrantV1]:
        """The grants approving an access request creates, main holder first ("access follows the work").

        - For one task only: the requester's grant for that task (the whole
          request); the team lead's may be handed on to the workers helping
          with the same request.
        - Kept, the team lead's own request: its lasting access (it counts in
          all its work for the person), handed on only when the reviewer
          allowed it.
        - Kept, a worker's request in a scheduled job's run: the schedule's
          lasting access; every agent in its runs is in the schedule.
        - Kept, another worker's request: the team lead's lasting access for the
          person, which it may hand on without asking, so the worker's later
          tasks get it at once; and the worker's grant for this task, handed
          down from it (``_worker_task_grant``), so removing the team lead's
          access ends it too (given on the reviewer's authority instead when
          the team lead is blocked inside the folder). Workers keep no
          lasting access of their own (``AccessService.agent_grants``).
        - The person too, when they lack the access (agents never exceed their person).
        """

        reason = f"Approved request from {request.requester_agent_type}: {request.reason}"
        lasting = lifetime not in TASK_BOUND_LIFETIMES
        is_lead = request.requester_agent_type == self.lead_agent_type

        def grant(
            subject: SubjectRefV1,
            when: GrantLifetime,
            *,
            depth: int = 0,
            for_agent_type: str | None = None,
        ) -> GrantV1:
            return self._spec(
                subject=subject,
                target=request.target,
                level=level,
                lifetime=when,
                # Access for one task covers the whole request (every agent on it).
                task_id=request.work_id,
                granted_by=granted_by,
                reason=reason,
                expires_at=expires_at,
                for_person_id=request.person_id,
                for_agent_type=for_agent_type,
                delegation_depth=depth,
                # F11: Drop action_digest if the reviewer downgraded the level (e.g. approve_read on a write ask)
                # so the approved read-only grant is not locked to a write-level digest.
                action_digest=request.action_digest if (when is GrantLifetime.ONE_TIME and level == request.level) else None,
                custody_token=request.custody_token if when is GrantLifetime.ONE_TIME else None,
            )

        if not lasting:
            # For the request only; the team lead may hand it on to the workers helping with it.
            specs = [grant(request.subject, lifetime, depth=1 if is_lead and hand_on and lifetime is GrantLifetime.TASK else 0)]
        elif is_lead:
            specs = [grant(request.subject, lifetime, depth=1 if hand_on else 0)]
        elif request.schedule_id:
            specs = [grant(schedule_subject(self.service.team_id, request.schedule_id), lifetime)]
        else:
            specs = [grant(self.lead().type_subject(), lifetime, depth=1)]
            if request.work_id:
                specs.append(grant(request.subject, GrantLifetime.TASK))
        include_person = request.person_lacks_access if person_lacks_access is None else person_lacks_access
        if include_person and request.person_id:
            specs.append(
                grant(
                    SubjectRefV1(kind=SubjectKind.USER, id=request.person_id),
                    lifetime,
                    for_agent_type=request.requester_agent_type if lifetime is GrantLifetime.ONE_TIME else None,
                )
            )
        return specs

    def access_beside(self, request: AccessRequestV1) -> tuple[SubjectRefV1 | None, list[GrantV1], list[GrantV1]]:
        """What approving an access request as asked does to its main holder's access on the same tool.

        Returns (holder, replaced, kept): who keeps the access (``approval_specs``),
        grants in force that the approved grant would replace
        (``access_control.grant_entries``), and grants in the same entry that
        stay beside it (the approval is a step-up). No holder for a change.
        """

        if request.kind is not AccessRequestKind.ACCESS or request.subject.kind is SubjectKind.USER:
            return None, [], []
        [spec, *_rest] = self.approval_specs(
            request,
            level=request.level,
            lifetime=request.lifetime,
            expires_at=request.expires_at_utc,
            granted_by=request.decided_by or SubjectRefV1(kind=SubjectKind.TEAM, id=self.service.team_id),
            # As the card starts: the team lead may hand it on.
            hand_on=True,
        )
        spec = spec.model_copy(update={"grant_id": f"review_{request.request_id}"})
        replaced_ids = set(self.service.plan_grants([spec]).replaced_by(spec.grant_id))
        entry = [
            grant
            for grant in self.service.entry_grants(spec)
            if grant.grant_id != spec.grant_id and grant.status is GrantStatus.ACTIVE
        ]
        return (
            spec.subject,
            [grant for grant in entry if grant.grant_id in replaced_ids],
            [grant for grant in entry if grant.grant_id not in replaced_ids],
        )

    def _check_request(
        self,
        target: TargetRefV1,
        lifetime: GrantLifetime,
        task_id: str | None,
        hours: int | None,
        *,
        now: datetime | None = None,
    ) -> datetime | None:
        """Validate what is asked for (without touching disk); returns expiry for access until a time."""

        # Access is a level on a whole tool (owner's decision 2026-09-30):
        # operation names are fragile (sending mail is both gmail_send and
        # command:gmail.send), so asking for one operation is refused. Blocks
        # may still name one operation.
        if target.kind is TargetKind.OPERATION or (target.kind is TargetKind.TOOL and "#" in target.id):
            tool_id = target.id.partition("#")[0]
            raise HandDownRefused(
                f"Access is given for a whole tool at a level, not for one operation: ask for "
                f"tool_id={tool_id!r} at the level the operation needs (find_tools lists the levels)."
            )
        # Raises HandDownRefused for targets outside the catalog.
        self.service.target_entities_for_ref(target)
        if target.kind in {TargetKind.FOLDER, TargetKind.FILE} and target.id.split("/", 1)[0] == FOLDER_ROOT_USERS:
            # Refuse before any disk check so agents cannot probe other people's folders.
            raise HandDownRefused(
                "Agents reach a person's folder only while working for that person, or for someone it "
                "was shared with; share it with a person instead."
            )
        if self.service.person_owned(target.id):
            # A person's own tool is opened only by that person, never on an
            # agent's request (AccessService.person_owned_refusal).
            raise HandDownRefused(
                f"Nobody asks for {target.id}: only the person opens it to TeamLead, in Settings > Access or with "
                "/access grant. Without it, each change it covers is approved on its own when you apply it."
            )
        if lifetime not in REQUESTABLE_LIFETIMES:
            raise ValueError(f"Unknown lifetime {lifetime!r}.")
        if lifetime in {GrantLifetime.TASK, GrantLifetime.ONE_TIME} and not task_id:
            raise ValueError("Access for one task can only be asked for while working on a task.")
        if lifetime is GrantLifetime.UNTIL and not (hours and 1 <= hours <= MAX_REQUEST_HOURS):
            raise ValueError(f"Access for a limited time needs hours between 1 and {MAX_REQUEST_HOURS}.")
        base_time = now if now is not None else self.service.clock()
        return base_time + timedelta(hours=hours) if lifetime is GrantLifetime.UNTIL and hours else None

    def _holds_and_person_lacks(
        self,
        requester: AgentPrincipal,
        person: PersonPrincipal | None,
        target: TargetRefV1,
        level: AccessLevel,
        *,
        work_id: str | None,
        hand_on: bool,
        allow_one_time: bool,
    ) -> tuple[bool, bool]:
        person_id = person.person_id if person else None
        agent_holds = self.service.holds(
            requester,
            target,
            level,
            task_id=work_id,
            person_id=person_id,
            include_one_time=allow_one_time,
        ) and (
            not hand_on or self.service.may_give(requester, target, level, task_id=work_id, person_id=person_id)
        )
        person_holds_now = person is None or self.service.holds(
            person,
            target,
            level,
            task_id=work_id,
            agent_type=requester.agent_type,
            include_one_time=allow_one_time,
        )
        person_lacks = person is not None and not self.service.holds(
            person, target, level, task_id=work_id, include_one_time=False
        )
        return agent_holds and person_holds_now, person_lacks

    def rebind_waiting_request(
        self, request: AccessRequestV1, requester: AgentPrincipal
    ) -> AccessRequestV1 | None:
        """Return ``request`` still WAITING and bound to ``requester.agent_id``, or None if it was decided."""

        if request.status is not AccessRequestStatus.WAITING:
            return None
        if request.requester_agent_id != requester.agent_id:
            if not request.task_id:
                return None
            self.service.store.rebind_requests(
                self.service.team_id,
                [request.request_id],
                agent_type=requester.agent_type,
                to_agent_id=requester.agent_id,
                task_id=request.task_id,
            )
            current = self.service.store.get_request(request.request_id)
            if current is None or current.status is not AccessRequestStatus.WAITING:
                return None
            return current
        return request

    @staticmethod
    def _matches_until_hours(candidate: AccessRequestV1, hours: int | None, *, now: datetime) -> bool:
        if candidate.lifetime is not GrantLifetime.UNTIL:
            return True
        if hours is None or candidate.expires_at_utc is None or candidate.expires_at_utc <= now:
            return False
        duration_seconds = (candidate.expires_at_utc - candidate.created_at_utc).total_seconds()
        return abs(duration_seconds - hours * 3600) <= 60

    def _matches_waiting_access_candidate(
        self,
        candidate: AccessRequestV1,
        *,
        requester: AgentPrincipal,
        person_id: str | None,
        target: TargetRefV1,
        level: AccessLevel,
        effective_hand_on: bool,
        lifetime: GrantLifetime | None,
        hours: int | None,
        action_digest: str | None,
        custody_token: int | None = None,
        now: datetime,
    ) -> bool:
        if (
            candidate.status is not AccessRequestStatus.WAITING
            or candidate.kind is not AccessRequestKind.ACCESS
            or candidate.requester_agent_type != requester.agent_type
            or candidate.person_id != person_id
            or candidate.target != target
            or candidate.level is not level
            or candidate.hand_on != effective_hand_on
            or (lifetime is not None and candidate.lifetime is not lifetime)
            or candidate.action_digest != action_digest
            or (candidate.lifetime is GrantLifetime.ONE_TIME and candidate.custody_token != custody_token)
        ):
            return False
        if lifetime is GrantLifetime.UNTIL:
            return self._matches_until_hours(candidate, hours, now=now)
        return True

    def _withdraw_superseded_person_lacks(
        self,
        candidate: AccessRequestV1,
        *,
        task_id: str,
        requester: AgentPrincipal,
        target: TargetRefV1,
        level: AccessLevel,
        person_lacks: bool,
    ) -> AccessRequestV1 | None:
        """Withdraw a stale WAITING card after ``person_lacks_access`` changed in either direction.

        Returns the request if a concurrent reviewer already denied it so the
        caller honours the denial; returns ``None`` once withdrawn (or if a
        concurrent approval landed, letting the post-lookup holds re-check decide).
        """

        why = (
            SUPERSEDED_PERSON_LACKS_TO_ADMIN_REASON
            if person_lacks
            else SUPERSEDED_PERSON_LACKS_TO_PERSON_REASON
        )
        try:
            withdrawn = self.withdraw(candidate.request_id, why=why)
        except HandDownRefused:
            current = self.service.store.get_request(candidate.request_id)
            if current is not None and current.status is AccessRequestStatus.DENIED:
                logger.info(
                    "Existing waiting access request was decided during retry reuse. "
                    "event=access_request_decided_during_reuse request_id=%s task_id=%s status=%s",
                    current.request_id,
                    task_id,
                    current.status.value,
                )
                return current
            return None
        logger.info(
            "Withdrew stale waiting access request because person_lacks_access changed on retry. "
            "event=access_request_superseded_person_lacks request_id=%s task_id=%s agent_type=%s "
            "target=%s level=%s old_person_lacks=%s new_person_lacks=%s",
            withdrawn.request_id,
            task_id,
            requester.agent_type,
            target.id,
            level.value,
            candidate.person_lacks_access,
            person_lacks,
        )
        return None

    def _withdraw_superseded_already_held(
        self,
        *,
        requester: AgentPrincipal,
        person: PersonPrincipal | None,
        target: TargetRefV1,
        level: AccessLevel,
        task_id: str,
        hand_on: bool,
        lifetime: GrantLifetime,
        hours: int | None,
        action_digest: str | None,
        custody_token: int | None,
        now: datetime,
    ) -> None:
        """Withdraw stale matching WAITING cards when a retry finds both sides already hold the access."""

        person_id = person.person_id if person else None
        candidates = self.service.store.waiting_for_task_id(
            self.service.team_id, task_id, agent_type=requester.agent_type
        )
        for candidate in candidates:
            if not self._matches_waiting_access_candidate(
                candidate,
                requester=requester,
                person_id=person_id,
                target=target,
                level=level,
                effective_hand_on=hand_on,
                lifetime=lifetime,
                hours=hours,
                action_digest=action_digest,
                custody_token=custody_token,
                now=now,
            ):
                continue
            try:
                withdrawn = self.withdraw(candidate.request_id, why=SUPERSEDED_ALREADY_HELD_REASON)
            except HandDownRefused:
                continue
            logger.info(
                "Withdrew stale waiting access request because access is already held on retry. "
                "event=access_request_superseded_already_held request_id=%s task_id=%s agent_type=%s "
                "target=%s level=%s",
                withdrawn.request_id,
                task_id,
                requester.agent_type,
                target.id,
                level.value,
            )

    def _finish_already_held(
        self,
        *,
        requester: AgentPrincipal,
        person: PersonPrincipal | None,
        target: TargetRefV1,
        level: AccessLevel,
        name: str,
        task_id: str | None,
        hand_on: bool,
        lifetime: GrantLifetime,
        hours: int | None,
        action_digest: str | None,
        custody_token: int | None,
        now: datetime,
        withdraw_waiting: bool,
    ) -> RequestOutcome:
        if task_id:
            if withdraw_waiting:
                self._withdraw_superseded_already_held(
                    requester=requester,
                    person=person,
                    target=target,
                    level=level,
                    task_id=task_id,
                    hand_on=hand_on,
                    lifetime=lifetime,
                    hours=hours,
                    action_digest=action_digest,
                    custody_token=custody_token,
                    now=now,
                )
            self._clear_superseded(
                SupersededAccessKey(
                    team_id=self.service.team_id,
                    task_id=task_id,
                    person_id=person.person_id if person else None,
                    requester_agent_type=requester.agent_type,
                    target=target,
                    level=level,
                    hand_on=hand_on,
                )
            )
        return RequestOutcome(
            f"You already have {LEVEL_WORDS[level]} access to {name}; use it.", already_held=True
        )

    def _resolve_waiting_candidate(
        self,
        candidate: AccessRequestV1,
        *,
        task_id: str,
        requester: AgentPrincipal,
        target: TargetRefV1,
        level: AccessLevel,
        person_lacks: bool,
    ) -> tuple[AccessRequestV1 | None, AccessRequestV1 | None]:
        """Rebind a matching WAITING candidate, withdraw if stale on ``person_lacks``, or return its concurrent decision."""

        if candidate.person_lacks_access != person_lacks:
            return None, self._withdraw_superseded_person_lacks(
                candidate,
                task_id=task_id,
                requester=requester,
                target=target,
                level=level,
                person_lacks=person_lacks,
            )
        rebound = self.rebind_waiting_request(candidate, requester)
        if rebound is not None:
            logger.info(
                "Reused existing waiting access request on retry. event=access_request_reused "
                "request_id=%s task_id=%s agent_type=%s target=%s level=%s",
                rebound.request_id,
                task_id,
                requester.agent_type,
                target.id,
                level.value,
            )
            return rebound, None
        current = self.service.store.get_request(candidate.request_id)
        if current is not None and current.status in {
            AccessRequestStatus.GRANTED,
            AccessRequestStatus.DENIED,
        }:
            logger.info(
                "Existing waiting access request was decided during retry reuse. "
                "event=access_request_decided_during_reuse request_id=%s task_id=%s status=%s",
                current.request_id,
                task_id,
                current.status.value,
            )
            return None, current
        return None, None

    def find_matching_request(
        self,
        *,
        requester: AgentPrincipal,
        person: PersonPrincipal | None,
        target: TargetRefV1,
        level: AccessLevel,
        task_id: str | None,
        hand_on: bool = False,
        lifetime: GrantLifetime | None = None,
        hours: int | None = None,
        action_digest: str | None = None,
        custody_token: int | None = None,
        now: datetime | None = None,
    ) -> AccessRequestV1 | None:
        """Read-only lookup for a WAITING access request matching these inputs (no rebind or withdrawal)."""

        if not task_id:
            return None
        person_id = person.person_id if person else None
        effective_hand_on = hand_on and requester.agent_type == self.lead_agent_type
        effective_digest = action_digest if lifetime is GrantLifetime.ONE_TIME else None
        effective_custody = custody_token if lifetime is GrantLifetime.ONE_TIME else None
        moment = now if now is not None else self.service.clock()
        candidates = self.service.store.waiting_for_task_id(
            self.service.team_id, task_id, agent_type=requester.agent_type
        )
        for candidate in candidates:
            if self._matches_waiting_access_candidate(
                candidate,
                requester=requester,
                person_id=person_id,
                target=target,
                level=level,
                effective_hand_on=effective_hand_on,
                lifetime=lifetime,
                hours=hours,
                action_digest=effective_digest,
                custody_token=effective_custody,
                now=moment,
            ):
                return candidate
        return None

    def _find_or_decided_access_request(
        self,
        *,
        requester: AgentPrincipal,
        person: PersonPrincipal | None,
        target: TargetRefV1,
        level: AccessLevel,
        task_id: str | None,
        hand_on: bool = False,
        lifetime: GrantLifetime | None = None,
        hours: int | None = None,
        person_lacks: bool = False,
        action_digest: str | None = None,
        custody_token: int | None = None,
        now: datetime | None = None,
    ) -> tuple[AccessRequestV1 | None, AccessRequestV1 | None]:
        """Find a WAITING access request of this task with the same requester type, target, level, hand-on, lifetime, duration, action digest, and one-time custody token, or one concurrently decided during rebind."""

        if not task_id:
            return None, None
        person_id = person.person_id if person else None
        effective_hand_on = hand_on and requester.agent_type == self.lead_agent_type
        moment = now if now is not None else self.service.clock()
        candidates = self.service.store.waiting_for_task_id(
            self.service.team_id, task_id, agent_type=requester.agent_type
        )
        for candidate in candidates:
            if not self._matches_waiting_access_candidate(
                candidate,
                requester=requester,
                person_id=person_id,
                target=target,
                level=level,
                effective_hand_on=effective_hand_on,
                lifetime=lifetime,
                hours=hours,
                action_digest=action_digest,
                custody_token=custody_token,
                now=moment,
            ):
                continue
            rebound, decided = self._resolve_waiting_candidate(
                candidate,
                task_id=task_id,
                requester=requester,
                target=target,
                level=level,
                person_lacks=person_lacks,
            )
            if rebound is not None or decided is not None:
                return rebound, decided
        return None, None

    def _validate_submit_inputs(
        self,
        *,
        requester: AgentPrincipal,
        person: PersonPrincipal | None,
        target: TargetRefV1,
        level: AccessLevel,
        lifetime: GrantLifetime,
        hours: int | None,
        hand_on: bool,
        action_digest: str | None,
        custody_token: int | None,
        now: datetime,
    ) -> tuple[datetime | None, bool, str, bool, str | None, int | None, bool]:
        work_id = requester.work_id
        expires_at = self._check_request(target, lifetime, work_id, hours, now=now)
        # Refuse agent and person blocks before any disk check so blocked agents
        # cannot probe which files exist or their spelling inside a blocked folder.
        self._refuse_when_blocked(requester, person, target, work_id)
        can_read_parent = self._can_read_target_parent(requester, person, target, work_id)
        if can_read_parent:
            self.service.check_folder_target(target, for_block=False)
        name = self.target_name(target)
        # hand_on: only the team lead asks for access its workers' tasks can draw on.
        effective_hand_on = hand_on and requester.agent_type == self.lead_agent_type
        from access_control.action_binding import validate_action_digest

        validated_digest = validate_action_digest(action_digest)
        validated_custody = int(custody_token) if custody_token is not None else None
        if validated_custody is not None and validated_custody < 1:
            raise ValueError("custody_token must be >= 1.")
        # A bound one-time ask (action_digest or custody_token) cannot short-circuit on an
        # unrelated existing one-time grant; check only grants compatible with this ask.
        allow_one_time = lifetime is GrantLifetime.ONE_TIME and not validated_digest and validated_custody is None
        effective_digest = validated_digest if lifetime is GrantLifetime.ONE_TIME else None
        effective_custody = validated_custody if lifetime is GrantLifetime.ONE_TIME else None
        return (
            expires_at,
            can_read_parent,
            name,
            effective_hand_on,
            effective_digest,
            effective_custody,
            allow_one_time,
        )

    def _build_access_request(
        self,
        *,
        requester: AgentPrincipal,
        person: PersonPrincipal | None,
        target: TargetRefV1,
        level: AccessLevel,
        reason: str,
        lifetime: GrantLifetime,
        expires_at: datetime | None,
        task_id: str | None,
        conversation_id: str | None,
        tool_use_id: str | None,
        hand_on: bool,
        person_lacks: bool,
        request_id: str | None,
        action_digest: str | None,
        custody_token: int | None,
        now: datetime,
    ) -> AccessRequestV1:
        return AccessRequestV1(
            request_id=str(request_id).strip() if request_id and str(request_id).strip() else new_id("access_req"),
            team_id=self.service.team_id,
            requester_agent_id=requester.agent_id,
            requester_agent_type=requester.agent_type,
            person_id=person.person_id if person else None,
            subject=requester.type_subject(),
            target=target,
            level=level,
            lifetime=lifetime,
            expires_at_utc=expires_at,
            reason=reason,
            task_id=task_id,
            work_id=requester.work_id,
            schedule_id=requester.schedule_id,
            conversation_id=conversation_id,
            tool_use_id=tool_use_id,
            person_lacks_access=person_lacks,
            hand_on=hand_on,
            action_digest=action_digest,
            custody_token=custody_token,
            created_at_utc=now,
        )

    def _prepare_submit(
        self,
        *,
        requester: AgentPrincipal,
        person: PersonPrincipal | None,
        target: TargetRefV1,
        level: AccessLevel,
        reason: str,
        lifetime: GrantLifetime = GrantLifetime.UNTIL_REVOKED,
        hours: int | None = None,
        task_id: str | None = None,
        conversation_id: str | None = None,
        tool_use_id: str | None = None,
        hand_on: bool = False,
        request_id: str | None = None,
        action_digest: str | None = None,
        custody_token: int | None = None,
    ) -> tuple[AccessRequestV1 | None, RequestOutcome | None, bool, bool]:
        """Validate and draft an access request without storing it or notifying anyone."""

        now = self.service.clock()
        (
            expires_at,
            can_read_parent,
            name,
            effective_hand_on,
            effective_digest,
            effective_custody,
            allow_one_time,
        ) = self._validate_submit_inputs(
            requester=requester,
            person=person,
            target=target,
            level=level,
            lifetime=lifetime,
            hours=hours,
            hand_on=hand_on,
            action_digest=action_digest,
            custody_token=custody_token,
            now=now,
        )
        already_held, person_lacks = self._holds_and_person_lacks(
            requester,
            person,
            target,
            level,
            work_id=requester.work_id,
            hand_on=effective_hand_on,
            allow_one_time=allow_one_time,
        )
        if already_held:
            return (
                None,
                RequestOutcome(f"You already have {LEVEL_WORDS[level]} access to {name}; use it.", already_held=True),
                False,
                can_read_parent,
            )
        request = self._build_access_request(
            requester=requester,
            person=person,
            target=target,
            level=level,
            reason=reason,
            lifetime=lifetime,
            expires_at=expires_at,
            task_id=task_id,
            conversation_id=conversation_id,
            tool_use_id=tool_use_id,
            hand_on=effective_hand_on,
            person_lacks=person_lacks,
            request_id=request_id,
            action_digest=effective_digest,
            custody_token=effective_custody,
            now=now,
        )
        self._check(request)
        return request, None, person_lacks, can_read_parent

    def check_submit(
        self,
        *,
        requester: AgentPrincipal,
        person: PersonPrincipal | None,
        target: TargetRefV1,
        level: AccessLevel,
        reason: str,
        lifetime: GrantLifetime = GrantLifetime.UNTIL_REVOKED,
        hours: int | None = None,
        task_id: str | None = None,
        conversation_id: str | None = None,
        tool_use_id: str | None = None,
        hand_on: bool = False,
        request_id: str | None = None,
        action_digest: str | None = None,
        custody_token: int | None = None,
    ) -> None:
        """Run every pre-submission check (including workflow step denial checks) without side effects."""

        self._prepare_submit(
            requester=requester,
            person=person,
            target=target,
            level=level,
            reason=reason,
            lifetime=lifetime,
            hours=hours,
            task_id=task_id,
            conversation_id=conversation_id,
            tool_use_id=tool_use_id,
            hand_on=hand_on,
            request_id=request_id,
            action_digest=action_digest,
            custody_token=custody_token,
        )

    def submit(
        self,
        *,
        requester: AgentPrincipal,
        person: PersonPrincipal | None,
        target: TargetRefV1,
        level: AccessLevel,
        reason: str,
        lifetime: GrantLifetime = GrantLifetime.UNTIL_REVOKED,
        hours: int | None = None,
        task_id: str | None = None,
        conversation_id: str | None = None,
        tool_use_id: str | None = None,
        hand_on: bool = False,
        request_id: str | None = None,
        action_digest: str | None = None,
        custody_token: int | None = None,
    ) -> RequestOutcome:
        """Ask for access for the requester's agent type (see module docstring).

        ``task_id`` is the asking agent's own task (it pauses and resumes);
        access for one task is bound to the request it works on
        (``requester.work_id``).
        """

        now = self.service.clock()
        (
            expires_at,
            can_read_parent,
            name,
            effective_hand_on,
            effective_digest,
            effective_custody,
            allow_one_time,
        ) = self._validate_submit_inputs(
            requester=requester,
            person=person,
            target=target,
            level=level,
            lifetime=lifetime,
            hours=hours,
            hand_on=hand_on,
            action_digest=action_digest,
            custody_token=custody_token,
            now=now,
        )
        already_held, person_lacks = self._holds_and_person_lacks(
            requester,
            person,
            target,
            level,
            work_id=requester.work_id,
            hand_on=effective_hand_on,
            allow_one_time=allow_one_time,
        )
        if already_held:
            return self._finish_already_held(
                requester=requester,
                person=person,
                target=target,
                level=level,
                name=name,
                task_id=task_id,
                hand_on=effective_hand_on,
                lifetime=lifetime,
                hours=hours,
                action_digest=effective_digest,
                custody_token=effective_custody,
                now=now,
                withdraw_waiting=True,
            )
        existing, decided = self._find_or_decided_access_request(
            requester=requester,
            person=person,
            target=target,
            level=level,
            task_id=task_id,
            hand_on=effective_hand_on,
            lifetime=lifetime,
            hours=hours,
            person_lacks=person_lacks,
            action_digest=effective_digest,
            custody_token=effective_custody,
            now=now,
        )
        if existing is not None:
            self._stored(existing)
            who = "a team administrator" if existing.person_lacks_access else "a person who can give it"
            return RequestOutcome(
                f"Your request for {LEVEL_WORDS[existing.level]} access to {self.target_name(existing.target)} "
                f"waits for {who}.",
                request=existing,
                reused=True,
            )
        if decided is not None:
            self._stored(decided)
            if decided.status is AccessRequestStatus.GRANTED:
                return RequestOutcome(
                    f"Your request for {LEVEL_WORDS[decided.level]} access to {self.target_name(decided.target)} "
                    "was approved.",
                    request=decided,
                    reused=True,
                    already_held=True,
                )
            return RequestOutcome(
                f"Your request for {LEVEL_WORDS[decided.level]} access to {self.target_name(decided.target)} "
                "was denied.",
                request=decided,
                reused=True,
            )
        # Re-check after candidate lookup in case an earlier request was approved right before lookup.
        already_held, person_lacks = self._holds_and_person_lacks(
            requester,
            person,
            target,
            level,
            work_id=requester.work_id,
            hand_on=effective_hand_on,
            allow_one_time=allow_one_time,
        )
        if already_held:
            return self._finish_already_held(
                requester=requester,
                person=person,
                target=target,
                level=level,
                name=name,
                task_id=task_id,
                hand_on=effective_hand_on,
                lifetime=lifetime,
                hours=hours,
                action_digest=effective_digest,
                custody_token=effective_custody,
                now=now,
                withdraw_waiting=False,
            )
        request = self._build_access_request(
            requester=requester,
            person=person,
            target=target,
            level=level,
            reason=reason,
            lifetime=lifetime,
            expires_at=expires_at,
            task_id=task_id,
            conversation_id=conversation_id,
            tool_use_id=tool_use_id,
            hand_on=effective_hand_on,
            person_lacks=person_lacks,
            request_id=request_id,
            action_digest=effective_digest,
            custody_token=effective_custody,
            now=now,
        )
        self._check(request)
        if requester.role == AGENT_ROLE_WORKER and not person_lacks:
            # A worker that cannot read the folder holding a folder or file
            # target gets only a hand-down that waits for approval (checked
            # then); one that would be active at once goes to a person, so no
            # reply depends on the disk. Tools have no disk check.
            unreadable_path = target.kind in {TargetKind.FOLDER, TargetKind.FILE} and not can_read_parent
            handed = self._lead_hands_down(request, disk="pending_only" if unreadable_path else "always")
            if handed is not None:
                return handed
        return self._wait_for_review(request)

    def _can_read_target_parent(
        self,
        requester: AgentPrincipal,
        person: PersonPrincipal | None,
        target: TargetRefV1,
        work_id: str | None,
    ) -> bool:
        """Whether the requester may already read the folder holding ``target`` (gates request-time disk checks)."""

        if target.kind not in {TargetKind.FOLDER, TargetKind.FILE}:
            return False
        return self.service.can_read_folder(
            agent=requester,
            person=person,
            folder_id=parent_folder_for_read_check(target.id),
            task_id=work_id,
        )

    def _refuse_when_blocked(
        self, requester: AgentPrincipal, person: PersonPrincipal | None, target: TargetRefV1, task_id: str | None
    ) -> None:
        """A grant never overrides a block, so a request for blocked access is refused at once."""

        name = self.target_name(target)
        agent_blocks = self.service.blocks_on(
            requester, target, task_id=task_id, person_id=person.person_id if person else None
        )
        person_blocks = self.service.blocks_on(person, target, task_id=task_id) if person is not None else ()
        if not (agent_blocks or person_blocks):
            return
        logger.info(
            "Access request refused because a block applies. event=access_request_blocked agent_type=%s "
            "person_id=%s target=%s blocks=%s",
            requester.agent_type,
            person.person_id if person else None,
            target.id,
            ",".join(agent_blocks + person_blocks),
        )
        who = requester.agent_type if agent_blocks else "The person this task works for"
        raise HandDownRefused(
            f"{who} is blocked from {name}, and asking for access cannot override a block. "
            "Tell the person you work for; only a person can remove the block."
        )

    def _lead_hands_down(self, request: AccessRequestV1, *, disk: HandDownDiskCheck = "always") -> RequestOutcome | None:
        """The team lead adds access it may hand on to the worker's task (for that task only).

        Not in a scheduled job's run: there the worker works for the schedule,
        so a person decides and "Keep" adds it to the schedule.
        """

        if request.schedule_id or not request.work_id:
            return None
        lead = self.lead()
        hand_down_lifetime = (
            GrantLifetime.ONE_TIME
            if request.lifetime is GrantLifetime.ONE_TIME
            and (request.action_digest is not None or request.custody_token is not None)
            else GrantLifetime.TASK
        )
        spec = self._spec(
            subject=request.subject,
            target=request.target,
            level=request.level,
            lifetime=hand_down_lifetime,
            task_id=request.work_id,
            granted_by=lead.type_subject(),
            reason=f"Asked for by {request.requester_agent_type}: {request.reason}",
            for_person_id=request.person_id,
            action_digest=request.action_digest if hand_down_lifetime is GrantLifetime.ONE_TIME else None,
            custody_token=request.custody_token if hand_down_lifetime is GrantLifetime.ONE_TIME else None,
        )
        try:
            grant = self.service.hand_down(
                lead, spec, task_id=request.work_id, person_id=request.person_id, disk=disk
            )
        except HandDownRefused as exc:
            logger.info(
                "The team lead cannot hand this access down; a person decides. "
                "event=access_request_to_person request_id=%s target=%s level=%s why=%s",
                request.request_id,
                request.target.id,
                request.level.value,
                exc,
            )
            return None
        if grant.status is GrantStatus.PENDING:
            return self._wait_for_review(request.model_copy(update={"grant_ids": (grant.grant_id,)}))
        granted = request.model_copy(
            update={
                "status": AccessRequestStatus.GRANTED,
                "grant_ids": (grant.grant_id,),
                "decided_by": lead.type_subject(),
                "decided_at_utc": self.service.clock(),
            }
        )
        self.service.store.create_request(granted)
        self._stored(granted)
        self._notify_hand_down(grant)
        return RequestOutcome(
            f"{self.lead_agent_type} gave you {LEVEL_WORDS[grant.level]} access to "
            f"{self.target_name(grant.target)} for this task. Retry the call.",
            request=granted,
            grant=grant,
        )

    def _wait_for_review(self, request: AccessRequestV1) -> RequestOutcome:
        self.service.store.create_request(request)
        self.inbox.open_review(request)
        self._stored(request)
        logger.info(
            "Access request waits for a person. event=access_request_waiting request_id=%s agent_type=%s "
            "target=%s level=%s person_lacks_access=%s",
            request.request_id,
            request.requester_agent_type,
            request.target.id,
            request.level.value,
            request.person_lacks_access,
        )
        who = "a team administrator" if request.person_lacks_access else "a person who can give it"
        return RequestOutcome(
            f"Your request for {LEVEL_WORDS[request.level]} access to {self.target_name(request.target)} "
            f"waits for {who}.",
            request=request,
        )

    def _notify_hand_down(self, grant: GrantV1) -> None:
        """Tell the person at the root of the grant's chain about lasting access handed on (decision D3).

        Access added to one task is not announced ("access follows the work":
        workers get access for each task from what the person let the team
        lead hand on, and a notice per task would bury the ones that matter);
        the Access page lists it while the task runs.
        """

        if grant.lifetime in TASK_BOUND_LIFETIMES:
            return
        root = self.service.chain(grant)[0]
        giver = self.subject_name(grant.granted_by)
        recipient = self.subject_name(grant.subject)
        person = root.granted_by.id if root.granted_by.kind is SubjectKind.USER else None
        notice = AccessNoticeV1(
            notice_id=new_id("access_notice"),
            team_id=self.service.team_id,
            kind=AccessNoticeKind.HAND_DOWN,
            recipient_person_id=person,
            recipient_roles=() if person else (PERSON_ROLE_ADMIN,),
            title=f"{giver} gave {recipient} {LEVEL_WORDS[grant.level]} access to {self.target_name(grant.target)}",
            summary=(
                f"{giver} used access you gave it to hand this on without asking. "
                f"Lifetime: {grant.lifetime.value.replace('_', ' ')}. Reason: {grant.reason or 'none given'}. "
                "You can revoke it; nothing else is needed."
            ),
            grant_id=grant.grant_id,
            created_at_utc=self.service.clock(),
        )
        try:
            self.inbox.send_notice(notice)
        except Exception:  # noqa: BLE001 - the grant stands; the missing notice is logged
            logger.exception(
                "Could not send a hand-down notice. event=access_notice_failed grant_id=%s", grant.grant_id
            )

    # -- staged changes (access_control.changes) ----------------------------------

    def change_target(self, kind: str) -> tuple[TargetRefV1, AccessLevel]:
        resolution = self.service.catalog.resolve_change(kind)
        if resolution is None:
            raise HandDownRefused(f"{kind} is not a kind of change in the tool catalog.")
        return TargetRefV1(kind=TargetKind.OPERATION, id=f"{resolution.tool_id}#{resolution.operation}"), resolution.level

    def submit_change(
        self,
        *,
        requester: AgentPrincipal,
        person: PersonPrincipal | None,
        proposal: ChangeProposalV1,
        reason: str,
        task_id: str | None = None,
        conversation_id: str | None = None,
        tool_use_id: str | None = None,
    ) -> RequestOutcome:
        """Ask to apply one exact staged change; applies at once only with held access."""

        target, level = self.change_target(proposal.kind)
        agent_holds = self.service.holds(
            requester,
            target,
            level,
            task_id=requester.work_id,
            person_id=person.person_id if person else None,
        )
        person_holds = person is None or self.service.holds(
            person,
            target,
            level,
            task_id=requester.work_id,
            agent_type=requester.agent_type,
        )
        if agent_holds and person_holds:
            return RequestOutcome(f"You may make this change: {proposal.title}.", already_held=True)
        request = AccessRequestV1(
            request_id=new_id("access_req"),
            team_id=self.service.team_id,
            kind=AccessRequestKind.CHANGE,
            change=proposal,
            requester_agent_id=requester.agent_id,
            requester_agent_type=requester.agent_type,
            person_id=person.person_id if person else None,
            subject=requester.type_subject(),
            target=target,
            level=level,
            reason=reason,
            task_id=task_id,
            work_id=requester.work_id,
            conversation_id=conversation_id,
            tool_use_id=tool_use_id,
            created_at_utc=self.service.clock(),
        )
        self._check(request)
        self.service.store.create_request(request)
        self.inbox.open_review(request)
        self._stored(request)
        logger.info(
            "Staged change waits for a person. event=change_request_waiting request_id=%s kind=%s change_id=%s",
            request.request_id,
            proposal.kind,
            proposal.change_id,
        )
        return RequestOutcome(f"{proposal.title}: waiting for a person to approve it.", request=request)

    def submit_person_change(
        self, *, requester: PersonPrincipal, proposal: ChangeProposalV1, reason: str
    ) -> AccessRequestV1:
        """A person asks for a change someone else decides (a file sent into their folder).

        Only kinds trusted code applies at the decision may be asked for this
        way, because no agent waits to apply them afterwards.
        """

        if proposal.kind not in self.appliers:
            raise HandDownRefused(f"{proposal.kind} is not a change a person can ask for.")
        target, level = self.change_target(proposal.kind)
        request = AccessRequestV1(
            request_id=new_id("access_req"),
            team_id=self.service.team_id,
            kind=AccessRequestKind.CHANGE,
            change=proposal,
            requested_by_person_id=requester.person_id,
            person_id=requester.person_id,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=requester.person_id),
            target=target,
            level=level,
            reason=str(reason or "").strip() or proposal.title,
            created_at_utc=self.service.clock(),
        )
        self.service.store.create_request(request)
        self.inbox.open_review(request)
        logger.info(
            "A person's change waits for a decision. event=person_change_waiting request_id=%s kind=%s by=%s owner=%s",
            request.request_id,
            proposal.kind,
            requester.person_id,
            proposal.owner_person_id,
        )
        return request

    def _subject_person_holds_reusable(self, request: AccessRequestV1, viewer: PersonPrincipal) -> bool:
        """Whether ``request.person_id`` currently holds reusable access to the requested target."""

        assert request.person_id is not None
        if viewer.person_id == request.person_id:
            subject = viewer
        else:
            roles: tuple[str, ...] | None = None
            if self.person_roles_of is not None:
                roles = self.person_roles_of(request.person_id)
                if not roles:
                    return False
            else:
                stored = self.service.store.team_person(self.service.team_id, request.person_id)
                if stored is not None:
                    if not stored.roles:
                        return False
                    roles = stored.roles
                else:
                    roles = (PERSON_ROLE_MEMBER,)
            subject = PersonPrincipal(request.person_id, self.service.team_id, roles)
        return self.service.holds(
            subject, request.target, request.level, task_id=request.work_id, include_one_time=False
        )

    def may_decide(self, person: PersonPrincipal, request: AccessRequestV1) -> bool:
        """Who decides a request (decision D13: people authorize their own work).

        - A staged change: its owner, or anyone who could give the level
          (administrators for team and platform kinds).
        - Access for work for a person who still holds reusable access: only
          that person. What an agent may do for someone is theirs to authorize;
          an administrator does not decide it for them.
        - Access the person lacks (including when they no longer hold reusable
          access while the request waits), and work for nobody: anyone who
          could give it (administrators for team targets); approving then gives
          the person the access too.
        """

        work_id = request.work_id
        if request.change is not None and request.change.owner_person_id == person.person_id:
            return True
        if request.kind is AccessRequestKind.ACCESS and request.person_id and not request.person_lacks_access:
            if self._subject_person_holds_reusable(request, person):
                return request.person_id == person.person_id
        if self.service.person_owned(request.target.id):
            # A person's own tool belongs to the person the request is for,
            # never to the reviewer (``AccessService.person_owner``).
            return bool(request.person_id) and self.service.may_give(
                person, request.target, request.level, task_id=work_id, for_person_id=request.person_id
            )
        return self.service.may_give(person, request.target, request.level, task_id=work_id)

    def may_change_directly(self, person: PersonPrincipal, kind: str) -> bool:
        """Whether a person may make a change of this kind in the gateway's own controls.

        The same people who could approve it in the Inbox: anyone who could
        give the change kind's level (administrators for platform kinds).
        """

        target, level = self.change_target(kind)
        return self.service.may_give(person, target, level, task_id=None)

    def claim_change(self, request_id: str) -> AccessRequestV1:
        """Use an approved change's approval once, just before trusted code applies it."""

        try:
            return self.service.store.claim_change(request_id, at=self.service.clock())
        except AccessStoreConflict as exc:
            raise HandDownRefused(str(exc)) from exc

    # -- deciding ---------------------------------------------------------------

    def waiting_request(self, request_id: str) -> AccessRequestV1:
        request = self.service.store.get_request(request_id)
        if request is None or request.team_id != self.service.team_id:
            raise HandDownRefused("There is no such access request in this team.")
        if request.status is not AccessRequestStatus.WAITING:
            raise HandDownRefused(f"That access request was already {request.status.value}.")
        return request

    def decide(
        self,
        request_id: str,
        reviewer: PersonPrincipal,
        choice: AccessReviewChoice,
        *,
        note: str = "",
        kept_item_ids: tuple[str, ...] = (),
        keep: bool | None = None,
        keep_hours: int | None = None,
        hand_on: bool | None = None,
    ) -> AccessRequestV1:
        """Record a person's decision on a waiting request and create its grants.

        ``keep`` is the review card's "Keep for later tasks" box for an access
        request: off gives the access for the task only, on as asked; None
        follows the choice (``approve_task`` is the task-only choice chat
        buttons use). ``keep_hours`` limits kept access to that many hours
        (None: as asked, normally until removed). ``hand_on`` lets the team
        lead hand the access on to its workers' tasks without asking (only on
        the team lead's own requests); None means yes, because workers get
        access only from the team lead ("access follows the work"; owner's
        decision 2026-09-30: the box starts ticked). The web card sends the
        box as ticked or not. ``kept_item_ids`` are the rows of a change (a
        proposal) the reviewer kept; the others last for the task.

        Each request is decided once. A decision stores its grants and its
        outcome in one transaction (``AccessRepository.decision_transaction``):
        a second decision made at the same moment (a double click, a chat
        button and the web card, two reviewers) waits and then finds the
        request decided, other writers never see a grant before its outcome,
        and a decision that fails stores nothing. A change applied at the
        decision does work outside the database first, so it claims the
        request instead (``_apply_with_claim``).

        A decision refused when applying its folder target (a file path or a
        misspelling) stores nothing in that transaction and is then closed as
        refused in a second one (``_close_refused``). That one closes the
        request only while it still waits, so a deny, withdrawal or other
        decision stored between the two wins and this decision is refused as
        already made.
        """

        if keep_hours is not None and (
            isinstance(keep_hours, bool) or not isinstance(keep_hours, int) or not 1 <= keep_hours <= MAX_REQUEST_HOURS
        ):
            raise HandDownRefused(f"Keep access for between 1 and {MAX_REQUEST_HOURS} hours, or until removed.")

        request = self.waiting_request(request_id)
        choice = self._checked_choice(request, reviewer, choice)
        decided = Decided(reviewer, choice, note, self.service.clock(), kept_item_ids, keep, keep_hours, hand_on)
        applier = self._applier(request, choice)
        if applier is not None:
            finished = self._apply_with_claim(request_id, applier, decided)
        else:
            finished = self._decide_in_one_transaction(request_id, decided)
        self._decided(finished)
        return finished

    def _checked_choice(
        self, request: AccessRequestV1, reviewer: PersonPrincipal, choice: AccessReviewChoice
    ) -> AccessReviewChoice:
        """Refuse a decision this reviewer may not make, before anything is stored."""

        if request.kind is AccessRequestKind.CHANGE:
            return self._checked_change_choice(request, reviewer, choice)
        if not self.may_decide(reviewer, request):
            raise HandDownRefused(
                "Only the person this work is for decides this request."
                if request.person_id
                and not request.person_lacks_access
                and self._subject_person_holds_reusable(request, reviewer)
                else "Only someone who can give this access decides this request."
            )
        if choice is not AccessReviewChoice.DENY and before_work_ids(request):
            raise HandDownRefused(SAVED_BEFORE_WORK_IDS)
        if choice is AccessReviewChoice.APPROVE_TASK and not request.work_id:
            raise HandDownRefused("This request is not for a task, so it cannot be approved for one task only.")
        return AccessReviewChoice.APPROVE if choice is AccessReviewChoice.APPROVE_ALL else choice

    def _checked_change_choice(
        self, request: AccessRequestV1, reviewer: PersonPrincipal, choice: AccessReviewChoice
    ) -> AccessReviewChoice:
        assert request.change is not None
        if choice not in {AccessReviewChoice.APPROVE, AccessReviewChoice.APPROVE_ALL, AccessReviewChoice.DENY}:
            raise HandDownRefused("A staged change is approved as it is or denied.")
        if not self.may_decide(reviewer, request):
            raise HandDownRefused("Only a team administrator, or the person the change is for, can decide it.")
        applied_here = request.change.kind in APPLIED_AT_DECISION
        if choice is not AccessReviewChoice.DENY and applied_here and request.change.kind not in self.appliers:
            raise HandDownRefused(
                "This change is applied when it is approved in the gateway; decide it in the Inbox or in chat."
            )
        return choice

    def _applier(self, request: AccessRequestV1, choice: AccessReviewChoice) -> ChangeApplier | None:
        """The applier of an approved change applied at the decision; None for everything else."""

        if request.change is None or choice is AccessReviewChoice.DENY:
            return None
        return self.appliers.get(request.change.kind)

    # -- deciding in one transaction --------------------------------------------------

    def _decide_in_one_transaction(self, request_id: str, decided: "Decided") -> AccessRequestV1:
        """Store the decision's grants and its outcome together (see ``decide``)."""

        target_kind: TargetKind | None = None
        target_id = ""
        try:
            with self.service.store.decision_transaction(request_id, at=decided.at) as request:
                target_kind = request.target.kind
                target_id = request.target.id
                finished = self._outcome(request, decided)
                self.service.store.finish_request(finished)
        except DecisionInProgress as exc:
            raise HandDownRefused(DECIDING_NOW) from exc
        except AccessStoreConflict as exc:
            raise HandDownRefused(str(exc)) from exc
        except FolderTargetRefused as exc:
            logger.warning(
                "An access decision was refused when applying its folder target; nothing was granted and the request "
                "is closed. event=%s request_id=%s by=%s target=%s reason=%s",
                CLOSED_REFUSED_EVENT,
                request_id,
                decided.reviewer.person_id,
                target_id,
                exc,
            )
            return self._close_refused(request_id, decided, str(exc))
        except HandDownRefused as exc:
            event = (
                "access_decision_folder_target_refused"
                if target_kind in {TargetKind.FOLDER, TargetKind.FILE}
                else "access_decision_refused"
            )
            logger.warning(
                "An access decision was refused; nothing was changed. event=%s "
                "request_id=%s by=%s target=%s reason=%s",
                event,
                request_id,
                decided.reviewer.person_id,
                target_id,
                exc,
            )
            raise
        except Exception as exc:
            # A lost PostgreSQL commit answer may hide an outcome that was stored.
            stored = None
            if store_unavailable(exc):
                stored = self.outcome_stored_despite(exc, request_id, decided.reviewer, decided.at)
            if stored is None:
                self._not_saved(exc, request_id, decided.reviewer)
                raise
            finished = stored
        return finished

    @staticmethod
    def _not_saved(error: Exception, request_id: str, reviewer: PersonPrincipal) -> None:
        """Log a decision that failed for a reason other than an access rule (call inside ``except``).

        A busy or unreachable database is raised to the person as a plain
        refusal they can act on (the gateway shows refusals); anything else
        returns, and the caller raises it again as it was.
        """

        logger.error(
            "An access decision could not be saved; nothing was changed. event=access_decision_failed "
            "request_id=%s by=%s error_type=%s error=%s",
            request_id,
            reviewer.person_id,
            type(error).__name__,
            error,
        )
        if store_unavailable(error):
            raise HandDownRefused(DECISION_NOT_SAVED) from error

    @staticmethod
    def _refused_outcome(request: AccessRequestV1, decided: "Decided", reason: str) -> AccessRequestV1:
        """A decision whose target was refused when applying: closed with the reason, nothing granted.

        ``grant_ids`` stay as the waiting request had them (a hand-down that
        waited for this approval), so the record still links to that grant;
        closing the request denies it (``finish_request``).
        """

        return request.model_copy(
            update={
                **decided.fields(),
                "status": AccessRequestStatus.REFUSED,
                "apply_error": reason[:2000],
            }
        )

    def _close_refused(
        self,
        request_id: str,
        decided: "Decided",
        reason: str,
        *,
        request: AccessRequestV1 | None = None,
        claim: DecisionClaim | None = None,
    ) -> AccessRequestV1:
        """Close a waiting request as REFUSED with zero stored grants and the apply-time reason."""

        if claim is not None:
            assert request is not None
            return self._close_refused_with_claim(request, decided, reason, claim)
        try:
            with self.service.store.decision_transaction(request_id, at=decided.at) as waiting:
                refused = self._refused_outcome(waiting, decided, reason)
                finished = self.service.store.finish_request(refused)
            return finished
        except DecisionInProgress as exc:
            raise HandDownRefused(DECIDING_NOW) from exc
        except AccessStoreConflict as exc:
            raise HandDownRefused(str(exc)) from exc
        except Exception as exc:
            stored = None
            if store_unavailable(exc):
                stored = self.outcome_stored_despite(exc, request_id, decided.reviewer, decided.at)
            if stored is None:
                self._not_saved(exc, request_id, decided.reviewer)
                raise
            return stored

    def _close_refused_with_claim(
        self,
        request: AccessRequestV1,
        decided: "Decided",
        reason: str,
        claim: DecisionClaim,
    ) -> AccessRequestV1:
        """Close a claimed change request as REFUSED; release the claim if storing fails."""

        refused = self._refused_outcome(request, decided, reason)
        try:
            return self.service.store.finish_request(refused, claim_id=claim.claim_id)
        except BaseException as exc:
            if isinstance(exc, Exception) and store_unavailable(exc):
                stored = self.outcome_stored_despite(exc, request.request_id, decided.reviewer, decided.at)
                if stored is not None:
                    return stored
            self._release(claim, decided.reviewer, exc)
            if isinstance(exc, AccessStoreConflict):
                raise HandDownRefused(str(exc)) from exc
            if isinstance(exc, Exception) and not isinstance(exc, HandDownRefused):
                self._not_saved(exc, request.request_id, decided.reviewer)
            raise

    def _outcome(self, request: AccessRequestV1, decided: "Decided") -> AccessRequestV1:
        """The decided request; an approved access request's grants are stored on the way."""

        if request.kind is AccessRequestKind.CHANGE:
            return self._change_outcome(request, decided)
        if decided.choice is AccessReviewChoice.DENY:
            return request.model_copy(update={**decided.fields(), "status": AccessRequestStatus.DENIED})
        given = self._approve(request, decided)
        return request.model_copy(
            update={
                **decided.fields(),
                "status": AccessRequestStatus.GRANTED,
                "grant_ids": tuple(grant.grant_id for grant in given),
            }
        )

    def _change_outcome(self, request: AccessRequestV1, decided: "Decided") -> AccessRequestV1:
        """A change is approved as staged (with the rows the reviewer kept) or denied."""

        assert request.change is not None
        denied = decided.choice is AccessReviewChoice.DENY
        keepable = {item.item_id for item in request.change.items if item.keepable}
        kept = tuple(sorted(keepable)) if decided.choice is AccessReviewChoice.APPROVE_ALL else decided.kept_item_ids
        return request.model_copy(
            update={
                **decided.fields(),
                "status": AccessRequestStatus.DENIED if denied else AccessRequestStatus.GRANTED,
                "kept_item_ids": tuple(item for item in kept if item in keepable),
                "keep_hours": decided.keep_hours,
            }
        )

    def _approve(self, request: AccessRequestV1, decided: "Decided") -> list[GrantV1]:
        """The grants that serve an approved access request, stored inside the decision's transaction.

        They include grants already in force that cover the request
        (``access_control.grant_entries``). The request's other hand-downs
        waiting for approval are denied when its outcome is stored
        (``AccessRepository.finish_request``).
        """

        reviewer, choice, keep = decided.reviewer, decided.choice, decided.keep
        pending = [grant for grant in self._grants(request) if grant.status is GrantStatus.PENDING]
        if choice is AccessReviewChoice.APPROVE and keep is not False and pending:
            return [self.service.approve_pending(reviewer, grant.grant_id) for grant in pending]
        level = AccessLevel.READ if choice is AccessReviewChoice.APPROVE_READ else request.level
        lifetime, expires_at = self._chosen_lifetime(request, choice, keep, decided.keep_hours)
        reviewer_ref = SubjectRefV1(kind=SubjectKind.USER, id=reviewer.person_id)
        person_needs_grant = request.person_lacks_access or (
            bool(request.person_id) and not self._subject_person_holds_reusable(request, reviewer)
        )
        specs = self.approval_specs(
            request,
            level=level,
            lifetime=lifetime,
            expires_at=expires_at,
            granted_by=reviewer_ref,
            hand_on=decided.hand_on is not False,
            person_lacks_access=person_needs_grant,
        )
        return self._give_specs(request, reviewer, specs)

    def _give_specs(self, request: AccessRequestV1, reviewer: PersonPrincipal, specs: list[GrantV1]) -> list[GrantV1]:
        """Store the approval's grants with the reviewer's authority."""

        # The person's own grant first: an agent's grant for their work needs it.
        specs.sort(key=lambda spec: spec.subject.kind is not SubjectKind.USER)
        lead_subject = self.lead().type_subject()
        kept_by_lead = any(spec.subject == lead_subject for spec in specs) and request.subject != lead_subject
        given: list[GrantV1] = []
        for spec in specs:
            spec = spec.model_copy(update={"approval_id": request.request_id})
            if kept_by_lead and spec.subject == request.subject:
                grant = self._worker_task_grant(request, reviewer, spec)
            else:
                grant = self.service.grant_by_person(reviewer, spec)
            given.append(grant)
        return given

    def _worker_task_grant(self, request: AccessRequestV1, reviewer: PersonPrincipal, spec: GrantV1) -> GrantV1:
        """The worker's grant for this task when the person keeps its request for the team lead.

        Normally handed down from what the team lead now keeps, so removing
        that also ends it. When the team lead is blocked from a path inside
        the folder, it may not pass the folder on
        (``HandDownBlockedInside``), but the person has just approved this
        worker's request: the worker gets this task's grant on the person's
        authority, exactly as "approve for this task only" gives it, and the
        team lead keeps its access for later tasks. Any other refusal stays a
        refusal.
        """

        try:
            return self.service.hand_down(self.lead(), spec, task_id=request.work_id, person_id=request.person_id)
        except HandDownBlockedInside as exc:
            logger.warning(
                "The team lead is blocked inside the approved folder, so the worker's task access is given on "
                "the reviewer's authority. event=approval_worker_grant_by_person request_id=%s by=%s "
                "worker_type=%s target=%s blocked_paths=%s block_ids=%s",
                request.request_id,
                reviewer.person_id,
                request.requester_agent_type,
                spec.target.id,
                ",".join(exc.blocked_paths),
                ",".join(exc.block_ids),
            )
            return self.service.grant_by_person(reviewer, spec)

    def _chosen_lifetime(
        self, request: AccessRequestV1, choice: AccessReviewChoice, keep: bool | None, keep_hours: int | None
    ) -> tuple[GrantLifetime, datetime | None]:
        """How long approved access lasts: this task, a set time, or as asked."""

        if (choice is AccessReviewChoice.APPROVE_TASK or keep is False) and request.work_id:
            return GrantLifetime.TASK, None
        if keep_hours is not None:
            return GrantLifetime.UNTIL, self.service.clock() + timedelta(hours=keep_hours)
        return request.lifetime, request.expires_at_utc

    def _grants(self, request: AccessRequestV1) -> list[GrantV1]:
        return [grant for grant_id in request.grant_ids if (grant := self.service.store.get(grant_id)) is not None]

    # -- changes applied at the decision (claims) -------------------------------------

    def _apply_with_claim(self, request_id: str, applier: ChangeApplier, decided: "Decided") -> AccessRequestV1:
        """Claim the request, let the applier do its work and store the outcome under the claim.

        The applier writes files, programs or MCP records before its
        transaction, so the claim keeps any other decision away meanwhile
        (``AccessRepository.decision_transaction`` refuses while it is
        current). The applier takes back its own work when it fails; the
        claim is then given up, so the request waits again.
        """

        request, claim = self._claim(request_id)
        finished = self._change_outcome(request, decided)
        try:
            applied = applier.apply(request, decided.reviewer, finished, claim)
        except DecisionRecoveryPending:
            # Its durable recovery record must establish what committed before
            # files are removed or a new decision takes over.
            raise
        except FolderTargetRefused as exc:
            logger.warning(
                "A change decision was refused when applying its folder target; nothing was applied and the request "
                "is closed. event=%s request_id=%s kind=%s by=%s reason=%s",
                CLOSED_REFUSED_EVENT,
                request_id,
                request.change.kind if request.change else "",
                decided.reviewer.person_id,
                exc,
            )
            return self._close_refused(request_id, decided, str(exc), request=request, claim=claim)
        except BaseException as exc:
            self._release(claim, decided.reviewer, exc)
            if isinstance(exc, AccessStoreConflict):
                raise HandDownRefused(str(exc)) from exc
            if isinstance(exc, Exception) and not isinstance(exc, HandDownRefused):
                self._not_saved(exc, request_id, decided.reviewer)
            raise
        assert request.change is not None
        logger.info(
            "Change approved and applied. event=change_applied_at_decision request_id=%s kind=%s by=%s grants=%s",
            applied.request_id,
            request.change.kind,
            decided.reviewer.person_id,
            ",".join(applied.grant_ids),
        )
        return applied

    def _claim(self, request_id: str) -> tuple[AccessRequestV1, DecisionClaim]:
        """Claim the waiting request for a decision with work outside the database; returns it and the claim."""

        claim = DecisionClaim(request_id=request_id, claim_id=new_id("decision"))
        now = self.service.clock()
        try:
            request = self.service.store.claim_decision(
                request_id,
                claim_id=claim.claim_id,
                at=now,
                until=now + timedelta(seconds=DECISION_CLAIM_SECONDS),
            )
        except DecisionInProgress as exc:
            raise HandDownRefused(DECIDING_NOW) from exc
        except AccessStoreConflict as exc:
            raise HandDownRefused(str(exc)) from exc
        return request, claim

    def renew_claim(self, claim: DecisionClaim) -> None:
        """Extend this decision's claim before or after a long step; raises if the decision lost it.

        A decision that lost its claim (the request was closed, or the claim
        ran out and another decision took it) must stop before it changes
        anything else.
        """

        self.service.store.renew_decision(
            claim, until=self.service.clock() + timedelta(seconds=DECISION_CLAIM_SECONDS)
        )

    def outcome_stored_despite(
        self, error: BaseException, request_id: str, reviewer: PersonPrincipal, decided_at: datetime | None
    ) -> AccessRequestV1 | None:
        """The outcome an applier stored although storing it reported ``error``, or None.

        A PostgreSQL connection that drops while the outcome commits may have
        committed it. The stored request is this decision's outcome when it no
        longer waits and records this reviewer at this decision's time; then
        the applier keeps its work. A failed read leaves the outcome unknown,
        never rolled back: appliers preserve their files and their durable
        recovery record until the gateway can reconcile it.
        """

        if decided_at is None:
            return None
        try:
            stored = self.service.store.get_request(request_id)
        except Exception as exc:  # noqa: BLE001 - preserve effects until the store answers
            logger.exception(
                "Could not confirm an access decision's outcome; its external work is kept for reconciliation. "
                "event=access_decision_readback_failed request_id=%s",
                request_id,
            )
            raise DecisionOutcomeUnknown(DECISION_UNCONFIRMED) from exc
        if (
            stored is None
            or stored.status
            not in {AccessRequestStatus.GRANTED, AccessRequestStatus.DENIED, AccessRequestStatus.REFUSED}
            or stored.decided_by != SubjectRefV1(kind=SubjectKind.USER, id=reviewer.person_id)
            or stored.decided_at_utc != decided_at
        ):
            return None
        logger.warning(
            "Storing an access decision reported a failure, but the decision was stored; it stands. "
            "event=access_decision_stored_despite_error request_id=%s status=%s error=%s",
            request_id,
            stored.status.value,
            type(error).__name__,
        )
        return stored

    def recovery_record(
        self, claim: DecisionClaim, finished: AccessRequestV1, effects: dict[str, object]
    ) -> DecisionRecovery:
        return DecisionRecovery(
            claim, finished, effects, self.service.clock() + timedelta(seconds=DECISION_CLAIM_SECONDS)
        )

    def clear_recovery(self, claim: DecisionClaim) -> None:
        """A known outcome stands even if deleting its recovery record needs another pass."""

        try:
            self.service.store.clear_decision_recovery(claim)
        except Exception:  # noqa: BLE001 - the durable record is retried by Inbox maintenance
            logger.exception(
                "The decision stands; its recovery record will be cleared by the Inbox. "
                "event=access_decision_recovery_clear_failed request_id=%s claim_id=%s",
                claim.request_id, claim.claim_id,
            )

    def reconcile_decision(
        self,
        recovery: DecisionRecovery,
        reconcile: Callable[[DecisionRecovery, AccessRequestV1 | None, bool], AccessRequestV1 | None],
        *,
        require_record: bool = False,
        skip_live_claim: bool | None = None,
        release_claim: bool = True,
    ) -> AccessRequestV1 | None:
        """Check the outcome and claim without a takeover racing the local cleanup."""

        try:
            with self.service.store.decision_cleanup_transaction(
                recovery.claim,
                require_record=require_record,
                skip_live_claim=skip_live_claim,
                now=self.service.clock(),
                release_claim=release_claim,
            ) as state:
                if state is None:
                    return None
                current, elsewhere, latest = state
                return reconcile(latest or recovery, current, elsewhere)
        except Exception as exc:
            logger.exception(
                "Could not reconcile an access decision; its external work is kept for the next Inbox pass. "
                "event=access_decision_recovery_deferred request_id=%s claim_id=%s",
                recovery.claim.request_id, recovery.claim.claim_id,
            )
            if store_unavailable(exc):
                raise DecisionOutcomeUnknown(DECISION_UNCONFIRMED) from exc
            raise DecisionRecoveryPending(
                "The decision could not be completed. Some files still need cleanup; check its Inbox card "
                "after storage is available again."
            ) from exc

    def recover_decisions(self) -> None:
        """Resume durable reconciliation after an outage or a gateway restart, never grant access."""

        for recovery in self.service.store.decision_recoveries(self.service.team_id, now=self.service.clock()):
            assert recovery.finished.change is not None
            try:
                applier = self.appliers[recovery.finished.change.kind]
                self.reconcile_decision(
                    recovery,
                    lambda latest, current, elsewhere: applier.recover(self, latest, current, elsewhere),
                    require_record=True,
                    skip_live_claim=True,
                )
                logger.info(
                    "Reconciled an access decision's external work. event=access_decision_recovered "
                    "request_id=%s claim_id=%s",
                    recovery.claim.request_id, recovery.claim.claim_id,
                )
            except Exception:  # noqa: BLE001 - one failed recovery must not stop the other Inbox work
                logger.exception(
                    "Could not reconcile an access decision; it will be checked again. "
                    "event=access_decision_recovery_failed request_id=%s claim_id=%s",
                    recovery.claim.request_id, recovery.claim.claim_id,
                )

    def _release(self, claim: DecisionClaim, reviewer: PersonPrincipal, error: BaseException) -> None:
        """Give up the claim of an applied change that failed (its applier took back its own work)."""

        released = False
        try:
            released = self.service.store.release_decision(claim.request_id, claim.claim_id)
        except Exception:  # noqa: BLE001 - logged; the claim runs out by itself
            logger.exception(
                "Could not give up the claim of a change that failed to apply; it runs out by itself. "
                "event=access_decision_release_failed request_id=%s claim_id=%s",
                claim.request_id,
                claim.claim_id,
            )
        logger.warning(
            "A change applied at the decision failed; the request waits again unless it was closed meanwhile. "
            "event=access_decision_abandoned request_id=%s claim_id=%s by=%s error=%s claim_released=%s",
            claim.request_id,
            claim.claim_id,
            reviewer.person_id,
            type(error).__name__,
            released,
        )

    def _decided(self, finished: AccessRequestV1) -> None:
        """Log a stored outcome and close its review (after the outcome is stored)."""

        logger.info(
            "Access request decided. event=access_request_decided request_id=%s status=%s decision=%s by=%s grants=%s",
            finished.request_id,
            finished.status.value,
            finished.decision.value if finished.decision else None,
            finished.decided_by.id if finished.decided_by else None,
            ",".join(finished.grant_ids),
        )
        self.inbox.request_finished(finished)

    def close_requests_saved_before_work_ids(self) -> list[str]:
        """Withdraw waiting requests for one task saved before the upgrade (the team lead's startup check).

        Their tasks ended with the restart, so nobody can approve them
        (``before_work_ids``); each one is logged as a warning.
        """

        closed: list[str] = []
        for request in self.service.store.list_requests(self.service.team_id, status=AccessRequestStatus.WAITING):
            if not before_work_ids(request):
                continue
            logger.warning(
                "A waiting request for one task was saved before the upgrade; withdrawing it. "
                "event=access_request_before_work_ids_withdrawn request_id=%s requester=%s target=%s task_id=%s",
                request.request_id,
                request.requester_name,
                request.target.id,
                request.task_id,
            )
            self.withdraw(request.request_id, why=SAVED_BEFORE_WORK_IDS)
            closed.append(request.request_id)
        return closed

    def withdraw(
        self,
        request_id: str,
        *,
        why: str,
        expected_requester_agent_id: str | None = None,
    ) -> AccessRequestV1:
        """The waiting task ended or moved first (or its person left); close the review.

        A decision in progress holds the store's write lock, so the withdrawal
        waits for it and then finds the request decided. A change applied at
        the decision does its outside work before its transaction: the
        withdrawal closes the request even while it runs, and that decision
        then fails to store its outcome and takes back its work. When
        ``expected_requester_agent_id`` is given, the withdrawal is refused if
        the request has already been rebound to another agent. Waiting
        hand-downs are denied in the same transaction
        (``AccessRepository.finish_request``).
        """

        request = self.waiting_request(request_id)
        if expected_requester_agent_id is not None and request.requester_agent_id != expected_requester_agent_id:
            raise HandDownRefused(REQUEST_MOVED_REFUSAL.format(request_id=request_id))
        withdrawn = request.model_copy(
            update={
                "status": AccessRequestStatus.WITHDRAWN,
                "decision_note": why,
                "decided_at_utc": self.service.clock(),
            }
        )
        try:
            self.service.store.finish_request(
                withdrawn,
                expected_requester_agent_id=expected_requester_agent_id,
            )
        except AccessStoreConflict as exc:
            raise HandDownRefused(str(exc)) from exc
        self._decided(withdrawn)
        return withdrawn

    # -- agents handing on, restricting and revoking ---------------------------

    def give(
        self,
        grantor: AgentPrincipal,
        *,
        recipient: SubjectRefV1,
        target: TargetRefV1,
        level: AccessLevel,
        reason: str,
        lifetime: GrantLifetime = GrantLifetime.UNTIL_REVOKED,
        hours: int | None = None,
        task_id: str | None = None,
        person: PersonPrincipal | None = None,
        conversation_id: str | None = None,
    ) -> RequestOutcome:
        """Hand on access the grantor holds; waits for a person under "ask me each time".

        The recipient is a schedule (a scheduled job's access, given when the
        job is set up) or an agent type for one task; workers keep no lasting
        access of their own (``AccessService.worker_lasting_refusal``).
        """

        expires_at = self._check_request(target, lifetime, task_id, hours)
        recipient_name = self.subject_name(recipient)
        grant = self.service.hand_down(
            grantor,
            self._spec(
                subject=recipient,
                target=target,
                level=level,
                lifetime=lifetime,
                task_id=task_id,
                granted_by=grantor.type_subject(),
                reason=reason,
                expires_at=expires_at,
            ),
            task_id=task_id,
            person_id=person.person_id if person else None,
        )
        name = self.target_name(target)
        if grant.status is GrantStatus.ACTIVE:
            self._notify_hand_down(grant)
            return RequestOutcome(
                f"{recipient_name} now has {LEVEL_WORDS[level]} access to {name} (grant {grant.grant_id}).",
                grant=grant,
            )
        request = AccessRequestV1(
            request_id=new_id("access_req"),
            team_id=self.service.team_id,
            requester_agent_id=grantor.agent_id,
            requester_agent_type=grantor.agent_type,
            person_id=person.person_id if person else None,
            subject=recipient,
            target=target,
            level=level,
            lifetime=lifetime,
            expires_at_utc=expires_at,
            reason=reason,
            task_id=task_id,
            # give's task_id is the request a task grant is bound to.
            work_id=task_id,
            schedule_id=recipient.id.split("/", 1)[-1] if recipient.kind is SubjectKind.SCHEDULE else None,
            conversation_id=conversation_id,
            grant_ids=(grant.grant_id,),
            created_at_utc=self.service.clock(),
        )
        outcome = self._wait_for_review(request)
        return RequestOutcome(
            f"Giving {recipient_name} {LEVEL_WORDS[level]} access to {name} waits for a person's approval, "
            "because your access says to ask each time.",
            request=outcome.request,
            grant=grant,
        )

    def restrict(
        self,
        grantor: AgentPrincipal,
        *,
        recipient_agent_type: str,
        target: TargetRefV1,
        reason: str,
        task_id: str | None,
        person_id: str | None,
    ) -> GrantV1:
        """Block a worker from a target the grantor could have given it (section 4.8), in one request.

        ``task_id`` is the request the grantor works on (``AgentPrincipal.work_id``)
        and ``person_id`` the person it works for. They decide whether the
        grantor may restrict, and the block is bound to both: it counts only
        in that request (lifetime task, so it ends with the request) and only
        for that person's work. The person's other requests and other
        people's work keep the worker type's access. Lasting, team-wide
        blocks are people's (``block``); TeamLead proposes one with
        ``propose_access_change``.
        """

        if not task_id:
            raise HandDownRefused("A restriction is made for the request you are working on, and this call has none.")
        if recipient_agent_type == grantor.agent_type:
            raise HandDownRefused("Restrict other agents; to stop using a tool yourself, just do not call it.")
        if self.service.agent_role_of(recipient_agent_type) != AGENT_ROLE_WORKER:
            raise HandDownRefused("Agents can restrict only workers; people restrict team leads and system agents.")
        if not self.service.may_give(grantor, target, AccessLevel.READ, task_id=task_id, person_id=person_id):
            raise HandDownRefused(
                f"You can restrict only access you could give; you cannot give access to "
                f"{self.target_name(target, for_block=True)}."
            )
        self.service.check_folder_target(target, for_block=True)
        now = self.service.clock()
        block = GrantV1(
            grant_id=new_id("grant"),
            team_id=self.service.team_id,
            kind=GrantKind.BLOCK,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=agent_type_id(self.service.team_id, recipient_agent_type)),
            target=target,
            lifetime=GrantLifetime.TASK,
            task_id=task_id,
            for_person_id=person_id,
            granted_by=grantor.type_subject(),
            reason=reason,
            created_at_utc=now,
        )
        created = self.service.store.create(block)
        logger.info(
            "Access restricted for one request. event=access_restricted grant_id=%s by=%s recipient=%s target=%s "
            "task_id=%s person_id=%s",
            created.grant_id,
            grantor.agent_type,
            recipient_agent_type,
            target.id,
            task_id,
            person_id,
        )
        return created

    # -- people blocking and unblocking ------------------------------------------

    def block(
        self,
        person: PersonPrincipal,
        *,
        subject: SubjectRefV1,
        target: TargetRefV1,
        reason: str,
        hours: int | None = None,
        replace_block_id: str | None = None,
    ) -> GrantV1:
        """A person blocks an agent type, an agent or a person from a tool or operation.

        The person must be able to give access to the target (the access
        service decides: administrators for team tools, or a person holding
        access they may hand on). Blocking a person is administering people,
        so only owners and administrators may, and nobody blocks themselves.
        Replacing a stale operation block narrows an existing restriction:
        only whoever may remove it can do that, atomically and for the same
        subject and tool, keeping its original expiry.
        """

        if subject.kind not in BLOCKABLE_SUBJECTS:
            raise HandDownRefused("Block an agent type, one agent, a person, a role or the whole team.")
        if target.kind not in BLOCKABLE_TARGETS:
            raise HandDownRefused("Block a tool set, a tool, one of its operations, a folder or a file.")
        if not str(reason or "").strip():
            raise ValueError("Say why you are blocking it; people read the reason.")
        if hours is not None and not 1 <= hours <= MAX_REQUEST_HOURS:
            raise ValueError(f"A block for a limited time needs hours between 1 and {MAX_REQUEST_HOURS}.")
        # Raises HandDownRefused for targets outside the catalog.
        self.service.target_entities_for_ref(target)
        name = self.target_name(target, for_block=True)
        previous = self._replacement_block(person, replace_block_id, subject, target) if replace_block_id else None
        if previous is not None and hours is not None:
            raise ValueError("A replacement keeps the old block's expiry; leave out --hours.")
        if previous is None and subject.kind is SubjectKind.USER and subject.id == person.person_id:
            raise HandDownRefused("You cannot block yourself. Block the agent types you want to stop instead.")
        if previous is None and subject.kind in PEOPLE_SUBJECTS and not is_administrator(person.roles):
            raise HandDownRefused("Only an owner or an administrator can block a person, a role or the whole team.")
        if previous is None and not self.service.may_give(person, target, AccessLevel.READ, task_id=None):
            raise HandDownRefused(f"You can block only access you could give, and you cannot give access to {name}.")
        now = self.service.clock()
        block = GrantV1(
            grant_id=new_id("grant"),
            team_id=self.service.team_id,
            kind=GrantKind.BLOCK,
            subject=subject,
            target=target,
            lifetime=previous.lifetime if previous else (GrantLifetime.UNTIL if hours else GrantLifetime.UNTIL_REVOKED),
            expires_at_utc=previous.expires_at_utc if previous else (now + timedelta(hours=hours) if hours else None),
            task_id=previous.task_id if previous else None,
            uses_remaining=previous.uses_remaining if previous else None,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=person.person_id),
            reason=str(reason).strip(),
            created_at_utc=now,
        )
        owned_refusal = self.service.person_owned_refusal(person, block)
        if owned_refusal:
            raise HandDownRefused(owned_refusal)
        self.service.check_folder_target(target, for_block=True)
        created = self.service.store.replace_block(previous, block) if previous else self.service.store.create(block)
        logger.warning(
            "A person blocked access. event=access_blocked grant_id=%s by=%s subject=%s:%s target=%s expires_at=%s "
            "replaced_block_id=%s",
            created.grant_id,
            person.person_id,
            subject.kind.value,
            subject.id,
            target.id,
            created.expires_at_utc.isoformat() if created.expires_at_utc else None,
            replace_block_id,
        )
        return created

    def _replacement_block(
        self, person: PersonPrincipal, grant_id: str, subject: SubjectRefV1, target: TargetRefV1
    ) -> GrantV1:
        """Removal authority permits narrowing a stale block, never changing whom or what it covers."""

        previous = self._removable_block(person, grant_id)
        if previous.expires_at_utc is not None and previous.expires_at_utc <= self.service.clock():
            raise HandDownRefused("That block has expired; add a new block instead.")
        if missing_operation(self.service.catalog.tools, previous.target) is None:
            raise HandDownRefused("Replace only a block on an operation the tool no longer has.")
        if (
            subject != previous.subject
            or target.kind is not TargetKind.OPERATION
            or target.id.partition("#")[0] != previous.target.id.partition("#")[0]
        ):
            raise HandDownRefused("A replacement must block the same subject from a current operation of the same tool.")
        return previous

    @staticmethod
    def may_unblock(person: PersonPrincipal, block: GrantV1) -> bool:
        """The person who added a block, or an owner or administrator (see ``unblock``)."""

        return block.granted_by == SubjectRefV1(kind=SubjectKind.USER, id=person.person_id) or is_administrator(
            person.roles
        )

    def unblock(self, person: PersonPrincipal, grant_id: str) -> GrantV1:
        """Remove a block: the person who added it, or an owner or administrator.

        Removing a block widens access again, so the rule is narrower than for
        revoking a grant: holding access one could give is not enough, and an
        administrator who is blocked from the same tool can still remove it.
        """

        grant = self._removable_block(person, grant_id)
        actor = SubjectRefV1(kind=SubjectKind.USER, id=person.person_id)
        self.service.store.revoke(grant_id, actor=actor, at=self.service.clock())
        logger.warning(
            "A person removed a block. event=access_unblocked grant_id=%s by=%s subject=%s:%s target=%s",
            grant_id,
            person.person_id,
            grant.subject.kind.value,
            grant.subject.id,
            grant.target.id,
        )
        return self.service.store.get(grant_id) or grant

    def _removable_block(self, person: PersonPrincipal, grant_id: str) -> GrantV1:
        grant = self.service.store.get(grant_id)
        if grant is None or grant.team_id != self.service.team_id or grant.kind is not GrantKind.BLOCK:
            raise HandDownRefused("There is no such block in this team.")
        if grant.status is not GrantStatus.ACTIVE:
            raise HandDownRefused(f"That block was already {grant.status.value}.")
        if not self.may_unblock(person, grant):
            raise HandDownRefused("Only the person who added this block, or an owner or administrator, can remove it.")
        return grant

    @staticmethod
    def in_agent_reach(grant: GrantV1, *, task_id: str | None, person_id: str | None) -> bool:
        """Whether a grant belongs to the work an agent does now: request ``task_id`` for ``person_id``.

        The grant must be bound to this request and serve the same person's
        work (``for_person_id``; None is work for nobody). Lasting grants and
        blocks bound to no request are never in an agent's reach here.
        Scheduled-worker setup reconciles its lasting grants separately,
        after checking the schedule's owner.
        """

        return task_id is not None and grant.task_id == task_id and grant.for_person_id == person_id

    def revoke(
        self, grantor: AgentPrincipal, grant_id: str, *, task_id: str | None, person_id: str | None
    ) -> AgentRevocation:
        """Revoke access or a restriction the grantor's agent type gave for this request and person.

        ``task_id`` is the request the grantor works on and ``person_id`` the
        person it works for (``in_agent_reach``): a team lead working on one
        request never ends what it handed down for another request or another
        person's work (owner's decision 2026-10-19). Access goes as a whole
        entry (``access_control.grant_entries``): every grant in it that the
        grantor's type gave for this work. Parts a person gave stay, and the
        grantor is told to ask a person about them; grants of the entry bound
        to another request of the person stay with that request.
        """

        grant = self.service.store.get(grant_id)
        if grant is None or grant.team_id != self.service.team_id or is_standard_grant(grant_id):
            raise HandDownRefused("There is no such grant in this team.")
        if grant.granted_by != grantor.type_subject():
            raise HandDownRefused("You can revoke only access your agent type gave; ask a person for anything else.")
        if not self.in_agent_reach(grant, task_id=task_id, person_id=person_id):
            logger.info(
                "An agent's revocation outside its request was refused. event=agent_revoke_outside_request_refused "
                "grant_id=%s by=%s task_id=%s person_id=%s grant_task_id=%s grant_person_id=%s",
                grant_id,
                grantor.agent_type,
                task_id,
                person_id,
                grant.task_id,
                grant.for_person_id,
            )
            raise HandDownRefused(
                "You can revoke only what your agent type gave for the request you are working on and the person "
                "it works for. This one belongs to other work; a person can remove it."
            )
        in_reach = [
            held for held in self.service.entry_grants(grant) if self.in_agent_reach(held, task_id=task_id, person_id=person_id)
        ]
        own = [held.grant_id for held in in_reach if held.granted_by == grantor.type_subject()]
        others = [held.grant_id for held in in_reach if held.granted_by != grantor.type_subject()]
        if others:
            logger.info(
                "An agent removed the access it gave; a person's grants in the same entry stay. "
                "event=access_entry_partly_revoked by=%s revoked=%s remaining=%s",
                grantor.agent_type,
                ",".join(own),
                ",".join(others),
            )
        revoked = self.service.store.revoke_all(
            self.service.team_id, own, actor=grantor.type_subject(), at=self.service.clock()
        )
        # Read again: ending the agent's grants also ends what was handed down from them.
        still_active = [self.service.store.get(held_id) for held_id in others]
        kept = [held.grant_id for held in still_active if held is not None and held.status is GrantStatus.ACTIVE]
        return AgentRevocation(revoked=revoked, kept_by_people=kept)


__all__ = [
    "BLOCKABLE_SUBJECTS",
    "BLOCKABLE_TARGETS",
    "CUSTODY_MOVE_WITHDRAWAL_CODE",
    "CUSTODY_MOVE_WITHDRAWAL_REASON",
    "LEVEL_WORDS",
    "REFUSED_WHEN_APPLIED",
    "ACCESS_PROPOSAL_CHANGE",
    "APPLIED_AT_DECISION",
    "AccessInbox",
    "AccessRequests",
    "AgentRevocation",
    "ChangeApplier",
    "FILE_DELIVERY_CHANGE",
    "RequestOutcome",
    "RequestWatcher",
    "SETUP_ABORTED_WITHDRAWAL_CODE",
    "SETUP_ABORTED_WITHDRAWAL_REASON",
    "SETUP_SUPERSEDED_WITHDRAWAL_CODE",
    "SETUP_SUPERSEDED_WITHDRAWAL_REASON",
    "SUPERSEDED_ACCESS_REQUEST_REASONS",
    "SUPERSEDED_ALREADY_HELD_REASON",
    "SUPERSEDED_PERSON_LACKS_TO_ADMIN_REASON",
    "SUPERSEDED_PERSON_LACKS_TO_PERSON_REASON",
    "SupersededAccessKey",
    "is_custody_move_withdrawal",
    "is_setup_aborted_withdrawal",
    "is_setup_superseded_withdrawal",
    "is_superseded_withdrawal",
    "refused_when_applied_text",
]

"""Access requests, hand-downs, restrictions and revocations, with real Cedar and SQLite.

Covers the plan's flows F3–F7: a worker's request handed down at once under
an automatic team-lead grant (with a notice to the person at the root), a
request waiting for a person under the careful and manual profiles, each
review choice, a person who lacks the access themselves, "ask me each time"
hand-downs, double decisions, withdrawal, and an agent giving, restricting
and revoking.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest

from access_catalog.catalog import change_operation, load_catalog
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService, HandDownRefused
from access_control.entities import AgentPrincipal, PersonPrincipal, agent_role_resolver, schedule_subject
from access_control.requests import AccessRequests
from access_control.starter_profiles import apply_starter_profile
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessNoticeV1,
    AccessRequestStatus,
    AccessRequestV1,
    AccessReviewChoice,
    ChangeProposalV1,
    DelegationMode,
    GrantLifetime,
    GrantStatus,
    GrantV1,
    OperationDefinitionV1,
    OperationResolutionV1,
    OwnerScope,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
    ToolDefinitionV1,
    ToolKind,
)
from storage.access_repository import AccessRepository
from storage.config import resolve_storage_settings

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "target" / "debug" / "ua-cedar-authorizer"
TEAM = "team-1"
LEAD = "TeamArchitect"
OWNER = PersonPrincipal("owner-1", TEAM, ("owner",))
MEMBER = PersonPrincipal("member-1", TEAM, ("member",))
# work_id: the request its task works on (task-only access is bound to it).
WORKER = AgentPrincipal("agent-web", "WebResearchAgent", "worker", TEAM, work_id="task-1")
SCHEDULES = TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules")
PUBLISHING = TargetRefV1(kind=TargetKind.TOOL, id="fn:publishing")
# A tool members do not hold by default (not in the standard set).
X_POSTS = TargetRefV1(kind=TargetKind.TOOL, id="cli:x")

pytestmark = pytest.mark.skipif(not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")


@dataclass
class RecordingInbox:
    reviews: list[AccessRequestV1] = field(default_factory=list)
    notices: list[AccessNoticeV1] = field(default_factory=list)
    finished: list[AccessRequestV1] = field(default_factory=list)

    def open_review(self, request: AccessRequestV1) -> None:
        self.reviews.append(request)

    def send_notice(self, notice: AccessNoticeV1) -> None:
        self.notices.append(notice)

    def request_finished(self, request: AccessRequestV1) -> None:
        self.finished.append(request)


@pytest.fixture
def requests(tmp_path: Path):
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
    service = AccessService(
        store=AccessRepository(storage),
        catalog=load_catalog(None),
        cedar=CedarAccessClient(binary=str(BINARY)),
        team_id=TEAM,
        agent_role_of=agent_role_resolver(LEAD),
    )
    yield AccessRequests(service=service, inbox=RecordingInbox(), lead_agent_type=LEAD)
    service.cedar.close()


def uses(requests: AccessRequests, agent: AgentPrincipal, person: PersonPrincipal, operation: str, *, task_id="task-1") -> bool:
    tool_id, _, name = operation.partition("#")
    level = requests.service.catalog.tools[tool_id].operation(name).level
    resolution = OperationResolutionV1(tool_id=tool_id, operation=name, level=level, source="trusted")
    return requests.service.decide(agent=agent, person=person, resolution=resolution, task_id=task_id).allowed


def ask(requests: AccessRequests, target=SCHEDULES, level=AccessLevel.WRITE, person=OWNER, **kwargs):
    return requests.submit(requester=WORKER, person=person, target=target, level=level, reason="Track the report", task_id="task-1", **kwargs)


def test_the_team_lead_hands_a_workers_request_down_at_once_and_the_owner_is_told(requests) -> None:
    apply_starter_profile(requests.service, OWNER, "trusted", lead_agent_type=LEAD)
    assert not uses(requests, WORKER, OWNER, "fn:schedules#create_scheduled_job")

    outcome = ask(requests)

    assert outcome.request.status is AccessRequestStatus.GRANTED and not outcome.waiting
    assert outcome.grant.granted_by == SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD}")
    # For the worker's task only; workers keep no lasting access ("access follows the work").
    assert outcome.grant.lifetime is GrantLifetime.TASK and outcome.grant.task_id == "task-1"
    assert uses(requests, WORKER, OWNER, "fn:schedules#create_scheduled_job")
    assert not uses(requests, WORKER, OWNER, "fn:schedules#create_scheduled_job", task_id="task-2")
    assert requests.inbox.notices == [], "access added to one task is not announced"
    assert requests.inbox.reviews == [], "nobody is asked"
    assert requests.service.store.get_request(outcome.request.request_id).status is AccessRequestStatus.GRANTED

    again = ask(requests)
    assert again.already_held and again.request is None


def test_under_the_careful_profile_a_change_request_waits_and_can_be_approved_read_only(requests) -> None:
    apply_starter_profile(requests.service, OWNER, "careful", lead_agent_type=LEAD)

    outcome = ask(requests)

    assert outcome.waiting and requests.inbox.reviews == [outcome.request]
    assert requests.inbox.notices == []
    decided = requests.decide(outcome.request.request_id, OWNER, AccessReviewChoice.APPROVE_READ, note="Read is enough")
    assert decided.status is AccessRequestStatus.GRANTED and decided.decision is AccessReviewChoice.APPROVE_READ
    # Kept: the team lead keeps it and may hand it on; the worker has it for its task.
    lead_grant, task_grant = [requests.service.store.get(grant_id) for grant_id in decided.grant_ids]
    assert lead_grant.subject.id == f"{TEAM}/{LEAD}" and lead_grant.delegation_depth == 1
    assert lead_grant.lifetime is GrantLifetime.UNTIL_REVOKED and task_grant.lifetime is GrantLifetime.TASK
    assert {lead_grant.level, task_grant.level} == {AccessLevel.READ}
    assert lead_grant.granted_by.id == OWNER.person_id
    assert uses(requests, WORKER, OWNER, "fn:schedules#prepare_scheduled_job_access")
    assert not uses(requests, WORKER, OWNER, "fn:schedules#create_scheduled_job")
    assert requests.inbox.finished == [decided]

    with pytest.raises(HandDownRefused, match="already granted"):
        requests.decide(outcome.request.request_id, OWNER, AccessReviewChoice.APPROVE)


def test_approving_for_one_task_binds_the_grant_to_that_task(requests) -> None:
    outcome = ask(requests)  # manual: the team lead holds nothing

    decided = requests.decide(outcome.request.request_id, OWNER, AccessReviewChoice.APPROVE_TASK)

    grant = requests.service.store.get(decided.grant_ids[0])
    assert grant.lifetime is GrantLifetime.TASK and grant.task_id == "task-1"
    assert uses(requests, WORKER, OWNER, "fn:schedules#create_scheduled_job")
    assert not uses(requests, WORKER, OWNER, "fn:schedules#create_scheduled_job", task_id="task-2")


def test_denial_and_withdrawal_create_nothing(requests) -> None:
    denied = requests.decide(ask(requests).request.request_id, OWNER, AccessReviewChoice.DENY, note="Not now")
    assert denied.status is AccessRequestStatus.DENIED and denied.grant_ids == ()

    withdrawn = requests.withdraw(ask(requests).request.request_id, why="The task was cancelled.")
    assert withdrawn.status is AccessRequestStatus.WITHDRAWN
    assert requests.service.store.list_team(TEAM) == []
    assert [request.status for request in requests.inbox.finished] == [AccessRequestStatus.DENIED, AccessRequestStatus.WITHDRAWN]


def test_a_person_without_the_access_needs_an_administrator_who_gives_it_to_both(requests) -> None:
    apply_starter_profile(requests.service, OWNER, "trusted", lead_agent_type=LEAD)

    outcome = ask(requests, person=MEMBER, target=X_POSTS)

    assert outcome.waiting and outcome.request.person_lacks_access, "no hand-down can help the member"
    assert not requests.may_decide(MEMBER, outcome.request)
    with pytest.raises(HandDownRefused):
        requests.decide(outcome.request.request_id, MEMBER, AccessReviewChoice.APPROVE)
    decided = requests.decide(outcome.request.request_id, OWNER, AccessReviewChoice.APPROVE)
    grants = [requests.service.store.get(grant_id) for grant_id in decided.grant_ids]
    assert {grant.subject for grant in grants} == {
        SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id),
        SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD}"),
        WORKER.type_subject(),
    }
    # The agent's access serves the member's work only (decision D13).
    assert {grant.for_person_id for grant in grants} == {None, MEMBER.person_id}
    assert uses(requests, WORKER, MEMBER, "cli:x#post.create")
    assert not uses(requests, WORKER, OWNER, "cli:x#post.create")


def test_a_person_who_holds_the_access_decides_for_their_own_work_and_nobody_else_does(requests) -> None:
    # The owner's starter profile serves the owner's work only, so it cannot help the member.
    apply_starter_profile(requests.service, OWNER, "trusted", lead_agent_type=LEAD)

    outcome = ask(requests, person=MEMBER)

    assert outcome.waiting and not outcome.request.person_lacks_access
    assert requests.may_decide(MEMBER, outcome.request)
    assert not requests.may_decide(OWNER, outcome.request), "administrators do not decide for a member's work"
    with pytest.raises(HandDownRefused):
        requests.decide(outcome.request.request_id, OWNER, AccessReviewChoice.APPROVE)
    decided = requests.decide(outcome.request.request_id, MEMBER, AccessReviewChoice.APPROVE)
    grant, _task_grant = [requests.service.store.get(grant_id) for grant_id in decided.grant_ids]
    assert grant.subject.id == f"{TEAM}/{LEAD}", "kept for the member's work by the team lead"
    assert grant.for_person_id == MEMBER.person_id and grant.granted_by.id == MEMBER.person_id
    assert uses(requests, WORKER, MEMBER, "fn:schedules#create_scheduled_job")
    assert not uses(requests, WORKER, OWNER, "fn:schedules#create_scheduled_job"), "nothing carries over"
    # The member can withdraw it again; so can the owner, who could have given it.
    assert requests.service.may_revoke(MEMBER, grant) and requests.service.may_revoke(OWNER, grant)


def test_a_hand_down_under_ask_me_each_time_waits_and_is_approved_in_place(requests) -> None:
    lead_grant = requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD}"),
            target=SCHEDULES,
            level=AccessLevel.WRITE,
            delegation_depth=1,
            delegation_mode=DelegationMode.ASK_OWNER,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=requests.service.clock(),
        ),
    )

    outcome = ask(requests)

    [pending_id] = outcome.request.grant_ids
    assert outcome.waiting and requests.service.store.get(pending_id).status is GrantStatus.PENDING
    decided = requests.decide(outcome.request.request_id, OWNER, AccessReviewChoice.APPROVE)
    approved = requests.service.store.get(pending_id)
    assert decided.grant_ids == (pending_id,) and approved.status is GrantStatus.ACTIVE
    assert approved.parent_grant_id == lead_grant.grant_id
    assert uses(requests, WORKER, OWNER, "fn:schedules#create_scheduled_job")


def test_the_team_lead_gives_for_a_task_restricts_and_revokes(requests) -> None:
    apply_starter_profile(requests.service, OWNER, "trusted", lead_agent_type=LEAD)
    lead = AgentPrincipal("agent-lead", LEAD, "team_lead", TEAM, work_id="task-1")
    in_this_request = {"task_id": "task-1", "person_id": OWNER.person_id}

    # Workers get access for one task; lasting access for a person's work is refused.
    with pytest.raises(HandDownRefused, match="Workers keep no lasting access"):
        requests.give(lead, recipient=WORKER.type_subject(), target=SCHEDULES, level=AccessLevel.WRITE, reason="x", person=OWNER)
    given = requests.give(
        lead,
        recipient=WORKER.type_subject(),
        target=SCHEDULES,
        level=AccessLevel.WRITE,
        reason="Track the report",
        lifetime=GrantLifetime.TASK,
        task_id="task-1",
        person=OWNER,
    )
    assert given.grant.status is GrantStatus.ACTIVE and requests.inbox.notices == []
    assert given.grant.for_person_id == OWNER.person_id, "a hand-down serves the same person's work"
    assert uses(requests, WORKER, OWNER, "fn:schedules#create_scheduled_job")
    assert not uses(requests, WORKER, MEMBER, "fn:schedules#create_scheduled_job")
    # Working for the member, the lead holds nothing it may hand on.
    with pytest.raises(HandDownRefused, match="holds no"):
        requests.give(
            lead, recipient=WORKER.type_subject(), target=SCHEDULES, level=AccessLevel.WRITE, reason="x",
            lifetime=GrantLifetime.TASK, task_id="task-1", person=MEMBER,
        )

    block = requests.restrict(
        lead,
        recipient_agent_type=WORKER.agent_type,
        target=TargetRefV1(kind=TargetKind.OPERATION, id="fn:schedules#create_scheduled_job"),
        reason="Update existing schedules only",
        **in_this_request,
    )
    assert not uses(requests, WORKER, OWNER, "fn:schedules#create_scheduled_job")
    assert uses(requests, WORKER, OWNER, "fn:schedules#update_scheduled_job")
    with pytest.raises(HandDownRefused, match="only workers"):
        requests.restrict(WORKER, recipient_agent_type=LEAD, target=PUBLISHING, reason="No", **in_this_request)

    with pytest.raises(HandDownRefused, match="only access your agent type gave"):
        requests.revoke(WORKER, given.grant.grant_id, **in_this_request)
    assert requests.revoke(lead, block.grant_id, **in_this_request).revoked == [block.grant_id]
    assert uses(requests, WORKER, OWNER, "fn:schedules#create_scheduled_job")
    requests.revoke(lead, given.grant.grant_id, **in_this_request)
    assert not uses(requests, WORKER, OWNER, "fn:schedules#update_scheduled_job")


def test_requests_reject_targets_outside_the_catalog_and_task_lifetimes_without_a_task(requests) -> None:
    with pytest.raises(HandDownRefused):
        ask(requests, target=TargetRefV1(kind=TargetKind.TOOL, id="fn:nope"))
    with pytest.raises(ValueError, match="while working on a task"):
        requests.submit(
            requester=replace(WORKER, work_id=None), person=OWNER, target=SCHEDULES, level=AccessLevel.READ, reason="x",
            lifetime=GrantLifetime.TASK,
        )
    with pytest.raises(ValueError, match="hours"):
        ask(requests, lifetime=GrantLifetime.UNTIL)
    limited = ask(requests, lifetime=GrantLifetime.UNTIL, hours=2)
    decided = requests.decide(limited.request.request_id, OWNER, AccessReviewChoice.APPROVE)
    assert requests.service.store.get(decided.grant_ids[0]).expires_at_utc == limited.request.expires_at_utc


def test_access_kept_from_a_scheduled_run_is_for_that_schedule_only(requests) -> None:
    in_digest = replace(WORKER, schedule_id="digest")
    request = requests.submit(
        requester=in_digest, person=OWNER, target=X_POSTS, level=AccessLevel.READ, reason="Read mentions",
        task_id="run-1",
    ).request
    assert request.schedule_id == "digest"

    [grant_id] = requests.decide(request.request_id, OWNER, AccessReviewChoice.APPROVE, keep=True).grant_ids

    grant = requests.service.store.get(grant_id)
    assert grant.subject == schedule_subject(TEAM, "digest") and grant.lifetime is GrantLifetime.UNTIL_REVOKED
    assert uses(requests, in_digest, OWNER, "cli:x#auth.status", task_id="run-2")
    assert not uses(requests, replace(WORKER, schedule_id="triage"), OWNER, "cli:x#auth.status", task_id="run-3")
    assert not uses(requests, WORKER, OWNER, "cli:x#auth.status", task_id="task-9"), "not outside scheduled runs"


def test_the_team_lead_keeps_what_it_asked_for_in_a_scheduled_run_for_itself(requests) -> None:
    lead_in_digest = AgentPrincipal("agent-lead", LEAD, "team_lead", TEAM, schedule_id="digest", work_id="run-1")
    request = requests.submit(
        requester=lead_in_digest, person=OWNER, target=X_POSTS, level=AccessLevel.READ, reason="Read mentions",
        task_id="run-1",
    ).request

    [grant_id] = requests.decide(request.request_id, OWNER, AccessReviewChoice.APPROVE, keep=True).grant_ids

    grant = requests.service.store.get(grant_id)
    # Its lasting access for the person counts in all its work for them, scheduled runs included.
    assert grant.subject == SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD}")
    assert uses(requests, replace(lead_in_digest, schedule_id="triage"), OWNER, "cli:x#auth.status", task_id="run-2")
    assert not uses(requests, replace(WORKER, schedule_id="digest"), OWNER, "cli:x#auth.status", task_id="run-3")


def test_worker_after_lead_one_time_request_is_never_stuck_when_lead_spends_first(requests) -> None:
    """C01 ordering 1: person's unspent one-time grant does not mark a follow-up worker request as held."""

    lead = AgentPrincipal("agent-lead", LEAD, "team_lead", TEAM, work_id="task-1")
    lead_req = requests.submit(
        requester=lead,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.READ,
        reason="Lead one-time check",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-1",
    ).request
    assert lead_req is not None and lead_req.person_lacks_access
    requests.decide(lead_req.request_id, OWNER, AccessReviewChoice.APPROVE)

    # Before the lead uses its one-time grant, a worker on the same work_id asks for the same tool.
    worker_outcome = requests.submit(
        requester=WORKER,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.READ,
        reason="Worker one-time check",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-1",
    )
    assert worker_outcome.waiting and worker_outcome.request is not None
    assert worker_outcome.request.person_lacks_access

    # Lead spends its agent + person one-time grants; second lead call is refused.
    assert uses(requests, lead, MEMBER, "cli:x#auth.status", task_id="task-1")
    assert not uses(requests, lead, MEMBER, "cli:x#auth.status", task_id="task-1")

    # Worker's request is still decidable by an admin (not stuck waiting on MEMBER).
    assert requests.may_decide(OWNER, worker_outcome.request)
    assert not requests.may_decide(MEMBER, worker_outcome.request)
    requests.decide(worker_outcome.request.request_id, OWNER, AccessReviewChoice.APPROVE)

    assert uses(requests, WORKER, MEMBER, "cli:x#auth.status", task_id="task-1")
    assert not uses(requests, WORKER, MEMBER, "cli:x#auth.status", task_id="task-1")


def test_worker_after_lead_concurrent_one_time_approvals_each_keep_a_person_use(requests) -> None:
    """C01 ordering 2: approving a worker's one-time request before lead spends keeps two distinct person uses."""

    lead = AgentPrincipal("agent-lead", LEAD, "team_lead", TEAM, work_id="task-1")
    lead_req = requests.submit(
        requester=lead,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.READ,
        reason="Lead one-time check",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-1",
    ).request
    assert lead_req is not None
    lead_decided = requests.decide(lead_req.request_id, OWNER, AccessReviewChoice.APPROVE)
    assert len(lead_decided.grant_ids) == 2

    worker_req = requests.submit(
        requester=WORKER,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.READ,
        reason="Worker one-time check",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-1",
    ).request
    assert worker_req is not None and worker_req.person_lacks_access

    # Approve the worker's one-time request BEFORE the lead spends its use.
    worker_decided = requests.decide(worker_req.request_id, OWNER, AccessReviewChoice.APPROVE)
    assert len(worker_decided.grant_ids) == 2
    assert set(worker_decided.grant_ids).isdisjoint(set(lead_decided.grant_ids))

    # Lead and worker each succeed once, and a second call by either is refused.
    assert uses(requests, lead, MEMBER, "cli:x#auth.status", task_id="task-1")
    assert uses(requests, WORKER, MEMBER, "cli:x#auth.status", task_id="task-1")
    assert not uses(requests, lead, MEMBER, "cli:x#auth.status", task_id="task-1")
    assert not uses(requests, WORKER, MEMBER, "cli:x#auth.status", task_id="task-1")


def test_asking_again_before_using_one_time_approval_returns_already_held_and_spends_once(requests) -> None:
    """C06: Asking again before using an unspent one-time approval returns already_held instead of a duplicate review."""

    lead = AgentPrincipal("agent-lead", LEAD, "team_lead", TEAM, work_id="task-1")
    first = requests.submit(
        requester=lead,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.READ,
        lifetime=GrantLifetime.ONE_TIME,
        reason="Read posts once",
        task_id="task-1",
        tool_use_id="call-lead-1",
    )
    assert first.waiting and first.request is not None and first.request.person_lacks_access
    requests.decide(first.request.request_id, OWNER, AccessReviewChoice.APPROVE)
    assert len(requests.inbox.reviews) == 1

    # Before using the one-time grants, asking again with a fresh tool_use_id returns already_held.
    again = requests.submit(
        requester=lead,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.READ,
        lifetime=GrantLifetime.ONE_TIME,
        reason="Read posts once",
        task_id="task-1",
        tool_use_id="call-lead-2",
    )
    assert again.already_held and not again.waiting and again.request is None
    assert len(requests.inbox.reviews) == 1

    # Using the approved access spends both sides once; a second call is refused.
    assert uses(requests, lead, MEMBER, "cli:x#auth.status", task_id="task-1")
    assert not uses(requests, lead, MEMBER, "cli:x#auth.status", task_id="task-1")


def test_submit_change_routes_to_inbox_when_person_holds_only_one_time_grant(requests) -> None:
    """C01/C07: submit_change counts only reusable person grants for held_access."""

    # Register a non-platform, non-standard team change target so agent_holds is
    # True once granted and the outcome depends solely on what MEMBER holds.
    change_kind = "team_widget_update"
    change_tool_id = "fn:team_widget"
    requests.service.catalog.add_tool(
        ToolDefinitionV1(
            tool_id=change_tool_id,
            kind=ToolKind.FN,
            display_name="Team widget",
            owner_scope=OwnerScope.TEAM,
            operations=(OperationDefinitionV1(name=change_operation(change_kind), level=AccessLevel.WRITE),),
        )
    )
    requests.service.catalog.changes[change_kind] = (change_tool_id, AccessLevel.WRITE)

    lead = AgentPrincipal("agent-lead", LEAD, "team_lead", TEAM, work_id="task-1")
    tool_target = TargetRefV1(kind=TargetKind.TOOL, id=change_tool_id)
    proposal = ChangeProposalV1(
        kind=change_kind,
        change_id="widget_change_1",
        plan_digest="a" * 64,
        title="Update team widget",
        summary="Test staged change.",
        effect=("Widget changes.",),
    )

    # Lead holds a reusable task grant for MEMBER's work on task-1.
    requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=lead.type_subject(),
            target=tool_target,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            task_id="task-1",
            for_person_id=MEMBER.person_id,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=requests.service.clock(),
        ),
    )

    # Control: when MEMBER holds a reusable TASK grant, submit_change returns already_held.
    member_task_grant = requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id),
            target=tool_target,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            task_id="task-1",
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=requests.service.clock(),
        ),
    )
    reusable_outcome = requests.submit_change(
        requester=lead,
        person=MEMBER,
        proposal=proposal,
        reason="Needed for task",
        task_id="task-1",
    )
    assert reusable_outcome.already_held and not reusable_outcome.waiting and reusable_outcome.request is None

    # Subject: replace MEMBER's reusable grant with a ONE_TIME grant -> waits in Inbox and stays unspent.
    requests.service.store.revoke(
        member_task_grant.grant_id,
        actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
        at=requests.service.clock(),
    )
    member_one_time = requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id),
            target=tool_target,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-1",
            uses_remaining=1,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=requests.service.clock(),
        ),
    )
    one_time_outcome = requests.submit_change(
        requester=lead,
        person=MEMBER,
        proposal=proposal,
        reason="Needed for task",
        task_id="task-1",
    )
    assert one_time_outcome.waiting and not one_time_outcome.already_held and one_time_outcome.request is not None
    stored_member_grant = requests.service.store.get(member_one_time.grant_id)
    assert stored_member_grant is not None and stored_member_grant.uses_remaining == 1


def test_f1_lasting_or_task_request_not_short_circuited_by_one_time_grant(requests) -> None:
    """F1: asking for reusable access (until_revoked/until/task) after a held_access refusal creates a request."""

    exec_target = TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control")
    lead = AgentPrincipal("agent-lead", LEAD, "team_lead", TEAM, work_id="ctx-f1")
    requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=lead.type_subject(),
            target=exec_target,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.UNTIL_REVOKED,
            for_person_id=MEMBER.person_id,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=requests.service.clock(),
        ),
    )
    member_once = requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id),
            target=exec_target,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="ctx-f1",
            uses_remaining=1,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=requests.service.clock(),
        ),
    )

    # Asking for ONE_TIME again before using it still short-circuits to already_held (C06).
    once_again = requests.submit(
        requester=lead,
        person=MEMBER,
        target=exec_target,
        level=AccessLevel.WRITE,
        reason="duplicate one-time ask",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="tm-lead-1",
    )
    assert once_again.already_held and once_again.request is None

    # Asking for lasting or task-wide access (as held_access refusal directs) opens a real Inbox request.
    for lifetime, hours in (
        (GrantLifetime.UNTIL_REVOKED, None),
        (GrantLifetime.UNTIL, 24),
        (GrantLifetime.TASK, None),
    ):
        outcome = requests.submit(
            requester=lead,
            person=MEMBER,
            target=exec_target,
            level=AccessLevel.WRITE,
            reason=f"upgrade to {lifetime.value}",
            lifetime=lifetime,
            hours=hours,
            task_id="tm-lead-1",
        )
        assert not outcome.already_held and outcome.waiting and outcome.request is not None
        assert outcome.request.person_lacks_access
    assert requests.service.store.get(member_once.grant_id).uses_remaining == 1


def test_f2_may_decide_uses_work_id_and_falls_back_to_admin_when_person_loses_reusable_access(requests) -> None:
    """F2: may_decide uses work_id (not task_id) and lets an admin decide if the person no longer holds reusable access."""

    from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1

    lead = AgentPrincipal("agent-lead", LEAD, "team_lead", TEAM, work_id="ctx-f2")
    worker = AgentPrincipal("agent-web", "WebResearchAgent", "worker", TEAM, work_id="ctx-f2")

    # 1. Admin approves lead's request for this task only (task_id != work_id).
    req1 = requests.submit(
        requester=lead,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.READ,
        reason="lead read",
        lifetime=GrantLifetime.TASK,
        task_id="tm-lead-1",
        hand_on=False,
    ).request
    assert req1 is not None and req1.person_lacks_access
    decided1 = requests.decide(req1.request_id, OWNER, AccessReviewChoice.APPROVE, keep=False, hand_on=False)
    person_task_grant_id = next(
        gid
        for gid in decided1.grant_ids
        if requests.service.store.get(gid).subject.kind is SubjectKind.USER
    )

    # Worker on the same work_id with a different TaskManager task_id asks -> person_lacks_access=False.
    req2 = requests.submit(
        requester=worker,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.READ,
        reason="worker read",
        lifetime=GrantLifetime.TASK,
        task_id="tm-worker-2",
    ).request
    assert req2 is not None and not req2.person_lacks_access
    assert req2.task_id == "tm-worker-2" and req2.work_id == "ctx-f2"
    assert requests.may_decide(MEMBER, req2)
    assert not requests.may_decide(OWNER, req2)

    # 2. If MEMBER loses reusable access while req2 waits (or held only a one-time grant on a pre-upgrade row),
    #    MEMBER can no longer decide, and OWNER can both deny and approve (granting MEMBER too).
    requests.service.store.revoke(
        person_task_grant_id,
        actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
        at=requests.service.clock(),
    )
    requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id),
            target=X_POSTS,
            level=AccessLevel.READ,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="ctx-f2",
            uses_remaining=1,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=requests.service.clock(),
        ),
    )
    assert not requests.may_decide(MEMBER, req2)
    assert requests.may_decide(OWNER, req2)
    decided2 = requests.decide(req2.request_id, OWNER, AccessReviewChoice.APPROVE, keep=False)
    assert decided2.status is AccessRequestStatus.GRANTED
    # Approving also gave MEMBER a reusable task grant so the worker can actually use it.
    assert requests.service.holds(MEMBER, X_POSTS, AccessLevel.READ, task_id="ctx-f2", include_one_time=False)

    # 2b. Also verify OWNER can DENY an undecidable-for-member request cleanly.
    req_deny = requests.submit(
        requester=AgentPrincipal("agent-data-deny", "DataAnalystAgent", "worker", TEAM, work_id="ctx-f2"),
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.READ,
        reason="worker read 2",
        lifetime=GrantLifetime.TASK,
        task_id="tm-worker-deny",
    ).request
    assert req_deny is not None and not req_deny.person_lacks_access
    # Revoke MEMBER's newly granted task grant so MEMBER again lacks reusable access.
    for gid in decided2.grant_ids:
        g = requests.service.store.get(gid)
        if g is not None and g.subject.kind is SubjectKind.USER:
            requests.service.store.revoke(
                gid,
                actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                at=requests.service.clock(),
            )
    assert not requests.may_decide(MEMBER, req_deny)
    assert requests.may_decide(OWNER, req_deny)
    denied = requests.decide(req_deny.request_id, OWNER, AccessReviewChoice.DENY)
    assert denied.status is AccessRequestStatus.DENIED

    # 3. An active administrator's own request (recorded in access_people) stays theirs alone to decide.
    requests.service.store.record_person(
        TeamPersonV1(
            team_id=TEAM,
            person_id=OWNER.person_id,
            person_ref="p-" + "a" * 22,
            standing=PersonStanding.ACTIVE,
            roles=("owner", "admin"),
            changed_at_utc=requests.service.clock(),
        )
    )
    admin2 = PersonPrincipal("admin-2", TEAM, ("admin",))
    owner_req = requests.submit(
        requester=AgentPrincipal("agent-web-2", "WebResearchAgent", "worker", TEAM, work_id="ctx-owner"),
        person=OWNER,
        target=X_POSTS,
        level=AccessLevel.READ,
        reason="owner work",
        lifetime=GrantLifetime.TASK,
        task_id="tm-worker-3",
    ).request
    assert owner_req is not None and not owner_req.person_lacks_access
    assert requests.may_decide(OWNER, owner_req)
    assert not requests.may_decide(admin2, owner_req)


def test_f3_submit_change_routes_to_inbox_when_agent_holds_only_one_time_grant(requests) -> None:
    """F3: submit_change requires reusable access on the agent side too, never counting a one-time agent grant."""

    change_kind = "team_gadget_update"
    change_tool_id = "fn:team_gadget"
    requests.service.catalog.add_tool(
        ToolDefinitionV1(
            tool_id=change_tool_id,
            kind=ToolKind.FN,
            display_name="Team gadget",
            owner_scope=OwnerScope.TEAM,
            operations=(OperationDefinitionV1(name=change_operation(change_kind), level=AccessLevel.WRITE),),
        )
    )
    requests.service.catalog.changes[change_kind] = (change_tool_id, AccessLevel.WRITE)

    lead = AgentPrincipal("agent-lead", LEAD, "team_lead", TEAM, work_id="task-f3")
    tool_target = TargetRefV1(kind=TargetKind.TOOL, id=change_tool_id)
    agent_once = requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=lead.type_subject(),
            target=tool_target,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-f3",
            uses_remaining=1,
            for_person_id=MEMBER.person_id,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=requests.service.clock(),
        ),
    )
    requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id),
            target=tool_target,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            task_id="task-f3",
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=requests.service.clock(),
        ),
    )
    proposal = ChangeProposalV1(
        kind=change_kind,
        change_id="gadget_change_1",
        plan_digest="b" * 64,
        title="Update team gadget",
        summary="Test staged change with agent one-time grant.",
        effect=("Gadget changes.",),
    )
    outcome = requests.submit_change(
        requester=lead,
        person=MEMBER,
        proposal=proposal,
        reason="Need gadget update",
        task_id="tm-lead-f3",
    )
    assert outcome.waiting and not outcome.already_held and outcome.request is not None
    assert requests.service.store.get(agent_once.grant_id).uses_remaining == 1


def test_f7_person_one_time_approval_is_bound_to_requesting_agent_type(requests) -> None:
    """F7: a person one-time grant approved with an agent's request cannot be spent by another agent type."""

    lead = AgentPrincipal("agent-lead", LEAD, "team_lead", TEAM, work_id="task-f7")
    worker = AgentPrincipal("agent-web", "WebResearchAgent", "worker", TEAM, work_id="task-f7")

    # Lead already has lasting cli:x for MEMBER; MEMBER lacks it.
    requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=lead.type_subject(),
            target=X_POSTS,
            level=AccessLevel.READ,
            lifetime=GrantLifetime.UNTIL_REVOKED,
            for_person_id=MEMBER.person_id,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=requests.service.clock(),
        ),
    )

    worker_req = requests.submit(
        requester=worker,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.READ,
        reason="worker read",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="tm-worker-f7",
    ).request
    assert worker_req is not None and worker_req.person_lacks_access
    decided = requests.decide(worker_req.request_id, OWNER, AccessReviewChoice.APPROVE)
    person_grant = next(
        grant
        for gid in decided.grant_ids
        if (grant := requests.service.store.get(gid)) is not None and grant.subject.kind is SubjectKind.USER
    )
    assert person_grant.for_agent_type == worker.agent_type

    # Lead cannot spend the worker's approved person grant, and lead's own one-time ask is NOT already_held.
    assert not uses(requests, lead, MEMBER, "cli:x#auth.status", task_id="task-f7")
    assert requests.service.store.get(person_grant.grant_id).uses_remaining == 1
    lead_ask = requests.submit(
        requester=lead,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.READ,
        reason="lead wants its own one-time use",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="tm-lead-f7",
    )
    assert not lead_ask.already_held and lead_ask.waiting and lead_ask.request is not None

    # The worker still has its approved use and spends it once.
    assert uses(requests, worker, MEMBER, "cli:x#auth.status", task_id="task-f7")
    assert requests.service.store.get(person_grant.grant_id).uses_remaining == 0
    assert not uses(requests, worker, MEMBER, "cli:x#auth.status", task_id="task-f7")

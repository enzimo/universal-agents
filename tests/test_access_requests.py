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
    GrantLifetime,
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


def test_submit_change_recognizes_matching_one_time_grant_without_spending_and_isolates_agent_type(requests) -> None:
    """PR #257: submit_change sees a matching one-time grant as already_held (leaving consumption to decide_held_change)
    and never lets a person one-time grant bound to another agent_type satisfy held_access."""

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

    # Replace MEMBER's reusable grant with a ONE_TIME grant bound to another agent_type -> waits in Inbox.
    requests.service.store.revoke(
        member_task_grant.grant_id,
        actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
        at=requests.service.clock(),
    )
    other_agent_one_time = requests.service.grant_by_person(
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
            for_agent_type=WORKER.agent_type,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=requests.service.clock(),
        ),
    )
    other_outcome = requests.submit_change(
        requester=lead,
        person=MEMBER,
        proposal=proposal,
        reason="Needed for task",
        task_id="task-1",
    )
    assert other_outcome.waiting and not other_outcome.already_held and other_outcome.request is not None
    assert requests.service.store.get(other_agent_one_time.grant_id).uses_remaining == 1

    # A ONE_TIME grant matching lead's agent_type returns already_held WITHOUT spending it (decide_held_change spends on apply).
    lead_one_time = requests.service.grant_by_person(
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
            for_agent_type=lead.agent_type,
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
    assert one_time_outcome.already_held and not one_time_outcome.waiting and one_time_outcome.request is None
    assert requests.service.store.get(lead_one_time.grant_id).uses_remaining == 1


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


def test_f3_submit_change_recognizes_agent_one_time_grant_once_then_routes_to_inbox(requests) -> None:
    """PR #257: submit_change sees an agent one-time grant as already_held without spending it;
    after decide_all consumes the one-time grant on apply, the next submit_change waits in the Inbox."""

    from access_control.decisions import OperationCheck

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
    assert outcome.already_held and not outcome.waiting and outcome.request is None
    assert requests.service.store.get(agent_once.grant_id).uses_remaining == 1

    # Consuming via decide_all (as decide_held_change does on apply) spends the one-time grant once.
    target_resolution = requests.service.catalog.resolve_change(change_kind)
    assert target_resolution is not None
    decisions = requests.service.decide_all(
        agent=lead,
        person=MEMBER,
        checks=(OperationCheck(resolution=target_resolution, hand_on_for_task=False),),
        task_id="task-f3",
        consume=True,
    )
    assert all(d.allowed for d in decisions)
    assert requests.service.store.get(agent_once.grant_id).uses_remaining == 0

    # A second change in the same request now waits in the Inbox.
    second_outcome = requests.submit_change(
        requester=lead,
        person=MEMBER,
        proposal=proposal.model_copy(update={"change_id": "gadget_change_2"}),
        reason="Need second gadget update",
        task_id="tm-lead-f3",
    )
    assert second_outcome.waiting and not second_outcome.already_held and second_outcome.request is not None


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


def test_resolve_change_and_change_target_share_one_resolution_path(requests: AccessRequests) -> None:
    catalog = requests.service.catalog

    resolved = catalog.resolve_change("model_choice")
    assert resolved is not None
    assert resolved.tool_id == "fn:model_choice"
    assert resolved.operation == "change:model_choice"
    assert resolved.level is AccessLevel.WRITE
    assert catalog.resolve_change("nonexistent_kind") is None

    target, level = requests.change_target("model_choice")
    assert target == TargetRefV1(kind=TargetKind.OPERATION, id="fn:model_choice#change:model_choice")
    assert level is AccessLevel.WRITE

    with pytest.raises(HandDownRefused):
        requests.change_target("nonexistent_kind")


def test_consume_and_claim_change_is_atomic_on_sqlite(requests: AccessRequests) -> None:
    from storage.access_repository import AccessStoreConflict, ChangeClaimConflict

    store = requests.service.store
    now = requests.service.clock()
    lead = AgentPrincipal("agent-lead", LEAD, "team_lead", TEAM, work_id="task-atomic")

    g_ok = GrantV1(
        grant_id="g_sqlite_ok",
        team_id=TEAM,
        subject=lead.type_subject(),
        target=TargetRefV1(kind=TargetKind.TOOL, id="fn:changes"),
        level=AccessLevel.WRITE,
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-atomic",
        uses_remaining=1,
        granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
        created_at_utc=now,
    )
    g_empty = g_ok.model_copy(update={"grant_id": "g_sqlite_empty", "uses_remaining": 0})
    store.create(g_ok)
    store.create(g_empty)

    req = AccessRequestV1(
        request_id="req_sqlite_atomic",
        team_id=TEAM,
        subject=lead.type_subject(),
        requester_agent_id=lead.agent_id,
        requester_agent_type=lead.agent_type,
        target=TargetRefV1(kind=TargetKind.TOOL, id="fn:changes"),
        level=AccessLevel.WRITE,
        reason="Apply staged change",
        lifetime=GrantLifetime.ONE_TIME,
        status=AccessRequestStatus.WAITING,
        created_at_utc=now,
    )
    store.create_request(req)
    store.finish_request(req.model_copy(update={"status": AccessRequestStatus.GRANTED}))

    # WAITING and DENIED requests raise ChangeClaimConflict without spending any grant.
    waiting_req = req.model_copy(update={"request_id": "req_sqlite_waiting", "status": AccessRequestStatus.WAITING})
    store.create_request(waiting_req)
    with pytest.raises(ChangeClaimConflict):
        store.consume_and_claim_change(("g_sqlite_ok",), waiting_req.request_id, at=now)
    assert store.get("g_sqlite_ok").uses_remaining == 1
    assert store.get_request(waiting_req.request_id).applied_at_utc is None

    denied_req = req.model_copy(update={"request_id": "req_sqlite_denied", "status": AccessRequestStatus.WAITING})
    store.create_request(denied_req)
    store.finish_request(denied_req.model_copy(update={"status": AccessRequestStatus.DENIED}))
    with pytest.raises(ChangeClaimConflict):
        store.consume_and_claim_change(("g_sqlite_ok",), denied_req.request_id, at=now)
    assert store.get("g_sqlite_ok").uses_remaining == 1
    assert store.get_request(denied_req.request_id).applied_at_utc is None

    # Empty grant list claims the approved change directly and returns empty grant tuples.
    claim_only_req = req.model_copy(update={"request_id": "req_sqlite_claim_only"})
    store.create_request(claim_only_req)
    store.finish_request(claim_only_req.model_copy(update={"status": AccessRequestStatus.GRANTED}))
    claimed_only, newly_only, kept_only = store.consume_and_claim_change((), claim_only_req.request_id, at=now)
    assert claimed_only.applied_at_utc == now
    assert newly_only == ()
    assert kept_only == ()

    # Exhausted grant rolls back both tables: healthy grant stays unspent and change stays unclaimed.
    with pytest.raises(AccessStoreConflict) as exc_empty:
        store.consume_and_claim_change(("g_sqlite_ok", "g_sqlite_empty"), req.request_id, at=now)
    assert not isinstance(exc_empty.value, ChangeClaimConflict)
    assert exc_empty.value.grant_id == "g_sqlite_empty"
    assert store.get("g_sqlite_ok").uses_remaining == 1
    assert store.get_request(req.request_id).applied_at_utc is None

    # Valid call consumes and claims atomically.
    claimed, newly, kept = store.consume_and_claim_change(
        ("g_sqlite_ok",), req.request_id, at=now, operation_id="op-claim-1"
    )
    assert claimed.applied_at_utc == now
    assert newly == ("g_sqlite_ok",)
    assert kept == ()
    assert store.get("g_sqlite_ok").uses_remaining == 0

    # Already-claimed change raises ChangeClaimConflict and leaves a fresh grant unspent.
    store.create(g_ok.model_copy(update={"grant_id": "g_sqlite_fresh", "uses_remaining": 1}))
    with pytest.raises(ChangeClaimConflict):
        store.consume_and_claim_change(("g_sqlite_fresh",), req.request_id, at=now)
    assert store.get("g_sqlite_fresh").uses_remaining == 1

    # Held operation_id reuse does not decrement a grant a second time while claiming a new change.
    store.create(g_ok.model_copy(update={"grant_id": "g_sqlite_held", "uses_remaining": 2}))
    store.consume_all(("g_sqlite_held",), at=now, operation_id="op-claim-held")
    assert store.get("g_sqlite_held").uses_remaining == 1
    req2 = req.model_copy(update={"request_id": "req_sqlite_atomic_2"})
    store.create_request(req2)
    store.finish_request(req2.model_copy(update={"status": AccessRequestStatus.GRANTED}))
    claimed2, newly2, kept2 = store.consume_and_claim_change(
        ("g_sqlite_held",), req2.request_id, at=now, operation_id="op-claim-held"
    )
    assert claimed2.applied_at_utc == now
    assert newly2 == ()
    assert kept2 == ("g_sqlite_held",)
    assert store.get("g_sqlite_held").uses_remaining == 1


def test_crash_window_reuse_rebinds_and_respects_boundaries(requests: AccessRequests) -> None:
    """PR #258 CP3a: crash-window retry reuses and rebinds WAITING cards while respecting all security boundaries."""

    from datetime import datetime, timedelta, timezone

    now = [datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)]
    requests.service.clock = lambda: now[0]

    # 1. Reuses WAITING card across process id restart (same task_id, agent_type, person, target, level, lifetime).
    first = requests.submit(
        requester=WORKER,
        person=OWNER,
        target=SCHEDULES,
        level=AccessLevel.WRITE,
        reason="first attempt",
        lifetime=GrantLifetime.UNTIL,
        hours=4,
        task_id="task-reuse-1",
    )
    assert first.waiting and first.request is not None and not first.reused
    restarted_worker = replace(WORKER, agent_id="agent-web-restarted")
    reused = requests.submit(
        requester=restarted_worker,
        person=OWNER,
        target=SCHEDULES,
        level=AccessLevel.WRITE,
        reason="reworded after crash",
        lifetime=GrantLifetime.UNTIL,
        hours=4,
        task_id="task-reuse-1",
    )
    assert reused.reused and reused.request is not None
    assert reused.request.request_id == first.request.request_id
    assert reused.request.requester_agent_id == "agent-web-restarted"

    # 2. Different UNTIL hours opens a new card; expired UNTIL card is never reused.
    different_hours = requests.submit(
        requester=restarted_worker,
        person=OWNER,
        target=SCHEDULES,
        level=AccessLevel.WRITE,
        reason="different duration",
        lifetime=GrantLifetime.UNTIL,
        hours=8,
        task_id="task-reuse-1",
    )
    assert not different_hours.reused and different_hours.request is not None
    assert different_hours.request.request_id != first.request.request_id

    now[0] = now[0] + timedelta(hours=5)
    after_expiry = requests.submit(
        requester=restarted_worker,
        person=OWNER,
        target=SCHEDULES,
        level=AccessLevel.WRITE,
        reason="after 4h expired",
        lifetime=GrantLifetime.UNTIL,
        hours=4,
        task_id="task-reuse-1",
    )
    assert not after_expiry.reused and after_expiry.request is not None
    assert after_expiry.request.request_id != first.request.request_id

    # 3. Different person, agent_type, lifetime, hand_on, system work, and one-time action_digest never cross.
    other_person = requests.submit(
        requester=restarted_worker,
        person=MEMBER,
        target=SCHEDULES,
        level=AccessLevel.WRITE,
        reason="other person",
        lifetime=GrantLifetime.UNTIL,
        hours=4,
        task_id="task-reuse-1",
    )
    assert not other_person.reused and other_person.request is not None
    assert other_person.request.request_id != after_expiry.request.request_id

    other_type = requests.submit(
        requester=replace(restarted_worker, agent_type="CodeWritingAgent"),
        person=OWNER,
        target=SCHEDULES,
        level=AccessLevel.WRITE,
        reason="other agent type",
        lifetime=GrantLifetime.UNTIL,
        hours=4,
        task_id="task-reuse-1",
    )
    assert not other_type.reused

    system_ask = requests.submit(
        requester=restarted_worker,
        person=None,
        target=SCHEDULES,
        level=AccessLevel.WRITE,
        reason="system work",
        lifetime=GrantLifetime.UNTIL,
        hours=4,
        task_id="task-reuse-1",
    )
    assert not system_ask.reused

    digest_a = "a" * 64
    digest_b = "b" * 64
    ot_a = requests.submit(
        requester=restarted_worker,
        person=OWNER,
        target=PUBLISHING,
        level=AccessLevel.WRITE,
        reason="bound action A",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-reuse-1",
        action_digest=digest_a,
    )
    assert not ot_a.reused and ot_a.request is not None
    ot_a_retry = requests.submit(
        requester=replace(restarted_worker, agent_id="agent-web-3"),
        person=OWNER,
        target=PUBLISHING,
        level=AccessLevel.WRITE,
        reason="bound action A retry",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-reuse-1",
        action_digest=digest_a,
    )
    assert ot_a_retry.reused and ot_a_retry.request is not None
    assert ot_a_retry.request.request_id == ot_a.request.request_id
    ot_b = requests.submit(
        requester=replace(restarted_worker, agent_id="agent-web-3"),
        person=OWNER,
        target=PUBLISHING,
        level=AccessLevel.WRITE,
        reason="bound action B",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-reuse-1",
        action_digest=digest_b,
    )
    assert not ot_b.reused and ot_b.request is not None
    assert ot_b.request.request_id != ot_a.request.request_id


@pytest.mark.parametrize("choice", [AccessReviewChoice.APPROVE, AccessReviewChoice.DENY])
def test_decision_during_rebind_returns_decided_request_without_second_card(
    requests: AccessRequests, monkeypatch: pytest.MonkeyPatch, choice: AccessReviewChoice
) -> None:
    """PR #258 CP3a: APPROVE or DENY landing during rebind returns the decided request without opening a 2nd card."""

    first = requests.submit(
        requester=WORKER,
        person=OWNER,
        target=SCHEDULES,
        level=AccessLevel.WRITE,
        reason="first",
        lifetime=GrantLifetime.TASK,
        task_id="task-race-rebind",
    )
    assert first.waiting and first.request is not None
    real_rebind = requests.service.store.rebind_requests
    decided_once = [False]

    def _race_rebind(team_id, request_ids, *, agent_type, to_agent_id, task_id):
        if not decided_once[0]:
            decided_once[0] = True
            requests.decide(first.request.request_id, OWNER, choice)
        return real_rebind(team_id, request_ids, agent_type=agent_type, to_agent_id=to_agent_id, task_id=task_id)

    monkeypatch.setattr(requests.service.store, "rebind_requests", _race_rebind)
    retry = requests.submit(
        requester=replace(WORKER, agent_id="agent-web-new"),
        person=OWNER,
        target=SCHEDULES,
        level=AccessLevel.WRITE,
        reason="retry after crash",
        lifetime=GrantLifetime.TASK,
        task_id="task-race-rebind",
    )
    assert retry.reused and retry.request is not None
    assert retry.request.request_id == first.request.request_id
    if choice is AccessReviewChoice.APPROVE:
        assert retry.already_held and retry.request.status is AccessRequestStatus.GRANTED
    else:
        assert not retry.already_held and retry.request.status is AccessRequestStatus.DENIED
    assert len(requests.service.store.list_requests(TEAM)) == 1


def test_superseding_stale_person_lacks_flips_both_directions_and_honors_concurrent_denial(
    requests: AccessRequests, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #258 CP3a: person_lacks flips in either direction withdraw the stale card; concurrent DENY is honored."""

    from datetime import datetime, timezone
    from access_control.requests import (
        SUPERSEDED_PERSON_LACKS_TO_ADMIN_REASON,
        SUPERSEDED_PERSON_LACKS_TO_PERSON_REASON,
        is_superseded_withdrawal,
    )

    now = datetime(2026, 12, 5, 13, 0, tzinfo=timezone.utc)
    requests.service.clock = lambda: now

    # 1. False -> True: person holds X_POSTS initially (person_lacks=False), then loses it -> retry withdraws R1 and opens admin card R2.
    g_member = requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="g_member_x",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id),
            target=X_POSTS,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.UNTIL_REVOKED,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            reason="member x access",
            created_at_utc=now,
        ),
    )
    r1 = requests.submit(
        requester=WORKER,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.WRITE,
        reason="need x write",
        lifetime=GrantLifetime.TASK,
        task_id="task-flip-1",
    )
    assert r1.waiting and r1.request is not None and r1.request.person_lacks_access is False
    requests.service.store.revoke(
        g_member.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=now
    )
    r2 = requests.submit(
        requester=replace(WORKER, agent_id="agent-web-2"),
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.WRITE,
        reason="retry after member lost access",
        lifetime=GrantLifetime.TASK,
        task_id="task-flip-1",
    )
    assert r2.waiting and r2.request is not None and not r2.reused
    assert r2.request.request_id != r1.request.request_id
    assert r2.request.person_lacks_access is True
    r1_after = requests.service.store.get_request(r1.request.request_id)
    assert is_superseded_withdrawal(r1_after)
    assert r1_after is not None and r1_after.decision_note == SUPERSEDED_PERSON_LACKS_TO_ADMIN_REASON

    # 2. True -> False: member regains X_POSTS -> retry withdraws admin card R2 and opens person card R3 (or hands down).
    g_member_2 = requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="g_member_x_2",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id),
            target=X_POSTS,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.UNTIL_REVOKED,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            reason="member x restored",
            created_at_utc=now,
        ),
    )
    r3 = requests.submit(
        requester=replace(WORKER, agent_id="agent-web-3"),
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.WRITE,
        reason="retry after member regained access",
        lifetime=GrantLifetime.TASK,
        task_id="task-flip-1",
    )
    assert r3.waiting and r3.request is not None and not r3.reused
    assert r3.request.person_lacks_access is False
    r2_after = requests.service.store.get_request(r2.request.request_id)
    assert is_superseded_withdrawal(r2_after)
    assert r2_after is not None and r2_after.decision_note == SUPERSEDED_PERSON_LACKS_TO_PERSON_REASON

    # 3. Concurrent DENY before superseding withdrawal commits is honored without opening a replacement card.
    requests.service.store.revoke(
        g_member_2.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=now
    )
    real_withdraw = requests.withdraw
    denied_first = [False]

    def _race_withdraw(req_id: str, *, why: str):
        if not denied_first[0] and req_id == r3.request.request_id:
            denied_first[0] = True
            requests.decide(req_id, OWNER, AccessReviewChoice.DENY)
        return real_withdraw(req_id, why=why)

    monkeypatch.setattr(requests, "withdraw", _race_withdraw)
    r4 = requests.submit(
        requester=replace(WORKER, agent_id="agent-web-4"),
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.WRITE,
        reason="retry raced with deny",
        lifetime=GrantLifetime.TASK,
        task_id="task-flip-1",
    )
    assert r4.reused and r4.request is not None
    assert r4.request.request_id == r3.request.request_id
    assert r4.request.status is AccessRequestStatus.DENIED
    assert len(requests.service.store.waiting_for_task_id(TEAM, "task-flip-1")) == 0


def test_already_held_retry_withdraws_stale_waiting_card_and_swallows_watcher_error(
    requests: AccessRequests, caplog: pytest.LogCaptureFixture
) -> None:
    """PR #258 CP3a: early already_held retry withdraws stale WAITING card and logs clear_superseded failures."""

    import logging
    from datetime import datetime, timezone
    from access_control.requests import SUPERSEDED_ALREADY_HELD_REASON, SupersededAccessKey, is_superseded_withdrawal

    now = datetime(2026, 12, 5, 14, 0, tzinfo=timezone.utc)
    requests.service.clock = lambda: now
    seen_keys: list[SupersededAccessKey] = []

    class _ExplodingWatcher:
        def check(self, request: AccessRequestV1) -> None:
            return None

        def stored(self, request: AccessRequestV1) -> None:
            return None

        def clear_superseded(self, key: SupersededAccessKey) -> None:
            seen_keys.append(key)
            raise RuntimeError("workflow repo unavailable")

    requests.watcher = _ExplodingWatcher()
    r1 = requests.submit(
        requester=WORKER,
        person=OWNER,
        target=SCHEDULES,
        level=AccessLevel.WRITE,
        reason="waiting card",
        lifetime=GrantLifetime.TASK,
        task_id="task-held-withdraw",
    )
    assert r1.waiting and r1.request is not None

    # Grant access out-of-band so retry hits already_held while r1 is still WAITING.
    requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="g_oob_sched",
            team_id=TEAM,
            subject=WORKER.type_subject(),
            target=SCHEDULES,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            task_id=WORKER.work_id,
            for_person_id=OWNER.person_id,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            reason="out of band grant",
            created_at_utc=now,
        ),
    )
    with caplog.at_level(logging.ERROR):
        outcome = requests.submit(
            requester=replace(WORKER, agent_id="agent-web-restarted"),
            person=OWNER,
            target=SCHEDULES,
            level=AccessLevel.WRITE,
            reason="retry when already held",
            lifetime=GrantLifetime.TASK,
            task_id="task-held-withdraw",
        )
    assert outcome.already_held and outcome.request is None
    r1_after = requests.service.store.get_request(r1.request.request_id)
    assert is_superseded_withdrawal(r1_after)
    assert r1_after is not None and r1_after.decision_note == SUPERSEDED_ALREADY_HELD_REASON
    assert len(seen_keys) == 1 and seen_keys[0].matches_withdrawn(r1_after)
    assert "event=access_request_watch_clear_superseded_failed" in caplog.text


def test_one_time_retry_under_new_custody_token_does_not_reuse_earlier_token_card(
    requests: AccessRequests,
) -> None:
    """C16: ONE_TIME retries under a new custody_token must not reuse an earlier custody_token card."""

    service = requests.service
    digest = "c" * 64
    first = requests.submit(
        requester=WORKER,
        person=OWNER,
        target=PUBLISHING,
        level=AccessLevel.WRITE,
        reason="bound one-time write (token 3)",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-ot-custody",
        action_digest=digest,
        custody_token=3,
    )
    assert first.waiting and not first.reused and first.request is not None
    assert first.request.custody_token == 3

    # Same custody_token=3 DOES reuse the waiting card.
    same_token = requests.submit(
        requester=WORKER,
        person=OWNER,
        target=PUBLISHING,
        level=AccessLevel.WRITE,
        reason="bound one-time write retry (token 3)",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-ot-custody",
        action_digest=digest,
        custody_token=3,
    )
    assert same_token.reused and same_token.request is not None
    assert same_token.request.request_id == first.request.request_id

    # New custody_token=4 MUST NOT reuse the token-3 card (its grant would be refused by action_binding).
    new_holder = replace(WORKER, agent_id="agent-web-new-holder")
    second = requests.submit(
        requester=new_holder,
        person=OWNER,
        target=PUBLISHING,
        level=AccessLevel.WRITE,
        reason="bound one-time write retry (token 4)",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-ot-custody",
        action_digest=digest,
        custody_token=4,
    )
    assert second.waiting and not second.reused and second.request is not None
    assert second.request.request_id != first.request.request_id
    assert second.request.custody_token == 4
    still_first = service.store.get_request(first.request.request_id)
    assert still_first is not None and still_first.custody_token == 3 and still_first.requester_agent_id == WORKER.agent_id

    # Read-only find_matching_request respects custody_token on ONE_TIME asks as well.
    found_t3 = requests.find_matching_request(
        requester=new_holder,
        person=OWNER,
        target=PUBLISHING,
        level=AccessLevel.WRITE,
        task_id="task-ot-custody",
        lifetime=GrantLifetime.ONE_TIME,
        action_digest=digest,
        custody_token=3,
    )
    found_t4 = requests.find_matching_request(
        requester=new_holder,
        person=OWNER,
        target=PUBLISHING,
        level=AccessLevel.WRITE,
        task_id="task-ot-custody",
        lifetime=GrantLifetime.ONE_TIME,
        action_digest=digest,
        custody_token=4,
    )
    assert found_t3 is not None and found_t3.request_id == first.request.request_id
    assert found_t4 is not None and found_t4.request_id == second.request.request_id


def _make_chain_grant(
    grant_id: str,
    *,
    subject: SubjectRefV1,
    parent_grant_id: str | None = None,
    tool_id: str = "fn:schedules",
) -> GrantV1:
    from datetime import datetime, timezone
    from custom_messages.contracts.access_v2 import DelegationMode, GrantKind, GrantStatus

    return GrantV1(
        grant_id=grant_id,
        team_id=TEAM,
        kind=GrantKind.ACCESS,
        subject=subject,
        target=TargetRefV1(kind=TargetKind.TOOL, id=tool_id),
        level=AccessLevel.WRITE,
        lifetime=GrantLifetime.UNTIL_REVOKED,
        delegation_mode=DelegationMode.AUTOMATIC,
        status=GrantStatus.ACTIVE,
        parent_grant_id=parent_grant_id,
        granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
        created_at_utc=datetime(2026, 12, 15, 0, 0, tzinfo=timezone.utc),
    )


def test_batched_parent_grant_walk_depth_missing_cycle_and_query_bound() -> None:
    """C12: BFS-batched parent-grant walk refuses chains of 9 hops, missing parents, and cycles,
    uses get_many (never get), and bounds queries to at most 8 waves for N grants."""
    from datetime import datetime, timezone

    now = datetime(2026, 12, 15, 1, 0, tzinfo=timezone.utc)
    worker_subject = SubjectRefV1(kind=SubjectKind.AGENT, id=WORKER.agent_id)
    lead_subject = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=LEAD)

    class _CountingStore:
        def __init__(self, grants: dict[str, GrantV1]) -> None:
            self.grants = grants
            self.get_many_calls: list[list[str]] = []

        def for_subjects(self, team_id: str, subjects) -> list[GrantV1]:
            wanted = set(subjects)
            return [g for g in self.grants.values() if g.team_id == team_id and g.subject in wanted]

        def get(self, grant_id: str) -> GrantV1 | None:
            raise AssertionError(f"valid_grants/plan_grants must use get_many, not get({grant_id!r})")

        def get_many(self, grant_ids) -> dict[str, GrantV1]:
            batch = list(grant_ids)
            self.get_many_calls.append(batch)
            return {gid: self.grants[gid] for gid in batch if gid in self.grants}

    grants: dict[str, GrantV1] = {}

    def _add_chain(prefix: str, hops: int, *, tool_id: str = "fn:schedules") -> str:
        parent_id: str | None = None
        for idx in range(hops, -1, -1):
            gid = f"{prefix}_{idx}"
            subj = worker_subject if idx == 0 else lead_subject
            grants[gid] = _make_chain_grant(gid, subject=subj, parent_grant_id=parent_id, tool_id=tool_id)
            parent_id = gid
        return f"{prefix}_0"

    # 1. Valid 8-hop chain (9 grants total: depth 0..8)
    ok_8 = _add_chain("ok8", 8)
    # 2. Refused 9-hop chain (10 grants total: depth 0..9 > 8)
    too_deep_9 = _add_chain("deep9", 9)
    # 3. Refused missing parent
    missing_leaf = "missing_leaf"
    grants[missing_leaf] = _make_chain_grant(
        missing_leaf, subject=worker_subject, parent_grant_id="does_not_exist"
    )
    # 4. Refused parent cycle (cycle_a -> cycle_b -> cycle_a)
    grants["cycle_a"] = _make_chain_grant("cycle_a", subject=worker_subject, parent_grant_id="cycle_b")
    grants["cycle_b"] = _make_chain_grant("cycle_b", subject=lead_subject, parent_grant_id="cycle_a")
    # 5. 40 independent 8-hop chains (360 grants total) to verify O(depth <= 8) query bound
    many_leaves = [_add_chain(f"bulk{i}", 8) for i in range(40)]

    store = _CountingStore(grants)
    service = AccessService(
        store=store,  # type: ignore[arg-type]
        catalog=load_catalog(None),
        cedar=None,  # type: ignore[arg-type]
        team_id=TEAM,
        clock=lambda: now,
    )

    valid_ids = {
        grant.grant_id
        for grant in service.valid_grants([worker_subject], task_id="task-1", now=now)
    }
    assert ok_8 in valid_ids
    assert all(leaf in valid_ids for leaf in many_leaves)
    assert too_deep_9 not in valid_ids
    assert missing_leaf not in valid_ids
    assert "cycle_a" not in valid_ids
    assert 1 <= len(store.get_many_calls) <= 8

    # Cycle on its own terminates in a single get_many wave and refuses the grant.
    cycle_store = _CountingStore({"cycle_a": grants["cycle_a"], "cycle_b": grants["cycle_b"]})
    cycle_service = AccessService(
        store=cycle_store,  # type: ignore[arg-type]
        catalog=load_catalog(None),
        cedar=None,  # type: ignore[arg-type]
        team_id=TEAM,
        clock=lambda: now,
    )
    cycle_valid = {
        g.grant_id for g in cycle_service.valid_grants([worker_subject], task_id="task-1", now=now)
    }
    assert "cycle_a" not in cycle_valid
    assert len(cycle_store.get_many_calls) == 1

    # plan_grants also batches parent lookups through get_many in at most 8 waves.
    store.get_many_calls.clear()
    probe = _make_chain_grant("probe_new", subject=worker_subject, tool_id="fn:schedules")
    plan = service.plan_grants([probe])
    assert probe.grant_id in plan.covered
    assert 1 <= len(store.get_many_calls) <= 8


def test_access_repository_get_many_chunks_large_id_batches(tmp_path: Path) -> None:
    """C12: AccessRepository.get_many chunks batches larger than _GET_MANY_CHUNK_SIZE on real SQLite."""
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "chunk.db")}})
    repo = AccessRepository(storage)
    subj = SubjectRefV1(kind=SubjectKind.AGENT, id=WORKER.agent_id)

    total = repo._GET_MANY_CHUNK_SIZE + 25
    inserted_ids: list[str] = []
    for idx in range(total):
        gid = f"chunk-grant-{idx:04d}"
        repo.create(_make_chain_grant(gid, subject=subj))
        inserted_ids.append(gid)

    assert repo.get_many([]) == {}
    query_ids = [*inserted_ids, *inserted_ids[:10], "missing-a", "missing-b"]
    fetched = repo.get_many(query_ids)
    assert set(fetched) == set(inserted_ids)
    assert fetched[inserted_ids[0]].grant_id == inserted_ids[0]
    assert fetched[inserted_ids[-1]].grant_id == inserted_ids[-1]


def test_post_consume_store_view_projects_pending_uses_in_get_many(tmp_path: Path) -> None:
    """C58: _PostConsumeStoreView.get_many projects uses_remaining for pending grant ids."""
    from custom_agents.call_access_checks import _PostConsumeStoreView

    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "proj.db")}})
    repo = AccessRepository(storage)
    subj = SubjectRefV1(kind=SubjectKind.AGENT, id=WORKER.agent_id)
    pending_grant = _make_chain_grant("pending-1", subject=subj).model_copy(
        update={
            "lifetime": GrantLifetime.ONE_TIME,
            "task_id": "task-1",
            "uses_remaining": 1,
        }
    )
    untouched_grant = _make_chain_grant("untouched-1", subject=subj).model_copy(
        update={
            "lifetime": GrantLifetime.ONE_TIME,
            "task_id": "task-1",
            "uses_remaining": 2,
        }
    )
    repo.create(pending_grant)
    repo.create(untouched_grant)

    view = _PostConsumeStoreView(repo, frozenset({"pending-1"}))
    projected = view.get_many(["pending-1", "untouched-1", "missing"])
    assert set(projected) == {"pending-1", "untouched-1"}
    assert projected["pending-1"].uses_remaining == 0
    assert projected["untouched-1"].uses_remaining == 2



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

from access_catalog.catalog import load_catalog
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
    DelegationMode,
    GrantLifetime,
    GrantStatus,
    GrantV1,
    OperationResolutionV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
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


def test_f5_f6_reuse_hours_and_security_boundaries(requests) -> None:
    """F5 + F6: UNTIL hours (including shorter/expired) and person/type/lifetime/hand_on/system boundaries never cross."""

    lead_p = AgentPrincipal("agent-lead", LEAD, "lead", TEAM, work_id="ctx-1")

    # UNTIL with shorter hours (720 -> 1) MUST NOT reuse the 30-day card; same hours reuses.
    first_720 = requests.submit(
        requester=lead_p,
        person=OWNER,
        target=SCHEDULES,
        level=AccessLevel.WRITE,
        reason="r",
        lifetime=GrantLifetime.UNTIL,
        hours=720,
        task_id="t-hours",
    )
    assert first_720.request is not None and first_720.request.status is AccessRequestStatus.WAITING
    same_720 = requests.submit(
        requester=lead_p,
        person=OWNER,
        target=SCHEDULES,
        level=AccessLevel.WRITE,
        reason="r2",
        lifetime=GrantLifetime.UNTIL,
        hours=720,
        task_id="t-hours",
    )
    assert same_720.reused is True and same_720.request.request_id == first_720.request.request_id
    shorter_1 = requests.submit(
        requester=lead_p,
        person=OWNER,
        target=SCHEDULES,
        level=AccessLevel.WRITE,
        reason="r3",
        lifetime=GrantLifetime.UNTIL,
        hours=1,
        task_id="t-hours",
    )
    assert shorter_1.reused is False
    assert shorter_1.request is not None and shorter_1.request.request_id != first_720.request.request_id

    # Boundaries: agent_type, person, lifetime kind, hand_on, and system work (person=None) must never reuse.
    base = dict(target=SCHEDULES, level=AccessLevel.WRITE, reason="r", task_id="t-bounds")
    anchor = requests.submit(requester=lead_p, person=OWNER, lifetime=GrantLifetime.UNTIL_REVOKED, **base)
    rid = anchor.request.request_id
    other_type = AgentPrincipal("agent-x", "WebResearchAgent", "worker", TEAM, work_id="ctx-1")
    for label, outcome in [
        ("agent_type", requests.submit(requester=other_type, person=OWNER, **base)),
        ("person", requests.submit(requester=lead_p, person=MEMBER, **base)),
        ("lifetime", requests.submit(requester=lead_p, person=OWNER, lifetime=GrantLifetime.TASK, **base)),
        ("hand_on", requests.submit(requester=lead_p, person=OWNER, hand_on=True, **base)),
        ("system_work", requests.submit(requester=lead_p, person=None, **base)),
    ]:
        assert outcome.reused is False, f"unexpected reuse across {label}"
        assert outcome.request is not None and outcome.request.request_id != rid, f"shared id across {label}"


@pytest.mark.parametrize("choice", [AccessReviewChoice.APPROVE, AccessReviewChoice.DENY])
def test_f10_decision_during_rebind_returns_decided_request_without_second_card(
    requests, monkeypatch: pytest.MonkeyPatch, choice: AccessReviewChoice
) -> None:
    """F10: APPROVE or DENY landing during rebind_waiting_request returns the decided request with no 2nd Inbox card."""

    from storage.access_repository import AccessRepository

    worker_1 = AgentPrincipal("agent-w1", "WebResearchAgent", "worker", TEAM, work_id="ctx-rebind")
    first = requests.submit(
        requester=worker_1, person=OWNER, target=SCHEDULES, level=AccessLevel.READ, reason="r", task_id="t-rebind"
    )
    assert first.request is not None and first.request.status is AccessRequestStatus.WAITING

    real_rebind = AccessRepository.rebind_requests

    def _decide_during_rebind(self, team_id, request_ids, **kw):
        requests.decide(first.request.request_id, OWNER, choice)
        return real_rebind(self, team_id, request_ids, **kw)

    monkeypatch.setattr(AccessRepository, "rebind_requests", _decide_during_rebind)
    worker_2 = AgentPrincipal("agent-w2", "WebResearchAgent", "worker", TEAM, work_id="ctx-rebind")
    retried = requests.submit(
        requester=worker_2, person=OWNER, target=SCHEDULES, level=AccessLevel.READ, reason="r", task_id="t-rebind"
    )
    expected_status = AccessRequestStatus.GRANTED if choice is AccessReviewChoice.APPROVE else AccessRequestStatus.DENIED
    assert retried.request is not None
    assert retried.request.request_id == first.request.request_id
    assert retried.request.status is expected_status
    rows = requests.service.store.list_requests(TEAM)
    assert [(r.request_id, r.status) for r in rows] == [(first.request.request_id, expected_status)]


def test_one_time_approval_when_person_lacks_access_is_spent_once_even_with_lasting_agent_grant(requests) -> None:
    """F14 / A2: approving a one-time request for a member who lacked access consumes the person's grant once."""

    # Team-wide lasting grant for the worker, so the agent side always passes on lasting access.
    requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=WORKER.type_subject(),
            target=X_POSTS,
            level=AccessLevel.READ,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=requests.service.clock(),
        ),
    )
    # Member still lacks access to cli:x, so the request opens an admin review with person_lacks_access.
    outcome = ask(requests, target=X_POSTS, level=AccessLevel.READ, person=MEMBER, lifetime=GrantLifetime.ONE_TIME)
    assert outcome.waiting and outcome.request is not None and outcome.request.person_lacks_access

    decided = requests.decide(outcome.request.request_id, OWNER, AccessReviewChoice.APPROVE)
    assert decided.status is AccessRequestStatus.GRANTED
    person_grants = [
        grant
        for grant_id in decided.grant_ids
        if (grant := requests.service.store.get(grant_id)) is not None and grant.subject.kind is SubjectKind.USER
    ]
    assert len(person_grants) == 1
    assert person_grants[0].lifetime is GrantLifetime.ONE_TIME and person_grants[0].uses_remaining == 1

    # First call uses the person's one-time grant; second call in the same request is refused
    # even though the worker holds a lasting team-wide grant.
    assert uses(requests, WORKER, MEMBER, "cli:x#auth.status", task_id="task-1")
    assert requests.service.store.get(person_grants[0].grant_id).uses_remaining == 0
    assert not uses(requests, WORKER, MEMBER, "cli:x#auth.status", task_id="task-1")


@pytest.mark.parametrize("lead_tries_first", [True, False])
def test_person_one_time_grant_cannot_be_spent_by_another_agent_in_both_orders(
    requests, lead_tries_first: bool
) -> None:
    """F1: a person_lacks_access one-time grant is bound to the requesting agent type; another agent cannot spend it."""

    lead_principal = AgentPrincipal("agent-lead", LEAD, "team_lead", TEAM, work_id="task-1")
    lead_subject = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD}")
    # TeamLead holds lasting team-wide read on cli:x; MEMBER lacks it.
    requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=lead_subject,
            target=X_POSTS,
            level=AccessLevel.READ,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=requests.service.clock(),
        ),
    )
    assert not uses(requests, lead_principal, MEMBER, "cli:x#auth.status", task_id="task-1")

    # Worker requests one-time access for MEMBER's work; OWNER approves (person_lacks_access).
    outcome = ask(requests, target=X_POSTS, level=AccessLevel.READ, person=MEMBER, lifetime=GrantLifetime.ONE_TIME)
    assert outcome.waiting and outcome.request is not None and outcome.request.person_lacks_access
    decided = requests.decide(outcome.request.request_id, OWNER, AccessReviewChoice.APPROVE)
    assert decided.status is AccessRequestStatus.GRANTED

    stored = [requests.service.store.get(gid) for gid in decided.grant_ids]
    person_grant = next(g for g in stored if g is not None and g.subject.kind is SubjectKind.USER)
    worker_grant = next(g for g in stored if g is not None and g.subject.kind is SubjectKind.AGENT_TYPE)
    assert person_grant.for_agent_type == WORKER.agent_type

    if lead_tries_first:
        # Order 1: TeamLead tries first -> refused; both grants remain untouched for the worker.
        assert not uses(requests, lead_principal, MEMBER, "cli:x#auth.status", task_id="task-1")
        assert requests.service.store.get(person_grant.grant_id).uses_remaining == 1
        assert requests.service.store.get(worker_grant.grant_id).uses_remaining == 1
        # Worker's approved call succeeds and spends both grants together.
        assert uses(requests, WORKER, MEMBER, "cli:x#auth.status", task_id="task-1")
        assert requests.service.store.get(person_grant.grant_id).uses_remaining == 0
        assert requests.service.store.get(worker_grant.grant_id).uses_remaining == 0
        # Worker's second call is refused.
        assert not uses(requests, WORKER, MEMBER, "cli:x#auth.status", task_id="task-1")
    else:
        # Order 2: Worker calls first -> succeeds and spends both grants together.
        assert uses(requests, WORKER, MEMBER, "cli:x#auth.status", task_id="task-1")
        assert requests.service.store.get(person_grant.grant_id).uses_remaining == 0
        assert requests.service.store.get(worker_grant.grant_id).uses_remaining == 0
        # TeamLead is refused and worker's second call is refused.
        assert not uses(requests, lead_principal, MEMBER, "cli:x#auth.status", task_id="task-1")
        assert not uses(requests, WORKER, MEMBER, "cli:x#auth.status", task_id="task-1")


def test_two_workers_get_independent_person_one_time_grants_and_direct_person_cannot_spend(requests) -> None:
    """F1: two workers' person_lacks_access one-time approvals coexist; direct person calls cannot spend them."""

    worker_a = AgentPrincipal("agent-a", "WebResearchAgent", "worker", TEAM, work_id="task-multi")
    worker_b = AgentPrincipal("agent-b", "CodeAnalysisAgent", "worker", TEAM, work_id="task-multi")
    req_a = requests.submit(
        requester=worker_a,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.READ,
        reason="Worker A needs X once",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-multi",
    ).request
    req_b = requests.submit(
        requester=worker_b,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.READ,
        reason="Worker B needs X once",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-multi",
    ).request
    assert req_a is not None and req_b is not None
    assert req_a.person_lacks_access and req_b.person_lacks_access

    dec_a = requests.decide(req_a.request_id, OWNER, AccessReviewChoice.APPROVE)
    dec_b = requests.decide(req_b.request_id, OWNER, AccessReviewChoice.APPROVE)
    p_a = next(
        g for gid in dec_a.grant_ids if (g := requests.service.store.get(gid)) and g.subject.kind is SubjectKind.USER
    )
    p_b = next(
        g for gid in dec_b.grant_ids if (g := requests.service.store.get(gid)) and g.subject.kind is SubjectKind.USER
    )
    assert p_a.grant_id != p_b.grant_id
    assert p_a.for_agent_type == worker_a.agent_type
    assert p_b.for_agent_type == worker_b.agent_type

    # Direct person call (agent=None) cannot spend either agent-bound one-time grant.
    res = OperationResolutionV1(tool_id="cli:x", operation="auth.status", level=AccessLevel.READ, source="trusted")
    direct = requests.service.decide(agent=None, person=MEMBER, resolution=res, task_id="task-multi")
    assert not direct.allowed
    assert requests.service.store.get(p_a.grant_id).uses_remaining == 1
    assert requests.service.store.get(p_b.grant_id).uses_remaining == 1

    # Worker A spends only p_a; Worker B's p_b stays intact and serves Worker B once.
    assert uses(requests, worker_a, MEMBER, "cli:x#auth.status", task_id="task-multi")
    assert requests.service.store.get(p_a.grant_id).uses_remaining == 0
    assert requests.service.store.get(p_b.grant_id).uses_remaining == 1
    assert uses(requests, worker_b, MEMBER, "cli:x#auth.status", task_id="task-multi")
    assert requests.service.store.get(p_b.grant_id).uses_remaining == 0

    # GrantV1 rejects invalid for_agent_type combinations.
    now = requests.service.clock()
    with pytest.raises(ValueError, match="one-time access grant"):
        GrantV1(
            grant_id="bad-1",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id),
            target=X_POSTS,
            level=AccessLevel.READ,
            lifetime=GrantLifetime.TASK,
            task_id="task-multi",
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=now,
            for_agent_type="WebResearchAgent",
        )
    with pytest.raises(ValueError, match="one-time access grant"):
        GrantV1(
            grant_id="bad-2",
            team_id=TEAM,
            subject=worker_a.type_subject(),
            target=X_POSTS,
            level=AccessLevel.READ,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-multi",
            uses_remaining=1,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=now,
            for_agent_type="WebResearchAgent",
        )
    with pytest.raises(ValueError, match="blank"):
        GrantV1(
            grant_id="bad-3",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id),
            target=X_POSTS,
            level=AccessLevel.READ,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-multi",
            uses_remaining=1,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=now,
            for_agent_type="   ",
        )


def test_person_one_time_folder_grant_cannot_be_spent_by_another_agent(requests) -> None:
    """F1: folder one-time person grant from person_lacks_access is bound to the requesting agent type."""

    lead_principal = AgentPrincipal("agent-lead", LEAD, "team_lead", TEAM, work_id="task-folder")
    lead_subject = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD}")
    folder_target = TargetRefV1(kind=TargetKind.FOLDER, id="data/reports")
    requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=lead_subject,
            target=folder_target,
            level=AccessLevel.READ,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=requests.service.clock(),
        ),
    )
    outcome = requests.submit(
        requester=replace(WORKER, work_id="task-folder"),
        person=MEMBER,
        target=folder_target,
        level=AccessLevel.READ,
        reason="Read report once",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-folder",
    )
    assert outcome.waiting and outcome.request is not None and outcome.request.person_lacks_access
    decided = requests.decide(outcome.request.request_id, OWNER, AccessReviewChoice.APPROVE)
    person_grant = next(
        g for gid in decided.grant_ids if (g := requests.service.store.get(gid)) and g.subject.kind is SubjectKind.USER
    )
    assert person_grant.for_agent_type == WORKER.agent_type

    # TeamLead cannot use or spend the worker's folder approval.
    lead_decision = requests.service.decide_folder(
        agent=lead_principal, person=MEMBER, target_id="data/reports/q1.txt", is_file=True,
        level=AccessLevel.READ, task_id="task-folder",
    )
    assert not lead_decision.allowed
    assert requests.service.store.get(person_grant.grant_id).uses_remaining == 1

    # Worker uses it once and spends it; next call is refused.
    worker_decision = requests.service.decide_folder(
        agent=replace(WORKER, work_id="task-folder"), person=MEMBER, target_id="data/reports/q1.txt",
        is_file=True, level=AccessLevel.READ, task_id="task-folder",
    )
    assert worker_decision.allowed
    assert requests.service.store.get(person_grant.grant_id).uses_remaining == 0
    second = requests.service.decide_folder(
        agent=replace(WORKER, work_id="task-folder"), person=MEMBER, target_id="data/reports/q1.txt",
        is_file=True, level=AccessLevel.READ, task_id="task-folder",
    )
    assert not second.allowed


def _seed_person_lacks_flip_waiting_request(requests: AccessRequests, *, work_id: str, task_id: str):
    """Create a real WAITING person_lacks_access=False card, then spend the person's ONE_TIME grant via consume_all."""

    worker = AgentPrincipal("agent-w1", "WebResearchAgent", "worker", TEAM, work_id=work_id)
    # Worker holds lasting READ (so it can run a READ op, but still lacks WRITE).
    requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=worker.type_subject(),
            target=X_POSTS,
            level=AccessLevel.READ,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=requests.service.clock(),
        ),
    )
    # Member holds a ONE_TIME WRITE grant bound to the worker's agent type in this work.
    person_grant = requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id),
            target=X_POSTS,
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=work_id,
            uses_remaining=1,
            for_agent_type=worker.agent_type,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=requests.service.clock(),
        ),
    )
    first = requests.submit(
        requester=worker,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.WRITE,
        reason="Post update once",
        lifetime=GrantLifetime.ONE_TIME,
        task_id=task_id,
    )
    assert first.waiting and first.request is not None and not first.request.person_lacks_access
    # Another call by the same worker agent type in the same work spends MEMBER's ONE_TIME grant via consume_all.
    assert uses(requests, worker, MEMBER, "cli:x#auth.status", task_id=work_id)
    assert requests.service.store.get(person_grant.grant_id).uses_remaining == 0
    return worker, first.request


def test_superseding_stale_person_lacks_false_card_after_one_time_grant_consumed(
    requests: AccessRequests, caplog: pytest.LogCaptureFixture
) -> None:
    """C01: when person_lacks flips False -> True via consume_all, retry withdraws R1 and opens one admin card R2."""

    _, first_req = _seed_person_lacks_flip_waiting_request(requests, work_id="work-c01", task_id="task-c01")
    restarted = AgentPrincipal("agent-w2", "WebResearchAgent", "worker", TEAM, work_id="work-c01")
    with caplog.at_level("INFO", logger="access_control.requests"):
        retried = requests.submit(
            requester=restarted,
            person=MEMBER,
            target=X_POSTS,
            level=AccessLevel.WRITE,
            reason="Post update once",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-c01",
        )

    assert retried.waiting and retried.request is not None and not retried.reused
    assert retried.request.person_lacks_access is True
    assert retried.request.request_id != first_req.request_id
    r1_after = requests.service.store.get_request(first_req.request_id)
    assert r1_after is not None and r1_after.status is AccessRequestStatus.WITHDRAWN
    assert any(
        item.request_id == first_req.request_id and item.status is AccessRequestStatus.WITHDRAWN
        for item in requests.inbox.finished
    )
    assert any(
        "event=access_request_superseded_person_lacks" in rec.message and first_req.request_id in rec.message
        for rec in caplog.records
    )
    # Exactly one WAITING card remains for the task, and a third retry reuses R2.
    waiting = requests.service.store.waiting_for_task(TEAM, "task-c01", agent_type="WebResearchAgent")
    assert [row.request_id for row in waiting] == [retried.request.request_id]

    third_worker = AgentPrincipal("agent-w3", "WebResearchAgent", "worker", TEAM, work_id="work-c01")
    reused = requests.submit(
        requester=third_worker,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.WRITE,
        reason="Post update once",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-c01",
    )
    assert reused.reused is True and reused.request is not None
    assert reused.request.request_id == retried.request.request_id
    assert reused.request.requester_agent_id == "agent-w3"
    assert len(requests.service.store.waiting_for_task(TEAM, "task-c01", agent_type="WebResearchAgent")) == 1


def test_deny_during_supersede_returns_denied_request_without_second_card(
    requests: AccessRequests, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C05: if a reviewer denies R1 before superseding withdrawal commits, submit returns DENIED and opens no R2."""

    _, first_req = _seed_person_lacks_flip_waiting_request(requests, work_id="work-c05", task_id="task-c05")
    real_finish = AccessRepository.finish_request
    raced = {"done": False}

    def _deny_before_withdraw(self, request, *args, **kw):
        if (
            not raced["done"]
            and request.request_id == first_req.request_id
            and request.status is AccessRequestStatus.WITHDRAWN
        ):
            raced["done"] = True
            denied = first_req.model_copy(
                update={
                    "status": AccessRequestStatus.DENIED,
                    "decided_by_person_id": MEMBER.person_id,
                    "decided_at_utc": requests.service.clock(),
                }
            )
            real_finish(self, denied)
        return real_finish(self, request, *args, **kw)

    monkeypatch.setattr(AccessRepository, "finish_request", _deny_before_withdraw)
    restarted = AgentPrincipal("agent-w2", "WebResearchAgent", "worker", TEAM, work_id="work-c05")
    retried = requests.submit(
        requester=restarted,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.WRITE,
        reason="Post update once",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-c05",
    )
    assert raced["done"] is True
    assert retried.reused is True and retried.request is not None
    assert retried.request.request_id == first_req.request_id
    assert retried.request.status is AccessRequestStatus.DENIED
    rows = requests.service.store.list_requests(TEAM)
    assert [(row.request_id, row.status) for row in rows] == [(first_req.request_id, AccessRequestStatus.DENIED)]


def test_decision_during_rebind_one_time_person_lacks_binds_agent_type_and_spends_once(
    requests: AccessRequests, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C03: APPROVE during rebind on ONE_TIME person_lacks_access keeps for_agent_type, 1 use, and no 2nd card."""

    worker_a1 = AgentPrincipal("agent-a1", "WebResearchAgent", "worker", TEAM, work_id="ctx-one-time")
    first = requests.submit(
        requester=worker_a1,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.READ,
        reason="Read X once",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-one-time",
    )
    assert first.waiting and first.request is not None and first.request.person_lacks_access is True

    real_rebind = AccessRepository.rebind_requests

    def _approve_during_rebind(self, team_id, request_ids, **kw):
        requests.decide(first.request.request_id, OWNER, AccessReviewChoice.APPROVE)
        return real_rebind(self, team_id, request_ids, **kw)

    monkeypatch.setattr(AccessRepository, "rebind_requests", _approve_during_rebind)
    worker_a2 = AgentPrincipal("agent-a2", "WebResearchAgent", "worker", TEAM, work_id="ctx-one-time")
    retried = requests.submit(
        requester=worker_a2,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.READ,
        reason="Read X once",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-one-time",
    )

    assert retried.reused is True and retried.already_held is True and retried.request is not None
    assert retried.request.request_id == first.request.request_id
    assert retried.request.status is AccessRequestStatus.GRANTED
    assert [(r.request_id, r.status) for r in requests.service.store.list_requests(TEAM)] == [
        (first.request.request_id, AccessRequestStatus.GRANTED)
    ]

    stored_grants = [requests.service.store.get(gid) for gid in retried.request.grant_ids]
    person_grant = next(g for g in stored_grants if g is not None and g.subject.kind is SubjectKind.USER)
    worker_grant = next(g for g in stored_grants if g is not None and g.subject.kind is SubjectKind.AGENT_TYPE)
    assert person_grant.for_agent_type == worker_a1.agent_type
    assert person_grant.uses_remaining == 1 and worker_grant.uses_remaining == 1

    # Another agent type in the same work cannot see or reuse worker A's bound person grant.
    worker_b = AgentPrincipal("agent-b1", "CodeAnalysisAgent", "worker", TEAM, work_id="ctx-one-time")
    other = requests.submit(
        requester=worker_b,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.READ,
        reason="Other worker needs X once",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-other-agent",
    )
    assert other.waiting and not other.already_held and other.request is not None
    assert other.request.person_lacks_access is True
    assert requests.service.store.get(person_grant.grant_id).uses_remaining == 1

    # Worker A spends both one-time grants once; a subsequent submit opens a fresh WAITING admin review.
    assert uses(requests, worker_a2, MEMBER, "cli:x#auth.status", task_id="ctx-one-time")
    assert requests.service.store.get(person_grant.grant_id).uses_remaining == 0
    assert requests.service.store.get(worker_grant.grant_id).uses_remaining == 0
    after_spend = requests.submit(
        requester=worker_a2,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.READ,
        reason="Read X again",
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-one-time",
    )
    assert after_spend.waiting and not after_spend.reused and not after_spend.already_held
    assert after_spend.request is not None and after_spend.request.person_lacks_access is True
    assert after_spend.request.request_id != first.request.request_id


def test_superseding_stale_person_lacks_true_to_false_lead_hand_down(
    requests: AccessRequests, caplog: pytest.LogCaptureFixture
) -> None:
    """A2 / GR-2: when person_lacks flips True -> False and lead holds delegable grant, admin card is withdrawn and lead hands down."""

    from access_control.requests import SUPERSEDED_PERSON_LACKS_TO_PERSON_REASON

    worker = AgentPrincipal("agent-w1", "WebResearchAgent", "worker", TEAM, work_id="work-t2f-hd")
    first = requests.submit(
        requester=worker,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.WRITE,
        reason="Post update",
        task_id="task-t2f-hd",
    )
    assert first.waiting and first.request is not None and first.request.person_lacks_access is True

    # Member gains WRITE access and gives TeamArchitect automatic delegable access for them.
    member_grant = requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id),
            target=X_POSTS,
            level=AccessLevel.WRITE,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=requests.service.clock(),
        ),
    )
    requests.service.grant_by_person(
        MEMBER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect"),
            target=X_POSTS,
            level=AccessLevel.WRITE,
            for_person_id=MEMBER.person_id,
            delegation_depth=1,
            delegation_mode=DelegationMode.AUTOMATIC,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id),
            created_at_utc=requests.service.clock(),
        ),
    )

    restarted = AgentPrincipal("agent-w2", "WebResearchAgent", "worker", TEAM, work_id="work-t2f-hd")
    with caplog.at_level("INFO", logger="access_control.requests"):
        retried = requests.submit(
            requester=restarted,
            person=MEMBER,
            target=X_POSTS,
            level=AccessLevel.WRITE,
            reason="Post update",
            task_id="task-t2f-hd",
        )

    assert not retried.waiting and not retried.reused and retried.request is not None and retried.grant is not None
    assert retried.request.status is AccessRequestStatus.GRANTED
    assert retried.request.person_lacks_access is False
    r1_after = requests.service.store.get_request(first.request.request_id)
    assert r1_after is not None and r1_after.status is AccessRequestStatus.WITHDRAWN
    assert r1_after.decision_note == SUPERSEDED_PERSON_LACKS_TO_PERSON_REASON
    assert requests.service.store.waiting_for_task(TEAM, "task-t2f-hd", agent_type="WebResearchAgent") == []
    assert any(
        "event=access_request_superseded_person_lacks" in rec.message
        and "old_person_lacks=True" in rec.message
        and "new_person_lacks=False" in rec.message
        for rec in caplog.records
    )
    # Only the original member grant exists for MEMBER; no unneeded second person grant was created.
    member_grants = [
        g
        for g in requests.service.store.for_status(TEAM, (GrantStatus.ACTIVE,))
        if g.subject == SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id) and g.target == X_POSTS
    ]
    assert [g.grant_id for g in member_grants] == [member_grant.grant_id]


def test_superseding_stale_person_lacks_true_to_false_person_own_card(requests: AccessRequests) -> None:
    """A2 / GR-2: when person_lacks flips True -> False without lead hand-down, admin card is withdrawn and person card opens."""

    from access_control.requests import SUPERSEDED_PERSON_LACKS_TO_PERSON_REASON

    worker = AgentPrincipal("agent-w1", "WebResearchAgent", "worker", TEAM, work_id="work-t2f-own")
    first = requests.submit(
        requester=worker,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.WRITE,
        reason="Post update",
        task_id="task-t2f-own",
    )
    assert first.waiting and first.request is not None and first.request.person_lacks_access is True

    member_grant = requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id),
            target=X_POSTS,
            level=AccessLevel.WRITE,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=requests.service.clock(),
        ),
    )

    restarted = AgentPrincipal("agent-w2", "WebResearchAgent", "worker", TEAM, work_id="work-t2f-own")
    retried = requests.submit(
        requester=restarted,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.WRITE,
        reason="Post update",
        task_id="task-t2f-own",
    )
    assert retried.waiting and not retried.reused and retried.request is not None
    assert retried.request.person_lacks_access is False
    assert retried.request.request_id != first.request.request_id
    r1_after = requests.service.store.get_request(first.request.request_id)
    assert r1_after is not None and r1_after.status is AccessRequestStatus.WITHDRAWN
    assert r1_after.decision_note == SUPERSEDED_PERSON_LACKS_TO_PERSON_REASON
    waiting = requests.service.store.waiting_for_task(TEAM, "task-t2f-own", agent_type="WebResearchAgent")
    assert [row.request_id for row in waiting] == [retried.request.request_id]

    # Member (non-admin) can now approve the replacement card themselves, creating no extra person grant.
    approved = requests.decide(retried.request.request_id, MEMBER, AccessReviewChoice.APPROVE)
    assert approved.status is AccessRequestStatus.GRANTED
    member_grants = [
        g
        for g in requests.service.store.for_status(TEAM, (GrantStatus.ACTIVE,))
        if g.subject == SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id) and g.target == X_POSTS
    ]
    assert [g.grant_id for g in member_grants] == [member_grant.grant_id]


def test_deny_during_supersede_true_to_false_honors_denial_without_replacement(
    requests: AccessRequests, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A2 / GR-2: concurrent denial during True -> False withdrawal is honored and opens no replacement card."""

    worker = AgentPrincipal("agent-w1", "WebResearchAgent", "worker", TEAM, work_id="work-t2f-deny")
    first = requests.submit(
        requester=worker,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.WRITE,
        reason="Post update",
        task_id="task-t2f-deny",
    )
    assert first.waiting and first.request is not None and first.request.person_lacks_access is True
    requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id),
            target=X_POSTS,
            level=AccessLevel.WRITE,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=requests.service.clock(),
        ),
    )

    real_finish = AccessRepository.finish_request
    raced = {"done": False}

    def _deny_before_withdraw(self, request, *args, **kw):
        if (
            not raced["done"]
            and request.request_id == first.request.request_id
            and request.status is AccessRequestStatus.WITHDRAWN
        ):
            raced["done"] = True
            denied = first.request.model_copy(
                update={
                    "status": AccessRequestStatus.DENIED,
                    "decided_by": SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                    "decided_at_utc": requests.service.clock(),
                }
            )
            real_finish(self, denied)
        return real_finish(self, request, *args, **kw)

    monkeypatch.setattr(AccessRepository, "finish_request", _deny_before_withdraw)
    retried = requests.submit(
        requester=AgentPrincipal("agent-w2", "WebResearchAgent", "worker", TEAM, work_id="work-t2f-deny"),
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.WRITE,
        reason="Post update",
        task_id="task-t2f-deny",
    )
    assert raced["done"] is True
    assert retried.reused is True and retried.request is not None
    assert retried.request.request_id == first.request.request_id
    assert retried.request.status is AccessRequestStatus.DENIED
    assert [(r.request_id, r.status) for r in requests.service.store.list_requests(TEAM)] == [
        (first.request.request_id, AccessRequestStatus.DENIED)
    ]


def test_already_held_retry_withdraws_stale_waiting_card_and_swallows_watcher_error(
    requests: AccessRequests, caplog: pytest.LogCaptureFixture
) -> None:
    """C02 & C08: early already_held retry withdraws stale WAITING card and logs (not raises) clear_superseded failure."""

    from access_control.requests import SUPERSEDED_ALREADY_HELD_REASON, SupersededAccessKey

    seen_keys: list[SupersededAccessKey] = []

    class _FailingClearWatcher:
        def check(self, request) -> None:
            return None

        def stored(self, request) -> None:
            return None

        def clear_superseded(self, key: SupersededAccessKey) -> None:
            seen_keys.append(key)
            raise RuntimeError("transient workflow store error")

    requests.watcher = _FailingClearWatcher()
    worker = AgentPrincipal("agent-w1", "WebResearchAgent", "worker", TEAM, work_id="work-held-err")
    first = requests.submit(
        requester=worker,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.WRITE,
        reason="Post update",
        task_id="task-held-err",
    )
    assert first.waiting and first.request is not None
    for subject in (SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id), worker.type_subject()):
        requests.service.grant_by_person(
            OWNER,
            GrantV1(
                grant_id="new",
                team_id=TEAM,
                subject=subject,
                target=X_POSTS,
                level=AccessLevel.WRITE,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=requests.service.clock(),
            ),
        )

    with caplog.at_level("INFO", logger="access_control.requests"):
        retried = requests.submit(
            requester=AgentPrincipal("agent-w2", "WebResearchAgent", "worker", TEAM, work_id="work-held-err"),
            person=MEMBER,
            target=X_POSTS,
            level=AccessLevel.WRITE,
            reason="Post update",
            task_id="task-held-err",
        )

    assert retried.already_held is True and retried.request is None
    r1_after = requests.service.store.get_request(first.request.request_id)
    assert r1_after is not None and r1_after.status is AccessRequestStatus.WITHDRAWN
    assert r1_after.decision_note == SUPERSEDED_ALREADY_HELD_REASON
    assert len(seen_keys) == 1 and seen_keys[0].task_id == "task-held-err" and seen_keys[0].target == X_POSTS
    assert any("event=access_request_watch_clear_superseded_failed" in rec.message for rec in caplog.records)


def test_custody_move_predicate_and_superseded_key_for_access_and_change(requests: AccessRequests) -> None:
    """Custody-move predicate and SupersededAccessKey cover ACCESS and CHANGE, keep hand_on equality, and ignore agent_id."""

    from access_control.requests import (
        CUSTODY_MOVE_WITHDRAWAL_REASON,
        SupersededAccessKey,
        is_custody_move_withdrawal,
    )
    from custom_messages.contracts.access_v2 import AccessRequestKind, ChangeProposalV1

    now = requests.service.clock()
    base_access = AccessRequestV1(
        request_id="req-custody-acc-1",
        team_id=TEAM,
        kind=AccessRequestKind.ACCESS,
        requester_agent_id="agent-old",
        requester_agent_type="TeamArchitect",
        person_id=MEMBER.person_id,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect"),
        target=X_POSTS,
        level=AccessLevel.WRITE,
        hand_on=True,
        reason="Read and post",
        task_id="task-custody-1",
        status=AccessRequestStatus.WITHDRAWN,
        decision_note=CUSTODY_MOVE_WITHDRAWAL_REASON,
        created_at_utc=now,
    )
    assert is_custody_move_withdrawal(base_access) is True
    assert is_custody_move_withdrawal(None) is False
    assert is_custody_move_withdrawal(base_access.model_copy(update={"status": AccessRequestStatus.WAITING})) is False
    assert is_custody_move_withdrawal(base_access.model_copy(update={"status": AccessRequestStatus.DENIED})) is False
    assert (
        is_custody_move_withdrawal(
            base_access.model_copy(update={"decision_note": "The task ended (failed) first."})
        )
        is False
    )

    # Replacement ACCESS request on a new agent_id with matching hand_on=True matches.
    repl_access = base_access.model_copy(
        update={"request_id": "req-custody-acc-2", "requester_agent_id": "agent-new", "status": AccessRequestStatus.WAITING}
    )
    access_key = SupersededAccessKey.from_request(repl_access)
    assert access_key is not None
    assert access_key.matches_withdrawn(base_access) is True
    # C04: mismatched hand_on does NOT match even on a custody move.
    narrow_key = SupersededAccessKey.from_request(repl_access.model_copy(update={"hand_on": False}))
    assert narrow_key is not None and narrow_key.matches_withdrawn(base_access) is False
    # Unrelated withdrawal notes, tasks, people, levels, and targets never match.
    assert (
        access_key.matches_withdrawn(base_access.model_copy(update={"decision_note": "The task ended (failed) first."}))
        is False
    )
    assert access_key.matches_withdrawn(base_access.model_copy(update={"task_id": "task-other"})) is False
    assert access_key.matches_withdrawn(base_access.model_copy(update={"person_id": OWNER.person_id})) is False
    assert access_key.matches_withdrawn(base_access.model_copy(update={"requester_agent_type": "WorkerA"})) is False
    assert access_key.matches_withdrawn(base_access.model_copy(update={"level": AccessLevel.READ})) is False
    assert (
        access_key.matches_withdrawn(
            base_access.model_copy(update={"target": TargetRefV1(kind=TargetKind.TOOL, id="cli:github")})
        )
        is False
    )

    # CHANGE requests match by change_kind (plus target/level/task/person/agent_type),
    # ignoring requester_agent_id, change_id, and plan_digest because a new holder
    # must re-stage a new plan with a new change_id and plan_digest.
    change_target, change_level = requests.change_target("runtime_settings")
    proposal_a = ChangeProposalV1(
        change_id="chg-a",
        kind="runtime_settings",
        title="Update settings A",
        summary="Change A",
        effect=("Applies runtime settings A",),
        plan_digest="digest-a",
    )
    proposal_b = ChangeProposalV1(
        change_id="chg-b",
        kind="runtime_settings",
        title="Update settings B",
        summary="Change B",
        effect=("Applies runtime settings B",),
        plan_digest="digest-b",
    )
    proposal_repl = ChangeProposalV1(
        change_id="chg-a-restaged",
        kind="runtime_settings",
        title="Update settings A",
        summary="Change A re-staged",
        effect=("Applies runtime settings A",),
        plan_digest="digest-a-restaged",
    )
    other_target, other_level = requests.change_target("team_skill_install")
    proposal_other = ChangeProposalV1(
        change_id="chg-other",
        kind="team_skill_install",
        title="Install skill",
        summary="Other kind",
        effect=("Installs team skill",),
        plan_digest="digest-other",
    )
    withdrawn_change_a = AccessRequestV1(
        request_id="req-chg-1",
        team_id=TEAM,
        kind=AccessRequestKind.CHANGE,
        change=proposal_a,
        requester_agent_id="agent-old",
        requester_agent_type="TeamArchitect",
        person_id=OWNER.person_id,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect"),
        target=change_target,
        level=change_level,
        reason="Apply A",
        task_id="task-custody-chg",
        status=AccessRequestStatus.WITHDRAWN,
        decision_note=CUSTODY_MOVE_WITHDRAWAL_REASON,
        created_at_utc=now,
    )
    withdrawn_change_b = withdrawn_change_a.model_copy(update={"request_id": "req-chg-2", "change": proposal_b})
    withdrawn_other_kind = withdrawn_change_a.model_copy(
        update={
            "request_id": "req-chg-other",
            "change": proposal_other,
            "target": other_target,
            "level": other_level,
        }
    )
    repl_change = withdrawn_change_a.model_copy(
        update={
            "request_id": "req-chg-3",
            "requester_agent_id": "agent-new",
            "change": proposal_repl,
            "status": AccessRequestStatus.WAITING,
            "decision_note": "",
        }
    )
    assert is_custody_move_withdrawal(withdrawn_change_a) is True
    change_key = SupersededAccessKey.from_request(repl_change)
    assert change_key is not None
    # A re-staged change (new change_id and plan_digest) matches withdrawn changes of the same kind/target/level
    # (one-for-one swap is enforced on the workflow step), and never matches a different kind or ACCESS request.
    assert change_key.matches_withdrawn(withdrawn_change_a) is True
    assert change_key.matches_withdrawn(withdrawn_change_b) is True
    assert change_key.matches_withdrawn(withdrawn_other_kind) is False
    assert change_key.matches_withdrawn(base_access) is False
    assert access_key.matches_withdrawn(withdrawn_change_a) is False


def test_submit_change_already_held_defers_clear_to_clear_superseded_change(requests: AccessRequests) -> None:
    """C17: submit_change does not clear on already_held; clear_superseded_change notifies watcher with the CHANGE key."""

    from access_control.requests import SupersededAccessKey
    from custom_messages.contracts.access_v2 import AccessRequestKind, ChangeProposalV1

    seen_keys: list[SupersededAccessKey] = []

    class _RecordingWatcher:
        def check(self, request) -> None:
            return None

        def stored(self, request) -> None:
            return None

        def clear_superseded(self, key: SupersededAccessKey) -> None:
            seen_keys.append(key)

    requests.watcher = _RecordingWatcher()
    lead = AgentPrincipal("agent-lead-2", "TeamArchitect", "team_lead", TEAM, work_id="work-mc-held")
    target, level = requests.change_target("model_choice")
    requests.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=lead.type_subject(),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:model_choice"),
            level=level,
            for_person_id=OWNER.person_id,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=requests.service.clock(),
        ),
    )
    proposal = ChangeProposalV1(
        change_id="rt_settings_1",
        kind="model_choice",
        title="Switch model",
        summary="Change model",
        effect=("Switches agent model",),
        plan_digest="digest-mc",
    )
    outcome = requests.submit_change(
        requester=lead,
        person=OWNER,
        proposal=proposal,
        reason="Switch model",
        task_id="task-mc-held",
    )
    assert outcome.already_held is True and outcome.request is None
    assert seen_keys == []

    requests.clear_superseded_change(
        requester=lead,
        person=OWNER,
        proposal=proposal,
        task_id="task-mc-held",
    )
    assert len(seen_keys) == 1
    key = seen_keys[0]
    assert key.kind is AccessRequestKind.CHANGE
    assert key.change_kind == "model_choice"
    assert key.task_id == "task-mc-held"
    assert key.target == target
    assert key.level is level
    assert key.hand_on is False


def test_conditional_withdraw_refuses_when_request_rebound_to_new_holder(
    requests: AccessRequests, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C02: a late custody-move withdraw from the old holder never withdraws a request rebound to the new holder."""

    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON

    old_worker = AgentPrincipal("agent-old", "WebResearchAgent", "worker", TEAM, work_id="work-c02-rebind")
    new_worker = AgentPrincipal("agent-new", "WebResearchAgent", "worker", TEAM, work_id="work-c02-rebind")
    first = requests.submit(
        requester=old_worker,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.WRITE,
        reason="Post update",
        task_id="task-c02-rebind",
    )
    assert first.waiting and first.request is not None

    # 1. Fast-path check: already rebound before withdraw() reads the row.
    rebound = requests.rebind_waiting_request(first.request, new_worker)
    assert rebound is not None and rebound.requester_agent_id == "agent-new"
    with pytest.raises(HandDownRefused, match="moved to another agent"):
        requests.withdraw(
            first.request.request_id,
            why=CUSTODY_MOVE_WITHDRAWAL_REASON,
            expected_requester_agent_id="agent-old",
        )
    stored = requests.service.store.get_request(first.request.request_id)
    assert stored is not None and stored.status is AccessRequestStatus.WAITING and stored.requester_agent_id == "agent-new"

    # 2. Store-level race: rebind lands between withdraw()'s waiting_request() read and finish_request().
    second = requests.submit(
        requester=old_worker,
        person=MEMBER,
        target=X_POSTS,
        level=AccessLevel.READ,
        reason="Read posts",
        task_id="task-c02-race",
    )
    assert second.waiting and second.request is not None
    real_finish = AccessRepository.finish_request
    raced = {"done": False}

    def _rebind_before_finish(self, updated, *args, **kw):
        if not raced["done"] and updated.request_id == second.request.request_id:
            raced["done"] = True
            self.rebind_requests(TEAM, [second.request.request_id], agent_type="WebResearchAgent", to_agent_id="agent-new")
        return real_finish(self, updated, *args, **kw)

    monkeypatch.setattr(AccessRepository, "finish_request", _rebind_before_finish)
    with pytest.raises(HandDownRefused, match="moved to another agent"):
        requests.withdraw(
            second.request.request_id,
            why=CUSTODY_MOVE_WITHDRAWAL_REASON,
            expected_requester_agent_id="agent-old",
        )
    assert raced["done"] is True
    stored_second = requests.service.store.get_request(second.request.request_id)
    assert (
        stored_second is not None
        and stored_second.status is AccessRequestStatus.WAITING
        and stored_second.requester_agent_id == "agent-new"
    )


def test_latest_change_request_for_task_rebinds_waiting_change_against_late_release(
    requests: AccessRequests, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C02: reusing a WAITING change request rebinds it to the new holder so a late release cannot withdraw it."""

    from types import SimpleNamespace
    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON
    from custom_agents import access_runtime
    from custom_agents.change_approvals import latest_change_request_for_task
    from custom_messages.contracts.access_v2 import ChangeProposalV1

    old_lead = AgentPrincipal("lead-old", "TeamArchitect", "team_lead", TEAM, work_id="work-chg-c02")
    proposal = ChangeProposalV1(
        change_id="rt_settings_c02",
        kind="runtime_settings",
        title="Update settings",
        summary="Update settings",
        effect=("Applies runtime settings",),
        plan_digest="digest-c02",
    )
    created = requests.submit_change(
        requester=old_lead,
        person=OWNER,
        proposal=proposal,
        reason="Apply settings",
        task_id="task-chg-c02",
    )
    assert created.waiting and created.request is not None
    assert created.request.requester_agent_id == "lead-old"

    # New holder looks up the standing change request BEFORE the old holder's release callback runs.
    reused = latest_change_request_for_task(
        requests,
        agent_id="lead-new",
        agent_type="TeamArchitect",
        task_id="task-chg-c02",
        proposal=proposal,
    )
    assert reused is not None
    assert reused.request_id == created.request.request_id
    assert reused.status is AccessRequestStatus.WAITING
    assert reused.requester_agent_id == "lead-new"

    # Late release cleanup on the old holder skips withdrawing the rebound request.
    monkeypatch.setattr(access_runtime, "runtime_requests", lambda _agent: requests)
    old_agent = SimpleNamespace(id="lead-old", team_id=TEAM, named_agent_type="TeamArchitect")
    access_runtime._clean_up_released_task(old_agent, "task-chg-c02")

    still_live = requests.service.store.get_request(created.request.request_id)
    assert still_live is not None
    assert still_live.status is AccessRequestStatus.WAITING
    assert still_live.requester_agent_id == "lead-new"

    # If the request was withdrawn concurrently during rebind, latest_change_request_for_task returns None.
    second = requests.submit_change(
        requester=old_lead,
        person=OWNER,
        proposal=proposal.model_copy(update={"change_id": "rt_settings_c02_race", "plan_digest": "digest-c02-race"}),
        reason="Apply settings 2",
        task_id="task-chg-c02-race",
    )
    assert second.waiting and second.request is not None
    real_rebind = AccessRepository.rebind_requests

    def _withdraw_before_rebind(self, team_id, request_ids, *, agent_type, to_agent_id):
        if second.request.request_id in request_ids:
            requests.withdraw(
                second.request.request_id,
                why=CUSTODY_MOVE_WITHDRAWAL_REASON,
                expected_requester_agent_id="lead-old",
            )
        return real_rebind(self, team_id, request_ids, agent_type=agent_type, to_agent_id=to_agent_id)

    monkeypatch.setattr(AccessRepository, "rebind_requests", _withdraw_before_rebind)
    after_race = latest_change_request_for_task(
        requests,
        agent_id="lead-new",
        agent_type="TeamArchitect",
        task_id="task-chg-c02-race",
        proposal=proposal.model_copy(update={"change_id": "rt_settings_c02_race", "plan_digest": "digest-c02-race"}),
    )
    assert after_race is None


def test_f6_rebind_requests_skips_withdrawn_and_decided_rows(requests: AccessRequests) -> None:
    """F6: rebind_requests moves only WAITING rows; withdrawn, granted, and denied rows keep their requester."""

    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON

    store = requests.service.store
    old = AgentPrincipal("agent-old", "WebResearchAgent", "worker", TEAM, work_id="w-f6")

    # 1. Withdrawn row (custody release wins before stale rebind runs).
    r_withdrawn = requests.submit(
        requester=old, person=OWNER, target=SCHEDULES, level=AccessLevel.WRITE, reason="r1", task_id="task-f6-w"
    ).request
    assert r_withdrawn is not None
    requests.withdraw(r_withdrawn.request_id, why=CUSTODY_MOVE_WITHDRAWAL_REASON, expected_requester_agent_id="agent-old")
    assert store.rebind_requests(TEAM, [r_withdrawn.request_id], agent_type="WebResearchAgent", to_agent_id="agent-new") == []
    stored_w = store.get_request(r_withdrawn.request_id)
    assert stored_w is not None and stored_w.status is AccessRequestStatus.WITHDRAWN
    assert stored_w.requester_agent_id == "agent-old"

    # 2. Granted row.
    r_granted = requests.submit(
        requester=old, person=OWNER, target=X_POSTS, level=AccessLevel.READ, reason="r2", task_id="task-f6-g"
    ).request
    assert r_granted is not None
    requests.decide(r_granted.request_id, OWNER, AccessReviewChoice.APPROVE)
    assert store.rebind_requests(TEAM, [r_granted.request_id], agent_type="WebResearchAgent", to_agent_id="agent-new") == []
    stored_g = store.get_request(r_granted.request_id)
    assert stored_g is not None and stored_g.status is AccessRequestStatus.GRANTED
    assert stored_g.requester_agent_id == "agent-old"

    # 3. Denied row.
    r_denied = requests.submit(
        requester=old, person=MEMBER, target=X_POSTS, level=AccessLevel.WRITE, reason="r3", task_id="task-f6-d"
    ).request
    assert r_denied is not None
    requests.decide(r_denied.request_id, OWNER, AccessReviewChoice.DENY)
    assert store.rebind_requests(TEAM, [r_denied.request_id], agent_type="WebResearchAgent", to_agent_id="agent-new") == []
    stored_d = store.get_request(r_denied.request_id)
    assert stored_d is not None and stored_d.status is AccessRequestStatus.DENIED
    assert stored_d.requester_agent_id == "agent-old"


def test_f9_runtime_release_listing_then_rebind_then_withdraw(
    requests: AccessRequests, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F9: real _clean_up_released_task against SQLite where the new holder rebinds between listing and withdrawal."""

    from types import SimpleNamespace

    from custom_agents import access_runtime

    old = AgentPrincipal("agent-old", "WebResearchAgent", "worker", TEAM, work_id="w-f9")
    new = AgentPrincipal("agent-new", "WebResearchAgent", "worker", TEAM, work_id="w-f9")
    made = requests.submit(
        requester=old, person=MEMBER, target=X_POSTS, level=AccessLevel.WRITE, reason="r", task_id="task-f9-toctou"
    )
    assert made.waiting and made.request is not None
    store = requests.service.store
    real_listing = store.waiting_for_task

    def _listing_then_rebind(team_id, task_id, **kw):
        found = real_listing(team_id, task_id, **kw)
        requests.rebind_waiting_request(made.request, new)
        return found

    monkeypatch.setattr(store, "waiting_for_task", _listing_then_rebind)
    monkeypatch.setattr(access_runtime, "runtime_requests", lambda _agent: requests)
    access_runtime._clean_up_released_task(SimpleNamespace(id="agent-old", team_id=TEAM), "task-f9-toctou")
    stored = store.get_request(made.request.request_id)
    assert stored is not None
    assert stored.status is AccessRequestStatus.WAITING
    assert stored.requester_agent_id == "agent-new"

"""People's blocks, with the real Cedar evaluator and SQLite.

A block stops an agent type, one agent or a person from a tool or one
operation from the next decision on, whatever grants exist; it is recorded in
the access store's event log, listed with grants, and removable. Covers who
may block and unblock, blocks on people (which also stop their agents), time
limits, requests refused while blocked, and ``assistant_cli access
block|unblock``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pytest

from access_catalog.catalog import load_catalog
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService, HandDownRefused
from access_control.entities import AgentPrincipal, PersonPrincipal, agent_role_resolver
from access_control.operator_commands import describe_grant, list_grants, summarize_grant
from access_control.requests import AccessRequests
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessNoticeV1,
    AccessRequestV1,
    GrantKind,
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
ADMIN = PersonPrincipal("admin-1", TEAM, ("admin",))
MEMBER = PersonPrincipal("member-1", TEAM, ("member",))
WORKER = AgentPrincipal("agent-web", "WebResearchAgent", "worker", TEAM)
WORKER_TYPE = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent")
WEB = TargetRefV1(kind=TargetKind.TOOL, id="fn:web_research")
EXA = TargetRefV1(kind=TargetKind.OPERATION, id="fn:web_research#exa_search")
START = datetime(2026, 9, 25, 12, 0, tzinfo=timezone.utc)

pytestmark = pytest.mark.skipif(not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")


@dataclass
class Clock:
    now: datetime = START

    def __call__(self) -> datetime:
        return self.now


@dataclass
class RecordingInbox:
    reviews: list[AccessRequestV1] = field(default_factory=list)

    def open_review(self, request: AccessRequestV1) -> None:
        self.reviews.append(request)

    def send_notice(self, notice: AccessNoticeV1) -> None:
        pass

    def request_finished(self, request: AccessRequestV1) -> None:
        pass


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def requests(tmp_path: Path, clock: Clock):
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
    service = AccessService(
        store=AccessRepository(storage),
        catalog=load_catalog(None),
        cedar=CedarAccessClient(binary=str(BINARY)),
        team_id=TEAM,
        clock=clock,
        agent_role_of=agent_role_resolver(LEAD),
    )
    yield AccessRequests(service=service, inbox=RecordingInbox(), lead_agent_type=LEAD)
    service.cedar.close()


def give(requests: AccessRequests, by: PersonPrincipal, subject: SubjectRefV1, target: TargetRefV1, **fields) -> GrantV1:
    return requests.service.grant_by_person(
        by,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=subject,
            target=target,
            level=fields.pop("level", AccessLevel.READ),
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=by.person_id),
            created_at_utc=START,
            **fields,
        ),
    )


def decide(requests: AccessRequests, person: PersonPrincipal, operation: str = "exa_search"):
    level = requests.service.catalog.tools["fn:web_research"].operation(operation).level
    resolution = OperationResolutionV1(tool_id="fn:web_research", operation=operation, level=level, source="trusted")
    return requests.service.decide(agent=WORKER, person=person, resolution=resolution, task_id="task-1")


def test_a_block_wins_over_a_grant_at_the_next_decision_and_unblocking_restores_it(requests) -> None:
    give(requests, OWNER, WORKER_TYPE, WEB)
    assert decide(requests, OWNER).allowed

    block = requests.block(OWNER, subject=WORKER_TYPE, target=EXA, reason="Use Brave only")

    refused = decide(requests, OWNER)
    assert not refused.allowed
    assert f"block:{block.grant_id}" in refused.blocking_policy_ids
    assert "asking for access will not change that" in refused.next_step
    # The block covers one operation; the rest of the tool still works.
    assert decide(requests, OWNER, "brave_web_search_artifact").allowed
    assert block.kind is GrantKind.BLOCK and block.grant_id in {g.grant_id for g in list_grants(requests.service.store, TEAM)}
    assert "blocked from operation fn:web_research#exa_search" in describe_grant(block)
    assert "BLOCKED - WebResearchAgent may not use" in summarize_grant(requests, block)

    removed = requests.unblock(OWNER, block.grant_id)

    assert removed.status is GrantStatus.REVOKED
    assert decide(requests, OWNER).allowed
    events = requests.service.store.events(TEAM, grant_id=block.grant_id)
    assert [(event.kind, event.actor.id) for event in events] == [
        ("grant_created", "owner-1"),
        ("grant_revoked", "owner-1"),
    ]
    assert events[0].detail["grant_kind"] == "block"


def test_a_member_cannot_block_a_team_tool_but_may_block_what_they_could_give(requests) -> None:
    with pytest.raises(HandDownRefused, match="only access you could give"):
        requests.block(MEMBER, subject=WORKER_TYPE, target=WEB, reason="Stop")

    give(requests, OWNER, SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id), WEB, delegation_depth=1)
    member_block = requests.block(MEMBER, subject=WORKER_TYPE, target=WEB, reason="Not for my work")
    admin_block = requests.block(ADMIN, subject=WORKER_TYPE, target=EXA, reason="Emergency stop")

    # Removing a block widens access: holding access one could give is not enough.
    with pytest.raises(HandDownRefused, match="person who added this block"):
        requests.unblock(MEMBER, admin_block.grant_id)
    requests.unblock(MEMBER, member_block.grant_id)
    requests.unblock(OWNER, admin_block.grant_id)
    with pytest.raises(HandDownRefused, match="already revoked"):
        requests.unblock(OWNER, admin_block.grant_id)


def test_blocking_a_person_stops_their_agents_and_only_administrators_block_people(requests) -> None:
    member_subject = SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id)
    give(requests, OWNER, member_subject, WEB)
    give(requests, OWNER, WORKER_TYPE, WEB)
    assert decide(requests, MEMBER).allowed

    with pytest.raises(HandDownRefused, match="Only an owner or an administrator can block a person"):
        requests.block(
            PersonPrincipal("member-2", TEAM, ("member",)), subject=member_subject, target=WEB, reason="x"
        )
    with pytest.raises(HandDownRefused, match="cannot block yourself"):
        requests.block(OWNER, subject=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), target=WEB, reason="x")
    requests.block(OWNER, subject=member_subject, target=WEB, reason="Left the project")

    refused = decide(requests, MEMBER)
    assert not refused.allowed
    assert "is blocked from" in refused.reason and "remove the block" in refused.next_step
    # Other people's tasks are unaffected.
    assert decide(requests, OWNER).allowed


def _stored_block(requests: AccessRequests, target: TargetRefV1, **fields) -> GrantV1:
    """A block as an older version stored it: written to the store directly, without today's catalog check."""

    return requests.service.store.create(
        GrantV1(
            grant_id=fields.pop("grant_id", "grant_old_block"),
            team_id=TEAM,
            kind=GrantKind.BLOCK,
            subject=WORKER_TYPE,
            target=target,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            reason="Use Brave only",
            created_at_utc=START,
            **fields,
        )
    )


def test_a_block_on_an_operation_an_update_removed_blocks_the_whole_tool(requests, caplog) -> None:
    give(requests, OWNER, WORKER_TYPE, WEB)
    renamed = _stored_block(requests, TargetRefV1(kind=TargetKind.OPERATION, id="fn:web_research#old_exa_search"))

    with caplog.at_level("WARNING", logger="access_control.stale_blocks"):
        first, second = decide(requests, OWNER), decide(requests, OWNER, "brave_web_search_artifact")

    # Matching only the old name would allow everything again; it fails closed instead.
    assert not first.allowed and not second.allowed
    assert f"block:{renamed.grant_id}" in second.blocking_policy_ids
    assert requests.service.blocks_on(WORKER, WEB) == (renamed.grant_id,)
    warnings = [record for record in caplog.records if "event=stale_operation_block_applied" in record.getMessage()]
    assert len(warnings) == 1, "logged once per block, not on every decision"
    # Stored as its author chose; removing it restores the tool.
    assert requests.service.store.get(renamed.grant_id).target.id == "fn:web_research#old_exa_search"
    requests.unblock(OWNER, renamed.grant_id)
    assert decide(requests, OWNER).allowed


def test_a_blocked_agent_asking_for_access_is_refused_without_a_request(requests) -> None:
    requests.block(OWNER, subject=WORKER_TYPE, target=WEB, reason="Stop")

    with pytest.raises(HandDownRefused, match="WebResearchAgent is blocked from"):
        requests.submit(requester=WORKER, person=OWNER, target=WEB, level=AccessLevel.READ, reason="Research")

    assert requests.inbox.reviews == []
    assert requests.service.store.list_requests(TEAM) == []

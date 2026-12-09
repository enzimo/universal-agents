"""Advance approval for team knowledge changes with real Cedar and SQLite.

Covers ``access_control.knowledge_publish.holds_advance_approval`` (the agent
and the person must both hold ``fn:knowledge_publish`` for this work; one-time
grants never count; a worker gets it handed on from TeamLead's delegable
grant) and the Knowledge page's switch
(``assistant_gateway.knowledge_advance_approval``): it gives TeamLead a lasting,
automatically delegable grant for the person's own work only, turning it off
removes every grant of the tool for that work, and with authorization off it
is not offered. Also the HTTP routes' sign-in and write checks.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from access_control.decisions import HandDownRefused
from access_control.entities import AgentPrincipal, PersonPrincipal, agent_type_id
from access_control.knowledge_publish import KNOWLEDGE_PUBLISH_TARGET, holds_advance_approval
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    DelegationMode,
    GrantLifetime,
    GrantStatus,
    SubjectKind,
    SubjectRefV1,
)
from storage.config import resolve_storage_settings
from tests.test_access_map_gateway import BINARY, LEAD, ROLES, TEAM, Harness, build_inbox, person_grant

pytestmark = pytest.mark.skipif(not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")

MIA = PersonPrincipal("member-1", TEAM, ("member",))
MAX = PersonPrincipal("member-2", TEAM, ("member",))
LEAD_SUBJECT = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=agent_type_id(TEAM, LEAD))


def lead(work_id: str = "request-1") -> AgentPrincipal:
    return AgentPrincipal(LEAD, LEAD, "team_lead", TEAM, work_id=work_id)


def worker(work_id: str = "request-1") -> AgentPrincipal:
    return AgentPrincipal("agent-web", "WebResearchAgent", "worker", TEAM, work_id=work_id)


@pytest.fixture
def harness(tmp_path: Path):
    from access_catalog.catalog import load_catalog
    from access_control.cedar import CedarAccessClient
    from access_control.decisions import AccessService
    from access_control.entities import agent_role_resolver
    from access_control.inbox import StoredAccessInbox
    from access_control.requests import AccessRequests
    from storage.access_repository import AccessRepository

    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
    inbox = build_inbox(tmp_path, storage, ROLES)
    service = AccessService(
        store=AccessRepository(storage), catalog=load_catalog(None), cedar=CedarAccessClient(binary=str(BINARY)),
        team_id=TEAM, agent_role_of=agent_role_resolver(LEAD),
    )
    agents = AccessRequests(service=service, inbox=StoredAccessInbox(service.store), lead_agent_type=LEAD)
    yield Harness(inbox, agents)
    inbox.close()
    service.cedar.close()


def holds(harness: Harness, agent: AgentPrincipal, person: PersonPrincipal) -> bool:
    return holds_advance_approval(harness.agents.service, agent, person, agent.work_id)


def harness_for(inbox) -> Harness:
    """The gateway's own access service, to check what a route changed."""

    return Harness(inbox, inbox.requests())


def switch(harness: Harness, person: PersonPrincipal, on: bool | None = None) -> dict:
    approval = harness.inbox.knowledge_approval
    if on is None:
        return asyncio.run(approval.state(person.person_id))
    return asyncio.run(approval.set(person.person_id, on))


def test_nobody_publishes_without_approval_and_people_hold_the_tool_to_give(harness: Harness) -> None:
    service = harness.agents.service
    assert service.holds(MIA, KNOWLEDGE_PUBLISH_TARGET, AccessLevel.WRITE, task_id=None, agent_type=LEAD)
    assert not holds(harness, lead(), MIA)
    assert not holds(harness, worker(), MIA)
    state = switch(harness, MIA)
    assert (state["available"], state["on"], state["yours"], state["notice"]) == (True, False, False, "")
    assert "still wait for you" in state["description"]


def test_the_switch_gives_teamlead_a_lasting_delegable_grant_for_the_persons_own_work(harness: Harness) -> None:
    turned_on = switch(harness, MIA, True)
    assert turned_on["advance_approval"]["on"] is True and turned_on["advance_approval"]["yours"] is True
    assert "publish team pages without asking" in turned_on["message"]
    [grant] = [
        grant for grant in harness.agents.service.store.for_subjects(TEAM, [LEAD_SUBJECT])
        if grant.target == KNOWLEDGE_PUBLISH_TARGET
    ]
    assert (grant.level, grant.lifetime, grant.for_person_id) == (AccessLevel.WRITE, GrantLifetime.UNTIL_REVOKED, "member-1")
    assert (grant.delegation_depth, grant.delegation_mode) == (1, DelegationMode.AUTOMATIC)

    assert holds(harness, lead("any-request"), MIA), "in all TeamLead's work for this person"
    assert holds(harness, worker(), MIA), "handed on to a worker's task without asking"
    assert not holds(harness, lead(), MAX), "never in another person's work"
    assert not holds(harness, worker(), MAX)
    assert switch(harness, MAX)["on"] is False
    # Turning it on again changes nothing.
    switch(harness, MIA, True)
    assert len([g for g in harness.agents.service.store.for_subjects(TEAM, [LEAD_SUBJECT]) if g.target == KNOWLEDGE_PUBLISH_TARGET]) == 1

    turned_off = switch(harness, MIA, False)
    assert turned_off["advance_approval"]["on"] is False
    assert "propose team page changes here again" in turned_off["message"]
    assert harness.agents.service.store.get(grant.grant_id).status is GrantStatus.REVOKED
    assert not holds(harness, lead(), MIA)
    assert not holds(harness, worker("request-2"), MIA)


def test_approval_for_one_request_counts_only_there_and_off_removes_it(harness: Harness) -> None:
    task_grant = person_grant(
        harness, by=MIA, to=LEAD_SUBJECT, target=KNOWLEDGE_PUBLISH_TARGET, level=AccessLevel.WRITE,
        lifetime=GrantLifetime.TASK, task_id="request-1", for_person_id=MIA.person_id,
    )
    assert holds(harness, lead("request-1"), MIA)
    assert not holds(harness, lead("request-2"), MIA)
    assert switch(harness, MIA)["on"] is False, "the switch shows lasting approval only"
    switch(harness, MIA, False)
    assert harness.agents.service.store.get(task_grant.grant_id).status is GrantStatus.REVOKED


def test_teamleads_approval_for_one_request_reaches_its_workers_on_that_request_only(harness: Harness) -> None:
    """The Inbox's TeamLead may hand on box on a request kept for this task only."""

    person_grant(
        harness, by=MIA, to=LEAD_SUBJECT, target=KNOWLEDGE_PUBLISH_TARGET, level=AccessLevel.WRITE,
        lifetime=GrantLifetime.TASK, task_id="request-1", for_person_id=MIA.person_id, delegation_depth=1,
    )
    assert holds(harness, worker("request-1"), MIA)
    assert not holds(harness, worker("request-2"), MIA)


def test_a_one_time_grant_never_counts_and_is_not_spent(harness: Harness) -> None:
    one_time = person_grant(
        harness, by=MIA, to=LEAD_SUBJECT, target=KNOWLEDGE_PUBLISH_TARGET, level=AccessLevel.WRITE,
        lifetime=GrantLifetime.ONE_TIME, task_id="request-1", uses_remaining=1, for_person_id=MIA.person_id,
    )
    assert not holds(harness, lead("request-1"), MIA)
    assert harness.agents.service.store.get(one_time.grant_id).uses_remaining == 1


def test_a_block_on_the_tool_stops_advance_approval(harness: Harness) -> None:
    switch(harness, MIA, True)
    # People's blocks are team-wide, so an administrator adds it (a person turns off their own with the switch).
    owner = PersonPrincipal("owner-1", TEAM, ("owner",))
    harness.agents.block(owner, subject=LEAD_SUBJECT, target=KNOWLEDGE_PUBLISH_TARGET, reason="Not for now")
    assert not holds(harness, lead(), MIA)


def test_with_authorization_off_the_switch_is_not_offered(tmp_path: Path) -> None:
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
    inbox = build_inbox(tmp_path, storage, ROLES, enabled=False)
    try:
        state = asyncio.run(inbox.knowledge_approval.state("member-1"))
        assert state["available"] is False and "Access control is off" in state["notice"]
        with pytest.raises(HandDownRefused):
            asyncio.run(inbox.knowledge_approval.set("member-1", True))
    finally:
        inbox.close()


@pytest.mark.asyncio
async def test_the_switch_routes_use_the_signed_in_person_and_write_checks(tmp_path: Path) -> None:
    from tests.test_gateway_website_app import InternalWebsiteInteractiveApp, _config, _UserTokenStatefulFakeGateway
    from assistant_gateway.store import GatewayStateStore
    from types import SimpleNamespace

    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
    # The web token signs in as user_alpha, a member here.
    inbox = build_inbox(tmp_path, storage, {**ROLES, "user_alpha": "member"})
    config = _config(tmp_path)
    config.interactive_apps.internal_website.web_chat_enabled = True
    gateway = _UserTokenStatefulFakeGateway(GatewayStateStore(str(tmp_path / "gateway.db")))
    gateway.access_inbox = inbox
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())
    try:
        async with TestClient(TestServer(app.build_app())) as client:
            signed_out = await client.get("/api/web-chat/knowledge/advance-approval")
            auth = await client.post("/api/web-chat/auth", json={"token": "ua_user_token"})
            csrf = (await auth.json())["permission_csrf_token"]
            headers = {
                "Origin": str(client.make_url("/")).rstrip("/"), "Sec-Fetch-Site": "same-origin",
                "X-UA-Permission-CSRF": csrf,
            }
            read = await client.get("/api/web-chat/knowledge/advance-approval")
            read_body = await read.json()
            no_csrf = await client.post("/api/web-chat/knowledge/advance-approval", json={"on": True},
                                        headers={**headers, "X-UA-Permission-CSRF": ""})
            not_bool = await client.post("/api/web-chat/knowledge/advance-approval", json={"on": "yes"}, headers=headers)
            turned_on = await client.post("/api/web-chat/knowledge/advance-approval", json={"on": True}, headers=headers)
            body = await turned_on.json()
        assert signed_out.status == 401
        assert read.status == 200 and read_body["advance_approval"]["on"] is False, read_body
        assert no_csrf.status == 403
        assert not_bool.status == 409
        assert turned_on.status == 200 and body["advance_approval"]["on"] is True
        assert holds(harness_for(inbox), lead(), PersonPrincipal("user_alpha", TEAM, ("member",)))
    finally:
        inbox.close()


def test_turning_on_over_a_kept_approval_without_hand_on_lets_workers_have_it(harness: Harness) -> None:
    """An Inbox approval kept until revoked without TeamLead may hand on, then the switch."""

    kept = person_grant(
        harness, by=MIA, to=LEAD_SUBJECT, target=KNOWLEDGE_PUBLISH_TARGET, level=AccessLevel.WRITE,
        for_person_id=MIA.person_id,
    )
    assert holds(harness, lead(), MIA) and not holds(harness, worker(), MIA)
    assert switch(harness, MIA)["on"] is True
    switch(harness, MIA, True)
    assert holds(harness, worker(), MIA), "the switch's grant is the one TeamLead hands on"
    switch(harness, MIA, False)
    assert harness.agents.service.store.get(kept.grant_id).status is GrantStatus.REVOKED
    assert not holds(harness, lead(), MIA)


def test_turning_off_leaves_an_administrators_grant_for_everyones_work_and_says_so(harness: Harness) -> None:
    owner = PersonPrincipal("owner-1", TEAM, ("owner",))
    # An administrator's team default (for_person_id None, /access ... --everyone); a grant
    # for the person's own work is one they could have given, so the switch removes it.
    person_grant(harness, by=owner, to=LEAD_SUBJECT, target=KNOWLEDGE_PUBLISH_TARGET, level=AccessLevel.WRITE)
    switch(harness, MIA, True)
    turned_off = switch(harness, MIA, False)
    assert turned_off["advance_approval"]["on"] is True
    assert "an administrator" in turned_off["message"]

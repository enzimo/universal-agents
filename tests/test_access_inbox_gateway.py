"""The gateway's access Inbox with real Cedar and SQLite.

Covers: a waiting request announced once in the task's conversation; a staged
change announced with its one-line summary and the chat card's data (the
request id, choices, and the stored decision read back by id); who sees
and who decides it; a decision that wakes the requesting agent, including
when the transport is down at the time; silent notices with read marks and a
one-click revoke; and refusals shown as plain text.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from access_catalog.catalog import load_catalog
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService, HandDownRefused
from access_control.entities import AgentPrincipal, PersonPrincipal, agent_role_resolver, schedule_subject
from access_control.inbox import StoredAccessInbox
from access_control.requests import AccessRequests
from access_control.starter_profiles import apply_starter_profile
from assistant_gateway.access_inbox import GatewayAccessInbox, GatewayAccessInboxSettings
from assistant_gateway.access_setup import MembershipRoles
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessNoticeKind,
    AccessNoticeV1,
    AccessRequestResolvedV1,
    AccessRequestStatus,
    ChangeProposalV1,
    GrantLifetime,
    GrantStatus,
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
# work_id: the request its task works on (task-only access is bound to it).
WORKER = AgentPrincipal("agent-web", "WebResearchAgent", "worker", TEAM, work_id="task-1")
LEAD_AGENT = AgentPrincipal("agent-lead", LEAD, "team_lead", TEAM, work_id="task-1")
MODEL_SWITCH = "Switch TeamArchitect to deepseek/deepseek-v4.1-flash via openrouter (files off). Takes effect now."
SCHEDULES = TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules")
# A tool members do not hold (in no standard set).
X_POSTS = TargetRefV1(kind=TargetKind.TOOL, id="cli:x")

pytestmark = pytest.mark.skipif(not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")


class Identity:
    """Active users and their team roles, as the gateway identity store keeps them."""

    def __init__(self, roles: dict[str, str]) -> None:
        self.roles = roles

    def get_gateway_user(self, person_id: str) -> Any:
        return SimpleNamespace(status="active") if person_id in self.roles else None

    def list_team_memberships(self, person_id: str, status: str = "active") -> list[Any]:
        role = self.roles.get(person_id)
        return [SimpleNamespace(team_id=TEAM, role=role)] if role else []


@dataclass
class Manager:
    connected: bool = True
    published: list[tuple[str, Any]] = field(default_factory=list)

    async def publish_durable(self, envelope: Any, *, routing_key: str) -> None:
        self.published.append((routing_key, envelope))


def session(owner: str, conversation_id: str, key: str) -> Any:
    return SimpleNamespace(
        session_key=key,
        owner_canonical_user_id=owner,
        status="active",
        channel_name="web",
        user_id=owner,
        chat_id=None,
        thread_id=None,
        conversation_id=conversation_id,
    )


@dataclass
class Harness:
    inbox: GatewayAccessInbox
    agents: AccessRequests
    manager: Manager
    emitted: list[Any]


@pytest.fixture
def harness(tmp_path: Path):
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
    identity = Identity({"owner-1": "owner", "member-1": "member"})
    sessions = {"conv-1": session("owner-1", "conv-1", "s-owner"), "conv-2": session("member-1", "conv-2", "s-member")}
    manager = Manager()
    emitted: list[Any] = []

    async def emit(event: Any) -> None:
        emitted.append(event)

    inbox = GatewayAccessInbox(
        settings=GatewayAccessInboxSettings(
            team_id=TEAM,
            instance_name="test",
            response_route="gateway-route",
            lead_agent_type=LEAD,
            inbox_url="https://ua.example/webchat",
            instance_root=None,
            storage_settings=storage,
            cedar_binary=str(BINARY),
            authorization_enabled=True,
        ),
        memberships=MembershipRoles(identity),
        manager_client=manager,
        session_repository=SimpleNamespace(get_session_by_conversation_id=sessions.get),
        proactive_session=lambda: session("owner-1", "conv-default", "s-default"),
        emit_delivery_event=emit,
    )
    # The agents' side: its own service on the same store, as in an agent process.
    service = AccessService(
        store=AccessRepository(storage),
        catalog=load_catalog(None),
        cedar=CedarAccessClient(binary=str(BINARY)),
        team_id=TEAM,
        agent_role_of=agent_role_resolver(LEAD),
    )
    agents = AccessRequests(service=service, inbox=StoredAccessInbox(service.store), lead_agent_type=LEAD)
    yield Harness(inbox, agents, manager, emitted)
    inbox.close()
    service.cedar.close()


def ask(
    harness: Harness,
    person: PersonPrincipal = OWNER,
    conversation_id: str = "conv-1",
    task_id: str = "task-1",
):
    return harness.agents.submit(
        requester=WORKER,
        person=person,
        target=SCHEDULES,
        level=AccessLevel.WRITE,
        reason="Track the weekly report",
        task_id=task_id,
        conversation_id=conversation_id,
    ).request


def test_a_waiting_request_is_announced_once_where_its_person_can_decide(harness: Harness) -> None:
    request = ask(harness)

    asyncio.run(harness.inbox.run_once())
    asyncio.run(harness.inbox.run_once())

    [event] = harness.emitted
    assert event.session_key == "s-owner" and event.message_type == "access_review"
    assert event.review_url == f"https://ua.example/webchat?view=inbox#access_request={request.request_id}"
    assert "WebResearchAgent asks for read-and-change access to" in event.text
    assert "Track the weekly report" in event.text
    # Chat buttons show no hover or card, so the message says what each one does.
    assert "What each button does:" in event.text
    assert "- Allow for this task: WebResearchAgent can use Schedules (read-and-change) for this task only" in event.text
    assert "- Allow and keep: TeamArchitect keeps read-and-change access to Schedules for your later tasks" in event.text
    # The web card gets the same words, one variant per state of its boxes.
    [view] = asyncio.run(harness.inbox.inbox("owner-1"))["reviews"]
    assert view["choice_effects_default"] == "kept" and "TeamArchitect keeps it for you" in view["keep_help"]
    assert set(view["choice_effects"]["approve"]) == {"task", "kept"}
    assert view["choice_effects"]["deny"] == {"any": "Nothing is given, and WebResearchAgent is told you said no."}


def test_a_members_request_goes_to_the_member_when_they_hold_the_access(harness: Harness) -> None:
    """Decision D13: what an agent may do for a person who holds the access is theirs to decide."""

    member = PersonPrincipal("member-1", TEAM, ("member",))
    request = ask(harness, person=member, conversation_id="conv-2")
    assert not request.person_lacks_access

    asyncio.run(harness.inbox.run_once())
    assert [event.session_key for event in harness.emitted] == ["s-member"], "announced where the member can decide"

    [member_view] = asyncio.run(harness.inbox.inbox("member-1"))["reviews"]
    assert member_view["can_decide"] and not member_view["person_lacks_access"]
    assert [c["choice"] for c in member_view["choices"]] == ["approve", "approve_read", "deny"]
    assert asyncio.run(harness.inbox.inbox("owner-1"))["reviews"] == [], "an administrator does not decide it"
    assert asyncio.run(harness.inbox.inbox("stranger"))["reviews"] == []

    with pytest.raises(HandDownRefused, match="Only the person this work is for"):
        asyncio.run(harness.inbox.decide("owner-1", request.request_id, "approve"))
    decided = asyncio.run(harness.inbox.decide("member-1", request.request_id, "approve"))
    assert decided["status"] == "granted"
    # Kept by the team lead for the member's work; the worker has it for its task.
    lead_grant_id, _task_grant_id = harness.inbox.requests().service.store.get_request(request.request_id).grant_ids
    lead_grant = harness.agents.service.store.get(lead_grant_id)
    assert lead_grant.for_person_id == "member-1" and lead_grant.subject.id == f"{TEAM}/{LEAD}"


def test_a_members_request_for_access_they_lack_goes_to_the_owner_and_the_member_sees_it_read_only(
    harness: Harness,
) -> None:
    member = PersonPrincipal("member-1", TEAM, ("member",))
    request = harness.agents.submit(
        requester=WORKER,
        person=member,
        target=X_POSTS,
        level=AccessLevel.WRITE,
        reason="Post the weekly report",
        task_id="task-1",
        conversation_id="conv-2",
    ).request
    assert request.person_lacks_access

    asyncio.run(harness.inbox.run_once())
    assert [event.session_key for event in harness.emitted] == ["s-default"], "the member cannot decide"

    [member_view] = asyncio.run(harness.inbox.inbox("member-1"))["reviews"]
    assert member_view["can_decide"] is False and member_view["choices"] == []
    [owner_view] = asyncio.run(harness.inbox.inbox("owner-1"))["reviews"]
    assert owner_view["can_decide"] and owner_view["person_lacks_access"]
    assert [c["choice"] for c in owner_view["choices"]] == ["approve", "approve_read", "deny"]
    assert asyncio.run(harness.inbox.inbox("stranger"))["reviews"] == []

    with pytest.raises(HandDownRefused):
        asyncio.run(harness.inbox.decide("member-1", request.request_id, "approve"))


def test_a_decision_wakes_the_agent_now_or_after_the_transport_returns(harness: Harness) -> None:
    first, second = ask(harness, task_id="task-1"), ask(harness, task_id="task-2")

    decided = asyncio.run(harness.inbox.decide("owner-1", first.request_id, "approve_read", "Read is enough"))

    assert decided["status"] == "granted"
    [(route, envelope)] = harness.manager.published
    assert route == WORKER.agent_id and isinstance(envelope.msg_content, AccessRequestResolvedV1)
    assert envelope.msg_content.request_id == first.request_id

    harness.manager.connected = False
    asyncio.run(harness.inbox.decide("owner-1", second.request_id, "deny"))
    store = harness.inbox.requests().service.store
    assert [r.request_id for r in store.unsent_resolutions(TEAM)] == [second.request_id]
    harness.manager.connected = True
    asyncio.run(harness.inbox.run_once())
    assert harness.manager.published[-1][1].msg_content.request_id == second.request_id
    assert store.unsent_resolutions(TEAM) == []
    assert store.get_request(second.request_id).status is AccessRequestStatus.DENIED

    with pytest.raises(HandDownRefused, match="already"):
        asyncio.run(harness.inbox.decide("owner-1", first.request_id, "approve"))
    with pytest.raises(HandDownRefused, match="Choose approve"):
        asyncio.run(harness.inbox.decide("owner-1", "access_req_x", "maybe"))


def test_notices_are_listed_silently_marked_read_and_offer_a_revoke(harness: Harness) -> None:
    apply_starter_profile(harness.agents.service, OWNER, "trusted", lead_agent_type=LEAD)
    # Access added to one worker task is not announced.
    for_the_task = harness.agents.submit(
        requester=WORKER, person=OWNER, target=SCHEDULES, level=AccessLevel.READ, reason="Research", task_id="task-1"
    )
    assert for_the_task.request.status is AccessRequestStatus.GRANTED
    # Lasting access handed on (a scheduled job's, at setup) is.
    handed = harness.agents.give(
        LEAD_AGENT,
        recipient=schedule_subject(TEAM, "digest"),
        target=SCHEDULES,
        level=AccessLevel.READ,
        reason="The digest job needs it",
        person=OWNER,
    )
    assert handed.grant is not None and handed.grant.status is GrantStatus.ACTIVE

    asyncio.run(harness.inbox.run_once())
    assert harness.emitted == [] and harness.manager.published == [], "notices are silent; nobody waits"
    inbox = asyncio.run(harness.inbox.inbox("owner-1"))
    [notice] = inbox["notices"]
    assert inbox["unread_notices"] == 1 and notice["grant_id"] == handed.grant.grant_id
    assert asyncio.run(harness.inbox.inbox("member-1"))["notices"] == [], "the notice is the owner's"

    assert asyncio.run(harness.inbox.mark_notices_read("owner-1", (notice["notice_id"],))) == {
        "marked": 1, "unread_notices": 0,
    }
    assert asyncio.run(harness.inbox.inbox("owner-1"))["unread_notices"] == 0

    with pytest.raises(HandDownRefused):
        asyncio.run(harness.inbox.revoke_grant("member-1", handed.grant.grant_id))
    assert asyncio.run(harness.inbox.revoke_grant("owner-1", handed.grant.grant_id)) == [handed.grant.grant_id]
    assert harness.agents.service.store.get(handed.grant.grant_id).status is GrantStatus.REVOKED


def stored_notice(notice_id: str, minute: int, *, person: str | None = None, roles: tuple[str, ...] = ()) -> AccessNoticeV1:
    return AccessNoticeV1(
        notice_id=notice_id, team_id=TEAM, kind=AccessNoticeKind.WORK_STUCK, recipient_person_id=person,
        recipient_roles=roles, title=f"Notice {notice_id}", summary="Something to check.",
        created_at_utc=datetime(2026, 10, 4, 12, 0, tzinfo=timezone.utc) + timedelta(minutes=minute),
    )


def stage_model_switch(harness: Harness):
    return harness.agents.submit_change(
        requester=LEAD_AGENT,
        person=OWNER,
        proposal=ChangeProposalV1(
            kind="runtime_settings",
            change_id="settings_change_1",
            plan_digest="a" * 64,
            title="Change runtime settings: current_agent.llm.provider, current_agent.llm.model_id",
            summary=MODEL_SWITCH,
            effect=(
                "LLM provider override for this or one named agent type; applies at once when it targets the agent making the "
                "change; other running agents of the target type apply it at their next turn.: current_agent.llm.provider for TeamArchitect "
                "changes from 'litellm' to 'openrouter'.",
            ),
        ),
        reason="The person asked for a faster model",
        task_id="task-lead",
        conversation_id="conv-1",
    ).request


def test_one_request_is_read_by_id_with_its_stored_decision_for_those_who_may_see_it(harness: Harness) -> None:
    request = stage_model_switch(harness)

    waiting = asyncio.run(harness.inbox.review("owner-1", request.request_id))
    assert waiting["status"] == "waiting" and waiting["can_decide"] is True
    assert [choice["choice"] for choice in waiting["choices"]] == ["approve", "deny"]
    assert asyncio.run(harness.inbox.review("member-1", request.request_id)) is None, "not theirs to see"
    assert asyncio.run(harness.inbox.review("stranger", request.request_id)) is None
    assert asyncio.run(harness.inbox.review("owner-1", "access_req_missing")) is None

    asyncio.run(harness.inbox.decide("owner-1", request.request_id, "deny"))
    decided = asyncio.run(harness.inbox.review("owner-1", request.request_id))

    assert decided["status"] == "denied" and decided["decision"] == "deny"
    assert decided["decided_by_name"] and decided["decided_at_utc"]
    assert decided["can_decide"] is False and decided["choices"] == []
    assert decided["summary"] == waiting["summary"]


def test_a_decision_with_account_link_forms_wakes_the_agent_after_the_forms_end(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An approved proposal asks the approver to choose credentials; its task resumes once they did.

    The gateway watches the forms (tool_setup.GatewayToolSetups.after_proposal_links)
    and holds the decision message until they end; the maintenance loop does
    not send the held message meanwhile.
    """

    from assistant_gateway.application.account_links import AccountLinkForm
    from assistant_gateway.proposal_follow_ups import PendingFollowUpLink, form_key, parse_utc

    request = ask(harness)
    watched: dict[str, Any] = {}

    class Setups:
        def after_proposal_links(
            self, *, request_id: str, forms: list[Any], then: Any, on_form_ended: Any = None
        ) -> None:
            watched.update(request_id=request_id, forms=forms, then=then, on_form_ended=on_form_ended)

    form = AccountLinkForm(
        session_id="sess-portainer-1",
        form_url="https://broker.example/account-link/s1",
        status_url="https://broker.example/status/s1",
        expires_at_utc="2099-01-01T00:15:00+00:00",
        tool_display_name="Portainer",
    )

    async def open_links(person_id: str, finished: Any) -> tuple[list[PendingFollowUpLink], list[Any]]:
        entry = PendingFollowUpLink(
            key=form_key(form, "http:portainer", "team"),
            tool_id="http:portainer",
            tool_name="Portainer",
            label="Choose the credential for Portainer",
            url=form.form_url,
            expires_at_utc=parse_utc(form.expires_at_utc),
        )
        return [entry], [(form, "http:portainer", "team", "account")]

    harness.inbox.tool_setups = Setups()
    monkeypatch.setattr(harness.inbox, "_open_account_links", open_links)

    view = asyncio.run(harness.inbox.decide("owner-1", request.request_id, "approve"))
    asyncio.run(harness.inbox.run_once())

    assert view["follow_up_links"][0]["label"] == "Choose the credential for Portainer"
    assert watched["request_id"] == request.request_id and len(watched["forms"]) == 1
    resolved = [env for _route, env in harness.manager.published if isinstance(env.msg_content, AccessRequestResolvedV1)]
    assert resolved == [], "the agent is not told while the approver's form is open"

    asyncio.run(watched["then"]())

    [(route, envelope)] = [
        (route, env) for route, env in harness.manager.published if isinstance(env.msg_content, AccessRequestResolvedV1)
    ]
    assert route == WORKER.agent_id and envelope.msg_content.request_id == request.request_id


def _as_saved_before_work_ids(tmp_path: Path, request_id: str, *, status: str) -> None:
    """Rewrite a stored request the way v0.6.0 saved one for one task: the agent's task id, no request id."""

    import json
    import sqlite3

    with sqlite3.connect(tmp_path / "manager.db") as conn:
        (payload,) = conn.execute("SELECT payload_json FROM access_requests WHERE request_id=?", (request_id,)).fetchone()
        saved = json.loads(payload)
        for added_later in ("work_id", "schedule_id", "hand_on"):
            saved.pop(added_later, None)
        saved.update(lifetime="task", status=status)
        conn.execute(
            "UPDATE access_requests SET payload_json=?, status=? WHERE request_id=?",
            (json.dumps(saved), status, request_id),
        )


def test_tool_removal_proposal_renders_under_tool_removal_section_with_full_impact(tmp_path: Path) -> None:
    from access_catalog.instance_tools import write_instance_tool
    from access_control.proposals import ACCESS_PROPOSAL_KIND, proposal_summary, with_tool_removal_baselines
    from custom_messages.contracts.access_v2 import (
        AccessProposalV1,
        AccountLinkStatus,
        AccountLinkV1,
        CredentialInjectionV1,
        GrantKind,
        GrantV1,
        HttpRouteV1,
        InjectionPlacement,
        LinkOwnerKind,
        LinkPurpose,
        ProposedHttpToolV1,
        ProposedToolRemovalV1,
        SubjectKind,
        SubjectRefV1,
    )

    instance_root = tmp_path / "instance"
    write_instance_tool(
        instance_root,
        ProposedHttpToolV1(
            tool_id="http:gitea",
            display_name="Gitea",
            hosts=("gitea.example.com",),
            routes=(HttpRouteV1(name="delete", method="DELETE", path="/repos/**", level=AccessLevel.FULL),),
            uses_credential=False,
        ),
    )

    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
    identity = Identity({"owner-1": "owner", "member-1": "member"})
    sessions = {"conv-1": session("owner-1", "conv-1", "s-owner")}
    manager = Manager()
    emitted: list[Any] = []

    async def emit(event: Any) -> None:
        emitted.append(event)

    inbox = GatewayAccessInbox(
        settings=GatewayAccessInboxSettings(
            team_id=TEAM,
            instance_name="test",
            response_route="gateway-route",
            lead_agent_type=LEAD,
            inbox_url="https://ua.example/webchat",
            instance_root=instance_root,
            storage_settings=storage,
            cedar_binary=str(BINARY),
            authorization_enabled=True,
        ),
        memberships=MembershipRoles(identity),
        manager_client=manager,
        session_repository=SimpleNamespace(get_session_by_conversation_id=sessions.get),
        proactive_session=lambda: session("owner-1", "conv-default", "s-default"),
        emit_delivery_event=emit,
    )
    try:
        requests = inbox.requests()
        store = requests.service.store
        now = datetime(2026, 11, 24, 15, 0, tzinfo=timezone.utc)
        owner_ref = SubjectRefV1(kind=SubjectKind.USER, id="owner-1")
        store.create(
            GrantV1(
                grant_id="g_tool",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD}"),
                target=TargetRefV1(kind=TargetKind.TOOL, id="http:gitea"),
                level=AccessLevel.WRITE,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                status=GrantStatus.ACTIVE,
                granted_by=owner_ref,
                created_at_utc=now,
                for_person_id="owner-1",
            )
        )
        store.create(
            GrantV1(
                grant_id="b_op",
                team_id=TEAM,
                kind=GrantKind.BLOCK,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/Worker"),
                target=TargetRefV1(kind=TargetKind.OPERATION, id="http:gitea#route:delete"),
                level=AccessLevel.FULL,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                status=GrantStatus.ACTIVE,
                granted_by=owner_ref,
                created_at_utc=now,
            )
        )
        store.create_link(
            AccountLinkV1(
                link_id="l_gate",
                team_id=TEAM,
                tool_id="http:gitea",
                owner_kind=LinkOwnerKind.TEAM,
                owner_id=TEAM,
                purpose=LinkPurpose.GATE,
                credential_key="cred_gate",
                injections=(CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-Gate", field="secret"),),
                status=AccountLinkStatus.ACTIVE,
                created_by=owner_ref,
                created_at_utc=now,
            )
        )

        proposal = with_tool_removal_baselines(
            AccessProposalV1(
                title="Remove Gitea",
                reason="Gitea instance retired.",
                tool_removals=(ProposedToolRemovalV1(tool_id="http:gitea"),),
            ),
            instance_root=instance_root,
            catalog=requests.service.catalog,
        )
        compiled = inbox.proposals.compiler(requests).compile(proposal, person=OWNER, task_id="task-1")
        store.save_plan(TEAM, "chg_rm_1", ACCESS_PROPOSAL_KIND, compiled.digest, proposal.model_dump(mode="json"), at=now)
        requests.submit_change(
            requester=LEAD_AGENT,
            person=OWNER,
            proposal=ChangeProposalV1(
                kind=ACCESS_PROPOSAL_KIND,
                change_id="chg_rm_1",
                plan_digest=compiled.digest,
                title=proposal.title,
                summary=proposal_summary(compiled.rows),
                effect=tuple(row.text[:1000] for row in compiled.rows[:40]),
                items=compiled.rows,
            ),
            reason=proposal.reason,
            task_id="task-1",
            conversation_id="conv-1",
        )

        [view] = asyncio.run(inbox.inbox("owner-1"))["reviews"]
        assert view["summary"] == f"{LEAD} asks for approval: Access proposal: remove 1 tool. Takes effect when approved."
        assert [row["section"] for row in view["rows"]] == ["tool_removal"] * 4
        assert [row["item_id"] for row in view["rows"]] == [
            "remove-0",
            "remove-0-grant-0",
            "remove-0-block-0",
            "remove-0-link-0",
        ]
        assert "Gitea (http:gitea)" in view["rows"][0]["text"]
        assert "g_tool" in view["rows"][1]["text"]
        assert "b_op" in view["rows"][2]["text"] and "route:delete" in view["rows"][2]["text"]
        assert "l_gate" in view["rows"][3]["text"] and "gate credential link" in view["rows"][3]["text"]

        # F8: approving through GatewayAccessInbox.decide deletes the file, cleans up DB rows, and sends resolution.
        request_id = view["request_id"]
        decided_view = asyncio.run(inbox.decide("owner-1", request_id, "approve"))
        assert decided_view["status"] == "granted"
        assert not (instance_root / "control" / "access" / "tools" / "proposed-http-gitea.yaml").exists()
        assert list((instance_root / "control" / "access" / "tools").glob(".removed-*.tmp")) == []
        assert store.get("g_tool").status is GrantStatus.REVOKED  # type: ignore[union-attr]
        assert store.get("b_op").status is GrantStatus.REVOKED  # type: ignore[union-attr]
        assert store.get_link("l_gate").status is AccountLinkStatus.REVOKED  # type: ignore[union-attr]
        assert any(
            getattr(envelope.msg_content, "request_id", None) == request_id for _key, envelope in manager.published
        )
    finally:
        inbox.close()


def test_tool_removal_inbox_redacts_other_peoples_records_for_non_admin_viewers(tmp_path: Path) -> None:
    """F3: non-admin member sees overview + own/team rows only; other people's grants, blocks, and links are omitted."""

    from access_catalog.instance_tools import write_instance_tool
    from access_control.proposals import ACCESS_PROPOSAL_KIND, proposal_summary, with_tool_removal_baselines
    from custom_messages.contracts.access_v2 import (
        AccessProposalV1,
        AccountLinkStatus,
        AccountLinkV1,
        GrantKind,
        GrantV1,
        LinkOwnerKind,
        LinkPurpose,
        ProposedHttpToolV1,
        ProposedToolRemovalV1,
        SubjectKind,
        SubjectRefV1,
    )

    instance_root = tmp_path / "instance"
    write_instance_tool(
        instance_root,
        ProposedHttpToolV1(
            tool_id="http:gitea",
            display_name="Gitea",
            hosts=("gitea.example.com",),
            uses_credential=True,
        ),
    )

    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
    identity = Identity({"owner-1": "owner", "member-1": "member", "member-2": "member"})
    sessions = {"conv-1": session("member-1", "conv-1", "s-member")}
    manager = Manager()

    async def emit(_event: Any) -> None:
        return None

    inbox = GatewayAccessInbox(
        settings=GatewayAccessInboxSettings(
            team_id=TEAM,
            instance_name="test",
            response_route="gateway-route",
            lead_agent_type=LEAD,
            inbox_url="https://ua.example/webchat",
            instance_root=instance_root,
            storage_settings=storage,
            cedar_binary=str(BINARY),
            authorization_enabled=True,
        ),
        memberships=MembershipRoles(identity),
        manager_client=manager,
        session_repository=SimpleNamespace(get_session_by_conversation_id=sessions.get),
        proactive_session=lambda: session("owner-1", "conv-default", "s-default"),
        emit_delivery_event=emit,
    )
    try:
        requests = inbox.requests()
        store = requests.service.store
        now = datetime(2026, 11, 24, 15, 0, tzinfo=timezone.utc)
        owner_ref = SubjectRefV1(kind=SubjectKind.USER, id="owner-1")
        # Grants: member-1's own, team-wide (for_person_id=None), member-2's private agent grant, member-2's user grant.
        for grant in (
            GrantV1(
                grant_id="g_member1",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD}"),
                target=TargetRefV1(kind=TargetKind.TOOL, id="http:gitea"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                status=GrantStatus.ACTIVE,
                granted_by=owner_ref,
                created_at_utc=now,
                for_person_id="member-1",
            ),
            GrantV1(
                grant_id="g_teamwide",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD}"),
                target=TargetRefV1(kind=TargetKind.TOOL, id="http:gitea"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                status=GrantStatus.ACTIVE,
                granted_by=owner_ref,
                created_at_utc=now,
                for_person_id=None,
            ),
            GrantV1(
                grant_id="g_member2_secret",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD}"),
                target=TargetRefV1(kind=TargetKind.TOOL, id="http:gitea"),
                level=AccessLevel.FULL,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                status=GrantStatus.ACTIVE,
                granted_by=owner_ref,
                created_at_utc=now,
                for_person_id="member-2",
            ),
            GrantV1(
                grant_id="g_user_member2",
                team_id=TEAM,
                kind=GrantKind.ACCESS,
                subject=SubjectRefV1(kind=SubjectKind.USER, id="member-2"),
                target=TargetRefV1(kind=TargetKind.TOOL, id="http:gitea"),
                level=AccessLevel.WRITE,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                status=GrantStatus.ACTIVE,
                granted_by=owner_ref,
                created_at_utc=now,
            ),
            GrantV1(
                grant_id="b_teamwide",
                team_id=TEAM,
                kind=GrantKind.BLOCK,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/Worker"),
                target=TargetRefV1(kind=TargetKind.TOOL, id="http:gitea"),
                level=AccessLevel.FULL,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                status=GrantStatus.ACTIVE,
                granted_by=owner_ref,
                created_at_utc=now,
            ),
            GrantV1(
                grant_id="b_member2_private",
                team_id=TEAM,
                kind=GrantKind.BLOCK,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/Worker"),
                target=TargetRefV1(kind=TargetKind.TOOL, id="http:gitea"),
                level=AccessLevel.FULL,
                lifetime=GrantLifetime.TASK,
                task_id="task-m2",
                status=GrantStatus.ACTIVE,
                granted_by=owner_ref,
                created_at_utc=now,
                for_person_id="member-2",
            ),
        ):
            store.create(grant)

        # Links: team account, member-1's personal link, member-2's personal link.
        for link in (
            AccountLinkV1(
                link_id="l_team",
                team_id=TEAM,
                tool_id="http:gitea",
                owner_kind=LinkOwnerKind.TEAM,
                owner_id=TEAM,
                purpose=LinkPurpose.ACCOUNT,
                credential_key="cred_team",
                status=AccountLinkStatus.ACTIVE,
                created_by=owner_ref,
                created_at_utc=now,
            ),
            AccountLinkV1(
                link_id="l_member1",
                team_id=TEAM,
                tool_id="http:gitea",
                owner_kind=LinkOwnerKind.PERSON,
                owner_id="member-1",
                purpose=LinkPurpose.ACCOUNT,
                credential_key="cred_m1",
                status=AccountLinkStatus.ACTIVE,
                created_by=SubjectRefV1(kind=SubjectKind.USER, id="member-1"),
                created_at_utc=now,
            ),
            AccountLinkV1(
                link_id="l_member2_secret",
                team_id=TEAM,
                tool_id="http:gitea",
                owner_kind=LinkOwnerKind.PERSON,
                owner_id="member-2",
                purpose=LinkPurpose.ACCOUNT,
                credential_key="cred_m2",
                status=AccountLinkStatus.ACTIVE,
                created_by=SubjectRefV1(kind=SubjectKind.USER, id="member-2"),
                created_at_utc=now,
            ),
        ):
            store.create_link(link)

        member1 = inbox.person("member-1")
        assert member1 is not None
        proposal = with_tool_removal_baselines(
            AccessProposalV1(
                title="Remove Gitea",
                reason="Retired.",
                tool_removals=(ProposedToolRemovalV1(tool_id="http:gitea"),),
            ),
            instance_root=instance_root,
            catalog=requests.service.catalog,
        )
        compiled = inbox.proposals.compiler(requests).compile(proposal, person=member1, task_id="task-m1")
        store.save_plan(TEAM, "chg_rm_priv", ACCESS_PROPOSAL_KIND, compiled.digest, proposal.model_dump(mode="json"), at=now)
        outcome = requests.submit_change(
            requester=LEAD_AGENT,
            person=member1,
            proposal=ChangeProposalV1(
                kind=ACCESS_PROPOSAL_KIND,
                change_id="chg_rm_priv",
                plan_digest=compiled.digest,
                title=proposal.title,
                summary=proposal_summary(compiled.rows),
                effect=tuple(row.text[:1000] for row in compiled.rows[:40]),
                items=compiled.rows,
            ),
            reason=proposal.reason,
            task_id="task-m1",
            conversation_id="conv-1",
        )
        assert outcome.request is not None
        request_id = outcome.request.request_id

        # Administrator sees every detail row and effect line.
        [admin_view] = asyncio.run(inbox.inbox("owner-1"))["reviews"]
        assert admin_view["can_decide"] is True
        admin_text = "\n".join(row["text"] for row in admin_view["rows"])
        admin_effect = "\n".join(admin_view["effect"])
        for secret_id in ("g_member2_secret", "g_user_member2", "b_member2_private", "l_member2_secret"):
            assert secret_id in admin_text and secret_id in admin_effect

        # Non-admin member sees overview + own/team rows only, in BOTH inbox() and review(), rows AND effect.
        [member_inbox_view] = asyncio.run(inbox.inbox("member-1"))["reviews"]
        member_direct_view = asyncio.run(inbox.review("member-1", request_id))
        assert member_direct_view is not None
        for view in (member_inbox_view, member_direct_view):
            assert view["can_decide"] is False
            rows_text = "\n".join(row["text"] for row in view["rows"])
            effect_text = "\n".join(view["effect"])
            assert "Remove web API tool Gitea (http:gitea)" in rows_text
            for visible_id in ("g_member1", "g_teamwide", "b_teamwide", "l_team", "l_member1"):
                assert visible_id in rows_text and visible_id in effect_text
            for hidden_id in ("g_member2_secret", "g_user_member2", "b_member2_private", "l_member2_secret", "member-2"):
                assert hidden_id not in rows_text
                assert hidden_id not in effect_text

        # F1: viewer=None (omitted viewer_id) fails closed — overview stays visible, all detail rows are omitted.
        stored_request = store.get_request(request_id)
        assert stored_request is not None
        anonymous_view = inbox.review_view(requests, stored_request, can_decide=False)
        assert [row["item_id"] for row in anonymous_view["rows"]] == ["remove-0"]
        assert len(anonymous_view["effect"]) == 1
        assert "Remove web API tool Gitea (http:gitea)" in anonymous_view["effect"][0]
        for detail_id in (
            "g_member1",
            "g_teamwide",
            "g_member2_secret",
            "g_user_member2",
            "b_teamwide",
            "b_member2_private",
            "l_team",
            "l_member1",
            "l_member2_secret",
        ):
            assert detail_id not in "\n".join(row["text"] for row in anonymous_view["rows"])
            assert detail_id not in "\n".join(anonymous_view["effect"])

        # F1 & F2: malformed detail rows and cross-team records fail closed for non-admin viewers.
        from custom_messages.contracts.access_v2 import ReviewItemV1

        store.create(
            GrantV1(
                grant_id="g_other_team",
                team_id="team-other",
                kind=GrantKind.ACCESS,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"team-other/{LEAD}"),
                target=TargetRefV1(kind=TargetKind.TOOL, id="http:gitea"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                status=GrantStatus.ACTIVE,
                granted_by=owner_ref,
                created_at_utc=now,
                for_person_id="member-1",
            )
        )
        store.create_link(
            AccountLinkV1(
                link_id="l_other_team",
                team_id="team-other",
                tool_id="http:gitea",
                owner_kind=LinkOwnerKind.PERSON,
                owner_id="member-1",
                purpose=LinkPurpose.ACCOUNT,
                credential_key="cred_other_team",
                status=AccountLinkStatus.ACTIVE,
                created_by=SubjectRefV1(kind=SubjectKind.USER, id="member-1"),
                created_at_utc=now,
            )
        )
        malformed_row = ReviewItemV1(
            item_id="remove-0-link-99",
            section="tool_removal",
            text="Revoke active personal account link l_unparseable without colon",
        )
        other_team_grant_row = ReviewItemV1(
            item_id="remove-0-grant-99",
            section="tool_removal",
            text="Revoke active grant g_other_team: TeamArchitect loses read access to Gitea (http:gitea).",
        )
        other_team_link_row = ReviewItemV1(
            item_id="remove-0-link-98",
            section="tool_removal",
            text="Revoke active personal account link l_other_team: for member-1 on Gitea (http:gitea).",
        )
        assert GatewayAccessInbox._tool_removal_row_visible(requests, member1, malformed_row) is False
        assert GatewayAccessInbox._tool_removal_row_visible(requests, member1, other_team_grant_row) is False
        assert GatewayAccessInbox._tool_removal_row_visible(requests, member1, other_team_link_row) is False
    finally:
        inbox.close()

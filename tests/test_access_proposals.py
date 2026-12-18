"""Access proposals end to end (Phase 6): from "no Portainer tool" to BOA restarting a stack.

TeamArchitect proposes a Portainer web API tool, access for itself (which it
may hand on) and for BackgroundOperationsAgent, and a team account link, with
the real ``propose_access_change`` tool; its task pauses. An administrator
approves once, keeping BOA's access for later tasks; trusted code applies the
whole proposal in one go. The broker's access gate (real Cedar, SQLite and
catalog reloading) then lets BOA restart a stack once the credential is
linked, and still refuses deleting (full access) and other hosts. A failure
while storing leaves no tool file and no grants.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from strands.interrupt import InterruptException

from access_catalog.catalog import CatalogSource
from access_control.caller_tokens import CALLER_MANAGER, BrokerCaller
from access_control.data_folders import DataFolderRegistry
from access_control.decisions import AccessService, HandDownRefused
from access_control.entities import agent_role_resolver
from access_control.proposals import ACCESS_PROPOSAL_KIND, ProposalApplier
from access_control.requests import AccessRequests
from custom_agents import access_request_runtime, access_runtime
from custom_messages.contracts.access_v2 import (
    AccessRequestStatus,
    AccessReviewChoice,
    AccountLinkV1,
    CredentialInjectionV1,
    GrantLifetime,
    InjectionPlacement,
    LinkOwnerKind,
    LinkPurpose,
    REASON_ACCOUNT_LINK_OUTDATED,
    REASON_GATE_LINK_MISSING,
    SubjectKind,
    SubjectRefV1,
)
from custom_tools.providers import access as access_tools
from custom_tools.providers.access_proposals import get_proposal_status, propose_access_change
from tests.task_work_support import set_agent_ref
from secure_tool_broker.access_gate import REASON_ACCOUNT_LINK_MISSING, REASON_UNLISTED_HOST, BrokerAccessGate
from storage.access_repository import AccessRepository
from tests.broker_access_support import (
    agent_context,
    broker_authority_verifier,
    forget_task_context_keys,
    use_broker_authority_verifier,
)
from tests.test_access_request_tools import BINARY, OWNER, TEAM, Context, make_agent

pytestmark = pytest.mark.skipif(not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")

PORTAINER = {
    "tool_id": "http:portainer",
    "display_name": "Portainer",
    "description": "Manages the Control Center stack.",
    "hosts": ["portainer.example.test"],
    "routes": [{"name": "stacks.restart", "method": "POST", "path": "/api/stacks/{id}/restart", "level": "write"}],
    "credential_injections": [{"placement": "header", "name": "X-API-Key", "field": "api_token"}],
}
RESTART = "https://portainer.example.test/api/stacks/1/restart"


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    forget_task_context_keys()
    use_broker_authority_verifier()
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH", str(tmp_path / "credential_catalog.db"))
    access_runtime._runtime_access.cache_clear()
    instance = tmp_path / "instance"
    (instance / "control").mkdir(parents=True)
    lead = make_agent(None, tmp_path, agent_type="TeamArchitect", lead=True)
    lead.instance_root = str(instance)
    storage = lead.task_manager.storage_settings
    catalogs = CatalogSource(instance)
    from access_control.cedar import CedarAccessClient

    service = AccessService(
        store=AccessRepository(storage),
        catalog=catalogs.current(),
        cedar=CedarAccessClient(binary=str(BINARY)),
        team_id=TEAM,
        agent_role_of=agent_role_resolver("TeamArchitect"),
    )
    people = {OWNER.person_id: OWNER}
    holder: dict = {}

    def requests() -> AccessRequests:
        service.catalog = catalogs.current()
        return AccessRequests(
            service=service,
            inbox=access_runtime.StoredAccessInbox(service.store),
            lead_agent_type="TeamArchitect",
            appliers={ACCESS_PROPOSAL_KIND: holder["applier"]},
        )

    holder["applier"] = ProposalApplier(
        requests=requests,
        instance_root=instance,
        catalogs=catalogs,
        data_folders=lambda: DataFolderRegistry(service.store, TEAM),
        protected=(instance,),
        person=people.get,
    )
    gate = BrokerAccessGate(
        catalogs=catalogs,
        verifier=broker_authority_verifier(),
        team_id=TEAM,
        access=service,
        links=service.store,
    )
    yield lead, requests, gate, instance, service
    service.cedar.close()
    access_runtime._runtime_access.cache_clear()
    set_agent_ref(None)


def boa(gate: BrokerAccessGate, method: str, url: str):
    return gate.check_broker_action(
        BrokerCaller(CALLER_MANAGER),
        "secure_requests",
        method,
        {"url": url},
        agent_context(
            OWNER.person_id,
            agent_id="agent-boa",
            named_agent_type="BackgroundOperationsAgent",
            roles=("owner",),
            task_id="task-boa",
        ),
    )


def propose(context: Context, **extra) -> dict:
    return json.loads(
        asyncio.run(
            propose_access_change(
                title="Restart the Control Center stack from Portainer",
                reason="BOA must restart the Control Center stack when its health check fails.",
                tool_context=context,
                tools=[PORTAINER],
                # Workers keep no lasting access: TeamArchitect keeps it and hands it
                # on to BackgroundOperationsAgent's tasks ("access follows the work").
                grants=[
                    {"agent_type": "TeamArchitect", "target": {"kind": "tool", "id": "http:portainer"},
                     "level": "write", "delegation_depth": 1, "reason": "BOA restarts stacks"},
                ],
                account_links=[{"tool_id": "http:portainer", "owner": "team", "purpose": "Restart the stack"}],
                **extra,
            )
        )
    )


def test_teamlead_goes_from_no_portainer_tool_to_boa_restarting_a_stack(world) -> None:
    lead, requests, gate, instance, service = world
    assert boa(gate, "post", RESTART).reason_code == REASON_UNLISTED_HOST
    set_agent_ref(lead)
    context = Context("tooluse-propose")

    with pytest.raises(InterruptException):
        propose(context)
    [paused] = context.raised
    request = service.store.get_request(paused["access_request_id"])
    rows = {row.item_id: row for row in request.change.items}
    assert request.status is AccessRequestStatus.WAITING and request.change.kind == ACCESS_PROPOSAL_KIND
    assert "new_host" in rows["tool-0"].flags and "can_hand_on" in rows["grant-0"].flags
    assert rows["grant-0"].keepable and "credential Portainer uses" in rows["account-0"].text
    assert not (instance / "control" / "access" / "tools").exists(), "nothing is applied before the review"

    # One review: the administrator keeps TeamArchitect's access for later tasks.
    decided = requests().decide(
        request.request_id, OWNER, AccessReviewChoice.APPROVE, kept_item_ids=("grant-0",)
    )
    assert decided.applied_at_utc is not None and len(decided.grant_ids) == 1
    [grant] = [service.store.get(grant_id) for grant_id in decided.grant_ids]
    assert grant.subject.id.split("/")[-1] == "TeamArchitect" and grant.lifetime is GrantLifetime.UNTIL_REVOKED
    assert grant.delegation_depth == 1 and grant.for_person_id == OWNER.person_id
    assert holder_links(world) == ["http:portainer"], "the gateway opens this form for the approver"

    # The resumed tool call reports what was applied.
    context.responses[access_tools.ACCESS_REQUEST_INTERRUPT_NAME] = access_request_runtime.decision_response(
        service.store.get_request(request.request_id)
    )
    result = propose(context)
    assert result["status"] == "applied" and set(result["grant_ids"]) == set(decided.grant_ids)
    # The gateway sends the decision after the approver's form ended; it says what was linked.
    assert result["account_links"] == [{"tool_id": "http:portainer", "owner": "team", "linked": False}]
    assert "set_up_tools" in result["message"]

    # Until the credential is linked, BOA's restart is refused for that reason alone.
    assert boa(gate, "post", RESTART).reason_code == REASON_ACCOUNT_LINK_MISSING
    from secure_tool_broker.credential_catalog import CatalogCredential
    from secure_tool_broker.credential_catalog_store import (
        CredentialCatalogStore,
        resolve_catalog_db_path,
    )
    from ua_kernel.credential_scopes import CredentialOwnerScope

    CredentialCatalogStore(resolve_catalog_db_path()).put_credential(
        CredentialOwnerScope.team(TEAM),
        "team_portainer",
        CatalogCredential(display_name="Team Portainer", purpose="test link").model_dump(
            mode="json", exclude_none=True
        ),
    )
    service.store.create_link(
        AccountLinkV1(
            link_id="account_link_portainer",
            team_id=TEAM,
            tool_id="http:portainer",
            owner_kind=LinkOwnerKind.TEAM,
            owner_id=TEAM,
            credential_key="team_portainer",
            injections=(CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-API-Key", field="api_token"),),
            created_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=service.clock(),
        )
    )
    # BOA's task gets it from TeamArchitect on its first call (no request, no turn).
    allowed = boa(gate, "post", RESTART)
    assert allowed.allowed, allowed
    status = json.loads(get_proposal_status(result["proposal_id"]))
    assert status["account_links"] == [{"tool_id": "http:portainer", "owner": "team", "linked": True}]
    assert not boa(gate, "delete", "https://portainer.example.test/api/stacks/1").allowed, "deleting needs full"
    assert boa(gate, "post", "https://other.example.test/api").reason_code == REASON_UNLISTED_HOST


def holder_links(world) -> list[str]:
    _lead, requests, _gate, _instance, _service = world
    applier = requests().appliers[ACCESS_PROPOSAL_KIND]
    return [item.tool_id for items in applier.account_links.values() for item in items]


def test_a_failure_while_storing_leaves_no_tool_and_no_grants(world, monkeypatch: pytest.MonkeyPatch) -> None:
    lead, requests, gate, instance, service = world
    set_agent_ref(lead)
    context = Context("tooluse-propose-2")
    with pytest.raises(InterruptException):
        propose(context)
    [paused] = context.raised

    def broken(*_args, **_kwargs):
        raise ValueError("disk full")

    monkeypatch.setattr(service.store, "apply_together", broken)
    with pytest.raises(HandDownRefused, match="nothing changed"):
        requests().decide(paused["access_request_id"], OWNER, AccessReviewChoice.APPROVE)

    tools_dir = instance / "control" / "access" / "tools"
    assert not any(tools_dir.glob("*.yaml")) if tools_dir.exists() else True
    assert service.store.list_team(TEAM) == []
    assert service.store.get_request(paused["access_request_id"]).status is AccessRequestStatus.WAITING
    assert boa(gate, "post", RESTART).reason_code == REASON_UNLISTED_HOST


def test_proposals_are_decided_by_administrators_and_checked_before_review(world) -> None:
    lead, requests, _gate, _instance, service = world
    set_agent_ref(lead)
    member = type(OWNER)("member-1", TEAM, ("member",))
    context = Context("tooluse-propose-3")
    with pytest.raises(InterruptException):
        propose(context)
    request = service.store.get_request(context.raised[0]["access_request_id"])
    assert not requests().may_decide(member, request)

    refused = json.loads(
        asyncio.run(
            propose_access_change(
                title="Use a clashing host",
                reason="x",
                tool_context=Context("tooluse-propose-4"),
                tools=[{**PORTAINER, "tool_id": "http:github2", "hosts": ["api.github.com"]}],
            )
        )
    )
    assert refused["status"] == "refused" and "api.github.com" in refused["reason"]
    unknown = json.loads(
        asyncio.run(
            propose_access_change(
                title="Access to nothing",
                reason="x",
                tool_context=Context("tooluse-propose-5"),
                grants=[{"agent_type": "X", "target": {"kind": "tool", "id": "http:nowhere"}, "level": "read"}],
            )
        )
    )
    assert unknown["status"] == "refused" and "not in the tool catalog" in unknown["reason"]
    # Workers keep no lasting access, so a row giving one lasting access is refused before anyone reviews it.
    worker_row = json.loads(
        asyncio.run(
            propose_access_change(
                title="Let BOA keep Schedules",
                reason="x",
                tool_context=Context("tooluse-propose-6"),
                grants=[{"agent_type": "BackgroundOperationsAgent", "target": {"kind": "tool", "id": "fn:schedules"},
                         "level": "read"}],
            )
        )
    )
    assert worker_row["status"] == "refused" and "Workers keep no lasting access" in worker_row["reason"]


def _propose_tool_change(context: Context, changed_tool: dict, **extra) -> dict:
    return json.loads(
        asyncio.run(
            propose_access_change(
                title="Update Portainer hosts and add gate credential",
                reason="Portainer moved behind a Cloudflare gate and gained a mirror host.",
                tool_context=context,
                tool_changes=[changed_tool],
                **extra,
            )
        )
    )


def test_tool_change_proposal_end_to_end_replaces_file_enforces_gate_and_outdated_link(world) -> None:
    """A2 + A3 + A4 end-to-end: propose tool_changes -> review rows -> approve -> atomic replace -> gate & outdated link."""

    lead, requests, gate, instance, service = world
    set_agent_ref(lead)

    # 1. Create the initial Portainer tool via proposal and link its team account.
    c1 = Context("tooluse-initial-portainer")
    with pytest.raises(InterruptException):
        propose(c1)
    r1 = requests().decide(
        c1.raised[0]["access_request_id"], OWNER, AccessReviewChoice.APPROVE, kept_item_ids=("grant-0",)
    )
    assert r1.applied_at_utc is not None
    from secure_tool_broker.credential_catalog import CatalogCredential
    from secure_tool_broker.credential_catalog_store import (
        CredentialCatalogStore,
        resolve_catalog_db_path,
    )
    from ua_kernel.credential_scopes import CredentialOwnerScope

    catalog_store = CredentialCatalogStore(resolve_catalog_db_path())
    for key in ("team_portainer", "team_portainer_gate"):
        catalog_store.put_credential(
            CredentialOwnerScope.team(TEAM),
            key,
            CatalogCredential(display_name=key, purpose="test link").model_dump(mode="json", exclude_none=True),
        )
    service.store.create_link(
        AccountLinkV1(
            link_id="link_portainer_v1",
            team_id=TEAM,
            tool_id="http:portainer",
            owner_kind=LinkOwnerKind.TEAM,
            owner_id=TEAM,
            credential_key="team_portainer",
            injections=(CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-API-Key", field="api_token"),),
            created_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=service.clock(),
        )
    )
    assert boa(gate, "post", RESTART).allowed

    # 2. Propose a tool change adding a new host, changing account injections, and adding a gate credential.
    updated_portainer = {
        **PORTAINER,
        "hosts": ["portainer.example.test", "portainer-mirror.example.test"],
        "credential_injections": [
            {"placement": "header", "name": "Authorization", "field": "api_token", "template": "Bearer {value}"}
        ],
        "gate_injections": [
            {"placement": "header", "name": "X-CF-Gate", "field": "cf_secret"}
        ],
    }
    c2 = Context("tooluse-change-portainer")
    with pytest.raises(InterruptException):
        _propose_tool_change(
            c2,
            updated_portainer,
            account_links=[
                {
                    "tool_id": "http:portainer",
                    "owner": "team",
                    "purpose": "Pass the Cloudflare gate.",
                    "link_purpose": "gate",
                }
            ],
        )
    req2 = service.store.get_request(c2.raised[0]["access_request_id"])
    rows = {row.item_id: row for row in req2.change.items}
    assert "change-0" in rows and "change-0-host-added-0" in rows
    assert "new_host" in rows["change-0-host-added-0"].flags
    assert "change-0-account-credentials" in rows and "change-0-gate-credentials" in rows
    assert "/link http:portainer team" in rows["change-0-relink"].text
    assert "gate credential" in rows["account-0"].text

    # Only an administrator may approve tool_changes (installs=True).
    member = type(OWNER)("member-1", TEAM, ("member",))
    assert not requests().may_decide(member, req2)

    # 3. Approve: file is replaced atomically and catalog reloads.
    decided = requests().decide(req2.request_id, OWNER, AccessReviewChoice.APPROVE)
    assert decided.applied_at_utc is not None
    c2.responses[access_tools.ACCESS_REQUEST_INTERRUPT_NAME] = access_request_runtime.decision_response(
        service.store.get_request(req2.request_id)
    )
    resumed = _propose_tool_change(
        c2,
        updated_portainer,
        account_links=[
            {
                "tool_id": "http:portainer",
                "owner": "team",
                "purpose": "Pass the Cloudflare gate.",
                "link_purpose": "gate",
            }
        ],
    )
    assert resumed["status"] == "applied"
    assert resumed["account_links"] == [
        {"tool_id": "http:portainer", "owner": "team", "linked": False, "link_purpose": "gate"}
    ]
    assert "/link <tool_id> gate" in resumed["message"]

    # 4. Broker sees the new host immediately and refuses for missing gate link first, then outdated account link.
    mirror_url = "https://portainer-mirror.example.test/api/stacks/1/restart"
    assert boa(gate, "post", mirror_url).reason_code == REASON_GATE_LINK_MISSING
    service.store.create_link(
        AccountLinkV1(
            link_id="link_portainer_gate",
            team_id=TEAM,
            tool_id="http:portainer",
            owner_kind=LinkOwnerKind.TEAM,
            owner_id=TEAM,
            purpose=LinkPurpose.GATE,
            credential_key="team_portainer_gate",
            injections=(CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-CF-Gate", field="cf_secret"),),
            created_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=service.clock(),
        )
    )
    # Gate link now matches, so broker reaches the old account link and refuses it as outdated!
    assert boa(gate, "post", mirror_url).reason_code == REASON_ACCOUNT_LINK_OUTDATED


def test_tool_change_rollback_on_same_open_repository_and_conflict_after_review(
    world, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A2 + C18: failed decision restores previous file on the same open repository (no reopen), and edited files are refused."""

    lead, requests, _gate, instance, service = world
    set_agent_ref(lead)

    c1 = Context("tooluse-seed-portainer")
    with pytest.raises(InterruptException):
        propose(c1)
    requests().decide(c1.raised[0]["access_request_id"], OWNER, AccessReviewChoice.APPROVE, kept_item_ids=("grant-0",))

    tool_file = instance / "control" / "access" / "tools" / "proposed-http-portainer.yaml"
    original_bytes = tool_file.read_bytes()

    updated = {**PORTAINER, "hosts": ["portainer.example.test", "portainer-v2.example.test"]}
    c2 = Context("tooluse-change-rollback")
    with pytest.raises(InterruptException):
        _propose_tool_change(c2, updated)
    req_id = c2.raised[0]["access_request_id"]

    # Simulate apply_together failure on the SAME open AccessRepository (C18: no reopen before reconcile).
    def broken(*_args, **_kwargs):
        raise ValueError("disk full during store commit")

    with monkeypatch.context() as patch:
        patch.setattr(service.store, "apply_together", broken)
        with pytest.raises(HandDownRefused, match="nothing changed"):
            requests().decide(req_id, OWNER, AccessReviewChoice.APPROVE)

    assert tool_file.read_bytes() == original_bytes
    assert service.store.decision_recoveries(TEAM) == []
    assert service.store.get_request(req_id).status is AccessRequestStatus.WAITING
    assert "portainer-v2.example.test" not in service.catalog.http_hosts

    # Now edit the file on disk after review -> approval is refused and external edit stays intact.
    external = original_bytes + b"# operator comment\n"
    tool_file.write_bytes(external)
    with pytest.raises(HandDownRefused, match="changed after the proposal was prepared"):
        requests().decide(req_id, OWNER, AccessReviewChoice.APPROVE)
    assert tool_file.read_bytes() == external


def test_tool_change_removing_blocked_route_warns_on_card_and_reports_stale_block_immediately(world) -> None:
    """F5 (R4): applying a tool change that drops a blocked route creates the BLOCK_WIDENED admin notice at once."""

    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        AccessNoticeKind,
        GrantKind,
        GrantV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )

    lead, requests, _gate, _instance, service = world
    set_agent_ref(lead)

    portainer_with_route = {
        **PORTAINER,
        "routes": [
            {"name": "stacks.restart", "method": "POST", "path": "/api/stacks/{id}/restart", "level": "write"},
            {"name": "stacks.delete", "method": "DELETE", "path": "/api/stacks/{id}", "level": "full"},
        ],
    }
    c1 = Context("tooluse-seed-block-route")
    with pytest.raises(InterruptException):
        asyncio.run(
            propose_access_change(
                title="Add Portainer with routes",
                reason="Manage stacks",
                tool_context=c1,
                tools=[portainer_with_route],
                grants=[
                    {
                        "agent_type": "TeamArchitect",
                        "target": {"kind": "tool", "id": "http:portainer"},
                        "level": "write",
                        "delegation_depth": 1,
                    }
                ],
            )
        )
    requests().decide(c1.raised[0]["access_request_id"], OWNER, AccessReviewChoice.APPROVE, kept_item_ids=("grant-0",))

    # Administrator blocks one route for a worker type.
    block = GrantV1(
        grant_id="blk-portainer-delete",
        team_id=TEAM,
        kind=GrantKind.BLOCK,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/BackgroundOperationsAgent"),
        target=TargetRefV1(kind=TargetKind.OPERATION, id="http:portainer#route:stacks.delete"),
        level=AccessLevel.FULL,
        granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
        created_at_utc=service.clock(),
    )
    service.store.create(block)

    # TeamLead proposes removing stacks.delete.
    updated = {
        **PORTAINER,
        "routes": [
            {"name": "stacks.restart", "method": "POST", "path": "/api/stacks/{id}/restart", "level": "write"},
        ],
    }
    c2 = Context("tooluse-remove-blocked-route")
    with pytest.raises(InterruptException):
        _propose_tool_change(c2, updated)
    req_id = c2.raised[0]["access_request_id"]

    waiting = service.store.get_request(req_id)
    assert waiting is not None and waiting.change is not None
    widened_items = [item for item in waiting.change.items if "block_widened" in item.flags]
    assert len(widened_items) == 1
    assert "blk-portainer-delete" in widened_items[0].text
    assert "route:stacks.delete" in widened_items[0].text
    assert "a restriction that will block a whole tool" in waiting.change.summary

    # No stale-block notice exists before approval.
    notices_before = [
        notice
        for notice, _read in service.store.notices_for(TEAM, person_id=OWNER.person_id, roles=("owner", "admin"))
        if notice.kind is AccessNoticeKind.BLOCK_WIDENED
    ]
    assert notices_before == []

    # Approving applies the tool change and immediately creates the BLOCK_WIDENED admin notice.
    requests().decide(req_id, OWNER, AccessReviewChoice.APPROVE)
    notices_after = [
        notice
        for notice, _read in service.store.notices_for(TEAM, person_id=OWNER.person_id, roles=("owner", "admin"))
        if notice.kind is AccessNoticeKind.BLOCK_WIDENED
    ]
    assert len(notices_after) == 1
    notice = notices_after[0]
    assert notice.notice_id == "stale_block:blk-portainer-delete"
    assert "blk-portainer-delete" in notice.summary
    assert "route:stacks.delete" in notice.summary
    assert "--replace blk-portainer-delete" in notice.summary


def test_get_proposal_status_is_scoped_to_verified_person_and_system_work(world) -> None:
    """PR #256: get_proposal_status reads only the same verified person's proposals (or system work's own)."""

    from types import SimpleNamespace

    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType
    from tests.broker_access_support import signed_scheduler_token, signed_task_token
    from tests.task_work_support import bind_task

    lead, requests, _gate, _instance, service = world
    set_agent_ref(lead)

    def _switch_task(task_id: str, signed_context: object | None) -> None:
        meta = MessageMeta(conversation_id=f"conv-{task_id}")
        if signed_context is not None:
            meta.gateway_context = SimpleNamespace(task_context=signed_context)
        lead.task_manager.add_task(
            Task(task_id=task_id, task_type=MessageMetaType.REQUEST),
            MessageHeader(),
            meta,
            owner_person_id=None,
        )
        lead.test_task_id = task_id
        bind_task(task_id)

    def _submit(tool_use_id: str) -> tuple[str, str]:
        ctx = Context(tool_use_id)
        with pytest.raises(InterruptException):
            propose(ctx)
        req_id = ctx.raised[0]["access_request_id"]
        req = service.store.get_request(req_id)
        assert req is not None and req.change is not None
        return req_id, req.change.change_id

    # Person A (OWNER) submits a proposal.
    req_a_id, proposal_a_id = _submit("tooluse-scope-a")

    # Person A reads it on the same task and on a later task for Person A.
    assert json.loads(get_proposal_status(proposal_a_id))["status"] == "waiting"
    _switch_task(
        "task-person-a-later",
        signed_task_token(OWNER.person_id, team_id=TEAM, roles=OWNER.roles, root_task_id="task-person-a-later"),
    )
    assert json.loads(get_proposal_status(proposal_a_id))["status"] == "waiting"

    # Person B cannot read Person A's proposal (answers as unknown).
    _switch_task(
        "task-person-b",
        signed_task_token("usr_person_b", team_id=TEAM, roles=("member",), root_task_id="task-person-b"),
    )
    as_person_b = json.loads(get_proposal_status(proposal_a_id))
    assert as_person_b["status"] == "unknown", as_person_b

    # System work (person_id=None) cannot read Person A's proposal, and can submit + read its own.
    _switch_task(
        "task-system-1",
        signed_scheduler_token(None, team_id=TEAM, roles=(), root_task_id="task-system-1", schedule_id="sched-sys-1"),
    )
    assert json.loads(get_proposal_status(proposal_a_id))["status"] == "unknown"
    _req_sys_id, proposal_sys_id = _submit("tooluse-scope-sys")
    assert json.loads(get_proposal_status(proposal_sys_id))["status"] == "waiting"

    # Person A cannot read system work's proposal.
    _switch_task(
        "task-person-a-check-sys",
        signed_task_token(OWNER.person_id, team_id=TEAM, roles=OWNER.roles, root_task_id="task-person-a-check-sys"),
    )
    assert json.loads(get_proposal_status(proposal_sys_id))["status"] == "unknown"

    # After approval, Person A reads "applied" on a later task while Person B still gets "unknown".
    requests().decide(req_a_id, OWNER, AccessReviewChoice.APPROVE)
    _switch_task(
        "task-person-a-after-approval",
        signed_task_token(OWNER.person_id, team_id=TEAM, roles=OWNER.roles, root_task_id="task-person-a-after-approval"),
    )
    assert json.loads(get_proposal_status(proposal_a_id))["status"] == "applied"
    _switch_task(
        "task-person-b-after-approval",
        signed_task_token("usr_person_b", team_id=TEAM, roles=("member",), root_task_id="task-person-b-after-approval"),
    )
    assert json.loads(get_proposal_status(proposal_a_id))["status"] == "unknown"

    # A task without a verified signed context (missing or tampered) is refused rather than collapsing to system work.
    _switch_task("task-unsigned", None)
    assert json.loads(get_proposal_status(proposal_a_id))["status"] == "refused"
    assert json.loads(get_proposal_status(proposal_sys_id))["status"] == "refused"
    forged = signed_task_token(OWNER.person_id, team_id=TEAM, roles=OWNER.roles, root_task_id="task-forged")
    _switch_task("task-forged", forged.model_copy(update={"signature": "A" * 86}))
    assert json.loads(get_proposal_status(proposal_a_id))["status"] == "refused"
    assert json.loads(get_proposal_status(proposal_sys_id))["status"] == "refused"


def test_get_proposal_status_skips_other_owners_rows_for_shared_change_id(world) -> None:
    """PR #256: when multiple rows share a change_id, get_proposal_status skips refused rows and returns the caller's own."""

    from datetime import timedelta
    from types import SimpleNamespace

    from access_control.entities import PersonPrincipal
    from custom_agents.access_runtime import agent_principal
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType
    from tests.broker_access_support import signed_scheduler_token, signed_task_token
    from tests.task_work_support import bind_task

    lead, requests, _gate, _instance, service = world
    set_agent_ref(lead)

    def _switch_task(task_id: str, signed_context: object | None) -> None:
        meta = MessageMeta(conversation_id=f"conv-{task_id}")
        if signed_context is not None:
            meta.gateway_context = SimpleNamespace(task_context=signed_context)
        lead.task_manager.add_task(
            Task(task_id=task_id, task_type=MessageMetaType.REQUEST),
            MessageHeader(),
            meta,
            owner_person_id=None,
        )
        lead.test_task_id = task_id
        bind_task(task_id)

    person_b = PersonPrincipal("usr_person_b", TEAM, ("member",))
    original_clock = service.clock

    ctx_a = Context("tooluse-shared-person-a")
    with pytest.raises(InterruptException):
        propose(ctx_a)
    row_a = service.store.get_request(ctx_a.raised[0]["access_request_id"])
    assert row_a is not None and row_a.change is not None and row_a.person_id == OWNER.person_id
    shared_change_id = row_a.change.change_id

    later = original_clock() + timedelta(seconds=5)
    service.clock = lambda: later
    try:
        outcome_b = requests().submit_change(
            requester=agent_principal(lead),
            person=person_b,
            proposal=row_a.change,
            reason="same staged change for person B",
            task_id="task-shared-person-b",
            conversation_id="conv-task-shared-person-b",
            tool_use_id="tooluse-shared-person-b",
        )
    finally:
        service.clock = original_clock
    assert outcome_b.request is not None
    row_b = outcome_b.request
    assert row_b.person_id == person_b.person_id and row_b.change is not None
    assert row_b.change.change_id == shared_change_id

    # Person B reads its own newer row past Person A's older row.
    _switch_task(
        "task-shared-read-b",
        signed_task_token(person_b.person_id, team_id=TEAM, roles=person_b.roles, root_task_id="task-shared-read-b"),
    )
    as_b = json.loads(get_proposal_status(shared_change_id))
    assert as_b["status"] == "waiting", as_b
    assert as_b["request_id"] == row_b.request_id

    # Person A still reads its own older row.
    _switch_task(
        "task-shared-read-a",
        signed_task_token(OWNER.person_id, team_id=TEAM, roles=OWNER.roles, root_task_id="task-shared-read-a"),
    )
    as_a = json.loads(get_proposal_status(shared_change_id))
    assert as_a["status"] == "waiting", as_a
    assert as_a["request_id"] == row_a.request_id

    # A third person and system work both get "unknown".
    _switch_task(
        "task-shared-read-c",
        signed_task_token("usr_person_c", team_id=TEAM, roles=("member",), root_task_id="task-shared-read-c"),
    )
    assert json.loads(get_proposal_status(shared_change_id))["status"] == "unknown"
    _switch_task(
        "task-shared-read-sys",
        signed_scheduler_token(
            None, team_id=TEAM, roles=(), root_task_id="task-shared-read-sys", schedule_id="sched-sys-2"
        ),
    )
    assert json.loads(get_proposal_status(shared_change_id))["status"] == "unknown"


def test_proposal_crash_window_reuses_waiting_card_with_reworded_prose_and_notifies_watcher(
    world, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #258 CP3a: crash retry reuses WAITING proposal with reworded prose, notifies watcher, and splits on structured changes."""

    lead, requests, _gate, _instance, service = world
    set_agent_ref(lead)

    # 1. Submit initial proposal (raises InterruptException with WAITING card).
    ctx1 = Context("tooluse-prop-crash-1")
    with pytest.raises(InterruptException):
        propose(ctx1)
    req1_id = ctx1.raised[0]["access_request_id"]
    req1 = service.store.get_request(req1_id)
    assert req1 is not None and req1.status is AccessRequestStatus.WAITING

    # 2. Simulate crash + restart under a new agent id and reworded title/reason/tool prose.
    lead.id = "agent-TeamArchitect-restarted"
    notified: list[str] = []

    class _Watcher:
        def check(self, _req) -> None:
            return None

        def stored(self, req) -> None:
            notified.append(req.request_id)

        def clear_superseded(self, _key) -> None:
            return None

    real_runtime_requests = access_runtime.runtime_requests

    def _requests_with_watcher(ag):
        reqs = real_runtime_requests(ag)
        reqs.watcher = _Watcher()
        return reqs

    monkeypatch.setattr(access_runtime, "runtime_requests", _requests_with_watcher)
    reworded_portainer = {
        **PORTAINER,
        "display_name": "Portainer Stack Manager",
        "description": "Different description text after restart.",
    }
    ctx2 = Context("tooluse-prop-crash-2")
    with pytest.raises(InterruptException):
        asyncio.run(
            propose_access_change(
                title="Reworded title after crash",
                reason="Reworded explanation after crash.",
                tool_context=ctx2,
                tools=[reworded_portainer],
                grants=[
                    {
                        "agent_type": "TeamArchitect",
                        "target": {"kind": "tool", "id": "http:portainer"},
                        "level": "write",
                        "delegation_depth": 1,
                        "reason": "Reworded grant reason",
                    },
                ],
                account_links=[
                    {"tool_id": "http:portainer", "owner": "team", "purpose": "Reworded link purpose"}
                ],
            )
        )
    assert ctx2.raised[0]["access_request_id"] == req1_id
    assert notified == [req1_id]
    rebound = service.store.get_request(req1_id)
    assert rebound is not None and rebound.requester_agent_id == "agent-TeamArchitect-restarted"
    assert len(service.store.list_requests(TEAM)) == 1

    # 3. Changing a structured field (route name is an operation identifier for route:<name> blocks) opens a NEW card.
    renamed_route_portainer = {
        **PORTAINER,
        "routes": [{"name": "stacks.reboot", "method": "POST", "path": "/api/stacks/{id}/restart", "level": "write"}],
    }
    ctx3 = Context("tooluse-prop-crash-3")
    with pytest.raises(InterruptException):
        asyncio.run(
            propose_access_change(
                title="Restart the Control Center stack from Portainer",
                reason="BOA must restart the Control Center stack when its health check fails.",
                tool_context=ctx3,
                tools=[renamed_route_portainer],
                grants=[
                    {
                        "agent_type": "TeamArchitect",
                        "target": {"kind": "tool", "id": "http:portainer"},
                        "level": "write",
                        "delegation_depth": 1,
                        "reason": "BOA restarts stacks",
                    },
                ],
                account_links=[{"tool_id": "http:portainer", "owner": "team", "purpose": "Restart the stack"}],
            )
        )
    req3_id = ctx3.raised[0]["access_request_id"]
    assert req3_id != req1_id
    assert len(service.store.list_requests(TEAM)) == 2

    # 4. A decided (DENIED) proposal is never reused.
    requests().decide(req1_id, OWNER, AccessReviewChoice.DENY)
    ctx4 = Context("tooluse-prop-crash-4")
    with pytest.raises(InterruptException):
        propose(ctx4)
    req4_id = ctx4.raised[0]["access_request_id"]
    assert req4_id not in {req1_id, req3_id}


@pytest.mark.parametrize("choice", [AccessReviewChoice.DENY, AccessReviewChoice.APPROVE])
def test_proposal_live_resume_after_reuse_saves_no_second_plan_or_card(
    world, choice: AccessReviewChoice
) -> None:
    """C15: resuming a proposal tool call that reused an earlier WAITING card saves no second plan or card."""

    from types import SimpleNamespace
    from typing import Any

    from strands.interrupt import _InterruptState
    from strands.types.tools import ToolContext

    lead, requests, _gate, _instance, service = world
    set_agent_ref(lead)

    def _strands_ctx(tool_use_id: str, strands_agent: Any) -> ToolContext:
        return ToolContext(
            tool_use={"toolUseId": tool_use_id, "name": "propose_access_change", "input": {}},
            agent=strands_agent,
            invocation_state={},
        )

    def _call(ctx: ToolContext) -> str:
        return asyncio.run(
            propose_access_change(
                title="Add Portainer proposal",
                reason="Restart stacks when health checks fail.",
                tool_context=ctx,
                tools=[PORTAINER],
                grants=[
                    {
                        "agent_type": "TeamArchitect",
                        "target": {"kind": "tool", "id": "http:portainer"},
                        "level": "write",
                        "delegation_depth": 1,
                        "reason": "Restart stacks",
                    }
                ],
                account_links=[{"tool_id": "http:portainer", "owner": "team", "purpose": "Restart stacks"}],
            )
        )

    # 1. First tool call creates card req1 and saves 1 plan.
    agent1 = SimpleNamespace(_interrupt_state=_InterruptState())
    ctx1 = _strands_ctx("tu-prop-live-1", agent1)
    with pytest.raises(InterruptException) as exc1:
        _call(ctx1)
    req1_id = exc1.value.interrupt.reason["access_request_id"]
    assert len(service.store.list_requests(TEAM)) == 1
    orig_req = service.store.get_request(req1_id)
    assert orig_req is not None and orig_req.change is not None
    orig_change_id = orig_req.change.change_id

    # 2. Second tool call (different toolUseId after crash) reuses req1 and binds its live Strands interrupt to req1.
    agent2 = SimpleNamespace(_interrupt_state=_InterruptState())
    ctx2 = _strands_ctx("tu-prop-live-2", agent2)
    with pytest.raises(InterruptException) as exc2:
        _call(ctx2)
    assert exc2.value.interrupt.reason["access_request_id"] == req1_id
    assert len(service.store.list_requests(TEAM)) == 1

    # 3. Admin decides req1, Strands records interrupt response on agent2, and live resume re-runs ctx2.
    requests().decide(req1_id, OWNER, choice, note="Decision note")
    stored_interrupt = agent2._interrupt_state.interrupts[exc2.value.interrupt.id]
    stored_interrupt.response = {"status": "denied" if choice is AccessReviewChoice.DENY else "granted"}

    # Spy on save_plan to prove zero new plans are saved on resume.
    saved_plans: list[str] = []
    real_save_plan = service.store.save_plan

    def _spy_save_plan(*args: Any, **kwargs: Any) -> Any:
        saved_plans.append(str(args[1] if len(args) > 1 else kwargs.get("change_id", "")))
        return real_save_plan(*args, **kwargs)

    service.store.save_plan = _spy_save_plan  # type: ignore[method-assign]
    resumed = json.loads(_call(ctx2))

    assert saved_plans == [], "live resume after proposal reuse must not save a second plan"
    assert len(service.store.list_requests(TEAM)) == 1, "live resume after proposal reuse must not open a second card"
    assert service.store.get_plan(orig_change_id) is not None
    expected_status = "denied" if choice is AccessReviewChoice.DENY else "applied"
    assert resumed["status"] == expected_status


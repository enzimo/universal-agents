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

from access_catalog.catalog import CatalogSource
from access_control.caller_tokens import CALLER_MANAGER, BrokerCaller
from access_control.data_folders import DataFolderRegistry
from access_control.decisions import AccessService, HandDownRefused
from access_control.entities import agent_role_resolver
from access_control.identity import ContextVerifier
from access_control.proposals import ACCESS_PROPOSAL_KIND, ProposalApplier
from access_control.requests import AccessRequests
from custom_agents import access_runtime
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
from custom_tools.providers.access_proposals import get_proposal_status, propose_access_change
from custom_tools.runtime_context import get_agent_ref, task_work
from tests.task_work_support import set_agent_ref
from secure_tool_broker.access_gate import REASON_ACCOUNT_LINK_MISSING, REASON_UNLISTED_HOST, BrokerAccessGate
from storage.access_repository import AccessRepository
from tests.access_decision_support import uncertain_store
from tests.broker_access_support import agent_context, context_verify_keys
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
    monkeypatch.setenv("ACCESS_CONTEXT_VERIFY_KEYS", context_verify_keys())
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
        verifier=ContextVerifier.from_value(context_verify_keys()),
        team_id=TEAM,
        access=service,
        links=service.store,
    )
    yield lead, requests, gate, instance, service
    service.cedar.close()
    access_runtime._runtime_access.cache_clear()
    set_agent_ref(None)


@pytest.mark.parametrize("committed", [False, True])
def test_an_unconfirmed_proposal_is_reconciled_after_reopening_the_store(world, monkeypatch, committed):
    from datetime import timedelta

    from access_control.requests import DecisionOutcomeUnknown

    lead, requests, _gate, instance, service = world
    set_agent_ref(lead)
    context = Context("tooluse-uncertain-proposal")
    waiting = propose(context)
    assert waiting["status"] == "waiting"
    request_id = waiting["request_id"]
    with uncertain_store(monkeypatch, service.store, "apply_together", committed=committed):
        with pytest.raises(DecisionOutcomeUnknown, match="could not yet confirm"):
            requests().decide(request_id, OWNER, AccessReviewChoice.APPROVE)

    tool = instance / "control" / "access" / "tools" / "proposed-http-portainer.yaml"
    assert tool.exists()
    service.store = AccessRepository(service.store.settings)
    later = service.clock() + timedelta(minutes=11)
    assert len(service.store.decision_recoveries(TEAM, now=later)) == 1
    monkeypatch.setattr(service, "clock", lambda: later)
    requests().recover_decisions()
    assert service.store.decision_recoveries(TEAM, now=later) == []
    assert tool.exists() is committed
    stored = service.store.get_request(request_id)
    if committed:
        assert stored.status is AccessRequestStatus.GRANTED
        assert all(service.store.get(key).status.value == "active" for key in stored.grant_ids)
    else:
        assert stored.status is AccessRequestStatus.WAITING
        assert requests().decide(request_id, OWNER, AccessReviewChoice.APPROVE).status is AccessRequestStatus.GRANTED


def test_failed_proposal_cleanup_keeps_its_record_until_a_retry_succeeds(world, monkeypatch):
    from datetime import timedelta

    lead, requests, _gate, instance, service = world
    set_agent_ref(lead)
    context = Context("tooluse-proposal-cleanup-retry")
    waiting = propose(context)
    assert waiting["status"] == "waiting"
    request_id = waiting["request_id"]
    with uncertain_store(monkeypatch, service.store, "apply_together"):
        with pytest.raises(HandDownRefused):
            requests().decide(request_id, OWNER, AccessReviewChoice.APPROVE)
    later = service.clock() + timedelta(minutes=11)
    monkeypatch.setattr(service, "clock", lambda: later)

    def cannot_remove(_path):
        raise PermissionError("read-only filesystem")

    tool = instance / "control" / "access" / "tools" / "proposed-http-portainer.yaml"
    with monkeypatch.context() as failure:
        failure.setattr("access_control.proposals.remove_instance_tool", cannot_remove)
        requests().recover_decisions()
    assert tool.exists() and len(service.store.decision_recoveries(TEAM)) == 1
    requests().recover_decisions()
    assert not tool.exists() and service.store.decision_recoveries(TEAM) == []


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


def _run_proposal(coro) -> dict:
    agent = get_agent_ref()
    task_id = getattr(agent, "test_task_id", "task-TeamArchitect")
    with task_work(task_id, can_pause=True):
        return json.loads(asyncio.run(coro))


def propose(context: Context, **extra) -> dict:
    return _run_proposal(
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


def test_teamlead_goes_from_no_portainer_tool_to_boa_restarting_a_stack(world) -> None:
    lead, requests, gate, instance, service = world
    assert boa(gate, "post", RESTART).reason_code == REASON_UNLISTED_HOST
    set_agent_ref(lead)
    context = Context("tooluse-propose")

    waiting = propose(context)
    assert waiting["status"] == "waiting"
    request = service.store.get_request(waiting["request_id"])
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

    # Checking proposal status (or re-checking the proposal) reports what was applied.
    result = json.loads(get_proposal_status(waiting["proposal_id"]))
    assert result["status"] == "applied" and set(result["grant_ids"]) == set(decided.grant_ids)
    # The gateway sends the decision after the approver's form ended; it says what was linked.
    assert result["account_links"] == [{"tool_id": "http:portainer", "owner": "team", "linked": False}]
    assert "set_up_tools" in result["message"]

    # Until the credential is linked, BOA's restart is refused for that reason alone.
    assert boa(gate, "post", RESTART).reason_code == REASON_ACCOUNT_LINK_MISSING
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
    waiting = propose(context)
    assert waiting["status"] == "waiting"
    request_id = waiting["request_id"]

    def broken(*_args, **_kwargs):
        raise ValueError("disk full")

    monkeypatch.setattr(service.store, "apply_together", broken)
    with pytest.raises(HandDownRefused, match="nothing changed"):
        requests().decide(request_id, OWNER, AccessReviewChoice.APPROVE)

    tools_dir = instance / "control" / "access" / "tools"
    assert not any(tools_dir.glob("*.yaml")) if tools_dir.exists() else True
    assert service.store.list_team(TEAM) == []
    assert service.store.get_request(request_id).status is AccessRequestStatus.WAITING
    assert boa(gate, "post", RESTART).reason_code == REASON_UNLISTED_HOST


def test_proposals_are_decided_by_administrators_and_checked_before_review(world) -> None:
    lead, requests, _gate, _instance, service = world
    set_agent_ref(lead)
    member = type(OWNER)("member-1", TEAM, ("member",))
    context = Context("tooluse-propose-3")
    waiting = propose(context)
    assert waiting["status"] == "waiting"
    request = service.store.get_request(waiting["request_id"])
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
    return _run_proposal(
        propose_access_change(
            title="Update Portainer hosts and add gate credential",
            reason="Portainer moved behind a Cloudflare gate and gained a mirror host.",
            tool_context=context,
            tool_changes=[changed_tool],
            **extra,
        )
    )


def test_tool_change_proposal_end_to_end_replaces_file_enforces_gate_and_outdated_link(world) -> None:
    """A2 + A3 + A4 end-to-end: propose tool_changes -> review rows -> approve -> atomic replace -> gate & outdated link."""

    lead, requests, gate, instance, service = world
    set_agent_ref(lead)

    # 1. Create the initial Portainer tool via proposal and link its team account.
    c1 = Context("tooluse-initial-portainer")
    w1 = propose(c1)
    assert w1["status"] == "waiting"
    r1 = requests().decide(w1["request_id"], OWNER, AccessReviewChoice.APPROVE, kept_item_ids=("grant-0",))
    assert r1.applied_at_utc is not None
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
    w2 = _propose_tool_change(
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
    assert w2["status"] == "waiting"
    req2 = service.store.get_request(w2["request_id"])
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
    resumed = json.loads(get_proposal_status(w2["proposal_id"]))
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
    w1 = propose(c1)
    assert w1["status"] == "waiting"
    requests().decide(w1["request_id"], OWNER, AccessReviewChoice.APPROVE, kept_item_ids=("grant-0",))

    tool_file = instance / "control" / "access" / "tools" / "proposed-http-portainer.yaml"
    original_bytes = tool_file.read_bytes()

    updated = {**PORTAINER, "hosts": ["portainer.example.test", "portainer-v2.example.test"]}
    c2 = Context("tooluse-change-rollback")
    w2 = _propose_tool_change(c2, updated)
    assert w2["status"] == "waiting"
    req_id = w2["request_id"]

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


@pytest.mark.parametrize("committed", [False, True])
def test_unconfirmed_tool_change_is_reconciled_after_reopening_the_store(world, monkeypatch, committed: bool) -> None:
    from datetime import timedelta

    from access_control.requests import DecisionOutcomeUnknown

    lead, requests, _gate, instance, service = world
    set_agent_ref(lead)
    c1 = Context("tooluse-seed-reopen")
    w1 = propose(c1)
    assert w1["status"] == "waiting"
    requests().decide(w1["request_id"], OWNER, AccessReviewChoice.APPROVE, kept_item_ids=("grant-0",))
    tool_file = instance / "control" / "access" / "tools" / "proposed-http-portainer.yaml"
    original_bytes = tool_file.read_bytes()

    updated = {**PORTAINER, "hosts": ["portainer.example.test", "portainer-reopen.example.test"]}
    c2 = Context("tooluse-change-reopen")
    w2 = _propose_tool_change(c2, updated)
    assert w2["status"] == "waiting"
    req_id = w2["request_id"]

    with uncertain_store(monkeypatch, service.store, "apply_together", committed=committed):
        with pytest.raises(DecisionOutcomeUnknown, match="could not yet confirm"):
            requests().decide(req_id, OWNER, AccessReviewChoice.APPROVE)

    assert tool_file.read_bytes() != original_bytes
    service.store = AccessRepository(service.store.settings)
    later = service.clock() + timedelta(minutes=11)
    monkeypatch.setattr(service, "clock", lambda: later)
    requests().recover_decisions()
    assert service.store.decision_recoveries(TEAM, now=later) == []
    if committed:
        assert b"portainer-reopen.example.test" in tool_file.read_bytes()
        assert service.store.get_request(req_id).status is AccessRequestStatus.GRANTED
    else:
        assert tool_file.read_bytes() == original_bytes
        assert service.store.get_request(req_id).status is AccessRequestStatus.WAITING


def test_tool_change_with_authorization_off_applies_with_confirmed_and_rolls_back_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A7: with authorization.enabled false, tool_changes shows diffs before confirmation, applies on confirmed=true, and rolls back on failure."""

    monkeypatch.setenv("ACCESS_CONTEXT_VERIFY_KEYS", context_verify_keys())
    access_runtime._runtime_access.cache_clear()
    instance = tmp_path / "instance"
    (instance / "control").mkdir(parents=True)
    lead = make_agent(None, tmp_path, agent_type="TeamArchitect", lead=True)
    lead.instance_root = str(instance)
    lead.authorization_config = {"enabled": False}
    set_agent_ref(lead)

    try:
        # 1. Create tool with authorization off.
        created = json.loads(
            asyncio.run(
                propose_access_change(
                    title="Add Portainer",
                    reason="Manage stacks",
                    tool_context=Context("tooluse-auth-off-1"),
                    tools=[PORTAINER],
                    confirmed=True,
                )
            )
        )
        assert created["status"] == "applied"
        tool_file = instance / "control" / "access" / "tools" / "proposed-http-portainer.yaml"
        original_bytes = tool_file.read_bytes()

        # 2. Propose a tool change with confirmed=False -> agreement_needed with trusted diff rows, file untouched.
        updated = {
            **PORTAINER,
            "hosts": ["portainer.example.test", "portainer-extra.example.test"],
            "gate_injections": [{"placement": "header", "name": "X-Gate", "field": "gate"}],
        }
        preview = _propose_tool_change(Context("tooluse-auth-off-2"), updated, confirmed=False)
        assert preview["status"] == "agreement_needed"
        assert any("portainer-extra.example.test" in line for line in preview["changes"])
        assert any("Team gate credential added" in line for line in preview["changes"])
        assert tool_file.read_bytes() == original_bytes

        # 3. Built-in tool is still refused with authorization off.
        refused = _propose_tool_change(
            Context("tooluse-auth-off-builtin"),
            {**PORTAINER, "tool_id": "http:github", "hosts": ["api.github.com"]},
            confirmed=True,
        )
        assert refused["status"] == "refused" and "built-in tool" in refused["reason"]

        # 4. A failure after replacing the file (e.g. protected data folder) restores the original file!
        failed = _propose_tool_change(
            Context("tooluse-auth-off-rollback"),
            updated,
            data_folders=[{"name": "bad_folder", "path": str(instance), "writable": False}],
            confirmed=True,
        )
        assert failed["status"] == "refused"
        assert tool_file.read_bytes() == original_bytes

        # 5. confirmed=True applies the replacement directly, like a new tool (owner decision).
        applied = _propose_tool_change(Context("tooluse-auth-off-3"), updated, confirmed=True)
        assert applied["status"] == "applied"
        assert b"portainer-extra.example.test" in tool_file.read_bytes()
        assert b"X-Gate" in tool_file.read_bytes()
    finally:
        access_runtime._runtime_access.cache_clear()
        set_agent_ref(None)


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
    w1 = _run_proposal(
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
    assert w1["status"] == "waiting"
    requests().decide(w1["request_id"], OWNER, AccessReviewChoice.APPROVE, kept_item_ids=("grant-0",))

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
    w2 = _propose_tool_change(c2, updated)
    assert w2["status"] == "waiting"
    req_id = w2["request_id"]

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


def test_proposal_link_states_reports_not_linked_when_old_links_are_outdated_after_tool_change(world) -> None:
    """F2: declining/expiring follow-up forms after a tool_change must not report outdated active links as linked."""

    from custom_messages.contracts.access_v2 import (
        AccountLinkV1,
        CredentialInjectionV1,
        InjectionPlacement,
        LinkOwnerKind,
        LinkPurpose,
        SubjectKind,
        SubjectRefV1,
    )

    lead, requests, _gate, _instance, service = world
    set_agent_ref(lead)

    # 1. Seed http:portainer with an account injection and a gate injection, plus matching active links.
    initial = {
        **PORTAINER,
        "gate_injections": [{"placement": "header", "name": "X-Gate-Old", "field": "gate_secret"}],
    }
    c1 = Context("tooluse-f2-seed")
    w1 = _run_proposal(
        propose_access_change(
            title="Add gated Portainer",
            reason="Manage stacks",
            tool_context=c1,
            tools=[initial],
        )
    )
    assert w1["status"] == "waiting"
    requests().decide(w1["request_id"], OWNER, AccessReviewChoice.APPROVE)

    service.store.create_link(
        AccountLinkV1(
            link_id="link_f2_old_acct",
            team_id=TEAM,
            tool_id="http:portainer",
            owner_kind=LinkOwnerKind.TEAM,
            owner_id=TEAM,
            purpose=LinkPurpose.ACCOUNT,
            credential_key="portainer_old_acct",
            injections=(
                CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-API-Key", field="token"),
            ),
            created_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=service.clock(),
        )
    )
    service.store.create_link(
        AccountLinkV1(
            link_id="link_f2_old_gate",
            team_id=TEAM,
            tool_id="http:portainer",
            owner_kind=LinkOwnerKind.TEAM,
            owner_id=TEAM,
            purpose=LinkPurpose.GATE,
            credential_key="portainer_old_gate",
            injections=(
                CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-Gate-Old", field="gate_secret"),
            ),
            created_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=service.clock(),
        )
    )

    # 2. Propose tool_changes updating both credential_injections and gate_injections, with follow-up links.
    updated = {
        **PORTAINER,
        "credential_injections": [{"placement": "header", "name": "X-API-Key-V2", "field": "token"}],
        "gate_injections": [{"placement": "header", "name": "X-Gate-V2", "field": "gate_secret"}],
    }
    c2 = Context("tooluse-f2-update")
    w2 = _run_proposal(
        propose_access_change(
            title="Rotate Portainer headers",
            reason="Proxy moved to new headers",
            tool_context=c2,
            tool_changes=[updated],
            account_links=[
                {"tool_id": "http:portainer", "owner": "team", "purpose": "Re-link team account"},
                {
                    "tool_id": "http:portainer",
                    "owner": "team",
                    "purpose": "Re-link team gate",
                    "link_purpose": "gate",
                },
            ],
        )
    )
    assert w2["status"] == "waiting"
    requests().decide(w2["request_id"], OWNER, AccessReviewChoice.APPROVE)

    # Approver declined/expired both follow-up forms so only the old links remain ACTIVE.
    # On the resumed turn, the agent reads the proposal status with get_proposal_status.
    resumed = json.loads(get_proposal_status(w2["proposal_id"]))
    assert resumed["status"] == "applied"
    assert resumed["account_links"] == [
        {"tool_id": "http:portainer", "owner": "team", "linked": False},
        {"tool_id": "http:portainer", "owner": "team", "link_purpose": "gate", "linked": False},
    ]

    # Once matching links are created, _link_states reports linked: True.
    service.store.create_link(
        AccountLinkV1(
            link_id="link_f2_new_acct",
            team_id=TEAM,
            tool_id="http:portainer",
            owner_kind=LinkOwnerKind.TEAM,
            owner_id=TEAM,
            purpose=LinkPurpose.ACCOUNT,
            credential_key="portainer_new_acct",
            injections=(
                CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-API-Key-V2", field="token"),
            ),
            created_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=service.clock(),
        )
    )
    service.store.create_link(
        AccountLinkV1(
            link_id="link_f2_new_gate",
            team_id=TEAM,
            tool_id="http:portainer",
            owner_kind=LinkOwnerKind.TEAM,
            owner_id=TEAM,
            purpose=LinkPurpose.GATE,
            credential_key="portainer_new_gate",
            injections=(
                CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-Gate-V2", field="gate_secret"),
            ),
            created_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=service.clock(),
        )
    )
    resumed_after = json.loads(get_proposal_status(w2["proposal_id"]))
    assert resumed_after["account_links"] == [
        {"tool_id": "http:portainer", "owner": "team", "linked": True},
        {"tool_id": "http:portainer", "owner": "team", "link_purpose": "gate", "linked": True},
    ]


def test_apply_by_agreement_rolls_back_mcp_servers_batches_data_folders_and_isolates_rollback_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """F9: auth-off mid-apply failure restores MCP servers, commits no partial data folders, and isolates rollback errors."""

    from datetime import datetime, timezone

    from custom_tools.providers import access_proposals as ap_module
    from mcp_control.registry import (
        MCPConnectionDescriptorV1,
        MCPConnectionLifecycle,
        MCPConnectionRecordV1,
        MCPConnectionSource,
        MCPConnectionStore,
        MCPConnectionTransport,
        resolve_mcp_connection_paths,
    )
    from storage.access_repository import AccessRepository

    monkeypatch.setenv("ACCESS_CONTEXT_VERIFY_KEYS", context_verify_keys())
    access_runtime._runtime_access.cache_clear()
    instance = tmp_path / "instance"
    (instance / "control").mkdir(parents=True)
    good_dir_a = tmp_path / "data_a"
    good_dir_b = tmp_path / "data_b"
    good_dir_a.mkdir()
    good_dir_b.mkdir()

    lead = make_agent(None, tmp_path, agent_type="TeamArchitect", lead=True)
    lead.instance_root = str(instance)
    lead.authorization_config = {"enabled": False}
    set_agent_ref(lead)

    try:
        # Seed a pending MCP server and an existing proposal-written tool.
        mcp_store = MCPConnectionStore(resolve_mcp_connection_paths(instance))
        now = datetime(2026, 11, 1, tzinfo=timezone.utc)
        descriptor = MCPConnectionDescriptorV1(
            connection_name="docs_mcp",
            source=MCPConnectionSource.AGENT_PROPOSAL,
            source_locator="agent:TeamArchitect",
            team_id=str(lead.team_id),
            owner_canonical_user_id=OWNER.person_id,
            transport=MCPConnectionTransport.STREAMABLE_HTTP,
            endpoint="https://mcp.example.test/sse",
            tool_name_prefix="docs_mcp",
            source_config_sha256="a" * 64,
        )
        pending_record = MCPConnectionRecordV1.build(
            connection_id="mcp_conn_docs_mcp_0123456789abcdef",
            descriptor=descriptor,
            lifecycle=MCPConnectionLifecycle.PENDING,
            created_at_utc=now,
            updated_at_utc=now,
            target_agent_types=("TeamArchitect",),
        )
        mcp_store.save(pending_record)

        seed = json.loads(
            asyncio.run(
                propose_access_change(
                    title="Seed Portainer",
                    reason="Seed tool",
                    tool_context=Context("tooluse-f9-seed"),
                    tools=[PORTAINER],
                    confirmed=True,
                )
            )
        )
        assert seed["status"] == "applied"
        tool_file = instance / "control" / "access" / "tools" / "proposed-http-portainer.yaml"
        original_bytes = tool_file.read_bytes()

        # 1. Pre-validation rejects overlapping/protected data folders without registering the earlier good folder or activating MCP.
        bad_second = json.loads(
            asyncio.run(
                propose_access_change(
                    title="Bad second folder",
                    reason="Add folders and MCP",
                    tool_context=Context("tooluse-f9-prevalidate"),
                    mcp_servers=[
                        {
                            "connection_id": pending_record.connection_id,
                            "record_digest": pending_record.record_digest,
                        }
                    ],
                    data_folders=[
                        {"name": "good_a", "path": str(good_dir_a), "writable": False},
                        {"name": "bad_nested", "path": str(instance), "writable": False},
                    ],
                    confirmed=True,
                )
            )
        )
        assert bad_second["status"] == "refused"
        store = AccessRepository(lead.task_manager.storage_settings)
        assert store.data_folders(str(lead.team_id)) == []
        assert mcp_store.require(pending_record.connection_id).lifecycle is MCPConnectionLifecycle.PENDING

        # 2. Mid-apply failure at DB commit after MCP activation, new tool write, and tool replacement:
        #    even when one rollback step raises, remaining rollback steps still run and restore MCP + files!
        real_apply_together = AccessRepository.apply_together

        def failing_apply_together(self, *args, **kwargs):
            raise RuntimeError("simulated database failure")

        real_remove = ap_module.remove_instance_tool
        remove_calls = {"count": 0}

        def flaky_remove(path: Path) -> None:
            remove_calls["count"] += 1
            real_remove(path)
            raise OSError("simulated cleanup failure after unlink")

        monkeypatch.setattr(AccessRepository, "apply_together", failing_apply_together)
        monkeypatch.setattr(ap_module, "remove_instance_tool", flaky_remove)

        updated_portainer = {**PORTAINER, "hosts": ["portainer.example.test", "portainer-v2.example.test"]}
        extra_tool = {
            **PORTAINER,
            "tool_id": "http:extra_api",
            "display_name": "Extra API",
            "hosts": ["extra.example.test"],
        }
        with caplog.at_level("WARNING"):
            mid_fail = json.loads(
                asyncio.run(
                    propose_access_change(
                        title="Combined mid-apply fail",
                        reason="Update everything together",
                        tool_context=Context("tooluse-f9-midfail"),
                        tools=[extra_tool],
                        tool_changes=[updated_portainer],
                        mcp_servers=[
                            {
                                "connection_id": pending_record.connection_id,
                                "record_digest": pending_record.record_digest,
                            }
                        ],
                        data_folders=[
                            {"name": "good_a", "path": str(good_dir_a), "writable": False},
                            {"name": "good_b", "path": str(good_dir_b), "writable": False},
                        ],
                        confirmed=True,
                    )
                )
            )

        assert mid_fail["status"] == "refused"
        assert "simulated database failure" in mid_fail["reason"]
        assert remove_calls["count"] == 1
        assert "event=proposal_agreement_rollback_step_failed" in caplog.text
        assert tool_file.read_bytes() == original_bytes
        assert not (instance / "control" / "access" / "tools" / "proposed-http-extra_api.yaml").exists()
        assert mcp_store.require(pending_record.connection_id).lifecycle is MCPConnectionLifecycle.PENDING
        assert store.data_folders(str(lead.team_id)) == []

        # Restore real apply_together and verify batched registration succeeds cleanly.
        monkeypatch.setattr(AccessRepository, "apply_together", real_apply_together)
        monkeypatch.setattr(ap_module, "remove_instance_tool", real_remove)
        ok = json.loads(
            asyncio.run(
                propose_access_change(
                    title="Combined success",
                    reason="Register both folders",
                    tool_context=Context("tooluse-f9-ok"),
                    data_folders=[
                        {"name": "good_a", "path": str(good_dir_a), "writable": False},
                        {"name": "good_b", "path": str(good_dir_b), "writable": False},
                    ],
                    confirmed=True,
                )
            )
        )
        assert ok["status"] == "applied"
        assert {f.name for f in store.data_folders(str(lead.team_id))} == {"good_a", "good_b"}
    finally:
        access_runtime._runtime_access.cache_clear()
        set_agent_ref(None)


def test_f4_submit_and_wait_refuses_before_building_mcp_or_saving_proposal_on_unpausable_or_incompatible_wait(
    world,
) -> None:
    """F4: on an unpausable turn or an incompatible existing wait, both mcp_connections(action='propose')
    and propose_access_change refuse before creating any PENDING MCP connection or saving any Inbox request."""

    from assistant_gateway.config import GatewayInstanceConfig
    from custom_agents.providers.mcp_connections import MCPConnectionAdministration
    from custom_agents.tool_setup_runs import TOOL_SETUP_RUN_KIND
    from custom_tools.providers.capabilities import mcp_connections
    from custom_tools.runtime_context import task_work

    lead, _requests, _gate, instance, service = world
    config = GatewayInstanceConfig.create(
        instance_name="f4-test", instance_root=str(instance), team_id=TEAM, timezone="UTC"
    )
    config_path = instance / "instance_config.yaml"
    config.save(config_path)
    lead.instance_config_path = config_path
    set_agent_ref(lead)
    mcp_store = MCPConnectionAdministration.for_instance_config(
        GatewayInstanceConfig.load_for_process(str(lead.instance_config_path))
    ).store

    for case_name, ctx_kwargs in (
        ("unpausable", {"can_pause": False}),
        ("incompatible_wait", {"can_pause": True, "existing_wait_kind": TOOL_SETUP_RUN_KIND}),
    ):
        with task_work("task-lead-1", **ctx_kwargs):
            mcp_res = json.loads(
                asyncio.run(
                    mcp_connections(
                        action="propose",
                        connection_name=f"leaked_{case_name}",
                        endpoint=f"https://{case_name}.example.test/mcp",
                        reason="Should refuse before creating pending MCP record",
                        tool_context=Context(f"tu-mcp-{case_name}"),
                    )
                )
            )
        assert mcp_res["status"] == "refused", (case_name, mcp_res)
        assert list(mcp_store.list_records()) == [], f"PENDING MCP connection leaked in {case_name}"

        with task_work("task-lead-1", **ctx_kwargs):
            prop_res = json.loads(
                asyncio.run(
                    propose_access_change(
                        title=f"Should refuse ({case_name})",
                        reason="Should refuse before saving proposal",
                        tool_context=Context(f"tu-prop-{case_name}"),
                        tools=[PORTAINER],
                    )
                )
            )
        assert prop_res["status"] == "refused", (case_name, prop_res)
        assert service.store.list_requests(TEAM) == [], f"Proposal request leaked in {case_name}"


@pytest.mark.asyncio
async def test_a1_propose_access_change_crash_window_reuses_waiting_proposal_with_reworded_prose(
    world, caplog
) -> None:
    """A1 + C03: crash after propose_access_change submit reuses the WAITING card even with reworded title/reason."""

    import logging
    from datetime import datetime, timezone

    from custom_agents import access_request_runtime, durable_wait_runtime
    from custom_agents.task_human_interaction_blockers import get_human_interaction_blocker
    from custom_messages.contracts.access_v2 import AccessRequestResolvedV1
    from custom_messages.enums import ProgressState
    from custom_tools.runtime_context import pending_durable_wait

    lead, requests, _gate, _instance, service = world
    task_id = lead.test_task_id
    lead.task_manager.get_next_task_to_process()
    lead.task_manager.update_main_task_state(
        task_id, ProgressState.IN_PROGRESS, datetime.now(timezone.utc).isoformat()
    )
    set_agent_ref(lead)

    grants_initial = [
        {
            "agent_type": "TeamArchitect",
            "target": {"kind": "tool", "id": "http:portainer"},
            "level": "write",
            "reason": "First wording",
        }
    ]
    links_initial = [{"tool_id": "http:portainer", "owner": "team", "purpose": "First link wording"}]

    # First attempt: submits proposal and creates Inbox card, then crashes before blocker save.
    with task_work(task_id):
        first = json.loads(
            await propose_access_change(
                title="Add Portainer API",
                reason="Initial crash-before-pause reason",
                tool_context=Context("tu-prop-a1-1"),
                tools=[PORTAINER],
                grants=grants_initial,
                account_links=links_initial,
            )
        )
        assert first["status"] == "waiting", first
        assert pending_durable_wait() is not None
    first_req_id = first["request_id"]
    first_stored = service.store.get_request(first_req_id)
    assert first_stored is not None and first_stored.change is not None
    original_change_id = first_stored.change.change_id
    original_title = first_stored.change.title
    original_reason = first_stored.reason
    original_digest = first_stored.change.plan_digest
    assert get_human_interaction_blocker(lead.task_manager, task_id) is None

    # Simulate process restart with a new agent_id for the same agent_type and task.
    lead.id = "agent-TeamArchitect-restarted"

    # Retry with the same structured items but reworded title, reason, grant reason, and link purpose.
    with caplog.at_level(logging.INFO, logger="access_control.proposals"):
        with task_work(task_id):
            retried = json.loads(
                await propose_access_change(
                    title="Install Portainer web API for stack management",
                    reason="Completely reworded justification on retry after crash",
                    tool_context=Context("tu-prop-a1-2"),
                    tools=[PORTAINER],
                    grants=[
                        {
                            "agent_type": "TeamArchitect",
                            "target": {"kind": "tool", "id": "http:portainer"},
                            "level": "write",
                            "reason": "Reworded grant reason",
                        }
                    ],
                    account_links=[
                        {"tool_id": "http:portainer", "owner": "team", "purpose": "Reworded link purpose"}
                    ],
                )
            )
            wait_req = pending_durable_wait()

    assert retried["status"] == "waiting", retried
    assert retried["request_id"] == first_req_id
    assert wait_req is not None and wait_req.wait_id == first_req_id
    assert "event=proposal_request_reused" in caplog.text

    # Exactly one Inbox card exists and it preserves the original title, reason, change_id, and approved digest.
    all_reqs = service.store.list_requests(TEAM)
    assert [r.request_id for r in all_reqs] == [first_req_id]
    reused_stored = all_reqs[0]
    assert reused_stored.requester_agent_id == "agent-TeamArchitect-restarted"
    assert reused_stored.change is not None
    assert reused_stored.change.change_id == original_change_id
    assert reused_stored.change.title == original_title
    assert reused_stored.reason == original_reason
    assert reused_stored.change.plan_digest == original_digest

    # A retry where a structured item differs (grant level changed to full) MUST create a new proposal card.
    with task_work(task_id):
        changed_item = json.loads(
            await propose_access_change(
                title="Add Portainer API",
                reason="Need full access instead",
                tool_context=Context("tu-prop-a1-diff"),
                tools=[PORTAINER],
                grants=[
                    {
                        "agent_type": "TeamArchitect",
                        "target": {"kind": "tool", "id": "http:portainer"},
                        "level": "full",
                    }
                ],
                account_links=links_initial,
            )
        )
    assert changed_item["status"] == "waiting", changed_item
    assert changed_item["request_id"] != first_req_id
    assert len(service.store.list_requests(TEAM)) == 2

    # A decided (DENIED) proposal must NEVER be reused (tested before approving first_req_id installs http:portainer).
    diff_req_id = changed_item["request_id"]
    requests().decide(diff_req_id, OWNER, AccessReviewChoice.DENY, note="Too broad")
    with task_work(task_id):
        after_deny = json.loads(
            await propose_access_change(
                title="Retry after denial",
                reason="Trying again",
                tool_context=Context("tu-prop-a1-after-deny"),
                tools=[PORTAINER],
                grants=[
                    {
                        "agent_type": "TeamArchitect",
                        "target": {"kind": "tool", "id": "http:portainer"},
                        "level": "full",
                    }
                ],
                account_links=links_initial,
            )
        )
    assert after_deny["status"] == "waiting", after_deny
    assert after_deny["request_id"] not in {first_req_id, diff_req_id}

    # Pause on the reused card and decide it: approval applies cleanly and resumes the task.
    info = lead.task_manager.get_task_info(task_id)
    await durable_wait_runtime.pause_for_durable_wait(
        lead, wait_request=wait_req, task=info.task, msg_meta=info.meta
    )
    assert lead.task_manager.get_task_info(task_id).state == ProgressState.WAITING
    requests().decide(first_req_id, OWNER, AccessReviewChoice.APPROVE, note="Approved")
    await access_request_runtime.handle_access_request_resolved(
        lead,
        message=AccessRequestResolvedV1(message_id="m-prop-a1", team_id=TEAM, request_id=first_req_id),
    )
    assert lead.task_manager.get_task_info(task_id).state == ProgressState.ACCEPTED
    assert get_human_interaction_blocker(lead.task_manager, task_id) is None


def test_a1_mcp_connections_propose_crash_window_reuses_waiting_proposal(world) -> None:
    """A1 + C03: mcp_connections(action='propose') reuses the WAITING proposal even when reason is reworded."""

    from assistant_gateway.config import GatewayInstanceConfig
    from custom_agents.providers.mcp_connections import MCPConnectionAdministration
    from custom_tools.providers.capabilities import mcp_connections

    lead, _requests, _gate, instance, service = world
    config = GatewayInstanceConfig.create(
        instance_name="a1-mcp-test", instance_root=str(instance), team_id=TEAM, timezone="UTC"
    )
    config_path = instance / "instance_config.yaml"
    config.save(config_path)
    lead.instance_config_path = config_path
    set_agent_ref(lead)
    mcp_store = MCPConnectionAdministration.for_instance_config(
        GatewayInstanceConfig.load_for_process(str(lead.instance_config_path))
    ).store

    with task_work(lead.test_task_id):
        first = json.loads(
            asyncio.run(
                mcp_connections(
                    action="propose",
                    connection_name="docs_mcp",
                    endpoint="https://docs.example.test/mcp",
                    reason="Initial MCP install reason",
                    tool_context=Context("tu-mcp-a1-1"),
                )
            )
        )
    assert first["status"] == "waiting"

    lead.id = "agent-TeamArchitect-restarted"
    with task_work(lead.test_task_id):
        second = json.loads(
            asyncio.run(
                mcp_connections(
                    action="propose",
                    connection_name="docs_mcp",
                    endpoint="https://docs.example.test/mcp",
                    reason="Reworded MCP install reason after crash",
                    tool_context=Context("tu-mcp-a1-2"),
                )
            )
        )
    assert second["status"] == "waiting"
    assert second["request_id"] == first["request_id"]
    assert len(service.store.list_requests(TEAM)) == 1
    assert len(list(mcp_store.list_records())) == 1


@pytest.mark.asyncio
async def test_c09_proposal_dedupe_ignores_tool_and_cli_prose_and_tracks_structured_fields(world) -> None:
    """C09: rewording HTTP/CLI tool prose still reuses the WAITING card, while structured field changes do not."""

    from access_control.proposals import proposal_content_digest
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        AccessProposalV1,
        CredentialInjectionV1,
        HttpRouteV1,
        InjectionPlacement,
        ProposedCliToolV1,
        ProposedHttpToolV1,
    )
    from custom_messages.contracts.cli_tool_v1 import InstalledCliV1
    from custom_messages.contracts.tool_setup_spec_v1 import ExternalSetupStepV1, ToolSetupSpecV1

    lead, _requests, _gate, _instance, service = world
    task_id = lead.test_task_id
    set_agent_ref(lead)

    tool_v1 = {
        **PORTAINER,
        "display_name": "Portainer",
        "description": "Initial description for Portainer API",
        "routes": [{"name": "list_stacks", "method": "GET", "path": "/api/stacks", "level": "read"}],
        "setup": {
            "external_steps": [
                {
                    "step_id": "create_token",
                    "title": "Create a Portainer API token",
                    "instructions": "Open Account Settings and generate an access token.",
                    "url": "https://portainer.example.test/#!/account",
                    "verify": "You see the new token listed.",
                    "who": "person",
                }
            ]
        },
    }
    tool_v2_reworded = {
        **PORTAINER,
        "display_name": "Portainer Container Manager",
        "description": "Completely reworded description after crash",
        "routes": tool_v1["routes"],
        "setup": {
            "external_steps": [
                {
                    "step_id": "create_token",
                    "title": "Generate a Portainer token",
                    "instructions": "Go to your Portainer account page and create an API key.",
                    "url": "https://portainer.example.test/#!/account",
                    "verify": "The key appears in the table.",
                    "who": "person",
                }
            ]
        },
    }

    with task_work(task_id):
        first = json.loads(
            await propose_access_change(
                title="Add Portainer",
                reason="First wording",
                tool_context=Context("tu-c09-1"),
                tools=[tool_v1],
            )
        )
    assert first["status"] == "waiting", first

    # Reworded tool display_name, description, and setup step prose MUST reuse the exact same card.
    with task_work(task_id):
        reworded = json.loads(
            await propose_access_change(
                title="Install Portainer web API",
                reason="Retry wording after crash",
                tool_context=Context("tu-c09-2"),
                tools=[tool_v2_reworded],
            )
        )
    assert reworded["status"] == "waiting", reworded
    assert reworded["request_id"] == first["request_id"]
    assert len(service.store.list_requests(TEAM)) == 1

    # Changing a structured field on the tool (route level read -> write) MUST open a new card.
    tool_v3_changed_level = {
        **tool_v2_reworded,
        "routes": [{"name": "list_stacks", "method": "GET", "path": "/api/stacks", "level": "write"}],
    }
    with task_work(task_id):
        changed = json.loads(
            await propose_access_change(
                title="Install Portainer web API",
                reason="Retry with write route",
                tool_context=Context("tu-c09-3"),
                tools=[tool_v3_changed_level],
            )
        )
    assert changed["status"] == "waiting", changed
    assert changed["request_id"] != first["request_id"]
    assert len(service.store.list_requests(TEAM)) == 2

    # Direct digest check for ProposedCliToolV1: prose ignored, structured fields sensitive.
    cli_base = AccessProposalV1(
        title="Add demo CLI",
        reason="Need demo CLI",
        clis=(
            ProposedCliToolV1(
                tool_id="cli:demo",
                display_name="Demo CLI",
                description="First description",
                installed_cli=InstalledCliV1(
                    binary_path="team/tools/demo/demo",
                    sha256="a" * 64,
                    commands={"status": "read"},
                    blocked_commands={"destroy": "First block rationale"},
                ),
                credential_injections=(
                    CredentialInjectionV1(placement=InjectionPlacement.ENV, name="DEMO_TOKEN", field="token"),
                ),
                setup=ToolSetupSpecV1(
                    external_steps=(
                        ExternalSetupStepV1(
                            step_id="make_key",
                            title="Create key",
                            instructions="Open Settings and make a key.",
                            url="https://demo.example.test/keys",
                            verify="Key is shown.",
                        ),
                    )
                ),
            ),
        ),
    )
    cli_reworded = AccessProposalV1(
        title="Install demo command-line tool",
        reason="Different reason after crash",
        clis=(
            ProposedCliToolV1(
                tool_id="cli:demo",
                display_name="Demo Command Line",
                description="Reworded description",
                installed_cli=InstalledCliV1(
                    binary_path="team/tools/demo/demo",
                    sha256="a" * 64,
                    commands={"status": "read"},
                    blocked_commands={"destroy": "Reworded block rationale"},
                ),
                credential_injections=(
                    CredentialInjectionV1(placement=InjectionPlacement.ENV, name="DEMO_TOKEN", field="token"),
                ),
                setup=ToolSetupSpecV1(
                    external_steps=(
                        ExternalSetupStepV1(
                            step_id="make_key",
                            title="Generate API key",
                            instructions="Visit your profile to issue a token.",
                            url="https://demo.example.test/keys",
                            verify="Token appears in list.",
                        ),
                    )
                ),
            ),
        ),
    )
    cli_changed_blocked = cli_base.model_copy(
        update={
            "clis": (
                cli_base.clis[0].model_copy(
                    update={
                        "installed_cli": cli_base.clis[0].installed_cli.model_copy(
                            update={"blocked_commands": {"destroy": "First block rationale", "purge": "No purging"}}
                        )
                    }
                ),
            )
        }
    )
    cli_changed_setup_url = cli_base.model_copy(
        update={
            "clis": (
                cli_base.clis[0].model_copy(
                    update={
                        "setup": ToolSetupSpecV1(
                            external_steps=(
                                ExternalSetupStepV1(
                                    step_id="make_key",
                                    title="Create key",
                                    instructions="Open Settings and make a key.",
                                    url="https://other.example.test/keys",
                                    verify="Key is shown.",
                                ),
                            )
                        )
                    }
                ),
            )
        }
    )
    http_structured_change = AccessProposalV1(
        title="Add Portainer",
        reason="First wording",
        tools=(
            ProposedHttpToolV1(
                tool_id="http:portainer",
                display_name="Portainer",
                hosts=("other.example.test",),
                routes=(HttpRouteV1(name="list_stacks", method="GET", path="/api/stacks", level=AccessLevel.READ),),
                uses_credential=False,
            ),
        ),
    )
    assert proposal_content_digest(cli_base) == proposal_content_digest(cli_reworded)
    assert proposal_content_digest(cli_base) != proposal_content_digest(cli_changed_blocked)
    assert proposal_content_digest(cli_base) != proposal_content_digest(cli_changed_setup_url)
    assert proposal_content_digest(cli_base) != proposal_content_digest(http_structured_change)


@pytest.mark.asyncio
async def test_c13_proposal_dedupe_keeps_route_names_separate(world) -> None:
    """C13: route names are operation identifiers (route:<name>), so differing only in a route name stays separate."""

    from access_control.proposals import proposal_content_digest
    from custom_messages.contracts.access_v2 import AccessLevel, AccessProposalV1, HttpRouteV1, ProposedHttpToolV1

    lead, _requests, _gate, _instance, service = world
    task_id = lead.test_task_id
    set_agent_ref(lead)

    proposal_a = AccessProposalV1(
        title="Add Portainer",
        reason="Need Portainer routes",
        tools=(
            ProposedHttpToolV1(
                tool_id="http:portainer",
                display_name="Portainer",
                hosts=("portainer.example.test",),
                routes=(
                    HttpRouteV1(name="list_stacks", method="GET", path="/api/stacks", level=AccessLevel.READ),
                    HttpRouteV1(name="remove_stack", method="DELETE", path="/api/stacks/{id}", level=AccessLevel.WRITE),
                ),
                uses_credential=False,
            ),
        ),
    )
    proposal_swapped = AccessProposalV1(
        title="Add Portainer",
        reason="Need Portainer routes",
        tools=(
            ProposedHttpToolV1(
                tool_id="http:portainer",
                display_name="Portainer",
                hosts=("portainer.example.test",),
                routes=(
                    HttpRouteV1(name="remove_stack", method="GET", path="/api/stacks", level=AccessLevel.READ),
                    HttpRouteV1(name="list_stacks", method="DELETE", path="/api/stacks/{id}", level=AccessLevel.WRITE),
                ),
                uses_credential=False,
            ),
        ),
    )
    assert proposal_content_digest(proposal_a) != proposal_content_digest(proposal_swapped)

    tool_first = {
        **PORTAINER,
        "routes": [{"name": "list_stacks", "method": "GET", "path": "/api/stacks", "level": "read"}],
    }
    tool_renamed_route = {
        **PORTAINER,
        "routes": [{"name": "fetch_stacks", "method": "GET", "path": "/api/stacks", "level": "read"}],
    }
    with task_work(task_id):
        first = json.loads(
            await propose_access_change(
                title="Add Portainer",
                reason="First route name",
                tool_context=Context("tu-c13-1"),
                tools=[tool_first],
            )
        )
    assert first["status"] == "waiting", first

    with task_work(task_id):
        second = json.loads(
            await propose_access_change(
                title="Add Portainer",
                reason="Renamed route",
                tool_context=Context("tu-c13-2"),
                tools=[tool_renamed_route],
            )
        )
    assert second["status"] == "waiting", second
    assert second["request_id"] != first["request_id"]
    assert len(service.store.list_requests(TEAM)) == 2


def test_f6_tool_removal_proposal_reuse_follows_reviewed_impact_set(world) -> None:
    """F6: a retried tool-removal proposal reuses the card only while its reviewed impact set is unchanged."""

    from datetime import timezone
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        GrantLifetime,
        GrantV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )

    lead, requests, _gate, _instance, service = world
    set_agent_ref(lead)
    installed = propose(Context("tu-f6-install"))
    requests().decide(installed["request_id"], OWNER, AccessReviewChoice.APPROVE)

    def _remove(context: Context) -> dict:
        return _run_proposal(
            propose_access_change(
                title="Remove Portainer",
                reason="No longer needed",
                tool_context=context,
                tool_removals=[{"tool_id": "http:portainer"}],
            )
        )

    first = _remove(Context("tu-f6-rm-1"))
    assert first["status"] == "waiting", first
    same = _remove(Context("tu-f6-rm-2"))
    assert same["request_id"] == first["request_id"]

    # A new grant on the tool appears after the first card: retry must not reuse the stale impact card.
    service.store.create(
        GrantV1(
            grant_id="g_f6_new_grant",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="BackgroundOperationsAgent"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="http:portainer"),
            level=AccessLevel.READ,
            lifetime=GrantLifetime.UNTIL_REVOKED,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=service.clock().astimezone(timezone.utc),
        )
    )
    after_grant = _remove(Context("tu-f6-rm-3"))
    assert after_grant["status"] == "waiting", after_grant
    assert after_grant["request_id"] != first["request_id"]


def test_f3_reused_proposal_notifies_workflow_watcher(world, monkeypatch: pytest.MonkeyPatch) -> None:
    """F3: reusing a WAITING proposal calls notify_stored so a prior crash before link still links to the workflow."""

    from access_control.requests import AccessRequests

    lead, _requests, _gate, _instance, _service = world
    set_agent_ref(lead)
    first = propose(Context("tu-f3-p1"))
    assert first["status"] == "waiting", first

    seen: list[str] = []
    orig_notify = AccessRequests.notify_stored

    def _track(self, req):
        seen.append(req.request_id)
        return orig_notify(self, req)

    monkeypatch.setattr(AccessRequests, "notify_stored", _track)
    second = propose(Context("tu-f3-p2"))
    assert second["request_id"] == first["request_id"]
    assert seen == [first["request_id"]]


def test_get_proposal_status_is_scoped_to_verified_person_and_system_work(world) -> None:
    """F16b (A4): get_proposal_status reads only the same verified person's proposals (or system work's own)."""

    from types import SimpleNamespace

    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType
    from tests.broker_access_support import context_signer
    from tests.task_work_support import bind_task

    lead, _requests, _gate, _instance, _service = world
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

    # Person A (OWNER) submits a proposal.
    proposal_a = propose(Context("tooluse-scope-a"))
    assert proposal_a["status"] == "waiting", proposal_a
    proposal_a_id = proposal_a["proposal_id"]

    # Person A reads it on the same task and on a later task for Person A.
    assert json.loads(get_proposal_status(proposal_a_id))["status"] == "waiting"
    _switch_task(
        "task-person-a-later",
        context_signer().issue(team_id=TEAM, person_id=OWNER.person_id, person_roles=OWNER.roles),
    )
    assert json.loads(get_proposal_status(proposal_a_id))["status"] == "waiting"

    # Person B cannot read Person A's proposal (answers as unknown).
    _switch_task(
        "task-person-b",
        context_signer().issue(team_id=TEAM, person_id="usr_person_b", person_roles=("member",)),
    )
    as_person_b = json.loads(get_proposal_status(proposal_a_id))
    assert as_person_b["status"] == "unknown", as_person_b

    # System work (person_id=None) cannot read Person A's proposal, and can submit + read its own.
    _switch_task(
        "task-system-1",
        context_signer().issue(team_id=TEAM, person_id=None, person_roles=()),
    )
    assert json.loads(get_proposal_status(proposal_a_id))["status"] == "unknown"
    proposal_sys = propose(Context("tooluse-scope-sys"))
    assert proposal_sys["status"] == "waiting", proposal_sys
    proposal_sys_id = proposal_sys["proposal_id"]
    assert json.loads(get_proposal_status(proposal_sys_id))["status"] == "waiting"

    # Person A cannot read system work's proposal.
    _switch_task(
        "task-person-a-check-sys",
        context_signer().issue(team_id=TEAM, person_id=OWNER.person_id, person_roles=OWNER.roles),
    )
    assert json.loads(get_proposal_status(proposal_sys_id))["status"] == "unknown"

    # After approval, Person A reads "applied" on a later task while Person B still gets "unknown".
    _requests().decide(proposal_a["request_id"], OWNER, AccessReviewChoice.APPROVE)
    _switch_task(
        "task-person-a-after-approval",
        context_signer().issue(team_id=TEAM, person_id=OWNER.person_id, person_roles=OWNER.roles),
    )
    assert json.loads(get_proposal_status(proposal_a_id))["status"] == "applied"
    _switch_task(
        "task-person-b-after-approval",
        context_signer().issue(team_id=TEAM, person_id="usr_person_b", person_roles=("member",)),
    )
    assert json.loads(get_proposal_status(proposal_a_id))["status"] == "unknown"

    # A task without a verified signed context (missing or forged) is refused rather than collapsing to system work.
    _switch_task("task-unsigned", None)
    assert json.loads(get_proposal_status(proposal_a_id))["status"] == "refused"
    assert json.loads(get_proposal_status(proposal_sys_id))["status"] == "refused"
    forged = context_signer().issue(team_id=TEAM, person_id=OWNER.person_id, person_roles=OWNER.roles)
    _switch_task("task-forged", forged.model_copy(update={"signature": "00" * 64}))
    assert json.loads(get_proposal_status(proposal_a_id))["status"] == "refused"
    assert json.loads(get_proposal_status(proposal_sys_id))["status"] == "refused"


def test_get_proposal_status_skips_other_owners_rows_for_shared_change_id(world) -> None:
    """C03/C10: when multiple rows share a change_id, get_proposal_status skips refused rows and returns the caller's own."""

    from datetime import timedelta
    from types import SimpleNamespace

    from access_control.entities import PersonPrincipal
    from custom_agents.access_runtime import agent_principal
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType
    from tests.broker_access_support import context_signer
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

    # Case 1: older row belongs to Person A (OWNER); newer row with the same change_id belongs to Person B.
    first = propose(Context("tooluse-shared-person-a"))
    assert first["status"] == "waiting", first
    shared_change_id = first["proposal_id"]
    row_a = service.store.get_request(first["request_id"])
    assert row_a is not None and row_a.change is not None and row_a.person_id == OWNER.person_id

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

    # Person B reads its own newer row even though Person A's row appears earlier in list_requests.
    _switch_task(
        "task-shared-read-b",
        context_signer().issue(team_id=TEAM, person_id=person_b.person_id, person_roles=person_b.roles),
    )
    as_b = json.loads(get_proposal_status(shared_change_id))
    assert as_b["status"] == "waiting", as_b
    assert as_b["request_id"] == row_b.request_id

    # Person A still reads its own older row.
    _switch_task(
        "task-shared-read-a",
        context_signer().issue(team_id=TEAM, person_id=OWNER.person_id, person_roles=OWNER.roles),
    )
    as_a = json.loads(get_proposal_status(shared_change_id))
    assert as_a["status"] == "waiting", as_a
    assert as_a["request_id"] == row_a.request_id

    # A third person and system work both get "unknown".
    _switch_task(
        "task-shared-read-c",
        context_signer().issue(team_id=TEAM, person_id="usr_person_c", person_roles=("member",)),
    )
    assert json.loads(get_proposal_status(shared_change_id))["status"] == "unknown"
    _switch_task(
        "task-shared-read-sys",
        context_signer().issue(team_id=TEAM, person_id=None, person_roles=()),
    )
    assert json.loads(get_proposal_status(shared_change_id))["status"] == "unknown"

    # Case 2: older row belongs to system work (person_id=None); newer row with the same change_id belongs to Person B.
    sys_first = propose(Context("tooluse-shared-sys-first"))
    assert sys_first["status"] == "waiting", sys_first
    sys_change_id = sys_first["proposal_id"]
    row_sys = service.store.get_request(sys_first["request_id"])
    assert row_sys is not None and row_sys.change is not None and row_sys.person_id is None

    later_sys = original_clock() + timedelta(seconds=10)
    service.clock = lambda: later_sys
    try:
        outcome_b_sys = requests().submit_change(
            requester=agent_principal(lead),
            person=person_b,
            proposal=row_sys.change,
            reason="same staged change for person B after system row",
            task_id="task-shared-b-after-sys",
            conversation_id="conv-task-shared-b-after-sys",
            tool_use_id="tooluse-shared-b-after-sys",
        )
    finally:
        service.clock = original_clock
    assert outcome_b_sys.request is not None
    row_b_after_sys = outcome_b_sys.request

    # Person B reads its own newer row past the older system-work row.
    _switch_task(
        "task-shared-read-b-after-sys",
        context_signer().issue(team_id=TEAM, person_id=person_b.person_id, person_roles=person_b.roles),
    )
    as_b_sys = json.loads(get_proposal_status(sys_change_id))
    assert as_b_sys["status"] == "waiting", as_b_sys
    assert as_b_sys["request_id"] == row_b_after_sys.request_id

    # System work still reads its own row, and Person A still gets "unknown".
    _switch_task(
        "task-shared-read-sys-own",
        context_signer().issue(team_id=TEAM, person_id=None, person_roles=()),
    )
    as_sys_own = json.loads(get_proposal_status(sys_change_id))
    assert as_sys_own["status"] == "waiting", as_sys_own
    assert as_sys_own["request_id"] == row_sys.request_id

    _switch_task(
        "task-shared-read-a-on-sys",
        context_signer().issue(team_id=TEAM, person_id=OWNER.person_id, person_roles=OWNER.roles),
    )
    assert json.loads(get_proposal_status(sys_change_id))["status"] == "unknown"

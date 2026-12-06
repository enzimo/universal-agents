"""Unit and integration tests for reviewed removal of proposal-written tools (tool_removals)."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from access_catalog.catalog import CatalogError, load_catalog
from access_catalog.instance_tools import (
    proposed_tool_path,
    read_proposed_tool_file,
    remove_proposed_tool_file,
    write_instance_tool,
)
from access_control import safe_open
from access_control.account_sharing import TeamAccountSharing
from access_control.decision_effects import EffectJournal
from access_control.entities import PersonPrincipal
from access_control.proposals import (
    ProposalCompiler,
)
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessRequestStatus,
    AccountLinkStatus,
    AccountLinkV1,
    CredentialInjectionV1,
    GrantKind,
    GrantLifetime,
    GrantStatus,
    GrantV1,
    HttpRouteV1,
    InjectionPlacement,
    LinkOwnerKind,
    LinkPurpose,
    ProposedCliToolV1,
    ProposedHttpToolV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
    ToolSetupState,
    ToolSetupStateV1,
)
from custom_messages.contracts.cli_tool_v1 import InstalledCliV1
from custom_messages.contracts.tool_setup_spec_v1 import ToolSetupSpecV1
from storage.access_repository import AccessRepository, DecisionClaim, DecisionRecovery
from storage.config import resolve_storage_settings
from tests.test_access_store_postgres import NOW, OWNER, TEAM, _request


def _http_tool(tool_id: str = "http:gitea", host: str = "gitea.example.com", *, setup: ToolSetupSpecV1 | None = None) -> ProposedHttpToolV1:
    return ProposedHttpToolV1(
        tool_id=tool_id,
        display_name="Gitea",
        hosts=(host,),
        uses_credential=False,
        setup=setup,
    )


def _cli_tool(name: str = "demo") -> ProposedCliToolV1:
    return ProposedCliToolV1(
        tool_id=f"cli:{name}",
        display_name=f"{name.title()} CLI",
        installed_cli=InstalledCliV1(
            binary_path=f"team/tools/{name}/{name}",
            sha256="a" * 64,
            commands={"version": "read", "deploy": "full"},
        ),
    )


# ---------------------------------------------------------------------------
# Contracts
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# safe_open primitives
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# instance_tools: read_proposed_tool_file, with_proposed_tools, remove/restore
# ---------------------------------------------------------------------------


def test_remove_proposed_tool_file_refuses_symlinks_and_concurrent_identity_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    root = tmp_path / "instance"
    write_instance_tool(root, _http_tool("http:gitea", "gitea.example.com"))
    loaded = read_proposed_tool_file(root, "http:gitea")

    # Initial symlink at proposed-*.yaml is refused without touching the target.
    outside = tmp_path / "outside.yaml"
    outside.write_bytes(loaded.raw_bytes)
    sym_path = proposed_tool_path(root, "http:symlink")
    sym_path.symlink_to(outside)
    with pytest.raises(CatalogError, match="Cannot safely read"):
        remove_proposed_tool_file(root, "http:symlink", expected_sha256=loaded.sha256)
    assert outside.read_bytes() == loaded.raw_bytes
    assert sym_path.is_symlink()

    # Swapping to a symlink before publish is refused without touching the target.
    caplog.set_level(logging.WARNING)
    caplog.clear()

    def _swap_to_symlink(commit) -> None:
        loaded.path.unlink()
        loaded.path.symlink_to(outside)
        commit()

    with pytest.raises(CatalogError, match="changed since it was reviewed"):
        remove_proposed_tool_file(root, "http:gitea", expected_sha256=loaded.sha256, publish=_swap_to_symlink)
    assert outside.read_bytes() == loaded.raw_bytes
    assert loaded.path.is_symlink()
    assert "instance_tool_remove_conflict" in caplog.text

    # Restore real file and simulate a concurrent swap between opened_file and safe_open.move_file.
    loaded.path.unlink()
    loaded.path.write_bytes(loaded.raw_bytes)
    real_move = safe_open.move_file
    replacement_bytes = b"tools:\n- tool_id: http:gitea\n  display_name: Swapped\n  hosts:\n  - gitea.example.com\n"

    def _swap_before_move(
        directory: Path,
        source_parts: tuple[str, ...],
        destination_parts: tuple[str, ...],
        *,
        expected_identity=None,
    ) -> bool:
        temp = directory / ".swap.tmp"
        temp.write_bytes(replacement_bytes)
        os.replace(temp, directory / source_parts[0])
        return real_move(directory, source_parts, destination_parts, expected_identity=expected_identity)

    monkeypatch.setattr(safe_open, "move_file", _swap_before_move)
    caplog.clear()
    with pytest.raises(CatalogError, match="changed since it was reviewed"):
        remove_proposed_tool_file(root, "http:gitea", expected_sha256=loaded.sha256)
    assert loaded.path.read_bytes() == replacement_bytes
    assert "reason=identity_changed" in caplog.text


# ---------------------------------------------------------------------------
# RemovedFile & EffectJournal.prepare_removal
# ---------------------------------------------------------------------------


def _access_store(tmp_path: Path) -> AccessRepository:
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}})
    return AccessRepository(settings)


def _journal(store: AccessRepository, claim_id: str = "claim_rm") -> tuple[DecisionClaim, DecisionRecovery, EffectJournal]:
    request = store.create_request(_request().model_copy(update={"request_id": f"req_{claim_id}"}))
    claim = DecisionClaim(request.request_id, claim_id)
    store.claim_decision(request.request_id, claim_id=claim.claim_id, at=NOW, until=NOW + timedelta(minutes=5))
    finished = request.model_copy(
        update={"status": AccessRequestStatus.GRANTED, "decided_by": OWNER, "decided_at_utc": NOW}
    )
    recovery = DecisionRecovery(
        claim,
        finished,
        {"tool_files": [], "replaced_tool_files": [], "removed_tool_files": [], "programs": [], "servers": []},
        NOW + timedelta(minutes=5),
    )
    store.save_decision_recovery(recovery)
    return claim, recovery, EffectJournal(store, recovery)


# ---------------------------------------------------------------------------
# Atomic DB cleanup (apply_together + revoke_links_for_tools)
# ---------------------------------------------------------------------------


def _grant(
    grant_id: str,
    *,
    kind: GrantKind = GrantKind.ACCESS,
    target_kind: TargetKind = TargetKind.TOOL,
    target_id: str = "http:api",
    status: GrantStatus = GrantStatus.ACTIVE,
    parent_grant_id: str | None = None,
) -> GrantV1:
    return GrantV1(
        grant_id=grant_id,
        team_id=TEAM,
        kind=kind,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="TeamLead"),
        target=TargetRefV1(kind=target_kind, id=target_id),
        level=AccessLevel.READ,
        lifetime=GrantLifetime.UNTIL_REVOKED,
        status=status,
        granted_by=OWNER,
        created_at_utc=NOW,
        parent_grant_id=parent_grant_id,
    )


def _link(link_id: str, *, tool_id: str, owner_kind: LinkOwnerKind, owner_id: str, purpose: LinkPurpose) -> AccountLinkV1:
    injections = (
        (CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-Gate-Secret", field="secret"),)
        if purpose is LinkPurpose.GATE
        else ()
    )
    return AccountLinkV1(
        link_id=link_id,
        team_id=TEAM,
        tool_id=tool_id,
        owner_kind=owner_kind,
        owner_id=owner_id,
        purpose=purpose,
        credential_key=f"cred_{link_id}",
        injections=injections,
        status=AccountLinkStatus.ACTIVE,
        created_by=OWNER,
        created_at_utc=NOW,
    )


def _setup_state(person_id: str, tool_id: str) -> ToolSetupStateV1:
    return ToolSetupStateV1(
        team_id=TEAM,
        person_id=person_id,
        tool_id=tool_id,
        state=ToolSetupState.READY,
        how="team_link",
        source="gateway",
        checked_at_utc=NOW,
        changed_at_utc=NOW,
    )


def test_apply_together_atomically_cleans_up_removed_tool_and_rolls_back_on_refusal(tmp_path: Path) -> None:
    store = _access_store(tmp_path)
    later = datetime(2026, 11, 24, 16, 0, tzinfo=timezone.utc)

    # Grants and blocks targeting http:api (tool + operation), plus a sibling dotted tool http:api.v2.
    g_parent = store.create(_grant("g_parent", target_id="http:api"))
    g_child = store.create(_grant("g_child", target_id="http:api", parent_grant_id=g_parent.grant_id))
    g_pending = store.create(_grant("g_pending", target_id="http:api", status=GrantStatus.PENDING))
    b_tool = store.create(_grant("b_tool", kind=GrantKind.BLOCK, target_id="http:api"))
    b_op = store.create(
        _grant("b_op", kind=GrantKind.BLOCK, target_kind=TargetKind.OPERATION, target_id="http:api#route:delete")
    )
    g_sibling = store.create(_grant("g_sibling", target_id="http:api.v2"))
    b_sibling_op = store.create(
        _grant(
            "b_sibling_op",
            kind=GrantKind.BLOCK,
            target_kind=TargetKind.OPERATION,
            target_id="http:api.v2#route:delete",
        )
    )

    # Active links across team/person owners and account/gate purposes, plus sibling link.
    l_team_acct = store.create_link(
        _link("l_team_acct", tool_id="http:api", owner_kind=LinkOwnerKind.TEAM, owner_id=TEAM, purpose=LinkPurpose.ACCOUNT)
    )
    l_person_acct = store.create_link(
        _link("l_person_acct", tool_id="http:api", owner_kind=LinkOwnerKind.PERSON, owner_id="alice", purpose=LinkPurpose.ACCOUNT)
    )
    l_team_gate = store.create_link(
        _link("l_team_gate", tool_id="http:api", owner_kind=LinkOwnerKind.TEAM, owner_id=TEAM, purpose=LinkPurpose.GATE)
    )
    l_sibling = store.create_link(
        _link("l_sibling", tool_id="http:api.v2", owner_kind=LinkOwnerKind.TEAM, owner_id=TEAM, purpose=LinkPurpose.ACCOUNT)
    )

    # Setup states and account-sharing rows for http:api and sibling http:api.v2 (F4).
    from custom_messages.contracts.access_v2 import AccountSharing, AccountSharingV1

    store.put_tool_setup_state(_setup_state("alice", "http:api"))
    store.put_tool_setup_state(_setup_state("bob", "http:api"))
    store.put_tool_setup_state(_setup_state("alice", "http:api.v2"))
    store.set_account_sharing(
        AccountSharingV1(
            team_id=TEAM,
            subject="http:api",
            sharing=AccountSharing.PRIVATE,
            changed_by_person_id="owner-1",
            changed_at_utc=NOW,
        )
    )
    store.set_account_sharing(
        AccountSharingV1(
            team_id=TEAM,
            subject="http:api.v2",
            sharing=AccountSharing.PRIVATE,
            changed_by_person_id="owner-1",
            changed_at_utc=NOW,
        )
    )

    # If check_tool_removal_grants refuses, the whole transaction rolls back cleanly.
    seen_checked: list[str] = []
    version_before = store.version(TEAM)

    def _refuse(grants: list[GrantV1]) -> None:
        seen_checked.extend(g.grant_id for g in grants)
        raise PermissionError("not allowed to revoke")

    with pytest.raises(PermissionError, match="not allowed to revoke"):
        store.apply_together(
            TEAM,
            revoke_tool_ids=("http:api",),
            check_tool_removal_grants=_refuse,
            actor=OWNER,
            at=later,
        )
    assert set(seen_checked) == {g_parent.grant_id, g_child.grant_id, g_pending.grant_id, b_tool.grant_id, b_op.grant_id}
    assert store.version(TEAM) == version_before
    assert store.get(g_parent.grant_id).status is GrantStatus.ACTIVE  # type: ignore[union-attr]
    assert store.get_link(l_team_acct.link_id).status is AccountLinkStatus.ACTIVE  # type: ignore[union-attr]
    assert len(store.tool_setup_states(TEAM)) == 3
    assert store.account_sharing(TEAM, "http:api") is not None

    # When check passes, everything for http:api is cleaned up atomically and http:api.v2 stays untouched.
    store.apply_together(
        TEAM,
        revoke_tool_ids=("http:api",),
        check_tool_removal_grants=lambda _grants: None,
        actor=OWNER,
        at=later,
    )
    assert store.version(TEAM) == version_before + 1
    for gid in (g_parent.grant_id, g_child.grant_id, g_pending.grant_id, b_tool.grant_id, b_op.grant_id):
        revoked = store.get(gid)
        assert revoked is not None and revoked.status is GrantStatus.REVOKED
    assert store.get(g_sibling.grant_id).status is GrantStatus.ACTIVE  # type: ignore[union-attr]
    assert store.get(b_sibling_op.grant_id).status is GrantStatus.ACTIVE  # type: ignore[union-attr]

    for lid in (l_team_acct.link_id, l_person_acct.link_id, l_team_gate.link_id):
        link = store.get_link(lid)
        assert link is not None and link.status is AccountLinkStatus.REVOKED
        assert link.revoked_by == OWNER
    assert store.get_link(l_sibling.link_id).status is AccountLinkStatus.ACTIVE  # type: ignore[union-attr]

    remaining_states = store.tool_setup_states(TEAM)
    assert [(s.person_id, s.tool_id) for s in remaining_states] == [("alice", "http:api.v2")]
    assert store.account_sharing(TEAM, "http:api") is None
    assert store.account_sharing(TEAM, "http:api.v2") is not None


def test_revoke_links_for_tools_revokes_links_grants_sharing_clears_setup_states_and_bumps_version(
    tmp_path: Path,
) -> None:
    from custom_messages.contracts.access_v2 import AccountSharing, AccountSharingV1

    store = _access_store(tmp_path)
    later = datetime(2026, 11, 24, 16, 5, tzinfo=timezone.utc)

    store.create(_grant("g_old_active", target_id="http:gitea"))
    store.create(_grant("g_old_pending", target_id="http:gitea", status=GrantStatus.PENDING))
    store.create(_grant("g_other_keep", target_id="http:other"))
    store.create_link(
        _link("l_acct", tool_id="http:gitea", owner_kind=LinkOwnerKind.TEAM, owner_id=TEAM, purpose=LinkPurpose.ACCOUNT)
    )
    store.create_link(
        _link("l_gate", tool_id="http:gitea", owner_kind=LinkOwnerKind.TEAM, owner_id=TEAM, purpose=LinkPurpose.GATE)
    )
    store.create_link(
        _link("l_other", tool_id="http:other", owner_kind=LinkOwnerKind.TEAM, owner_id=TEAM, purpose=LinkPurpose.ACCOUNT)
    )
    store.put_tool_setup_state(_setup_state("alice", "http:gitea"))
    store.put_tool_setup_state(_setup_state("alice", "http:other"))
    store.set_account_sharing(
        AccountSharingV1(
            team_id=TEAM,
            subject="http:gitea",
            sharing=AccountSharing.PRIVATE,
            changed_by_person_id="owner-1",
            changed_at_utc=NOW,
        )
    )
    store.set_account_sharing(
        AccountSharingV1(
            team_id=TEAM,
            subject="http:other",
            sharing=AccountSharing.PRIVATE,
            changed_by_person_id="owner-1",
            changed_at_utc=NOW,
        )
    )

    version_before = store.version(TEAM)
    revoked = store.revoke_links_for_tools(TEAM, ("http:gitea",), actor=OWNER, at=later)
    assert set(revoked) == {"l_acct", "l_gate"}
    assert store.version(TEAM) == version_before + 1
    assert store.get("g_old_active").status is GrantStatus.REVOKED  # type: ignore[union-attr]
    assert store.get("g_old_pending").status is GrantStatus.REVOKED  # type: ignore[union-attr]
    assert store.get("g_other_keep").status is GrantStatus.ACTIVE  # type: ignore[union-attr]
    assert store.get_link("l_acct").status is AccountLinkStatus.REVOKED  # type: ignore[union-attr]
    assert store.get_link("l_gate").status is AccountLinkStatus.REVOKED  # type: ignore[union-attr]
    assert store.get_link("l_other").status is AccountLinkStatus.ACTIVE  # type: ignore[union-attr]
    assert [(s.person_id, s.tool_id) for s in store.tool_setup_states(TEAM)] == [("alice", "http:other")]
    assert store.account_sharing(TEAM, "http:gitea") is None
    assert store.account_sharing(TEAM, "http:other") is not None

    # Second call with no active links, grants, or sharing rows left does not bump the version.
    assert store.revoke_links_for_tools(TEAM, ("http:gitea",), actor=OWNER, at=later) == []
    assert store.version(TEAM) == version_before + 1


# ---------------------------------------------------------------------------
# ProposalCompiler validation, conflicts, and review rows (A1 + A2)
# ---------------------------------------------------------------------------


def _compiler(
    root: Path,
    store: AccessRepository,
    *,
    grants: list[GrantV1] | None = None,
    links: list[AccountLinkV1] | None = None,
) -> ProposalCompiler:
    catalog = load_catalog(root)
    all_grants = list(grants or ())
    all_links = list(links or ())
    return ProposalCompiler(
        catalog=catalog,
        team_id=TEAM,
        holds=lambda _person, _target, _level: True,
        account_sharing=TeamAccountSharing(store, TEAM),
        instance_root=root,
        grants_for_tool=lambda tool_id: [g for g in all_grants if g.target.id.partition("#")[0] == tool_id],
        links_for_tool=lambda tool_id: [link for link in all_links if link.tool_id == tool_id],
    )


# ---------------------------------------------------------------------------
# Checkpoint 3: ProposalApplier (auth-on), recovery (A4/C01/C02), auth-off (A5/C03)
# ---------------------------------------------------------------------------


def _build_real_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Build a real Cedar + SQLite + ProposalApplier + BrokerAccessGate world."""

    from access_catalog.catalog import CatalogSource
    from access_control.cedar import CedarAccessClient
    from access_control.data_folders import DataFolderRegistry
    from access_control.decisions import AccessService
    from access_control.entities import agent_role_resolver
    from access_control.identity import ContextVerifier
    from access_control.proposals import ACCESS_PROPOSAL_KIND, ProposalApplier
    from access_control.requests import AccessRequests
    from custom_agents import access_runtime
    from secure_tool_broker.access_gate import BrokerAccessGate
    from tests.broker_access_support import context_verify_keys
    from tests.task_work_support import set_agent_ref
    from tests.test_access_request_tools import BINARY, OWNER as REQ_OWNER, TEAM as REQ_TEAM, make_agent

    if not BINARY.is_file():
        pytest.skip("build ua-cedar-authorizer first (cargo build)")

    monkeypatch.setenv("ACCESS_CONTEXT_VERIFY_KEYS", context_verify_keys())
    access_runtime._runtime_access.cache_clear()
    instance = tmp_path / "instance"
    (instance / "control").mkdir(parents=True)
    lead = make_agent(None, tmp_path, agent_type="TeamArchitect", lead=True)
    lead.instance_root = str(instance)
    storage = lead.task_manager.storage_settings
    catalogs = CatalogSource(instance)
    service = AccessService(
        store=AccessRepository(storage),
        catalog=catalogs.current(),
        cedar=CedarAccessClient(binary=str(BINARY)),
        team_id=REQ_TEAM,
        agent_role_of=agent_role_resolver("TeamArchitect"),
    )
    second_admin = PersonPrincipal("admin-2", REQ_TEAM, ("admin",))
    member = PersonPrincipal("member-1", REQ_TEAM, ("member",))
    people = {REQ_OWNER.person_id: REQ_OWNER, second_admin.person_id: second_admin, member.person_id: member}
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
        data_folders=lambda: DataFolderRegistry(service.store, REQ_TEAM),
        protected=(instance,),
        person=people.get,
    )
    gate = BrokerAccessGate(
        catalogs=catalogs,
        verifier=ContextVerifier.from_value(context_verify_keys()),
        team_id=REQ_TEAM,
        access=service,
        links=service.store,
    )
    set_agent_ref(lead)
    return {
        "lead": lead,
        "requests": requests,
        "applier": holder["applier"],
        "gate": gate,
        "instance": instance,
        "service": service,
        "owner": REQ_OWNER,
        "second_admin": second_admin,
        "member": member,
        "team": REQ_TEAM,
        "cleanup": lambda: (service.cedar.close(), access_runtime._runtime_access.cache_clear(), set_agent_ref(None)),
    }


def _seed_http_tool_with_impacts(world: dict, tool_id: str = "http:portainer", host: str = "portainer.example.test") -> Path:
    service = world["service"]
    team = world["team"]
    owner = world["owner"]
    now = service.clock()
    path = write_instance_tool(
        world["instance"],
        ProposedHttpToolV1(
            tool_id=tool_id,
            display_name="Portainer",
            hosts=(host,),
            routes=(
                HttpRouteV1(name="stacks.restart", method="POST", path="/api/stacks/{id}/restart", level=AccessLevel.WRITE),
                HttpRouteV1(name="stacks.delete", method="DELETE", path="/api/stacks/{id}", level=AccessLevel.FULL),
            ),
            credential_injections=(
                CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-API-Key", field="token"),
            ),
            gate_injections=(
                CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-Gate", field="gate"),
            ),
        ),
    )
    # Active lead grant, handed-down worker grant, tool block, operation block, links, and setup state.
    lead_grant = GrantV1(
        grant_id="grant_lead_portainer",
        team_id=team,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{team}/TeamArchitect"),
        target=TargetRefV1(kind=TargetKind.TOOL, id=tool_id),
        level=AccessLevel.WRITE,
        delegation_depth=1,
        granted_by=SubjectRefV1(kind=SubjectKind.USER, id=owner.person_id),
        for_person_id="member-1",
        created_at_utc=now,
    )
    worker_grant = GrantV1(
        grant_id="grant_worker_portainer",
        team_id=team,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{team}/BackgroundOperationsAgent"),
        target=TargetRefV1(kind=TargetKind.TOOL, id=tool_id),
        level=AccessLevel.WRITE,
        lifetime=GrantLifetime.TASK,
        task_id="task-live",
        parent_grant_id=lead_grant.grant_id,
        granted_by=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{team}/TeamArchitect"),
        for_person_id="member-1",
        created_at_utc=now,
    )
    tool_block = GrantV1(
        grant_id="blk_tool_portainer",
        team_id=team,
        kind=GrantKind.BLOCK,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{team}/BackgroundOperationsAgent"),
        target=TargetRefV1(kind=TargetKind.TOOL, id=tool_id),
        level=AccessLevel.FULL,
        granted_by=SubjectRefV1(kind=SubjectKind.USER, id=owner.person_id),
        created_at_utc=now,
    )
    op_block = GrantV1(
        grant_id="blk_op_portainer",
        team_id=team,
        kind=GrantKind.BLOCK,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{team}/BackgroundOperationsAgent"),
        target=TargetRefV1(kind=TargetKind.OPERATION, id=f"{tool_id}#route:stacks.delete"),
        level=AccessLevel.FULL,
        granted_by=SubjectRefV1(kind=SubjectKind.USER, id=owner.person_id),
        created_at_utc=now,
    )
    for g in (lead_grant, worker_grant, tool_block, op_block):
        service.store.create(g)
    service.store.create_link(
        AccountLinkV1(
            link_id="link_team_acct",
            team_id=team,
            tool_id=tool_id,
            purpose=LinkPurpose.ACCOUNT,
            owner_kind=LinkOwnerKind.TEAM,
            owner_id=team,
            credential_key="cred-team",
            created_by=SubjectRefV1(kind=SubjectKind.USER, id=owner.person_id),
            created_at_utc=now,
        )
    )
    service.store.create_link(
        AccountLinkV1(
            link_id="link_person_acct",
            team_id=team,
            tool_id=tool_id,
            purpose=LinkPurpose.ACCOUNT,
            owner_kind=LinkOwnerKind.PERSON,
            owner_id="member-1",
            credential_key="cred-person",
            created_by=SubjectRefV1(kind=SubjectKind.USER, id="member-1"),
            created_at_utc=now,
        )
    )
    service.store.create_link(
        AccountLinkV1(
            link_id="link_team_gate",
            team_id=team,
            tool_id=tool_id,
            purpose=LinkPurpose.GATE,
            owner_kind=LinkOwnerKind.TEAM,
            owner_id=team,
            credential_key="cred-gate",
            injections=(CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-Gate", field="gate"),),
            created_by=SubjectRefV1(kind=SubjectKind.USER, id=owner.person_id),
            created_at_utc=now,
        )
    )
    service.store.put_tool_setup_state(
        ToolSetupStateV1(
            team_id=team,
            person_id="member-1",
            tool_id=tool_id,
            state=ToolSetupState.READY,
            how="team_link",
            source="gateway",
            checked_at_utc=now,
            changed_at_utc=now,
        )
    )
    return path


def _propose_removal(
    world: dict[str, object], ctx: object, *, task_id: str | None = None, **kwargs: object
) -> dict[str, object]:
    import asyncio
    import json

    from custom_messages.contracts.routing_v1 import MessageHeader
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType
    from custom_tools.providers.access_proposals import propose_access_change
    from custom_tools.runtime_context import task_work

    lead = world["lead"]
    target_task_id = task_id or lead.test_task_id
    if lead.task_manager.get_task_info(target_task_id) is None:
        base_info = lead.task_manager.get_task_info(lead.test_task_id)
        lead.task_manager.add_task(
            Task(task_id=target_task_id, task_type=MessageMetaType.REQUEST),
            MessageHeader(),
            base_info.meta,
            owner_person_id=None,
        )
    with task_work(target_task_id, can_pause=True):
        return json.loads(asyncio.run(propose_access_change(tool_context=ctx, **kwargs)))


def test_end_to_end_http_and_cli_tool_removal_through_propose_access_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A3 + C02: second admin approves HTTP + CLI removal, revoking grants/blocks/links/setup while keeping CLI binary."""

    from access_control.caller_tokens import CALLER_MANAGER, BrokerCaller
    from access_control.decisions import HandDownRefused
    from custom_messages.contracts.access_v2 import AccessReviewChoice
    from secure_tool_broker.access_gate import REASON_UNLISTED_HOST
    from tests.broker_access_support import agent_context
    from tests.test_access_request_tools import Context

    world = _build_real_world(tmp_path, monkeypatch)
    try:
        instance = world["instance"]
        service = world["service"]
        requests = world["requests"]
        gate = world["gate"]
        team = world["team"]
        owner = world["owner"]
        second_admin = world["second_admin"]
        member = world["member"]

        http_file = _seed_http_tool_with_impacts(world)

        # Also seed a proposal-written CLI tool and its workspace binary under workspaces/team/tools/demo/demo.
        cli_binary = instance / "workspaces" / "team" / "tools" / "demo" / "demo"
        cli_binary.parent.mkdir(parents=True, exist_ok=True)
        cli_binary.write_bytes(b"#!/bin/sh\necho demo\n")
        cli_file = write_instance_tool(instance, _cli_tool("demo"))
        cli_grant = GrantV1(
            grant_id="grant_cli_demo",
            team_id=team,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{team}/TeamArchitect"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="cli:demo"),
            level=AccessLevel.READ,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=owner.person_id),
            for_person_id="member-1",
            created_at_utc=service.clock(),
        )
        service.store.create(cli_grant)

        # Refresh lead's runtime catalog cache so _submit sees the seeded tools.
        from custom_agents import access_runtime

        access_runtime._runtime_access.cache_clear()

        ctx = Context("tooluse-remove-http-cli")
        paused = _propose_removal(
            world,
            ctx,
            title="Remove retired Portainer and Demo CLI",
            reason="Both tools have been decommissioned.",
            tool_removals=[{"tool_id": "http:portainer"}, {"tool_id": "cli:demo"}],
            # Also test C02 overlap: revoke_grant_ids naming a grant on a removed tool.
            revoke_grant_ids=["grant_lead_portainer"],
        )
        assert paused["status"] == "waiting", paused
        request_id = paused["request_id"]
        waiting = service.store.get_request(request_id)
        assert waiting is not None and waiting.change is not None
        assert any(item.section == "tool_removal" and "http:portainer" in item.text for item in waiting.change.items)
        assert any(item.section == "tool_removal" and "cli:demo" in item.text for item in waiting.change.items)

        # Non-administrator cannot approve a tool removal.
        with pytest.raises(HandDownRefused, match="administrator"):
            requests().decide(request_id, member, AccessReviewChoice.APPROVE)
        assert http_file.exists() and cli_file.exists()

        # Second administrator (neither granted_by nor for_person_id) approves cleanly (C02).
        decided = requests().decide(request_id, second_admin, AccessReviewChoice.APPROVE)
        assert decided.status is AccessRequestStatus.GRANTED
        assert not http_file.exists()
        assert not cli_file.exists()
        # CLI workspace binary must remain untouched!
        assert cli_binary.exists() and cli_binary.read_bytes() == b"#!/bin/sh\necho demo\n"

        # Every grant, tool block, operation block, account/gate link, and setup state is gone/revoked.
        for gid in ("grant_lead_portainer", "grant_worker_portainer", "blk_tool_portainer", "blk_op_portainer", "grant_cli_demo"):
            stored_grant = service.store.get(gid)
            assert stored_grant is not None and stored_grant.status is GrantStatus.REVOKED
        assert [link for link in service.store.list_links(team, purpose=None) if link.tool_id == "http:portainer"] == []
        assert service.store.tool_setup_state(team, "member-1", "http:portainer") is None

        # Broker access gate now refuses the removed host as unlisted_host AND refuses the removed cli:demo (F8).
        decision = gate.check_broker_action(
            BrokerCaller(CALLER_MANAGER),
            "secure_requests",
            "POST",
            {"url": "https://portainer.example.test/api/stacks/1/restart"},
            agent_context(
                owner.person_id,
                agent_id="agent-boa",
                named_agent_type="BackgroundOperationsAgent",
                roles=("owner",),
                task_id="task-after-remove",
            ),
        )
        assert not decision.allowed and decision.reason_code == REASON_UNLISTED_HOST

        cli_decision = gate.check_broker_action(
            BrokerCaller(CALLER_MANAGER),
            "demo",
            "run",
            {"argv": ["version"]},
            agent_context(
                owner.person_id,
                agent_id="agent-lead",
                named_agent_type="TeamArchitect",
                roles=("owner",),
                task_id="task-after-remove-cli",
            ),
        )
        assert not cli_decision.allowed
        assert list(http_file.parent.glob(".removed-*.tmp")) == []

        # On the resumed turn, reading the decided proposal status returns applied.
        import json

        from custom_tools.providers.access_proposals import get_proposal_status

        resumed = json.loads(get_proposal_status(paused["proposal_id"]))
        assert resumed["status"] == "applied"
    finally:
        world["cleanup"]()


@pytest.mark.parametrize("committed", [False, True])
def test_tool_removal_crash_recovery_after_reopening_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, committed: bool
) -> None:
    """A4: unconfirmed tool removal is reconciled after store reopen (restored if uncommitted, kept gone if committed)."""

    from access_control.requests import DecisionOutcomeUnknown
    from custom_agents import access_runtime
    from custom_messages.contracts.access_v2 import AccessReviewChoice
    from tests.access_decision_support import uncertain_store
    from tests.test_access_request_tools import Context

    world = _build_real_world(tmp_path, monkeypatch)
    try:
        service = world["service"]
        requests = world["requests"]
        owner = world["owner"]
        team = world["team"]

        http_file = _seed_http_tool_with_impacts(world)
        original_bytes = http_file.read_bytes()
        access_runtime._runtime_access.cache_clear()

        ctx = Context(f"tooluse-remove-crash-{committed}")
        paused = _propose_removal(
            world,
            ctx,
            title="Remove Portainer",
            reason="Retired.",
            tool_removals=[{"tool_id": "http:portainer"}],
        )
        assert paused["status"] == "waiting", paused
        req_id = paused["request_id"]

        with uncertain_store(monkeypatch, service.store, "apply_together", committed=committed):
            with pytest.raises(DecisionOutcomeUnknown, match="could not yet confirm"):
                requests().decide(req_id, owner, AccessReviewChoice.APPROVE)

        # File was unlinked before apply_together raised uncertain error.
        assert not http_file.exists()
        service.store = AccessRepository(service.store.settings)
        later = service.clock() + timedelta(minutes=11)
        assert len(service.store.decision_recoveries(team, now=later)) == 1
        monkeypatch.setattr(service, "clock", lambda: later)
        requests().recover_decisions()
        assert service.store.decision_recoveries(team, now=later) == []

        if committed:
            assert not http_file.exists()
            assert list(http_file.parent.glob(".removed-*.tmp")) == []
            assert service.store.get_request(req_id).status is AccessRequestStatus.GRANTED
            assert service.store.get("grant_lead_portainer").status is GrantStatus.REVOKED
        else:
            assert http_file.exists() and http_file.read_bytes() == original_bytes
            assert list(http_file.parent.glob(".removed-*.tmp")) == []
            assert service.store.get_request(req_id).status is AccessRequestStatus.WAITING
            assert service.store.get("grant_lead_portainer").status is GrantStatus.ACTIVE
            # Re-approving after recovery succeeds cleanly.
            assert requests().decide(req_id, owner, AccessReviewChoice.APPROVE).status is AccessRequestStatus.GRANTED
            assert not http_file.exists()
            assert list(http_file.parent.glob(".removed-*.tmp")) == []
    finally:
        world["cleanup"]()

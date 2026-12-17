"""The ``access`` transfer section carries lasting grants, data folders, account links and person settings."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from access_control.entities import agent_type_id
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccountLinkV1,
    DataFolderRecordV1,
    GrantKind,
    GrantLifetime,
    GrantV1,
    LinkOwnerKind,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from custom_messages.contracts.person_settings_v1 import PersonSettingsV1
from ua_kernel.instance_layout import person_folder_name
from storage.access_repository import AccessRepository
from team_transfer.access import AccessSection
from ua_kernel.transfer.container import TransferReader
from ua_kernel.transfer.crypto import new_key_derivation
from team_transfer.people import PeopleSection
from team_transfer.sections import RecordOutcome
from team_transfer.service import export_source, export_team, import_team
from team_transfer.settings import SettingsSection
from tests.pinned_memory_support import new_instance

PASSPHRASE = "correct horse battery staple"
FAST_KEYS = {"opslimit": 1, "memlimit": 8192}
SECTIONS = (SettingsSection(), PeopleSection(), AccessSection())
TEAM = "team_a"
NOW = datetime(2026, 9, 1, tzinfo=timezone.utc)
OWNER = SubjectRefV1(kind=SubjectKind.USER, id="usr_ana")
_CEDAR_BINARY = Path(__file__).resolve().parents[1] / "target/debug/ua-cedar-authorizer"


def _grant(grant_id: str, subject: SubjectRefV1, target: TargetRefV1, **fields: Any) -> GrantV1:
    return GrantV1(
        grant_id=grant_id,
        team_id=TEAM,
        subject=subject,
        target=target,
        level=AccessLevel.WRITE,
        granted_by=OWNER,
        created_at_utc=NOW,
        **fields,
    )


def _old_instance(tmp_path: Path) -> tuple[Path, Path]:
    from storage.gateway_state_repository import create_gateway_state_repository

    path, config = new_instance(tmp_path, "alpha", TEAM)
    people = create_gateway_state_repository(config.state_storage_settings)
    for person, role in (("usr_ana", "owner"), ("usr_ben", "member")):
        people.create_gateway_user(canonical_user_id=person, display_name=person, timezone="UTC")
        people.create_team_membership(canonical_user_id=person, team_id=TEAM, role=role)
    people.create_gateway_user(canonical_user_id="usr_gone", display_name="Gone", timezone="UTC")
    people.create_team_membership(canonical_user_id="usr_gone", team_id=TEAM, role="member", status="removed")

    store = AccessRepository(config.manager_storage_settings)
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    for name, folder in (("datasets", datasets), ("vanished", tmp_path / "vanished-folder")):
        store.register_data_folder(
            DataFolderRecordV1(
                record_id=f"data_folder_{name}", team_id=TEAM, name=name, path=str(folder),
                registered_by=OWNER, created_at_utc=NOW,
            )
        )
    ana_folder = person_folder_name("usr_ana")
    for grant in (
        _grant("g_schedules", SubjectRefV1(kind=SubjectKind.USER, id="usr_ben"), TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules")),
        _grant("g_share", SubjectRefV1(kind=SubjectKind.USER, id="usr_ben"), TargetRefV1(kind=TargetKind.FOLDER, id=f"users/{ana_folder}/reports")),
        _grant("g_data", SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=agent_type_id(TEAM, "TeamArchitect")), TargetRefV1(kind=TargetKind.FOLDER, id="data/datasets"), for_person_id="usr_ana"),
        _grant("g_vanished", SubjectRefV1(kind=SubjectKind.USER, id="usr_ana"), TargetRefV1(kind=TargetKind.FOLDER, id="data/vanished")),
        _grant("g_gone", SubjectRefV1(kind=SubjectKind.USER, id="usr_gone"), TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules")),
        _grant("g_team_tool", SubjectRefV1(kind=SubjectKind.USER, id="usr_ana"), TargetRefV1(kind=TargetKind.TOOL, id="cli:tea")),
        _grant("g_task", SubjectRefV1(kind=SubjectKind.USER, id="usr_ana"), TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
               lifetime=GrantLifetime.TASK, task_id="task_1"),
    ):
        store.create(grant)
    store.create_link(
        AccountLinkV1(
            link_id="link_github_ana", team_id=TEAM, tool_id="cli:github", owner_kind=LinkOwnerKind.PERSON,
            owner_id="usr_ana", credential_key="github_ana", created_by=OWNER, created_at_utc=NOW,
        )
    )
    store.change_person_settings(
        TEAM, "usr_ana", lambda _old: PersonSettingsV1(team_id=TEAM, person_id="usr_ana", uses_team_keys=False, changed_at_utc=NOW)
    )
    store.record_profile_choice(TEAM, "usr_ben", "standard", source="person", at=NOW)
    return path, datasets


def test_export_waits_for_unconfirmed_external_effects_to_be_reconciled(tmp_path: Path) -> None:
    from datetime import timedelta

    from runtime_settings.instance_config import GatewayInstanceConfig
    from custom_messages.contracts.access_v2 import AccessRequestStatus, AccessRequestV1
    from storage.access_repository import DecisionClaim, DecisionRecovery
    from ua_kernel.transfer.errors import TransferError

    config_path, _datasets = _old_instance(tmp_path)
    store = AccessRepository(GatewayInstanceConfig.load(config_path).manager_storage_settings)
    request = store.create_request(AccessRequestV1(
        request_id="access_req_uncertain", team_id=TEAM, requester_agent_id="agent-lead",
        requester_agent_type="TeamArchitect",
        subject=SubjectRefV1(kind=SubjectKind.USER, id="usr_ana"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
        level=AccessLevel.WRITE, reason="Approve the change", created_at_utc=NOW,
    ))
    claim = DecisionClaim(request.request_id, "decision_uncertain")
    store.claim_decision(request.request_id, claim_id=claim.claim_id, at=NOW, until=NOW + timedelta(minutes=10))
    finished = request.model_copy(update={"status": AccessRequestStatus.GRANTED})
    store.save_decision_recovery(DecisionRecovery(claim, finished, {}, NOW))
    out = tmp_path / "team.uatransfer"
    with pytest.raises(TransferError, match="awaiting confirmation"):
        export_team(
            export_source(config_path), out, PASSPHRASE, owner_person_id="usr_ana", sections=SECTIONS,
            key_derivation=new_key_derivation(**FAST_KEYS),
        )
    assert not out.exists()


def test_lasting_access_arrives_and_what_would_dangle_is_refused(tmp_path: Path) -> None:
    from runtime_settings.instance_config import GatewayInstanceConfig

    config_path, datasets = _old_instance(tmp_path)
    out = tmp_path / "team.uatransfer"
    export_team(
        export_source(config_path), out, PASSPHRASE, owner_person_id="usr_ana", sections=SECTIONS,
        key_derivation=new_key_derivation(**FAST_KEYS),
    )
    target = tmp_path / "new"
    with TransferReader.open(out, PASSPHRASE) as reader:
        plan = import_team(reader, target, dry_run=False, sections=SECTIONS)

    outcomes = {r.key: r for r in plan.records if r.section == "access"}
    imported = {key for key, r in outcomes.items() if r.outcome is RecordOutcome.IMPORT}
    assert imported == {
        "data_folder/datasets",
        "grant/g_schedules",
        "grant/g_share",
        "grant/g_data",
        "account_link/link_github_ana",
        "person_settings/usr_ana",
        "profile_choice/usr_ben",
    }
    assert "grant/g_task" not in outcomes, "task grants end with their task and stay behind"
    assert "not an existing folder on this host" in outcomes["data_folder/vanished"].reason
    assert "data folder vanished is not imported" in outcomes["grant/g_vanished"].reason
    assert "usr_gone, who is not imported" in outcomes["grant/g_gone"].reason
    assert "cli:tea does not exist" in outcomes["grant/g_team_tool"].reason

    store = AccessRepository(GatewayInstanceConfig.load(target / "instance_config.yaml").manager_storage_settings)
    grants = {grant.grant_id: grant for grant in store.list_team(TEAM)}
    assert set(grants) == {"g_schedules", "g_share", "g_data"}
    assert grants["g_data"].for_person_id == "usr_ana" and grants["g_data"].granted_by == OWNER
    assert [folder.path for folder in store.data_folders(TEAM)] == [str(datasets)]
    assert [link.link_id for link in store.list_links(TEAM, purpose=None)] == ["link_github_ana"]
    assert store.person_settings(TEAM, "usr_ana").uses_team_keys is False
    assert store.profile_choice(TEAM, "usr_ben") == ("standard", "person")


@pytest.mark.integration
@pytest.mark.skipif(not _CEDAR_BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")
def test_imported_agent_access_and_blocks_still_control_real_decisions(tmp_path: Path) -> None:
    from access_catalog.catalog import load_catalog
    from access_control.cedar import CedarAccessClient
    from access_control.decisions import AccessService
    from access_control.entities import AgentPrincipal, PersonPrincipal, agent_role_resolver
    from runtime_settings.instance_config import GatewayInstanceConfig

    config_path, _datasets = _old_instance(tmp_path)
    store = AccessRepository(GatewayInstanceConfig.load(config_path).manager_storage_settings)
    lead_subject = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=agent_type_id(TEAM, "TeamArchitect"))
    worker_subject = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=agent_type_id(TEAM, "WebResearchAgent"))
    # Google has no standard agent access, so an allowed decision proves the imported grant counts.
    google = TargetRefV1(kind=TargetKind.TOOL, id="cli:google")
    resolution = load_catalog(None).resolve_broker_action("google", "gog.exec", {"argv": ["gmail", "search", "transfer test"]})
    original = (
        _grant("g_lead_google", lead_subject, google, for_person_id="usr_ana"),
        _grant("g_worker_default", worker_subject, google),
        _grant("g_ben_google", SubjectRefV1(kind=SubjectKind.USER, id="usr_ben"), google),
        _grant(
            "b_worker_search", worker_subject,
            TargetRefV1(kind=TargetKind.OPERATION, id=f"{resolution.tool_id}#{resolution.operation}"),
            kind=GrantKind.BLOCK, reason="Keep the worker from searching mail",
        ),
    )
    for grant in original:
        store.create(grant)

    plan, target = _export_and_import(tmp_path, config_path)

    outcomes = {record.key: record for record in plan.records if record.section == "access"}
    imported = _target_store(target)
    for grant in original:
        assert outcomes[f"grant/{grant.grant_id}"].outcome is RecordOutcome.IMPORT
        assert imported.get(grant.grant_id) == grant
    cedar = CedarAccessClient(binary=str(_CEDAR_BINARY))
    try:
        service = AccessService(
            store=imported, catalog=load_catalog(target), cedar=cedar, team_id=TEAM,
            agent_role_of=agent_role_resolver("TeamArchitect"),
        )
        ana = PersonPrincipal("usr_ana", TEAM, ("owner",))
        ben = PersonPrincipal("usr_ben", TEAM, ("member",))
        lead = AgentPrincipal("agent_lead", "TeamArchitect", "team_lead", TEAM)
        worker = AgentPrincipal("agent_worker", "WebResearchAgent", "worker", TEAM)

        def decide(agent: AgentPrincipal, person: PersonPrincipal):
            return service.decide(agent=agent, person=person, resolution=resolution, task_id="task_after_import")

        assert decide(lead, ana).allowed
        assert not decide(lead, ben).allowed, "Ana's agent grant must not apply to Ben's work"
        blocked = decide(worker, ana)
        assert not blocked.allowed
        assert "block:b_worker_search" in blocked.blocking_policy_ids
        imported.revoke("b_worker_search", actor=OWNER, at=datetime.now(timezone.utc))
        assert decide(worker, ana).allowed, "the worker's imported team default applies once its block ends"
    finally:
        cedar.close()


# -- the team's sharing choices (access_control.account_sharing) -----------------------


def _export_and_import(tmp_path: Path, config_path: Path):
    out = tmp_path / "team.uatransfer"
    export_team(
        export_source(config_path), out, PASSPHRASE, owner_person_id="usr_ana", sections=SECTIONS,
        key_derivation=new_key_derivation(**FAST_KEYS),
    )
    target = tmp_path / "new"
    with TransferReader.open(out, PASSPHRASE) as reader:
        plan = import_team(reader, target, dry_run=False, sections=SECTIONS)
    return plan, target


def _target_store(target: Path) -> AccessRepository:
    from runtime_settings.instance_config import GatewayInstanceConfig

    return AccessRepository(GatewayInstanceConfig.load(target / "instance_config.yaml").manager_storage_settings)


def _block(grant_id: str, operation: str) -> GrantV1:
    return _grant(
        grant_id,
        SubjectRefV1(kind=SubjectKind.USER, id="usr_ben"),
        TargetRefV1(kind=TargetKind.OPERATION, id=operation),
        kind=GrantKind.BLOCK,
        reason="Not for Ben",
    )


def test_every_renamed_operation_names_an_operation_this_version_has() -> None:
    from access_catalog.catalog import load_catalog
    from team_transfer.access import RENAMED_OPERATIONS

    catalog = load_catalog(None)
    for old, new in RENAMED_OPERATIONS.items():
        tool_id, _, operation = new.partition("#")
        assert catalog.tools[tool_id].operation(operation) is not None, new
        old_tool, _, old_operation = old.partition("#")
        assert catalog.tools[old_tool].operation(old_operation) is None, f"{old} still exists"


def test_access_v5_export_upgrades_and_imports_to_current_v6(tmp_path: Path) -> None:
    """A2: An access v5 export (GrantV1 without v6 action_digest/custody_token) upgrades cleanly into v6."""
    from dataclasses import replace as _replace_export

    from team_transfer.access import AccessSection

    class AccessAsV5(AccessSection):
        schema_version = 5

        def export(self, source, files):  # type: ignore[override]
            exported = super().export(source, files)
            v5_records = []
            for rec in exported.records:
                if rec.get("kind") == "grant" and isinstance(rec.get("document"), dict):
                    doc = {
                        k: v
                        for k, v in rec["document"].items()
                        if k not in ("action_digest", "custody_token")
                    }
                    rec = {**rec, "document": doc}
                v5_records.append(rec)
            return _replace_export(exported, records=v5_records)

    config_path, _datasets = _old_instance(tmp_path)
    out = tmp_path / "team_access_v5.uatransfer"
    v5_sections = tuple(AccessAsV5() if s.name == "access" else s for s in SECTIONS)
    export_team(
        export_source(config_path),
        out,
        PASSPHRASE,
        owner_person_id="usr_ana",
        sections=v5_sections,
        key_derivation=new_key_derivation(**FAST_KEYS),
    )

    target = tmp_path / "new_v6"
    with TransferReader.open(out, PASSPHRASE) as reader:
        plan = import_team(reader, target, dry_run=False, sections=SECTIONS)

    outcomes = {r.key: r for r in plan.records if r.section == "access"}
    assert outcomes["grant/g_schedules"].outcome is RecordOutcome.IMPORT
    assert outcomes["grant/g_data"].outcome is RecordOutcome.IMPORT
    imported_store = _target_store(target)
    g_sched = imported_store.get("g_schedules")
    assert g_sched is not None
    assert g_sched.action_digest is None
    assert g_sched.custody_token is None

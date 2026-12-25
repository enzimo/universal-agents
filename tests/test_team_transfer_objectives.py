"""The ``objectives`` transfer section carries open objectives, installed work profiles and work policies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from custom_messages.enums import ObjectiveHorizon, ObjectiveStatus, ObjectiveWorkPolicyStatus
from custom_messages.records.objectives import (
    ObjectiveRecord,
    ObjectiveWorkBudget,
    ObjectiveWorkInstalledProfile,
    ObjectiveWorkPolicy,
    ObjectiveWorkProfile,
)
from storage.objective_repository import create_objective_repository
from storage.objective_work_repository import create_objective_work_repository
from ua_kernel.transfer.container import TransferReader
from ua_kernel.transfer.crypto import new_key_derivation
from team_transfer.objectives import ObjectivesSection, owner_scope
from team_transfer.people import PeopleSection
from team_transfer.sections import RecordOutcome
from team_transfer.service import export_source, export_team, import_team
from team_transfer.settings import SettingsSection
from tests.pinned_memory_support import new_instance

PASSPHRASE = "correct horse battery staple"
FAST_KEYS = {"opslimit": 1, "memlimit": 8192}
SECTIONS = (SettingsSection(), PeopleSection(), ObjectivesSection())
TEAM = "team_a"
BUDGET = ObjectiveWorkBudget(active_seconds=600, checkpoint_reserve_seconds=60, turns=10, total_tokens=50_000, tool_calls=20)


def _objective(objective_id: str, scope: str, owner: str | None, status: ObjectiveStatus = ObjectiveStatus.ACTIVE) -> ObjectiveRecord:
    return ObjectiveRecord(
        objective_id=objective_id,
        title=objective_id,
        desired_outcome="Keep the garden watered.",
        why="Plants need water.",
        status=status,
        horizon=ObjectiveHorizon.LONG_HORIZON,
        owner_agent_id=scope,
        owner_canonical_user_id=owner,
        team_id=TEAM,
    )


def _profile(profile_id: str, scope: str, owner: str) -> ObjectiveWorkInstalledProfile:
    return ObjectiveWorkInstalledProfile(
        installed_profile_id=profile_id,
        owner_agent_id=scope,
        owner_canonical_user_id=owner,
        profile_name=f"daily-{owner}",
        profile=ObjectiveWorkProfile(cadence_cron="0 9 * * *", budget=BUDGET),
        source_proposal_id="objwork_prop_1",
        proposal_digest="a" * 64,
        installed_by_task_id="task_1",
        acceptance_summary="Accepted in chat.",
    )


def _policy(objective_id: str, scope: str, owner: str, **fields: Any) -> ObjectiveWorkPolicy:
    return ObjectiveWorkPolicy(
        objective_id=objective_id,
        owner_agent_id=scope,
        owner_canonical_user_id=owner,
        profile_name=f"daily-{owner}",
        cadence_cron="0 9 * * *",
        budget=BUDGET,
        accepted_by_task_id="task_1",
        acceptance_summary="Accepted in chat.",
        **fields,
    )


def _old_instance(tmp_path: Path) -> Path:
    from storage.gateway_state_repository import create_gateway_state_repository

    path, config = new_instance(tmp_path, "alpha", TEAM)
    people = create_gateway_state_repository(config.state_storage_settings)
    for person, role, status in (("usr_ana", "owner", "active"), ("usr_gone", "member", "removed")):
        people.create_gateway_user(canonical_user_id=person, display_name=person, timezone="UTC")
        people.create_team_membership(canonical_user_id=person, team_id=TEAM, role=role, status=status)
    scope = owner_scope(config)
    objectives = create_objective_repository(config.manager_storage_settings)
    for objective in (
        _objective("obj_ana", scope, "usr_ana"),
        _objective("obj_team", scope, None, ObjectiveStatus.PAUSED),
        _objective("obj_gone", scope, "usr_gone"),
        _objective("obj_done", scope, "usr_ana", ObjectiveStatus.SATISFIED),
        _objective("obj_deleting", scope, "usr_ana", ObjectiveStatus.DELETING),
        _objective("obj_incarnation", "agent_1234", "usr_ana"),
    ):
        objectives.insert_objective(objective)
    work = create_objective_work_repository(config.manager_storage_settings)
    work.save_installed_profile(_profile("prof_ana", scope, "usr_ana"))
    work.save_installed_profile(_profile("prof_gone", scope, "usr_gone"))
    work.save_policy(
        _policy("obj_ana", scope, "usr_ana", installed_profile_id="prof_ana", status=ObjectiveWorkPolicyStatus.PAUSED)
    )
    work.save_policy(_policy("obj_gone", scope, "usr_gone"))
    return path


def test_open_objectives_and_their_work_setup_arrive_for_imported_people(tmp_path: Path) -> None:
    from runtime_settings.instance_config import GatewayInstanceConfig

    out = tmp_path / "team.uatransfer"
    export_team(
        export_source(_old_instance(tmp_path)), out, PASSPHRASE, owner_person_id="usr_ana", sections=SECTIONS,
        key_derivation=new_key_derivation(**FAST_KEYS),
    )
    target = tmp_path / "new"
    with TransferReader.open(out, PASSPHRASE) as reader:
        plan = import_team(reader, target, dry_run=False, sections=SECTIONS)

    outcomes = {r.key: r for r in plan.records if r.section == "objectives"}
    imported = {key for key, r in outcomes.items() if r.outcome is RecordOutcome.IMPORT}
    assert imported == {"objective/obj_ana", "objective/obj_team", "work_profile/prof_ana", "work_policy/obj_ana"}
    assert "objective/obj_done" not in outcomes, "closed objectives are history"
    assert "usr_gone, who is not imported" in outcomes["objective/obj_gone"].reason
    assert "usr_gone, who is not imported" in outcomes["work_profile/prof_gone"].reason
    assert "objective obj_gone is not imported" in outcomes["work_policy/obj_gone"].reason
    assert "it was deleting" in outcomes["objective/obj_deleting"].reason
    assert "agent_1234" in outcomes["objective/obj_incarnation"].reason

    config = GatewayInstanceConfig.load(target / "instance_config.yaml")
    scope = owner_scope(config)
    objectives = create_objective_repository(config.manager_storage_settings)
    arrived = {o.objective_id: o for o in objectives.list_team_objectives(team_id=TEAM)}
    assert set(arrived) == {"obj_ana", "obj_team"}
    assert arrived["obj_team"].status is ObjectiveStatus.PAUSED and arrived["obj_team"].owner_canonical_user_id is None
    assert {o.owner_agent_id for o in arrived.values()} == {scope}
    work = create_objective_work_repository(config.manager_storage_settings)
    policy = work.get_policy("obj_ana", owner_agent_id=scope)
    assert policy is not None and policy.status is ObjectiveWorkPolicyStatus.PAUSED
    assert policy.installed_profile_id == "prof_ana"
    assert work.get_policy("obj_gone", owner_agent_id=scope) is None
    profiles = work.list_installed_profiles(owner_agent_id=scope, owner_canonical_user_id="usr_ana")
    assert [p.installed_profile_id for p in profiles] == ["prof_ana"]


def test_objectives_v1_export_upgrades_to_v2_and_v2_preserves_tracking_fields(tmp_path: Path) -> None:
    """Objectives v1 archives upgrade cleanly to v2 with missing tracking fields, and v2 round-trips them."""
    from dataclasses import replace as _replace_export

    from custom_messages.enums import (
        ObjectiveMeasurementDirection,
        ObjectiveNeedState,
        ObjectiveProposalState,
    )
    from custom_messages.records.objectives import (
        ObjectiveMeasurementPoint,
        ObjectiveMeasurementRecord,
        ObjectiveNeedRecord,
        ObjectiveProposalOption,
        ObjectiveProposalRecord,
    )
    from runtime_settings.instance_config import GatewayInstanceConfig

    # 1. V1 archive (without target_date/needs/measurements/proposals) upgrades to v2.
    class ObjectivesAsV1(ObjectivesSection):
        schema_version = 1

        def export(self, source: Any, files: Any) -> Any:
            exported = super().export(source, files)
            stripped = []
            for rec in exported.records:
                if rec.get("kind") == "objective":
                    doc = dict(rec["document"])
                    for field in ("target_date", "needs", "measurements", "proposals"):
                        doc.pop(field, None)
                    stripped.append({**rec, "document": doc})
                else:
                    stripped.append(rec)
            return _replace_export(exported, records=stripped)

    v1_archive = tmp_path / "v1_objectives.uatransfer"
    export_team(
        export_source(_old_instance(tmp_path / "src_v1")),
        v1_archive,
        PASSPHRASE,
        owner_person_id="usr_ana",
        sections=(SettingsSection(), PeopleSection(), ObjectivesAsV1()),
        key_derivation=new_key_derivation(**FAST_KEYS),
    )
    v1_target = tmp_path / "dst_v1"
    with TransferReader.open(v1_archive, PASSPHRASE) as reader:
        import_team(reader, v1_target, dry_run=False, sections=SECTIONS)
    v1_cfg = GatewayInstanceConfig.load(v1_target / "instance_config.yaml")
    v1_obj = create_objective_repository(v1_cfg.manager_storage_settings).get_objective(
        "obj_ana", owner_agent_id=owner_scope(v1_cfg)
    )
    assert v1_obj is not None
    assert v1_obj.target_date is None
    assert v1_obj.needs == []
    assert v1_obj.measurements == []
    assert v1_obj.proposals == []

    # 2. V2 archive round-trips target_date, needs, measurements, and proposals.
    src_v2_path = _old_instance(tmp_path / "src_v2")
    src_v2_cfg = GatewayInstanceConfig.load(src_v2_path)
    src_v2_repo = create_objective_repository(src_v2_cfg.manager_storage_settings)
    src_v2_scope = owner_scope(src_v2_cfg)

    def add_tracking(obj: ObjectiveRecord) -> bool:
        obj.target_date = "2027-08-15"
        obj.needs = [
            ObjectiveNeedRecord(
                need_id="need_1",
                from_objective_id="obj_team",
                what="Water schedule ready",
                needed_by="2027-07-01",
                state=ObjectiveNeedState.OPEN,
            )
        ]
        obj.measurements = [
            ObjectiveMeasurementRecord(
                measurement_id="meas_1",
                name="Moisture",
                unit="%",
                target=60.0,
                better_direction=ObjectiveMeasurementDirection.HIGHER,
                points=[ObjectiveMeasurementPoint(date="2027-01-10", value=52.5, note="Dry week")],
            )
        ]
        obj.proposals = [
            ObjectiveProposalRecord(
                proposal_id="prop_1",
                question="Install drip lines?",
                options=[
                    ObjectiveProposalOption(option_id="yes", label="Yes", cost="$50", consequence="Automated"),
                    ObjectiveProposalOption(option_id="no", label="No", cost="$0", consequence="Manual watering"),
                ],
                recommended_option_id="yes",
                state=ObjectiveProposalState.OPEN,
            )
        ]
        return True

    assert src_v2_repo.change_objective("obj_ana", owner_agent_id=src_v2_scope, change=add_tracking) is not None

    v2_archive = tmp_path / "v2_objectives.uatransfer"
    export_team(
        export_source(src_v2_path),
        v2_archive,
        PASSPHRASE,
        owner_person_id="usr_ana",
        sections=SECTIONS,
        key_derivation=new_key_derivation(**FAST_KEYS),
    )
    v2_target = tmp_path / "dst_v2"
    with TransferReader.open(v2_archive, PASSPHRASE) as reader:
        import_team(reader, v2_target, dry_run=False, sections=SECTIONS)
    v2_cfg = GatewayInstanceConfig.load(v2_target / "instance_config.yaml")
    v2_obj = create_objective_repository(v2_cfg.manager_storage_settings).get_objective(
        "obj_ana", owner_agent_id=owner_scope(v2_cfg)
    )
    assert v2_obj is not None
    assert v2_obj.target_date == "2027-08-15"
    assert len(v2_obj.needs) == 1 and v2_obj.needs[0].from_objective_id == "obj_team"
    assert len(v2_obj.measurements) == 1 and v2_obj.measurements[0].points[0].value == 52.5
    assert len(v2_obj.proposals) == 1 and v2_obj.proposals[0].recommended_option_id == "yes"

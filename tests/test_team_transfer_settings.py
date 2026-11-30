"""The ``settings`` transfer section carries a team's configuration choices to a fresh instance.

Each test saves a real ``instance_config.yaml``, exports it with the real
section, and imports into a fresh root through the real import path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from internal_credentials import parse_env_file
from transfer_codec.container import TransferReader
from transfer_codec.crypto import new_key_derivation
from team_transfer.sections import ExportSource, RecordOutcome, SectionExport, SectionFiles
from transfer_codec.errors import TransferError
from team_transfer.service import export_source, export_team, import_team
from team_transfer.settings import INSTANCE_ROOT_TOKEN, SettingsSection, SettingV1
from tests.pinned_memory_support import new_instance

PASSPHRASE = "correct horse battery staple"
FAST_KEYS = {"opslimit": 1, "memlimit": 8192}


def _old_instance(tmp_path: Path, change=None) -> tuple[Path, Any]:
    path, config = new_instance(tmp_path, "alpha", "team_a")
    if change is not None:
        change(config)
        config.save(path)
    return path, config


def _export(tmp_path: Path, config_path: Path, section: Any = None) -> Path:
    out = tmp_path / "team.uatransfer"
    export_team(
        export_source(config_path),
        out,
        PASSPHRASE,
        owner_person_id="usr_owner",
        sections=(section or SettingsSection(),),
        key_derivation=new_key_derivation(**FAST_KEYS),
    )
    return out


def _import(out: Path, target: Path, *, dry_run: bool):
    with TransferReader.open(out, PASSPHRASE) as reader:
        return import_team(reader, target, dry_run=dry_run, sections=(SettingsSection(),))


def _records(out: Path) -> list[SettingV1]:
    with TransferReader.open(out, PASSPHRASE) as reader:
        document = reader.section_document("settings")
    assert document is not None
    return [SettingV1.model_validate(record) for record in document.records]


def _team_choices(config: Any) -> None:
    config.heartbeat.enabled = False
    config.user.timezone = "Europe/Lisbon"
    config.llm.model_id = "anthropic/claude-opus-5-5"
    config.launch.env_file_path = str(config.instance_root_path / "team.env")


def test_a_default_instance_carries_no_settings(tmp_path: Path) -> None:
    path, _config = _old_instance(tmp_path)

    assert _records(_export(tmp_path, path)) == []


def test_only_changed_settings_are_carried_with_paths_relative_to_the_root(tmp_path: Path) -> None:
    path, _config = _old_instance(tmp_path, _team_choices)

    carried = {record.dotted: record.value for record in _records(_export(tmp_path, path))}

    assert carried == {
        "heartbeat.enabled": False,
        "user.timezone": "Europe/Lisbon",
        "llm.model_id": "anthropic/claude-opus-5-5",
        "launch.env_file_path": f"{INSTANCE_ROOT_TOKEN}/team.env",
    }


def test_import_builds_the_instance_like_onboarding_with_the_team_choices(tmp_path: Path) -> None:
    from assistant_gateway.config import GatewayInstanceConfig

    path, _config = _old_instance(tmp_path, _team_choices)
    out = _export(tmp_path, path)
    target = tmp_path / "new"

    dry = _import(out, target, dry_run=True)
    assert {(r.key, r.outcome) for r in dry.records} == {
        ("heartbeat.enabled", RecordOutcome.IMPORT),
        ("user.timezone", RecordOutcome.IMPORT),
        ("llm.model_id", RecordOutcome.IMPORT),
        ("launch.env_file_path", RecordOutcome.IMPORT),
    }
    assert not target.exists()

    _import(out, target, dry_run=False)

    imported = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert (imported.instance_name, imported.gateway.team_id) == ("alpha", "team_a")
    assert imported.instance_root_path == target.resolve()
    assert imported.heartbeat.enabled is False and imported.user.timezone == "Europe/Lisbon"
    assert imported.llm.model_id == "anthropic/claude-opus-5-5"
    assert imported.launch.env_file_path == str(target.resolve() / "team.env")
    # Unchanged settings take this version's defaults, not copies of the old ones.
    assert imported.agent.model_dump() == GatewayInstanceConfig.create(
        instance_name="alpha", instance_root=str(target), team_id="team_a", timezone="UTC"
    ).agent.model_dump()
    # The same first steps as onboarding: folders, control files, fresh keys.
    assert (target / "control" / "SOUL.md").is_file()
    env = parse_env_file(target / "team.env")
    assert env["ACCESS_GATEWAY_SIGNING_KEY"] and env["SECURE_TOOL_BROKER_TOKEN"].startswith("stb_")


def test_a_setting_this_version_does_not_accept_is_refused_and_the_rest_apply(tmp_path: Path) -> None:
    from assistant_gateway.config import GatewayInstanceConfig

    class Crafted(SettingsSection):
        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            records = [
                SettingV1(path=("heartbeat", "enabled"), value=False),
                SettingV1(path=("agent", "setting_removed_long_ago"), value=3),
                SettingV1(path=("heartbeat", "interval_seconds"), value="not a number"),
                SettingV1(path=("llm", "model_id", "nested"), value="x"),
            ]
            return SectionExport(records=[record.model_dump(mode="json") for record in records])

    path, _config = _old_instance(tmp_path)
    out = _export(tmp_path, path, Crafted())
    target = tmp_path / "new"

    plan = _import(out, target, dry_run=False)

    outcomes = {record.key: record for record in plan.records}
    assert outcomes["heartbeat.enabled"].outcome is RecordOutcome.IMPORT
    for refused in ("agent.setting_removed_long_ago", "heartbeat.interval_seconds", "llm.model_id.nested"):
        assert outcomes[refused].outcome is RecordOutcome.REFUSED, refused
    assert "no setting group llm.model_id" in outcomes["llm.model_id.nested"].reason
    imported = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported.heartbeat.enabled is False
    assert imported.heartbeat.interval_seconds == GatewayInstanceConfig.create(
        instance_name="alpha", instance_root=str(target), team_id="team_a", timezone="UTC"
    ).heartbeat.interval_seconds


@pytest.mark.parametrize("exported_version", [5, 6, 7, 8])
def test_a_previous_export_keeps_its_values_and_the_new_settings_keep_their_defaults(
    tmp_path: Path, exported_version: int
) -> None:
    """Older choices survive while settings newer than the export use defaults.

    Version 8 predates the skill semantic-review settings, so its import keeps
    the review turned off even when the team changed another skill
    installation setting.
    """

    from assistant_gateway.config import GatewayInstanceConfig

    class ExportedAsPreviousVersion(SettingsSection):
        schema_version = exported_version

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            records = [
                SettingV1(path=("heartbeat", "enabled"), value=False),
                SettingV1(path=("agent", "max_queued_top_level_tasks"), value=22),
            ]
            if exported_version == 7:
                records.append(SettingV1(path=("tool_policy", "output_retention_days"), value=0))
            if exported_version == 8:
                records.append(SettingV1(path=("workspace", "skill_installation", "safe_max_score"), value=10))
            return SectionExport(records=[record.model_dump(mode="json") for record in records])

    path, _config = _old_instance(tmp_path)
    out = _export(tmp_path, path, ExportedAsPreviousVersion())
    target = tmp_path / "new"

    plan = _import(out, target, dry_run=False)

    outcomes = {record.key: record for record in plan.records}
    assert outcomes["heartbeat.enabled"].outcome is RecordOutcome.IMPORT
    assert outcomes["agent.max_queued_top_level_tasks"].outcome is RecordOutcome.IMPORT
    imported = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported.heartbeat.enabled is False
    assert imported.agent.max_queued_top_level_tasks == 22
    assert imported.agent.request_conflict_checks is True
    assert imported.tool_policy.output_retention_days == (0 if exported_version == 7 else 90)
    assert imported.gateway.storage_warnings.model_dump() == {
        "person_step_gb": 5,
        "nearing_limit_percent": 80,
        "nearly_full_percent": 95,
    }
    skill_installation = imported.workspace.skill_installation
    assert skill_installation.safe_max_score == (10 if exported_version == 8 else 20)
    assert skill_installation.semantic_review.model_dump() == {"mode": "off", "max_input_bytes": 262144}


def test_a_selected_skill_semantic_review_moves_with_the_team(tmp_path: Path) -> None:
    """This version's export carries the skill semantic-review choice and its input limit."""

    from assistant_gateway.config import GatewayInstanceConfig

    def selected_review(config: Any) -> None:
        config.workspace.skill_installation.semantic_review.mode = "task_model"
        config.workspace.skill_installation.semantic_review.max_input_bytes = 524288

    path, _config = _old_instance(tmp_path, selected_review)
    out = _export(tmp_path, path)
    assert {record.dotted: record.value for record in _records(out)} == {
        "workspace.skill_installation.semantic_review.mode": "task_model",
        "workspace.skill_installation.semantic_review.max_input_bytes": 524288,
    }
    target = tmp_path / "new"

    plan = _import(out, target, dry_run=False)

    assert {(r.key, r.outcome) for r in plan.records} == {
        ("workspace.skill_installation.semantic_review.mode", RecordOutcome.IMPORT),
        ("workspace.skill_installation.semantic_review.max_input_bytes", RecordOutcome.IMPORT),
    }
    imported = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported.workspace.skill_installation.semantic_review.model_dump() == {
        "mode": "task_model",
        "max_input_bytes": 524288,
    }


def test_a_path_outside_the_instance_that_this_host_lacks_needs_attention(tmp_path: Path) -> None:
    class Crafted(SettingsSection):
        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            record = SettingV1(path=("launch", "env_file_path"), value="/nowhere/on/this/host/team.env")
            return SectionExport(records=[record.model_dump(mode="json")])

    path, _config = _old_instance(tmp_path)
    plan = _import(_export(tmp_path, path, Crafted()), tmp_path / "new", dry_run=True)

    assert plan.records[0].outcome is RecordOutcome.ATTENTION
    assert "/nowhere/on/this/host/team.env" in plan.records[0].reason


def test_a_postgres_team_needs_the_new_database_before_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def postgres(config: Any) -> None:
        document = config.to_yaml_dict()
        document["state"]["storage"]["backend"] = "postgres"
        document["gateway"]["storage"]["backend"] = "postgres"
        (config.instance_root_path / "instance_config.yaml").write_text(yaml.safe_dump(document))

    path, config = _old_instance(tmp_path)
    postgres(config)
    out = _export(tmp_path, path)
    monkeypatch.delenv("POSTGRES_DSN", raising=False)
    monkeypatch.delenv("POSTGRES_DSN_FILE", raising=False)

    with pytest.raises(TransferError, match="put its connection string in POSTGRES_DSN"):
        _import(out, tmp_path / "new", dry_run=True)

    target = tmp_path / "with-dsn"
    target.mkdir()
    (target / "team.env").write_text("POSTGRES_DSN=postgresql://u@localhost/new_empty\n")
    plan = _import(out, target, dry_run=True)
    assert {record.key for record in plan.records} >= {"state.storage.backend", "gateway.storage.backend"}


@pytest.mark.parametrize("chosen_name", [None, "Assistant", "Team helper"])
def test_carried_names_are_kept_and_an_omitted_name_takes_this_versions_default(tmp_path, chosen_name):
    from assistant_gateway.config import GatewayInstanceConfig

    class Carried(SettingsSection):
        def export(self, source, files):
            # An export omits unchanged defaults, including the default name.
            records = [SettingV1(path=("heartbeat", "enabled"), value=False)]
            if chosen_name is not None:
                records.append(SettingV1(path=("assistant", "display_name"), value=chosen_name))
            return SectionExport(records=[row.model_dump(mode="json") for row in records])

    path, _config = _old_instance(tmp_path)
    archive, target = _export(tmp_path, path, Carried()), tmp_path / "new"
    _import(archive, target, dry_run=False)
    imported = GatewayInstanceConfig.load_for_process(target / "instance_config.yaml")
    assert imported.assistant.display_name == (chosen_name or "Lisa")
    assert not imported.heartbeat.enabled


def _environment_secrets(config: Any) -> None:
    config.launch.secrets_source = "environment"
    config.launch.env_file_path = None


def test_the_destination_secret_source_replaces_the_carried_one(tmp_path: Path) -> None:
    """Onboarding's Import asks where secrets come from; the answer wins over the export's."""

    from team_transfer.sections import DestinationChoices

    path, _config = _old_instance(tmp_path, _environment_secrets)
    out = _export(tmp_path, path)
    target = tmp_path / "new"
    with TransferReader.open(out, PASSPHRASE) as reader:
        plan = import_team(
            reader,
            target,
            dry_run=False,
            sections=(SettingsSection(),),
            destination=DestinationChoices(secrets_source="env_file"),
        )

    [carried] = [record for record in plan.records if record.key == "launch.secrets_source"]
    assert carried.outcome is RecordOutcome.ATTENTION
    assert carried.reason == "replaced by the secret source chosen for this instance: env_file"
    saved = yaml.safe_load((target / "instance_config.yaml").read_text())
    assert saved["launch"]["secrets_source"] == "env_file"
    assert "SECURE_TOOL_BROKER_TOKEN" in parse_env_file(target / "team.env")


def test_choosing_environment_secrets_writes_no_team_env(tmp_path: Path) -> None:
    from team_transfer.sections import DestinationChoices

    path, _config = _old_instance(tmp_path)
    out = _export(tmp_path, path)
    target = tmp_path / "new"
    with TransferReader.open(out, PASSPHRASE) as reader:
        import_team(
            reader,
            target,
            dry_run=False,
            sections=(SettingsSection(),),
            destination=DestinationChoices(secrets_source="environment"),
        )

    saved = yaml.safe_load((target / "instance_config.yaml").read_text())
    assert saved["launch"]["secrets_source"] == "environment"
    assert not saved["launch"].get("env_file_path")
    assert not (target / "team.env").exists()


def test_wait_limits_and_worker_pool_backoff_transfer_normally(tmp_path: Path, caplog) -> None:
    """NOT_CARRIED_SETTINGS is removed: wait limits and worker-pool backoff travel cleanly at settings/9."""

    from assistant_gateway.config import GatewayInstanceConfig
    from team_transfer import settings as transfer_settings

    for removed in ("NOT_CARRIED_SETTINGS", "settings_payload_contract", "without_not_carried"):
        assert not hasattr(transfer_settings, removed)

    def customize(config: Any) -> None:
        config.agent.max_wait_minutes_without_approval = 10
        config.agent.max_wait_minutes_with_approval = 120
        config.agent.worker_pools.start_failure_backoff_seconds = 15.0
        config.agent.worker_pools.start_failure_max_backoff_seconds = 300.0
        config.heartbeat.enabled = False

    path, _config = _old_instance(tmp_path, customize)
    out = tmp_path / "team.uatransfer"
    with caplog.at_level("WARNING", logger="team_transfer.settings"):
        export_team(
            export_source(path), out, PASSPHRASE, owner_person_id="usr_owner", sections=(SettingsSection(),),
            key_derivation=new_key_derivation(**FAST_KEYS),
        )

    assert SettingsSection.schema_version == 9
    assert "event=team_transfer_setting_not_carried" not in caplog.text
    assert {record.dotted: record.value for record in _records(out)} == {
        "agent.max_wait_minutes_without_approval": 10,
        "agent.max_wait_minutes_with_approval": 120,
        "agent.worker_pools.start_failure_backoff_seconds": 15.0,
        "agent.worker_pools.start_failure_max_backoff_seconds": 300.0,
        "heartbeat.enabled": False,
    }
    target = tmp_path / "new"
    _import(out, target, dry_run=False)
    imported = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported.heartbeat.enabled is False
    assert (imported.agent.max_wait_minutes_without_approval, imported.agent.max_wait_minutes_with_approval) == (
        10,
        120,
    )
    assert (
        imported.agent.worker_pools.start_failure_backoff_seconds,
        imported.agent.worker_pools.start_failure_max_backoff_seconds,
    ) == (15.0, 300.0)


def test_parent_model_validator_error_blames_only_named_settings_not_unrelated_siblings(
    tmp_path: Path,
) -> None:
    """F1: parent-scoped @model_validator errors must not drop unrelated sibling settings."""
    from assistant_gateway.config import GatewayInstanceConfig
    from team_transfer.settings import _blame_locations

    def customize(config: Any) -> None:
        config.agent.max_wait_minutes_without_approval = 5
        config.agent.max_wait_minutes_with_approval = 10
        config.agent.tool_blocklist = ["shell"]
        config.agent.worker_pools.start_failure_backoff_seconds = 900.0
        config.agent.worker_pools.start_failure_max_backoff_seconds = 1200.0
        config.agent.worker_pools.max_starts_per_pass = 7

    path, _config = _old_instance(tmp_path, customize)
    out = tmp_path / "team.uatransfer"
    export_team(
        export_source(path),
        out,
        PASSPHRASE,
        owner_person_id="usr_owner",
        sections=(SettingsSection(),),
        key_derivation=new_key_derivation(**FAST_KEYS),
    )

    # Selectively import only the colliding bounds plus unrelated siblings:
    # destination defaults (without_approval=20, max_backoff=600) trigger parent-scoped
    # @model_validator errors on ('agent',) and ('agent', 'worker_pools').
    target = tmp_path / "new"
    with TransferReader.open(out, PASSPHRASE) as reader:
        plan = import_team(
            reader,
            target,
            sections=(SettingsSection(),),
            choices={
                "settings": {
                    "agent.max_wait_minutes_with_approval",
                    "agent.tool_blocklist",
                    "agent.worker_pools.start_failure_backoff_seconds",
                    "agent.worker_pools.max_starts_per_pass",
                }
            },
            dry_run=False,
        )

    outcomes = {record.key: record.outcome for record in plan.records}
    assert outcomes["agent.max_wait_minutes_with_approval"] is RecordOutcome.REFUSED
    assert outcomes["agent.worker_pools.start_failure_backoff_seconds"] is RecordOutcome.REFUSED
    assert outcomes["agent.tool_blocklist"] is RecordOutcome.IMPORT
    assert outcomes["agent.worker_pools.max_starts_per_pass"] is RecordOutcome.IMPORT

    imported = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported.agent.tool_blocklist == ["shell"]
    assert imported.agent.worker_pools.max_starts_per_pass == 7

    # Fallback: when a parent-scoped error names none of the candidates, blame the whole subtree.
    class _FakeValidationError:
        def errors(self) -> list[dict[str, Any]]:
            return [{"loc": ("agent",), "msg": "Value error, generic parent constraint failed"}]

    candidates = [
        SettingV1(path=("agent", "tool_blocklist"), value=["shell"]),
        SettingV1(path=("agent", "max_turns"), value=25),
    ]
    blamed = _blame_locations(_FakeValidationError(), candidates)  # type: ignore[arg-type]
    assert set(blamed) == {"agent.tool_blocklist", "agent.max_turns"}

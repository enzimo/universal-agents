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
from ua_kernel.transfer.container import TransferReader
from ua_kernel.transfer.crypto import new_key_derivation
from team_transfer.sections import SECTION_UPGRADES, ExportSource, RecordOutcome, SectionExport, SectionFiles
from team_transfer.service import TransferError, export_source, export_team, import_team
from team_transfer.settings import SettingsSection, SettingV1
from default_values import MIB
from runtime_settings.transport import PARTITION_COUNT_SETTING, QueueSettings
from tests.pinned_memory_support import new_instance

PASSPHRASE = "correct horse battery staple"
FAST_KEYS = {"opslimit": 1, "memlimit": 8192}
SEMANTIC_REVIEW = ("workspace", "skill_installation", "semantic_review")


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


def test_import_builds_the_instance_like_onboarding_with_the_team_choices(tmp_path: Path) -> None:
    from runtime_settings.instance_config import GatewayInstanceConfig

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
    assert "ACCESS_GATEWAY_SIGNING_KEY" not in env and env["SECURE_TOOL_BROKER_TOKEN"].startswith("stb_")


def test_a_setting_this_version_does_not_accept_is_refused_and_the_rest_apply(tmp_path: Path) -> None:
    from runtime_settings.instance_config import GatewayInstanceConfig

    class Crafted(SettingsSection):
        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            records = [
                SettingV1(path=("heartbeat", "enabled"), value=False),
                SettingV1(path=("agent", "setting_removed_long_ago"), value=3),
                SettingV1(path=("heartbeat", "interval_seconds"), value="not a number"),
                SettingV1(path=("llm", "model_id", "nested"), value="x"),
            ]
            records.append(SettingV1(path=("agent", "max_concurrent_top_level_tasks"), value=4))
            return SectionExport(records=[record.model_dump(mode="json") for record in records])

    path, _config = _old_instance(tmp_path)
    out = _export(tmp_path, path, Crafted())
    target = tmp_path / "new"

    plan = _import(out, target, dry_run=False)

    outcomes = {record.key: record for record in plan.records}
    assert outcomes["heartbeat.enabled"].outcome is RecordOutcome.IMPORT
    for refused in ("agent.setting_removed_long_ago", "heartbeat.interval_seconds", "llm.model_id.nested",
                    "agent.max_concurrent_top_level_tasks"):
        assert outcomes[refused].outcome is RecordOutcome.REFUSED, refused
    assert "no setting group llm.model_id" in outcomes["llm.model_id.nested"].reason
    imported = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported.heartbeat.enabled is False
    assert imported.heartbeat.interval_seconds == GatewayInstanceConfig.create(
        instance_name="alpha", instance_root=str(target), team_id="team_a", timezone="UTC"
    ).heartbeat.interval_seconds


def test_api_request_user_agent_moves_with_the_team(tmp_path: Path) -> None:
    import yaml

    from runtime_settings.instance_config import GatewayInstanceConfig

    # Default (unset) instances do not write api_request_user_agent or export it as a team choice.
    default_root = tmp_path / "default_inst"
    default_path, _default_cfg = _old_instance(default_root)
    raw_default = yaml.safe_load(default_path.read_text(encoding="utf-8"))
    assert "api_request_user_agent" not in raw_default["security_layer"]
    default_out = _export(default_root, default_path)
    assert "security_layer.api_request_user_agent" not in {record.dotted for record in _records(default_out)}

    # An explicit override is saved and carried by the transfer.
    def custom_ua(config: Any) -> None:
        config.security_layer.api_request_user_agent = "CustomTeamUA/1.0"

    path, _config = _old_instance(tmp_path, custom_ua)
    raw_custom = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert raw_custom["security_layer"]["api_request_user_agent"] == "CustomTeamUA/1.0"
    out = _export(tmp_path, path)
    assert {record.dotted: record.value for record in _records(out)} == {
        "security_layer.api_request_user_agent": "CustomTeamUA/1.0",
    }
    target = tmp_path / "new"
    plan = _import(out, target, dry_run=False)
    assert not plan.by_outcome(RecordOutcome.REFUSED)
    imported = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported.security_layer.api_request_user_agent == "CustomTeamUA/1.0"


def _queue_choices(config: Any) -> None:
    config.transport.queues.max_bytes.partition = 32 * MIB
    config.transport.queues.max_bytes.dead_letter = 64 * MIB
    config.transport.queues.warn_at_percent = 70
    config.transport.queues.max_messages_per_subject = 4
    config.transport.queues.partitions = 64


def test_queue_choices_move_with_the_team_but_the_partition_count_stays(tmp_path: Path) -> None:
    """The partition count is fixed when an instance is created, so the new instance keeps its own;
    the stream sizes, the warning level and the per-subject cap are the team's choices and travel."""

    from runtime_settings.instance_config import GatewayInstanceConfig

    path, _config = _old_instance(tmp_path, _queue_choices)
    out = _export(tmp_path, path)

    assert {record.dotted: record.value for record in _records(out)} == {
        "transport.queues.max_bytes.partition": 32 * MIB,
        "transport.queues.max_bytes.dead_letter": 64 * MIB,
        "transport.queues.warn_at_percent": 70,
        "transport.queues.max_messages_per_subject": 4,
    }
    target = tmp_path / "new"
    plan = _import(out, target, dry_run=False)

    assert not plan.by_outcome(RecordOutcome.REFUSED)
    queues = GatewayInstanceConfig.load(target / "instance_config.yaml").transport.queues
    assert (queues.max_bytes.partition, queues.max_bytes.dead_letter) == (32 * MIB, 64 * MIB)
    assert (queues.warn_at_percent, queues.max_messages_per_subject) == (70, 4)
    assert queues.partitions == QueueSettings().partitions


def test_a_carried_partition_count_is_refused_with_its_reason(tmp_path: Path) -> None:
    from runtime_settings.instance_config import GatewayInstanceConfig

    class Crafted(SettingsSection):
        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            records = [
                SettingV1(path=PARTITION_COUNT_SETTING, value=64),
                SettingV1(path=("transport", "queues", "warn_at_percent"), value=70),
            ]
            return SectionExport(records=[record.model_dump(mode="json") for record in records])

    path, _config = _old_instance(tmp_path)
    target = tmp_path / "new"

    plan = _import(_export(tmp_path, path, Crafted()), target, dry_run=False)

    outcomes = {record.key: record for record in plan.records}
    assert outcomes["transport.queues.partitions"].outcome is RecordOutcome.REFUSED
    assert "fixed when an instance is created" in outcomes["transport.queues.partitions"].reason
    assert outcomes["transport.queues.warn_at_percent"].outcome is RecordOutcome.IMPORT
    queues = GatewayInstanceConfig.load(target / "instance_config.yaml").transport.queues
    assert (queues.partitions, queues.warn_at_percent) == (QueueSettings().partitions, 70)


def test_this_branchs_pre_release_settings_version_9_imports_unchanged(tmp_path: Path) -> None:
    """Pre-releases of this branch exported their own settings version 9.

    It had neither the presence setting nor the skill semantic-review settings that main's
    version 9 carries, so the one step from 9 reads it without changing a record.
    """

    from runtime_settings.instance_config import GatewayInstanceConfig

    records = [
        SettingV1(path=("heartbeat", "enabled"), value=False),
        SettingV1(path=("tool_policy", "output_retention_days"), value=0),
        SettingV1(path=("gateway", "storage_warnings", "person_step_gb"), value=7),
    ]

    class ExportedAsPreRelease(SettingsSection):
        schema_version = 9

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            return SectionExport(records=[record.model_dump(mode="json") for record in records])

    dumped = [record.model_dump(mode="json") for record in records]
    assert SECTION_UPGRADES[(SettingsSection.name, 9, SettingsSection.schema_version)](dumped) == dumped
    path, _config = _old_instance(tmp_path)
    target = tmp_path / "new"

    plan = _import(_export(tmp_path, path, ExportedAsPreRelease()), target, dry_run=False)

    assert {(r.key, r.outcome) for r in plan.records} == {
        ("heartbeat.enabled", RecordOutcome.IMPORT),
        ("tool_policy.output_retention_days", RecordOutcome.IMPORT),
        ("gateway.storage_warnings.person_step_gb", RecordOutcome.IMPORT),
    }
    imported = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported.heartbeat.enabled is False
    assert imported.tool_policy.output_retention_days == 0
    assert imported.gateway.storage_warnings.person_step_gb == 7
    assert imported.workspace.skill_installation.semantic_review.model_dump() == {
        "mode": "off",
        "max_input_bytes": 262144,
    }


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


def _environment_secrets(config: Any) -> None:
    config.launch.secrets_source = "environment"
    config.launch.env_file_path = None


@pytest.mark.parametrize("upgraded_first", [True, False])
def test_a_0_9_instance_exports_no_retired_setting_and_a_reviewed_import_refuses_nothing(
    tmp_path: Path, upgraded_first: bool
) -> None:
    """A 0.9 instance holds transport.presence_max_age_seconds (message contract step 7d removed it)
    and agent.max_concurrent_top_level_tasks (0.9.4 onboarding wrote it; 0.10 removed it).

    Upgraded first: the launcher rewrote the file at its first start. Not upgraded: the export
    ran after the code was upgraded, before any start; the export reads the file as this
    version does, through the upgrade steps.
    """

    from runtime_settings.instance_config import migrate_instance_config_file
    from tests.pinned_memory_support import zero_nine_instance

    path = zero_nine_instance(tmp_path, "alpha", "team_a")
    if upgraded_first:
        migrate_instance_config_file(path)

    out = _export(tmp_path, path)

    assert [record.dotted for record in _records(out)] == []
    with TransferReader.open(out, PASSPHRASE) as reader:
        plan = import_team(reader, tmp_path / "new", dry_run=False, sections=(SettingsSection(),), require_valid=True)
    assert plan.records == [] and not plan.by_outcome(RecordOutcome.REFUSED)


@pytest.mark.parametrize("source_version", [12, 13])
def test_version_12_and_13_exports_import_with_ssh_guardrail_defaults(
    tmp_path: Path, source_version: int
) -> None:
    """Version 12 and 13 exports have no execution_control.ssh guardrail fields; version 14 fills defaults."""

    from runtime_settings.instance_config import GatewayInstanceConfig
    from default_values import DEFAULT_SSH_DENIED_CIDRS

    class ExportedAsOlder(SettingsSection):
        schema_version = source_version

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            record = SettingV1(path=("execution_control", "ssh", "enabled"), value=True)
            return SectionExport(records=[record.model_dump(mode="json")])

    path, _config = _old_instance(tmp_path)
    target = tmp_path / "new"
    plan = _import(_export(tmp_path, path, ExportedAsOlder()), target, dry_run=False)

    assert not plan.by_outcome(RecordOutcome.REFUSED)
    imported = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported.execution_control.ssh.enabled is True
    assert imported.execution_control.ssh.allowed_cidrs == ()
    assert imported.execution_control.ssh.allowed_domains == ()
    assert imported.execution_control.ssh.denied_cidrs == DEFAULT_SSH_DENIED_CIDRS
    assert imported.execution_control.ssh.max_delegation_ttl_seconds == 7200
    assert imported.execution_control.ssh.allow_password_bootstrap is False


def test_version_15_export_upgrades_with_blob_defaults_and_v16_carries_blob_settings(tmp_path: Path) -> None:
    """Settings v16 adds agent.blob_retention_days and transport.queues.max_bytes.blobs with v15 forward conversion."""

    from runtime_settings.instance_config import GatewayInstanceConfig

    class ExportedAsV15(SettingsSection):
        schema_version = 15

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            record = SettingV1(path=("heartbeat", "enabled"), value=False)
            return SectionExport(records=[record.model_dump(mode="json")])

    path, _config = _old_instance(tmp_path)
    target = tmp_path / "from-v15"
    plan = _import(_export(tmp_path, path, ExportedAsV15()), target, dry_run=False)
    assert not plan.by_outcome(RecordOutcome.REFUSED)
    imported_v15 = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported_v15.agent.blob_retention_days == 7
    assert imported_v15.transport.queues.max_bytes.blobs == 512 * MIB

    def customized_blobs(config: Any) -> None:
        config.agent.blob_retention_days = 14
        config.transport.queues.max_bytes.blobs = 256 * MIB

    path2, _config2 = _old_instance(tmp_path / "src-v16", customized_blobs)
    out2 = _export(tmp_path / "src-v16", path2)
    assert {record.dotted: record.value for record in _records(out2)} == {
        "agent.blob_retention_days": 14,
        "transport.queues.max_bytes.blobs": 256 * MIB,
    }
    target2 = tmp_path / "to-v16"
    plan2 = _import(out2, target2, dry_run=False)
    assert not plan2.by_outcome(RecordOutcome.REFUSED)
    imported_v16 = GatewayInstanceConfig.load(target2 / "instance_config.yaml")
    assert imported_v16.agent.blob_retention_days == 14
    assert imported_v16.transport.queues.max_bytes.blobs == 256 * MIB


def test_version_16_export_upgrades_with_wait_limit_defaults_and_v17_carries_the_pair(tmp_path: Path) -> None:
    """Settings v17 carries both timed-wait limits together and upgrades v16 exports with their defaults.

    The round-trip pair (5, 10) has ``with_approval`` below the default ``without_approval`` (20),
    so importing proves both settings are applied together before cross-field validation runs.
    """

    from runtime_settings.instance_config import GatewayInstanceConfig

    class ExportedAsV16(SettingsSection):
        schema_version = 16

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            record = SettingV1(path=("heartbeat", "enabled"), value=False)
            return SectionExport(records=[record.model_dump(mode="json")])

    path, _config = _old_instance(tmp_path / "src-v16")
    target = tmp_path / "from-v16"
    plan = _import(_export(tmp_path / "src-v16", path, ExportedAsV16()), target, dry_run=False)
    assert not plan.by_outcome(RecordOutcome.REFUSED)
    imported_v16 = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported_v16.agent.max_wait_minutes_without_approval == 20
    assert imported_v16.agent.max_wait_minutes_with_approval == 1440

    def customized_waits(config: Any) -> None:
        config.agent.max_wait_minutes_without_approval = 5
        config.agent.max_wait_minutes_with_approval = 10

    path2, _config2 = _old_instance(tmp_path / "src-v17", customized_waits)
    out2 = _export(tmp_path / "src-v17", path2)
    assert {record.dotted: record.value for record in _records(out2)} == {
        "agent.max_wait_minutes_without_approval": 5,
        "agent.max_wait_minutes_with_approval": 10,
    }
    target2 = tmp_path / "to-v17"
    plan2 = _import(out2, target2, dry_run=False)
    assert not plan2.by_outcome(RecordOutcome.REFUSED)
    imported_v17 = GatewayInstanceConfig.load(target2 / "instance_config.yaml")
    assert imported_v17.agent.max_wait_minutes_without_approval == 5
    assert imported_v17.agent.max_wait_minutes_with_approval == 10


def test_an_invalid_wait_limit_pair_refuses_carried_agent_settings(tmp_path: Path) -> None:
    """A wait-limit ordering failure blames ``('agent',)`` and refuses carried ``agent.*`` settings together."""

    from runtime_settings.instance_config import GatewayInstanceConfig

    class CraftedConflict(SettingsSection):
        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            records = [
                SettingV1(path=("heartbeat", "enabled"), value=False),
                SettingV1(path=("agent", "blob_retention_days"), value=14),
                SettingV1(path=("agent", "max_wait_minutes_without_approval"), value=30),
                SettingV1(path=("agent", "max_wait_minutes_with_approval"), value=25),
            ]
            return SectionExport(records=[record.model_dump(mode="json") for record in records])

    path, _config = _old_instance(tmp_path)
    out = _export(tmp_path, path, CraftedConflict())
    target = tmp_path / "new"

    plan = _import(out, target, dry_run=False)

    outcomes = {record.key: record for record in plan.records}
    assert outcomes["heartbeat.enabled"].outcome is RecordOutcome.IMPORT
    for refused_key in (
        "agent.blob_retention_days",
        "agent.max_wait_minutes_without_approval",
        "agent.max_wait_minutes_with_approval",
    ):
        assert outcomes[refused_key].outcome is RecordOutcome.REFUSED, refused_key
        assert "must be at least agent.max_wait_minutes_without_approval (30)" in outcomes[refused_key].reason
    imported = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported.heartbeat.enabled is False
    assert imported.agent.blob_retention_days == 7
    assert imported.agent.max_wait_minutes_without_approval == 20
    assert imported.agent.max_wait_minutes_with_approval == 1440


def test_version_17_export_upgrades_with_capture_notice_default_and_v18_carries_choice(
    tmp_path: Path,
) -> None:
    """Settings v18 adds security_layer.credential_catalog.notify_on_agent_capture with v17 forward conversion."""

    from runtime_settings.instance_config import GatewayInstanceConfig

    class ExportedAsV17(SettingsSection):
        schema_version = 17

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            record = SettingV1(path=("heartbeat", "enabled"), value=False)
            return SectionExport(records=[record.model_dump(mode="json")])

    path, _config = _old_instance(tmp_path / "src-v17")
    target = tmp_path / "from-v17"
    plan = _import(_export(tmp_path / "src-v17", path, ExportedAsV17()), target, dry_run=False)
    assert not plan.by_outcome(RecordOutcome.REFUSED)
    imported_v17 = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported_v17.security_layer.credential_catalog.notify_on_agent_capture is True

    # Default instance omits notify_on_agent_capture from exported changed settings.
    default_path, _default_cfg = _old_instance(tmp_path / "src-default")
    default_export = _export(tmp_path / "src-default", default_path)
    assert "security_layer.credential_catalog.notify_on_agent_capture" not in {
        record.dotted for record in _records(default_export)
    }

    # Explicit false travels with the team under settings v18.
    def disable_capture_notice(config: Any) -> None:
        config.security_layer.credential_catalog.notify_on_agent_capture = False

    path2, _config2 = _old_instance(tmp_path / "src-v18", disable_capture_notice)
    out2 = _export(tmp_path / "src-v18", path2)
    assert {record.dotted: record.value for record in _records(out2)} == {
        "security_layer.credential_catalog.notify_on_agent_capture": False,
    }
    target2 = tmp_path / "to-v18"
    plan2 = _import(out2, target2, dry_run=False)
    assert not plan2.by_outcome(RecordOutcome.REFUSED)
    imported_v18 = GatewayInstanceConfig.load(target2 / "instance_config.yaml")
    assert imported_v18.security_layer.credential_catalog.notify_on_agent_capture is False


def test_version_18_export_upgrades_with_the_default_tool_presentation_and_v19_carries_it(tmp_path: Path) -> None:
    """Settings v19 adds agent.tool_presentation with v18 forward conversion."""

    from runtime_settings.instance_config import GatewayInstanceConfig

    class ExportedAsV18(SettingsSection):
        schema_version = 18

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            record = SettingV1(path=("heartbeat", "enabled"), value=False)
            return SectionExport(records=[record.model_dump(mode="json")])

    path, _config = _old_instance(tmp_path / "src-v18")
    target = tmp_path / "from-v18"
    plan = _import(_export(tmp_path / "src-v18", path, ExportedAsV18()), target, dry_run=False)
    assert not plan.by_outcome(RecordOutcome.REFUSED)
    assert GatewayInstanceConfig.load(target / "instance_config.yaml").agent.tool_presentation == "index_and_scripts"

    def with_index(config: Any) -> None:
        config.agent.tool_presentation = "index"

    path2, _config2 = _old_instance(tmp_path / "src-v19", with_index)
    out2 = _export(tmp_path / "src-v19", path2)
    assert {record.dotted: record.value for record in _records(out2)} == {"agent.tool_presentation": "index"}
    target2 = tmp_path / "to-v19"
    plan2 = _import(out2, target2, dry_run=False)
    assert not plan2.by_outcome(RecordOutcome.REFUSED)
    assert GatewayInstanceConfig.load(target2 / "instance_config.yaml").agent.tool_presentation == "index"


def test_version_19_export_drops_retired_ua_attachments_settings_in_v20(tmp_path: Path) -> None:
    """Settings v20 retires the ua_attachments object-store settings and drops them on import from v19."""

    import yaml

    from runtime_settings.instance_config import GatewayInstanceConfig
    from runtime_settings.interactive_apps import BUILTIN_INTERNAL_WEBSITE_PLUGIN_ID

    class ExportedAsV19WithRetiredAttachments(SettingsSection):
        schema_version = 19

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            records = [
                SettingV1(
                    path=(
                        "interactive_apps",
                        "plugins",
                        BUILTIN_INTERNAL_WEBSITE_PLUGIN_ID,
                        "settings",
                        "attachments",
                        "nats_object_bucket",
                    ),
                    value="ua_attachments",
                ),
                SettingV1(
                    path=(
                        "interactive_apps",
                        "plugins",
                        BUILTIN_INTERNAL_WEBSITE_PLUGIN_ID,
                        "settings",
                        "attachments",
                        "nats_object_ttl_seconds",
                    ),
                    value=604800,
                ),
                SettingV1(
                    path=(
                        "interactive_apps",
                        "plugins",
                        BUILTIN_INTERNAL_WEBSITE_PLUGIN_ID,
                        "settings",
                        "attachments",
                        "nats_object_max_bytes",
                    ),
                    value=10 * 1024 * 1024,
                ),
                SettingV1(
                    path=(
                        "interactive_apps",
                        "plugins",
                        BUILTIN_INTERNAL_WEBSITE_PLUGIN_ID,
                        "settings",
                        "attachments",
                        "remote_copy_enabled",
                    ),
                    value=True,
                ),
                SettingV1(path=("heartbeat", "enabled"), value=False),
            ]
            return SectionExport(records=[record.model_dump(mode="json") for record in records])

    path, _config = _old_instance(tmp_path / "src-v19")
    target = tmp_path / "to-v20"
    plan = _import(_export(tmp_path / "src-v19", path, ExportedAsV19WithRetiredAttachments()), target, dry_run=False)
    assert not plan.by_outcome(RecordOutcome.REFUSED)
    imported = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported.heartbeat.enabled is False

    # Also verify schema version 15 -> 16 migration on instance_config.yaml drops the 4 retired keys.
    cfg_path = target / "instance_config.yaml"
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw_cfg["schema_version"] = 15
    raw_cfg["interactive_apps"]["plugins"][BUILTIN_INTERNAL_WEBSITE_PLUGIN_ID]["settings"]["attachments"].update(
        {
            "nats_object_bucket": "ua_attachments",
            "nats_object_ttl_seconds": 86400,
            "nats_object_max_bytes": 1024 * 1024,
            "remote_copy_enabled": True,
        }
    )
    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")
    from runtime_settings.instance_config import INSTANCE_CONFIG_SCHEMA_VERSION

    migrated = GatewayInstanceConfig.load(cfg_path)
    assert migrated.schema_version == INSTANCE_CONFIG_SCHEMA_VERSION
    att_settings = migrated.interactive_apps.internal_website.attachments
    for retired in (
        "nats_object_bucket",
        "nats_object_ttl_seconds",
        "nats_object_max_bytes",
        "remote_copy_enabled",
    ):
        assert not hasattr(att_settings, retired)


def test_version_20_export_upgrades_with_14_day_schedule_receipt_retention_and_v21_carries_choice(
    tmp_path: Path,
) -> None:
    """Settings v21 lowers agent.schedule_workers.retention_days default from 30 to 14."""

    from runtime_settings.instance_config import GatewayInstanceConfig

    class ExportedAsV20(SettingsSection):
        schema_version = 20

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            record = SettingV1(path=("heartbeat", "enabled"), value=False)
            return SectionExport(records=[record.model_dump(mode="json")])

    path, _config = _old_instance(tmp_path / "src-v20")
    target = tmp_path / "from-v20"
    plan = _import(_export(tmp_path / "src-v20", path, ExportedAsV20()), target, dry_run=False)
    assert not plan.by_outcome(RecordOutcome.REFUSED)
    imported_v20 = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported_v20.agent.schedule_workers.retention_days == 14

    def set_retention_30(config: Any) -> None:
        config.agent.schedule_workers.retention_days = 30

    path2, _config2 = _old_instance(tmp_path / "src-v21", set_retention_30)
    out2 = _export(tmp_path / "src-v21", path2)
    assert {record.dotted: record.value for record in _records(out2)} == {
        "agent.schedule_workers.retention_days": 30,
    }
    target2 = tmp_path / "to-v21"
    plan2 = _import(out2, target2, dry_run=False)
    assert not plan2.by_outcome(RecordOutcome.REFUSED)
    imported_v21 = GatewayInstanceConfig.load(target2 / "instance_config.yaml")
    assert imported_v21.agent.schedule_workers.retention_days == 30


def test_version_21_export_upgrades_with_row_retention_defaults_and_v22_carries_choices(
    tmp_path: Path,
) -> None:
    """Settings v22 adds top-level retention.* settings; v21 exports upgrade cleanly to defaults."""

    from runtime_settings.instance_config import GatewayInstanceConfig

    class ExportedAsV21(SettingsSection):
        schema_version = 21

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            record = SettingV1(path=("heartbeat", "enabled"), value=False)
            return SectionExport(records=[record.model_dump(mode="json")])

    path, _config = _old_instance(tmp_path / "src-v21")
    target = tmp_path / "from-v21"
    plan = _import(_export(tmp_path / "src-v21", path, ExportedAsV21()), target, dry_run=False)
    assert not plan.by_outcome(RecordOutcome.REFUSED)
    imported_v21 = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported_v21.retention.quiet_scheduled_runs_days == 14
    assert imported_v21.retention.audit_history_days == 90
    assert imported_v21.retention.activity_events_days == 45
    assert imported_v21.retention.execution_records_days == 60

    def set_row_retention(config: Any) -> None:
        config.retention.quiet_scheduled_runs_days = 0
        config.retention.audit_history_days = 180
        config.retention.activity_events_days = 30
        config.retention.execution_records_days = 120
        config.agent.schedule_workers.retention_days = 0

    path2, _config2 = _old_instance(tmp_path / "src-v22", set_row_retention)
    out2 = _export(tmp_path / "src-v22", path2)
    assert {record.dotted: record.value for record in _records(out2)} == {
        "retention.quiet_scheduled_runs_days": 0,
        "retention.audit_history_days": 180,
        "retention.activity_events_days": 30,
        "retention.execution_records_days": 120,
        "agent.schedule_workers.retention_days": 0,
    }
    target2 = tmp_path / "to-v22"
    plan2 = _import(out2, target2, dry_run=False)
    assert not plan2.by_outcome(RecordOutcome.REFUSED)
    imported_v22 = GatewayInstanceConfig.load(target2 / "instance_config.yaml")
    assert imported_v22.retention.quiet_scheduled_runs_days == 0
    assert imported_v22.retention.audit_history_days == 180
    assert imported_v22.retention.activity_events_days == 30
    assert imported_v22.retention.execution_records_days == 120
    assert imported_v22.agent.schedule_workers.retention_days == 0


def test_version_22_export_upgrades_with_team_step_gb_default_and_v23_carries_choice(
    tmp_path: Path,
) -> None:
    """Settings v23 adds gateway.storage_warnings.team_step_gb (default 5 GB, 0 off)."""

    from runtime_settings.instance_config import GatewayInstanceConfig

    class ExportedAsV22(SettingsSection):
        schema_version = 22

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            record = SettingV1(path=("gateway", "storage_warnings", "person_step_gb"), value=9)
            return SectionExport(records=[record.model_dump(mode="json")])

    path, _config = _old_instance(tmp_path / "src-v22")
    target = tmp_path / "from-v22"
    plan = _import(_export(tmp_path / "src-v22", path, ExportedAsV22()), target, dry_run=False)
    assert not plan.by_outcome(RecordOutcome.REFUSED)
    imported_v22 = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported_v22.gateway.storage_warnings.person_step_gb == 9
    assert imported_v22.gateway.storage_warnings.team_step_gb == 5

    def set_team_step(config: Any) -> None:
        config.gateway.storage_warnings.team_step_gb = 12

    path2, _config2 = _old_instance(tmp_path / "src-v23", set_team_step)
    out2 = _export(tmp_path / "src-v23", path2)
    assert {record.dotted: record.value for record in _records(out2)} == {
        "gateway.storage_warnings.team_step_gb": 12,
    }
    target2 = tmp_path / "to-v23"
    plan2 = _import(out2, target2, dry_run=False)
    assert not plan2.by_outcome(RecordOutcome.REFUSED)
    imported_v23 = GatewayInstanceConfig.load(target2 / "instance_config.yaml")
    assert imported_v23.gateway.storage_warnings.team_step_gb == 12


def test_version_23_export_upgrades_with_fact_summary_defaults_and_v24_carries_choices(
    tmp_path: Path,
) -> None:
    """Settings v24 adds agent.memory.review.fact_summary_min_chars and fact_summary_max_chars."""

    from runtime_settings.instance_config import GatewayInstanceConfig
    from runtime_settings.agent_types import AgentTypeRuntimeSettings

    class ExportedAsV23(SettingsSection):
        schema_version = 23

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            record = SettingV1(path=("heartbeat", "enabled"), value=False)
            return SectionExport(records=[record.model_dump(mode="json")])

    path, _config = _old_instance(tmp_path / "src-v23")
    target = tmp_path / "from-v23"
    plan = _import(_export(tmp_path / "src-v23", path, ExportedAsV23()), target, dry_run=False)
    assert not plan.by_outcome(RecordOutcome.REFUSED)
    imported_v23 = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported_v23.agent.memory["review"]["fact_summary_min_chars"] == 400
    assert imported_v23.agent.memory["review"]["fact_summary_max_chars"] == 240

    def set_fact_summary_bounds(config: Any) -> None:
        config.agent.memory["review"]["fact_summary_min_chars"] = 1000
        config.agent.memory["review"]["fact_summary_max_chars"] = 300
        config.agent_types["TeamLead"] = AgentTypeRuntimeSettings.model_validate(
            {"agent": {"memory": {"review": {"fact_summary_max_chars": 600}}}}
        )

    path2, _config2 = _old_instance(tmp_path / "src-v24", set_fact_summary_bounds)
    out2 = _export(tmp_path / "src-v24", path2)
    carried = {record.dotted: record.value for record in _records(out2)}
    assert carried["agent.memory.review.fact_summary_min_chars"] == 1000
    assert carried["agent.memory.review.fact_summary_max_chars"] == 300
    assert carried["agent_types"]["TeamLead"]["agent"]["memory"]["review"]["fact_summary_max_chars"] == 600

    target2 = tmp_path / "to-v24"
    plan2 = _import(out2, target2, dry_run=False)
    assert not plan2.by_outcome(RecordOutcome.REFUSED)
    imported_v24 = GatewayInstanceConfig.load(target2 / "instance_config.yaml")
    assert imported_v24.agent.memory["review"]["fact_summary_min_chars"] == 1000
    assert imported_v24.agent.memory["review"]["fact_summary_max_chars"] == 300
    assert imported_v24.agent_types["TeamLead"].agent.memory["review"]["fact_summary_max_chars"] == 600


def test_version_24_export_drops_retired_nats_auth_settings_in_v25(
    tmp_path: Path,
) -> None:
    """Settings v25 drops retired transport.nats_user, transport.nats_password, and transport.credentials_file."""

    from runtime_settings.instance_config import GatewayInstanceConfig

    class ExportedAsV24(SettingsSection):
        schema_version = 24

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            records = [
                SettingV1(path=("heartbeat", "enabled"), value=False),
                SettingV1(path=("transport", "nats_user"), value="legacy-user"),
                SettingV1(path=("transport", "nats_password"), value="legacy-pass"),
                SettingV1(path=("transport", "credentials_file"), value="/run/secrets/nats.creds"),
            ]
            return SectionExport(records=[record.model_dump(mode="json") for record in records])

    path, _config = _old_instance(tmp_path / "src-v24")
    target = tmp_path / "from-v24"
    plan = _import(_export(tmp_path / "src-v24", path, ExportedAsV24()), target, dry_run=False)
    assert not plan.by_outcome(RecordOutcome.REFUSED)
    imported = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported.heartbeat.enabled is False
    saved_transport = yaml.safe_load((target / "instance_config.yaml").read_text())["transport"]
    assert "nats_user" not in saved_transport
    assert "nats_password" not in saved_transport
    assert "credentials_file" not in saved_transport


def test_version_25_export_upgrades_with_allowed_topologies_default_and_v26_carries_choice(
    tmp_path: Path,
) -> None:
    """Settings v26 adds agent.allowed_topologies (default ['hub_and_spoke']); v25 exports take the default."""

    from runtime_settings.instance_config import GatewayInstanceConfig

    class ExportedAsV25(SettingsSection):
        schema_version = 25

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            record = SettingV1(path=("heartbeat", "enabled"), value=False)
            return SectionExport(records=[record.model_dump(mode="json")])

    path, _config = _old_instance(tmp_path / "src-v25")
    target = tmp_path / "from-v25"
    plan = _import(_export(tmp_path / "src-v25", path, ExportedAsV25()), target, dry_run=False)
    assert not plan.by_outcome(RecordOutcome.REFUSED)
    imported_v25 = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported_v25.heartbeat.enabled is False
    assert imported_v25.agent.allowed_topologies == ["hub_and_spoke"]

    def set_allowed_topologies(config: Any) -> None:
        config.agent.allowed_topologies = ["hub_and_spoke", "same_type_peers"]

    path2, _config2 = _old_instance(tmp_path / "src-v26", set_allowed_topologies)
    out2 = _export(tmp_path / "src-v26", path2)
    carried = {record.dotted: record.value for record in _records(out2)}
    assert carried["agent.allowed_topologies"] == ["hub_and_spoke", "same_type_peers"]

    target2 = tmp_path / "to-v26"
    plan2 = _import(out2, target2, dry_run=False)
    assert not plan2.by_outcome(RecordOutcome.REFUSED)
    imported_v26 = GatewayInstanceConfig.load(target2 / "instance_config.yaml")
    assert imported_v26.agent.allowed_topologies == ["hub_and_spoke", "same_type_peers"]


def test_version_27_export_upgrades_with_cutoff_waiting_defaults_and_v28_carries_choice(
    tmp_path: Path,
) -> None:
    """Settings v28 adds cut-off waiting rules (unreachable_overdue_seconds, checkpoint_interval_seconds, cutoff_deadline_action)."""

    from runtime_settings.instance_config import GatewayInstanceConfig

    class ExportedAsV27(SettingsSection):
        schema_version = 27

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            record = SettingV1(path=("heartbeat", "enabled"), value=False)
            return SectionExport(records=[record.model_dump(mode="json")])

    path, _config = _old_instance(tmp_path / "src-v27")
    target = tmp_path / "from-v27"
    plan = _import(_export(tmp_path / "src-v27", path, ExportedAsV27()), target, dry_run=False)
    assert not plan.by_outcome(RecordOutcome.REFUSED)
    imported_v27 = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported_v27.heartbeat.enabled is False
    assert imported_v27.agent.unreachable_overdue_seconds == 86_400
    assert imported_v27.agent.checkpoint_interval_seconds == 300
    assert imported_v27.agent.cutoff_deadline_action == "partial_result"

    def set_cutoff_rules(config: Any) -> None:
        config.agent.unreachable_overdue_seconds = 7_200
        config.agent.checkpoint_interval_seconds = 120
        config.agent.cutoff_deadline_action = "stop"

    path2, _config2 = _old_instance(tmp_path / "src-v28", set_cutoff_rules)
    out2 = _export(tmp_path / "src-v28", path2)
    carried = {record.dotted: record.value for record in _records(out2)}
    assert carried["agent.unreachable_overdue_seconds"] == 7_200
    assert carried["agent.checkpoint_interval_seconds"] == 120
    assert carried["agent.cutoff_deadline_action"] == "stop"

    target2 = tmp_path / "to-v28"
    plan2 = _import(out2, target2, dry_run=False)
    assert not plan2.by_outcome(RecordOutcome.REFUSED)
    imported_v28 = GatewayInstanceConfig.load(target2 / "instance_config.yaml")
    assert imported_v28.agent.unreachable_overdue_seconds == 7_200
    assert imported_v28.agent.checkpoint_interval_seconds == 120
    assert imported_v28.agent.cutoff_deadline_action == "stop"


def test_version_28_export_takes_the_new_page_limit_default_and_v29_carries_choice(tmp_path: Path) -> None:
    """Settings v29 raises the default of agent.knowledge.limits.new_pages_per_work from 10 to 20."""

    from runtime_settings.instance_config import GatewayInstanceConfig

    class ExportedAsV28(SettingsSection):
        schema_version = 28

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            record = SettingV1(path=("heartbeat", "enabled"), value=False)
            return SectionExport(records=[record.model_dump(mode="json")])

    path, _config = _old_instance(tmp_path / "src-v28")
    target = tmp_path / "from-v28"
    plan = _import(_export(tmp_path / "src-v28", path, ExportedAsV28()), target, dry_run=False)
    assert not plan.by_outcome(RecordOutcome.REFUSED)
    assert GatewayInstanceConfig.load(target / "instance_config.yaml").agent.knowledge.limits.new_pages_per_work == 20

    def set_limit(config: Any) -> None:
        config.agent.knowledge.limits.new_pages_per_work = 7

    path2, _config2 = _old_instance(tmp_path / "src-v29", set_limit)
    out2 = _export(tmp_path / "src-v29", path2)
    assert {record.dotted: record.value for record in _records(out2)}["agent.knowledge.limits.new_pages_per_work"] == 7
    target2 = tmp_path / "to-v29"
    plan2 = _import(out2, target2, dry_run=False)
    assert not plan2.by_outcome(RecordOutcome.REFUSED)
    assert GatewayInstanceConfig.load(target2 / "instance_config.yaml").agent.knowledge.limits.new_pages_per_work == 7


def test_v0915_settings_v9_export_keeps_wait_limits_and_backoff_and_v29_takes_defaults(tmp_path: Path) -> None:
    """A 0.9.15 settings/9 export carrying non-default wait limits and worker-pool backoff keeps all four;
    a settings/29 export without backoff keys takes defaults (10.0 / 600.0); settings/30 carries choices."""

    from runtime_settings.instance_config import GatewayInstanceConfig
    from ua_kernel.instance_layout import InstanceLayout
    from ua_kernel.transfer.format import SectionDocumentV1
    from team_transfer.sections import ImportContext, upgrade_records
    from team_transfer.settings import _upgraded_settings, planned_config
    from ua_kernel.team_ids import TeamIds

    v9_records = [
        SettingV1(path=("agent", "max_wait_minutes_without_approval"), value=45).model_dump(mode="json"),
        SettingV1(path=("agent", "max_wait_minutes_with_approval"), value=720).model_dump(mode="json"),
        SettingV1(
            path=("agent", "worker_pools", "start_failure_backoff_seconds"), value=20.0
        ).model_dump(mode="json"),
        SettingV1(
            path=("agent", "worker_pools", "start_failure_max_backoff_seconds"), value=900.0
        ).model_dump(mode="json"),
    ]
    v9_doc = SectionDocumentV1.model_validate(
        {"section": "settings", "schema_version": 9, "records": v9_records}
    )
    upgraded_v9 = upgrade_records(v9_doc, SettingsSection.schema_version)
    assert upgraded_v9 == _upgraded_settings(v9_records)

    class ExportedAsV9From0915(SettingsSection):
        schema_version = 9

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            return SectionExport(records=v9_records)

    path_v9, _ = _old_instance(tmp_path / "src-v9")
    out_v9 = _export(tmp_path / "src-v9", path_v9, ExportedAsV9From0915())
    target_v9 = tmp_path / "from-v9"
    with TransferReader.open(out_v9, PASSPHRASE) as reader:
        ctx = ImportContext(
            reader=reader,
            target_root=target_v9,
            layout=InstanceLayout.at(target_v9),
            versions={"settings": SettingsSection.schema_version},
            team_ids=TeamIds.unchanged(reader.manifest.team_id),
        )
        section_plan = SettingsSection().plan(upgraded_v9, ctx)
        assert not [r for r in section_plan if r.outcome is RecordOutcome.REFUSED]
        planned = planned_config(ctx)
        assert planned.agent.max_wait_minutes_without_approval == 45
        assert planned.agent.max_wait_minutes_with_approval == 720
        assert planned.agent.worker_pools.start_failure_backoff_seconds == 20.0
        assert planned.agent.worker_pools.start_failure_max_backoff_seconds == 900.0

    plan_v9 = _import(out_v9, target_v9, dry_run=False)
    assert not plan_v9.by_outcome(RecordOutcome.REFUSED)
    imported_v9 = GatewayInstanceConfig.load(target_v9 / "instance_config.yaml")
    assert imported_v9.agent.max_wait_minutes_without_approval == 45
    assert imported_v9.agent.max_wait_minutes_with_approval == 720
    assert imported_v9.agent.worker_pools.start_failure_backoff_seconds == 20.0
    assert imported_v9.agent.worker_pools.start_failure_max_backoff_seconds == 900.0

    class ExportedAsV29(SettingsSection):
        schema_version = 29

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            record = SettingV1(path=("heartbeat", "enabled"), value=False)
            return SectionExport(records=[record.model_dump(mode="json")])

    path_v29, _ = _old_instance(tmp_path / "src-v29")
    target_v29 = tmp_path / "from-v29"
    plan_v29 = _import(_export(tmp_path / "src-v29", path_v29, ExportedAsV29()), target_v29, dry_run=False)
    assert not plan_v29.by_outcome(RecordOutcome.REFUSED)
    imported_v29 = GatewayInstanceConfig.load(target_v29 / "instance_config.yaml")
    assert imported_v29.agent.worker_pools.start_failure_backoff_seconds == 10.0
    assert imported_v29.agent.worker_pools.start_failure_max_backoff_seconds == 600.0

    def set_backoff(config: Any) -> None:
        config.agent.worker_pools.start_failure_backoff_seconds = 15.0
        config.agent.worker_pools.start_failure_max_backoff_seconds = 900.0

    path_v30, _ = _old_instance(tmp_path / "src-v30", set_backoff)
    out_v30 = _export(tmp_path / "src-v30", path_v30)
    carried = {record.dotted: record.value for record in _records(out_v30)}
    assert carried["agent.worker_pools.start_failure_backoff_seconds"] == 15.0
    assert carried["agent.worker_pools.start_failure_max_backoff_seconds"] == 900.0
    target_v30 = tmp_path / "to-v30"
    plan_v30 = _import(out_v30, target_v30, dry_run=False)
    assert not plan_v30.by_outcome(RecordOutcome.REFUSED)
    imported_v30 = GatewayInstanceConfig.load(target_v30 / "instance_config.yaml")
    assert imported_v30.agent.worker_pools.start_failure_backoff_seconds == 15.0
    assert imported_v30.agent.worker_pools.start_failure_max_backoff_seconds == 900.0


def test_transport_tls_settings_stay_behind_on_export_and_are_refused_on_import(
    tmp_path: Path,
) -> None:
    """C20: transport.tls.* belongs to each host's local deployment and never transfers."""

    from runtime_settings.instance_config import GatewayInstanceConfig

    def set_tls(config: Any) -> None:
        config.transport.tls.ca_cert_path = "/etc/nats/ca.pem"
        config.transport.tls.client_cert_path = "/etc/nats/client.pem"
        config.transport.tls.client_key_path = "/etc/nats/client.key"
        config.transport.tls.check_hostname = False
        config.heartbeat.enabled = False

    path, _ = _old_instance(tmp_path / "src-tls", set_tls)
    out = _export(tmp_path / "src-tls", path)
    carried = {record.dotted: record.value for record in _records(out)}
    assert carried["heartbeat.enabled"] is False
    assert not any(key.startswith("transport.tls") for key in carried)

    class CraftedWithTls(SettingsSection):
        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            records = [
                SettingV1(path=("transport", "tls", "ca_cert_path"), value="/other-host/ca.pem"),
                SettingV1(path=("transport", "tls", "client_cert_path"), value="/other-host/client.pem"),
                SettingV1(path=("transport", "tls", "client_key_path"), value="/other-host/client.key"),
                SettingV1(path=("transport", "tls", "check_hostname"), value=False),
                SettingV1(path=("heartbeat", "enabled"), value=False),
            ]
            return SectionExport(records=[record.model_dump(mode="json") for record in records])

    crafted_dir = tmp_path / "crafted"
    crafted_dir.mkdir()
    target = tmp_path / "dst-tls"
    plan = _import(_export(crafted_dir, path, CraftedWithTls()), target, dry_run=False)
    outcomes = {record.key: record for record in plan.records}
    for key in (
        "transport.tls.ca_cert_path",
        "transport.tls.client_cert_path",
        "transport.tls.client_key_path",
        "transport.tls.check_hostname",
    ):
        assert outcomes[key].outcome is RecordOutcome.REFUSED
        assert "this instance keeps its own" in outcomes[key].reason
    assert outcomes["heartbeat.enabled"].outcome is RecordOutcome.IMPORT
    imported = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported.transport.tls.ca_cert_path is None
    assert imported.transport.tls.client_cert_path is None
    assert imported.transport.tls.client_key_path is None
    assert imported.transport.tls.check_hostname is True
    assert imported.heartbeat.enabled is False


def test_settings_version_30_imports_cleanly_without_transport_tls(tmp_path: Path) -> None:
    """Group 3: a settings/30 export (pre-transport.tls) imports and keeps the destination's TLS defaults."""

    from runtime_settings.instance_config import GatewayInstanceConfig

    class ExportedAsV30(SettingsSection):
        schema_version = 30

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            records = [
                SettingV1(path=("heartbeat", "enabled"), value=False),
                SettingV1(
                    path=("agent", "worker_pools", "start_failure_backoff_seconds"),
                    value=25.0,
                ),
            ]
            return SectionExport(records=[record.model_dump(mode="json") for record in records])

    path, _ = _old_instance(tmp_path / "src-v30-upgrade")
    target = tmp_path / "dst-v30-upgrade"
    plan = _import(_export(tmp_path / "src-v30-upgrade", path, ExportedAsV30()), target, dry_run=False)
    assert not plan.by_outcome(RecordOutcome.REFUSED)
    imported = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported.heartbeat.enabled is False
    assert imported.agent.worker_pools.start_failure_backoff_seconds == 25.0
    assert imported.transport.tls.ca_cert_path is None
    assert imported.transport.tls.check_hostname is True


def test_version_31_export_takes_activity_collector_telemetry_defaults_and_v32_carries_choices(
    tmp_path: Path,
) -> None:
    """C67: Settings v32 adds activity_collector preview/OTLP fields; v31 exports take defaults and v32 carries choices."""

    from runtime_settings.instance_config import GatewayInstanceConfig

    class ExportedAsV31(SettingsSection):
        schema_version = 31

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            record = SettingV1(path=("heartbeat", "enabled"), value=False)
            return SectionExport(records=[record.model_dump(mode="json")])

    path_v31, _ = _old_instance(tmp_path / "src-v31-telemetry")
    target_v31 = tmp_path / "from-v31-telemetry"
    plan_v31 = _import(
        _export(tmp_path / "src-v31-telemetry", path_v31, ExportedAsV31()),
        target_v31,
        dry_run=False,
    )
    assert not plan_v31.by_outcome(RecordOutcome.REFUSED)
    imported_v31 = GatewayInstanceConfig.load(target_v31 / "instance_config.yaml")
    assert imported_v31.activity_collector.preview_max_chars == 512
    assert imported_v31.activity_collector.debug_preview_enabled is False
    assert imported_v31.activity_collector.debug_preview_max_chars == 4096
    assert imported_v31.activity_collector.otlp_ingest_enabled is True

    def set_telemetry(config: Any) -> None:
        config.activity_collector.preview_max_chars = 1024
        config.activity_collector.debug_preview_enabled = True
        config.activity_collector.debug_preview_max_chars = 2048
        config.activity_collector.otlp_ingest_enabled = False

    path_v32, _ = _old_instance(tmp_path / "src-v32-telemetry", set_telemetry)
    out_v32 = _export(tmp_path / "src-v32-telemetry", path_v32)
    carried = {record.dotted: record.value for record in _records(out_v32)}
    assert carried["activity_collector.preview_max_chars"] == 1024
    assert carried["activity_collector.debug_preview_enabled"] is True
    assert carried["activity_collector.debug_preview_max_chars"] == 2048
    assert carried["activity_collector.otlp_ingest_enabled"] is False

    target_v32 = tmp_path / "to-v32-telemetry"
    plan_v32 = _import(out_v32, target_v32, dry_run=False)
    assert not plan_v32.by_outcome(RecordOutcome.REFUSED)
    imported_v32 = GatewayInstanceConfig.load(target_v32 / "instance_config.yaml")
    assert imported_v32.activity_collector.preview_max_chars == 1024
    assert imported_v32.activity_collector.debug_preview_enabled is True
    assert imported_v32.activity_collector.debug_preview_max_chars == 2048
    assert imported_v32.activity_collector.otlp_ingest_enabled is False


def test_version_32_export_drops_retired_mcp_legacy_sse_and_config_upgrade_retires_it(
    tmp_path: Path,
) -> None:
    """Settings v33 and config schema upgrades drop retired mcp.legacy_sse while current versions refuse it."""

    from config_loader import CONFIG_SCHEMA_VERSION, _migrate_config_dict
    from runtime_settings.instance_config import (
        INSTANCE_CONFIG_SCHEMA_VERSION,
        GatewayInstanceConfig,
        _migrate_instance_config_dict,
    )

    class ExportedAsV32(SettingsSection):
        schema_version = 32

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            records = [
                SettingV1(path=("heartbeat", "enabled"), value=False),
                SettingV1(path=("mcp", "legacy_sse", "enabled"), value=True),
                SettingV1(path=("mcp", "legacy_sse", "removal_target_date"), value="2026-11-12"),
            ]
            return SectionExport(records=[record.model_dump(mode="json") for record in records])

    path_v32, _ = _old_instance(tmp_path / "src-v32-legacy-sse")
    target = tmp_path / "from-v32-legacy-sse"
    plan = _import(
        _export(tmp_path / "src-v32-legacy-sse", path_v32, ExportedAsV32()),
        target,
        dry_run=False,
    )
    assert not plan.by_outcome(RecordOutcome.REFUSED)
    imported = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported.heartbeat.enabled is False

    for migrate, old_version, current_version in (
        (_migrate_config_dict, 15, CONFIG_SCHEMA_VERSION),
        (_migrate_instance_config_dict, 17, INSTANCE_CONFIG_SCHEMA_VERSION),
    ):
        upgraded, steps = migrate(
            {
                "schema_version": old_version,
                "mcp": {"enabled": True, "legacy_sse": {"enabled": True, "removal_target_date": "2026-11-12"}},
            },
            source_path=tmp_path / "settings.yaml",
        )
        assert upgraded["schema_version"] == current_version
        assert upgraded["mcp"] == {"enabled": True}
        assert any("mcp.legacy_sse removed" in step for step in steps)

    with pytest.raises(ValueError, match="mcp.legacy_sse has been removed"):
        _migrate_config_dict(
            {"schema_version": CONFIG_SCHEMA_VERSION, "mcp": {"legacy_sse": {"enabled": False}}},
            source_path=tmp_path / "config.yaml",
        )
    with pytest.raises(ValueError, match="mcp.legacy_sse has been removed"):
        GatewayInstanceConfig.model_validate(
            {
                **GatewayInstanceConfig.create(
                    instance_name="refuse-legacy-sse",
                    instance_root=str(tmp_path / "refuse"),
                    team_id="team_refuse",
                    timezone="UTC",
                ).to_yaml_dict(),
                "mcp": {"legacy_sse": {"enabled": False}},
            }
        )


def test_settings_v34_carries_inbox_muted_notice_kinds_and_v33_defaults_empty(
    tmp_path: Path,
) -> None:
    """Settings v34 carries gateway.inbox_muted_notice_kinds; v33 exports default to []."""

    from runtime_settings.instance_config import GatewayInstanceConfig

    class ExportedAsV33(SettingsSection):
        schema_version = 33

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            records = [SettingV1(path=("heartbeat", "enabled"), value=False)]
            return SectionExport(records=[record.model_dump(mode="json") for record in records])

    path_v33, _ = _old_instance(tmp_path / "src-v33")
    target_v33 = tmp_path / "from-v33"
    plan_v33 = _import(
        _export(tmp_path / "src-v33", path_v33, ExportedAsV33()),
        target_v33,
        dry_run=False,
    )
    assert not plan_v33.by_outcome(RecordOutcome.REFUSED)
    imported_v33 = GatewayInstanceConfig.load(target_v33 / "instance_config.yaml")
    assert imported_v33.gateway.inbox_muted_notice_kinds == []

    path_v34, cfg_v34 = _old_instance(tmp_path / "src-v34")
    cfg_v34.gateway.inbox_muted_notice_kinds = ["queued_message_expiring", "storage_usage"]
    cfg_v34.save(path_v34)
    target_v34 = tmp_path / "from-v34"
    plan_v34 = _import(
        _export(tmp_path / "src-v34", path_v34, SettingsSection()),
        target_v34,
        dry_run=False,
    )
    assert not plan_v34.by_outcome(RecordOutcome.REFUSED)
    imported_v34 = GatewayInstanceConfig.load(target_v34 / "instance_config.yaml")
    assert imported_v34.gateway.inbox_muted_notice_kinds == [
        "queued_message_expiring",
        "storage_usage",
    ]


def test_settings_v35_carries_prompt_caching_and_upgrades_leave_defaults_unwritten(
    tmp_path: Path,
) -> None:
    """Settings v35 carries llm.prompt_caching; v34/v16/v18 upgrades do not freeze defaults."""

    import yaml
    from config_loader import (
        CONFIG_SCHEMA_VERSION,
        _migrate_config_dict,
        build_runtime_config_from_instance_config,
        load_config,
        resolve_agent_type_settings,
    )
    from runtime_settings.agent_types import AgentTypeRuntimeSettings
    from runtime_settings.instance_config import (
        INSTANCE_CONFIG_SCHEMA_VERSION,
        GatewayInstanceConfig,
        _migrate_instance_config_dict,
    )
    from runtime_settings.models import (
        AgentTypeLLMOverrideSettings,
        PromptCachingOverrideSettings,
    )

    # 1. Pure version bump on config.yaml (16 -> 17) and instance_config.yaml (18 -> 19)
    #    must not inject llm.prompt_caching into upgraded files.
    upgraded_cfg, cfg_steps = _migrate_config_dict(
        {"schema_version": 16, "llm": {"provider": "anthropic"}},
        source_path=tmp_path / "config.yaml",
    )
    assert upgraded_cfg["schema_version"] == CONFIG_SCHEMA_VERSION
    assert "prompt_caching" not in upgraded_cfg["llm"]
    assert any("16 -> 17" in step for step in cfg_steps)

    upgraded_inst, inst_steps = _migrate_instance_config_dict(
        {"schema_version": 18, "llm": {"provider": "anthropic"}},
        source_path=tmp_path / "instance_config.yaml",
    )
    assert upgraded_inst["schema_version"] == INSTANCE_CONFIG_SCHEMA_VERSION
    assert "prompt_caching" not in upgraded_inst["llm"]
    assert any("18 -> 19" in step for step in inst_steps)

    # Loading a v16 config.yaml yields the current model defaults dynamically.
    v16_path = tmp_path / "v16.yaml"
    v16_path.write_text(
        yaml.safe_dump({"schema_version": 16, "llm": {"provider": "anthropic"}}),
        encoding="utf-8",
    )
    v16_resolved = resolve_agent_type_settings(
        load_config(str(v16_path), search_default_paths=False), "TeamArchitect"
    )
    assert v16_resolved["prompt_caching"] == {
        "enabled": True,
        "strategy": "auto",
        "ttl": "auto",
        "upkeep_reasoning_effort": "low",
    }

    # Loading a v18 instance_config.yaml yields the current model defaults dynamically.
    v18_root = tmp_path / "v18-inst"
    v18_cfg = GatewayInstanceConfig.create(
        instance_name="v18-inst",
        instance_root=str(v18_root),
        team_id="team_v18",
        timezone="UTC",
    ).to_yaml_dict()
    v18_cfg["schema_version"] = 18
    v18_cfg["llm"].pop("prompt_caching", None)
    v18_inst_path = v18_root / "instance_config.yaml"
    v18_inst_path.parent.mkdir(parents=True, exist_ok=True)
    v18_inst_path.write_text(yaml.safe_dump(v18_cfg), encoding="utf-8")
    loaded_v18 = GatewayInstanceConfig.load(v18_inst_path)
    assert loaded_v18.llm.prompt_caching.model_dump() == {
        "enabled": True,
        "strategy": "auto",
        "ttl": "auto",
        "upkeep_reasoning_effort": "low",
    }

    # 2. Settings v34 export imports cleanly with default llm.prompt_caching.
    class ExportedAsV34(SettingsSection):
        schema_version = 34

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            records = [SettingV1(path=("heartbeat", "enabled"), value=False)]
            return SectionExport(records=[record.model_dump(mode="json") for record in records])

    path_v34, _ = _old_instance(tmp_path / "src-v34-pc")
    target_v34 = tmp_path / "from-v34-pc"
    plan_v34 = _import(
        _export(tmp_path / "src-v34-pc", path_v34, ExportedAsV34()),
        target_v34,
        dry_run=False,
    )
    assert not plan_v34.by_outcome(RecordOutcome.REFUSED)
    imported_v34 = GatewayInstanceConfig.load(target_v34 / "instance_config.yaml")
    assert imported_v34.llm.prompt_caching.model_dump() == {
        "enabled": True,
        "strategy": "auto",
        "ttl": "auto",
        "upkeep_reasoning_effort": "low",
    }

    # 3. Settings v35 carries explicit choices including upkeep_reasoning_effort="off"
    #    and partial per-agent-type overrides without overwriting inherited fields.
    path_v35, cfg_v35 = _old_instance(tmp_path / "src-v35-pc")
    cfg_v35.llm.prompt_caching.enabled = True
    cfg_v35.llm.prompt_caching.strategy = "anthropic"
    cfg_v35.llm.prompt_caching.ttl = "5m"
    cfg_v35.llm.prompt_caching.upkeep_reasoning_effort = "medium"
    cfg_v35.agent_types["TeamArchitect"] = AgentTypeRuntimeSettings(
        llm=AgentTypeLLMOverrideSettings(
            prompt_caching=PromptCachingOverrideSettings(ttl="1h", upkeep_reasoning_effort="")
        )
    )
    cfg_v35.agent_types["WebResearchAgent"] = AgentTypeRuntimeSettings(
        llm=AgentTypeLLMOverrideSettings(
            prompt_caching=PromptCachingOverrideSettings(upkeep_reasoning_effort="off")
        )
    )
    cfg_v35.save(path_v35)

    reloaded_v35 = GatewayInstanceConfig.load(path_v35)
    reloaded_runtime = build_runtime_config_from_instance_config(reloaded_v35)
    assert resolve_agent_type_settings(reloaded_runtime, "WebResearchAgent")[
        "prompt_caching"
    ] == {
        "enabled": True,
        "strategy": "anthropic",
        "ttl": "5m",
        "upkeep_reasoning_effort": "off",
    }
    assert resolve_agent_type_settings(reloaded_runtime, "TeamArchitect")[
        "prompt_caching"
    ] == {
        "enabled": True,
        "strategy": "anthropic",
        "ttl": "1h",
        "upkeep_reasoning_effort": "medium",
    }

    target_v35 = tmp_path / "from-v35-pc"
    plan_v35 = _import(
        _export(tmp_path / "src-v35-pc", path_v35, SettingsSection()),
        target_v35,
        dry_run=False,
    )
    assert not plan_v35.by_outcome(RecordOutcome.REFUSED)
    imported_v35 = GatewayInstanceConfig.load(target_v35 / "instance_config.yaml")
    assert imported_v35.llm.prompt_caching.model_dump() == {
        "enabled": True,
        "strategy": "anthropic",
        "ttl": "5m",
        "upkeep_reasoning_effort": "medium",
    }
    runtime_cfg = build_runtime_config_from_instance_config(imported_v35)
    lead_resolved = resolve_agent_type_settings(runtime_cfg, "TeamArchitect")
    assert lead_resolved["prompt_caching"] == {
        "enabled": True,
        "strategy": "anthropic",
        "ttl": "1h",
        "upkeep_reasoning_effort": "medium",
    }
    worker_resolved = resolve_agent_type_settings(runtime_cfg, "WebResearchAgent")
    assert worker_resolved["prompt_caching"] == {
        "enabled": True,
        "strategy": "anthropic",
        "ttl": "5m",
        "upkeep_reasoning_effort": "off",
    }


def test_config_example_and_onboarding_propagate_prompt_caching(tmp_path: Path) -> None:
    """config.example.yaml documents llm.prompt_caching and onboarding propagates it."""

    from assistant_gateway.onboarding_engine import (
        apply_onboarding_template,
        load_base_onboarding_template,
    )
    from config_loader import CONFIG_SCHEMA_VERSION, load_config, resolve_agent_type_settings
    from runtime_settings.instance_config import GatewayInstanceConfig

    example_path = Path(__file__).resolve().parents[1] / "config.example.yaml"
    cfg = load_config(str(example_path), search_default_paths=False)
    assert cfg.get("schema_version") == CONFIG_SCHEMA_VERSION
    resolved = resolve_agent_type_settings(cfg, "TeamArchitect")
    assert resolved["prompt_caching"] == {
        "enabled": True,
        "strategy": "auto",
        "ttl": "auto",
        "upkeep_reasoning_effort": "low",
    }

    custom_base = tmp_path / "base.yaml"
    custom_base.write_text(
        f"""schema_version: {CONFIG_SCHEMA_VERSION}
llm:
  prompt_caching:
    enabled: false
    strategy: anthropic
    ttl: "5m"
    upkeep_reasoning_effort: medium
""",
        encoding="utf-8",
    )
    template = load_base_onboarding_template(custom_base)
    inst = GatewayInstanceConfig.create(
        instance_name="pc-onboard",
        instance_root=str(tmp_path / "inst"),
        team_id="team_pc",
        timezone="UTC",
    )
    apply_onboarding_template(inst, template)
    assert inst.llm.prompt_caching.model_dump() == {
        "enabled": False,
        "strategy": "anthropic",
        "ttl": "5m",
        "upkeep_reasoning_effort": "medium",
    }


def test_thread_window_retirement_and_watermark_compaction_upgrades_and_transfer(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v17->18 config, v19->20 instance_config, and v35->36 transfer drop retired thread_window keys and migrate defaults."""

    import logging

    from config_loader import (
        CONFIG_SCHEMA_VERSION,
        _migrate_config_dict,
        build_runtime_config_from_instance_config,
        load_config,
        resolve_agent_type_settings,
    )
    from runtime_settings.instance_config import (
        GatewayInstanceConfig,
        INSTANCE_CONFIG_SCHEMA_VERSION,
        _migrate_instance_config_dict,
    )
    from team_transfer.sections import upgrade_records
    from ua_kernel.transfer.format import SectionDocumentV1

    # 1. Upgrading a v17 config.yaml with retired thread_window keys and legacy compaction defaults
    # drops the retired keys, converts max_turns_to_load=100 -> None, upgrades unmodified legacy
    # heuristic defaults -> llm_summarizing + max_recent_turns=None, and preserves explicit overrides.
    legacy_cfg = {
        "schema_version": 17,
        "agent": {
            "context_engine": {
                "thread_window": {
                    "recent_full_turns": 4,
                    "per_turn_summary_max_tokens": 400,
                    "max_turns_to_load": 100,
                    "omitted_notice_enabled": True,
                }
            },
            "conversation_compactor": {
                "type": "heuristic_sliding_window",
                "options": {
                    "trigger_ratio": 0.75,
                    "target_ratio": 0.50,
                    "min_recent_turns": 3,
                    "max_recent_turns": 8,
                },
            },
        },
        "agent_types": {
            "WorkerA": {
                "context_engine": {
                    "thread_window": {
                        "recent_full_turns": 2,
                        "max_turns_to_load": 40,
                    }
                },
                "conversation_compactor": {
                    "type": "heuristic_sliding_window",
                    "options": {
                        "trigger_ratio": 0.75,
                        "target_ratio": 0.50,
                        "min_recent_turns": 3,
                        "max_recent_turns": 4,
                    },
                },
            },
            "WorkerNoop": {
                "conversation_compactor": {
                    "type": "noop",
                    "options": {"max_recent_turns": 8},
                }
            },
            "Coder": {
                "agent": {
                    "conversation_compactor": {
                        "type": "heuristic_sliding_window",
                    }
                }
            },
        },
    }
    upgraded_cfg, cfg_steps = _migrate_config_dict(legacy_cfg, source_path=tmp_path / "config.yaml")
    assert upgraded_cfg["schema_version"] == CONFIG_SCHEMA_VERSION
    assert any("17 -> 18" in step for step in cfg_steps)
    tw = upgraded_cfg["agent"]["context_engine"]["thread_window"]
    assert "recent_full_turns" not in tw
    assert "per_turn_summary_max_tokens" not in tw
    assert tw["max_turns_to_load"] is None
    assert upgraded_cfg["agent"]["conversation_compactor"]["type"] == "llm_summarizing"
    assert upgraded_cfg["agent"]["conversation_compactor"]["options"]["max_recent_turns"] is None

    # Explicit per-agent-type custom values (including type-only heuristic_sliding_window) are preserved.
    worker_a = upgraded_cfg["agent_types"]["WorkerA"]
    assert "recent_full_turns" not in worker_a["context_engine"]["thread_window"]
    assert worker_a["context_engine"]["thread_window"]["max_turns_to_load"] == 40
    assert worker_a["conversation_compactor"]["type"] == "heuristic_sliding_window"
    assert worker_a["conversation_compactor"]["options"]["max_recent_turns"] == 4
    assert upgraded_cfg["agent_types"]["WorkerNoop"]["conversation_compactor"]["type"] == "noop"
    assert upgraded_cfg["agent_types"]["Coder"]["agent"]["conversation_compactor"]["type"] == "heuristic_sliding_window"

    # 2. Current-schema configs still declaring retired thread_window keys fail closed.
    with pytest.raises(ValueError, match="recent_full_turns"):
        _migrate_config_dict(
            {
                "schema_version": CONFIG_SCHEMA_VERSION,
                "agent": {"context_engine": {"thread_window": {"recent_full_turns": 4}}},
            },
            source_path=tmp_path / "bad.yaml",
        )
    with pytest.raises(ValueError, match="per_turn_summary_max_tokens"):
        GatewayInstanceConfig.model_validate(
            {
                "schema_version": INSTANCE_CONFIG_SCHEMA_VERSION,
                "instance_name": "bad-tw",
                "instance_root": str(tmp_path / "bad-tw"),
                "team_id": "team_bad",
                "agent": {
                    "context_engine": {
                        "thread_window": {"per_turn_summary_max_tokens": 400}
                    }
                },
            }
        )

    # 3. Upgrading v19 instance_config.yaml -> v20 migrates cleanly and projects new options.
    inst_v19 = GatewayInstanceConfig.create(
        instance_name="upg-v19",
        instance_root=str(tmp_path / "upg-v19"),
        team_id="team_upg19",
        timezone="UTC",
    ).model_dump(mode="json")
    inst_v19["schema_version"] = 19
    inst_v19["agent"]["context_engine"]["thread_window"]["recent_full_turns"] = 4
    inst_v19["agent"]["context_engine"]["thread_window"]["per_turn_summary_max_tokens"] = 400
    inst_v19["agent"]["context_engine"]["thread_window"]["max_turns_to_load"] = 100
    inst_v19["agent"]["conversation_compactor"] = {
        "type": "heuristic_sliding_window",
        "options": {
            "trigger_ratio": 0.75,
            "target_ratio": 0.50,
            "min_recent_turns": 3,
            "max_recent_turns": 8,
        },
    }
    upgraded_inst, inst_steps = _migrate_instance_config_dict(
        inst_v19, source_path=tmp_path / "instance_config.yaml"
    )
    assert upgraded_inst["schema_version"] == INSTANCE_CONFIG_SCHEMA_VERSION
    assert any("19 -> 20" in step for step in inst_steps)
    validated_inst = GatewayInstanceConfig.model_validate(upgraded_inst)
    runtime_cfg = build_runtime_config_from_instance_config(validated_inst)
    resolved = resolve_agent_type_settings(runtime_cfg, "TeamArchitect")
    assert resolved["conversation_compactor_type"] == "llm_summarizing"
    assert resolved["context_compaction_max_recent_turns"] is None
    assert resolved["context_compaction_workload_profile"] == "chat"
    assert resolved["context_compaction_warm_compaction_enabled"] is True
    assert resolved["context_compaction_timeout_seconds"] == 45.0
    assert resolved["context_engine"]["thread_window"]["max_turns_to_load"] is None
    assert "recent_full_turns" not in resolved["context_engine"]["thread_window"]

    # 4. Team-transfer v35 -> v36 drops retired thread_window records and roundtrips new watermark options.
    upgraded_records = upgrade_records(
        SectionDocumentV1(
            section=SettingsSection.name,
            schema_version=35,
            records=[
                {"path": ["agent", "context_engine", "thread_window", "recent_full_turns"], "value": 4},
                {"path": ["agent", "context_engine", "thread_window", "per_turn_summary_max_tokens"], "value": 400},
                {"path": ["agent_types", "WorkerA", "context_engine", "thread_window", "recent_full_turns"], "value": 2},
                {"path": ["agent", "conversation_compactor", "options", "workload_profile"], "value": "coding"},
            ],
        ),
        SettingsSection.schema_version,
    )
    paths = [tuple(r["path"]) for r in upgraded_records]
    assert ("agent", "context_engine", "thread_window", "recent_full_turns") not in paths
    assert ("agent", "context_engine", "thread_window", "per_turn_summary_max_tokens") not in paths
    assert ("agent_types", "WorkerA", "context_engine", "thread_window", "recent_full_turns") not in paths
    assert ("agent", "conversation_compactor", "options", "workload_profile") in paths

    # 5. Setting CONVERSATION_COMPACTOR_TYPE=heuristic_sliding_window emits a clear warning,
    # and CONTEXT_COMPACTION_* env vars override config.example.yaml options cleanly.
    example_path = Path(__file__).resolve().parents[1] / "config.example.yaml"
    monkeypatch.setenv("CONVERSATION_COMPACTOR_TYPE", "heuristic_sliding_window")
    monkeypatch.setenv("CONTEXT_COMPACTION_TIMEOUT_SECONDS", "5")
    monkeypatch.setenv("CONTEXT_COMPACTION_MAX_ACTIVE_HISTORY_TOKENS", "9999")
    monkeypatch.setenv("CONTEXT_COMPACTION_WORKLOAD_PROFILE", "coding")
    monkeypatch.setenv("CONTEXT_COMPACTION_WARM_COMPACTION_ENABLED", "false")
    monkeypatch.setenv("CONTEXT_COMPACTION_MAX_RECENT_TURNS", "12")
    with caplog.at_level(logging.WARNING):
        env_cfg = load_config(str(example_path), search_default_paths=False)
    resolved_env = resolve_agent_type_settings(env_cfg, "TeamArchitect")
    assert resolved_env["conversation_compactor_type"] == "heuristic_sliding_window"
    assert resolved_env["context_compaction_timeout_seconds"] == 5.0
    assert resolved_env["context_compaction_max_active_history_tokens"] == 9999
    assert resolved_env["context_compaction_workload_profile"] == "coding"
    assert resolved_env["context_compaction_warm_compaction_enabled"] is False
    assert resolved_env["context_compaction_max_recent_turns"] == 12
    assert any("event=compactor_env_override_heuristic" in rec.getMessage() for rec in caplog.records)

    # 6. Invalid compaction profile or numeric option ranges fail closed naming the setting.
    for bad_option, bad_val, expected_name in [
        ("workload_profile", "codding", "workload_profile"),
        ("compaction_timeout_seconds", -1, "compaction_timeout_seconds"),
        ("max_active_history_tokens", "abc", "max_active_history_tokens"),
        ("min_batch_turns", 0, "min_batch_turns"),
    ]:
        with pytest.raises(ValueError, match=expected_name):
            GatewayInstanceConfig.model_validate(
                {
                    "schema_version": INSTANCE_CONFIG_SCHEMA_VERSION,
                    "instance_name": "bad-comp",
                    "instance_root": str(tmp_path / "bad-comp"),
                    "team_id": "team_bad_comp",
                    "agent": {
                        "conversation_compactor": {
                            "type": "llm_summarizing",
                            "options": {bad_option: bad_val},
                        }
                    },
                }
            )

    # 7. Earlier-release compactor settings (short type names, trigger_turn_count=0,
    # trigger_message_count=0, trigger_ratio > 1, string integers) still load cleanly
    # from both v17 config.yaml and v19 instance_config.yaml and via env vars.
    for short_type, expected_canonical in [
        ("none", "noop"),
        ("heuristic", "heuristic_sliding_window"),
        ("llm", "llm_summarizing"),
        ("llm_backed", "llm_summarizing"),
    ]:
        v17_yaml = tmp_path / f"legacy_{short_type}.yaml"
        v17_yaml.write_text(
            f"""schema_version: 17
agent:
  conversation_compactor:
    type: {short_type}
    options:
      trigger_ratio: 1.5
      max_recent_turns: "12"
      trigger_turn_count: 0
      trigger_message_count: 0
""",
            encoding="utf-8",
        )
        for env_key in (
            "CONVERSATION_COMPACTOR_TYPE",
            "CONTEXT_COMPACTION_TIMEOUT_SECONDS",
            "CONTEXT_COMPACTION_MAX_ACTIVE_HISTORY_TOKENS",
            "CONTEXT_COMPACTION_WORKLOAD_PROFILE",
            "CONTEXT_COMPACTION_WARM_COMPACTION_ENABLED",
            "CONTEXT_COMPACTION_MAX_RECENT_TURNS",
            "CONTEXT_COMPACTION_TRIGGER_TURN_COUNT",
        ):
            monkeypatch.delenv(env_key, raising=False)
        loaded_v17 = load_config(str(v17_yaml), search_default_paths=False)
        res_v17 = resolve_agent_type_settings(loaded_v17, "TeamArchitect")
        assert res_v17["conversation_compactor_type"] == expected_canonical
        assert res_v17["context_compaction_trigger_ratio"] == 1.0
        assert res_v17["context_compaction_max_recent_turns"] == 12
        assert res_v17["context_compaction_trigger_turn_count"] is None
        assert res_v17["context_compaction_trigger_message_count"] is None

        inst_legacy = GatewayInstanceConfig.create(
            instance_name=f"leg-{short_type}",
            instance_root=str(tmp_path / f"leg-{short_type}"),
            team_id="team_leg",
            timezone="UTC",
        ).model_dump(mode="json")
        inst_legacy["schema_version"] = 19
        inst_legacy["agent"]["conversation_compactor"] = {
            "type": short_type,
            "options": {
                "trigger_ratio": 1.5,
                "max_recent_turns": "12",
                "trigger_turn_count": 0,
                "trigger_message_count": 0,
            },
        }
        inst_legacy["agent_types"] = {
            "WorkerLeg": {
                "agent": {
                    "conversation_compactor": {
                        "type": short_type,
                        "options": {"trigger_turn_count": 0},
                    }
                }
            }
        }
        migrated_leg, _ = _migrate_instance_config_dict(
            inst_legacy, source_path=tmp_path / f"inst_{short_type}.yaml"
        )
        validated_leg = GatewayInstanceConfig.model_validate(migrated_leg)
        assert validated_leg.agent.conversation_compactor["type"] == expected_canonical
        assert validated_leg.agent.conversation_compactor["options"]["trigger_ratio"] == 1.0
        assert validated_leg.agent.conversation_compactor["options"]["max_recent_turns"] == 12
        assert validated_leg.agent.conversation_compactor["options"]["trigger_turn_count"] is None
        assert validated_leg.agent_types["WorkerLeg"].agent.conversation_compactor["type"] == expected_canonical

    monkeypatch.setenv("CONVERSATION_COMPACTOR_TYPE", "none")
    monkeypatch.setenv("CONTEXT_COMPACTION_TRIGGER_TURN_COUNT", "0")
    env_none_cfg = load_config(str(example_path), search_default_paths=False)
    res_env_none = resolve_agent_type_settings(env_none_cfg, "TeamArchitect")
    assert res_env_none["conversation_compactor_type"] == "noop"
    assert res_env_none["context_compaction_trigger_turn_count"] is None


def test_version_36_export_takes_knowledge_catalog_defaults_and_v37_carries_choices(
    tmp_path: Path,
) -> None:
    """Settings v37 adds agent.knowledge.catalog; v36 exports take defaults and v37 carries explicit choices."""
    from runtime_settings.instance_config import GatewayInstanceConfig

    class ExportedAsV36(SettingsSection):
        schema_version = 36

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            record = SettingV1(path=("heartbeat", "enabled"), value=False)
            return SectionExport(records=[record.model_dump(mode="json")])

    path_v36, _ = _old_instance(tmp_path / "src-v36-catalog")
    target_v36 = tmp_path / "from-v36-catalog"
    plan_v36 = _import(
        _export(tmp_path / "src-v36-catalog", path_v36, ExportedAsV36()),
        target_v36,
        dry_run=False,
    )
    assert not plan_v36.by_outcome(RecordOutcome.REFUSED)
    imported_v36 = GatewayInstanceConfig.load(target_v36 / "instance_config.yaml")
    assert imported_v36.agent.knowledge.catalog.enabled is True
    assert imported_v36.agent.knowledge.catalog.token_budget == 4000
    assert imported_v36.agent.knowledge.catalog.max_expanded_pages == 120
    assert imported_v36.agent.knowledge.catalog.max_summary_chars == 140

    def _custom_catalog(cfg: Any) -> None:
        cfg.agent.knowledge.catalog.enabled = False
        cfg.agent.knowledge.catalog.token_budget = 2500
        cfg.agent.knowledge.catalog.max_expanded_pages = 60
        cfg.agent.knowledge.catalog.max_summary_chars = 90

    path_v37, _ = _old_instance(tmp_path / "src-v37-catalog", _custom_catalog)
    target_v37 = tmp_path / "from-v37-catalog"
    plan_v37 = _import(
        _export(tmp_path / "src-v37-catalog", path_v37),
        target_v37,
        dry_run=False,
    )
    assert not plan_v37.by_outcome(RecordOutcome.REFUSED)
    imported_v37 = GatewayInstanceConfig.load(target_v37 / "instance_config.yaml")
    assert imported_v37.agent.knowledge.catalog.enabled is False
    assert imported_v37.agent.knowledge.catalog.token_budget == 2500
    assert imported_v37.agent.knowledge.catalog.max_expanded_pages == 60
    assert imported_v37.agent.knowledge.catalog.max_summary_chars == 90

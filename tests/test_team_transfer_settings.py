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
from team_transfer.sections import ExportSource, RecordOutcome, SectionExport, SectionFiles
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
    """0.11.x refuses to auto-migrate or export a 0.9 instance directly; operators must upgrade through v0.10.0 first."""

    from runtime_settings.instance_config import (
        UnsupportedUpgradeVersionError,
        migrate_instance_config_file,
    )
    from tests.pinned_memory_support import zero_nine_instance

    path = zero_nine_instance(tmp_path, "alpha", "team_a")
    before = path.read_text(encoding="utf-8")
    with pytest.raises(UnsupportedUpgradeVersionError, match="Run upgrades in order"):
        if upgraded_first:
            migrate_instance_config_file(path)
        else:
            _export(tmp_path, path)
    assert path.read_text(encoding="utf-8") == before


def test_current_settings_round_trip_preserves_010_runtime_choices(tmp_path: Path) -> None:
    """Current settings exports carry customized 0.10 runtime choices cleanly end-to-end."""

    from runtime_settings.agent_types import AgentTypeRuntimeSettings
    from runtime_settings.instance_config import GatewayInstanceConfig

    def customize(config: Any) -> None:
        config.agent.blob_retention_days = 14
        config.transport.queues.max_bytes.blobs = 256 * MIB
        config.agent.max_wait_minutes_without_approval = 5
        config.agent.max_wait_minutes_with_approval = 10
        config.security_layer.credential_catalog.notify_on_agent_capture = False
        config.agent.tool_presentation = "index"
        config.agent.schedule_workers.retention_days = 0
        config.retention.quiet_scheduled_runs_days = 0
        config.retention.audit_history_days = 180
        config.retention.activity_events_days = 30
        config.retention.execution_records_days = 120
        config.gateway.storage_warnings.team_step_gb = 12
        config.agent.memory["review"]["fact_summary_min_chars"] = 1000
        config.agent.memory["review"]["fact_summary_max_chars"] = 300
        config.agent_types["TeamLead"] = AgentTypeRuntimeSettings.model_validate(
            {"agent": {"memory": {"review": {"fact_summary_max_chars": 600}}}}
        )
        config.agent.allowed_topologies = ["hub_and_spoke", "same_type_peers"]
        config.agent.unreachable_overdue_seconds = 7_200
        config.agent.checkpoint_interval_seconds = 120
        config.agent.cutoff_deadline_action = "stop"
        config.agent.knowledge.limits.new_pages_per_work = 7
        config.agent.worker_pools.start_failure_backoff_seconds = 15.0
        config.agent.worker_pools.start_failure_max_backoff_seconds = 900.0

    path, _config = _old_instance(tmp_path / "src", customize)
    out = _export(tmp_path / "src", path)
    target = tmp_path / "dst"
    plan = _import(out, target, dry_run=False)
    assert not plan.by_outcome(RecordOutcome.REFUSED)
    imported = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported.agent.blob_retention_days == 14
    assert imported.transport.queues.max_bytes.blobs == 256 * MIB
    assert imported.agent.max_wait_minutes_without_approval == 5
    assert imported.agent.max_wait_minutes_with_approval == 10
    assert imported.security_layer.credential_catalog.notify_on_agent_capture is False
    assert imported.agent.tool_presentation == "index"
    assert imported.agent.schedule_workers.retention_days == 0
    assert imported.retention.audit_history_days == 180
    assert imported.gateway.storage_warnings.team_step_gb == 12
    assert imported.agent.memory["review"]["fact_summary_min_chars"] == 1000
    assert imported.agent_types["TeamLead"].agent.memory["review"]["fact_summary_max_chars"] == 600
    assert imported.agent.allowed_topologies == ["hub_and_spoke", "same_type_peers"]
    assert imported.agent.unreachable_overdue_seconds == 7_200
    assert imported.agent.cutoff_deadline_action == "stop"
    assert imported.agent.knowledge.limits.new_pages_per_work == 7
    assert imported.agent.worker_pools.start_failure_backoff_seconds == 15.0
    assert imported.agent.worker_pools.start_failure_max_backoff_seconds == 900.0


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


def test_coding_clarity_clearing_and_per_agent_workload_profile_opt_out_roundtrip(
    tmp_path: Path,
) -> None:
    """Custom coding_clarity_clearing and per-agent workload_profile opt-out survive team-transfer export/import."""
    from config_loader import build_runtime_config_from_instance_config, resolve_agent_type_settings
    from runtime_settings.agents import AgentRuntimeOverrideSettings
    from runtime_settings.instance_config import AgentTypeRuntimeSettings, GatewayInstanceConfig

    def _configure_coding_settings(cfg: Any) -> None:
        cfg.agent.inner_loop_context["coding_clarity_clearing"] = {
            "enabled": True,
            "frontier_trigger_tokens": 60000,
            "frontier_target_tokens": 30000,
            "small_window_cutoff_tokens": 64000,
            "small_trigger_tokens": 28000,
            "small_target_tokens": 16000,
            "min_batch_reduction_tokens": 2500,
        }
        cfg.agent_types["CodeWritingAgent"] = AgentTypeRuntimeSettings(
            agent=AgentRuntimeOverrideSettings(
                conversation_compactor={
                    "options": {
                        "workload_profile": "chat",
                    }
                }
            )
        )

    src_path, _ = _old_instance(tmp_path / "src-coding-roundtrip", _configure_coding_settings)
    target_dir = tmp_path / "dst-coding-roundtrip"
    plan = _import(
        _export(tmp_path / "src-coding-roundtrip", src_path),
        target_dir,
        dry_run=False,
    )
    assert not plan.by_outcome(RecordOutcome.REFUSED)
    imported = GatewayInstanceConfig.load(target_dir / "instance_config.yaml")
    runtime_cfg = build_runtime_config_from_instance_config(imported)
    resolved_coder = resolve_agent_type_settings(runtime_cfg, "CodeWritingAgent")
    assert resolved_coder["inner_loop_context"]["coding_clarity_clearing"] == {
        "enabled": True,
        "frontier_trigger_tokens": 60000,
        "frontier_target_tokens": 30000,
        "small_window_cutoff_tokens": 64000,
        "small_trigger_tokens": 28000,
        "small_target_tokens": 16000,
        "min_batch_reduction_tokens": 2500,
    }
    assert resolved_coder["context_compaction_workload_profile"] == "chat"
    assert resolved_coder["context_compaction_workload_profile_explicit"] is True


def test_config_v18_to_v19_and_instance_config_v20_to_v21_retire_memory_graph_and_sqlite_vector(
    tmp_path: Path,
) -> None:
    """Forward-only config v18->v19 and instance_config v20->v21 strip retired keys and refuse them at current versions."""
    import yaml

    from config_loader import (
        CONFIG_SCHEMA_VERSION,
        _migrate_config_dict,
        load_config,
        resolve_agent_type_settings,
    )
    from runtime_settings.instance_config import (
        INSTANCE_CONFIG_SCHEMA_VERSION,
        GatewayInstanceConfig,
        _migrate_instance_config_dict,
    )
    from storage.config import resolve_storage_settings

    # 1. config.yaml v18 -> v19 strips top-level, per-agent-type (nested + flat + storage.sqlite.vector),
    #    and storage.sqlite.vector, pruning newly emptied agent_types dicts.
    raw_v18 = {
        "schema_version": 18,
        "agent": {"memory_graph_enabled": True, "default_team_id": "team_upg"},
        "agent_types": {
            "Researcher": {
                "memory_graph_enabled": True,
                "agent": {"memory_graph_enabled": False, "max_tool_calls_per_task": 25},
                "storage": {
                    "backend": "sqlite",
                    "sqlite": {
                        "path": "dbs/researcher.db",
                        "vector": {"enabled": True, "provider": "sqlite_vec"},
                    },
                },
            },
            "Writer": {"memory_graph_enabled": False},
            "VectorOnly": {
                "storage": {
                    "sqlite": {
                        "vector": {"enabled": True, "provider": "sqlite_vec"},
                    },
                },
            },
        },
        "storage": {
            "backend": "sqlite",
            "sqlite": {
                "path": "dbs/custom.db",
                "vector": {
                    "enabled": False,
                    "provider": "sqlite_vec",
                    "require_extension": False,
                },
            },
        },
    }
    upgraded_cfg, cfg_steps = _migrate_config_dict(raw_v18, source_path=tmp_path / "config.yaml")
    assert upgraded_cfg["schema_version"] == CONFIG_SCHEMA_VERSION
    assert any("18 -> 19" in step for step in cfg_steps)
    assert "memory_graph_enabled" not in upgraded_cfg["agent"]
    assert upgraded_cfg["agent"]["default_team_id"] == "team_upg"
    assert "memory_graph_enabled" not in upgraded_cfg["agent_types"]["Researcher"]
    assert "memory_graph_enabled" not in upgraded_cfg["agent_types"]["Researcher"]["agent"]
    assert upgraded_cfg["agent_types"]["Researcher"]["agent"]["max_tool_calls_per_task"] == 25
    assert "vector" not in upgraded_cfg["agent_types"]["Researcher"]["storage"]["sqlite"]
    assert upgraded_cfg["agent_types"]["Researcher"]["storage"]["sqlite"]["path"] == "dbs/researcher.db"
    assert "Writer" not in upgraded_cfg["agent_types"]
    assert "VectorOnly" not in upgraded_cfg["agent_types"]
    assert "vector" not in upgraded_cfg["storage"]["sqlite"]
    assert upgraded_cfg["storage"]["sqlite"]["path"] == "dbs/custom.db"

    # 1b. Upgrading a v18 config.yaml on disk with agent_types.<Type>.storage.sqlite.vector
    #     and resolving settings for that agent type succeeds without crashing startup.
    v18_path = tmp_path / "v18_config.yaml"
    v18_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 18,
                "agent": {"instance_root": str(tmp_path / "inst_v18")},
                "agent_types": {
                    "Researcher": {
                        "storage": {
                            "backend": "sqlite",
                            "sqlite": {
                                "path": "dbs/researcher.db",
                                "vector": {
                                    "enabled": True,
                                    "provider": "sqlite_vec",
                                    "require_extension": True,
                                },
                            },
                        },
                    },
                    "VectorOnly": {
                        "storage": {
                            "sqlite": {"vector": {"enabled": True}},
                        },
                    },
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    loaded_v18 = load_config(str(v18_path), search_default_paths=False, ignore_nats_env=True)
    resolved_researcher = resolve_agent_type_settings(loaded_v18, "Researcher")
    assert resolved_researcher["storage_backend"] == "sqlite"
    assert resolved_researcher["storage_sqlite_path"].endswith("dbs/researcher.db")
    resolved_vector_only = resolve_agent_type_settings(loaded_v18, "VectorOnly")
    assert resolved_vector_only["storage_backend"] == "sqlite"

    # 2. Current-version config.yaml fails closed on retired keys.
    for bad_cfg, match in [
        ({"schema_version": CONFIG_SCHEMA_VERSION, "agent": {"memory_graph_enabled": False}}, "memory_graph_enabled"),
        (
            {"schema_version": CONFIG_SCHEMA_VERSION, "agent_types": {"Researcher": {"memory_graph_enabled": True}}},
            "agent_types.Researcher.memory_graph_enabled",
        ),
        (
            {
                "schema_version": CONFIG_SCHEMA_VERSION,
                "agent_types": {"Researcher": {"agent": {"memory_graph_enabled": False}}},
            },
            "agent_types.Researcher.agent.memory_graph_enabled",
        ),
        (
            {
                "schema_version": CONFIG_SCHEMA_VERSION,
                "agent_types": {
                    "Researcher": {
                        "storage": {"backend": "sqlite", "sqlite": {"vector": {"enabled": True}}},
                    }
                },
            },
            "agent_types.Researcher.storage.sqlite.vector",
        ),
        (
            {
                "schema_version": CONFIG_SCHEMA_VERSION,
                "storage": {"backend": "sqlite", "sqlite": {"vector": {"enabled": True}}},
            },
            "storage.sqlite.vector",
        ),
    ]:
        with pytest.raises(ValueError, match=match):
            _migrate_config_dict(bad_cfg, source_path=tmp_path / "config.yaml")

    # 3. storage.config.resolve_storage_settings refuses storage.sqlite.vector directly.
    with pytest.raises(ValueError, match="storage.sqlite.vector"):
        resolve_storage_settings(
            {"backend": "sqlite", "sqlite": {"path": "dbs/task_history.db", "vector": {"enabled": False}}}
        )

    # 4. instance_config.yaml v20 -> v21 strips retired keys and validates cleanly.
    base_inst = GatewayInstanceConfig.create(
        instance_name="upg_mg",
        instance_root=str(tmp_path / "upg_mg"),
        team_id="team_upg",
        timezone="UTC",
    ).model_dump(mode="json")
    base_inst["schema_version"] = 20
    base_inst["agent"]["memory_graph_enabled"] = True
    base_inst["agent_types"] = {
        "Researcher": {
            "memory_graph_enabled": True,
            "agent": {"memory_graph_enabled": False, "max_tool_calls_per_task": 30},
        },
        "LegacyOnly": {
            "agent": {"memory_graph_enabled": True},
        },
    }
    base_inst["state"]["storage"]["sqlite"]["vector"] = {
        "enabled": False,
        "provider": "sqlite_vec",
        "require_extension": False,
    }
    upgraded_inst, inst_steps = _migrate_instance_config_dict(
        base_inst, source_path=tmp_path / "instance_config.yaml"
    )
    assert upgraded_inst["schema_version"] == INSTANCE_CONFIG_SCHEMA_VERSION
    assert any("20 -> 21" in step for step in inst_steps)
    assert "memory_graph_enabled" not in upgraded_inst["agent"]
    assert "LegacyOnly" not in upgraded_inst["agent_types"]
    assert "vector" not in upgraded_inst["state"]["storage"]["sqlite"]
    validated = GatewayInstanceConfig.model_validate(upgraded_inst)
    assert validated.agent_types["Researcher"].agent.max_tool_calls_per_task == 30
    assert "LegacyOnly" not in validated.agent_types

    # 5. Current-version GatewayInstanceConfig fails closed on retired keys.
    for mutator, match in [
        (lambda d: d["agent"].__setitem__("memory_graph_enabled", False), "memory_graph_enabled"),
        (
            lambda d: d["agent_types"].__setitem__("Researcher", {"memory_graph_enabled": True}),
            "agent_types.Researcher.memory_graph_enabled",
        ),
        (
            lambda d: d["agent_types"].__setitem__("Researcher", {"agent": {"memory_graph_enabled": False}}),
            "agent_types.Researcher.agent.memory_graph_enabled",
        ),
        (
            lambda d: d["agent_types"].__setitem__(
                "Researcher",
                {"storage": {"sqlite": {"vector": {"enabled": True}}}},
            ),
            "agent_types.Researcher.storage.sqlite.vector",
        ),
        (
            lambda d: d["state"]["storage"]["sqlite"].__setitem__("vector", {"enabled": True}),
            "state.storage.sqlite.vector",
        ),
    ]:
        bad = GatewayInstanceConfig.create(
            instance_name="bad_mg",
            instance_root=str(tmp_path / "bad_mg"),
            team_id="team_bad",
            timezone="UTC",
        ).model_dump(mode="json")
        mutator(bad)
        with pytest.raises(ValueError, match=match):
            GatewayInstanceConfig.model_validate(bad)


def test_v20_instance_config_with_only_retired_agent_types_migrates_exports_v40_and_imports_cleanly(
    tmp_path: Path,
) -> None:
    """Upgrading a v20 instance_config with agent_types.<Type>.agent.memory_graph_enabled prunes empty shells so v40 export/import succeeds."""
    import yaml

    from runtime_settings.instance_config import (
        INSTANCE_CONFIG_SCHEMA_VERSION,
        GatewayInstanceConfig,
        migrate_instance_config_file,
    )

    # Case 1: agent_types holds only a legacy memory_graph_enabled override -> pruned completely.
    src_path, _ = _old_instance(tmp_path / "src-v20-empty-shell")
    raw = yaml.safe_load(src_path.read_text(encoding="utf-8"))
    raw["schema_version"] = 20
    raw["agent_types"] = {"LegacyOnly": {"agent": {"memory_graph_enabled": True}}}
    src_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    result = migrate_instance_config_file(src_path, create_backup=False)
    assert result.migrated_version == INSTANCE_CONFIG_SCHEMA_VERSION
    migrated_raw = yaml.safe_load(src_path.read_text(encoding="utf-8"))
    assert not migrated_raw.get("agent_types")

    archive = _export(tmp_path / "src-v20-empty-shell", src_path)
    target = tmp_path / "dst-v20-empty-shell"
    plan = _import(archive, target, dry_run=False)
    assert not plan.by_outcome(RecordOutcome.REFUSED)
    assert not plan.by_outcome(RecordOutcome.ATTENTION)
    imported = GatewayInstanceConfig.load(target / "instance_config.yaml")
    assert imported.agent_types == {}

    # Case 2: one legacy-only agent type alongside one customized agent type -> only the customized type carries.
    src_path2, _ = _old_instance(tmp_path / "src-v20-mixed")
    raw2 = yaml.safe_load(src_path2.read_text(encoding="utf-8"))
    raw2["schema_version"] = 20
    raw2["agent_types"] = {
        "LegacyOnly": {"agent": {"memory_graph_enabled": True}},
        "Researcher": {"agent": {"memory_graph_enabled": False, "max_tool_calls_per_task": 33}},
    }
    src_path2.write_text(yaml.safe_dump(raw2, sort_keys=False), encoding="utf-8")

    migrate_instance_config_file(src_path2, create_backup=False)
    archive2 = _export(tmp_path / "src-v20-mixed", src_path2)
    target2 = tmp_path / "dst-v20-mixed"
    plan2 = _import(archive2, target2, dry_run=False)
    assert not plan2.by_outcome(RecordOutcome.REFUSED)
    assert not plan2.by_outcome(RecordOutcome.ATTENTION)
    imported2 = GatewayInstanceConfig.load(target2 / "instance_config.yaml")
    assert "LegacyOnly" not in imported2.agent_types
    assert imported2.agent_types["Researcher"].agent.max_tool_calls_per_task == 33


def test_team_transfer_settings_v39_to_v40_strips_direct_and_nested_retired_keys(
    tmp_path: Path,
) -> None:
    """v39 settings export carrying direct and nested ('agent_types',) retired keys imports cleanly into v40."""
    from runtime_settings.instance_config import GatewayInstanceConfig

    class ExportedAsV39(SettingsSection):
        schema_version = 39

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            return SectionExport(
                records=[
                    SettingV1(path=("agent", "memory_graph_enabled"), value=True).model_dump(mode="json"),
                    SettingV1(
                        path=("state", "storage", "sqlite", "vector", "enabled"), value=False
                    ).model_dump(mode="json"),
                    SettingV1(
                        path=("agent_types",),
                        value={
                            "Researcher": {
                                "memory_graph_enabled": True,
                                "agent": {
                                    "memory_graph_enabled": True,
                                    "max_tool_calls_per_task": 42,
                                    "context_engine": {
                                        "thread_window": {
                                            "recent_full_turns": 4,
                                            "per_turn_summary_max_tokens": 300,
                                        }
                                    },
                                },
                            },
                            "LegacyOnly": {
                                "agent": {"memory_graph_enabled": True},
                            },
                        },
                    ).model_dump(mode="json"),
                    SettingV1(path=("heartbeat", "enabled"), value=False).model_dump(mode="json"),
                ]
            )

    src_path, _ = _old_instance(tmp_path / "src-v39-mg")
    target_dir = tmp_path / "dst-v39-mg"
    plan = _import(
        _export(tmp_path / "src-v39-mg", src_path, ExportedAsV39()),
        target_dir,
        dry_run=False,
    )
    assert not plan.by_outcome(RecordOutcome.REFUSED)
    imported = GatewayInstanceConfig.load(target_dir / "instance_config.yaml")
    assert imported.heartbeat.enabled is False
    assert "LegacyOnly" not in imported.agent_types
    assert imported.agent_types["Researcher"].agent.max_tool_calls_per_task == 42

    # Also verify a v39 export whose ('agent_types',) record holds ONLY retired keys drops the record cleanly.
    class ExportedAsV39OnlyRetiredAgentTypes(SettingsSection):
        schema_version = 39

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            return SectionExport(
                records=[
                    SettingV1(
                        path=("agent_types",),
                        value={"Researcher": {"agent": {"memory_graph_enabled": True}}},
                    ).model_dump(mode="json"),
                ]
            )

    src_path2, _ = _old_instance(tmp_path / "src-v39-only")
    target_dir2 = tmp_path / "dst-v39-only"
    plan2 = _import(
        _export(tmp_path / "src-v39-only", src_path2, ExportedAsV39OnlyRetiredAgentTypes()),
        target_dir2,
        dry_run=False,
    )
    assert not plan2.by_outcome(RecordOutcome.REFUSED)
    imported2 = GatewayInstanceConfig.load(target_dir2 / "instance_config.yaml")
    assert imported2.agent_types == {}


def test_team_transfer_settings_v40_upgrades_to_v41_and_v41_system1_round_trips(
    tmp_path: Path,
) -> None:
    """v40 settings exports upgrade cleanly into v41 inheriting llm.system1 defaults, and explicit v41 choices round-trip."""
    from runtime_settings.instance_config import GatewayInstanceConfig

    class ExportedAsV40(SettingsSection):
        schema_version = 40

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            return SectionExport(
                records=[
                    SettingV1(path=("heartbeat", "enabled"), value=False).model_dump(mode="json"),
                    SettingV1(path=("user", "timezone"), value="Europe/Berlin").model_dump(mode="json"),
                ]
            )

    src_v40, _ = _old_instance(tmp_path / "src-v40")
    dst_v40 = tmp_path / "dst-v40"
    plan_v40 = _import(
        _export(tmp_path / "src-v40", src_v40, ExportedAsV40()),
        dst_v40,
        dry_run=False,
    )
    assert not plan_v40.by_outcome(RecordOutcome.REFUSED)
    assert not plan_v40.by_outcome(RecordOutcome.ATTENTION)
    imported_v40 = GatewayInstanceConfig.load(dst_v40 / "instance_config.yaml")
    assert imported_v40.heartbeat.enabled is False
    assert imported_v40.user.timezone == "Europe/Berlin"
    assert imported_v40.llm.system1.enabled == "auto"
    assert imported_v40.llm.system1.provider is None
    assert imported_v40.llm.system1.model_id is None
    assert imported_v40.llm.system1.timeout_ms == 500
    assert imported_v40.llm.system1.post_turn_timeout_ms == 2500
    assert imported_v40.llm.system1.worker_compression_timeout_ms == 2500

    def _custom_system1(config: Any) -> None:
        config.llm.system1.enabled = "off"
        config.llm.system1.provider = "litellm"
        config.llm.system1.model_id = "gpt-4o-mini"
        config.llm.system1.timeout_ms = 750
        config.llm.system1.post_turn_timeout_ms = 3000
        config.llm.system1.worker_compression_timeout_ms = 2000

    src_v41, _ = _old_instance(tmp_path / "src-v41", _custom_system1)
    dst_v41 = tmp_path / "dst-v41"
    plan_v41 = _import(_export(tmp_path / "src-v41", src_v41), dst_v41, dry_run=False)
    assert not plan_v41.by_outcome(RecordOutcome.REFUSED)
    assert not plan_v41.by_outcome(RecordOutcome.ATTENTION)
    imported_v41 = GatewayInstanceConfig.load(dst_v41 / "instance_config.yaml")
    assert imported_v41.llm.system1.enabled == "off"
    assert imported_v41.llm.system1.provider == "litellm"
    assert imported_v41.llm.system1.model_id == "gpt-4o-mini"
    assert imported_v41.llm.system1.timeout_ms == 750
    assert imported_v41.llm.system1.post_turn_timeout_ms == 3000
    assert imported_v41.llm.system1.worker_compression_timeout_ms == 2000


def test_team_transfer_settings_v41_upgrades_to_v42_and_max_images_round_trips(
    tmp_path: Path,
) -> None:
    """v41 settings exports upgrade cleanly into v42 inheriting max_images_per_request=4, and explicit choices round-trip."""
    from runtime_settings.instance_config import GatewayInstanceConfig

    class ExportedAsV41(SettingsSection):
        schema_version = 41

        def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
            return SectionExport(
                records=[
                    SettingV1(path=("heartbeat", "enabled"), value=False).model_dump(mode="json"),
                ]
            )

    src_v41, _ = _old_instance(tmp_path / "src-v41-img")
    dst_v41 = tmp_path / "dst-v41-img"
    plan_v41 = _import(_export(tmp_path / "src-v41-img", src_v41, ExportedAsV41()), dst_v41, dry_run=False)
    assert not plan_v41.by_outcome(RecordOutcome.REFUSED)
    assert not plan_v41.by_outcome(RecordOutcome.ATTENTION)
    imported_v41 = GatewayInstanceConfig.load(dst_v41 / "instance_config.yaml")
    assert imported_v41.agent.inner_loop_context["max_images_per_request"] == 4

    for custom_limit in (8, 0, None):
        tag = "none" if custom_limit is None else str(custom_limit)

        def _set_limit(config: Any, limit: Any = custom_limit) -> None:
            config.agent.inner_loop_context["max_images_per_request"] = limit

        src, _ = _old_instance(tmp_path / f"src-v42-{tag}", _set_limit)
        dst = tmp_path / f"dst-v42-{tag}"
        plan = _import(_export(tmp_path / f"src-v42-{tag}", src), dst, dry_run=False)
        assert not plan.by_outcome(RecordOutcome.REFUSED)
        assert not plan.by_outcome(RecordOutcome.ATTENTION)
        imported = GatewayInstanceConfig.load(dst / "instance_config.yaml")
        assert imported.agent.inner_loop_context["max_images_per_request"] == custom_limit

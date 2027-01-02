"""The ``mcp`` and ``procedures`` transfer sections carry installed MCP servers and installed procedures."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ua_kernel.transfer.container import TransferReader
from ua_kernel.transfer.crypto import new_key_derivation
from team_transfer.integrations import McpSection, ProceduresSection
from team_transfer.sections import RecordOutcome
from team_transfer.service import export_source, export_team, import_team
from team_transfer.settings import SettingsSection
from tests.pinned_memory_support import new_instance
from tests.test_installed_permissions import HANDLER_ID, _Handler, _write_registry

PASSPHRASE = "correct horse battery staple"
FAST_KEYS = {"opslimit": 1, "memlimit": 8192}
DOCS = {"name": "docs", "transport": "streamable_http", "server_url": "https://mcp.example.test/mcp"}
LATER = {"name": "later", "transport": "streamable_http", "server_url": "https://later.example.test/mcp"}


def _transfer(tmp_path: Path, config_path: Path, sections: tuple[Any, ...], import_sections: tuple[Any, ...] | None = None):
    out = tmp_path / "team.uatransfer"
    export_team(
        export_source(config_path),
        out,
        PASSPHRASE,
        owner_person_id="usr_owner",
        sections=sections,
        key_derivation=new_key_derivation(**FAST_KEYS),
    )
    target = tmp_path / "new"
    with TransferReader.open(out, PASSPHRASE) as reader:
        plan = import_team(reader, target, dry_run=False, sections=import_sections or sections)
    return plan, target


def test_active_mcp_servers_arrive_and_the_new_instance_does_not_ask_again(tmp_path: Path) -> None:
    from runtime_settings.instance_config import GatewayInstanceConfig
    from mcp_control.registry import (
        MCPConnectionStore,
        reconcile_instance_mcp_connections,
        resolve_mcp_connection_paths,
    )
    from ua_kernel.mcp_contracts import MCPConnectionLifecycle

    path, config = new_instance(tmp_path, "alpha", "team_a")
    config.mcp.static_reconciliation.upgrade_mode = "grandfather_current"
    config.agent.external_mcp_servers = [DOCS]
    config.save(path)
    [active] = reconcile_instance_mcp_connections(config)
    assert active.lifecycle is MCPConnectionLifecycle.ACTIVE
    # A server added after the first start waits for review: history, not carried.
    config.agent.external_mcp_servers = [DOCS, LATER]
    config.save(path)
    pending = [r for r in reconcile_instance_mcp_connections(config) if r.lifecycle is MCPConnectionLifecycle.PENDING]
    assert len(pending) == 1

    plan, target = _transfer(tmp_path, path, (SettingsSection(), McpSection()))

    mcp = {record.key: record.outcome for record in plan.records if record.section == "mcp"}
    assert mcp == {
        f"connection/{active.connection_id}": RecordOutcome.IMPORT,
        "static_baseline/static-baseline": RecordOutcome.IMPORT,
    }
    imported = GatewayInstanceConfig.load(target / "instance_config.yaml")
    store = MCPConnectionStore(resolve_mcp_connection_paths(target))
    assert [r.connection_id for r in store.list_records()] == [active.connection_id]
    # The new instance's own startup reconciliation recognises the carried record.
    after = reconcile_instance_mcp_connections(imported)
    by_name = {r.descriptor.connection_name: r.lifecycle for r in after}
    assert by_name["docs"] is MCPConnectionLifecycle.ACTIVE
    assert by_name["later"] is MCPConnectionLifecycle.PENDING, "the unreviewed server is reviewed again, as before"


def _install_procedure(root: Path, registry: Any, team_id: str) -> str:
    from custom_agents.installed_permissions import _atomic_write_json, resolve_installed_permission_paths
    from custom_messages.contracts.installed_permissions_v1 import InstalledPermissionDefinitionV1

    handler = registry.require(HANDLER_ID)
    descriptor = handler.descriptor
    definition = InstalledPermissionDefinitionV1.build(
        {
            "definition_id": f"installed_permission.{HANDLER_ID}.{handler.descriptor_digest[:16]}",
            "proposal_id": "installed_permission_proposal_test",
            "installed_at_utc": datetime(2026, 9, 1, tzinfo=timezone.utc),
            "installed_by_principal_id": "usr_admin",
            "team_id": team_id,
            "owner_canonical_user_id": "usr_owner",
            "handler_id": HANDLER_ID,
            "handler_descriptor_digest": handler.descriptor_digest,
            "input_schema_digest": handler.input_schema_digest,
            "display_name": descriptor.display_name,
            "description": descriptor.description,
            "impact_description": descriptor.impact_description,
            "risk": descriptor.risk,
            "manager_delegable": descriptor.manager_delegable,
        }
    )
    paths = resolve_installed_permission_paths(root)
    _atomic_write_json(paths.installed / f"{definition.definition_id}.json", definition.model_dump(mode="json"), immutable=True)
    return definition.definition_id


def _registry(tmp_path: Path, name: str, **kwargs: Any) -> Any:
    from custom_agents.installed_permission_registry import load_trusted_installed_permission_registry

    folder = tmp_path / name
    folder.mkdir()
    executors = {HANDLER_ID: _Handler()} if kwargs.get("include_handler", True) else {}
    return load_trusted_installed_permission_registry(registry_path=_write_registry(folder, **kwargs), executors=executors)


def test_procedures_arrive_only_while_their_handler_is_unchanged(tmp_path: Path) -> None:
    from custom_agents.installed_permissions import resolve_installed_permission_paths

    path, config = new_instance(tmp_path / "old", "alpha", "team_a")
    same = _registry(tmp_path, "same")
    definition_id = _install_procedure(config.instance_root_path, same, "team_a")

    for name, registry, expected, reason in (
        ("same", same, RecordOutcome.IMPORT, ""),
        ("changed", _registry(tmp_path, "changed", description="A different trusted handler now."), RecordOutcome.REFUSED, "changed since it was installed"),
        ("missing", _registry(tmp_path, "missing", include_handler=False), RecordOutcome.REFUSED, "no procedure handler"),
    ):
        work = tmp_path / name / "run"
        work.mkdir(parents=True)
        plan, target = _transfer(
            work, path, (SettingsSection(), ProceduresSection(same)), (SettingsSection(), ProceduresSection(registry))
        )
        [record] = [r for r in plan.records if r.section == "procedures"]
        assert (record.key, record.outcome) == (definition_id, expected), name
        assert reason in record.reason
        written = resolve_installed_permission_paths(target).installed / f"{definition_id}.json"
        assert written.is_file() is (expected is RecordOutcome.IMPORT)


def test_mcp_v1_export_imports_supported_transports_and_refuses_retired_legacy_sse(tmp_path: Path) -> None:
    """MCP transfer v1 -> v2 carries streamable_http connections and refuses retired legacy_sse records."""

    from mcp_control.registry import MCPConnectionStore, reconcile_instance_mcp_connections, resolve_mcp_connection_paths
    from team_transfer.integrations import McpKind, McpRecordV1
    from team_transfer.sections import SectionExport, SectionFiles

    path, config = new_instance(tmp_path, "alpha", "team_a")
    config.mcp.static_reconciliation.upgrade_mode = "grandfather_current"
    config.agent.external_mcp_servers = [DOCS]
    config.save(path)
    [active] = reconcile_instance_mcp_connections(config)

    legacy_doc = active.model_dump(mode="json", exclude_none=True)
    legacy_doc["connection_id"] = "mcp_conn_legacy_sse_0001"
    legacy_doc["descriptor"]["connection_name"] = "legacy_crawl"
    legacy_doc["descriptor"]["transport"] = "legacy_sse"

    class ExportedAsV1(McpSection):
        schema_version = 1

        def export(self, source: Any, files: SectionFiles) -> SectionExport:
            exported = super().export(source, files)
            records = list(exported.records)
            records.append(
                McpRecordV1(
                    kind=McpKind.CONNECTION,
                    record_id="mcp_conn_legacy_sse_0001",
                    document=legacy_doc,
                ).model_dump(mode="json")
            )
            return SectionExport(records=records)

    plan, target = _transfer(
        tmp_path,
        path,
        (SettingsSection(), ExportedAsV1()),
        (SettingsSection(), McpSection()),
    )
    outcomes = {record.key: record for record in plan.records if record.section == "mcp"}
    assert outcomes[f"connection/{active.connection_id}"].outcome is RecordOutcome.IMPORT
    assert outcomes["connection/mcp_conn_legacy_sse_0001"].outcome is RecordOutcome.REFUSED
    store = MCPConnectionStore(resolve_mcp_connection_paths(target))
    assert [record.connection_id for record in store.list_records()] == [active.connection_id]


def test_integrations_refuse_symlinked_exports_and_path_traversal_identifiers(
    tmp_path: Path,
) -> None:
    """MCP levels and installed procedure exports refuse symlinks, and writers refuse traversal identifiers."""

    import pytest
    from custom_agents.installed_permissions import resolve_installed_permission_paths
    from mcp_control.operation_levels import operation_levels_dir
    from mcp_control.registry import reconcile_instance_mcp_connections, resolve_mcp_connection_paths
    from ua_kernel.transfer.container import TransferFileError
    from team_transfer.integrations import _safe_json_filename

    for bad_id in ("../escape", "sub/id", "/etc/passwd", "bad\x00id"):
        with pytest.raises(ValueError):
            _safe_json_filename(bad_id, label="id")

    # 1. Symlinked MCP levels file is refused during export.
    path, config = new_instance(tmp_path / "mcp_sym", "alpha", "team_a")
    config.mcp.static_reconciliation.upgrade_mode = "grandfather_current"
    config.agent.external_mcp_servers = [
        {"name": "docs", "transport": "streamable_http", "server_url": "https://developers.openai.com/mcp"}
    ]
    config.save(path)
    [active] = reconcile_instance_mcp_connections(config)
    paths = resolve_mcp_connection_paths(config.instance_root_path)
    levels_dir = operation_levels_dir(paths)
    levels_dir.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside_levels.json"
    outside.write_text('{"connection_id": "x"}', encoding="utf-8")
    (levels_dir / f"{active.connection_id}.json").symlink_to(outside)

    with pytest.raises(TransferFileError, match="is a link"):
        export_team(
            export_source(path),
            tmp_path / "mcp_sym.uatransfer",
            PASSPHRASE,
            owner_person_id="usr_owner",
            sections=(McpSection(),),
            key_derivation=new_key_derivation(**FAST_KEYS),
        )

    # 2. Symlinked installed procedure file is refused during export.
    proc_path, proc_config = new_instance(tmp_path / "proc_sym", "alpha", "team_a")
    installed_dir = resolve_installed_permission_paths(proc_config.instance_root_path).installed
    installed_dir.mkdir(parents=True, exist_ok=True)
    (installed_dir / "proc_1.json").symlink_to(outside)
    with pytest.raises(TransferFileError, match="is a link"):
        export_team(
            export_source(proc_path),
            tmp_path / "proc_sym.uatransfer",
            PASSPHRASE,
            owner_person_id="usr_owner",
            sections=(ProceduresSection(),),
            key_derivation=new_key_derivation(**FAST_KEYS),
        )

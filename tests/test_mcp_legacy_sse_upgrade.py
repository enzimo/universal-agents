"""Tests for automatic archival and admin alerting of retired legacy-SSE MCP records."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from custom_messages.contracts.access_v2 import AccessNoticeKind
from ua_kernel.person_roles import PERSON_ROLE_ADMIN
from instance_upgrades.mcp_legacy_sse_cleanup import (
    PENDING_NOTICE_FILENAME,
    RETIRED_LEGACY_SSE_DIRNAME,
    retire_legacy_sse_mcp_records_for_launch,
)
from mcp_control.registry import (
    MCPConnectionStore,
    reconcile_instance_mcp_connections,
    resolve_mcp_connection_paths,
)
from runtime_settings.instance_config import GatewayInstanceConfig
from storage.access_repository import AccessRepository
from ua_kernel.mcp_contracts import MCPConnectionLifecycle, MCPConnectionTransport


TEAM = "team_mcp_upgrade"


def _make_config(
    tmp_path: Path,
    *,
    external_mcp_servers: list[dict[str, Any]] | None = None,
) -> GatewayInstanceConfig:
    root = tmp_path / "instance"
    config = GatewayInstanceConfig.create(
        instance_name="mcp-upgrade-test",
        instance_root=str(root),
        team_id=TEAM,
        timezone="UTC",
    )
    if external_mcp_servers is not None:
        config.agent.external_mcp_servers = external_mcp_servers
    config_path = root / "instance_config.yaml"
    config.save(config_path)
    return GatewayInstanceConfig.load_for_process(config_path)


def _legacy_sse_record_payload(
    *,
    connection_id: str = "mcp_conn_crawl4ai_446ed64d1095d691",
    connection_name: str = "crawl4ai",
    transport: str = "legacy_sse",
    source: str = "static_global",
) -> dict[str, Any]:
    return {
        "approval": {
            "approved_at_utc": "2026-10-11T19:26:20.789257Z",
            "approved_by": "Alexei",
            "mode": "person_approval",
        },
        "connection_id": connection_id,
        "created_at_utc": "2026-10-11T18:57:31.655072Z",
        "descriptor": {
            "args": [],
            "connection_name": connection_name,
            "credential_env_names": [],
            "credential_injections": [
                {
                    "field_name": "api_token",
                    "owner_scope_kind": "team",
                    "target_kind": "header",
                    "target_name": "Authorization",
                    "template": "Bearer {value}",
                }
            ],
            "exclude_tools": [],
            "header_names": [],
            "include_tools": [],
            "literal_credential_material_present": False,
            "operation_timeout_seconds": 300.0,
            "owner_canonical_user_id": "Alexei",
            "schema_version": 1,
            "server_url_env": "CRAWL4AI_MCP_SERVER_URL",
            "source": source,
            "source_config_sha256": "0" * 64,
            "source_locator": f"agent.external_mcp_servers.{connection_name}",
            "startup_timeout_seconds": 60.0,
            "stdio_env_names": [],
            "team_id": TEAM,
            "tool_name_prefix": connection_name,
            "transport": transport,
        },
        "lifecycle": "active",
        "operations": [],
        "record_digest": "a" * 64,
        "schema_version": 2,
        "target_agent_types": ["*"],
        "updated_at_utc": "2026-10-11T19:26:20.789495Z",
    }


def _streamable_http_record_payload(config: GatewayInstanceConfig) -> dict[str, Any]:
    reconcile_instance_mcp_connections(config)
    store = MCPConnectionStore(resolve_mcp_connection_paths(config.instance_root_path))
    records = store.list_records()
    assert len(records) == 1
    return records[0].model_dump(mode="json", exclude_none=True)


def test_fresh_instance_is_a_noop(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    retired = retire_legacy_sse_mcp_records_for_launch(config)
    assert retired == ()
    paths = resolve_mcp_connection_paths(config.instance_root_path)
    assert not paths.records.exists()
    assert not (paths.root / RETIRED_LEGACY_SSE_DIRNAME).exists()


def test_archives_legacy_sse_records_preserves_valid_ones_and_alerts_admins(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = _make_config(
        tmp_path,
        external_mcp_servers=[
            {
                "name": "docs",
                "transport": "streamable_http",
                "server_url": "https://developers.openai.com/mcp",
            }
        ],
    )
    # First reconcile creates a valid streamable_http record on disk.
    _streamable_http_record_payload(config)

    paths = resolve_mcp_connection_paths(config.instance_root_path)
    legacy_id = "mcp_conn_crawl4ai_446ed64d1095d691"
    legacy_path = paths.records / f"{legacy_id}.json"
    legacy_path.write_text(
        json.dumps(_legacy_sse_record_payload(connection_id=legacy_id)),
        encoding="utf-8",
    )
    levels_dir = paths.root / "levels"
    levels_dir.mkdir(parents=True, exist_ok=True)
    legacy_levels = levels_dir / f"{legacy_id}.json"
    legacy_levels.write_text(json.dumps({"connection_id": legacy_id}), encoding="utf-8")

    # Also test raw "sse" alias.
    raw_sse_id = "mcp_conn_oldtool_1111222233334444"
    raw_sse_path = paths.records / f"{raw_sse_id}.json"
    raw_sse_path.write_text(
        json.dumps(
            _legacy_sse_record_payload(
                connection_id=raw_sse_id,
                connection_name="oldtool",
                transport="sse",
                source="agent_proposal",
            )
        ),
        encoding="utf-8",
    )

    # Without the upgrade cleanup, MCPConnectionStore.list_records() fails validation.
    store = MCPConnectionStore(paths)
    with pytest.raises(Exception):
        store.list_records()

    # Now switch static config to websocket crawl4ai too so reconciliation runs end-to-end.
    config.agent.external_mcp_servers.append(
        {
            "name": "crawl4ai",
            "transport": "websocket",
            "server_url_env": "CRAWL4AI_MCP_SERVER_URL",
        }
    )

    with caplog.at_level(logging.WARNING):
        retired = retire_legacy_sse_mcp_records_for_launch(config)

    assert [r.connection_id for r in retired] == [legacy_id, raw_sse_id]
    assert not legacy_path.exists()
    assert not raw_sse_path.exists()
    assert not legacy_levels.exists()

    archive_dir = paths.root / RETIRED_LEGACY_SSE_DIRNAME
    assert (archive_dir / f"{legacy_id}.json").is_file()
    assert (archive_dir / f"{raw_sse_id}.json").is_file()
    assert (archive_dir / "levels" / f"{legacy_id}.json").is_file()
    assert not (archive_dir / PENDING_NOTICE_FILENAME).exists()

    # Structured warnings emitted.
    assert "event=upgrade_retired_legacy_sse_mcp_record" in caplog.text
    assert legacy_id in caplog.text

    # Registry loading and reconciliation now succeed cleanly!
    records_after = store.list_records()
    assert [r.descriptor.connection_name for r in records_after] == ["docs"]
    reconciled = reconcile_instance_mcp_connections(config)
    by_name = {r.descriptor.connection_name: r for r in reconciled}
    assert by_name["docs"].descriptor.transport is MCPConnectionTransport.STREAMABLE_HTTP
    assert by_name["crawl4ai"].descriptor.transport is MCPConnectionTransport.WEBSOCKET
    assert by_name["crawl4ai"].lifecycle is MCPConnectionLifecycle.PENDING

    # Durable administrator Access Inbox notice stored (visible to admins only).
    repo = AccessRepository(config.resolve_manager_storage_settings())
    admin_notices = [
        notice
        for notice, _read in repo.notices_for(TEAM, person_id="Alexei", roles=(PERSON_ROLE_ADMIN,))
        if notice.kind is AccessNoticeKind.MCP_LEGACY_SSE_RETIRED
    ]
    member_notices = [
        notice
        for notice, _read in repo.notices_for(TEAM, person_id="Member", roles=("member",))
        if notice.kind is AccessNoticeKind.MCP_LEGACY_SSE_RETIRED
    ]
    assert member_notices == []
    assert len(admin_notices) == 1
    notice = admin_notices[0]
    assert notice.recipient_roles == (PERSON_ROLE_ADMIN,)
    assert "crawl4ai" in notice.summary
    assert "oldtool" in notice.summary
    assert str(archive_dir / f"{legacy_id}.json") in notice.summary

    # Re-running on next startup is a clean no-op and does not duplicate notices.
    assert retire_legacy_sse_mcp_records_for_launch(config) == ()
    notices_after = [
        n
        for n, _read in repo.notices_for(TEAM, person_id="Alexei", roles=(PERSON_ROLE_ADMIN,))
        if n.kind is AccessNoticeKind.MCP_LEGACY_SSE_RETIRED
    ]
    assert len(notices_after) == 1


def test_retries_admin_notice_on_next_start_if_storage_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _make_config(tmp_path)
    paths = resolve_mcp_connection_paths(config.instance_root_path)
    paths.ensure()
    legacy_id = "mcp_conn_crawl4ai_446ed64d1095d691"
    (paths.records / f"{legacy_id}.json").write_text(
        json.dumps(_legacy_sse_record_payload(connection_id=legacy_id)),
        encoding="utf-8",
    )

    def _boom(self: Any, notice: Any) -> bool:
        raise RuntimeError("transient db error")

    monkeypatch.setattr(AccessRepository, "create_notice_if_absent", _boom)

    retired = retire_legacy_sse_mcp_records_for_launch(config)
    assert len(retired) == 1
    pending_path = paths.root / RETIRED_LEGACY_SSE_DIRNAME / PENDING_NOTICE_FILENAME
    assert pending_path.is_file()

    # Restore real repository method; next launch delivers the pending notice and clears the file.
    monkeypatch.undo()
    assert retire_legacy_sse_mcp_records_for_launch(config) == ()
    assert not pending_path.exists()

    repo = AccessRepository(config.resolve_manager_storage_settings())
    retired_notices = [
        n
        for n, _read in repo.notices_for(TEAM, person_id="Alexei", roles=(PERSON_ROLE_ADMIN,))
        if n.kind is AccessNoticeKind.MCP_LEGACY_SSE_RETIRED
    ]
    assert len(retired_notices) == 1
    assert "crawl4ai" in retired_notices[0].title


def test_leaves_corrupt_record_untouched(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    paths = resolve_mcp_connection_paths(config.instance_root_path)
    paths.ensure()
    corrupt = paths.records / "mcp_conn_broken_deadbeef12345678.json"
    corrupt.write_text("{not valid json", encoding="utf-8")

    retired = retire_legacy_sse_mcp_records_for_launch(config)
    assert retired == ()
    assert corrupt.is_file()


def test_skips_symlinks_writes_pending_notice_0600_and_preserves_concurrent_pending_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import stat
    from instance_upgrades.mcp_legacy_sse_cleanup import (
        RetiredLegacySseMcpRecord,
        _save_pending_records,
    )

    config = _make_config(tmp_path)
    paths = resolve_mcp_connection_paths(config.instance_root_path)
    paths.ensure()

    # 1. Symlinked record and symlinked levels file are never moved or followed.
    outside_record = tmp_path / "outside_legacy.json"
    outside_record.write_text(
        json.dumps(_legacy_sse_record_payload(connection_id="mcp_conn_sym_1")),
        encoding="utf-8",
    )
    sym_record = paths.records / "mcp_conn_sym_1.json"
    sym_record.symlink_to(outside_record)

    real_id = "mcp_conn_real_1"
    (paths.records / f"{real_id}.json").write_text(
        json.dumps(_legacy_sse_record_payload(connection_id=real_id, connection_name="real1")),
        encoding="utf-8",
    )
    outside_levels = tmp_path / "outside_levels.json"
    outside_levels.write_text('{"connection_id": "mcp_conn_real_1"}', encoding="utf-8")
    levels_dir = paths.root / "levels"
    levels_dir.mkdir(parents=True, exist_ok=True)
    sym_levels = levels_dir / f"{real_id}.json"
    sym_levels.symlink_to(outside_levels)

    # 2. Simulate a concurrent launch appending a second record to pending-notice.json while
    # AccessRepository.create_notice_if_absent is executing, and check 0600 mode on pending-notice.json.
    pending_path = paths.root / RETIRED_LEGACY_SSE_DIRNAME / PENDING_NOTICE_FILENAME
    orig_create_notice = AccessRepository.create_notice_if_absent
    observed_pending_mode: list[int] = []

    def _create_notice_with_concurrent_append(self: Any, notice: Any) -> bool:
        observed_pending_mode.append(stat.S_IMODE(pending_path.stat().st_mode))
        existing = json.loads(pending_path.read_text(encoding="utf-8"))["records"]
        extra = RetiredLegacySseMcpRecord(
            connection_id="mcp_conn_concurrent_2",
            connection_name="concurrent2",
            source="agent_proposal",
            transport="legacy_sse",
            lifecycle="active",
            endpoint="https://example.invalid/sse",
            server_url_env=None,
            archived_path="/tmp/archived2.json",
        )
        merged = [RetiredLegacySseMcpRecord.from_dict(item) for item in existing] + [extra]
        _save_pending_records(pending_path, merged)
        return orig_create_notice(self, notice)

    monkeypatch.setattr(
        AccessRepository,
        "create_notice_if_absent",
        _create_notice_with_concurrent_append,
    )

    retired = retire_legacy_sse_mcp_records_for_launch(config)
    assert [r.connection_id for r in retired] == [real_id]
    assert sym_record.is_symlink() and outside_record.is_file()
    assert sym_levels.is_symlink() and outside_levels.is_file()
    assert observed_pending_mode == [0o600]

    # The concurrently appended record must survive in pending-notice.json instead of being unlinked!
    assert pending_path.is_file()
    remaining = json.loads(pending_path.read_text(encoding="utf-8"))["records"]
    assert [r["connection_id"] for r in remaining] == ["mcp_conn_concurrent_2"]
    assert stat.S_IMODE(pending_path.stat().st_mode) == 0o600

"""Tests for blocking direct 0.9.x-or-earlier upgrades to 0.11.x and serving the login splash warning."""

from __future__ import annotations

import asyncio
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer
import pytest

from assistant_gateway.upgrade_guard_web import (
    create_upgrade_guard_app,
    resolve_splash_bind_target,
)
from config_loader import (
    CONFIG_SCHEMA_VERSION,
    MIN_UPGRADEABLE_CONFIG_SCHEMA_VERSION,
    UnsupportedUpgradeVersionError,
    _migrate_config_dict,
)
from runtime_settings.instance_config import (
    INSTANCE_CONFIG_SCHEMA_VERSION,
    MIN_UPGRADEABLE_INSTANCE_CONFIG_SCHEMA_VERSION,
    GatewayInstanceConfig,
    inspect_instance_config_version,
    migrate_instance_config_file,
)
from runtime_settings.upgrade_policy import build_upgrade_required_warning


@pytest.mark.parametrize("old_version", [1, 10, 12, 16])
def test_pre_010_instance_config_is_refused_without_modifying_disk(
    tmp_path: Path, old_version: int
) -> None:
    config_path = tmp_path / "instance_config.yaml"
    original = (
        f"schema_version: {old_version}\n"
        "instance_name: legacy-team\n"
        f"instance_root: {tmp_path}\n"
        "transport:\n"
        "  nats_user: legacy_user\n"
        "  nats_password: legacy_password\n"
    )
    config_path.write_text(original, encoding="utf-8")

    status = inspect_instance_config_version(config_path)
    assert status.detected_version == old_version
    assert status.requires_intermediate_upgrade is True
    assert status.needs_migration is True

    with pytest.raises(UnsupportedUpgradeVersionError, match="Run upgrades in order"):
        migrate_instance_config_file(config_path)
    with pytest.raises(UnsupportedUpgradeVersionError, match="v0.10.0"):
        GatewayInstanceConfig.load_saved(config_path)

    # Zero disk mutation and zero backup file written.
    assert config_path.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [config_path]


@pytest.mark.parametrize("old_version", [1, 10, 14])
def test_pre_010_config_yaml_is_refused_without_migrating(tmp_path: Path, old_version: int) -> None:
    with pytest.raises(UnsupportedUpgradeVersionError, match="Run upgrades in order"):
        _migrate_config_dict(
            {"schema_version": old_version, "llm": {"provider": "openai"}},
            source_path=tmp_path / "config.yaml",
        )


def test_v010_baseline_schema_versions_remain_upgradeable(tmp_path: Path) -> None:
    upgraded_cfg, _ = _migrate_config_dict(
        {"schema_version": MIN_UPGRADEABLE_CONFIG_SCHEMA_VERSION, "llm": {"provider": "openai"}},
        source_path=tmp_path / "config.yaml",
    )
    assert upgraded_cfg["schema_version"] == CONFIG_SCHEMA_VERSION

    config_path = tmp_path / "instance_config.yaml"
    config_path.write_text(
        f"schema_version: {MIN_UPGRADEABLE_INSTANCE_CONFIG_SCHEMA_VERSION}\n"
        "instance_name: v010-team\n"
        f"instance_root: {tmp_path}\n",
        encoding="utf-8",
    )
    status = inspect_instance_config_version(config_path)
    assert status.requires_intermediate_upgrade is False
    assert status.latest_version == INSTANCE_CONFIG_SCHEMA_VERSION


def test_resolve_splash_bind_target_reads_raw_yaml_and_env(tmp_path: Path) -> None:
    config_path = tmp_path / "instance_config.yaml"
    config_path.write_text(
        "schema_version: 12\nnetwork:\n  bind_host: 127.0.0.1\n  web_port: 19090\n",
        encoding="utf-8",
    )
    assert resolve_splash_bind_target(config_path, env={}) == ("127.0.0.1", 19090)
    assert resolve_splash_bind_target(
        config_path,
        env={"TEAM_WEB_HOST": "0.0.0.0", "TEAM_WEB_PORT": "18111"},
    ) == ("0.0.0.0", 18111)


def test_upgrade_guard_splash_app_serves_warning_and_blocks_login() -> None:
    async def _exercise() -> None:
        warning = build_upgrade_required_warning(detected_version=12, current_version="0.11.0")
        app = create_upgrade_guard_app(warning)
        async with TestClient(TestServer(app)) as client:
            shell = await client.get("/")
            assert shell.status == 200
            html = await shell.text()
            assert "chat-auth-upgrade-warning" in html
            assert "chat-auth-form" in html

            session = await client.get("/api/web-chat/session")
            assert session.status == 200
            payload = await session.json()
            assert payload["authenticated"] is False
            assert payload["upgrade_required"] is True
            assert payload["upgrade_warning"]["detected_schema_version"] == 12
            assert payload["upgrade_warning"]["required_release"] == "v0.10.0"
            assert any("v0.10.0" in step for step in payload["upgrade_warning"]["steps"])

            blocked_auth = await client.post("/api/web-chat/auth", json={"token": "any"})
            assert blocked_auth.status == 503
            blocked_payload = await blocked_auth.json()
            assert blocked_payload["upgrade_required"] is True

            css = await client.get("/styles.css")
            assert css.status == 200

    asyncio.run(_exercise())


def test_launchers_intercept_pre_010_config_before_nats_or_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import docker.launch_headless as launch_headless
    import docker.run_bundle as run_bundle

    config_path = tmp_path / "instance_config.yaml"
    original = (
        "schema_version: 12\n"
        "instance_name: legacy-09\n"
        f"instance_root: {tmp_path}\n"
        "transport:\n"
        "  nats_user: old_user\n"
        "  nats_password: old_password\n"
    )
    config_path.write_text(original, encoding="utf-8")

    captured: list[tuple[str, int]] = []

    def _fake_splash(status, *, env=None, logger=None):
        del env, logger
        captured.append((str(status.path), status.detected_version))
        return 2

    monkeypatch.setattr("assistant_gateway.upgrade_guard_web.serve_upgrade_required_splash", _fake_splash)
    monkeypatch.setattr(launch_headless, "_prepare_launcher_process", lambda: None)
    monkeypatch.setattr(run_bundle, "_prepare_bundle_launcher_process", lambda: None)

    monkeypatch.setattr("sys.argv", ["launch_headless.py", "--config", str(config_path)])
    assert launch_headless.main() == 2

    monkeypatch.setattr("sys.argv", ["run_bundle.py", "--config", str(config_path)])
    assert run_bundle.main() == 2

    assert captured == [
        (str(config_path.resolve()), 12),
        (str(config_path.resolve()), 12),
    ]
    assert config_path.read_text(encoding="utf-8") == original

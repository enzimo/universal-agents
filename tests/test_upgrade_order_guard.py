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
    inspect_config_version,
    load_config,
    migrate_config_file,
)
from runtime_settings.instance_config import (
    INSTANCE_CONFIG_SCHEMA_VERSION,
    MIN_UPGRADEABLE_INSTANCE_CONFIG_SCHEMA_VERSION,
    GatewayInstanceConfig,
    inspect_instance_config_version,
    migrate_instance_config_file,
)
from runtime_settings.upgrade_policy import build_upgrade_required_warning


_CLEARED_RUNTIME_ENV_KEYS = (
    "LLM_PROVIDER",
    "LLM_MODEL_ID",
    "LLM_STREAM",
    "LLM_REQUEST_TIMEOUT_SECONDS",
    "NATS_URL",
    "NATS_SERVERS",
    "NATS_USER",
    "NATS_USER_FILE",
    "NATS_PASSWORD",
    "NATS_PASSWORD_FILE",
    "NATS_CREDENTIALS_FILE",
    "POSTGRES_DSN",
    "POSTGRES_DSN_FILE",
    "LIVE_TEST_POSTGRES_DSN",
    "STORAGE_BACKEND",
    "SQLITE_DB_PATH",
    "TASK_HISTORY_DB_PATH",
    "PYTHON_ENVS_DIR",
    "SECURITY_LAYER_MODE",
    "SECURE_CLI_ENABLED",
    "NETWORK_PUBLIC_ORIGIN",
    "SECURE_TOOL_BROKER_INTERNAL_BASE_URL",
    "SECURE_TOOL_BROKER_PUBLIC_BASE_URL",
    "SECURE_TOOL_BROKER_PUBLIC_PORT",
    "SECURE_TOOL_BROKER_HOST",
    "SECURE_TOOL_BROKER_PORT",
    "SECURE_TOOL_BROKER_CREDENTIALS_DIR",
    "SECURE_TOOL_BROKER_CREDENTIAL_TEMPLATE_OVERRIDES_PATH",
    "USER_DOCS_BIND_HOST",
    "USER_DOCS_BIND_PORT",
    "USER_DOCS_BASE_URL",
    "USER_DOCS_ROOT",
    "USER_DOCS_SKILLS_DIR",
    "WEBSITE_APP_ENABLED",
    "WEBSITE_APP_BIND_HOST",
    "WEBSITE_APP_BIND_PORT",
    "WEBSITE_APP_BASE_URL",
    "WEBSITE_APP_SITES_DIR",
    "INTERNAL_WEBSITE_ENABLED",
    "INTERNAL_WEBSITE_BIND_HOST",
    "INTERNAL_WEBSITE_BIND_PORT",
    "INTERNAL_WEBSITE_PUBLIC_PORT",
    "INTERNAL_WEBSITE_BASE_URL",
    "INTERNAL_WEBSITE_DOCS_ROOT",
    "INTERNAL_WEBSITE_SKILLS_DIR",
    "INTERNAL_WEBSITE_SITES_DIR",
    "TEAM_INSTANCE_CONFIG",
    "TEAM_INSTANCE_ROOT",
)


@pytest.fixture(autouse=True)
def _isolate_upgrade_guard_runtime_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep host shell Universal Agents env overrides from leaking into startup tests."""
    for key in _CLEARED_RUNTIME_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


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


@pytest.mark.parametrize("supported_version", [MIN_UPGRADEABLE_CONFIG_SCHEMA_VERSION, 18, CONFIG_SCHEMA_VERSION])
def test_supported_minimal_config_yaml_startup_paths_are_not_refused_as_pre_010(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, supported_version: int
) -> None:
    """v0.10.0 (15), v0.11.0 (18), and current config.yaml load cleanly and follow expected startup behavior."""
    import assistant_cli
    import strands_main

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"schema_version: {supported_version}\nllm:\n  provider: openai\n",
        encoding="utf-8",
    )

    status = inspect_config_version(config_path)
    assert status.requires_intermediate_upgrade is False

    loaded = load_config(str(config_path), search_default_paths=False, ignore_nats_env=True)
    assert loaded.get("schema_version") == CONFIG_SCHEMA_VERSION
    assert loaded.get("llm.provider") == "openai"

    # Real non-interactive CLI onboarding with --base-config succeeds without UnsupportedUpgradeVersionError.
    instance_root = tmp_path / f"onboarded-{supported_version}"
    args = assistant_cli.build_parser().parse_args(
        [
            "onboard",
            "--instance-name",
            f"team{supported_version}",
            "--instance-root",
            str(instance_root),
            "--base-config",
            str(config_path),
            "--non-interactive",
        ]
    )
    assistant_cli._onboard(args)
    created = GatewayInstanceConfig.load(instance_root / "instance_config.yaml")
    assert created.schema_version == INSTANCE_CONFIG_SCHEMA_VERSION

    # Real strands_main._ensure_config_ready: older supported versions advise --migrate-config
    # (which then succeeds), while current schema returns the path directly.
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: False)
    if supported_version < CONFIG_SCHEMA_VERSION:
        with pytest.raises(SystemExit, match="--migrate-config"):
            strands_main._ensure_config_ready(str(config_path))
        migrated = migrate_config_file(config_path, create_backup=False)
        assert migrated.migrated_version == CONFIG_SCHEMA_VERSION
        assert strands_main._ensure_config_ready(str(config_path)) == str(config_path.resolve())
    else:
        assert strands_main._ensure_config_ready(str(config_path)) == str(config_path.resolve())


def test_fresh_startup_without_config_file_succeeds(tmp_path: Path) -> None:
    """Fresh installs without a config.yaml use defaults and onboard cleanly."""
    import assistant_cli
    import strands_main

    cfg = load_config(None, search_default_paths=False, ignore_nats_env=True)
    assert isinstance(cfg.to_dict(), dict)
    assert strands_main._ensure_config_ready(None) is None

    instance_root = tmp_path / "fresh-instance"
    args = assistant_cli.build_parser().parse_args(
        [
            "onboard",
            "--instance-name",
            "freshbot",
            "--instance-root",
            str(instance_root),
            "--non-interactive",
        ]
    )
    assistant_cli._onboard(args)
    created = GatewayInstanceConfig.load(instance_root / "instance_config.yaml")
    assert created.schema_version == INSTANCE_CONFIG_SCHEMA_VERSION


def test_minimal_configs_omitting_schema_version_fail_with_value_error_not_pre_010_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Configs omitting schema_version raise plain ValueError, never UnsupportedUpgradeVersionError or 0.9.x splash."""
    import assistant_cli
    import docker.launch_headless as launch_headless
    import docker.run_bundle as run_bundle
    import strands_main

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("llm:\n  provider: openai\n", encoding="utf-8")

    with pytest.raises(ValueError, match="config.yaml must declare schema_version") as cfg_exc:
        load_config(str(cfg_path), search_default_paths=False, ignore_nats_env=True)
    assert not isinstance(cfg_exc.value, UnsupportedUpgradeVersionError)

    with pytest.raises(ValueError, match="config.yaml must declare schema_version") as main_exc:
        strands_main._ensure_config_ready(str(cfg_path))
    assert not isinstance(main_exc.value, UnsupportedUpgradeVersionError)

    onboard_args = assistant_cli.build_parser().parse_args(
        [
            "onboard",
            "--instance-name",
            "noschema",
            "--instance-root",
            str(tmp_path / "noschema-instance"),
            "--base-config",
            str(cfg_path),
            "--non-interactive",
        ]
    )
    with pytest.raises(ValueError, match="config.yaml must declare schema_version") as onboard_exc:
        assistant_cli._onboard(onboard_args)
    assert not isinstance(onboard_exc.value, UnsupportedUpgradeVersionError)

    inst_path = tmp_path / "instance_config.yaml"
    inst_path.write_text(f"instance_name: noschema\ninstance_root: {tmp_path}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="instance_config.yaml must declare schema_version") as inst_exc:
        GatewayInstanceConfig.load_saved(inst_path)
    assert not isinstance(inst_exc.value, UnsupportedUpgradeVersionError)

    splash_called = False

    def _forbid_splash(*_args, **_kwargs):
        nonlocal splash_called
        splash_called = True
        return 99

    monkeypatch.setattr("assistant_gateway.upgrade_guard_web.serve_upgrade_required_splash", _forbid_splash)
    monkeypatch.setattr(launch_headless, "_prepare_launcher_process", lambda: None)
    monkeypatch.setattr(run_bundle, "_prepare_bundle_launcher_process", lambda: None)

    monkeypatch.setattr("sys.argv", ["launch_headless.py", "--config", str(inst_path)])
    assert launch_headless.main() == 2

    monkeypatch.setattr("sys.argv", ["run_bundle.py", "--config", str(inst_path)])
    assert run_bundle.main() == 2
    assert splash_called is False


@pytest.mark.parametrize("old_config_version", [1, 14])
def test_strands_main_refuses_pre_010_config_before_advising_migrate_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, old_config_version: int
) -> None:
    """strands_main refuses pre-0.10 config.yaml directly instead of advising --migrate-config."""
    import strands_main

    config_path = tmp_path / "config.yaml"
    original = f"schema_version: {old_config_version}\nllm:\n  provider: openai\n"
    config_path.write_text(original, encoding="utf-8")

    status = inspect_config_version(config_path)
    assert status.requires_intermediate_upgrade is True

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: False)
    with pytest.raises(UnsupportedUpgradeVersionError, match="Run upgrades in order"):
        strands_main._ensure_config_ready(str(config_path))
    with pytest.raises(UnsupportedUpgradeVersionError, match="v0.10.0"):
        strands_main._migrate_config_interactive(str(config_path), assume_yes=False)
    assert config_path.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("old_instance_version", [1, 12, 16])
def test_assistant_cli_refuses_pre_010_instance_config_before_advising_migrate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, old_instance_version: int
) -> None:
    """assistant_cli refuses pre-0.10 instance_config.yaml directly instead of advising migrate-config."""
    import assistant_cli

    config_path = tmp_path / "instance_config.yaml"
    original = (
        f"schema_version: {old_instance_version}\n"
        "instance_name: legacy-09\n"
        f"instance_root: {tmp_path}\n"
    )
    config_path.write_text(original, encoding="utf-8")

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: False)
    with pytest.raises(UnsupportedUpgradeVersionError, match="Run upgrades in order"):
        assistant_cli._migrate_instance_config_interactive(str(config_path))
    with pytest.raises(UnsupportedUpgradeVersionError, match="v0.10.0"):
        assistant_cli._migrate_config(str(config_path), assume_yes=False)
    assert config_path.read_text(encoding="utf-8") == original


@pytest.mark.parametrize(
    "supported_instance_version",
    [MIN_UPGRADEABLE_INSTANCE_CONFIG_SCHEMA_VERSION, 20, INSTANCE_CONFIG_SCHEMA_VERSION],
)
def test_launchers_pass_supported_v010_v011_and_current_instance_configs_past_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, supported_instance_version: int
) -> None:
    """v0.10.0 (17), v0.11.0 (20), and current (22) instance configs pass the launcher guard without splash."""
    import docker.launch_headless as launch_headless
    import docker.run_bundle as run_bundle

    config_path = tmp_path / "instance_config.yaml"
    config_path.write_text(
        f"schema_version: {supported_instance_version}\n"
        "instance_name: supported-team\n"
        f"instance_root: {tmp_path}\n",
        encoding="utf-8",
    )

    splash_called = False
    passed_guard: list[str] = []

    def _forbid_splash(*_args, **_kwargs):
        nonlocal splash_called
        splash_called = True
        return 99

    def _stop_after_headless_guard(_path: Path):
        passed_guard.append("launch_headless")
        raise FileNotFoundError("stop after upgrade guard")

    def _stop_after_bundle_guard(*_args, **_kwargs):
        passed_guard.append("run_bundle")
        raise ValueError("stop after upgrade guard")

    monkeypatch.setattr("assistant_gateway.upgrade_guard_web.serve_upgrade_required_splash", _forbid_splash)
    monkeypatch.setattr(launch_headless, "_prepare_launcher_process", lambda: None)
    monkeypatch.setattr(launch_headless, "build_activity_collector_command", _stop_after_headless_guard)
    monkeypatch.setattr(run_bundle, "_prepare_bundle_launcher_process", lambda: None)
    monkeypatch.setattr(run_bundle, "precheck_launch_nats_policy", _stop_after_bundle_guard)

    monkeypatch.setattr("sys.argv", ["launch_headless.py", "--config", str(config_path)])
    assert launch_headless.main() == 2

    monkeypatch.setattr("sys.argv", ["run_bundle.py", "--config", str(config_path)])
    assert run_bundle.main() == 2

    assert splash_called is False
    assert passed_guard == ["launch_headless", "run_bundle"]


def test_cli_entry_points_exit_cleanly_without_traceback_on_pre_010_configs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """assistant_cli.main() and strands_main.main() turn pre-0.10 refusals into a clean SystemExit."""
    import assistant_cli
    import strands_main

    inst_path = tmp_path / "instance_config.yaml"
    inst_path.write_text(
        f"schema_version: 12\ninstance_name: legacy-09\ninstance_root: {tmp_path}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: False)
    monkeypatch.setattr(assistant_cli, "_prepare_cli_process", lambda: None)
    monkeypatch.setattr("sys.argv", ["assistant_cli.py", "migrate-config", "--config", str(inst_path)])
    with pytest.raises(SystemExit) as cli_exc:
        assistant_cli.main()
    assert "Run upgrades in order" in str(cli_exc.value)
    assert "v0.10.0" in str(cli_exc.value)

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("schema_version: 10\nllm:\n  provider: openai\n", encoding="utf-8")
    monkeypatch.setattr(strands_main, "adopt_process_run", lambda: None)
    monkeypatch.setattr(strands_main, "_prepare_agent_process", lambda: None)
    monkeypatch.setattr("sys.argv", ["strands_main.py", "--config", str(cfg_path), "--migrate-config"])
    with pytest.raises(SystemExit) as main_exc:
        strands_main.main()
    assert "Run upgrades in order" in str(main_exc.value)
    assert "v0.10.0" in str(main_exc.value)


def test_upgrade_guard_splash_fails_fast_when_env_opt_in_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """TEAM_FAIL_FAST_ON_UNSUPPORTED_UPGRADE=1 exits with code 2 immediately without binding the splash server."""
    import logging
    import assistant_gateway.upgrade_guard_web as upgrade_guard_web

    config_path = tmp_path / "instance_config.yaml"
    config_path.write_text(
        f"schema_version: 12\ninstance_name: legacy-09\ninstance_root: {tmp_path}\n",
        encoding="utf-8",
    )
    status = inspect_instance_config_version(config_path)
    assert status.requires_intermediate_upgrade is True

    monkeypatch.setattr(
        upgrade_guard_web,
        "run_upgrade_guard_web",
        lambda **_kwargs: pytest.fail("splash HTTP server must not start under fail-fast"),
    )
    caplog.set_level(logging.ERROR)
    rc = upgrade_guard_web.serve_upgrade_required_splash(
        status,
        env={"TEAM_FAIL_FAST_ON_UNSUPPORTED_UPGRADE": "1"},
    )
    assert rc == 2
    assert "event=upgrade_order_required" in caplog.text

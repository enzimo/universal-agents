from __future__ import annotations

import json
import os
import shlex
import logging
from pathlib import Path
import subprocess
import sys
import types

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import docker.run_bundle as run_bundle_module
from runtime_settings.instance_config import GatewayInstanceConfig
from storage.postgres_connection import BUNDLED_POSTGRES_ADDRESS_ENV
from ua_kernel.nats_service_config import (
    BUNDLED_NATS_STORE_DIR_ENV,
    INTERNAL_NATS_HOST,
    INTERNAL_NATS_PORT,
    bundled_nats_store_dir,
    local_nats_url,
)
from docker.run_bundle import (
    BUNDLE_HEADLESS_SHUTDOWN_TIMEOUT_SECONDS,
    BUNDLE_NATS_SHUTDOWN_TIMEOUT_SECONDS,
    BUNDLE_POSTGRES_SHUTDOWN_TIMEOUT_SECONDS,
    BUNDLE_STOP_GRACE_SECONDS,
    INTERNAL_POSTGRES_HOST,
    INTERNAL_POSTGRES_PORT,
    build_bundle_runtime_env,
    run_supervised_bundle,
)


def _make_config(tmp_path: Path, **kwargs: object) -> GatewayInstanceConfig:
    defaults: dict[str, object] = {
        "instance_name": "bundle-test",
        "instance_root": str(tmp_path / "instance"),
        "team_id": "team_bundle",
        "timezone": "America/Chicago",
    }
    defaults.update(kwargs)
    return GatewayInstanceConfig.create(**defaults)


@pytest.mark.parametrize("dsn_source", ["environment", "hand_edited_file"])
def test_bundle_env_points_every_process_at_the_bundled_nats_and_postgres(
    tmp_path: Path, dsn_source: str
) -> None:
    operator_dsn = "postgresql://team:secret@db.example:5544/team_agents"
    config = _make_config(tmp_path, manager_storage_backend="postgres")
    saved_path = config.save()
    effective_env = {
        "NATS_URL": "tls://nats.external:4223",
        "NATS_SERVERS": "tls://nats.external:4223",
    }
    if dsn_source == "environment":
        effective_env["POSTGRES_DSN"] = operator_dsn
    else:
        # Connection strings are never saved, but an operator may type one in.
        raw = yaml.safe_load(saved_path.read_text(encoding="utf-8"))
        raw["state"]["storage"]["postgres"] = {"dsn": operator_dsn}
        saved_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    saved_bytes = saved_path.read_bytes()
    config = GatewayInstanceConfig.load_saved(saved_path)

    runtime_env = build_bundle_runtime_env(config, base_env=effective_env, ambient_env={})
    loaded = GatewayInstanceConfig.load_for_process(saved_path, env=runtime_env)

    local = f"nats://{INTERNAL_NATS_HOST}:{INTERNAL_NATS_PORT}"
    bundled_dsn = f"postgresql://team:secret@{INTERNAL_POSTGRES_HOST}:{INTERNAL_POSTGRES_PORT}/team_agents"
    assert runtime_env["NATS_URL"] == local and runtime_env["NATS_SERVERS"] == local
    assert runtime_env["NATS_JETSTREAM_ENABLED"] == "true"
    assert runtime_env[BUNDLED_POSTGRES_ADDRESS_ENV] == f"{INTERNAL_POSTGRES_HOST}:{INTERNAL_POSTGRES_PORT}"
    assert runtime_env["POSTGRES_DSN"] == bundled_dsn
    assert loaded.transport.type == "nats"
    assert loaded.transport.nats_servers == [local]
    assert loaded.resolve_manager_storage_settings(env=runtime_env).postgres_dsn == bundled_dsn
    assert loaded.resolve_state_storage_settings(env=runtime_env).postgres_dsn == bundled_dsn
    # Nothing is written: the saved file keeps the operator's own values.
    assert saved_path.read_bytes() == saved_bytes


def test_bundle_env_adds_only_its_own_details_to_the_container_environment(tmp_path: Path) -> None:
    """Copies of saved settings stay out, so the launcher can recompute them on a restart."""

    from docker.launch_headless import build_process_env

    config = _make_config(tmp_path)
    config.llm.provider = "litellm"
    config.llm.model_id = "old/model"
    ambient = {"PATH": "/usr/bin", "OPERATOR_SETTING": "kept"}
    effective_env = build_process_env(config, env_path=None, base_env=ambient)
    assert effective_env["LLM_MODEL_ID"] == "old/model"

    runtime_env = build_bundle_runtime_env(config, base_env=effective_env, ambient_env=ambient)

    assert "LLM_MODEL_ID" not in runtime_env
    assert runtime_env["OPERATOR_SETTING"] == "kept"


@pytest.mark.parametrize("bundled_nats_enabled", [True, False])
def test_bundle_env_drops_a_store_folder_the_container_supplied(
    tmp_path: Path, bundled_nats_enabled: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """Only the bundle's own start of its server sets it (``start_local_nats``), after this."""

    config = _make_config(tmp_path)
    ambient = {"PATH": "/usr/bin", BUNDLED_NATS_STORE_DIR_ENV: "/srv/old-nats/data"}
    effective_env = {"NATS_URL": "tls://nats.operator:4333", "NATS_SERVERS": "tls://nats.operator:4333"}

    with caplog.at_level(logging.WARNING, logger="docker.run_bundle"):
        runtime_env = build_bundle_runtime_env(
            config, base_env=effective_env, ambient_env=ambient, bundled_nats_enabled=bundled_nats_enabled
        )

    assert BUNDLED_NATS_STORE_DIR_ENV not in runtime_env
    assert "event=bundled_nats_marker_dropped" in caplog.text


def test_start_local_nats_writes_operator_mode_config_with_private_permissions(
    tmp_path: Path, monkeypatch
) -> None:
    popen_command: list[str] = []
    popen_env: dict[str, str] = {}

    class FakeProcess:
        def poll(self):
            return None

    def fake_popen(command, **kwargs):
        popen_command.extend(command)
        popen_env.update(kwargs["env"])
        return FakeProcess()

    monkeypatch.setattr(
        "docker.nats_service.shutil.which", lambda name: "/usr/local/bin/nats-server"
    )
    monkeypatch.setattr(
        "docker.nats_service.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, stdout="nats-server: v2.15.3\n", stderr=""
        ),
    )
    monkeypatch.setattr("docker.nats_service.subprocess.Popen", fake_popen)
    monkeypatch.setattr(
        "docker.nats_service._wait_for_nats_ready", lambda *args, **kwargs: None
    )

    from docker.nats_service import start_local_nats
    from ua_kernel.instance_layout import InstanceLayout

    layout = InstanceLayout.at(tmp_path / "instance")
    process = start_local_nats(
        env={"WEB_CHAT_AUTH_TOKEN": "web", "PATH": "/usr/bin"},
        logger=logging.getLogger("test"),
        cwd=Path.cwd(),
        partitions=96,
        layout=layout,
        service_root=tmp_path / "nats",
    )

    assert isinstance(process, FakeProcess)
    # nats-server gets no runtime secrets.
    assert popen_env == {"PATH": "/usr/bin"}
    config_path = Path(popen_command[popen_command.index("-c") + 1])
    assert config_path == tmp_path / "nats" / "auth" / "nats-server.conf"
    conf = json.loads(config_path.read_text(encoding="utf-8"))
    assert conf["resolver"]["type"] == "full"
    assert "resolver_preload" in conf
    assert config_path.stat().st_mode & 0o777 == 0o600
    assert (tmp_path / "nats" / "auth").stat().st_mode & 0o777 == 0o700
    assert (tmp_path / "nats" / "jwt").stat().st_mode & 0o777 == 0o700
    assert (layout.trust_authority_dir / "nats-bundled-operator.json").stat().st_mode & 0o777 == 0o600
    assert (layout.trust_authority_dir / "nats-account-signing.json").stat().st_mode & 0o777 == 0o600


def test_start_local_nats_reuses_operator_keys_across_restarts(tmp_path: Path, monkeypatch) -> None:
    class FakeProcess:
        def poll(self):
            return None

    monkeypatch.setattr(
        "docker.nats_service.shutil.which", lambda name: "/usr/local/bin/nats-server"
    )
    monkeypatch.setattr(
        "docker.nats_service.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, stdout="nats-server: v2.15.3\n", stderr=""),
    )
    monkeypatch.setattr("docker.nats_service.subprocess.Popen", lambda command, **kwargs: FakeProcess())
    monkeypatch.setattr("docker.nats_service._wait_for_nats_ready", lambda *args, **kwargs: None)

    from custom_transport.protocol1.nats_operator import (
        load_bundled_nats_operator_keys,
        load_nats_account_signing_keys,
    )
    from docker.nats_service import start_local_nats
    from ua_kernel.instance_layout import InstanceLayout

    layout = InstanceLayout.at(tmp_path / "instance")
    first_env: dict[str, str] = {}
    start_local_nats(
        env=first_env,
        logger=logging.getLogger("test"),
        cwd=Path.cwd(),
        partitions=96,
        layout=layout,
        service_root=tmp_path / "nats",
    )
    first_op = load_bundled_nats_operator_keys(layout)
    first_signing = load_nats_account_signing_keys(layout)
    assert first_op is not None

    second_env: dict[str, str] = {}
    start_local_nats(
        env=second_env,
        logger=logging.getLogger("test"),
        cwd=Path.cwd(),
        partitions=96,
        layout=layout,
        service_root=tmp_path / "nats",
    )
    second_op = load_bundled_nats_operator_keys(layout)
    second_signing = load_nats_account_signing_keys(layout)
    assert second_op is not None
    assert second_op.operator_key.public_key == first_op.operator_key.public_key
    assert second_signing.signing_key.public_key == first_signing.signing_key.public_key
    assert second_env == {BUNDLED_NATS_STORE_DIR_ENV: str(tmp_path / "nats" / "data")}


@pytest.mark.parametrize(
    "legacy_env",
    [
        {"NATS_PASSWORD": "super-secret"},
        {"NATS_USER": "team", "NATS_PASSWORD": "super-secret"},
        {"NATS_PASSWORD_FILE": "/run/secrets/nats_password"},
        {"NATS_USER_FILE": "/run/secrets/nats_user"},
    ],
)
def test_start_local_nats_refuses_removed_shared_login_vars(
    tmp_path: Path, monkeypatch, legacy_env: dict[str, str]
) -> None:
    monkeypatch.setattr(
        "docker.nats_service.shutil.which", lambda name: "/usr/local/bin/nats-server"
    )
    monkeypatch.setattr(
        "docker.nats_service.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, stdout="nats-server: v2.15.3\n", stderr=""
        ),
    )

    from docker.nats_service import start_local_nats
    from ua_kernel.instance_layout import InstanceLayout

    with pytest.raises(ValueError, match="removed in 0.10"):
        start_local_nats(
            env=dict(legacy_env),
            logger=types.SimpleNamespace(
                info=lambda *args: None, warning=lambda *args: None
            ),
            cwd=Path.cwd(),
            partitions=96,
            layout=InstanceLayout.at(tmp_path / "instance"),
            service_root=tmp_path / "nats",
        )


def test_the_bundles_nats_start_hands_the_headless_launcher_its_store_folder(
    tmp_path: Path, monkeypatch
) -> None:
    """The launcher runs with its own NATS start turned off, so the folder must come from here."""

    config = _make_config(tmp_path)
    config.save()  # the bundle upgrades the saved file once the id check passed
    headless_env: dict[str, str] = {}

    class FakeProcess:
        def __init__(self, name: str):
            self.name = name
            self.pid = 4222
            self.terminated = False

        def poll(self):
            if self.terminated or self.name == "headless":
                return 0
            return None

        def terminate(self) -> None:
            self.terminated = True

    def fake_popen(command, **kwargs):
        if command[0] == "nats-server":
            return FakeProcess("nats")
        headless_env.update(kwargs["env"])
        return FakeProcess("headless")

    # The real start_local_nats, without a real server.
    monkeypatch.setattr("docker.nats_service.shutil.which", lambda name: "/usr/local/bin/nats-server")
    monkeypatch.setattr(
        "docker.nats_service.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, stdout="nats-server: v2.15.3\n", stderr=""),
    )
    monkeypatch.setattr("docker.nats_service._wait_for_nats_ready", lambda *args, **kwargs: None)
    monkeypatch.setattr("docker.run_bundle.subprocess.Popen", fake_popen)
    monkeypatch.setattr(
        "docker.run_bundle._bundle_paths", lambda: types.SimpleNamespace(nats_root=tmp_path / "nats")
    )
    monkeypatch.setattr("docker.run_bundle.start_postgres", lambda: None)
    monkeypatch.setattr("docker.run_bundle.seed_postgres_from_targets", lambda targets: None)
    monkeypatch.setattr("docker.run_bundle.build_launch_headless_command", lambda *args, **kwargs: ["headless"])
    monkeypatch.setattr(
        "docker.run_bundle.terminate_process", lambda process, name, **_kwargs: process.terminate()
    )
    monkeypatch.setattr("docker.run_bundle.time.sleep", lambda _seconds: None)

    # The runtime environment main() builds when the bundle runs its own NATS.
    runtime_env = {
        "TEAM_LOCAL_NATS_ENABLED": "false",
        "NATS_URL": local_nats_url(),
        "NATS_SERVERS": local_nats_url(),
    }
    assert run_supervised_bundle(config=config, runtime_env=runtime_env, env_path=None, gateway_args=[]) == 0

    store = tmp_path / "nats" / "data"
    assert headless_env["TEAM_LOCAL_NATS_ENABLED"] == "false"
    assert headless_env[BUNDLED_NATS_STORE_DIR_ENV] == str(store)
    assert bundled_nats_store_dir(headless_env) == store


def _run_entrypoint_with_secret_env(tmp_path: Path, secret_env: dict[str, str]):
    """Run the entrypoint with a stub launcher that records the secret variables it received.

    The stub ``python`` hands the entrypoint's secret check to the real
    interpreter, so the check runs for real, and records the environment of
    the launcher call that follows.
    """

    app_root = tmp_path / "app"
    (app_root / "docker").mkdir(parents=True)
    (app_root / "docker" / "launch_headless.py").write_text("", encoding="utf-8")
    python_dir = tmp_path / "bin"
    python_dir.mkdir()
    (python_dir / "python").write_text(
        "#!/bin/sh\n"
        'case "$1" in */env_secrets.py) exec ' + shlex.quote(sys.executable) + ' "$@" ;; esac\n'
        'printf \'%s|%s|%s|%s\' "${WEB_CHAT_AUTH_TOKEN-unset}" "${WEB_CHAT_AUTH_TOKEN_FILE-unset}" '
        '"${OPENAI_API_KEY-unset}" "${OPENAI_API_KEY_FILE-unset}" '
        '> "$CAPTURE_FILE"\n',
        encoding="utf-8",
    )
    subprocess.run(["chmod", "+x", str(python_dir / "python")], check=True)
    instance_root = tmp_path / "instance"
    instance_root.mkdir()
    (instance_root / "instance_config.yaml").write_text(
        "instance_name: test\nschema_version: 1\n", encoding="utf-8"
    )
    capture_path = tmp_path / "captured.txt"
    result = subprocess.run(
        ["sh", str(Path.cwd() / "docker" / "entrypoint.sh"), "run", "--no-apps"],
        cwd=Path.cwd(),
        env={
            "PATH": f"{python_dir}:{os.environ['PATH']}",
            "CAPTURE_FILE": str(capture_path),
            "TEAM_APP_ROOT": str(app_root),
            "TEAM_DOCKER_IMAGE_MODE": "standard",
            "TEAM_INSTANCE_ROOT": str(instance_root),
            **secret_env,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    return result, capture_path


def test_entrypoint_refuses_a_secret_set_both_directly_and_as_a_file(tmp_path: Path) -> None:
    web_chat_secret = tmp_path / "web_chat_token"
    web_chat_secret.write_text("from-secret\n", encoding="utf-8")

    result, capture_path = _run_entrypoint_with_secret_env(
        tmp_path,
        {
            "WEB_CHAT_AUTH_TOKEN": "direct",
            "WEB_CHAT_AUTH_TOKEN_FILE": str(web_chat_secret),
        },
    )

    assert result.returncode == 2
    assert "Both WEB_CHAT_AUTH_TOKEN and WEB_CHAT_AUTH_TOKEN_FILE are set" in result.stderr
    assert "direct" not in result.stderr
    assert not capture_path.exists()


def test_entrypoint_refuses_a_secret_file_that_does_not_exist(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"

    result, capture_path = _run_entrypoint_with_secret_env(
        tmp_path, {"OPENAI_API_KEY_FILE": str(missing)}
    )

    assert result.returncode == 2
    assert f"OPENAI_API_KEY_FILE points to a missing file: {missing}" in result.stderr
    assert not capture_path.exists()


@pytest.mark.parametrize("how", ["secret_files", "direct"])
def test_bundle_process_env_refuses_removed_nats_shared_login(tmp_path: Path, how: str) -> None:
    """Shared NATS_USER/NATS_PASSWORD (plain or _FILE) is refused by build_process_env."""

    from docker.launch_headless import build_process_env

    container_env: dict[str, str] = {}
    if how == "secret_files":
        (tmp_path / "user").write_text("operator-user\n", encoding="utf-8")
        (tmp_path / "pass").write_text("operator-pass\n", encoding="utf-8")
        container_env = {"NATS_USER_FILE": str(tmp_path / "user"), "NATS_PASSWORD_FILE": str(tmp_path / "pass")}
    else:
        container_env = {"NATS_USER": "operator-user", "NATS_PASSWORD": "operator-pass"}
    config = _make_config(tmp_path)

    with pytest.raises(ValueError, match="removed in 0.10"):
        build_process_env(config, env_path=None, base_env=container_env)


def test_bundled_postgres_address_is_not_replaced_by_a_secret_file(tmp_path: Path) -> None:
    """The bundle's own PostgreSQL address reaches the launcher's processes even when the operator's
    connection string came from POSTGRES_DSN_FILE."""

    from docker.launch_headless import build_process_env

    (tmp_path / "dsn").write_text("postgresql://team:secret@db.example:5544/team_agents\n", encoding="utf-8")
    config = _make_config(
        tmp_path,
        manager_storage_backend="postgres",
        manager_storage_postgres_dsn="postgresql://team:secret@db.example:5544/team_agents",
    )
    effective_env = build_process_env(config, env_path=None, base_env={"POSTGRES_DSN_FILE": str(tmp_path / "dsn")})
    runtime_env = build_bundle_runtime_env(
        config, base_env=effective_env, ambient_env={"POSTGRES_DSN_FILE": str(tmp_path / "dsn")}
    )
    child_env = build_process_env(config, env_path=None, base_env=dict(runtime_env))

    assert "POSTGRES_DSN_FILE" not in runtime_env
    assert f"{INTERNAL_POSTGRES_HOST}:{INTERNAL_POSTGRES_PORT}" in child_env["POSTGRES_DSN"]


def test_run_bundle_refuses_removed_signing_keys_and_nats_auth_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_bundle and build_process_env refuse retired signing keys and NATS auth vars fail-closed."""

    config = _make_config(tmp_path)
    config.layout.control_dir.mkdir(parents=True, exist_ok=True)
    env_file = config.layout.team_env_path
    config.launch.env_file_path = str(env_file)
    config_path = config.save()
    original_yaml = config_path.read_text(encoding="utf-8")

    # 1. Removed signing keys are refused before starting the bundle and never reach bundled Postgres.
    env_file.write_text("ACCESS_GATEWAY_SIGNING_KEY=gw-old:AAAA\nSECURE_TOOL_BROKER_TOKEN=stb_test\n", encoding="utf-8")
    monkeypatch.setenv("TEAM_BUNDLE_SERVICE_ROOT", str(tmp_path / "services"))
    monkeypatch.setenv("ACCESS_GATEWAY_SIGNING_KEY", "gw-ambient:CCCC")
    assert "ACCESS_GATEWAY_SIGNING_KEY" not in run_bundle_module._postgres_environment()
    monkeypatch.setattr(run_bundle_module, "run_supervised_bundle", lambda **_kw: pytest.fail("must not start"))
    monkeypatch.setattr(sys, "argv", ["run_bundle.py", "--config", str(config_path)])
    assert run_bundle_module.main() == 2
    assert config_path.read_text(encoding="utf-8") == original_yaml

    # 2. Direct build_process_env also refuses removed signing keys and removed NATS auth vars.
    with pytest.raises(ValueError, match="ACCESS_GATEWAY_SIGNING_KEY"):
        run_bundle_module.build_process_env(
            config,
            env_path=None,
            base_env={"ACCESS_GATEWAY_SIGNING_KEY": "gw-ambient:CCCC"},
        )
    with pytest.raises(ValueError, match="NATS_USER"):
        run_bundle_module.build_process_env(
            config,
            env_path=None,
            base_env={"NATS_USER": "legacy-user"},
        )


def test_compose_install_and_run_bundle_shutdown_budget_fit_stop_grace_period() -> None:
    """docker-compose.yml, install.sh, and run_bundle.py share one 35s stop-grace budget (A1, C01, C02)."""

    repo_root = Path(__file__).resolve().parents[1]
    compose = yaml.safe_load((repo_root / "docker-compose.yml").read_text(encoding="utf-8"))
    grace_raw = str(compose["services"]["ua"]["stop_grace_period"]).strip()
    assert grace_raw == f"{BUNDLE_STOP_GRACE_SECONDS}s"
    grace_seconds = float(grace_raw[:-1])

    assert BUNDLE_HEADLESS_SHUTDOWN_TIMEOUT_SECONDS == 25.0
    assert BUNDLE_NATS_SHUTDOWN_TIMEOUT_SECONDS == 4.0
    assert BUNDLE_POSTGRES_SHUTDOWN_TIMEOUT_SECONDS == 4.0
    # 1s main-loop poll sleep + sequential headless, NATS, and Postgres shutdown timeouts.
    total_budget = (
        1.0
        + BUNDLE_HEADLESS_SHUTDOWN_TIMEOUT_SECONDS
        + BUNDLE_NATS_SHUTDOWN_TIMEOUT_SECONDS
        + BUNDLE_POSTGRES_SHUTDOWN_TIMEOUT_SECONDS
    )
    assert total_budget <= grace_seconds

    install_sh = (repo_root / "install.sh").read_text(encoding="utf-8")
    assert f"--stop-timeout {BUNDLE_STOP_GRACE_SECONDS}" in install_sh


def test_run_supervised_bundle_terminates_headless_nats_postgres_with_budgeted_timeouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_supervised_bundle stops bundle-headless (25s), nats (4s), then postgres (4s) in order (A1, C01)."""

    config = _make_config(
        tmp_path,
        manager_storage_backend="postgres",
        manager_storage_postgres_dsn="postgresql://team:secret@127.0.0.1:5432/team_agents",
    )
    config.save()

    class _FakeProc:
        def __init__(self, name: str, exit_code: int | None = None) -> None:
            self.name = name
            self._code = exit_code

        def poll(self) -> int | None:
            return self._code

    pg_proc = _FakeProc("postgres")
    nats_proc = _FakeProc("nats")
    headless_proc = _FakeProc("headless", exit_code=0)
    terminated: list[tuple[str, float | None]] = []

    monkeypatch.setattr(run_bundle_module, "start_postgres", lambda: pg_proc)
    monkeypatch.setattr(run_bundle_module, "prepare_bundle_config", lambda *_a, **_kw: None)
    monkeypatch.setattr(run_bundle_module, "start_local_nats", lambda **_kw: nats_proc)
    monkeypatch.setattr(run_bundle_module, "seed_postgres_from_targets", lambda _targets: None)
    monkeypatch.setattr(run_bundle_module, "build_launch_headless_command", lambda *_a, **_kw: ["headless"])
    monkeypatch.setattr(run_bundle_module.subprocess, "Popen", lambda *_a, **_kw: headless_proc)
    monkeypatch.setattr(run_bundle_module.signal, "signal", lambda *_a, **_kw: None)
    monkeypatch.setattr(run_bundle_module.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        run_bundle_module,
        "terminate_process",
        lambda process, name, *, timeout_seconds=None: terminated.append((name, timeout_seconds)),
    )

    runtime_env = {
        "NATS_URL": local_nats_url(),
        "NATS_SERVERS": local_nats_url(),
        "POSTGRES_DSN": "postgresql://team:secret@127.0.0.1:5432/team_agents",
    }
    assert run_supervised_bundle(config=config, runtime_env=runtime_env, env_path=None, gateway_args=[]) == 0
    assert terminated == [
        ("bundle-headless", 25.0),
        ("nats", 4.0),
        ("postgres", 4.0),
    ]


def test_bundle_closes_postgres_pools_after_config_prep_and_before_stopping_postgres(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C65: prepare_bundle_config closes pooled connections (even on exception),
    and run_supervised_bundle closes pooled connections before terminating bundled PostgreSQL."""
    import storage.postgres_connection as pg_conn

    config = _make_config(
        tmp_path,
        manager_storage_backend="postgres",
        manager_storage_postgres_dsn="postgresql://team:secret@127.0.0.1:5432/team_agents",
    )
    config.save()

    events: list[str] = []
    monkeypatch.setattr(pg_conn, "close_postgres_pools", lambda *_a, **_kw: events.append("close_pools"))
    monkeypatch.setattr(run_bundle_module, "ensure_instance_config_ready_for_headless_launch", lambda *_a, **_kw: None)

    # 1. prepare_bundle_config closes pools on normal completion.
    assert run_bundle_module.prepare_bundle_config(config, {}) is None
    assert events == ["close_pools"]

    # 2. prepare_bundle_config also closes pools when config prep raises.
    events.clear()

    def _boom(*_a: object, **_kw: object) -> str | None:
        raise RuntimeError("config prep failed")

    monkeypatch.setattr(run_bundle_module, "ensure_instance_config_ready_for_headless_launch", _boom)
    with pytest.raises(RuntimeError, match="config prep failed"):
        run_bundle_module.prepare_bundle_config(config, {})
    assert events == ["close_pools"]

    # 3. run_supervised_bundle calls close_postgres_pools BEFORE terminate_process(postgres, ...).
    events.clear()

    class _FakeProc:
        def __init__(self, name: str, exit_code: int | None = None) -> None:
            self.name = name
            self._code = exit_code

        def poll(self) -> int | None:
            return self._code

    pg_proc = _FakeProc("postgres")
    nats_proc = _FakeProc("nats")
    headless_proc = _FakeProc("headless", exit_code=0)

    monkeypatch.setattr(run_bundle_module, "start_postgres", lambda: pg_proc)
    monkeypatch.setattr(run_bundle_module, "prepare_bundle_config", lambda *_a, **_kw: None)
    monkeypatch.setattr(run_bundle_module, "start_local_nats", lambda **_kw: nats_proc)
    monkeypatch.setattr(run_bundle_module, "seed_postgres_from_targets", lambda _targets: None)
    monkeypatch.setattr(run_bundle_module, "build_launch_headless_command", lambda *_a, **_kw: ["headless"])
    monkeypatch.setattr(run_bundle_module.subprocess, "Popen", lambda *_a, **_kw: headless_proc)
    monkeypatch.setattr(run_bundle_module.signal, "signal", lambda *_a, **_kw: None)
    monkeypatch.setattr(run_bundle_module.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        run_bundle_module,
        "terminate_process",
        lambda process, name, *, timeout_seconds=None: events.append(f"terminate:{name}"),
    )

    runtime_env = {
        "NATS_URL": local_nats_url(),
        "NATS_SERVERS": local_nats_url(),
        "POSTGRES_DSN": "postgresql://team:secret@127.0.0.1:5432/team_agents",
    }
    assert run_supervised_bundle(config=config, runtime_env=runtime_env, env_path=None, gateway_args=[]) == 0
    assert events == [
        "terminate:bundle-headless",
        "terminate:nats",
        "close_pools",
        "terminate:postgres",
    ]


def test_start_postgres_passes_max_connections_200(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F4: Bundled PostgreSQL raises max_connections to 200 for pooled multi-process workloads."""
    from types import SimpleNamespace
    import docker.run_bundle as run_bundle_module

    captured: dict[str, object] = {}

    class _FakeProc:
        def poll(self) -> int | None:
            return None

    fake_paths = SimpleNamespace(postgres_data=tmp_path / "pgdata")
    monkeypatch.setattr(run_bundle_module, "initialize_postgres_data_dir", lambda: None)
    monkeypatch.setattr(run_bundle_module, "_bundle_paths", lambda: fake_paths)
    monkeypatch.setattr(run_bundle_module, "_resolve_postgres_binary", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(run_bundle_module, "_postgres_environment", lambda: {"PATH": "/usr/bin"})
    monkeypatch.setattr(run_bundle_module, "_wait_for_postgres_pm_ready", lambda **_kw: None)
    monkeypatch.setattr(run_bundle_module, "_wait_for_ready", lambda *_a, **_kw: None)

    def _fake_popen(command: list[str], **_kw: object) -> _FakeProc:
        captured["command"] = command
        return _FakeProc()

    monkeypatch.setattr(run_bundle_module.subprocess, "Popen", _fake_popen)
    run_bundle_module.start_postgres()

    command = captured["command"]
    assert isinstance(command, list)
    shell_cmd = command[-1]
    assert "-c max_connections=200" in shell_cmd


def test_seed_postgres_from_targets_handles_multiple_databases_without_closing_outer_cursor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Seeding multiple Postgres targets must not shadow and close the outer admin cursor/connection."""
    import psycopg
    from docker.run_bundle import BundlePostgresTarget, seed_postgres_from_targets

    executed: list[tuple[str, str]] = []

    class _FakeCursor:
        def __init__(self, dsn: str) -> None:
            self._dsn = dsn
            self.closed = False

        def __enter__(self) -> "_FakeCursor":
            return self

        def __exit__(self, *_exc: object) -> None:
            self.closed = True

        def execute(self, query: object, params: object = None) -> None:
            if self.closed:
                raise RuntimeError(f"cursor already closed on {self._dsn}")
            rendered = query.as_string(None) if hasattr(query, "as_string") else str(query)
            if params is not None:
                rendered = f"{rendered} {params}"
            executed.append((self._dsn, rendered))

        def fetchone(self) -> None:
            if self.closed:
                raise RuntimeError(f"cursor already closed on {self._dsn}")
            return None

    class _FakeConnection:
        def __init__(self, dsn: str) -> None:
            self._dsn = dsn
            self.closed = False

        def __enter__(self) -> "_FakeConnection":
            return self

        def __exit__(self, *_exc: object) -> None:
            self.closed = True

        def cursor(self) -> _FakeCursor:
            if self.closed:
                raise RuntimeError(f"connection already closed on {self._dsn}")
            return _FakeCursor(self._dsn)

    monkeypatch.setattr(psycopg, "connect", lambda dsn, **_kw: _FakeConnection(dsn))

    targets = [
        BundlePostgresTarget(
            dsn="postgresql://mgr:pw1@127.0.0.1:5432/manager_db",
            database_name="manager_db",
            username="mgr",
            password="pw1",
        ),
        BundlePostgresTarget(
            dsn="postgresql://gw:pw2@127.0.0.1:5432/state_db",
            database_name="state_db",
            username="gw",
            password="pw2",
        ),
    ]
    seed_postgres_from_targets(targets)

    admin_postgres_dsn = "postgresql://postgres@127.0.0.1:5432/postgres"
    assert (admin_postgres_dsn, 'CREATE DATABASE "manager_db" OWNER "mgr"') in executed
    assert (admin_postgres_dsn, 'CREATE DATABASE "state_db" OWNER "gw"') in executed
    assert ("postgresql://postgres@127.0.0.1:5432/manager_db", "CREATE EXTENSION IF NOT EXISTS vector") in executed
    assert ("postgresql://postgres@127.0.0.1:5432/state_db", "CREATE EXTENSION IF NOT EXISTS vector") in executed
    assert (targets[0].dsn, "SELECT 1") in executed
    assert (targets[1].dsn, "SELECT 1") in executed


@pytest.mark.parametrize("failing_stage", ["pm_ready", "pg_isready"])
def test_start_postgres_terminates_process_on_readiness_failure_and_tracks_process_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing_stage: str
) -> None:
    """start_postgres must pass process to _wait_for_ready and terminate it on any readiness failure."""
    fake_paths = types.SimpleNamespace(postgres_data=tmp_path / "pgdata")
    terminated: list[tuple[object, str, float | None]] = []
    wait_for_ready_kwargs: dict[str, object] = {}

    class _FakeProc:
        pid = 54321

        def poll(self) -> int | None:
            return None

    proc = _FakeProc()
    monkeypatch.setattr(run_bundle_module, "initialize_postgres_data_dir", lambda: None)
    monkeypatch.setattr(run_bundle_module, "_bundle_paths", lambda: fake_paths)
    monkeypatch.setattr(run_bundle_module, "_resolve_postgres_binary", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(run_bundle_module, "_postgres_environment", lambda: {"PATH": "/usr/bin"})
    monkeypatch.setattr(run_bundle_module.subprocess, "Popen", lambda *_a, **_kw: proc)
    monkeypatch.setattr(
        run_bundle_module,
        "terminate_process",
        lambda process, name, *, timeout_seconds=None: terminated.append((process, name, timeout_seconds)),
    )

    if failing_stage == "pm_ready":
        monkeypatch.setattr(
            run_bundle_module,
            "_wait_for_postgres_pm_ready",
            lambda **_kw: (_ for _ in ()).throw(RuntimeError("pm timeout")),
        )
    else:
        monkeypatch.setattr(run_bundle_module, "_wait_for_postgres_pm_ready", lambda **_kw: None)

        def _fail_ready(*_a: object, **kw: object) -> None:
            wait_for_ready_kwargs.update(kw)
            raise RuntimeError("pg_isready timeout")

        monkeypatch.setattr(run_bundle_module, "_wait_for_ready", _fail_ready)

    with pytest.raises(RuntimeError, match="timeout"):
        run_bundle_module.start_postgres()

    assert terminated == [(proc, "postgres", BUNDLE_POSTGRES_SHUTDOWN_TIMEOUT_SECONDS)]
    if failing_stage == "pg_isready":
        assert wait_for_ready_kwargs.get("process") is proc

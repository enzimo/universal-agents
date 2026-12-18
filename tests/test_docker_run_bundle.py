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
    build_launch_headless_command,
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


def test_run_bundle_main_allows_legacy_signing_keys_until_upgrade_marker_and_cleans_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C36 + C38 + v0.10 auto-clean: an upgraded 0.9 bundle instance with legacy signing keys
    reaches launch_headless for conversion (leaving team.env intact and forwarding
    --allow-unverifiable-authority-tokens); once the upgrade marker is written, bundle start
    self-heals team.env in place, strips ambient container/Docker-secret signing keys with a
    warning before child handoff, and keeps direct build_process_env fail-closed."""

    import json

    config = _make_config(tmp_path)
    config.layout.control_dir.mkdir(parents=True, exist_ok=True)
    env_file = config.layout.team_env_path
    config.launch.env_file_path = str(env_file)
    config_path = config.save()
    original_env = (
        "ACCESS_GATEWAY_SIGNING_KEY=gw-old:AAAA\n"
        "ACCESS_SCHEDULER_SIGNING_KEY=sched-old:BBBB\n"
        "SECURE_TOOL_BROKER_TOKEN=stb_test\n"
    )
    env_file.write_text(original_env, encoding="utf-8")

    captured: dict[str, object] = {}

    def fake_run_supervised_bundle(**kwargs: object) -> int:
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(run_bundle_module, "run_supervised_bundle", fake_run_supervised_bundle)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_bundle.py", "--config", str(config_path), "--allow-unverifiable-authority-tokens"],
    )
    monkeypatch.setenv("TEAM_BUNDLE_SERVICE_ROOT", str(tmp_path / "services"))
    for var in (
        "ACCESS_GATEWAY_SIGNING_KEY",
        "ACCESS_GATEWAY_SIGNING_KEY_FILE",
        "ACCESS_SCHEDULER_SIGNING_KEY",
        "ACCESS_SCHEDULER_SIGNING_KEY_FILE",
        "ACCESS_CONTEXT_VERIFY_KEYS",
        "ACCESS_CONTEXT_VERIFY_KEYS_FILE",
    ):
        monkeypatch.delenv(var, raising=False)

    # 1. Pre-marker (upgraded 0.9 instance): reaches run_supervised_bundle / launch_headless
    #    without mutating team.env so legacy keys remain available for conversion.
    assert run_bundle_module.main() == 0
    assert captured["env_path"] == env_file.resolve()
    assert captured["allow_unverifiable_authority_tokens"] is True
    assert env_file.read_text(encoding="utf-8") == original_env

    # build_launch_headless_command forwards the one-shot recovery flag to launch_headless.
    cmd = build_launch_headless_command(
        config_path,
        [],
        env_path=env_file,
        allow_unverifiable_authority_tokens=True,
    )
    assert "--allow-unverifiable-authority-tokens" in cmd

    # Bundled postgres env strips removed signing keys even if set in ambient environment.
    monkeypatch.setenv("ACCESS_GATEWAY_SIGNING_KEY", "gw-ambient:CCCC")
    pg_env = run_bundle_module._postgres_environment()
    assert "ACCESS_GATEWAY_SIGNING_KEY" not in pg_env

    # 2. Post-marker: bundle main self-heals team.env, strips ambient Docker-secret/container
    #    signing keys with a warning, and passes zero signing keys in runtime_env.
    marker = config.layout.authority_tokens_upgrade_path
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"team_id": config.manager.team_id}), encoding="utf-8")
    monkeypatch.setenv("ACCESS_SCHEDULER_SIGNING_KEY_FILE", "/run/secrets/sched_key")
    captured.clear()
    with caplog.at_level(logging.INFO, logger="docker.run_bundle"):
        code = run_bundle_module.main()
    assert code == 0
    assert env_file.read_text(encoding="utf-8") == "SECURE_TOOL_BROKER_TOKEN=stb_test\n"
    assert "event=upgrade_removed_signing_key_env_vars" in caplog.text
    assert "event=upgrade_ignored_removed_signing_key_env_vars" in caplog.text
    assert "gw-ambient:CCCC" not in caplog.text
    assert "/run/secrets/sched_key" not in caplog.text
    runtime_env = captured["runtime_env"]
    assert isinstance(runtime_env, dict)
    for var in (
        "ACCESS_GATEWAY_SIGNING_KEY",
        "ACCESS_GATEWAY_SIGNING_KEY_FILE",
        "ACCESS_SCHEDULER_SIGNING_KEY",
        "ACCESS_SCHEDULER_SIGNING_KEY_FILE",
        "ACCESS_CONTEXT_VERIFY_KEYS",
        "ACCESS_CONTEXT_VERIFY_KEYS_FILE",
    ):
        assert var not in runtime_env

    # Direct build_process_env without launcher stripping stays strictly fail-closed.
    with pytest.raises(ValueError, match="ACCESS_GATEWAY_SIGNING_KEY"):
        run_bundle_module.build_process_env(
            config,
            env_path=env_file,
            base_env={"ACCESS_GATEWAY_SIGNING_KEY": "gw-ambient:CCCC"},
            allow_legacy_signing_keys=False,
        )


def test_run_bundle_bundled_upgrade_cleans_env_config_ambient_and_hands_off_to_launch_headless(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Real bundled 0.9 upgrade with non-empty transport.nats_password in v16 YAML,
    NATS_USER/NATS_PASSWORD in team.env (0600 + comments), and NATS_USER/NATS_PASSWORD_FILE in
    ambient os.environ cleans everything, leaks zero legacy vars to NATS/Postgres/headless, and
    hands off cleanly to launch_headless.main() with no second strip warning."""

    import stat

    from runtime_settings.instance_config import INSTANCE_CONFIG_SCHEMA_VERSION
    from docker import launch_headless

    instance_root = tmp_path / "instance"
    (instance_root / "control").mkdir(parents=True)
    env_file = instance_root / "team.env"
    env_file.write_text(
        "# Keep this comment\n"
        "OPENAI_API_KEY=sk-keep\n"
        "NATS_USER=team-env-user\n"
        "NATS_PASSWORD=team-env-secret\n",
        encoding="utf-8",
    )
    os.chmod(env_file, 0o600)
    config_path = instance_root / "instance_config.yaml"
    config_path.write_text(
        "schema_version: 16\n"
        "instance_name: bundle-upgrade\n"
        f"instance_root: {instance_root}\n"
        "team_id: team_upg\n"
        "timezone: UTC\n"
        "launch:\n"
        "  secrets_source: env_file\n"
        f"  env_file_path: {env_file}\n"
        "transport:\n"
        "  nats_url: nats://127.0.0.1:4222\n"
        "  nats_user: yaml-user\n"
        "  nats_password: yaml-secret\n",
        encoding="utf-8",
    )

    for key in (
        "NATS_USER",
        "NATS_USER_FILE",
        "NATS_PASSWORD",
        "NATS_PASSWORD_FILE",
        "NATS_CREDENTIALS_FILE",
        "NATS_CREDENTIALS_FILE_FILE",
        "TEAM_LOCAL_NATS_ENABLED",
        "NATS_URL",
        "NATS_SERVERS",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("NATS_USER", "compose-user")
    monkeypatch.setenv("NATS_PASSWORD_FILE", "/run/secrets/nats_password")
    monkeypatch.setenv("TEAM_BUNDLE_SERVICE_ROOT", str(tmp_path / "services"))

    captured_nats_env: dict[str, str] = {}
    captured_headless_cmd: list[str] = []
    captured_headless_env: dict[str, str] = {}

    class _FakeProc:
        def __init__(self, code: int | None) -> None:
            self._code = code

        def poll(self) -> int | None:
            return self._code

        def terminate(self) -> None:
            self._code = 0

    def _fake_start_local_nats(*, env, **_kwargs):
        captured_nats_env.update(env)
        env[BUNDLED_NATS_STORE_DIR_ENV] = str(tmp_path / "services" / "nats" / "data")
        return _FakeProc(None)

    def _fake_popen(command, **kwargs):
        captured_headless_cmd.extend(command)
        captured_headless_env.update(kwargs["env"])
        return _FakeProc(0)

    monkeypatch.setattr(run_bundle_module, "start_local_nats", _fake_start_local_nats)
    monkeypatch.setattr(run_bundle_module.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(run_bundle_module, "terminate_process", lambda *_a, **_kw: None)
    monkeypatch.setattr(run_bundle_module.time, "sleep", lambda _s: None)
    monkeypatch.setattr(run_bundle_module.signal, "signal", lambda *_a, **_kw: None)
    monkeypatch.setattr(sys, "argv", ["run_bundle.py", "--config", str(config_path)])

    # Bundled Postgres env also withholds all 6 removed NATS auth vars from ambient os.environ.
    pg_env = run_bundle_module._postgres_environment()
    all_six = (
        "NATS_USER",
        "NATS_USER_FILE",
        "NATS_PASSWORD",
        "NATS_PASSWORD_FILE",
        "NATS_CREDENTIALS_FILE",
        "NATS_CREDENTIALS_FILE_FILE",
    )
    for var in all_six:
        assert var not in pg_env

    with caplog.at_level(logging.INFO):
        assert run_bundle_module.main() == 0

    # 1. team.env cleaned in place, preserving comments, other keys, and 0600 permissions.
    cleaned_env_text = env_file.read_text(encoding="utf-8")
    assert cleaned_env_text == "# Keep this comment\nOPENAI_API_KEY=sk-keep\n"
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    assert "event=upgrade_removed_nats_auth_env_vars" in caplog.text
    assert "event=bundled_nats_ignored_removed_auth_env_vars" in caplog.text
    # config_retired_setting_removed is logged once, at the real upgrade write.
    assert caplog.text.count("event=config_retired_setting_removed") == 1
    for secret in ("team-env-secret", "yaml-secret", "compose-user", "/run/secrets/nats_password"):
        assert secret not in caplog.text

    # 2. instance_config.yaml upgraded to v17 with retired transport auth fields removed.
    upgraded_yaml = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert upgraded_yaml["schema_version"] == INSTANCE_CONFIG_SCHEMA_VERSION
    assert "nats_user" not in upgraded_yaml.get("transport", {})
    assert "nats_password" not in upgraded_yaml.get("transport", {})

    # 3. Zero legacy NATS auth vars reached start_local_nats or the headless launcher.
    for var in all_six:
        assert var not in captured_nats_env
        assert var not in captured_headless_env
    assert captured_headless_env["TEAM_LOCAL_NATS_ENABLED"] == "false"

    # 4. Handoff: running launch_headless.main() with the exact captured env & argv
    #    passes the early check cleanly with no external refusal and no second strip warning.
    caplog.clear()
    for var in all_six:
        monkeypatch.delenv(var, raising=False)
    for key, value in captured_headless_env.items():
        monkeypatch.setenv(key, value)
    reached_id_check: list[bool] = []

    def _stop_after_early(*_a: object, **_kw: object) -> str:
        reached_id_check.append(True)
        return "sentinel stop after passing early check"

    monkeypatch.setattr(launch_headless, "check_protocol1_ids", _stop_after_early)
    # Forward the exact arguments after launch_headless.py in captured_headless_cmd.
    lh_idx = next(i for i, tok in enumerate(captured_headless_cmd) if tok.endswith("launch_headless.py"))
    monkeypatch.setattr(sys, "argv", ["launch_headless.py", *captured_headless_cmd[lh_idx + 1 :]])
    with caplog.at_level(logging.INFO):
        assert launch_headless.main() == 2
    assert reached_id_check == [True]
    assert "event=bundled_nats_ignored_removed_auth_env_vars" not in caplog.text
    assert "Removed shared NATS login" not in caplog.text


def test_run_bundle_bundled_protocol1_id_refusal_leaves_team_env_and_yaml_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When protocol1_ids refuses a bundled upgrade (e.g. over-cap team_id), neither team.env
    nor instance_config.yaml is mutated on disk so 0.9 rollback stays intact."""

    instance_root = tmp_path / "instance"
    (instance_root / "control").mkdir(parents=True)
    env_file = instance_root / "team.env"
    original_env = "OPENAI_API_KEY=sk-keep\nNATS_USER=u\nNATS_PASSWORD=p\n"
    env_file.write_text(original_env, encoding="utf-8")
    config_path = instance_root / "instance_config.yaml"
    original_yaml = (
        "schema_version: 12\n"
        "instance_name: long-team-09\n"
        f"instance_root: {instance_root}\n"
        "gateway:\n"
        f"  team_id: {'team_' + 'x' * 25}\n"
        "timezone: UTC\n"
        "launch:\n"
        "  secrets_source: env_file\n"
        f"  env_file_path: {env_file}\n"
    )
    config_path.write_text(original_yaml, encoding="utf-8")

    for var in ("NATS_USER", "NATS_PASSWORD", "NATS_USER_FILE", "NATS_PASSWORD_FILE", "TEAM_LOCAL_NATS_ENABLED"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TEAM_BUNDLE_SERVICE_ROOT", str(tmp_path / "services"))
    monkeypatch.setattr(run_bundle_module.signal, "signal", lambda *_a, **_kw: None)
    monkeypatch.setattr(sys, "argv", ["run_bundle.py", "--config", str(config_path)])

    assert run_bundle_module.main() == 2
    assert env_file.read_text(encoding="utf-8") == original_env
    assert config_path.read_text(encoding="utf-8") == original_yaml
    assert not (instance_root / "trust").exists()
    assert not (instance_root / "state" / "upgrades" / "protocol1-ids.json").exists()


@pytest.mark.parametrize(
    ("mode", "extra_yaml", "extra_env", "expected_signal"),
    [
        ("local_disabled", "", {"TEAM_LOCAL_NATS_ENABLED": "false", "NATS_USER": "ext"}, "TEAM_LOCAL_NATS_ENABLED=false"),
        ("non_local_url", "", {"NATS_URL": "nats://nats.prod:4222", "NATS_PASSWORD": "ext"}, "NATS_URL"),
        ("non_local_servers", "", {"NATS_SERVERS": "nats://nats.prod:4222", "NATS_USER": "ext"}, "NATS_SERVERS"),
        (
            "non_local_yaml",
            "transport:\n  nats_url: nats://nats.prod:4222\n",
            {"NATS_PASSWORD_FILE": "/run/secrets/pw"},
            "transport.nats_url",
        ),
        ("external_signing_key", "", {"NATS_USER": "ext"}, "external operator-mode account signing keys"),
    ],
)
def test_run_bundle_external_nats_refuses_before_any_disk_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mode: str,
    extra_yaml: str,
    extra_env: dict[str, str],
    expected_signal: str,
) -> None:
    """External NATS setups refuse legacy NATS auth with exit code 2 BEFORE mutating team.env,
    instance_config.yaml, trust/, or protocol1-ids.json."""

    from custom_transport.protocol1.nats_jwt import NatsSigningKey
    from custom_transport.protocol1.nats_operator import ensure_external_account_signing_keys
    from ua_kernel.instance_layout import InstanceLayout

    instance_root = tmp_path / "instance"
    (instance_root / "control").mkdir(parents=True)
    env_file = instance_root / "team.env"
    original_env = "OPENAI_API_KEY=sk-keep\nNATS_USER=ext-file-user\n"
    env_file.write_text(original_env, encoding="utf-8")
    config_path = instance_root / "instance_config.yaml"
    original_yaml = (
        "schema_version: 12\n"
        f"instance_name: ext-{mode}\n"
        f"instance_root: {instance_root}\n"
        "team_id: team_ext\n"
        "timezone: UTC\n"
        "launch:\n"
        "  secrets_source: env_file\n"
        f"  env_file_path: {env_file}\n"
        f"{extra_yaml}"
    )
    config_path.write_text(original_yaml, encoding="utf-8")
    if mode == "external_signing_key":
        ensure_external_account_signing_keys(
            InstanceLayout.at(instance_root),
            account_public_key=NatsSigningKey.generate("account").public_key,
        )

    for var in (
        "NATS_USER",
        "NATS_USER_FILE",
        "NATS_PASSWORD",
        "NATS_PASSWORD_FILE",
        "NATS_CREDENTIALS_FILE",
        "NATS_CREDENTIALS_FILE_FILE",
        "TEAM_LOCAL_NATS_ENABLED",
        "NATS_URL",
        "NATS_SERVERS",
    ):
        monkeypatch.delenv(var, raising=False)
    for key, value in extra_env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(run_bundle_module, "run_supervised_bundle", lambda **_kw: pytest.fail("must not start"))
    monkeypatch.setattr(sys, "argv", ["run_bundle.py", "--config", str(config_path)])

    with caplog.at_level(logging.ERROR, logger="docker.run_bundle"):
        assert run_bundle_module.main() == 2

    assert env_file.read_text(encoding="utf-8") == original_env
    assert config_path.read_text(encoding="utf-8") == original_yaml
    if mode != "external_signing_key":
        assert not (instance_root / "trust").exists()
    assert not (instance_root / "state" / "upgrades" / "protocol1-ids.json").exists()
    assert "external-account-setup" in caplog.text
    assert expected_signal in caplog.text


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
    monkeypatch.setattr(run_bundle_module, "check_ids_then_upgrade_config", lambda *_a, **_kw: None)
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


def test_bundle_closes_postgres_pools_after_id_check_and_before_stopping_postgres(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C65: check_ids_then_upgrade_config closes pooled connections (even on exception),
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
    monkeypatch.setattr("instance_upgrades.protocol1_ids.check_due", lambda *_a, **_kw: True)
    monkeypatch.setattr(run_bundle_module, "ensure_instance_config_ready_for_headless_launch", lambda *_a, **_kw: None)

    # 1. check_ids_then_upgrade_config closes pools on normal completion when due.
    monkeypatch.setattr("instance_upgrades.protocol1_ids.check_ids_before_upgrade", lambda *_a, **_kw: None)
    assert run_bundle_module.check_ids_then_upgrade_config(config, {}) is None
    assert events == ["close_pools"]

    # 2. check_ids_then_upgrade_config also closes pools when the id check raises.
    events.clear()

    def _boom(*_a: object, **_kw: object) -> str | None:
        raise RuntimeError("id check failed")

    monkeypatch.setattr("instance_upgrades.protocol1_ids.check_ids_before_upgrade", _boom)
    with pytest.raises(RuntimeError, match="id check failed"):
        run_bundle_module.check_ids_then_upgrade_config(config, {})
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
    monkeypatch.setattr(run_bundle_module, "check_ids_then_upgrade_config", lambda *_a, **_kw: None)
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

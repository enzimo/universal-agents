from __future__ import annotations

import os
import shlex
from pathlib import Path
import subprocess
import sys
import types

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from assistant_gateway.config import GatewayInstanceConfig
from storage.postgres_connection import BUNDLED_POSTGRES_ADDRESS_ENV
from docker.nats_service import (
    INTERNAL_NATS_HOST,
    INTERNAL_NATS_PORT,
)
from docker.run_bundle import (
    INTERNAL_POSTGRES_HOST,
    INTERNAL_POSTGRES_PORT,
    build_bundle_runtime_env,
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
        "NATS_URL": "nats://nats.external:4223",
        "NATS_SERVERS": "nats://nats.external:4223",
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


def test_start_local_nats_uses_configured_auth_without_logging_password(
    tmp_path: Path, monkeypatch
) -> None:
    popen_command: list[str] = []
    popen_env: dict[str, str] = {}
    log_messages: list[str] = []

    class FakeProcess:
        def poll(self):
            return None

    def fake_popen(command, **kwargs):
        popen_command.extend(command)
        popen_env.update(kwargs["env"])
        return FakeProcess()

    class FakeLogger:
        def info(self, message, *args):
            log_messages.append(message % args if args else message)

        def warning(self, message, *args):
            log_messages.append(message % args if args else message)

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

    process = start_local_nats(
        env={"NATS_USER": "team", "NATS_PASSWORD": "super-secret", "WEB_CHAT_AUTH_TOKEN": "web", "PATH": "/usr/bin"},
        logger=FakeLogger(),
        cwd=Path.cwd(),
        service_root=tmp_path,
    )

    assert isinstance(process, FakeProcess)
    # Any process can read another process's command line, so the password
    # travels only through the private server configuration file.
    assert "super-secret" not in popen_command
    # nats-server reads the password from its file and gets no runtime secret.
    assert popen_env == {"PATH": "/usr/bin"}
    config_path = Path(popen_command[popen_command.index("-c") + 1])
    assert config_path == tmp_path / "auth" / "nats-server.conf"
    assert '"super-secret"' in config_path.read_text(encoding="utf-8")
    assert config_path.stat().st_mode & 0o777 == 0o600
    assert (tmp_path / "auth").stat().st_mode & 0o777 == 0o700
    rendered_logs = "\n".join(log_messages)
    assert "super-secret" not in rendered_logs


def test_start_local_nats_rejects_partial_auth(tmp_path: Path, monkeypatch) -> None:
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

    with pytest.raises(RuntimeError, match="requires both NATS_USER and NATS_PASSWORD"):
        start_local_nats(
            env={"NATS_PASSWORD": "super-secret"},
            logger=types.SimpleNamespace(
                info=lambda *args: None, warning=lambda *args: None
            ),
            cwd=Path.cwd(),
            service_root=tmp_path,
        )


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


@pytest.mark.parametrize("how", ["secret_files", "direct", "none"])
def test_bundled_nats_server_and_runtime_processes_use_the_same_credentials(tmp_path: Path, how: str) -> None:
    """Operator credentials (secret files or plain variables) reach both the bundled NATS server and
    every process the headless launcher starts; without any, both use the generated pair."""

    from docker.launch_headless import build_process_env
    from docker.nats_service import apply_local_nats_env, ensure_local_nats_credentials

    container_env: dict[str, str] = {}
    if how == "secret_files":
        (tmp_path / "user").write_text("operator-user\n", encoding="utf-8")
        (tmp_path / "pass").write_text("operator-pass\n", encoding="utf-8")
        container_env = {"NATS_USER_FILE": str(tmp_path / "user"), "NATS_PASSWORD_FILE": str(tmp_path / "pass")}
    elif how == "direct":
        container_env = {"NATS_USER": "operator-user", "NATS_PASSWORD": "operator-pass"}
    config = _make_config(tmp_path)

    effective_env = build_process_env(config, env_path=None, base_env=container_env)
    apply_local_nats_env(effective_env)
    runtime_env = build_bundle_runtime_env(config, base_env=effective_env, ambient_env=container_env)
    ensure_local_nats_credentials(runtime_env, service_root=tmp_path / "nats")  # what start_local_nats does
    child_env = build_process_env(config, env_path=None, base_env=dict(runtime_env))

    server = (runtime_env["NATS_USER"], runtime_env["NATS_PASSWORD"])
    assert (child_env["NATS_USER"], child_env["NATS_PASSWORD"]) == server
    assert server[0] == ("ua-runtime" if how == "none" else "operator-user")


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

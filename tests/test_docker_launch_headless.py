from __future__ import annotations

from collections.abc import Mapping
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from assistant_gateway.config import (
    GatewayInstanceConfig,
)
from docker.launch_headless import (
    build_instance_env_defaults,
    build_process_env,
    build_service_process_environments,
    ensure_openshell_sandbox,
    run_supervised,
    scoped_environment,
)


def _make_config(tmp_path: Path) -> GatewayInstanceConfig:
    return GatewayInstanceConfig.create(
        instance_name="dockertest",
        instance_root=str(tmp_path / "instance"),
        team_id="team_test",
        timezone="America/Phoenix",
    )


def test_build_instance_env_defaults_uses_instance_runtime_paths(
    tmp_path: Path,
) -> None:
    config = _make_config(tmp_path)
    config.transport.nats_url = "nats://nats.internal:4222"
    config.transport.nats_servers = ["nats://nats.internal:4222"]
    config.transport.nats_name = "team-test"
    config.llm.xai_oauth.auth_store_path = "auth/custom_xai.json"
    config.llm.xai_oauth.refresh_skew_seconds = 2400
    config.llm.xai_oauth.refresh_timeout_seconds = 35

    env_defaults = build_instance_env_defaults(config)

    assert env_defaults["TEAM_INSTANCE_CONFIG"] == str(config.config_path)
    assert env_defaults["TEAM_INSTANCE_ROOT"] == str(config.instance_root_path)
    assert env_defaults["RUNTIME_RESTART_REQUEST_DIR"] == str(
        config.instance_root_path / "runtime" / "restart_requests"
    )
    assert env_defaults["AGENT_WORKSPACE_DIR"] == str(config.workspace_path)
    assert config.workspace_path == config.instance_root_path / "workspaces"
    # Every other location is derived from TEAM_INSTANCE_ROOT, so the launcher
    # no longer exports per-location overrides.
    for removed in (
        "SKILLS_DIR",
        "PYTHON_ENVS_DIR",
        "LLM_OVERRIDE_PATH",
        "TEAM_TEMPLATES_PATH",
        "TEAM_COMPOSITION_PATH",
    ):
        assert removed not in env_defaults
    assert env_defaults["TASK_HISTORY_DB_PATH"] == str(config.layout.task_database_path)
    assert env_defaults["TRANSPORT_TYPE"] == "nats"
    assert env_defaults["NATS_URL"] == "nats://nats.internal:4222"
    assert env_defaults["NATS_SERVERS"] == "nats://nats.internal:4222"
    assert env_defaults["NATS_NAME"] == "team-test"
    assert env_defaults["DEFAULT_TEAM_ID"] == "team_test"
    assert env_defaults["DEFAULT_REQUEST_TIMEZONE"] == "America/Phoenix"
    assert env_defaults["MEMORY_GRAPH_ENABLED"] == "false"
    assert env_defaults["ACTIVITY_COLLECTOR_BASE_URL"] == "http://127.0.0.1:8765"
    assert env_defaults["XAI_OAUTH_BASE_URL"] == "https://api.x.ai/v1"
    assert env_defaults["XAI_OAUTH_AUTH_STORE_PATH"] == "auth/custom_xai.json"
    assert env_defaults["XAI_OAUTH_REFRESH_SKEW_SECONDS"] == "2400"
    assert env_defaults["XAI_OAUTH_REFRESH_TIMEOUT_SECONDS"] == "35"
    assert env_defaults["LLM_PROVIDER"] == "litellm"
    assert env_defaults["LLM_MODEL_ID"] == "deepseek/deepseek-v4.1-flash"
    assert env_defaults["LITELLM_API_BASE"] == "https://openrouter.ai/api/v1"


def test_service_process_environments_bind_one_manifest_per_runtime(
    tmp_path: Path,
) -> None:
    manifests = {
        service: tmp_path / f"{service}.runtime-manifest.v1.json"
        for service in (
            "gateway",
            "activity_collector",
                "secure_broker",
                "execution_controller",
                "adapter_host",
        )
    }

    environments = build_service_process_environments(
        runtime_env={"SHARED": "runtime", "BW_SESSION": "broker-secret"},
        inherited_env={"SHARED": "inherited", "BW_SESSION": "broker-secret"},
        manifest_paths_by_service=manifests,
    )

    assert environments.gateway["UA_RUNTIME_MANIFEST"] == str(manifests["gateway"])
    assert environments.activity_collector["UA_RUNTIME_MANIFEST"] == str(
        manifests["activity_collector"]
    )
    assert environments.secure_broker["UA_RUNTIME_MANIFEST"] == str(
        manifests["secure_broker"]
    )
    assert environments.execution_controller["UA_RUNTIME_MANIFEST"] == str(
        manifests["execution_controller"]
    )
    assert environments.adapter_host["UA_RUNTIME_MANIFEST"] == str(
        manifests["adapter_host"]
    )
    assert environments.gateway["SHARED"] == "runtime"
    assert environments.secure_broker["SHARED"] == "inherited"
    assert "BW_SESSION" not in environments.gateway
    assert environments.secure_broker["BW_SESSION"] == "broker-secret"
    assert "BW_SESSION" not in environments.execution_controller
    assert "BW_SESSION" not in environments.adapter_host


def test_each_process_gets_only_its_own_broker_caller_token(tmp_path: Path) -> None:
    from access_control.caller_tokens import verify_caller_token
    from docker.launch_headless import (
        BROKER_TOKEN_ENV,
        build_startup_agent_environments,
    )

    root = "stb_root_secret"
    manager_env = scoped_environment(
        "manager", {"SHARED": "x", BROKER_TOKEN_ENV: root}, broker_root=root, caller_label="manager"
    )
    environments = build_service_process_environments(
        runtime_env={"SHARED": "x", BROKER_TOKEN_ENV: root},
        inherited_env={BROKER_TOKEN_ENV: root},
        manifest_paths_by_service={
            service: tmp_path / f"{service}.json"
            for service in ("gateway", "activity_collector", "secure_broker", "execution_controller", "adapter_host")
        },
    )
    agents = build_startup_agent_environments(
        (("ResearchAgent#1", ["run"]), ("ResearchAgent#2", ["run"]), ("Coder", ["run"])),
        base_env={"SHARED": "x", BROKER_TOKEN_ENV: "must-not-leak"},
        broker_root=root,
    )

    def label(env: dict[str, str]) -> str | None:
        caller = verify_caller_token(root, env.get(BROKER_TOKEN_ENV))
        return caller.label if caller else None

    assert label(manager_env) == "manager"
    assert label(environments.gateway) == "gateway"
    assert environments.secure_broker[BROKER_TOKEN_ENV] == root, "only the broker holds the root"
    for service_env in (environments.activity_collector, environments.execution_controller, environments.adapter_host):
        assert BROKER_TOKEN_ENV not in service_env
    assert label(agents["ResearchAgent#1"]) == label(agents["ResearchAgent#2"]) == "agent/ResearchAgent"
    assert label(agents["Coder"]) == "agent/Coder"
    assert root not in manager_env.values() and root not in environments.gateway.values()


def test_build_process_env_prefers_env_file_then_process_env(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    env_file = tmp_path / "team.env"
    env_file.write_text(
        "NATS_URL=nats://env-file-nats:4222\n"
        "DEFAULT_TEAM_ID=env-file-team\n"
        "EXTRA_TOKEN=from-file\n"
        "GOG_KEYRING_PASSWORD=from-file\n"
        "INTERNAL_WEBSITE_BASE_URL=http://docs-from-file.example.test\n",
        encoding="utf-8",
    )

    process_env = build_process_env(
        config,
        env_path=env_file,
        base_env={
            "DEFAULT_TEAM_ID": "process-team",
            "EXTRA_TOKEN": "from-process",
            "INTERNAL_WEBSITE_BASE_URL": "http://docs-from-process.example.test",
        },
    )

    assert process_env["NATS_URL"] == "nats://env-file-nats:4222"
    assert process_env["DEFAULT_TEAM_ID"] == "process-team"
    assert process_env["EXTRA_TOKEN"] == "from-process"
    assert process_env["GOG_KEYRING_PASSWORD"] == "from-file"
    assert (
        process_env["INTERNAL_WEBSITE_BASE_URL"]
        == "http://docs-from-process.example.test"
    )


def test_build_process_env_materializes_secret_file_variables(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("ACTIVITY_COLLECTOR_USER_TOKEN", raising=False)
    monkeypatch.delenv("ACTIVITY_COLLECTOR_USER_TOKEN_FILE", raising=False)
    monkeypatch.delenv("ACTIVITY_COLLECTOR_INGEST_TOKEN", raising=False)
    monkeypatch.delenv("ACTIVITY_COLLECTOR_INGEST_TOKEN_FILE", raising=False)
    config = _make_config(tmp_path)
    secret_path = tmp_path / "openai.key"
    secret_path.write_text("sk-from-secret-file\n", encoding="utf-8")
    collector_token_path = tmp_path / "collector_user_token"
    collector_token_path.write_text("collector-user-secret\n", encoding="utf-8")
    ingest_token_path = tmp_path / "collector_ingest_token"
    ingest_token_path.write_text("collector-ingest-secret\n", encoding="utf-8")
    env_file = tmp_path / "team.env"
    env_file.write_text(
        f"OPENAI_API_KEY_FILE={secret_path}\n"
        f"ACTIVITY_COLLECTOR_USER_TOKEN_FILE={collector_token_path}\n"
        f"ACTIVITY_COLLECTOR_INGEST_TOKEN_FILE={ingest_token_path}\n",
        encoding="utf-8",
    )

    process_env = build_process_env(config, env_path=env_file, base_env={})

    assert process_env["OPENAI_API_KEY"] == "sk-from-secret-file"
    assert process_env["ACTIVITY_COLLECTOR_USER_TOKEN"] == "collector-user-secret"
    assert process_env["ACTIVITY_COLLECTOR_INGEST_TOKEN"] == "collector-ingest-secret"


def test_build_process_env_secret_file_overrides_env_file_value(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("NATS_USER", raising=False)
    monkeypatch.delenv("NATS_USER_FILE", raising=False)
    monkeypatch.delenv("NATS_PASSWORD", raising=False)
    monkeypatch.delenv("NATS_PASSWORD_FILE", raising=False)
    config = _make_config(tmp_path)
    user_secret_path = tmp_path / "nats.user"
    password_secret_path = tmp_path / "nats.password"
    user_secret_path.write_text("user-from-secret-file\n", encoding="utf-8")
    password_secret_path.write_text("from-secret-file\n", encoding="utf-8")
    env_file = tmp_path / "team.env"
    env_file.write_text(
        "NATS_USER=user-from-team-env\nNATS_PASSWORD=from-team-env\n", encoding="utf-8"
    )

    process_env = build_process_env(
        config,
        env_path=env_file,
        base_env={
            "NATS_USER_FILE": str(user_secret_path),
            "NATS_PASSWORD_FILE": str(password_secret_path),
        },
    )

    assert process_env["NATS_USER"] == "user-from-secret-file"
    assert process_env["NATS_PASSWORD"] == "from-secret-file"


def test_broker_tool_credentials_and_settings_reach_only_the_broker() -> None:
    inherited = (
        {
            "BW_CLIENTSECRET": "secret",
            "BW_CLIENTSECRET_FILE": "/run/secrets/bw-client-secret",
            "GH_CONFIG_DIR": "/data/broker_credentials/gh",
            "SECURE_TOOL_BROKER_CREDENTIALS_DIR": "/data/broker_credentials",
            "BW_SESSION": "secret",
            "BITWARDEN_SERVER_URL": "https://vault.example.test",
            "GOG_KEYRING_PASSWORD": "secret",
            "GOG_KEYRING_PASSWORD_FILE": "/run/secrets/gog-keyring-password",
            "OP_SERVICE_ACCOUNT_TOKEN": "secret",
            "OP_CONNECT_HOST": "https://op-connect.example.test",
            "OP_CONNECT_TOKEN": "secret",
            "OP_CONNECT_TOKEN_FILE": "/run/secrets/op-connect-token",
            "OP_CONFIG_DIR": "/data/broker_credentials/op",
            "OP_SESSION_example": "secret",
            "KEEPASSXC_PASSWORD_FILE": "/run/secrets/keepass-password",
            "VAULT_TOKEN": "secret",
            "SEALBOX_URL": "http://127.0.0.1:8767",
            "SEALBOX_TOKEN_FILE": "/run/secrets/sealbox-token",
            "SEALBOX_PUBLIC_KEY_FILE": "/run/secrets/sealbox-public.pem",
            "SEALBOX_PRIVATE_KEY_FILE": "/run/secrets/sealbox-private.pem",
            "SEALBOX_SERVER_PATH": "/usr/local/bin/sealbox-server",
            "SECURE_TOOL_BROKER_SEALBOX_MANAGE_SERVICE": "true",
            "SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_MODE": "credential_source",
            "SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_SOURCE": "vault",
            "SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_NAMESPACE": "agent-credential-store",
            "SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_FALLBACK_TO_FILES": "false",
            "OPENAI_API_KEY": "model-secret",
            "NORMAL": "value",
        }
    )
    broker_only = set(inherited) - {"OPENAI_API_KEY", "NORMAL"}

    for process in ("manager", "agent", "gateway", "activity_collector", "execution_controller", "adapter_host"):
        env = scoped_environment(process, inherited)
        assert not broker_only & set(env), process
        assert env["NORMAL"] == "value"
    assert scoped_environment("manager", inherited)["OPENAI_API_KEY"] == "model-secret"
    assert "OPENAI_API_KEY" not in scoped_environment("gateway", inherited)
    assert scoped_environment("secure_broker", inherited).keys() == inherited.keys() - {"OPENAI_API_KEY"}


def test_openshell_sandboxes_are_prepared_per_person_not_created_at_start(
    tmp_path: Path, monkeypatch
) -> None:
    """The launcher only passes settings; each person's sandbox is created on first use."""

    config = _make_config(tmp_path)
    config.security_layer.mode = "openshell"
    config.security_layer.openshell.sandbox_image = "team-runtime:latest"
    config.security_layer.openshell.policy_file = "/policies/team.yaml"
    env = {"PATH": "/usr/local/bin"}
    calls: list[list[str]] = []
    monkeypatch.setattr(
        "docker.launch_headless._run_openshell",
        lambda args, **_kwargs: calls.append(list(args)),
    )

    sandbox = ensure_openshell_sandbox(config, env=env)

    assert sandbox is not None and sandbox.prefix == "team-dockertest"
    assert calls == [], "no sandbox holding every person's files is created"
    assert env["OPENSHELL_SANDBOX_NAME"] == "team-dockertest"
    assert env["OPENSHELL_SANDBOX_IMAGE"] == "team-runtime:latest"
    assert env["OPENSHELL_SANDBOX_POLICY_FILE"] == "/policies/team.yaml"
    assert env["OPENSHELL_WORKSPACE_MOUNT"] == "/workspace"
    assert env["OPENSHELL_INSTANCE_LABEL"] == "dockertest"
    assert env["OPENSHELL_CREATE_IF_MISSING"] == "true"


def test_launch_refuses_without_task_context_keys_and_names_the_command(tmp_path: Path) -> None:
    from docker.launch_headless import missing_task_context_keys, task_context_keys_message

    config = _make_config(tmp_path)
    assert missing_task_context_keys({"ACCESS_GATEWAY_SIGNING_KEY": "k", "ACCESS_SCHEDULER_SIGNING_KEY": "k"}) == []
    missing = missing_task_context_keys({"ACCESS_GATEWAY_SIGNING_KEY": "k"})
    assert missing == ["ACCESS_SCHEDULER_SIGNING_KEY"]

    message = task_context_keys_message(config, tmp_path / "team.env", missing)

    assert "task_context_keys_missing" in message
    assert f"--env-file {tmp_path / 'team.env'} --write" in message
    assert "python3 -m scripts.generate_internal_credentials" in message
    assert "ACCESS_GATEWAY_SIGNING_KEY_FILE" in message, "Docker secrets are offered too"


def test_processes_started_by_hand_derive_their_own_broker_token(monkeypatch) -> None:
    from access_control.caller_tokens import derive_caller_token, verify_caller_token
    from assistant_cli import _use_gateway_broker_token

    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", "root-secret")
    _use_gateway_broker_token()
    caller = verify_caller_token("root-secret", os.environ["SECURE_TOOL_BROKER_TOKEN"])
    assert caller is not None and caller.is_gateway

    manager_token = derive_caller_token("root-secret", "manager")
    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", manager_token)
    _use_gateway_broker_token()
    assert os.environ["SECURE_TOOL_BROKER_TOKEN"] == manager_token, "a supervisor-given token is kept"


def test_signing_keys_from_docker_secret_files_reach_only_their_process(tmp_path: Path, caplog) -> None:
    from access_control.identity import ContextVerifier, generate_signing_key
    from docker.launch_headless import (
        BROKER_TOKEN_ENV,
        with_verify_keys,
    )
    from env_secrets import materialize_secret_file_envs

    gateway_value, _ = generate_signing_key("gateway")
    scheduler_value, _ = generate_signing_key("scheduler")
    (tmp_path / "gateway_key").write_text(gateway_value + "\n", encoding="utf-8")
    (tmp_path / "scheduler_key").write_text(scheduler_value, encoding="utf-8")
    (tmp_path / "broker_root").write_text("root-secret", encoding="utf-8")
    env = {
        "ACCESS_GATEWAY_SIGNING_KEY_FILE": str(tmp_path / "gateway_key"),
        "ACCESS_SCHEDULER_SIGNING_KEY_FILE": str(tmp_path / "scheduler_key"),
        "ACCESS_CONTEXT_VERIFY_KEYS": "[]",
        f"{BROKER_TOKEN_ENV}_FILE": str(tmp_path / "broker_root"),
    }
    materialize_secret_file_envs(env)
    assert env["ACCESS_GATEWAY_SIGNING_KEY"] == gateway_value

    with caplog.at_level("WARNING"):
        env = with_verify_keys(env)
    assert "task_context_verify_keys_mismatch" in caplog.text
    assert set(ContextVerifier.from_value(env["ACCESS_CONTEXT_VERIFY_KEYS"]).keys) == {
        gateway_value.split(":")[0],
        scheduler_value.split(":")[0],
    }

    manager = scoped_environment("manager", env)
    assert "ACCESS_GATEWAY_SIGNING_KEY" not in manager and "ACCESS_GATEWAY_SIGNING_KEY_FILE" not in manager
    assert manager["ACCESS_SCHEDULER_SIGNING_KEY"] == scheduler_value
    gateway = scoped_environment("gateway", env)
    assert gateway["ACCESS_GATEWAY_SIGNING_KEY"] == gateway_value
    assert "ACCESS_SCHEDULER_SIGNING_KEY_FILE" not in gateway
    worker = scoped_environment("agent", env, broker_root="root-secret", caller_label="agent/Coder")
    assert not {key for key in worker if key.startswith(("ACCESS_GATEWAY", "ACCESS_SCHEDULER"))}
    assert f"{BROKER_TOKEN_ENV}_FILE" not in worker and worker[BROKER_TOKEN_ENV] != "root-secret"
    assert worker["ACCESS_CONTEXT_VERIFY_KEYS"] == env["ACCESS_CONTEXT_VERIFY_KEYS"]


def _secret_env() -> dict[str, str]:
    """One value for each kind of secret, plus Docker secret file companions."""

    return {
        "PATH": "/usr/bin",
        "NATS_PASSWORD": "nats",
        "OPENAI_API_KEY": "model",
        "EMBEDDING_API_KEY": "embedding",
        "XAI_API_KEY": "voice",
        "WEB_CHAT_AUTH_TOKEN": "web-chat",
        "WEB_CHAT_AUTH_TOKEN_FILE": "/run/secrets/web_chat",
        "TELEGRAM_BOT_TOKEN": "telegram",
        "PHOTON_PROJECT_SECRET": "photon",
        "ADAPTER_HOST_AUTH_TOKEN": "adapter",
        "ACTIVITY_COLLECTOR_ADMIN_TOKEN": "activity-admin",
        "ACTIVITY_COLLECTOR_INGEST_TOKEN": "activity-ingest",
        "BW_SESSION_FILE": "/run/secrets/gh",
        "VAULT_TOKEN": "vault",
        "ACCESS_GATEWAY_SIGNING_KEY": "gateway-key",
        "ACCESS_SCHEDULER_SIGNING_KEY": "scheduler-key",
        "ACCESS_SCHEDULER_SIGNING_KEY_FILE": "/run/secrets/scheduler",
        "OPENSHELL_SSH_HANDSHAKE_SECRET": "handshake",
        "SECURE_TOOL_BROKER_TOKEN": "root",
    }


def test_manager_and_agents_hold_no_gateway_channel_or_broker_tool_secret(tmp_path: Path) -> None:
    from docker.launch_headless import build_startup_agent_environments

    env = _secret_env()
    manager = scoped_environment("manager", env, broker_root="root", caller_label="manager")
    agents = build_startup_agent_environments((("Coder", ["run"]),), base_env=env, broker_root="root")

    for process_env in (manager, agents["Coder"]):
        assert not {
            "WEB_CHAT_AUTH_TOKEN",
            "WEB_CHAT_AUTH_TOKEN_FILE",
            "TELEGRAM_BOT_TOKEN",
            "PHOTON_PROJECT_SECRET",
            "ADAPTER_HOST_AUTH_TOKEN",
            "ACTIVITY_COLLECTOR_ADMIN_TOKEN",
            "BW_SESSION_FILE",
            "VAULT_TOKEN",
            "ACCESS_GATEWAY_SIGNING_KEY",
            "OPENSHELL_SSH_HANDSHAKE_SECRET",
        } & set(process_env)
        assert process_env["OPENAI_API_KEY"] == "model"
        assert process_env["ACTIVITY_COLLECTOR_INGEST_TOKEN"] == "activity-ingest"
        assert process_env["SECURE_TOOL_BROKER_TOKEN"] != "root"
    assert manager["ACCESS_SCHEDULER_SIGNING_KEY"] == "scheduler-key"
    assert "ACCESS_SCHEDULER_SIGNING_KEY" not in agents["Coder"]
    assert "ACCESS_SCHEDULER_SIGNING_KEY_FILE" not in agents["Coder"]


def test_gateway_and_services_get_only_their_own_secrets(tmp_path: Path) -> None:
    environments = build_service_process_environments(
        runtime_env=_secret_env(),
        inherited_env=_secret_env(),
        manifest_paths_by_service={
            service: tmp_path / f"{service}.json"
            for service in ("gateway", "activity_collector", "secure_broker", "execution_controller", "adapter_host")
        },
    )

    gateway = environments.gateway
    assert gateway["WEB_CHAT_AUTH_TOKEN"] == "web-chat" and gateway["TELEGRAM_BOT_TOKEN"] == "telegram"
    assert gateway["ACCESS_GATEWAY_SIGNING_KEY"] == "gateway-key" and gateway["XAI_API_KEY"] == "voice"
    assert not {"BW_SESSION_FILE", "VAULT_TOKEN", "OPENAI_API_KEY", "EMBEDDING_API_KEY", "ACCESS_SCHEDULER_SIGNING_KEY"} & set(gateway)
    adapter_host = environments.adapter_host
    assert adapter_host["TELEGRAM_BOT_TOKEN"] == "telegram" and adapter_host["ADAPTER_HOST_AUTH_TOKEN"] == "adapter"
    assert not {"WEB_CHAT_AUTH_TOKEN", "ACCESS_GATEWAY_SIGNING_KEY", "OPENAI_API_KEY"} & set(adapter_host)
    broker = environments.secure_broker
    assert broker["VAULT_TOKEN"] == "vault" and broker["SECURE_TOOL_BROKER_TOKEN"] == "root"
    assert not {"WEB_CHAT_AUTH_TOKEN", "TELEGRAM_BOT_TOKEN", "OPENAI_API_KEY", "ACCESS_GATEWAY_SIGNING_KEY"} & set(broker)
    assert set(environments.execution_controller) - {"UA_RUNTIME_MANIFEST"} == {"PATH", "NATS_PASSWORD"}
    collector = environments.activity_collector
    assert collector["ACTIVITY_COLLECTOR_ADMIN_TOKEN"] == "activity-admin"
    assert "WEB_CHAT_AUTH_TOKEN" not in collector


def test_a_configured_secret_name_reaches_the_same_processes_as_the_default(tmp_path: Path) -> None:
    from docker.launch_headless import configured_secret_names

    config = _make_config(tmp_path)
    config.interactive_apps.internal_website.web_chat_token_env_var = "TEAM_WEB_CHAT_TOKEN"
    renamed = configured_secret_names(config)
    env = {"TEAM_WEB_CHAT_TOKEN": "web", "TEAM_WEB_CHAT_TOKEN_FILE": "/run/secrets/web"}

    assert renamed == {"TEAM_WEB_CHAT_TOKEN": "WEB_CHAT_AUTH_TOKEN"}
    assert scoped_environment("gateway", env, renamed=renamed) == env
    assert scoped_environment("manager", env, renamed=renamed) == {}


def test_a_runtime_restart_reuses_the_scoped_environments(monkeypatch) -> None:
    """A restart must not hand a process more secrets than it started with."""

    launched: list[tuple[str, dict[str, str]]] = []
    requests = iter([{"scope": "all", "reason": "test", "request_path": "r"}])

    class FakeProcess:
        pid = 1

        def __init__(self, name: str):
            self.name = name
            self.terminated = False

        def poll(self):
            if self.terminated:
                return 0
            restarted = sum(1 for launched_name, _ in launched if launched_name == "manager") > 1
            return 0 if self.name == "manager" and restarted else None

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            self.terminated = True

        def wait(self, timeout=None):
            return 0

    def fake_popen(command, **kwargs):
        launched.append((command[0], dict(kwargs["env"])))
        return FakeProcess(command[0])

    monkeypatch.setattr("docker.launch_headless.subprocess.Popen", fake_popen)
    monkeypatch.setattr("docker.launch_headless.time.sleep", lambda _seconds: None)
    monkeypatch.setattr(
        "docker.launch_headless.pop_runtime_restart_request", lambda _path: next(requests, None)
    )
    envs = {
        "manager": scoped_environment("manager", _secret_env()),
        "gateway": scoped_environment("gateway", _secret_env()),
        "activity": scoped_environment("activity_collector", _secret_env()),
        "adapter": scoped_environment("adapter_host", _secret_env()),
        "agent": scoped_environment("agent", _secret_env()),
    }

    run_supervised(
        manager_command=["manager"],
        startup_agent_commands=(("Coder", ["agent"]),),
        gateway_command=["gateway"],
        activity_collector_command=["activity"],
        adapter_host_command=["adapter"],
        manager_env=envs["manager"],
        gateway_env=envs["gateway"],
        activity_collector_env=envs["activity"],
        adapter_host_env=envs["adapter"],
        startup_agent_envs={"Coder": envs["agent"]},
    )

    assert [name for name, _ in launched].count("manager") == 2, "the restart ran"
    for name, env in launched:
        assert env == envs[name], name


# --- the manager database is set up before any service opens it -------------


class _StopAfterPreparation(Exception):
    pass


def _launch_until_after_preparation(tmp_path: Path, monkeypatch, prepare) -> tuple[int | None, list[str]]:
    """Run the launcher's main up to the step after the database setup."""

    import docker.launch_headless as lh

    config_path = _make_config(tmp_path).save(tmp_path / "instance" / "instance_config.yaml")
    steps: list[str] = []
    monkeypatch.setattr(lh, "acquire_process_run", lambda _path: steps.append("run lock") or SimpleNamespace())
    monkeypatch.setattr(lh, "prepare_manager_database", lambda config: steps.append("prepare") or prepare(config))

    def next_step(*_args, **_kwargs):
        steps.append("manifests")
        raise _StopAfterPreparation

    monkeypatch.setattr(lh, "write_runtime_manifests", next_step)
    monkeypatch.setattr(lh, "validate_runtime_layout", lambda config: None)
    monkeypatch.setattr(sys, "argv", ["launch_headless.py", "--config", str(config_path)])
    try:
        return lh.main(), steps
    except _StopAfterPreparation:
        return None, steps


def _source_stripped_app(tmp_path: Path, *, with_consumer_check: bool = True) -> Path:
    """An app folder as images leave it: compiled programs, no Python sources."""

    root = tmp_path / "app"
    (root / "scripts").mkdir(parents=True)
    if with_consumer_check:
        (root / "scripts" / "reconcile_nats_consumers.pyc").write_bytes(b"compiled")
    return root


def _record_consumer_check_runs(monkeypatch, outcome) -> list[tuple[list[str], dict]]:
    import docker.launch_headless as lh

    runs: list[tuple[list[str], dict]] = []

    def fake_run(command, **kwargs):
        runs.append((list(command), kwargs))
        if isinstance(outcome, BaseException):
            raise outcome
        return subprocess.CompletedProcess(command, outcome)

    monkeypatch.setattr(lh.subprocess, "run", fake_run)
    return runs


def _run_lock(tmp_path: Path, *, proven: bool = True):
    from runtime_hosting.process_run import ProcessRunLock

    return ProcessRunLock(run_id="run_test", fd=None, proven=proven, path=tmp_path / "process_run.lock")


# --- the message streams exist before any service checks them ----------------

# Stand-ins for the started services. The gateway creates the team's streams
# only after the manager's single check, the order slow storage produced; the
# manager runs the same check every participant runs when it connects.
_STREAM_CHECK_CHILD = '''
import asyncio
import sys
import time
from pathlib import Path

repo_root, role, config_path, folder = sys.argv[1:]
sys.path.insert(0, repo_root)
folder = Path(folder)

from assistant_gateway.config import GatewayInstanceConfig
from assistant_gateway.nats_manager_runtime import NatsGatewayManagerRuntime
from custom_transport.nats_adapter import NatsTransportAdapter, NatsTransportConfig
from custom_transport.nats_topology import NatsTopologyMismatch
from custom_transport.subjects import NatsSubjectMapper


def wait_for(name, seconds):
    deadline = time.monotonic() + seconds
    while not (folder / name).exists() and time.monotonic() < deadline:
        time.sleep(0.05)


async def ignore(_envelope):
    return None


async def gateway(config):
    wait_for("manager.checked", 10)
    runtime = NatsGatewayManagerRuntime.from_gateway_config(config)
    await runtime.connect(on_response=ignore, on_operational=ignore, on_presence=ignore)
    (folder / "gateway.connected").touch()
    await asyncio.sleep(60)


async def manager(config):
    transport = config.transport
    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(
            servers=list(transport.nats_servers or [transport.nats_url]),
            subject_prefix=transport.subject_prefix,
            storage=transport.storage,
            replicas=transport.replicas,
            duplicate_window_seconds=transport.duplicate_window_seconds,
            work_max_age_seconds=transport.work_max_age_seconds,
            presence_max_age_seconds=transport.presence_max_age_seconds,
            user=transport.nats_user,
            password=transport.nats_password,
        ),
        mapper=NatsSubjectMapper(team_id=config.manager.team_id, subject_prefix=transport.subject_prefix),
    )
    try:
        await adapter.connect()
    except NatsTopologyMismatch as exc:
        (folder / "manager.checked").write_text(str(exc))
        sys.exit(1)
    (folder / "manager.checked").write_text("ok")
    await adapter.close()
    wait_for("gateway.connected", 20)


config = GatewayInstanceConfig.load_for_process(config_path)
if role == "gateway":
    asyncio.run(gateway(config))
elif role == "manager":
    asyncio.run(manager(config))
else:
    time.sleep(60)
'''


def _delete_streams(nats_url: str, settings, mapper) -> None:
    import asyncio

    import nats
    from nats.js.errors import NotFoundError

    async def delete() -> None:
        connection = await nats.connect(servers=[nats_url], user=settings.nats_user, password=settings.nats_password)
        try:
            jetstream = connection.jetstream()
            for name in (mapper.work_stream_name(), mapper.presence_stream_name(), mapper.dead_letter_stream_name()):
                try:
                    await jetstream.delete_stream(name)
                except NotFoundError:
                    pass
        finally:
            await connection.close()

    asyncio.run(delete())


def _prepare_launch(tmp_path: Path, monkeypatch, *, team_id: str, env: Mapping[str, str]) -> Path:
    """Let the launcher's main run to its services; the steps that start other tools are left out."""

    import docker.launch_headless as lh
    from access_control.identity import ISSUER_GATEWAY, ISSUER_SCHEDULER, generate_signing_key

    config = GatewayInstanceConfig.create(
        instance_name="streamtest", instance_root=str(tmp_path / "instance"), team_id=team_id, timezone="UTC"
    )
    config_path = config.save(tmp_path / "instance" / "instance_config.yaml")
    for name, value in {
        "ACCESS_GATEWAY_SIGNING_KEY": generate_signing_key(ISSUER_GATEWAY)[0],
        "ACCESS_SCHEDULER_SIGNING_KEY": generate_signing_key(ISSUER_SCHEDULER)[0],
        "SECURE_TOOL_BROKER_TOKEN": "root",
        **env,
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, "argv", ["launch_headless.py", "--config", str(config_path)])
    for name, replacement in {
        "validate_runtime_layout": lambda _config: None,
        "use_process_timezone": lambda _env: None,
        "run_nats_consumer_preflight": lambda **_kwargs: None,
        "ensure_managed_sealbox_service": lambda _config, env: None,
        "ensure_openshell_gateway": lambda _config, env: None,
        "ensure_openshell_sandbox": lambda _config, env: None,
        "validate_memory_graph_embedding_preflight": lambda *_args, **_kwargs: None,
    }.items():
        monkeypatch.setattr(lh, name, replacement)
    monkeypatch.setattr(lh.signal, "signal", lambda *_args: None)
    return config_path


def _stream_setup_case(tmp_path: Path, *, team_id: str, storage: str = "file") -> tuple[Path, dict[str, str]]:
    from live_nats_client import resolve_live_transport_settings

    settings = resolve_live_transport_settings()
    config = GatewayInstanceConfig.create(
        instance_name="streamtest", instance_root=str(tmp_path / "instance"), team_id=team_id, timezone="UTC"
    )
    config.transport.storage = storage
    env = {
        "NATS_URL": settings.nats_servers[0],
        "NATS_USER": settings.nats_user or "",
        "NATS_PASSWORD": settings.nats_password or "",
    }
    return config.save(tmp_path / "instance" / "instance_config.yaml"), env


# -- /upgrade: the supervisor runs export requests ----------------------------------------


def _export_request(requests_dir: Path, export_id: str, minute: int) -> None:
    from datetime import datetime, timezone

    from transfer_codec.export_requests import TeamExportRequestV1, write_export_request

    write_export_request(
        requests_dir,
        TeamExportRequestV1(
            export_id=export_id,
            team_id="team_test",
            owner_person_id="usr_owner",
            requested_at_utc=datetime(2026, 10, 14, 10, minute, tzinfo=timezone.utc),
        ),
    )

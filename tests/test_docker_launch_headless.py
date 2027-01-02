from __future__ import annotations

from collections.abc import Mapping
import logging
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime_settings.transport import TransportSettings
from runtime_settings.instance_config import (
    GatewayInstanceConfig,
)
from docker import message_hosts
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
    config.transport.nats_url = "tls://nats.internal:4222"
    config.transport.nats_servers = ["tls://nats.internal:4222"]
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
    assert env_defaults["NATS_URL"] == "tls://nats.internal:4222"
    assert env_defaults["NATS_SERVERS"] == "tls://nats.internal:4222"
    assert env_defaults["NATS_NAME"] == "team-test"
    assert env_defaults["DEFAULT_TEAM_ID"] == "team_test"
    assert env_defaults["DEFAULT_REQUEST_TIMEZONE"] == "America/Phoenix"
    assert "MEMORY_GRAPH_ENABLED" not in env_defaults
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
        "NATS_URL=tls://env-file-nats:4222\n"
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

    assert process_env["NATS_URL"] == "tls://env-file-nats:4222"
    assert process_env["DEFAULT_TEAM_ID"] == "process-team"
    assert process_env["EXTRA_TOKEN"] == "from-process"
    assert process_env["GOG_KEYRING_PASSWORD"] == "from-file"
    assert (
        process_env["INTERNAL_WEBSITE_BASE_URL"]
        == "http://docs-from-process.example.test"
    )


def test_build_process_env_drops_a_store_folder_from_team_env_and_keeps_the_inherited_one(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Only the start of the bundled NATS server sets it; under the bundle it arrives inherited."""

    from ua_kernel.nats_service_config import BUNDLED_NATS_STORE_DIR_ENV

    config = _make_config(tmp_path)
    env_file = tmp_path / "team.env"
    env_file.write_text(f"{BUNDLED_NATS_STORE_DIR_ENV}=/srv/from-team-env\n", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="docker.launch_headless"):
        alone = build_process_env(config, env_path=env_file, base_env={})
        inherited = build_process_env(
            config, env_path=env_file, base_env={BUNDLED_NATS_STORE_DIR_ENV: "/data/services/nats/data"}
        )

    assert BUNDLED_NATS_STORE_DIR_ENV not in alone
    assert inherited[BUNDLED_NATS_STORE_DIR_ENV] == "/data/services/nats/data"
    assert caplog.text.count(f"event=bundled_nats_marker_dropped source={env_file}") == 2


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
    monkeypatch.delenv("SECURE_TOOL_BROKER_TOKEN", raising=False)
    monkeypatch.delenv("SECURE_TOOL_BROKER_TOKEN_FILE", raising=False)
    monkeypatch.delenv("GOG_KEYRING_PASSWORD", raising=False)
    monkeypatch.delenv("GOG_KEYRING_PASSWORD_FILE", raising=False)
    config = _make_config(tmp_path)
    broker_secret_path = tmp_path / "broker.token"
    keyring_secret_path = tmp_path / "gog.password"
    broker_secret_path.write_text("broker-from-secret-file\n", encoding="utf-8")
    keyring_secret_path.write_text("from-secret-file\n", encoding="utf-8")
    env_file = tmp_path / "team.env"
    env_file.write_text(
        "SECURE_TOOL_BROKER_TOKEN=broker-from-team-env\nGOG_KEYRING_PASSWORD=from-team-env\n", encoding="utf-8"
    )

    process_env = build_process_env(
        config,
        env_path=env_file,
        base_env={
            "SECURE_TOOL_BROKER_TOKEN_FILE": str(broker_secret_path),
            "GOG_KEYRING_PASSWORD_FILE": str(keyring_secret_path),
        },
    )

    assert process_env["SECURE_TOOL_BROKER_TOKEN"] == "broker-from-secret-file"
    assert process_env["GOG_KEYRING_PASSWORD"] == "from-secret-file"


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


def test_launch_refuses_removed_task_context_signing_keys(tmp_path: Path) -> None:
    from docker.launch_headless import build_process_env

    config = _make_config(tmp_path)
    for key in (
        "ACCESS_GATEWAY_SIGNING_KEY",
        "ACCESS_GATEWAY_SIGNING_KEY_FILE",
        "ACCESS_SCHEDULER_SIGNING_KEY",
        "ACCESS_SCHEDULER_SIGNING_KEY_FILE",
        "ACCESS_CONTEXT_VERIFY_KEYS",
        "ACCESS_CONTEXT_VERIFY_KEYS_FILE",
    ):
        with pytest.raises(ValueError, match=key):
            build_process_env(config, env_path=None, base_env={key: "obsolete-value"})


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


def test_removed_signing_keys_never_reach_any_scoped_process(tmp_path: Path) -> None:
    from docker.launch_headless import BROKER_TOKEN_ENV
    from env_secrets import materialize_secret_file_envs

    (tmp_path / "broker_root").write_text("root-secret", encoding="utf-8")
    env = {
        "ACCESS_GATEWAY_SIGNING_KEY": "obsolete-gateway-key",
        "ACCESS_GATEWAY_SIGNING_KEY_FILE": "/run/secrets/gateway_key",
        "ACCESS_SCHEDULER_SIGNING_KEY": "obsolete-scheduler-key",
        "ACCESS_SCHEDULER_SIGNING_KEY_FILE": "/run/secrets/scheduler_key",
        "ACCESS_CONTEXT_VERIFY_KEYS": "[]",
        f"{BROKER_TOKEN_ENV}_FILE": str(tmp_path / "broker_root"),
    }
    materialize_secret_file_envs({f"{BROKER_TOKEN_ENV}_FILE": str(tmp_path / "broker_root")})

    for process in ("manager", "gateway", "agent", "secure_broker", "team_services", "installation_authority"):
        scoped = scoped_environment(
            process,
            env,
            broker_root="root-secret" if process == "agent" else None,
            caller_label="agent/Coder" if process == "agent" else None,
        )
        assert not {
            key
            for key in scoped
            if key.startswith(("ACCESS_GATEWAY_SIGNING_KEY", "ACCESS_SCHEDULER_SIGNING_KEY", "ACCESS_CONTEXT_VERIFY_KEYS"))
        }, process
    worker = scoped_environment("agent", env, broker_root="root-secret", caller_label="agent/Coder")
    assert f"{BROKER_TOKEN_ENV}_FILE" not in worker and worker[BROKER_TOKEN_ENV] != "root-secret"


def _secret_env() -> dict[str, str]:
    """One value for each kind of secret, plus Docker secret file companions."""

    return {
        "PATH": "/usr/bin",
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
            "OPENSHELL_SSH_HANDSHAKE_SECRET",
        } & set(process_env)
        assert process_env["OPENAI_API_KEY"] == "model"
        assert process_env["ACTIVITY_COLLECTOR_INGEST_TOKEN"] == "activity-ingest"
        assert process_env["SECURE_TOOL_BROKER_TOKEN"] != "root"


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
    assert gateway["XAI_API_KEY"] == "voice"
    assert not {"BW_SESSION_FILE", "VAULT_TOKEN", "OPENAI_API_KEY", "EMBEDDING_API_KEY"} & set(gateway)
    adapter_host = environments.adapter_host
    assert adapter_host["TELEGRAM_BOT_TOKEN"] == "telegram" and adapter_host["ADAPTER_HOST_AUTH_TOKEN"] == "adapter"
    assert not {"WEB_CHAT_AUTH_TOKEN", "OPENAI_API_KEY"} & set(adapter_host)
    broker = environments.secure_broker
    assert broker["VAULT_TOKEN"] == "vault" and broker["SECURE_TOOL_BROKER_TOKEN"] == "root"
    assert not {"WEB_CHAT_AUTH_TOKEN", "TELEGRAM_BOT_TOKEN", "OPENAI_API_KEY"} & set(broker)
    assert set(environments.execution_controller) - {"UA_RUNTIME_MANIFEST"} == {"PATH"}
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


class _SupervisedProcess:
    """A child that runs until it is stopped; a second team lead exits at once, ending the run."""

    def __init__(self, name: str, events: list[str]):
        self.name, self.events, self.code = name, events, None
        self.pid = len(events)
        if name == "manager" and events.count("start:manager") > 1:
            self.code = 0

    def poll(self):
        return self.code

    def terminate(self) -> None:
        self.events.append(f"stop:{self.name}")
        self.code = 0

    def kill(self) -> None:
        self.code = -9

    def wait(self, timeout=None):
        return self.code


class _RecordedExports:
    """Stands in for TeamExportRunner (/upgrade's export requests): records each poll and the stop."""

    def __init__(self, events: list[str]) -> None:
        self.events = events

    def poll(self) -> None:
        self.events.append("poll:exports")

    def stop(self) -> None:
        self.events.append("stop:exports")


def _supervised_with_message_services(tmp_path: Path, monkeypatch, *, restart_team_services, with_exports=False):
    """run_supervised with real MessageServices and one restart of everything; returns the events and the run.

    ``with_exports`` also passes main's /upgrade export runner (a recorder), as ``main()`` does.
    """

    from installation_authority.expected_hosts import ExpectedHost, read_expected_hosts
    from ua_kernel.instance_layout import InstanceLayout

    events: list[str] = []
    handlers: dict = {}
    requests = iter([{"scope": "all", "reason": "Config editor requested restart", "request_path": "r"}])
    limits = iter([2, 5])

    def hosts() -> dict[str, ExpectedHost]:
        # As the saved configuration lists them; the operator raised a host's session limit meanwhile.
        limit = next(limits)
        events.append(f"hosts:{limit}")
        return {"lead-host": ExpectedHost("lead-host", "lead-host.0123", "AAAA", frozenset({"lead_host"}),
                                          frozenset({"team_test"}), frozenset({"researcher"}), limit)}

    def start_authority(layout, command, env, *, cwd, timeout_seconds, stop_requested):
        listed = read_expected_hosts(layout.trust_expected_hosts_path)["lead-host"].session_limit
        events.append(f"start:authority:{env.get('REFRESHED', 'launch')}:limit={listed}")
        return _SupervisedProcess("authority", events)

    def start_team_services(layout, command, env, *, cwd, timeout_seconds, stop_requested):
        events.append(f"start:team-services:{env.get('REFRESHED', 'launch')}")
        if events.count("start:authority:installation authority:limit=5"):
            return restart_team_services(events, handlers)
        return _SupervisedProcess("team-services", events)

    def fake_popen(command, **_kwargs):
        events.append(f"start:{command[0]}")
        return _SupervisedProcess(command[0], events)

    monkeypatch.setattr(message_hosts, "start_installation_authority", start_authority)
    monkeypatch.setattr(message_hosts, "start_team_services", start_team_services)
    monkeypatch.setattr("docker.launch_headless.subprocess.Popen", fake_popen)
    monkeypatch.setattr("docker.launch_headless.time.sleep", lambda _seconds: None)
    monkeypatch.setattr("docker.launch_headless.signal.signal", handlers.__setitem__)
    monkeypatch.setattr("docker.launch_headless.pop_runtime_restart_request", lambda _path: next(requests, None))
    services = message_hosts.MessageServices(InstanceLayout.at(tmp_path), hosts, TransportSettings, ["authority"], {},
                                             ["team-services"], {}, cwd=tmp_path)
    assert services.start() is True  # what the launcher does before it supervises

    code = run_supervised(
        manager_command=["manager"],
        startup_agent_commands=(("Coder", ["agent"]),),
        gateway_command=["gateway"],
        activity_collector_command=["activity"],
        external_processes=(("nats", _SupervisedProcess("nats", events)),),
        manager_env={},
        gateway_env={},
        activity_collector_env={},
        startup_agent_envs={"Coder": {}},
        # Recomputes each restarted process's copies of saved settings (docker.settings_environment).
        settings_environment=SimpleNamespace(refresh=lambda env, process: {**env, "REFRESHED": process}),
        message_services=services,
        team_exports=_RecordedExports(events) if with_exports else None,
    )
    return events, code


def test_a_restart_of_everything_restarts_the_authority_and_the_team_services_first(tmp_path: Path, monkeypatch) -> None:
    """Plan 13B.2: they read the approved hosts and their settings at start, so the configuration editor's
    restart restarts them too, before the hosts that need them, with the expected hosts written again first."""

    events, code = _supervised_with_message_services(
        tmp_path, monkeypatch, restart_team_services=lambda events, _handlers: _SupervisedProcess("team-services", events)
    )

    assert code == 0
    restart = events.index("stop:gateway")
    assert events[:restart] == [
        "hosts:2", "start:authority:launch:limit=2", "start:team-services:launch",
        "start:manager", "start:agent", "start:activity", "start:gateway",
    ]
    assert events[restart:restart + 13] == [
        # The others first, then the team services and the authority, the reverse of their start.
        "stop:gateway", "stop:activity", "stop:agent", "stop:manager", "stop:team-services", "stop:authority",
        # The raised limit is approved before the authority starts again; each restarted process reads its saved
        # settings again; the team lead and the others start only once both are ready.
        "hosts:5", "start:authority:installation authority:limit=5", "start:team-services:team services",
        "start:manager", "start:agent", "start:activity", "start:gateway",
    ]
    # The second team lead ends the run: everything stops, the authority and the team services after the others.
    assert events[restart + 13:] == [
        "stop:gateway", "stop:activity", "stop:agent", "stop:team-services", "stop:authority", "stop:nats",
    ]


def test_a_restart_whose_team_services_cannot_start_again_stops_the_runtime(tmp_path: Path, monkeypatch, caplog) -> None:
    def fail(_events, _handlers):
        raise RuntimeError("The team services did not get ready within 98 seconds: they join and take the team's lock")

    events, code = _supervised_with_message_services(tmp_path, monkeypatch, restart_team_services=fail)

    assert code == 1
    assert "event=runtime_restart_failed" in caplog.text and "did not get ready within 98 seconds" in caplog.text
    assert events.count("start:manager") == 1, "nothing else starts without the team services"
    assert events[-2:] == ["stop:authority", "stop:nats"]


def test_a_stop_while_the_restarted_team_services_start_ends_the_run_cleanly(tmp_path: Path, monkeypatch) -> None:
    def stopped_meanwhile(events, handlers):
        handlers[signal.SIGTERM](signal.SIGTERM, None)
        return _SupervisedProcess("team-services", events)

    events, code = _supervised_with_message_services(tmp_path, monkeypatch, restart_team_services=stopped_meanwhile)

    assert code == 0
    assert events.count("start:manager") == 1
    assert events[-3:] == ["stop:team-services", "stop:authority", "stop:nats"]


def test_the_upgrade_export_runner_is_polled_with_the_message_services_and_stopped_before_everything(
    tmp_path: Path, monkeypatch
) -> None:
    """Main's /upgrade export runner beside release's message services (the merged supervise loop).

    It is polled while the team runs, after a restart of everything has finished, and is stopped first,
    before the processes an export talks to and before the team services and the authority.
    """

    events, code = _supervised_with_message_services(
        tmp_path, monkeypatch, with_exports=True,
        restart_team_services=lambda events, _handlers: _SupervisedProcess("team-services", events),
    )

    assert code == 0
    assert events.count("poll:exports") == 1
    assert events.index("poll:exports") > events.index("start:team-services:team services"), "after the restart"
    final_stop = events.index("stop:exports")
    assert events[final_stop:] == [
        "stop:exports", "stop:gateway", "stop:activity", "stop:agent", "stop:team-services", "stop:authority",
        "stop:nats",
    ]


def test_a_stop_during_a_restart_takes_no_export_request_and_still_stops_the_runner(
    tmp_path: Path, monkeypatch
) -> None:
    def stopped_meanwhile(events, handlers):
        handlers[signal.SIGTERM](signal.SIGTERM, None)
        return _SupervisedProcess("team-services", events)

    events, code = _supervised_with_message_services(
        tmp_path, monkeypatch, with_exports=True, restart_team_services=stopped_meanwhile
    )

    assert code == 0
    assert "poll:exports" not in events, "the loop ends before it takes a new export request"
    assert events[-4:] == ["stop:exports", "stop:team-services", "stop:authority", "stop:nats"]


def test_first_start_steps_import_credentials_then_move_adapter_host_files_once(tmp_path: Path) -> None:
    """The credential import (broker's environment) runs before the file move (gateway's), each only when needed."""

    from docker.launch_headless import build_first_start_tasks

    config = _make_config(tmp_path)
    config_path = tmp_path / "instance" / "instance_config.yaml"
    broker_env, gateway_env = {"SECURE_TOOL_BROKER_TOKEN": "root"}, {"ROLE": "gateway"}

    def steps() -> list[tuple[str, list[str], object]]:
        return [
            (name, command[-4:], env)
            for name, command, env in build_first_start_tasks(
                config, config_path, broker_env=broker_env, gateway_env=gateway_env
            )
        ]

    assert steps() == []
    handover = config.layout.team_import_credentials_path
    handover.parent.mkdir(parents=True)
    handover.write_text("{}")
    assert steps() == [
        ("first-start credential import", ["team", "finish-import", "--config", str(config_path)], broker_env),
    ]
    handover.unlink()
    assert steps() == []


# --- the manager database is set up before any service opens it -------------


class _StopAfterPreparation(Exception):
    pass


def _launch_until_after_preparation(tmp_path: Path, monkeypatch, prepare) -> tuple[int | None, list[str]]:
    """Run the launcher's main up to the step after the database setup."""

    import docker.launch_headless as lh

    config_path = _make_config(tmp_path).save(tmp_path / "instance" / "instance_config.yaml")
    steps: list[str] = []
    monkeypatch.setattr(lh, "acquire_process_run", lambda _path: steps.append("run lock") or SimpleNamespace())
    monkeypatch.setattr(lh, "prepare_instance_databases", lambda config: steps.append("prepare") or prepare(config))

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


def _prepare_launch(tmp_path: Path, monkeypatch, *, team_id: str, env: Mapping[str, str]) -> Path:
    """Let the launcher's main run to its services; the steps that start other tools are left out."""

    import docker.launch_headless as lh

    config = GatewayInstanceConfig.create(
        instance_name="streamtest", instance_root=str(tmp_path / "instance"), team_id=team_id, timezone="UTC"
    )
    config_path = config.save(tmp_path / "instance" / "instance_config.yaml")
    for name, value in {
        "SECURE_TOOL_BROKER_TOKEN": "root",
        **env,
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, "argv", ["launch_headless.py", "--config", str(config_path)])
    for name, replacement in {
        "validate_runtime_layout": lambda _config: None,
        "use_process_timezone": lambda _env: None,
        "ensure_managed_sealbox_service": lambda _config, env: None,
        "ensure_openshell_gateway": lambda _config, env: None,
        "ensure_openshell_sandbox": lambda _config, env: None,
    }.items():
        monkeypatch.setattr(lh, name, replacement)
    for name in ("start_installation_authority", "start_team_services"):
        monkeypatch.setattr(message_hosts, name, lambda *_args, **_kwargs: _StandInProcess())
    monkeypatch.setattr(lh.signal, "signal", lambda *_args: None)
    return config_path


class _StandInProcess:
    """A started process that keeps running, for launches whose services the tests replace."""

    returncode = None
    pid = 0

    def poll(self) -> None:
        return None

    def terminate(self) -> None:
        pass

    def kill(self) -> None:
        pass

    def send_signal(self, _signum: int) -> None:
        pass

    def wait(self, timeout: float | None = None) -> int:
        return 0


def test_the_authority_and_the_team_services_start_after_the_streams_each_ready_before_the_services(
    tmp_path: Path, monkeypatch
) -> None:
    """docker.message_hosts: the trust folder, the authority, then the team services, before any other host starts."""

    import docker.launch_headless as lh
    from env_secrets import PROCESS_INSTALLATION_AUTHORITY
    from installation_authority.expected_hosts import read_expected_hosts

    config_path = _prepare_launch(
        tmp_path, monkeypatch, team_id="team_test", env={"TEAM_LOCAL_NATS_ENABLED": "false", "NATS_URL": "nats://127.0.0.1:4222"}
    )
    steps: list[tuple[str, object]] = []
    authority = _StandInProcess()

    def start(layout, command, env, *, cwd, timeout_seconds, stop_requested):
        steps.append(("authority", (layout, command, env)))
        return authority

    team_services = _StandInProcess()

    def start_team_services(layout, command, env, *, cwd, timeout_seconds, stop_requested):
        # The real one returns only once they serve (docker.message_hosts.start_team_services).
        steps.append(("team services", (command, env)))
        return team_services

    monkeypatch.setattr(message_hosts, "start_installation_authority", start)
    monkeypatch.setattr(message_hosts, "start_team_services", start_team_services)
    monkeypatch.setattr(lh, "run_supervised", lambda **kwargs: steps.append(("services", kwargs)) or 0)

    assert lh.main() == 0
    assert [name for name, _ in steps] == ["authority", "team services", "services"]
    layout, command, env = steps[0][1]
    assert layout.trust_bootstrap_path.exists() and command[-3:] == ["run-installation-authority", "--config",
                                                                    str(config_path)]
    assert env["NATS_URL"] == "nats://127.0.0.1:4222" and "SECURE_TOOL_BROKER_TOKEN" not in env
    command, env = steps[1][1]
    assert command[-3:] == ["run-team-services", "--config", str(config_path)] and env["NATS_URL"] == "nats://127.0.0.1:4222"
    assert "SECURE_TOOL_BROKER_TOKEN" not in env
    # The team services and the gateway are hosts the authority approves without asking anyone.
    expected = read_expected_hosts(layout.trust_expected_hosts_path)
    assert expected["team-services"].roles == {"team_services", "scheduler"}
    assert expected["gateway"].roles == {"gateway"} and expected["gateway"].teams == {"team_test"}
    # The agent processes: the team lead's may run any type in the catalog, a startup agent's its one type.
    assert expected["lead"].roles == {"lead_host", "worker_host"} and expected["lead"].agent_types_from_catalog
    startup_hosts = [host for runtime, host in expected.items() if runtime.startswith("agent-")]
    assert startup_hosts and all(host.roles == {"worker_host"} and host.session_limit == 1
                                 and len(host.agent_types) == 1 for host in startup_hosts)
    services = steps[2][1]["message_services"]
    assert services.processes() == (("installation authority", authority), ("team services", team_services))
    assert PROCESS_INSTALLATION_AUTHORITY == "installation_authority"
    # The hosts to approve are read from the saved configuration each time, so a restart takes a saved change.
    saved = GatewayInstanceConfig.load_saved(config_path)
    saved.manager.team_id = "team_renamed"
    saved.save(config_path)
    assert services.hosts()["team-services"].teams == {"team_renamed"}


@pytest.mark.parametrize("failing", ["authority", "team services"])
def test_a_launch_stops_when_the_authority_or_the_team_services_cannot_start(
    tmp_path: Path, monkeypatch, caplog, failing: str
) -> None:
    import docker.launch_headless as lh

    _prepare_launch(tmp_path, monkeypatch, team_id="team_test", env={"TEAM_LOCAL_NATS_ENABLED": "false"})
    stopped: list[str] = []
    authority = _StandInProcess()

    def fail(*_args, **_kwargs):
        raise RuntimeError(f"The {failing} exited with code 1 before getting ready.")

    monkeypatch.setattr(message_hosts, "start_installation_authority",
                        fail if failing == "authority" else lambda *_args, **_kwargs: authority)
    monkeypatch.setattr(message_hosts, "start_team_services", fail)
    monkeypatch.setattr(lh, "terminate_process", lambda process, name: stopped.append(name))
    monkeypatch.setattr(lh, "run_supervised", lambda **_kwargs: pytest.fail("no service may start"))
    assert lh.main() == 2
    assert "event=message_services_start_failed" in caplog.text
    assert f"The {failing} exited with code 1" in caplog.text
    # A running authority is stopped with the launch.
    assert stopped == ([] if failing == "authority" else ["installation authority"])


def test_a_renamed_secret_never_reaches_the_installation_authority_or_the_team_services(
    tmp_path: Path, monkeypatch
) -> None:
    """Both get the NATS login only, also when a secret's variable has a configured name."""

    import docker.launch_headless as lh
    from docker import message_hosts

    config_path = _prepare_launch(
        tmp_path, monkeypatch, team_id="team_test",
        env={"TEAM_LOCAL_NATS_ENABLED": "false", "NATS_URL": "nats://127.0.0.1:4222", "TEAM_WEB_CHAT_TOKEN": "web"},
    )
    config = GatewayInstanceConfig.load(config_path)
    config.interactive_apps.internal_website.web_chat_token_env_var = "TEAM_WEB_CHAT_TOKEN"
    config.save(config_path)
    environments: list[Mapping[str, str]] = []
    for name in ("start_installation_authority", "start_team_services"):
        monkeypatch.setattr(message_hosts, name, lambda _layout, _command, env, **_kwargs:
                            environments.append(env) or _StandInProcess())
    monkeypatch.setattr(lh, "run_supervised", lambda **_kwargs: 0)

    assert lh.main() == 0
    assert len(environments) == 2
    for environment in environments:
        assert environment["NATS_URL"] == "nats://127.0.0.1:4222" and "TEAM_WEB_CHAT_TOKEN" not in environment


@pytest.mark.parametrize("interrupted_at", ["authority", "team services"])
def test_an_interrupted_message_services_start_stops_the_services_already_started(
    tmp_path: Path, monkeypatch, interrupted_at: str
) -> None:
    """Ctrl+C while waiting for the authority or the team services stops what started, then ends the launch."""

    import docker.launch_headless as lh
    from docker import message_hosts

    _prepare_launch(tmp_path, monkeypatch, team_id="team_test", env={"TEAM_LOCAL_NATS_ENABLED": "false"})
    stopped: list[object] = []

    def interrupted(*_args, **_kwargs):
        raise KeyboardInterrupt

    authority = _StandInProcess()
    monkeypatch.setattr(message_hosts, "start_installation_authority",
                        interrupted if interrupted_at == "authority" else lambda *_args, **_kwargs: authority)
    monkeypatch.setattr(message_hosts, "start_team_services", interrupted)
    monkeypatch.setattr(lh, "terminate_process", lambda process, name: stopped.append(name))
    monkeypatch.setattr(lh, "stop_external_processes", lambda processes, cleanup: stopped.append("external"))
    monkeypatch.setattr(lh, "run_supervised", lambda **_kwargs: pytest.fail("no service may start"))
    with pytest.raises(KeyboardInterrupt):
        lh.main()
    assert stopped == (["external"] if interrupted_at == "authority" else ["installation authority", "external"])


def test_a_stop_signal_while_the_message_services_start_stops_them_and_ends_the_launch_cleanly(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """``docker stop`` or Ctrl+C while the launcher waits for the team services (minutes after an unclean stop)
    stops what started, so the team services release their lock, and ends the launch without an error."""

    import docker.launch_headless as lh
    from docker import message_hosts

    install_handler = signal.signal
    _prepare_launch(tmp_path, monkeypatch, team_id="team_test", env={"TEAM_LOCAL_NATS_ENABLED": "false"})
    monkeypatch.setattr(lh.signal, "signal", install_handler)  # the launch's handlers are the subject here
    stopped: list[str] = []
    authority, team_services = _StandInProcess(), _StandInProcess()
    monkeypatch.setattr(message_hosts, "start_installation_authority", lambda *_args, **_kwargs: authority)

    def waiting_for_the_team_services(*_args, stop_requested, **_kwargs):
        os.kill(os.getpid(), signal.SIGINT)  # Ctrl+C, as the launcher waits
        assert stop_requested(), "the stop reached the wait"
        return team_services

    monkeypatch.setattr(message_hosts, "start_team_services", waiting_for_the_team_services)
    monkeypatch.setattr(lh, "terminate_process", lambda process, name: stopped.append(name))
    monkeypatch.setattr(lh, "stop_external_processes", lambda processes, cleanup: stopped.append("external"))
    monkeypatch.setattr(lh, "run_supervised", lambda **_kwargs: pytest.fail("no service may start"))
    previous = signal.getsignal(signal.SIGINT)
    with caplog.at_level(logging.INFO):
        assert lh.main() == 0
    assert stopped == ["team services", "installation authority", "external"]
    assert "event=message_services_start_stopped" in caplog.text
    assert signal.getsignal(signal.SIGINT) is previous, "the launcher's own handlers come back"


@pytest.mark.parametrize("started_by", ["bundle", "this_launcher"])
def test_the_gateway_gets_the_bundled_store_folder_and_keeps_it_across_an_in_app_restart(
    tmp_path: Path, monkeypatch, started_by: str
) -> None:
    """Under the bundle the folder is inherited; otherwise this launcher's own NATS start sets it."""

    import docker.launch_headless as lh
    from ua_kernel.nats_service_config import (
        BUNDLED_NATS_STORE_DIR_ENV,
        bundled_nats_store_dir,
        local_nats_url,
    )

    store = tmp_path / "nats" / "data"
    if started_by == "bundle":
        env = {
            "TEAM_LOCAL_NATS_ENABLED": "false",
            "NATS_URL": local_nats_url(),
            "NATS_SERVERS": local_nats_url(),
            BUNDLED_NATS_STORE_DIR_ENV: str(store),
        }
    else:
        env = {"TEAM_LOCAL_NATS_ENABLED": "true"}

        def start_local_nats(*, env, **_kwargs):
            env[BUNDLED_NATS_STORE_DIR_ENV] = str(store)  # what the real start sets once its server is ready
            return SimpleNamespace(pid=4222, poll=lambda: None)

        monkeypatch.setattr(lh, "start_local_nats", start_local_nats)
    _prepare_launch(tmp_path, monkeypatch, team_id="team_test", env=env)
    services: dict[str, object] = {}
    monkeypatch.setattr(lh, "run_supervised", lambda **kwargs: services.update(kwargs) or 0)

    assert lh.main() == 0
    gateway_env = services["gateway_env"]
    assert bundled_nats_store_dir(gateway_env) == store
    # An in-app restart recomputes the saved settings' copies and leaves this hand-off alone.
    restarted = services["settings_environment"].refresh(gateway_env, process="gateway")
    assert bundled_nats_store_dir(restarted) == store


def test_each_agent_process_is_told_its_host(tmp_path: Path, monkeypatch) -> None:
    """The launcher passes each agent process the host id it listed for the authority."""

    import docker.launch_headless as lh
    from runtime_settings.instance_config import GatewayInstanceConfig

    config_path = _prepare_launch(tmp_path, monkeypatch, team_id="team_test", env={})
    config = GatewayInstanceConfig.load_for_process(config_path)
    manager = lh.build_manager_command(config)
    assert manager[manager.index("--host-runtime") + 1] == "lead"
    commands = lh.build_startup_agent_commands(config)
    hosts = lh.agent_process_hosts(config, commands)
    for label, command in commands:
        runtime = command[command.index("--host-runtime") + 1]
        assert runtime in hosts
        assert hosts[runtime].agent_types == {lh.startup_agent_type(label)}


def test_scoped_environment_logs_count_at_info_and_withheld_names_at_debug_without_values(caplog) -> None:
    """scoped_environment logs concise withheld_count at INFO and full variable names (never values) at DEBUG."""

    env = {
        "NORMAL": "plain-value",
        "OPENAI_API_KEY": "super-secret-model-value",
        "VAULT_TOKEN": "super-secret-vault-value",
    }

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="docker.launch_headless"):
        scoped = scoped_environment("gateway", env)
    assert scoped == {"NORMAL": "plain-value"}
    info_records = [r for r in caplog.records if r.levelno == logging.INFO and "event=process_environment_scoped " in r.getMessage()]
    assert len(info_records) == 1
    info_msg = info_records[0].getMessage()
    assert "process=gateway" in info_msg
    assert "withheld_count=2" in info_msg
    assert "OPENAI_API_KEY" not in info_msg
    assert "VAULT_TOKEN" not in info_msg
    assert "super-secret-model-value" not in caplog.text
    assert "super-secret-vault-value" not in caplog.text

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="docker.launch_headless"):
        scoped_environment("gateway", env)
    debug_records = [
        r for r in caplog.records if r.levelno == logging.DEBUG and "event=process_environment_scoped_withheld" in r.getMessage()
    ]
    assert len(debug_records) == 1
    debug_msg = debug_records[0].getMessage()
    assert "process=gateway" in debug_msg
    assert "withheld=OPENAI_API_KEY,VAULT_TOKEN" in debug_msg
    assert "super-secret-model-value" not in caplog.text
    assert "super-secret-vault-value" not in caplog.text

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="docker.launch_headless"):
        scoped_environment("gateway", {"NORMAL": "plain-value"})
    zero_info = [r for r in caplog.records if r.levelno == logging.INFO and "event=process_environment_scoped " in r.getMessage()]
    zero_debug = [
        r for r in caplog.records if r.levelno == logging.DEBUG and "event=process_environment_scoped_withheld" in r.getMessage()
    ]
    assert len(zero_info) == 1 and "withheld_count=0" in zero_info[0].getMessage()
    assert len(zero_debug) == 1 and "withheld=-" in zero_debug[0].getMessage()


# -- /upgrade: the supervisor runs export requests ----------------------------------------


def _export_request(requests_dir: Path, export_id: str, minute: int) -> None:
    from datetime import datetime, timezone

    from ua_kernel.transfer.export_requests import TeamExportRequestV1, write_export_request

    write_export_request(
        requests_dir,
        TeamExportRequestV1(
            export_id=export_id,
            team_id="team_test",
            owner_person_id="usr_owner",
            requested_at_utc=datetime(2026, 10, 14, 10, minute, tzinfo=timezone.utc),
        ),
    )


def test_activity_collector_command_and_scoped_telemetry_secrets(tmp_path: Path) -> None:
    from activity_collector.binary import inject_collector_postgres_dsn
    from docker.launch_headless import build_activity_collector_command

    cmd = build_activity_collector_command(tmp_path / "instance_config.yaml")
    assert Path(cmd[0]).name == "ua-telemetry"
    assert cmd[1:] == ["serve"]

    base = {
        "ACTIVITY_COLLECTOR_POSTGRES_DSN": "postgresql://u:collector_pw@db:5432/collector",
        "ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN": "acq_secret_agent_query",
        "POSTGRES_DSN": "postgresql://u:manager_pw@db:5432/manager",
    }
    collector_env = scoped_environment("activity_collector", base)
    manager_env = scoped_environment("manager", base)
    agent_env = scoped_environment("agent", base)
    gateway_env = scoped_environment("gateway", base)
    broker_env = scoped_environment("secure_broker", base)

    assert collector_env["ACTIVITY_COLLECTOR_POSTGRES_DSN"] == base["ACTIVITY_COLLECTOR_POSTGRES_DSN"]
    for other in (manager_env, agent_env, gateway_env, broker_env):
        assert "ACTIVITY_COLLECTOR_POSTGRES_DSN" not in other

    for allowed in (manager_env, agent_env, collector_env):
        assert allowed["ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN"] == "acq_secret_agent_query"
    for withheld in (gateway_env, broker_env):
        assert "ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN" not in withheld

    config = _make_config(tmp_path)
    config.activity_collector.storage.backend = "postgres"
    config.activity_collector.storage.postgres.dsn = "postgresql://u:dedicated@db:5432/act"
    injected = inject_collector_postgres_dsn(
        config,
        {"POSTGRES_DSN": base["POSTGRES_DSN"]},
        source_env={"POSTGRES_DSN": base["POSTGRES_DSN"]},
    )
    assert injected["ACTIVITY_COLLECTOR_POSTGRES_DSN"] == "postgresql://u:dedicated@db:5432/act"


def test_in_app_restart_refreshes_activity_collector_manifest_and_config_dsn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C66 / C77(4): In-app scope='all' restart refreshes collector manifest and config-sourced Postgres DSN."""
    import json
    import yaml
    from docker.launch_headless import (
        build_activity_collector_restart_refresher,
        run_supervised,
    )
    from runtime_hosting.manifest_rendering import write_runtime_manifests
    from ua_kernel.storage_backends import ACTIVITY_COLLECTOR_POSTGRES_DSN_ENV

    def _write_config_with_dsn(cfg: GatewayInstanceConfig, path: Path) -> None:
        raw = cfg.to_yaml_dict()
        if cfg.activity_collector.storage.postgres.dsn:
            raw.setdefault("activity_collector", {}).setdefault("storage", {}).setdefault(
                "postgres", {}
            )["dsn"] = cfg.activity_collector.storage.postgres.dsn
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    config = _make_config(tmp_path)
    config.retention.activity_events_days = 45
    config.activity_collector.storage.backend = "postgres"
    config.activity_collector.storage.postgres.dsn = "postgresql://u:first@db:5432/act"
    config_path = tmp_path / "instance" / "instance_config.yaml"
    _write_config_with_dsn(config, config_path)

    manifest_paths = write_runtime_manifests(
        config, config.instance_root_path / "runtime" / "service-manifests"
    )
    collector_manifest_path = next(
        p for p in manifest_paths if json.loads(p.read_text())["service"] == "activity_collector"
    )
    assert json.loads(collector_manifest_path.read_text())["activity_events_days"] == 45

    events: list[str] = []
    manifest_days_seen_at_collector_start: list[int] = []
    dsn_seen_at_collector_start: list[str | None] = []

    def fake_popen(command, *, cwd=None, env=None, pass_fds=()):
        del cwd, pass_fds
        name = command[0]
        events.append(f"start:{name}")
        if name == "activity":
            payload = json.loads(collector_manifest_path.read_text(encoding="utf-8"))
            manifest_days_seen_at_collector_start.append(payload["activity_events_days"])
            dsn_seen_at_collector_start.append(
                (env or {}).get(ACTIVITY_COLLECTOR_POSTGRES_DSN_ENV)
            )
        return _SupervisedProcess(name, events)

    restart_delivered = False

    def fake_pop_restart(_path):
        nonlocal restart_delivered
        if not restart_delivered:
            restart_delivered = True
            # First restart: update retention (45 -> 365) and config-sourced Postgres DSN.
            updated = GatewayInstanceConfig.load(config_path)
            updated.retention.activity_events_days = 365
            updated.activity_collector.storage.postgres.dsn = "postgresql://u:second@db:5432/act"
            _write_config_with_dsn(updated, config_path)
            return {"scope": "all", "reason": "settings changed", "request_path": "req1.json"}
        return None

    monkeypatch.setattr("docker.launch_headless.subprocess.Popen", fake_popen)
    monkeypatch.setattr("docker.launch_headless.time.sleep", lambda _seconds: None)
    monkeypatch.setattr("docker.launch_headless.pop_runtime_restart_request", fake_pop_restart)

    collector_env: dict[str, str] = {
        "UA_RUNTIME_MANIFEST": str(collector_manifest_path),
        ACTIVITY_COLLECTOR_POSTGRES_DSN_ENV: "postgresql://u:first@db:5432/act",
    }
    refresher = build_activity_collector_restart_refresher(
        config_path=config_path,
        manifest_path=collector_manifest_path,
        source_env={},
        collector_dsn_from_operator_env=False,
    )
    run_supervised(
        manager_command=["manager"],
        gateway_command=["gateway"],
        activity_collector_command=["activity"],
        manager_env={},
        gateway_env={},
        activity_collector_env=collector_env,
        refresh_activity_collector=refresher,
    )

    assert manifest_days_seen_at_collector_start == [45, 365]
    assert dsn_seen_at_collector_start == [
        "postgresql://u:first@db:5432/act",
        "postgresql://u:second@db:5432/act",
    ]
    assert json.loads(collector_manifest_path.read_text())["activity_events_days"] == 365

    # Switching collector back to SQLite clears the injected config-sourced DSN on next refresh.
    sqlite_cfg = GatewayInstanceConfig.load(config_path)
    sqlite_cfg.activity_collector.storage.backend = "sqlite"
    sqlite_cfg.activity_collector.storage.postgres.dsn = ""
    _write_config_with_dsn(sqlite_cfg, config_path)
    refresher(collector_env)
    assert ACTIVITY_COLLECTOR_POSTGRES_DSN_ENV not in collector_env
    assert json.loads(collector_manifest_path.read_text())["storage"]["backend"] == "sqlite"

    # Operator-provided ACTIVITY_COLLECTOR_POSTGRES_DSN is preserved unchanged across refreshes.
    op_refresher = build_activity_collector_restart_refresher(
        config_path=config_path,
        manifest_path=collector_manifest_path,
        source_env={},
        collector_dsn_from_operator_env=True,
    )
    op_env = {
        "UA_RUNTIME_MANIFEST": str(collector_manifest_path),
        ACTIVITY_COLLECTOR_POSTGRES_DSN_ENV: "postgresql://u:operator@db:5432/act",
    }
    op_refresher(op_env)
    assert op_env[ACTIVITY_COLLECTOR_POSTGRES_DSN_ENV] == "postgresql://u:operator@db:5432/act"


def test_missing_telemetry_binary_refuses_launch_before_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C71 / C77(1): Missing ua-telemetry refuses cleanly with exit 2 before config upgrade, DB, or manifest setup."""
    import docker.launch_headless as lh

    config = _make_config(tmp_path)
    config_path = tmp_path / "instance" / "instance_config.yaml"
    config.save(config_path)

    setup_called: list[str] = []
    monkeypatch.setattr(
        lh,
        "ensure_instance_config_ready_for_headless_launch",
        lambda *_a, **_kw: setup_called.append("config_upgrade"),
    )
    monkeypatch.setattr(lh, "validate_runtime_layout", lambda _cfg: setup_called.append("layout"))
    monkeypatch.setattr(
        lh, "prepare_instance_databases", lambda *_a, **_kw: setup_called.append("db")
    )
    monkeypatch.setattr(
        lh, "write_runtime_manifests", lambda *_a, **_kw: setup_called.append("manifests")
    )
    monkeypatch.setenv("UA_TELEMETRY_BIN", str(tmp_path / "does-not-exist" / "ua-telemetry"))
    monkeypatch.setattr(sys, "argv", ["launch_headless.py", "--config", str(config_path)])

    with caplog.at_level(logging.ERROR, logger="docker.launch_headless"):
        code = lh.main()

    assert code == 2
    assert setup_called == []
    assert "event=telemetry_binary_missing" in caplog.text
    assert "Headless launch refused." in caplog.text


def test_upgrade_adds_missing_agent_query_token_once_and_warns_for_environment_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C72 / C74: Upgraded team.env gains ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN once; read-only and environment modes warn cleanly."""
    from runtime_settings.instance_secrets import (
        generate_credentials_command,
        internal_credential_request,
    )
    from instance_upgrades import telemetry_credentials as tc
    from instance_upgrades.telemetry_credentials import ensure_agent_query_token_for_launch
    from internal_credentials import parse_env_file
    from ua_kernel.secrets_source import SECRETS_SOURCE_ENVIRONMENT

    config = _make_config(tmp_path)
    env_path = tmp_path / "instance" / "team.env"
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("ACTIVITY_COLLECTOR_USER_TOKEN=acu_existing\n", encoding="utf-8")
    inherited: dict[str, str] = {"ACTIVITY_COLLECTOR_USER_TOKEN": "acu_existing"}

    with caplog.at_level(logging.INFO, logger="instance_upgrades.telemetry_credentials"):
        added_first = ensure_agent_query_token_for_launch(config, env_path, inherited)
    assert added_first is True
    token_first = inherited["ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN"]
    assert token_first.startswith("acq_")
    assert parse_env_file(env_path)["ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN"] == token_first
    assert "event=upgrade_added_internal_credential" in caplog.text
    assert "ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN" in caplog.text
    assert token_first not in caplog.text

    # Second run is a no-op and keeps the exact same token.
    added_second = ensure_agent_query_token_for_launch(config, env_path, inherited)
    assert added_second is False
    assert parse_env_file(env_path)["ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN"] == token_first

    # C74: Read-only / unwritable team.env never raises; returns False, leaves env unchanged,
    # and logs event=telemetry_agent_query_token_missing with the working generate_credentials_command.
    ro_env_path = tmp_path / "instance" / "readonly.env"
    ro_env_path.write_text("ACTIVITY_COLLECTOR_USER_TOKEN=acu_ro\n", encoding="utf-8")
    expected_cmd = generate_credentials_command(internal_credential_request(config, env={}))

    def _raise_perm(*_a, **_kw):
        raise PermissionError(13, "Permission denied", str(ro_env_path))

    monkeypatch.setattr(tc, "merge_env_file", _raise_perm)
    caplog.clear()
    ro_inherited: dict[str, str] = {"ACTIVITY_COLLECTOR_USER_TOKEN": "acu_ro"}
    with caplog.at_level(logging.WARNING, logger="instance_upgrades.telemetry_credentials"):
        added_ro = ensure_agent_query_token_for_launch(config, ro_env_path, ro_inherited)
    assert added_ro is False
    assert "ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN" not in ro_inherited
    assert "event=telemetry_agent_query_token_missing" in caplog.text
    assert expected_cmd in caplog.text
    assert str(ro_env_path) in caplog.text

    # Environment-mode installs do not write a file and log one clear warning with the exact command.
    caplog.clear()
    config.launch.secrets_source = SECRETS_SOURCE_ENVIRONMENT
    env_only: dict[str, str] = {}
    with caplog.at_level(logging.WARNING, logger="instance_upgrades.telemetry_credentials"):
        added_env_mode = ensure_agent_query_token_for_launch(config, None, env_only)
    assert added_env_mode is False
    assert "ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN" not in env_only
    assert "event=telemetry_agent_query_token_missing" in caplog.text
    assert expected_cmd in caplog.text


@pytest.mark.parametrize("failing_step", ["register", "wait_ready"])
def test_ensure_openshell_gateway_terminates_process_when_startup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing_step: str
) -> None:
    """ensure_openshell_gateway must terminate its spawned process if registration or readiness fails."""
    import docker.launch_headless as lh

    config = _make_config(tmp_path)
    config.security_layer.mode = "openshell"
    config.security_layer.openshell.manage_gateway = True

    class _FakeProc:
        pid = 24680

        def poll(self) -> int | None:
            return None

    proc = _FakeProc()
    terminated: list[tuple[object, str]] = []
    monkeypatch.setattr(lh, "build_openshell_gateway_command", lambda _cfg, *, env: ["openshell-gateway"])
    monkeypatch.setattr(lh, "build_openshell_gateway_env", lambda _cfg, *, env: dict(env))
    monkeypatch.setattr(lh.subprocess, "Popen", lambda *_a, **_kw: proc)
    monkeypatch.setattr(lh, "terminate_process", lambda process, name, **_kw: terminated.append((process, name)))
    if failing_step == "register":
        monkeypatch.setattr(
            lh,
            "register_openshell_gateway",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("register failed")),
        )
    else:
        monkeypatch.setattr(lh, "register_openshell_gateway", lambda *_a, **_kw: None)
        monkeypatch.setattr(
            lh,
            "wait_for_openshell_gateway_ready",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("not ready")),
        )

    with pytest.raises(RuntimeError, match="register failed|not ready"):
        lh.ensure_openshell_gateway(config, env={})

    assert terminated == [(proc, "OpenShell gateway")]


def test_terminate_process_logs_error_without_raising_if_sigkill_wait_times_out(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """terminate_process must not raise TimeoutExpired after SIGKILL so remaining shutdown steps run."""
    import subprocess
    import docker.launch_headless as lh

    events: list[str] = []

    class _UnkillableProc:
        pid = 99999

        def poll(self) -> int | None:
            return None

        def terminate(self) -> None:
            events.append("terminate")

        def kill(self) -> None:
            events.append("kill")

        def wait(self, timeout: float | None = None) -> int:
            events.append(f"wait:{timeout}")
            raise subprocess.TimeoutExpired(cmd="stuck", timeout=timeout or 0)

    with caplog.at_level(logging.ERROR, logger="docker.launch_headless"):
        lh.terminate_process(_UnkillableProc(), "stuck-service", timeout_seconds=0.0)  # type: ignore[arg-type]

    assert events == ["terminate", "kill", "wait:5.0"]
    assert "event=process_kill_wait_timeout" in caplog.text
    assert "pid=99999" in caplog.text



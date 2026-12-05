from __future__ import annotations

from live_nats_client import nats_transport_config_from_env
from live_reliability_scenarios import ManagedAgentProcess
from live_storage_utils import LIVE_STORAGE_ENV_VARS, resolve_live_storage_settings


def test_live_nats_transport_config_uses_standard_auth_environment(monkeypatch) -> None:
    import pytest

    monkeypatch.delenv("NATS_SERVERS", raising=False)
    monkeypatch.delenv("NATS_USER", raising=False)
    monkeypatch.delenv("NATS_USER_FILE", raising=False)
    monkeypatch.delenv("NATS_PASSWORD", raising=False)
    monkeypatch.delenv("NATS_PASSWORD_FILE", raising=False)
    monkeypatch.delenv("NATS_CREDENTIALS_FILE", raising=False)
    monkeypatch.delenv("NATS_CREDENTIALS_FILE_FILE", raising=False)
    monkeypatch.setenv("NATS_URL", "nats://nats.example.test:4222")

    config = nats_transport_config_from_env()

    assert config.servers == ["nats://nats.example.test:4222"]

    monkeypatch.setenv("NATS_CREDENTIALS_FILE", "/run/secrets/live-nats.creds")
    with pytest.raises(ValueError, match="Removed shared NATS login variable"):
        nats_transport_config_from_env()

    monkeypatch.delenv("NATS_CREDENTIALS_FILE", raising=False)
    monkeypatch.setenv("NATS_USER", "live-user")
    monkeypatch.setenv("NATS_PASSWORD", "live-password")
    with pytest.raises(ValueError, match="Removed shared NATS login variable"):
        nats_transport_config_from_env()


def test_managed_agent_process_build_command_and_env_use_postgres(tmp_path, monkeypatch) -> None:
    # A live suite's LIVE_TEST_POSTGRES_DSN would replace the database name derived below.
    for name in LIVE_STORAGE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("POSTGRES_DSN", "postgresql://team:secret@db/team_agents")
    settings = resolve_live_storage_settings(
        sqlite_fallback_path=tmp_path / "ignored.sqlite",
        workspace_dir=tmp_path,
    )
    managed = ManagedAgentProcess(
        agent_type="TeamArchitect",
        team_id="team_live",
        agent_id="manager_1",
        result_dir=tmp_path,
        env_path="debug.env",
        storage_settings=settings,
        is_lead=True,
    )

    command = managed.build_command()
    env = managed.build_env()

    assert "--task-history-db-path" not in command
    assert env["STORAGE_BACKEND"] == "postgres"
    assert env["POSTGRES_DSN"] == "postgresql://team:secret@db/team_agents_live_tests"
    assert "TASK_HISTORY_DB_PATH" not in env

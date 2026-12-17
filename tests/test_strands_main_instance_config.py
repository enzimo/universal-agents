from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from runtime_settings.instance_config import (
    GatewayInstanceConfig,
)
from strands_main import (
    _build_runtime_config_from_instance_config,
)
from config_loader import resolve_agent_type_settings


def _make_config(tmp_path: Path) -> GatewayInstanceConfig:
    return GatewayInstanceConfig.create(
        instance_name="manualtest",
        instance_root=str(tmp_path / "instance"),
        team_id="team_manual",
        timezone="America/Los_Angeles",
        manager_storage_sqlite_path="runtime/task_history.db",
    )


def _clear_runtime_config_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_name in (
        "TASK_HISTORY_DB_PATH",
        "STORAGE_BACKEND",
        "SQLITE_DB_PATH",
        "POSTGRES_DSN",
        "POSTGRES_DSN_FILE",
        "LLM_STREAM",
        "LLM_REQUEST_TIMEOUT_SECONDS",
        "ACTIVITY_COLLECTOR_INGEST_TOKEN_ENV_VAR",
        "AGENT_DEBUG_TERMINAL_REASONING_ENABLED",
        "SECURE_TOOL_BROKER_PUBLIC_PORT",
    ):
        monkeypatch.delenv(env_name, raising=False)


def test_instance_web_service_urls_reject_embedded_credentials(tmp_path: Path) -> None:
    config = _make_config(tmp_path)

    with pytest.raises(ValueError, match="must not contain embedded credentials"):
        config.web_services.crawl4ai.__class__(
            base_url="https://user:password@crawl4ai.example.test"
        )


def test_instance_authorization_settings_reach_agent_runtime(
    tmp_path: Path,
) -> None:
    config = _make_config(tmp_path)
    config.authorization.enabled = False
    config.authorization.cedar_binary_path = "/opt/ua/ua-cedar-authorizer"
    config.authorization.starter_profile = "careful"
    runtime_config = _build_runtime_config_from_instance_config(config)

    resolved = resolve_agent_type_settings(runtime_config, "TeamArchitect")

    assert resolved["authorization_config"] == {
        "enabled": False,
        "cedar_binary_path": "/opt/ua/ua-cedar-authorizer",
        "starter_profile": "careful",
        "presentation": {"mode": "friendly"},
    }

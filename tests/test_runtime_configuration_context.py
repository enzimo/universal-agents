import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config_loader import get_config, set_config
from custom_agents.runtime_configuration_context import build_runtime_configuration_context


@pytest.fixture(autouse=True)
def restore_global_config():
    previous = get_config()
    yield
    set_config(previous)


def _fake_agent(**overrides):
    values = {
        "id": "agent_id_test",
        "name": "TeamArchitect",
        "named_agent_type": "TeamArchitect",
        "team_id": "test_team",
        "is_team_lead": True,
        "instance_root": None,
        "workspace_dir": None,
        "skills_dir": None,
        "additional_skill_directories": [],
        "skill_exclusions": [],
        "llm_override_path": None,
        "team_templates_path": None,
        "team_composition_path": None,
        "instance_config_path": None,
        "model_provider": "openai",
        "model_id": "gpt-test",
        "supports_image_input": None,
        "supports_audio_input": None,
        "supports_file_input": None,
        "storage_backend": "sqlite",
        "storage_sqlite_path": None,
        "storage_postgres_dsn": None,
        "activity_collector_base_url": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_agent_type_models_reports_unreadable_saved_config_instead_of_cached_values(tmp_path: Path) -> None:
    agent = _fake_agent(instance_config_path=str(tmp_path / "missing.yaml"))
    context = build_runtime_configuration_context(
        agent, include_config_file_snapshot=False,
        agent_types=["WebResearchAgent"], known_agent_types={"WebResearchAgent"},
    )
    assert "settings_error" in context["agent_type_models"]["WebResearchAgent"]
    assert "model_id" not in context["agent_type_models"]["WebResearchAgent"]


def test_runtime_configuration_context_redacts_secrets_and_paths(tmp_path: Path) -> None:
    set_config(
        {
            "agent": {"instance_root": str(tmp_path)},
            "storage": {
                "backend": "postgres",
                "postgres": {"dsn": "postgres://user:dbpassword@localhost/app"},
            },
            "security_layer": {
                "mode": "broker",
                "broker_internal_base_url": "http://localhost:8766",
                "broker_public_port": 8766,
                "broker_credentials_dir": "/private/credential-vault",
                "credential_catalog": {
                    "enabled": True,
                    "default_write_source": "sealbox",
                    "path": "/private/credential-vault/catalog.yaml",
                },
                "credential_state_backend": {
                    "mode": "credential_source",
                    "source": "sealbox",
                    "namespace": "private-namespace",
                },
                "sealbox": {
                    "enabled": True,
                    "manage_service": True,
                    "auto_initialize": True,
                    "private_key_file": "/private/credential-vault/sealbox/private.pem",
                },
            },
        }
    )
    agent = _fake_agent(
        instance_root=str(tmp_path),
        workspace_dir=str(tmp_path / "workspaces"),
        storage_backend="postgres",
        storage_postgres_dsn="postgres://user:livepassword@localhost/app",
    )

    payload = build_runtime_configuration_context(agent, include_config_file_snapshot=False)
    rendered = json.dumps(payload, sort_keys=True)

    assert "dbpassword" not in rendered
    assert "livepassword" not in rendered
    assert "/private/credential-vault" not in rendered
    assert payload["live_agent"]["storage_postgres_dsn_configured"] is True
    assert payload["runtime_config_cache"]["storage"]["postgres_dsn_configured"] is True
    assert payload["runtime_config_cache"]["security_layer"]["broker_credentials_dir_configured"] is True
    assert payload["runtime_config_cache"]["security_layer"]["credential_catalog_enabled"] is True
    assert payload["runtime_config_cache"]["security_layer"]["credential_catalog_default_write_source"] == "sealbox"
    assert payload["runtime_config_cache"]["security_layer"]["credential_state_backend_mode"] == "credential_source"
    assert payload["runtime_config_cache"]["security_layer"]["credential_state_backend_source"] == "sealbox"
    assert payload["runtime_config_cache"]["security_layer"]["sealbox_enabled"] is True
    assert payload["runtime_config_cache"]["security_layer"]["sealbox_manage_service"] is True
    assert payload["runtime_config_cache"]["security_layer"]["sealbox_auto_initialize"] is True
    assert "private-namespace" not in rendered
    assert "private.pem" not in rendered

"""Tests for ``agent.repeated_call_guard`` settings, schema, and repeated-call guard runtime."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from assistant_gateway.onboarding_engine import AGENT_RUNTIME_TEMPLATE_KEYS
from config_loader import (
    build_runtime_config_from_instance_config,
    resolve_agent_type_settings,
)
from custom_agents.runtime_setting_registry import RUNTIME_SETTING_REGISTRY
from custom_agents.runtime_settings_summary import SETTING_WORDS
from runtime_settings.agents import (
    AgentRuntimeDefaultsSettings,
    AgentRuntimeOverrideSettings,
)
from runtime_settings.instance_config import GatewayInstanceConfig
from runtime_settings.repeated_call_guard_contract import (
    DEFAULT_REPEATED_CALL_GUARD,
    REPEATED_CALL_GUARD_ENFORCE,
    REPEATED_CALL_GUARD_MODES,
    REPEATED_CALL_GUARD_OBSERVE,
    REPEATED_CALL_GUARD_OFF,
)
from team_transfer.sections import upgrade_records
from team_transfer.settings import SettingsSection
from ua_kernel.transfer.format import SectionDocumentV1


def test_repeated_call_guard_default_and_allowed_modes() -> None:
    assert DEFAULT_REPEATED_CALL_GUARD == REPEATED_CALL_GUARD_OBSERVE
    assert REPEATED_CALL_GUARD_MODES == (
        REPEATED_CALL_GUARD_OFF,
        REPEATED_CALL_GUARD_OBSERVE,
        REPEATED_CALL_GUARD_ENFORCE,
    )

    defaults = AgentRuntimeDefaultsSettings()
    assert defaults.repeated_call_guard == REPEATED_CALL_GUARD_OBSERVE

    for mode in REPEATED_CALL_GUARD_MODES:
        assert AgentRuntimeDefaultsSettings(repeated_call_guard=mode).repeated_call_guard == mode
        assert AgentRuntimeOverrideSettings(repeated_call_guard=mode).repeated_call_guard == mode

    assert AgentRuntimeOverrideSettings().repeated_call_guard is None

    with pytest.raises(ValidationError, match="agent.repeated_call_guard"):
        AgentRuntimeDefaultsSettings(repeated_call_guard="strict")

    with pytest.raises(ValidationError, match="agent.repeated_call_guard"):
        AgentRuntimeOverrideSettings(repeated_call_guard="strict")


def test_repeated_call_guard_projection_override_and_upgrade_compatibility(tmp_path: Path) -> None:
    config = GatewayInstanceConfig.create(
        instance_name="guard-test",
        instance_root=str(tmp_path),
        team_id="team_guard",
        timezone="UTC",
    )
    assert config.agent.repeated_call_guard == REPEATED_CALL_GUARD_OBSERVE

    # Simulate an existing 0.10.x / earlier 0.11.x instance_config.yaml without the new field.
    raw = config.to_yaml_dict()
    raw["agent"].pop("repeated_call_guard", None)
    cfg_path = tmp_path / "instance_config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    loaded = GatewayInstanceConfig.load(cfg_path)
    assert loaded.agent.repeated_call_guard == REPEATED_CALL_GUARD_OBSERVE

    runtime_cfg = build_runtime_config_from_instance_config(loaded)
    projected_default = resolve_agent_type_settings(runtime_cfg, "Researcher")
    assert projected_default["repeated_call_guard"] == REPEATED_CALL_GUARD_OBSERVE

    override_raw = loaded.to_yaml_dict()
    override_raw["agent"]["repeated_call_guard"] = REPEATED_CALL_GUARD_ENFORCE
    override_raw.setdefault("agent_types", {})["Researcher"] = {
        "agent": {"repeated_call_guard": REPEATED_CALL_GUARD_OFF}
    }
    loaded_again = GatewayInstanceConfig.model_validate(override_raw)
    runtime_cfg_override = build_runtime_config_from_instance_config(loaded_again)
    assert (
        resolve_agent_type_settings(runtime_cfg_override, "TeamLead")["repeated_call_guard"]
        == REPEATED_CALL_GUARD_ENFORCE
    )
    assert (
        resolve_agent_type_settings(runtime_cfg_override, "Researcher")["repeated_call_guard"]
        == REPEATED_CALL_GUARD_OFF
    )


def test_repeated_call_guard_schema_transfer_onboarding_and_registry() -> None:
    assert "repeated_call_guard" in AGENT_RUNTIME_TEMPLATE_KEYS
    assert "agent.repeated_call_guard" in SETTING_WORDS

    defn = RUNTIME_SETTING_REGISTRY.get("agent.repeated_call_guard")
    assert defn is not None
    assert defn.value_type == "str"
    assert defn.choices == REPEATED_CALL_GUARD_MODES

    assert SettingsSection.schema_version >= 42
    doc_v41 = SectionDocumentV1(
        section=SettingsSection.name,
        schema_version=41,
        records=[{"path": ["agent", "max_tool_calls_per_task"], "value": 80}],
    )
    upgraded = upgrade_records(doc_v41, SettingsSection.schema_version)
    assert upgraded == [{"path": ["agent", "max_tool_calls_per_task"], "value": 80}]

    schema_path = Path("data/schemas/team-transfer/v1/GatewayInstanceConfig.schema.json")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    agent_props = schema["$defs"]["AgentRuntimeDefaultsSettings"]["properties"]
    override_props = schema["$defs"]["AgentRuntimeOverrideSettings"]["properties"]
    assert agent_props["repeated_call_guard"]["default"] == REPEATED_CALL_GUARD_OBSERVE
    assert "repeated_call_guard" in override_props

    example = yaml.safe_load(Path("config.example.yaml").read_text(encoding="utf-8"))
    assert example["agent"]["repeated_call_guard"] == REPEATED_CALL_GUARD_OBSERVE

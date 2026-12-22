"""Unit tests for Phase 4 Step 5 team steering configuration settings and SettingsSection v27."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import ValidationError

from runtime_settings.instance_config import GatewayInstanceConfig
from config_loader import resolve_agent_type_settings
from custom_agents.runtime_setting_registry import OPERATOR_ONLY_RUNTIME_SETTINGS
from default_values import (
    AGENT_DEFAULTS,
    MAX_STEERING_ACCOUNT_WAIT_SECONDS,
    MAX_STEERING_HOLD_MARGIN_SECONDS,
    MAX_STEERING_HOLD_SECONDS,
    MIN_STEERING_ACCOUNT_WAIT_SECONDS,
    MIN_STEERING_HOLD_MARGIN_SECONDS,
    MIN_STEERING_HOLD_SECONDS,
)
from runtime_settings.agents import AgentRuntimeDefaultsSettings, AgentRuntimeOverrideSettings
from ua_kernel.transfer.format import SectionDocumentV1
from team_transfer.settings import SettingsSection
from team_transfer.sections import upgrade_records


def test_team_steering_settings_defaults_and_projection(tmp_path: Path) -> None:
    cfg = GatewayInstanceConfig.create(
        instance_name="steering-defaults",
        instance_root=str(tmp_path / "inst"),
        team_id="team-steer",
        timezone="UTC",
    )
    assert cfg.agent.steering_account_wait_seconds == AGENT_DEFAULTS.steering_account_wait_seconds.value == 15
    assert cfg.agent.steering_hold_seconds == AGENT_DEFAULTS.steering_hold_seconds.value == 300
    assert cfg.agent.steering_hold_margin_seconds == AGENT_DEFAULTS.steering_hold_margin_seconds.value == 30

    resolved = resolve_agent_type_settings(
        cast(Any, SimpleNamespace(to_dict=lambda: cfg.model_dump(mode="python"))),
        "TeamArchitect",
    )
    assert resolved["steering_account_wait_seconds"] == 15
    assert resolved["steering_hold_seconds"] == 300
    assert resolved["steering_hold_margin_seconds"] == 30

    custom_raw = cfg.model_dump(mode="python")
    custom_raw["agent"]["steering_account_wait_seconds"] = 7
    custom_raw["agent"]["steering_hold_seconds"] = 120
    custom_raw["agent"]["steering_hold_margin_seconds"] = 15
    custom_resolved = resolve_agent_type_settings(
        cast(Any, SimpleNamespace(to_dict=lambda: custom_raw)),
        "TeamArchitect",
    )
    assert custom_resolved["steering_account_wait_seconds"] == 7
    assert custom_resolved["steering_hold_seconds"] == 120
    assert custom_resolved["steering_hold_margin_seconds"] == 15


@pytest.mark.parametrize(
    ("overrides", "expected_field", "expected_value"),
    [
        (
            {"steering_account_wait_seconds": MIN_STEERING_ACCOUNT_WAIT_SECONDS},
            "steering_account_wait_seconds",
            MIN_STEERING_ACCOUNT_WAIT_SECONDS,
        ),
        (
            {"steering_account_wait_seconds": MAX_STEERING_ACCOUNT_WAIT_SECONDS},
            "steering_account_wait_seconds",
            MAX_STEERING_ACCOUNT_WAIT_SECONDS,
        ),
        (
            {"steering_account_wait_seconds": 1, "steering_hold_seconds": MIN_STEERING_HOLD_SECONDS},
            "steering_hold_seconds",
            MIN_STEERING_HOLD_SECONDS,
        ),
        (
            {"steering_hold_seconds": MAX_STEERING_HOLD_SECONDS},
            "steering_hold_seconds",
            MAX_STEERING_HOLD_SECONDS,
        ),
        (
            {"steering_hold_margin_seconds": MIN_STEERING_HOLD_MARGIN_SECONDS},
            "steering_hold_margin_seconds",
            MIN_STEERING_HOLD_MARGIN_SECONDS,
        ),
        (
            {"steering_hold_margin_seconds": MAX_STEERING_HOLD_MARGIN_SECONDS},
            "steering_hold_margin_seconds",
            MAX_STEERING_HOLD_MARGIN_SECONDS,
        ),
    ],
)
def test_team_steering_settings_accept_inclusive_bounds(
    overrides: dict[str, int],
    expected_field: str,
    expected_value: int,
) -> None:
    cfg = AgentRuntimeDefaultsSettings(**overrides)
    assert getattr(cfg, expected_field) == expected_value


def test_team_steering_settings_reject_account_wait_gte_hold_seconds() -> None:
    """C12: steering_account_wait_seconds must be strictly less than steering_hold_seconds."""

    with pytest.raises(
        ValidationError,
        match=r"steering_account_wait_seconds.*steering_hold_seconds",
    ):
        AgentRuntimeDefaultsSettings(steering_account_wait_seconds=15, steering_hold_seconds=15)

    with pytest.raises(
        ValidationError,
        match=r"steering_account_wait_seconds.*steering_hold_seconds",
    ):
        AgentRuntimeDefaultsSettings(steering_account_wait_seconds=15, steering_hold_seconds=10)

    smallest = AgentRuntimeDefaultsSettings(steering_account_wait_seconds=1, steering_hold_seconds=2)
    assert smallest.steering_account_wait_seconds == 1
    assert smallest.steering_hold_seconds == 2


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("steering_account_wait_seconds", 0),
        ("steering_account_wait_seconds", -1),
        ("steering_account_wait_seconds", MAX_STEERING_ACCOUNT_WAIT_SECONDS + 1),
        ("steering_account_wait_seconds", True),
        ("steering_account_wait_seconds", 1.5),
        ("steering_account_wait_seconds", "15.5"),
        ("steering_account_wait_seconds", "abc"),
        ("steering_hold_seconds", 0),
        ("steering_hold_seconds", 1),
        ("steering_hold_seconds", MAX_STEERING_HOLD_SECONDS + 1),
        ("steering_hold_seconds", False),
        ("steering_hold_margin_seconds", 0),
        ("steering_hold_margin_seconds", MAX_STEERING_HOLD_MARGIN_SECONDS + 1),
        ("steering_hold_margin_seconds", 30.5),
    ],
)
def test_team_steering_settings_reject_invalid_values(field_name: str, bad_value: Any) -> None:
    with pytest.raises(ValidationError):
        AgentRuntimeDefaultsSettings(**{field_name: bad_value})


@pytest.mark.parametrize(
    "field_name",
    [
        "steering_account_wait_seconds",
        "steering_hold_seconds",
        "steering_hold_margin_seconds",
    ],
)
def test_team_steering_settings_refused_in_per_type_overrides_and_operator_only(
    tmp_path: Path,
    field_name: str,
) -> None:
    assert f"agent.{field_name}" in OPERATOR_ONLY_RUNTIME_SETTINGS

    with pytest.raises(ValidationError, match=field_name):
        AgentRuntimeOverrideSettings.model_validate({field_name: 10})

    cfg = GatewayInstanceConfig.create(
        instance_name="steering-override",
        instance_root=str(tmp_path / "inst"),
        team_id="team-steer",
        timezone="UTC",
    )
    raw = cfg.model_dump(mode="python")
    raw["agent_types"] = {"ResearchWorker": {"agent": {field_name: 10}}}
    with pytest.raises(ValueError, match=field_name):
        resolve_agent_type_settings(
            cast(Any, SimpleNamespace(to_dict=lambda: raw)),
            "TeamArchitect",
        )


def test_settings_section_v27_upgrades_v26_and_schema_exports_steering_fields() -> None:
    assert SettingsSection.schema_version >= 30
    doc_v30 = SectionDocumentV1(
        section="settings",
        schema_version=30,
        records=[
            {"path": ["agent", "allowed_topologies"], "value": ["hub_and_spoke"]},
            {"path": ["agent", "steering_hold_seconds"], "value": 180},
        ],
    )
    upgraded = upgrade_records(doc_v30, SettingsSection.schema_version)
    assert upgraded == [
        {"path": ["agent", "allowed_topologies"], "value": ["hub_and_spoke"]},
        {"path": ["agent", "steering_hold_seconds"], "value": 180},
    ]

    schema_path = Path("data/schemas/team-transfer/v1/GatewayInstanceConfig.schema.json")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    agent_props = schema["$defs"]["AgentRuntimeDefaultsSettings"]["properties"]
    assert agent_props["steering_account_wait_seconds"]["default"] == 15
    assert agent_props["steering_hold_seconds"]["default"] == 300
    assert agent_props["steering_hold_margin_seconds"]["default"] == 30

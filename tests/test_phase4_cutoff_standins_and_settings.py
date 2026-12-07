"""Unit tests for Phase 4 Step 6 waiting-rule team settings, SettingsSection v28, and requester stand-ins (A1)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import ValidationError

from assistant_gateway.config import GatewayInstanceConfig
from config_loader import resolve_agent_type_settings
from custom_agents.runtime_setting_registry import OPERATOR_ONLY_RUNTIME_SETTINGS
from default_values import (
    AGENT_DEFAULTS,
    MAX_CHECKPOINT_INTERVAL_SECONDS,
    MAX_UNREACHABLE_OVERDUE_SECONDS,
    MIN_CHECKPOINT_INTERVAL_SECONDS,
    MIN_UNREACHABLE_OVERDUE_SECONDS,
    VALID_CUTOFF_DEADLINE_ACTIONS,
)
from runtime_settings.agents import (
    AgentRuntimeDefaultsSettings,
    AgentRuntimeOverrideSettings,
)
from team_transfer.format import SectionDocumentV1
from team_transfer.sections import upgrade_records
from team_transfer.settings import SettingsSection


def test_cutoff_waiting_rule_defaults_and_projection(tmp_path: Path) -> None:
    """Decision 45 & 63 defaults validate cleanly and project to runtime settings."""

    assert AGENT_DEFAULTS.unreachable_overdue_seconds.value == 86_400
    assert AGENT_DEFAULTS.checkpoint_interval_seconds.value == 300
    assert AGENT_DEFAULTS.cutoff_deadline_action.value == "partial_result"
    assert MAX_UNREACHABLE_OVERDUE_SECONDS == 604_800
    assert MAX_CHECKPOINT_INTERVAL_SECONDS == 300
    assert VALID_CUTOFF_DEADLINE_ACTIONS == ("partial_result", "continue", "stop")

    defaults = AgentRuntimeDefaultsSettings()
    assert defaults.unreachable_overdue_seconds == 86_400
    assert defaults.checkpoint_interval_seconds == 300
    assert defaults.cutoff_deadline_action == "partial_result"

    cfg = GatewayInstanceConfig.create(
        instance_name="cutoff-defaults",
        instance_root=str(tmp_path / "inst"),
        team_id="team-cut",
        timezone="UTC",
    )
    resolved = resolve_agent_type_settings(
        cast(Any, SimpleNamespace(to_dict=lambda: cfg.model_dump(mode="python"))),
        "TeamArchitect",
    )
    assert resolved["unreachable_overdue_seconds"] == 86_400
    assert resolved["checkpoint_interval_seconds"] == 300
    assert resolved["cutoff_deadline_action"] == "partial_result"

    custom_raw = cfg.model_dump(mode="python")
    custom_raw["agent"]["unreachable_overdue_seconds"] = 7_200
    custom_raw["agent"]["checkpoint_interval_seconds"] = 120
    custom_raw["agent"]["cutoff_deadline_action"] = "stop"
    custom_resolved = resolve_agent_type_settings(
        cast(Any, SimpleNamespace(to_dict=lambda: custom_raw)),
        "TeamArchitect",
    )
    assert custom_resolved["unreachable_overdue_seconds"] == 7_200
    assert custom_resolved["checkpoint_interval_seconds"] == 120
    assert custom_resolved["cutoff_deadline_action"] == "stop"


@pytest.mark.parametrize(
    ("overrides", "expected_field", "expected_value"),
    [
        (
            {"unreachable_overdue_seconds": MIN_UNREACHABLE_OVERDUE_SECONDS},
            "unreachable_overdue_seconds",
            MIN_UNREACHABLE_OVERDUE_SECONDS,
        ),
        (
            {"unreachable_overdue_seconds": MAX_UNREACHABLE_OVERDUE_SECONDS},
            "unreachable_overdue_seconds",
            MAX_UNREACHABLE_OVERDUE_SECONDS,
        ),
        (
            {"checkpoint_interval_seconds": MIN_CHECKPOINT_INTERVAL_SECONDS},
            "checkpoint_interval_seconds",
            MIN_CHECKPOINT_INTERVAL_SECONDS,
        ),
        (
            {"checkpoint_interval_seconds": MAX_CHECKPOINT_INTERVAL_SECONDS},
            "checkpoint_interval_seconds",
            MAX_CHECKPOINT_INTERVAL_SECONDS,
        ),
        (
            {"cutoff_deadline_action": "partial_result"},
            "cutoff_deadline_action",
            "partial_result",
        ),
        (
            {"cutoff_deadline_action": "continue"},
            "cutoff_deadline_action",
            "continue",
        ),
        (
            {"cutoff_deadline_action": "stop"},
            "cutoff_deadline_action",
            "stop",
        ),
    ],
)
def test_cutoff_waiting_rule_settings_accept_inclusive_bounds(
    overrides: dict[str, Any],
    expected_field: str,
    expected_value: Any,
) -> None:
    cfg = AgentRuntimeDefaultsSettings(**overrides)
    assert getattr(cfg, expected_field) == expected_value


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("unreachable_overdue_seconds", 0),
        ("unreachable_overdue_seconds", -10),
        ("unreachable_overdue_seconds", MIN_UNREACHABLE_OVERDUE_SECONDS - 1),
        ("unreachable_overdue_seconds", MAX_UNREACHABLE_OVERDUE_SECONDS + 1),
        ("unreachable_overdue_seconds", True),
        ("unreachable_overdue_seconds", 86400.5),
        ("unreachable_overdue_seconds", "24h"),
        ("checkpoint_interval_seconds", 0),
        ("checkpoint_interval_seconds", MIN_CHECKPOINT_INTERVAL_SECONDS - 1),
        ("checkpoint_interval_seconds", MAX_CHECKPOINT_INTERVAL_SECONDS + 1),
        ("checkpoint_interval_seconds", False),
        ("checkpoint_interval_seconds", 60.5),
        ("cutoff_deadline_action", ""),
        ("cutoff_deadline_action", "abandon"),
        ("cutoff_deadline_action", "PARTIAL_RESULT"),
        ("cutoff_deadline_action", 123),
        ("cutoff_deadline_action", None),
    ],
)
def test_cutoff_waiting_rule_settings_reject_invalid_values(
    field_name: str,
    bad_value: Any,
) -> None:
    with pytest.raises(ValidationError):
        AgentRuntimeDefaultsSettings(**{field_name: bad_value})


@pytest.mark.parametrize(
    ("field_name", "sample_value"),
    [
        ("unreachable_overdue_seconds", 3600),
        ("checkpoint_interval_seconds", 60),
        ("cutoff_deadline_action", "stop"),
    ],
)
def test_cutoff_waiting_rule_settings_refused_in_per_type_overrides_and_operator_only(
    tmp_path: Path,
    field_name: str,
    sample_value: Any,
) -> None:
    assert f"agent.{field_name}" in OPERATOR_ONLY_RUNTIME_SETTINGS

    with pytest.raises(ValidationError, match=field_name):
        AgentRuntimeOverrideSettings.model_validate({field_name: sample_value})

    cfg = GatewayInstanceConfig.create(
        instance_name="cutoff-override",
        instance_root=str(tmp_path / "inst"),
        team_id="team-cut",
        timezone="UTC",
    )
    raw = cfg.model_dump(mode="python")
    raw["agent_types"] = {"ResearchWorker": {"agent": {field_name: sample_value}}}
    with pytest.raises(ValueError, match=field_name):
        resolve_agent_type_settings(
            cast(Any, SimpleNamespace(to_dict=lambda: raw)),
            "TeamArchitect",
        )


def test_settings_section_v28_upgrades_v27_and_schema_exports_cutoff_fields() -> None:
    assert SettingsSection.schema_version == 28
    doc_v27 = SectionDocumentV1(
        section="settings",
        schema_version=27,
        records=[
            {"path": ["agent", "steering_hold_seconds"], "value": 300},
            {"path": ["agent", "unreachable_overdue_seconds"], "value": 43_200},
        ],
    )
    upgraded = upgrade_records(doc_v27, SettingsSection.schema_version)
    assert upgraded == [
        {"path": ["agent", "steering_hold_seconds"], "value": 300},
        {"path": ["agent", "unreachable_overdue_seconds"], "value": 43_200},
    ]

    schema_path = Path("data/schemas/team-transfer/v1/GatewayInstanceConfig.schema.json")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    agent_props = schema["$defs"]["AgentRuntimeDefaultsSettings"]["properties"]
    assert agent_props["unreachable_overdue_seconds"]["default"] == 86_400
    assert agent_props["checkpoint_interval_seconds"]["default"] == 300
    assert agent_props["cutoff_deadline_action"]["default"] == "partial_result"
    assert sorted(agent_props["cutoff_deadline_action"]["enum"]) == [
        "continue",
        "partial_result",
        "stop",
    ]

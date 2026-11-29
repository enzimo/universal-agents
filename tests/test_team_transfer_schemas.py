"""The team transfer file keeps tracked, valid JSON Schemas.

``scripts/export_team_transfer_schemas.py`` renders them. These tests fail when
a transfer model changes without re-exporting, so every change to the format
between versions is deliberate (``team_transfer`` module docstring).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from assistant_gateway.config import GatewayInstanceConfig
from scripts.export_team_transfer_schemas import (
    DEFAULT_OUTPUT_DIR,
    SETTINGS_CONTRACTS_PATH,
    freeze_settings_baseline,
    record_settings_additions,
    render_all_files,
    section_contract_digests,
    stale_files,
    transfer_models,
)
from team_transfer.settings import SettingV1, SettingsSection
from team_transfer.settings_contract import (
    check_settings_contract_compatibility,
    extract_settings_contract,
    setting_record_schema_digest,
    unrecorded_optional_settings,
)


def test_tracked_team_transfer_schemas_match_the_models() -> None:
    assert stale_files(DEFAULT_OUTPUT_DIR) == []


def test_payload_contract_changes_require_a_new_section_version() -> None:
    # The schema exporter deliberately does not regenerate this ledger.
    # Keep earlier fingerprints: bump the section version and add its converter
    # rather than replacing an existing version's contract.
    frozen = json.loads(
        (DEFAULT_OUTPUT_DIR.parent / "section-contracts.json").read_text(encoding="utf-8")
    )
    digests = section_contract_digests()
    assert not any(key.startswith("settings/") for key in digests)
    for version, digest in digests.items():
        message = (
            f"{version} changed: bump the section version, add a converter, and append the new fingerprint"
        )
        assert frozen.get(version) == digest, message


def test_settings_contract_is_additive_safe_against_frozen_baseline() -> None:
    # settings uses an append-only path ledger in settings-contracts.json so
    # adding optional settings with defaults never forces a global version bump
    # or branch collision, while every carried setting (including additions) is
    # protected against future breaking renames, removals, or type changes.
    frozen = json.loads(SETTINGS_CONTRACTS_PATH.read_text(encoding="utf-8"))
    key = f"{SettingsSection.name}/{SettingsSection.schema_version}"
    assert key in frozen, (
        f"{key} is missing from {SETTINGS_CONTRACTS_PATH}; run "
        "`.venv/bin/python scripts/export_team_transfer_schemas.py --freeze-settings-baseline` "
        "to append it while keeping older entries, and register the conversion step in team_transfer.settings."
    )
    entry = frozen[key]
    assert entry["record_schema_sha256"] == setting_record_schema_digest(
        SettingV1.model_json_schema()
    ), f"{key} SettingV1 record envelope changed: bump SettingsSection.schema_version and add a converter."
    current = extract_settings_contract(GatewayInstanceConfig.model_json_schema())
    problems = check_settings_contract_compatibility(entry["paths"], current)
    assert problems == [], (
        f"{key} breaking settings contract change(s): bump SettingsSection.schema_version, "
        "add a converter, and freeze a new baseline:\n" + "\n".join(problems)
    )
    unrecorded = unrecorded_optional_settings(entry["paths"], current)
    assert unrecorded == [], (
        f"{key} has newly added optional setting(s) not yet recorded in {SETTINGS_CONTRACTS_PATH}: "
        + ", ".join(unrecorded)
        + ". Run `.venv/bin/python scripts/export_team_transfer_schemas.py --record-settings-additions` "
        "to lock them against future breaking changes without bumping the settings version."
    )


def test_every_schema_is_valid_draft_2020_12_and_listed_in_the_manifest() -> None:
    rendered = render_all_files()
    manifest = json.loads(rendered["manifest.json"])

    assert manifest["contract"] == "universal-agents-team-transfer"
    assert [entry["model"] for entry in manifest["schemas"]] == [
        model.__name__ for model in transfer_models()
    ]
    for entry in manifest["schemas"]:
        Draft202012Validator.check_schema(json.loads(rendered[entry["filename"]]))


def _sample_schema() -> dict[str, Any]:
    return {
        "$defs": {
            "AgentSettings": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "max_steps": {
                        "type": "integer",
                        "default": 10,
                        "minimum": 1,
                        "maximum": 100,
                        "title": "Max Steps",
                        "description": "Original description",
                    },
                    "mode": {
                        "enum": ["fast", "thorough"],
                        "default": "fast",
                        "type": "string",
                    },
                    "label": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                    },
                },
            },
            "LLMOverrideSettings": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "model_id": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                    },
                },
            },
            "ItemSettings": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "llm": {
                        "anyOf": [
                            {"$ref": "#/$defs/LLMOverrideSettings"},
                            {"type": "null"},
                        ],
                        "default": None,
                    },
                },
                "required": ["name"],
            },
        },
        "type": "object",
        "properties": {
            "agent": {"$ref": "#/$defs/AgentSettings"},
            "items": {"type": "array", "items": {"$ref": "#/$defs/ItemSettings"}},
            "overrides": {"type": "object", "additionalProperties": {"$ref": "#/$defs/ItemSettings"}},
        },
    }


def test_settings_contract_allows_additive_optional_settings_including_nullable_nested_models() -> None:
    baseline = extract_settings_contract(_sample_schema())
    assert baseline["overrides.*.llm"] == {
        "kind": "object",
        "required": False,
        "nullable": True,
        "additionalProperties": False,
    }
    assert "overrides.*.llm.model_id" in baseline

    updated_schema = copy.deepcopy(_sample_schema())
    # Harmless metadata and default updates.
    updated_schema["$defs"]["AgentSettings"]["properties"]["max_steps"]["description"] = "Clearer copy"
    updated_schema["$defs"]["AgentSettings"]["properties"]["max_steps"]["default"] = 20
    # Additive optional leaf setting.
    updated_schema["$defs"]["AgentSettings"]["properties"]["retry_seconds"] = {
        "type": "number",
        "default": 10.0,
    }
    # Additive optional field inside array-of-objects, mapping values, and nullable nested model.
    updated_schema["$defs"]["ItemSettings"]["properties"]["enabled"] = {
        "type": "boolean",
        "default": True,
    }
    updated_schema["$defs"]["LLMOverrideSettings"]["properties"]["supports_images"] = {
        "type": "boolean",
        "default": False,
    }
    # Additive optional nested group with optional fields.
    updated_schema["$defs"]["NewGroup"] = {
        "type": "object",
        "properties": {"enabled": {"type": "boolean", "default": False}},
    }
    updated_schema["properties"]["new_group"] = {"$ref": "#/$defs/NewGroup"}

    current = extract_settings_contract(updated_schema)
    assert check_settings_contract_compatibility(baseline, current) == []
    assert "overrides.*.llm.supports_images" in unrecorded_optional_settings(baseline, current)


@pytest.mark.parametrize(
    ("mutate", "expected_fragment"),
    [
        (
            lambda s: s["$defs"]["AgentSettings"]["properties"].pop("max_steps"),
            "agent.max_steps: removed or renamed",
        ),
        (
            lambda s: s["$defs"]["AgentSettings"]["properties"].__setitem__(
                "max_steps", {"type": "string", "default": "10"}
            ),
            "agent.max_steps: contract changed",
        ),
        (
            lambda s: s["$defs"]["AgentSettings"]["properties"]["mode"].__setitem__("enum", ["fast"]),
            "agent.mode: contract changed",
        ),
        (
            lambda s: s["$defs"]["AgentSettings"]["properties"].__setitem__(
                "label", {"type": "string", "default": ""}
            ),
            "agent.label: contract changed",
        ),
        (
            lambda s: s["$defs"]["AgentSettings"]["properties"]["max_steps"].__setitem__("maximum", 50),
            "agent.max_steps: contract changed",
        ),
        (
            lambda s: s["$defs"]["AgentSettings"].__setitem__("required", ["max_steps"]),
            "agent.max_steps: contract changed",
        ),
        (
            lambda s: (
                s["$defs"]["AgentSettings"]["properties"].__setitem__("must_set", {"type": "string"}),
                s["$defs"]["AgentSettings"].__setitem__("required", ["must_set"]),
            ),
            "agent.must_set: newly added required setting without a default",
        ),
        (
            lambda s: s["$defs"]["ItemSettings"]["properties"].pop("name"),
            "items.[].name: removed or renamed",
        ),
        (
            lambda s: s["$defs"]["LLMOverrideSettings"]["properties"].pop("model_id"),
            "overrides.*.llm.model_id: removed or renamed",
        ),
        (
            lambda s: s["$defs"]["LLMOverrideSettings"]["properties"].__setitem__(
                "model_id", {"type": "integer", "default": 1}
            ),
            "overrides.*.llm.model_id: contract changed",
        ),
    ],
)
def test_settings_contract_rejects_breaking_changes(mutate, expected_fragment: str) -> None:
    baseline = extract_settings_contract(_sample_schema())
    mutated = copy.deepcopy(_sample_schema())
    mutate(mutated)
    problems = check_settings_contract_compatibility(baseline, extract_settings_contract(mutated))
    assert any(expected_fragment in problem for problem in problems), problems


def test_freeze_settings_baseline_appends_new_version_and_refuses_overwrite(tmp_path: Path) -> None:
    contracts = tmp_path / "settings-contracts.json"
    key = freeze_settings_baseline(contracts)
    assert key == f"settings/{SettingsSection.schema_version}"
    stored = json.loads(contracts.read_text(encoding="utf-8"))
    assert key in stored and "paths" in stored[key] and "record_schema_sha256" in stored[key]
    with pytest.raises(ValueError, match="already frozen"):
        freeze_settings_baseline(contracts)


def test_recorded_additions_are_protected_against_future_breaking_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contracts = tmp_path / "settings-contracts.json"
    key = freeze_settings_baseline(contracts)
    base_schema = GatewayInstanceConfig.model_json_schema()

    # Add a new optional setting to the live schema.
    with_addition = copy.deepcopy(base_schema)
    with_addition["$defs"]["WorkerPoolsConfig"]["properties"]["extra_retry_delay_seconds"] = {
        "type": "number",
        "default": 5.0,
    }
    monkeypatch.setattr(GatewayInstanceConfig, "model_json_schema", classmethod(lambda cls: with_addition))

    # Before recording, unrecorded_optional_settings catches it.
    before = json.loads(contracts.read_text(encoding="utf-8"))[key]["paths"]
    current = extract_settings_contract(GatewayInstanceConfig.model_json_schema())
    assert unrecorded_optional_settings(before, current) == [
        "agent.worker_pools.extra_retry_delay_seconds"
    ]

    # Recording appends only the new optional path.
    recorded = record_settings_additions(contracts)
    assert recorded == ["agent.worker_pools.extra_retry_delay_seconds"]
    after = json.loads(contracts.read_text(encoding="utf-8"))[key]["paths"]
    assert unrecorded_optional_settings(after, current) == []

    # Removing or retyping the recorded addition now fails compatibility and refuses recording.
    retyped = copy.deepcopy(with_addition)
    retyped["$defs"]["WorkerPoolsConfig"]["properties"]["extra_retry_delay_seconds"] = {
        "type": "string",
        "default": "5s",
    }
    monkeypatch.setattr(GatewayInstanceConfig, "model_json_schema", classmethod(lambda cls: retyped))
    assert check_settings_contract_compatibility(
        after, extract_settings_contract(GatewayInstanceConfig.model_json_schema())
    )
    with pytest.raises(ValueError, match="breaking changes"):
        record_settings_additions(contracts)

    # Removing the recorded addition also fails.
    monkeypatch.setattr(GatewayInstanceConfig, "model_json_schema", classmethod(lambda cls: base_schema))
    problems = check_settings_contract_compatibility(
        after, extract_settings_contract(GatewayInstanceConfig.model_json_schema())
    )
    assert any("agent.worker_pools.extra_retry_delay_seconds: removed or renamed" in p for p in problems)

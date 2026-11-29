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
    # settings uses additive-safe path baselines in settings-contracts.json so
    # adding optional settings with defaults never forces a global version bump
    # or branch collision, while breaking changes to existing settings still fail.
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
            "ItemSettings": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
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


def test_settings_contract_allows_additive_optional_settings_and_metadata_edits() -> None:
    baseline = extract_settings_contract(_sample_schema())

    updated_schema = copy.deepcopy(_sample_schema())
    # Harmless metadata and default updates.
    updated_schema["$defs"]["AgentSettings"]["properties"]["max_steps"]["description"] = "Clearer copy"
    updated_schema["$defs"]["AgentSettings"]["properties"]["max_steps"]["default"] = 20
    # Additive optional leaf setting.
    updated_schema["$defs"]["AgentSettings"]["properties"]["retry_seconds"] = {
        "type": "number",
        "default": 10.0,
    }
    # Additive optional field inside array-of-objects and mapping values.
    updated_schema["$defs"]["ItemSettings"]["properties"]["enabled"] = {
        "type": "boolean",
        "default": True,
    }
    # Additive optional nested group with optional fields.
    updated_schema["$defs"]["NewGroup"] = {
        "type": "object",
        "properties": {"enabled": {"type": "boolean", "default": False}},
    }
    updated_schema["properties"]["new_group"] = {"$ref": "#/$defs/NewGroup"}

    current = extract_settings_contract(updated_schema)
    assert check_settings_contract_compatibility(baseline, current) == []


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

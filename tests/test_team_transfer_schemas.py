"""The team transfer file keeps tracked, valid JSON Schemas.

``scripts/export_team_transfer_schemas.py`` renders them. These tests fail when
a transfer model changes without re-exporting, so every change to the format
between versions is deliberate (``team_transfer`` module docstring).
"""

from __future__ import annotations

import json
from typing import Any


from assistant_gateway.config import GatewayInstanceConfig
from scripts.export_team_transfer_schemas import (
    DEFAULT_OUTPUT_DIR,
    SETTINGS_CONTRACTS_PATH,
    section_contract_digests,
    stale_files,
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

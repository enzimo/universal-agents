#!/usr/bin/env python3
"""Measure the Strands tool-spec JSON schema sizes of model-facing turn decisions.

Reports the character size of each model-facing turn-decision schema as Strands
serializes it via ``convert_pydantic_to_tool_spec`` (both ``inputSchema.json``
and the full ``ToolSpec``), along with per-action-variant sizes, automatic
``title`` counts, and total ``description`` characters.

Run: ``.venv/bin/python scripts/measure_turn_decision_schemas.py``
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strands.tools.structured_output.structured_output_utils import (
    convert_pydantic_to_tool_spec,
)

from custom_agents.structured_llm_messages import (
    CompatibleModelAgentTurnDecision,
    CompatibleWorkerTurnDecision,
    FireworksModelAgentTurnDecision,
    ModelAgentTurnDecision,
    ModelWorkerTurnDecision,
)

TURN_DECISION_MODELS: tuple[tuple[str, type[Any]], ...] = (
    ("team_lead", ModelAgentTurnDecision),
    ("worker", ModelWorkerTurnDecision),
    ("team_lead_compatible", CompatibleModelAgentTurnDecision),
    ("worker_compatible", CompatibleWorkerTurnDecision),
    ("team_lead_fireworks", FireworksModelAgentTurnDecision),
)


@dataclass(frozen=True)
class SchemaMeasurement:
    role: str
    model_name: str
    schema_chars: int
    tool_spec_chars: int
    title_count: int
    description_chars: int
    variant_chars: dict[str, int]


def count_schema_titles(node: Any, *, in_properties: bool = False) -> int:
    """Count JSON Schema ``title`` annotation keys, ignoring property names."""

    if isinstance(node, dict):
        total = 0
        for key, value in node.items():
            if not in_properties and key == "title":
                total += 1
            else:
                total += count_schema_titles(value, in_properties=(key == "properties"))
        return total
    if isinstance(node, list):
        return sum(count_schema_titles(item, in_properties=False) for item in node)
    return 0


def count_description_chars(node: Any, *, in_properties: bool = False) -> int:
    """Sum lengths of JSON Schema ``description`` strings, ignoring property names."""

    if isinstance(node, dict):
        total = 0
        for key, value in node.items():
            if not in_properties and key == "description" and isinstance(value, str):
                total += len(value)
            else:
                total += count_description_chars(
                    value, in_properties=(key == "properties")
                )
        return total
    if isinstance(node, list):
        return sum(count_description_chars(item, in_properties=False) for item in node)
    return 0


def _action_variant_chars(schema_json: dict[str, Any]) -> dict[str, int]:
    actions_schema = schema_json.get("properties", {}).get("actions", {})
    items_schema = actions_schema.get("items", {})
    variants = items_schema.get("oneOf")
    if isinstance(variants, list):
        out: dict[str, int] = {}
        for variant in variants:
            action_type = (
                variant.get("properties", {}).get("action_type", {}).get("const")
            )
            if isinstance(action_type, str):
                out[action_type] = len(json.dumps(variant))
        return out
    props = items_schema.get("properties")
    if isinstance(props, dict):
        return {name: len(json.dumps(prop)) for name, prop in props.items()}
    return {}


def measure_model(role: str, model_cls: type[Any]) -> SchemaMeasurement:
    """Measure one model-facing turn-decision class via Strands tool-spec conversion."""

    spec = convert_pydantic_to_tool_spec(model_cls)
    schema_json = spec["inputSchema"]["json"]
    return SchemaMeasurement(
        role=role,
        model_name=model_cls.__name__,
        schema_chars=len(json.dumps(schema_json)),
        tool_spec_chars=len(json.dumps(spec)),
        title_count=count_schema_titles(schema_json),
        description_chars=count_description_chars(schema_json),
        variant_chars=_action_variant_chars(schema_json),
    )


def measure_all() -> list[SchemaMeasurement]:
    """Measure all model-facing turn-decision schemas."""

    return [measure_model(role, cls) for role, cls in TURN_DECISION_MODELS]


def format_report(rows: list[SchemaMeasurement]) -> str:
    """Format a human-readable summary and per-variant breakdown."""

    lines = [
        "Turn-decision schemas as sent by Strands (convert_pydantic_to_tool_spec):",
        f"{'role':<22} {'model':<34} {'schema':>8} {'spec':>8} {'titles':>7} {'desc':>7}",
    ]
    for row in rows:
        lines.append(
            f"{row.role:<22} {row.model_name:<34} {row.schema_chars:>8} "
            f"{row.tool_spec_chars:>8} {row.title_count:>7} {row.description_chars:>7}"
        )
    for row in rows:
        if not row.variant_chars:
            continue
        lines.append("")
        lines.append(f"Variants/fields for {row.model_name} ({row.role}):")
        for name, size in row.variant_chars.items():
            lines.append(f"  {name:<40} {size:>6}")
    return "\n".join(lines) + "\n"


def _prepare_operator_script_process() -> None:
    from runtime_wiring import wire_operator_script_ports

    wire_operator_script_ports()


def main(argv: list[str] | None = None) -> int:
    _prepare_operator_script_process()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of a text table.",
    )
    args = parser.parse_args(argv)
    rows = measure_all()
    if args.json:
        sys.stdout.write(json.dumps([asdict(row) for row in rows], indent=2) + "\n")
    else:
        sys.stdout.write(format_report(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

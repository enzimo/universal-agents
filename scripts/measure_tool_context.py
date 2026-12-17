#!/usr/bin/env python3
"""Measure what each role's first model request carries in system prompt and tool definitions.

Why: adopting the tool index with a shorter system prompt must show real savings
for each role (worker, team lead, system agent). This script measures:

1. Each role's composed system prompt (shared base prompt + representative
   built-in agent definition prompt + backstory + bundled ``<available_skills>``
   XML menu) in characters and OpenAI ``o200k_base`` tokens.
2. Each role's standard tool definitions per ``agent.tool_presentation``:
   functions shown with full definitions, their tokens, the one-line index
   tokens (for index modes), and the ``loadable_tools_text`` tokens (for
   ``full_definitions``).

It needs no model and no running instance; ``tests/test_tool_presentation_budget.py``
checks the same numbers.

Run: ``.venv/bin/python scripts/measure_tool_context.py``
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from access_catalog.catalog import load_catalog
from access_catalog.tool_functions import functions_of_tool_sets
from access_control.standard_grants import INTERNET_SET, STANDARD_TOOL_SETS_BY_ROLE
from custom_agents.agent_catalog import load_agent_type_map
from custom_agents.sdk.strands.skills import PromptBoundedAgentSkills, _load_skills_from_path
from custom_agents.strands_team import build_agent_skill_directories
from custom_agents.team_config_helpers import build_system_prompt
from custom_agents.tool_index import index_text
from custom_agents.tool_loading import loadable_tools_text, shown_names
from custom_agents.tool_presentation import withheld_functions
from ua_kernel.provider_contract import tool_name
from custom_tools.registry import ALL_PROVIDER_TOOLS
from runtime_settings.tool_presentation_contract import (
    TOOL_PRESENTATION_FULL_DEFINITIONS,
    TOOL_PRESENTATION_INDEX_AND_SCRIPTS,
    TOOL_PRESENTATIONS,
)

ROLES = ("worker", "team_lead", "system")
ROLE_REPRESENTATIVE_AGENTS: dict[str, str] = {
    "worker": "WebResearchAgent",
    "team_lead": "TeamArchitect",
    "system": "InternalImprovementAgent",
}


@dataclass(frozen=True)
class PromptMeasurement:
    role: str
    agent_type: str
    chars: int
    tokens: int
    skills_xml_chars: int
    skills_xml_tokens: int


@dataclass(frozen=True)
class Measurement:
    role: str
    presentation: str
    shown: int
    shown_tokens: int
    indexed: int
    index_tokens: int
    loadable_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.shown_tokens + self.index_tokens


def _tokens() -> Any:
    import tiktoken

    encoding = tiktoken.get_encoding("o200k_base")
    return lambda text: len(encoding.encode(text))


def definition_text(tool: Any) -> str:
    """One tool definition as a provider receives it (name, description, input schema)."""

    spec = tool.tool_spec
    return json.dumps(
        {"name": spec["name"], "description": spec.get("description", ""), "inputSchema": spec.get("inputSchema", {})},
        separators=(",", ":"),
    )


def compose_role_system_prompt(role: str) -> tuple[str, str, str]:
    """Compose one role's static runtime system prompt: base + definition + backstory + bundled skills XML."""

    agent_type = ROLE_REPRESENTATIVE_AGENTS[role]
    agent_types = load_agent_type_map()
    entry = agent_types[agent_type]
    base_prompt = build_system_prompt(
        role=str(entry["role"]),
        goal=str(entry["goal"]),
        backstory=str(entry["backstory"]),
        team_id="team",
    )
    skill_dirs = build_agent_skill_directories(
        [],
        skills_enabled=bool(entry.get("skills_enabled", False)),
        named_agent_type=agent_type,
    )
    loaded_skills = [skill for skill_dir in skill_dirs for skill in _load_skills_from_path(Path(skill_dir))]
    skills_xml = PromptBoundedAgentSkills(skills=loaded_skills)._generate_skills_xml() if loaded_skills else ""
    full_prompt = f"{base_prompt}\n\n{skills_xml}" if skills_xml else base_prompt
    return agent_type, full_prompt, skills_xml


def measure_prompts(roles: tuple[str, ...] = ROLES) -> list[PromptMeasurement]:
    """Measure each role's composed system prompt (chars and o200k tokens)."""

    count = _tokens()
    rows: list[PromptMeasurement] = []
    for role in roles:
        agent_type, full_prompt, skills_xml = compose_role_system_prompt(role)
        rows.append(
            PromptMeasurement(
                role=role,
                agent_type=agent_type,
                chars=len(full_prompt),
                tokens=count(full_prompt),
                skills_xml_chars=len(skills_xml),
                skills_xml_tokens=count(skills_xml) if skills_xml else 0,
            )
        )
    return rows


def measure(roles: tuple[str, ...] = ROLES) -> list[Measurement]:
    count = _tokens()
    catalog = load_catalog()
    tools = {tool_name(tool): tool for tool in ALL_PROVIDER_TOOLS}
    rows: list[Measurement] = []
    for role in roles:
        held = functions_of_tool_sets(catalog, (*STANDARD_TOOL_SETS_BY_ROLE[role], INTERNET_SET)) & set(tools)
        for presentation in TOOL_PRESENTATIONS:
            # A role's agent without definition defaults: what every agent of the role starts with.
            agent = SimpleNamespace(
                id=f"measure-{role}",
                named_agent_type="",
                is_team_lead=role == "team_lead",
                access_role="system" if role == "system" else "",
                authorization_config={"enabled": True},
                default_tools=(),
                tool_filter={"tool_presentation": presentation},
            )
            shown = shown_names(agent, catalog, held, at_start=True)
            indexed = held - shown - withheld_functions(agent, catalog)
            is_full = presentation == TOOL_PRESENTATION_FULL_DEFINITIONS
            text = (
                index_text(catalog, indexed, tools, scripts=presentation == TOOL_PRESENTATION_INDEX_AND_SCRIPTS)
                if not is_full
                else ""
            )
            loadable = loadable_tools_text(agent, catalog) if is_full else ""
            rows.append(
                Measurement(
                    role=role,
                    presentation=presentation,
                    shown=len(shown),
                    shown_tokens=sum(count(definition_text(tools[name])) for name in shown),
                    indexed=len(indexed) if text else 0,
                    index_tokens=count(text) if text else 0,
                    loadable_tokens=count(loadable) if loadable else 0,
                )
            )
    return rows


def _prepare_operator_script_process() -> None:
    from runtime_wiring import wire_operator_script_ports

    wire_operator_script_ports()


def main() -> int:
    _prepare_operator_script_process()
    logging.disable(logging.CRITICAL)
    prompts = measure_prompts()
    prompt_by_role = {row.role: row for row in prompts}
    print("Base system prompts (base + definition + backstory + bundled skills XML, before tool index / loadable list):")
    print(f"{'role':<10} {'agent_type':<26} {'chars':>7} {'tokens':>7} {'skills_tok':>10}")
    for prow in prompts:
        print(
            f"{prow.role:<10} {prow.agent_type:<26} {prow.chars:>7} {prow.tokens:>7} {prow.skills_xml_tokens:>10}"
        )
    print()
    print("First-request breakdown (base prompt, as-sent system prompt with index/loadable, and tool definitions):")
    print(
        f"{'role':<10} {'presentation':<18} {'base_sys':>8} {'sys_sent':>8} {'shown':>5} {'tools':>7} "
        f"{'indexed':>7} {'index':>6} {'loadable':>8} {'tool_tot':>8} {'req_tot':>8}"
    )
    for row in measure():
        prompt_tokens = prompt_by_role[row.role].tokens
        sys_sent = prompt_tokens + row.index_tokens + row.loadable_tokens
        req_total = sys_sent + row.shown_tokens
        print(
            f"{row.role:<10} {row.presentation:<18} {prompt_tokens:>8} {sys_sent:>8} {row.shown:>5} {row.shown_tokens:>7} "
            f"{row.indexed:>7} {row.index_tokens:>6} {row.loadable_tokens:>8} {row.total_tokens:>8} {req_total:>8}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

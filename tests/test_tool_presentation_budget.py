"""What each role's first request carries in system prompt and tool definitions (scripts/measure_tool_context.py).

These checks keep the tool-index and prompt-reduction context savings from
eroding as tools, ``key_inputs``, or prompt rules are added.

Merge-point system prompt baselines measured with ``compose_role_system_prompt``
on commit ``f9524de4`` (``Merge origin/release/0.10 into feat/tool-index-lean-prompt``,
base + representative built-in definition + backstory + bundled skills XML):

- ``worker`` (``WebResearchAgent``): 44,184 chars / 9,060 o200k tokens
- ``team_lead`` (``TeamArchitect``): 93,661 chars / 19,363 o200k tokens
- ``system`` (``InternalImprovementAgent``): 50,871 chars / 10,391 o200k tokens
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from access_catalog.catalog import load_catalog
from access_catalog.tool_functions import functions_of_tool_sets
from access_control.standard_grants import INTERNET_SET, STANDARD_TOOL_SETS_BY_ROLE
from custom_agents.tool_loading import shown_names
from custom_tools.provider_contract import tool_name
from custom_tools.registry import ALL_PROVIDER_TOOLS
from runtime_settings.tool_presentation_contract import (
    TOOL_PRESENTATION_FULL_DEFINITIONS,
    TOOL_PRESENTATION_INDEX,
    TOOL_PRESENTATION_INDEX_AND_SCRIPTS,
)
from scripts.measure_tool_context import ROLES, measure, measure_prompts

# The index setups must cost at most this share of full definitions.
MAX_SHARE_OF_FULL = 0.5
# The core every role keeps in full stays small.
MAX_CORE_TOOLS = {"worker": 22, "system": 22, "team_lead": 34}

# Release/0.10 merge-point system prompt baseline (commit f9524de4): (chars, o200k tokens).
PROMPT_BASELINE_COMMIT = "f9524de4"
PROMPT_BASELINE_BY_ROLE: dict[str, tuple[int, int]] = {
    "worker": (44_184, 9_060),
    "team_lead": (93_661, 19_363),
    "system": (50_871, 10_391),
}
MIN_PROMPT_REDUCTION_BY_ROLE: dict[str, float] = {
    "team_lead": 0.40,
    "worker": 0.25,
}


@pytest.fixture(scope="module")
def rows():
    return {(row.role, row.presentation): row for row in measure()}


@pytest.fixture(scope="module")
def prompt_rows():
    return {row.role: row for row in measure_prompts()}


@pytest.mark.parametrize("role", ["worker", "team_lead", "system"])
@pytest.mark.parametrize("presentation", [TOOL_PRESENTATION_INDEX, TOOL_PRESENTATION_INDEX_AND_SCRIPTS])
def test_an_index_costs_at_most_half_of_full_definitions(rows, role: str, presentation: str) -> None:
    full = rows[(role, TOOL_PRESENTATION_FULL_DEFINITIONS)]
    index = rows[(role, presentation)]
    assert index.total_tokens <= full.total_tokens * MAX_SHARE_OF_FULL, (role, presentation, index, full)
    assert index.shown <= MAX_CORE_TOOLS[role], (role, index.shown)


@pytest.mark.parametrize("role", ["worker", "team_lead", "system"])
def test_the_index_lists_every_held_tool_not_shown(rows, role: str) -> None:
    full = rows[(role, TOOL_PRESENTATION_FULL_DEFINITIONS)]
    index = rows[(role, TOOL_PRESENTATION_INDEX)]
    # Full definitions hide the catalog's on_request groups without listing them per function,
    # so the index setups must account for at least everything full definitions showed.
    assert index.shown + index.indexed >= full.shown


def test_always_shown_functions_keep_full_definitions_in_index_and_scripts() -> None:
    catalog = load_catalog()
    tools = {tool_name(tool) for tool in ALL_PROVIDER_TOOLS}
    held = functions_of_tool_sets(catalog, (*STANDARD_TOOL_SETS_BY_ROLE["team_lead"], INTERNET_SET)) & tools
    agent = SimpleNamespace(
        id="budget-lead",
        named_agent_type="",
        default_tools=(),
        tool_filter={"tool_presentation": TOOL_PRESENTATION_INDEX_AND_SCRIPTS},
    )
    shown = shown_names(agent, catalog, held, at_start=True)
    assert catalog.always_shown_functions <= shown
    assert "topic_tags" not in shown and "query_agent_state" not in shown


def test_measure_prompts_covers_all_roles_and_includes_bundled_skills_menu(prompt_rows) -> None:
    assert set(prompt_rows) == set(ROLES)
    for role in ROLES:
        row = prompt_rows[role]
        assert row.chars > 0 and row.tokens > 0
        # Real bundled skills XML (not the 20-token empty placeholder) must be included.
        assert row.skills_xml_tokens >= 500, (role, row)


@pytest.mark.parametrize("role", ["team_lead", "worker"])
def test_system_prompt_stays_within_reduction_target_vs_merge_baseline(prompt_rows, role: str) -> None:
    row = prompt_rows[role]
    baseline_chars, baseline_tokens = PROMPT_BASELINE_BY_ROLE[role]
    min_reduction = MIN_PROMPT_REDUCTION_BY_ROLE[role]
    char_reduction = (baseline_chars - row.chars) / baseline_chars
    token_reduction = (baseline_tokens - row.tokens) / baseline_tokens
    assert char_reduction >= min_reduction, (
        f"{role} prompt char reduction {char_reduction:.1%} < {min_reduction:.0%} "
        f"vs {PROMPT_BASELINE_COMMIT} ({row.chars} vs {baseline_chars})"
    )
    assert token_reduction >= min_reduction, (
        f"{role} prompt token reduction {token_reduction:.1%} < {min_reduction:.0%} "
        f"vs {PROMPT_BASELINE_COMMIT} ({row.tokens} vs {baseline_tokens})"
    )

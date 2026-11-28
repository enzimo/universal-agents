"""What each role's first request carries in tool definitions, per tool presentation (scripts/measure_tool_context.py).

These checks keep the tool-index context savings from eroding as tools and
``key_inputs`` are added. Numbers on 2026-11-28 with per-function
``always_shown`` (``memory``, ``get_known_agents``, ``get_available_agent_types``)
and ``key_inputs`` compact signatures: worker 12,096 -> 4,602 / 4,960 tokens,
team lead 19,072 -> 8,401 / 8,885, system 15,566 -> 5,841 / 6,228.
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
from scripts.measure_tool_context import measure

# The index setups must cost at most this share of full definitions.
MAX_SHARE_OF_FULL = 0.5
# The core every role keeps in full stays small.
MAX_CORE_TOOLS = {"worker": 22, "system": 22, "team_lead": 34}


@pytest.fixture(scope="module")
def rows():
    return {(row.role, row.presentation): row for row in measure()}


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

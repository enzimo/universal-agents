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
from ua_kernel.agent_constants import INTERNET_SET, STANDARD_TOOL_SETS_BY_ROLE
from custom_agents.tool_loading import shown_names
from ua_kernel.provider_contract import tool_name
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
MAX_CORE_TOOLS = {"worker": 23, "system": 24, "team_lead": 34}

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


# Pinned pre-adoption release/0.10 full_definitions shown sets per role (F9 / A7).
FULL_DEFINITIONS_SHOWN_BY_ROLE: dict[str, frozenset[str]] = {
    "worker": frozenset(
        {
            "ask_about_change",
            "brave_llm_context_artifact",
            "brave_web_search_artifact",
            "calculator",
            "capture_web_screenshot",
            "control_task_queue",
            "exa_get_contents",
            "exa_search",
            "file_edit",
            "file_move",
            "file_read",
            "file_write",
            "find_tools",
            "get_execution_digest",
            "get_recovery_context",
            "get_runtime_configuration_context",
            "get_schedule_telemetry",
            "get_self_status",
            "get_task_history_window",
            "inspect_scheduled_worker",
            "inspect_tool_result_artifact",
            "inspect_user_attachment",
            "inspect_with_subagent",
            "inspect_work_ledger",
            "knowledge_add_note",
            "knowledge_archive",
            "knowledge_history",
            "knowledge_read",
            "knowledge_search",
            "knowledge_write",
            "list_archived_tasks",
            "list_my_access",
            "list_scheduled_jobs",
            "list_task_queue",
            "load_local_media_for_model_context",
            "log_task_history_entry",
            "notify_user",
            "read_memory_facts",
            "record_plan_action",
            "record_scheduled_run",
            "record_task_assumption",
            "request_access",
            "restrict_access",
            "revoke_access",
            "searxng",
            "set_execution_plan",
            "shared_work",
            "update_execution_plan_status",
            "update_execution_plan_step",
            "update_execution_unknown",
            "use_tools",
            "wait",
            "web_artifact_inspect",
            "withdraw_access_request",
            "workspace_file_link",
        }
    ),
    "team_lead": frozenset(
        {
            "activate_plan_execution",
            "apply_change",
            "ask_about_change",
            "brave_llm_context_artifact",
            "brave_web_search_artifact",
            "calculator",
            "capture_web_screenshot",
            "control_task_queue",
            "create_focused_conversation",
            "decide_late_work",
            "decide_steering",
            "exa_get_contents",
            "exa_search",
            "file_edit",
            "file_move",
            "file_read",
            "file_write",
            "find_tools",
            "get_available_agent_types",
            "get_conversation_context_slice",
            "get_conversation_summary",
            "get_conversation_turns",
            "get_execution_digest",
            "get_history_overview",
            "get_known_agents",
            "get_memory_review_job",
            "get_recovery_context",
            "get_runtime_configuration_context",
            "get_runtime_pressure",
            "get_runtime_restart_status",
            "get_schedule_telemetry",
            "get_self_status",
            "get_task_history_window",
            "inspect_scheduled_worker",
            "inspect_tool_result_artifact",
            "inspect_user_attachment",
            "inspect_with_subagent",
            "inspect_work_ledger",
            "instantiate_agent",
            "instantiate_team_template",
            "knowledge_add_note",
            "knowledge_archive",
            "knowledge_history",
            "knowledge_read",
            "knowledge_search",
            "knowledge_write",
            "list_archived_tasks",
            "list_conversations",
            "list_my_access",
            "list_pending_after_action_reports",
            "list_pending_memory_review_jobs",
            "list_scheduled_jobs",
            "list_task_queue",
            "list_team_templates",
            "load_local_media_for_model_context",
            "log_task_history_entry",
            "lookup_model_capability_candidates",
            "memory",
            "memory_marks",
            "notify_user",
            "plan_history_cleanup",
            "plan_runtime_restart",
            "plan_runtime_setting_change",
            "query_agent_state",
            "read_memory_facts",
            "reassign_subtask_custody",
            "recall_topic_history",
            "recommend_federation_link",
            "recommend_host_join",
            "record_plan_action",
            "record_scheduled_run",
            "record_task_assumption",
            "request_access",
            "resolve_after_action_report_review",
            "resolve_memory_review_job",
            "restrict_access",
            "revoke_access",
            "search_past_threads",
            "searxng",
            "send_control_instruction",
            "set_execution_plan",
            "set_intent",
            "set_up_tools",
            "shared_work",
            "start_isolated_recovery",
            "topic_tags",
            "update_execution_plan_status",
            "update_execution_plan_step",
            "update_execution_unknown",
            "use_tools",
            "wait",
            "web_artifact_inspect",
            "withdraw_access_request",
            "workspace_file_link",
        }
    ),
    "system": frozenset(
        {
            "ask_about_change",
            "brave_llm_context_artifact",
            "brave_web_search_artifact",
            "calculator",
            "capture_web_screenshot",
            "control_task_queue",
            "exa_get_contents",
            "exa_search",
            "file_edit",
            "file_move",
            "file_read",
            "file_write",
            "find_tools",
            "get_execution_digest",
            "get_memory_review_job",
            "get_recovery_context",
            "get_runtime_configuration_context",
            "get_schedule_telemetry",
            "get_self_status",
            "get_task_history_window",
            "inspect_memory_review_cleanup",
            "inspect_scheduled_worker",
            "inspect_tool_result_artifact",
            "inspect_user_attachment",
            "inspect_with_subagent",
            "inspect_work_ledger",
            "knowledge_add_note",
            "knowledge_archive",
            "knowledge_history",
            "knowledge_read",
            "knowledge_search",
            "knowledge_write",
            "list_archived_tasks",
            "list_my_access",
            "list_pending_memory_review_jobs",
            "list_scheduled_jobs",
            "list_task_queue",
            "load_local_media_for_model_context",
            "log_task_history_entry",
            "lookup_model_capability_candidates",
            "maintain_memory_review_jobs",
            "memory",
            "memory_marks",
            "notify_user",
            "python_env",
            "read_memory_facts",
            "record_plan_action",
            "record_scheduled_run",
            "record_task_assumption",
            "request_access",
            "resolve_memory_review_job",
            "restrict_access",
            "revoke_access",
            "searxng",
            "set_execution_plan",
            "shared_work",
            "shell",
            "topic_tags",
            "update_execution_plan_status",
            "update_execution_plan_step",
            "update_execution_unknown",
            "use_tools",
            "wait",
            "web_artifact_inspect",
            "withdraw_access_request",
            "workspace_file_link",
        }
    ),
}


@pytest.mark.parametrize("role", ROLES)
def test_full_definitions_pins_exact_pre_adoption_shown_set_per_role(role: str) -> None:
    """F9 / A7: full_definitions withholds call_tool, describe_tools, and run_tool_script and matches release/0.10."""

    catalog = load_catalog()
    tools = {tool_name(tool) for tool in ALL_PROVIDER_TOOLS}
    held = functions_of_tool_sets(catalog, (*STANDARD_TOOL_SETS_BY_ROLE[role], INTERNET_SET)) & tools
    agent = SimpleNamespace(
        id=f"full-{role}",
        named_agent_type="",
        default_tools=(),
        tool_filter={"tool_presentation": TOOL_PRESENTATION_FULL_DEFINITIONS},
    )
    shown = shown_names(agent, catalog, held, at_start=True)
    assert shown == FULL_DEFINITIONS_SHOWN_BY_ROLE[role]
    assert {"call_tool", "describe_tools", "run_tool_script"}.isdisjoint(shown)

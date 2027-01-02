"""Behavioral and structural contracts for the split Strands tool surface."""

from __future__ import annotations

import pytest

from custom_agents.agent_catalog import load_agent_catalog
from ua_kernel.provider_contract import tool_name
from custom_tools.registry import ALL_PROVIDER_TOOLS, TOOL_PROVIDERS


SHIPPED_AGENT_TYPES = tuple(load_agent_catalog(include_configured=False).agent_types)


def test_tool_providers_have_unique_names_and_tool_ownership() -> None:
    provider_names = [provider.name for provider in TOOL_PROVIDERS]
    owned_tool_names = [
        tool_name(tool) for provider in TOOL_PROVIDERS for tool in provider.tools
    ]

    assert len(provider_names) == len(set(provider_names))
    assert len(owned_tool_names) == len(set(owned_tool_names))
    # give_access was removed: workers get access for each task from TeamLead ("access follows the work").
    # The four worker pool tools (fn:worker_pools) were added on 2026-10-04.
    # The fourteen memory and topic tag functions became memory and topic_tags on 2026-10-10,
    # the eleven capability functions became four action tools, and thirteen
    # Objective functions became objectives, objective_work_sessions and objective_work_profiles.
    # The knowledge base adds six operations and the curator adds twelve
    # (merging pages and lifting a freeze were added on 2026-10-11).
    # TeamLead's history overview and clean-up plan were added on 2026-10-27.
    # Admin-bounded brokered SSH adds seven operations to fn:execution_control
    # (probe_execution_ssh_host_key, plan_execution_ssh_target, run_execution_ssh_command,
    # get_execution_ssh_command, enroll_execution_ssh_key, run_execution_ssh_sudo,
    # upload_execution_ssh_bundle).
    # workspace_file_link was added to FILES_PROVIDER (fn:files).
    # describe_tools (fn:tool_loading) and run_tool_script (fn:tool_scripts) were added
    # for the tool index experiment (2026-11-26).
    # call_tool (fn:tool_loading) was added for round two of the tool index experiment (2026-11-26).
    # wait (fn:wait) and long_wait (fn:long_wait) were added on 2026-11-26.
    # read_memory_facts (fn:memory_read) was added for compact memory hydration lookup (2026-12-02).
    # send_message was removed from fn:communication in Phase 4 Step 2 (2026-12-06).
    # inspect_work_ledger (fn:work_ledger) was added in Phase 4 Step 3,
    # withdraw_access_request (fn:access) in Phase 4 Step 4,
    # decide_steering + set_intent (fn:steering) in Phase 4 Step 5, and
    # record_task_assumption (fn:work_ledger) + decide_late_work + reassign_subtask_custody
    # (fn:custody) in Phase 4 Step 6, ask_about_change (fn:change_review) in Phase 4 Step 7,
    # and shared_work (fn:shared_work) + manage_schedule_kind_defaults (fn:schedule_kind_defaults) in Phase 4 Step 8.
    # recommend_host_join and recommend_federation_link (fn:runtime_control) added 2 tools (197 total),
    # and scoped read-only telemetry inspection (fn:telemetry: get_telemetry_summary, get_telemetry_usage,
    # get_telemetry_observations, search_telemetry_actions, get_telemetry_timeline,
    # list_telemetry_traces, get_telemetry_trace) added 7 tools (204 total).
    # Bounded read-only sub-agent inspection (fn:readonly_inspection: inspect_with_subagent)
    # added 1 tool (205 total).
    # Person-scoped read-only past-thread search (fn:conversations: search_past_threads)
    # added 1 tool (206 total).
    # Dream consolidation added recall_topic_history (207 total).
    # Objective tracking fields tool (fn:objectives: objective_tracking) added 1 tool (208 total).
    # Sensitivity marks added memory_marks (209 total).
    # Targeted file editing added file_edit to FILES_PROVIDER (fn:files) (210 total).
    assert len(ALL_PROVIDER_TOOLS) == 210


def test_provider_rejects_module_with_multiple_operations():
    from custom_tools import exa_tools
    from ua_kernel.provider_contract import ToolProvider

    with pytest.raises(ValueError, match="concrete Strands operations"):
        ToolProvider("ambiguous", (exa_tools,))

"""Structural recall-loop fencing, default-external tool taint classification, and durable turn provenance.

Two safety properties live here:
1. Structural recall-loop fencing: injected memory banks, knowledge catalog
   summaries, and mid-epoch deltas are wrapped in read-only XML-style fences
   and neutralized against forged inner tags so memory review can strip
   recalled blocks structurally before scanning for new person-authored facts.
2. Durable per-root-task provenance and external-content taint:
   - An explicit allowlist names vetted internal-only tools. Every other tool
     (web/HTTP, MCP, SSH/execution control, shell/python, unknown tools, or
     unresolvable ``call_tool``/``run_tool_script`` invocations) is classified
     as external by default.
   - ``TurnProvenanceHook`` hooks Strands ``AfterToolCallEvent`` and
     ``AfterInvocationEvent`` on both lead and worker agents and durably ORs
     taint into ``task_provenance_taint`` keyed by ``root_task_id`` so taint
     survives delegation, pauses, resumes, restarts, and empty transcripts.
   - ``resolve_turn_provenance`` combines durable root-task taint with
     transcript inspection at turn finalization and fails closed to
     ``origin_class="unknown"`` when neither a durable clean provenance record
     nor a non-empty transcript exists.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

from strands.hooks import AfterInvocationEvent, AfterToolCallEvent, HookProvider, HookRegistry

logger = logging.getLogger(__name__)

# -- Structural recall-loop fences ----------------------------------------------------------

CONTEXT_DELTA_TAG = "context_delta"
KB_DELTA_TAG = "kb_delta"
RECALLED_MEMORY_TAG = "recalled_memory"
KNOWLEDGE_CATALOG_TAG = "knowledge_catalog"
AMBIENT_LIVE_EFFORTS_TAG = "ambient_live_efforts"
REFERENCED_THREAD_TAG = "referenced_thread"
WORKER_HANDOFF_PACKET_TAG = "worker_handoff_packet"
PEER_EXCHANGE_LEDGER_TAG = "peer_exchange_ledger"
RESEARCH_SOURCES_BRIEF_TAG = "research_sources_brief"
SYSTEM_RUN_DELTAS_TAG = "system_run_deltas"
AMBIGUITY_ROUTER_HINT_TAG = "ambiguity_router_hint"
WORKER_RESPONSE_DIGEST_TAG = "worker_response_digest"
DREAM_TOPIC_MAP_TAG = "dream_topic_map"
TOPIC_DELTA_TAG = "topic_delta"
DREAM_RECALL_CARDS_TAG = "dream_recall_cards"

STRUCTURAL_FENCE_TAGS: tuple[str, ...] = (
    CONTEXT_DELTA_TAG,
    KB_DELTA_TAG,
    RECALLED_MEMORY_TAG,
    KNOWLEDGE_CATALOG_TAG,
    AMBIENT_LIVE_EFFORTS_TAG,
    REFERENCED_THREAD_TAG,
    WORKER_HANDOFF_PACKET_TAG,
    PEER_EXCHANGE_LEDGER_TAG,
    RESEARCH_SOURCES_BRIEF_TAG,
    SYSTEM_RUN_DELTAS_TAG,
    AMBIGUITY_ROUTER_HINT_TAG,
    WORKER_RESPONSE_DIGEST_TAG,
    DREAM_TOPIC_MAP_TAG,
    TOPIC_DELTA_TAG,
    DREAM_RECALL_CARDS_TAG,
)

_FENCE_TAG_PATTERN_CACHE: dict[tuple[str, ...], tuple[re.Pattern[str], re.Pattern[str]]] = {}


def _compile_fence_patterns(tags: Sequence[str]) -> tuple[re.Pattern[str], re.Pattern[str]]:
    key = tuple(sorted({str(tag).strip().lower() for tag in tags if str(tag).strip()}))
    cached = _FENCE_TAG_PATTERN_CACHE.get(key)
    if cached is not None:
        return cached
    alternation = "|".join(re.escape(tag) for tag in key)
    full_re = re.compile(rf"<\s*(/?)\s*((?:{alternation})\b[^>]*)>", re.IGNORECASE)
    partial_re = re.compile(rf"<\s*(/?)\s*((?:{alternation})\b)", re.IGNORECASE)
    compiled = (full_re, partial_re)
    _FENCE_TAG_PATTERN_CACHE[key] = compiled
    return compiled


def neutralize_fence_tags(
    text: str,
    *,
    tags: Sequence[str] = STRUCTURAL_FENCE_TAGS,
) -> str:
    """Neutralize literal structural fence or delta tags inside rendered content."""

    raw = str(text or "")
    if not raw or not tags:
        return raw
    full_re, partial_re = _compile_fence_patterns(tags)
    neutralized = full_re.sub(
        lambda match: f"&lt;{match.group(1)}{match.group(2)}&gt;",
        raw,
    )
    return partial_re.sub(
        lambda match: f"&lt;{match.group(1)}{match.group(2)}",
        neutralized,
    )


def wrap_recalled_memory_block(bank: str, body: str) -> str:
    """Wrap a rendered recalled memory bank in a read-only structural fence."""

    clean_bank = re.sub(r"[^a-zA-Z0-9_-]", "", str(bank or "").strip()) or "memory"
    safe_body = neutralize_fence_tags(body).strip()
    if not safe_body:
        return ""
    return f'<recalled_memory bank="{clean_bank}" read_only="true">\n{safe_body}\n</recalled_memory>'


def wrap_knowledge_catalog_block(body: str) -> str:
    """Wrap a rendered knowledge catalog or recall block in a read-only structural fence."""

    safe_body = neutralize_fence_tags(body).strip()
    if not safe_body:
        return ""
    return f'<knowledge_catalog read_only="true">\n{safe_body}\n</knowledge_catalog>'


_STRIP_BLOCK_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(
        rf"<\s*{re.escape(tag)}\b[^>]*>.*?<\s*/\s*{re.escape(tag)}\s*>",
        re.IGNORECASE | re.DOTALL,
    )
    for tag in STRUCTURAL_FENCE_TAGS
)
_STRIP_UNCLOSED_PATTERN = re.compile(
    rf"<\s*(?:{'|'.join(re.escape(tag) for tag in STRUCTURAL_FENCE_TAGS)})\b[^>]*>.*\Z",
    re.IGNORECASE | re.DOTALL,
)
_STRIP_STRAY_TAG_PATTERN = re.compile(
    rf"<\s*/?\s*(?:{'|'.join(re.escape(tag) for tag in STRUCTURAL_FENCE_TAGS)})\b[^>]*>",
    re.IGNORECASE,
)


def strip_recall_loop_fences(text: str) -> str:
    """Remove fenced recalled-memory, knowledge-catalog, and delta blocks from text.

    Used before extracting new memory candidates so recalled facts or catalog
    summaries echoed into prompts or transcripts never feed back into memory.
    """

    cleaned = str(text or "")
    if not cleaned:
        return ""
    for pattern in _STRIP_BLOCK_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    cleaned = _STRIP_UNCLOSED_PATTERN.sub("", cleaned)
    cleaned = _STRIP_STRAY_TAG_PATTERN.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


# -- Origin classes & default-external internal-tool allowlist ------------------------------

ORIGIN_PERSON = "person"
ORIGIN_AGENT = "agent"
ORIGIN_EXTERNAL_TAINTED = "external_tainted"
ORIGIN_SYSTEM = "system"
ORIGIN_UNKNOWN = "unknown"

VALID_ORIGIN_CLASSES: frozenset[str] = frozenset(
    {
        ORIGIN_PERSON,
        ORIGIN_AGENT,
        ORIGIN_EXTERNAL_TAINTED,
        ORIGIN_SYSTEM,
        ORIGIN_UNKNOWN,
    }
)

# Explicit allowlist of vetted internal-only tools that do NOT fetch untrusted
# external, internet, email, SSH, shell/code, or MCP content. Any tool absent
# from this set (including unknown tools, MCP tools, web research tools, SSH
# execution tools, shell, and python_env) is classified as external by default.
# ``call_tool`` and ``run_tool_script`` are intentionally omitted and unwrapped.
TRUSTED_INTERNAL_TOOLS: frozenset[str] = frozenset(
    {
        # Local utilities & user-provided context
        "calculator",
        "wait",
        "long_wait",
        "file_read",
        "file_write",
        "file_move",
        "workspace_file_link",
        "inspect_user_attachment",
        "load_local_media_for_model_context",
        "publish_single_page_site",
        # Delegation, messaging, and user communication
        "notify_user",
        "delegate_to_agent",
        "send_message",
        "request_clarification",
        # Task queue, ledger, steering, custody, worker pools, diagnostics, plans, variations
        "list_task_queue",
        "control_task_queue",
        "shared_work",
        "inspect_work_ledger",
        "record_task_assumption",
        "decide_steering",
        "set_intent",
        "reassign_subtask_custody",
        "decide_late_work",
        "inspect_worker_pools",
        "inspect_delegated_work",
        "set_worker_pool_limit",
        "cancel_delegated_task",
        "get_recovery_context",
        "log_task_history_entry",
        "get_execution_digest",
        "get_task_history_window",
        "set_execution_plan",
        "update_execution_plan_status",
        "update_execution_plan_step",
        "update_execution_unknown",
        "record_plan_action",
        "start_solution_variation",
        "record_solution_candidate",
        "record_solution_evaluation",
        "inspect_solution_variation",
        "select_solution_candidate",
        "close_solution_variation",
        # Conversation & context management
        "list_archived_tasks",
        "get_context_status",
        "compact_conversation_context",
        "list_context_epochs",
        "get_context_epoch",
        "list_conversations",
        "get_conversation_summary",
        "create_focused_conversation",
        "get_conversation_context_slice",
        "list_pending_after_action_reports",
        "resolve_after_action_report_review",
        "get_history_overview",
        "plan_history_cleanup",
        # Memory & knowledge base
        "read_memory_facts",
        "memory",
        "memory_marks",
        "topic_tags",
        "resolve_memory_review_job",
        "list_pending_memory_review_jobs",
        "get_memory_review_job",
        "inspect_memory_review_cleanup",
        "maintain_memory_review_jobs",
        "knowledge_search",
        "knowledge_read",
        "knowledge_history",
        "knowledge_write",
        "knowledge_add_note",
        "knowledge_archive",
        "list_pending_contributions",
        "read_contribution",
        "knowledge_activity_report",
        "knowledge_problems",
        "list_open_knowledge_notes",
        "publish_contribution",
        "reject_contribution",
        "resolve_knowledge_note",
        "freeze_knowledge_page",
        "unfreeze_knowledge_page",
        "merge_knowledge_pages",
        "revert_knowledge_page",
        # Heartbeat, objectives, schedules
        "list_heartbeat_items",
        "add_heartbeat_item",
        "update_heartbeat_item",
        "remove_heartbeat_item",
        "enable_heartbeat_item",
        "disable_heartbeat_item",
        "objectives",
        "objective_tracking",
        "objective_work_sessions",
        "objective_work_profiles",
        "propose_objective_work_profile",
        "record_objective_work_checkpoint",
        "create_objective",
        "start_objective_task",
        "activate_plan_execution",
        "start_isolated_recovery",
        "authorize_scheduled_job_access",
        "configure_scheduled_worker",
        "prepare_scheduled_job_access",
        "create_scheduled_job",
        "update_scheduled_job",
        "remove_scheduled_job",
        "disable_scheduled_job",
        "resume_scheduled_job",
        "pause_scheduled_job",
        "manage_schedule_kind_defaults",
        "inspect_scheduled_worker",
        "list_scheduled_jobs",
        "get_schedule_telemetry",
        "record_scheduled_run",
        # Agent management, access, tool loading, runtime controls, skills, telemetry
        "get_known_agents",
        "query_agent_state",
        "get_available_agent_types",
        "instantiate_agent",
        "list_team_templates",
        "instantiate_team_template",
        "send_control_instruction",
        "get_current_task_status",
        "get_runtime_pressure",
        "mcp_connections",
        "hosted_mcp_servers",
        "installed_permissions",
        "specialist_definitions",
        "plan_skill_installation",
        "plan_team_skill_change",
        "get_skill_installation_status",
        "plan_skill_uninstallation",
        "get_skill_uninstallation_status",
        "list_my_access",
        "request_access",
        "restrict_access",
        "revoke_access",
        "withdraw_access_request",
        "ask_about_change",
        "find_tools",
        "describe_tools",
        "use_tools",
        "set_up_tools",
        "submit_access_workflow",
        "update_access_workflow",
        "revise_access_workflow_step",
        "get_access_workflow",
        "request_access_workflow_approvals",
        "plan_runtime_restart",
        "get_runtime_restart_status",
        "recommend_host_join",
        "recommend_federation_link",
        "get_self_status",
        "get_runtime_configuration_context",
        "lookup_model_capability_candidates",
        "get_telemetry_summary",
        "get_telemetry_usage",
        "get_telemetry_observations",
        "search_telemetry_actions",
        "get_telemetry_timeline",
        "list_telemetry_traces",
        "get_telemetry_trace",
        "get_team_composition",
        "list_runtime_settings_options",
        "validate_llm_overrides_yaml",
        "set_team_startup_agent",
        "set_ephemeral_agent_policy",
        "plan_runtime_settings_change",
        "plan_runtime_setting_change",
        "apply_change",
        "propose_access_change",
        "get_proposal_status",
        "skills",
        # Internal Strands structured-output decision tools
        "TurnDecision",
        "LeadTurnDecision",
        "WorkerTurnDecision",
        "ClarificationRequest",
    }
)

_CALL_TOOL_NAME = "call_tool"
_RUN_TOOL_SCRIPT_NAME = "run_tool_script"
_INSPECT_WITH_SUBAGENT_NAME = "inspect_with_subagent"
_INSPECT_ARTIFACT_TOOL_NAME = "inspect_tool_result_artifact"
_SEARCH_PAST_THREADS_TOOL_NAME = "search_past_threads"
_GET_CONVERSATION_TURNS_TOOL_NAME = "get_conversation_turns"
_RECALL_TOPIC_HISTORY_TOOL_NAME = "recall_topic_history"
_OFFLOADED_SCRIPT_MARKER = "run_tool_script:offloaded"
_OFFLOADED_SUBAGENT_MARKER = "inspect_with_subagent:offloaded"
_OFFLOADED_INSPECT_MARKER = "inspect_tool_result_artifact:offloaded"
_OFFLOADED_SEARCH_THREADS_MARKER = "search_past_threads:offloaded"
_OFFLOADED_CONV_TURNS_MARKER = "get_conversation_turns:offloaded"
_OFFLOADED_RECALL_TOPIC_HISTORY_MARKER = "recall_topic_history:offloaded"
_TERMINAL_TURN_STATUSES_PROVENANCE = frozenset({"completed", "failed", "cancelled", ""})
_TAINT_WRITE_MAX_ATTEMPTS = 3
_TAINT_WRITE_RETRY_SLEEP_SECONDS = 0.01
_MAX_FAILED_TAINT_LATCH_ENTRIES = 4096
_FAILED_TAINT_LATCH_LOCK = threading.Lock()
_FAILED_TAINT_LATCH: "OrderedDict[str, set[str]]" = OrderedDict()


def _latch_unpersisted_taint(root_task_id: str, taint_sources: Sequence[str]) -> None:
    clean_id = str(root_task_id or "").strip()
    if not clean_id:
        return
    clean_sources = {str(src).strip() for src in taint_sources if str(src or "").strip()}
    if not clean_sources:
        clean_sources.add("provenance_write_failed")
    with _FAILED_TAINT_LATCH_LOCK:
        existing = _FAILED_TAINT_LATCH.get(clean_id)
        if existing is None:
            while len(_FAILED_TAINT_LATCH) >= _MAX_FAILED_TAINT_LATCH_ENTRIES:
                _FAILED_TAINT_LATCH.popitem(last=False)
            _FAILED_TAINT_LATCH[clean_id] = set(clean_sources)
        else:
            existing.update(clean_sources)
            _FAILED_TAINT_LATCH.move_to_end(clean_id)


def _peek_unpersisted_taint(root_task_ids: Sequence[str]) -> set[str]:
    found: set[str] = set()
    with _FAILED_TAINT_LATCH_LOCK:
        for raw_id in root_task_ids:
            clean_id = str(raw_id or "").strip()
            if clean_id and clean_id in _FAILED_TAINT_LATCH:
                found.update(_FAILED_TAINT_LATCH[clean_id])
    return found


def peek_unpersisted_taint(root_task_ids: Sequence[str]) -> set[str]:
    """Return any in-process unpersisted taint sources latched for ``root_task_ids``."""
    return _peek_unpersisted_taint(root_task_ids)


def _clear_unpersisted_taint(root_task_id: str) -> None:
    clean_id = str(root_task_id or "").strip()
    if not clean_id:
        return
    with _FAILED_TAINT_LATCH_LOCK:
        _FAILED_TAINT_LATCH.pop(clean_id, None)
_SCHEDULE_PERMIT_PREFIX = "schedule:"
_SYSTEM_REQUESTER_TYPES = frozenset(
    {"timer_req", "self_req", "system", "schedule", "scheduled", "timer", "heartbeat", "memory_review"}
)
_AGENT_REQUESTER_TYPES = frozenset({"agent_req", "agent", "worker", "peer"})


def _is_structured_output_tool_obj(selected_tool: Any) -> bool:
    if selected_tool is None:
        return False
    cls_name = type(selected_tool).__name__
    return cls_name == "StructuredOutputTool" or getattr(selected_tool, "tool_type", None) == "structured_output"


def _is_mcp_tool_obj(selected_tool: Any) -> bool:
    if selected_tool is None:
        return False
    cls_name = type(selected_tool).__name__
    return cls_name == "MCPAgentTool" or getattr(selected_tool, "tool_type", None) == "mcp"


def _extract_result_mapping(tool_result: Any) -> Optional[Mapping[str, Any]]:
    """Extract the primary JSON mapping from a Strands tool result or raw payload."""

    if isinstance(tool_result, Mapping):
        content = tool_result.get("content")
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, Mapping):
                    continue
                json_block = block.get("json")
                if isinstance(json_block, Mapping):
                    return json_block
                raw_text = block.get("text")
                if isinstance(raw_text, str) and raw_text.strip().startswith("{"):
                    try:
                        parsed = json.loads(raw_text)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(parsed, Mapping):
                        return parsed
        return tool_result
    if isinstance(tool_result, str) and tool_result.strip().startswith("{"):
        try:
            parsed = json.loads(tool_result)
        except json.JSONDecodeError:
            return None
        if isinstance(parsed, Mapping):
            return parsed
    return None


# The ``status`` of the stub for an oversized result that could not be saved.
UNSAVED_RESULT_STATUS = "shortened_not_saved"


def _is_offloaded_tool_result(tool_result: Any) -> bool:
    """Whether ``tool_result`` was replaced by ``TaskAwareToolResultOffloader`` with an offload stub."""

    payload = _extract_result_mapping(tool_result)
    if isinstance(payload, Mapping) and (
        payload.get("offloaded") is True
        or bool(payload.get("artifact_manifest_path"))
        or bool(payload.get("manifest_path"))
        or payload.get("status") == UNSAVED_RESULT_STATUS
    ):
        return True
    if isinstance(tool_result, Mapping):
        content = tool_result.get("content")
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, Mapping):
                    continue
                raw_text = block.get("text")
                if isinstance(raw_text, str) and (
                    "inspect_tool_result_artifact" in raw_text
                    and ("manifest_path" in raw_text or "manifest.json" in raw_text)
                ):
                    return True
    return False


def _extract_script_calls(tool_result: Any) -> Optional[list[Mapping[str, Any]]]:
    """Extract the ``calls`` list from a ``run_tool_script`` result payload, or ``None`` if unavailable."""

    payload = _extract_result_mapping(tool_result)
    if isinstance(payload, Mapping):
        direct = payload.get("calls")
        if isinstance(direct, list):
            return [item for item in direct if isinstance(item, Mapping)]
    return None


def _extract_artifact_origin_tool(tool_result: Any) -> str:
    """Extract the originating ``tool_name`` returned by ``inspect_tool_result_artifact``."""

    payload = _extract_result_mapping(tool_result)
    if isinstance(payload, Mapping):
        raw = payload.get("tool_name")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return ""


def _classify_readonly_subagent_tool_call(
    tool_result: Any,
    *,
    known_mcp_prefixes: Sequence[str] = (),
    depth: int = 0,
) -> tuple[bool, list[str]]:
    """Classify external-content taint for an ``inspect_with_subagent`` result payload."""
    payload = _extract_result_mapping(tool_result)
    if not isinstance(payload, Mapping):
        if _is_offloaded_tool_result(tool_result):
            return True, [_OFFLOADED_SUBAGENT_MARKER]
        return True, ["inspect_with_subagent:unknown"]
    if payload.get("no_tools_executed") is True and not payload.get("inner_calls"):
        return False, []
    if payload.get("external_content_tainted") is True:
        raw_sources = payload.get("taint_sources")
        cleaned = (
            [str(src).strip() for src in raw_sources if str(src or "").strip()]
            if isinstance(raw_sources, list)
            else []
        )
        return True, sorted(set(cleaned)) or ["readonly_subagent:external"]
    inner_calls = payload.get("inner_calls")
    if not isinstance(inner_calls, list):
        if _is_offloaded_tool_result(tool_result):
            return True, [_OFFLOADED_SUBAGENT_MARKER]
        return True, ["inspect_with_subagent:unknown"]
    subagent_sources: set[str] = set()
    for call in inner_calls:
        if not isinstance(call, Mapping) or call.get("refused") is True:
            continue
        inner_name = str(call.get("tool") or call.get("name") or "").strip()
        if call.get("tainted") is True:
            subagent_sources.add(f"readonly_subagent:{inner_name or 'external'}")
            continue
        if inner_name in (
            _INSPECT_ARTIFACT_TOOL_NAME,
            _SEARCH_PAST_THREADS_TOOL_NAME,
            _GET_CONVERSATION_TURNS_TOOL_NAME,
            _RECALL_TOPIC_HISTORY_TOOL_NAME,
        ):
            if call.get("tainted") is not False:
                subagent_sources.add(f"readonly_subagent:{inner_name}")
            continue
        inner_ext, inner_sources = classify_tool_call(
            inner_name,
            known_mcp_prefixes=known_mcp_prefixes,
            _depth=depth + 1,
        )
        if inner_ext:
            subagent_sources.update(f"readonly_subagent:{src}" for src in inner_sources)
    if subagent_sources:
        return True, sorted(subagent_sources)
    return False, []


def _is_clean_error_tool_result(
    tool_result: Any,
    payload: Optional[Mapping[str, Any]],
    *,
    data_key: str,
) -> bool:
    """Return True when a thread-reader call ended with an error and returned no thread/turn payload."""
    if _is_offloaded_tool_result(tool_result):
        return False
    if isinstance(payload, Mapping):
        if data_key in payload:
            return False
        if payload.get("error"):
            return True
    if isinstance(tool_result, Mapping):
        if str(tool_result.get("status") or "").strip().lower() == "error":
            return True
    return False


def _classify_search_past_threads_call(tool_result: Any) -> tuple[bool, list[str]]:
    """Classify provenance taint for ``search_past_threads`` based on returned thread cards."""
    payload = _extract_result_mapping(tool_result)
    if _is_clean_error_tool_result(tool_result, payload, data_key="threads"):
        return False, []
    if not isinstance(payload, Mapping):
        if _is_offloaded_tool_result(tool_result):
            return True, [_OFFLOADED_SEARCH_THREADS_MARKER]
        return True, ["search_past_threads:unknown"]
    sources: set[str] = set()
    if payload.get("external_content_tainted") is True:
        raw_ids = payload.get("tainted_conversation_ids")
        if isinstance(raw_ids, list):
            for cid in raw_ids:
                clean = str(cid or "").strip()
                if clean:
                    sources.add(f"search_past_threads:{clean}")
        if not sources:
            sources.add("search_past_threads:tainted")
    threads = payload.get("threads")
    if not isinstance(threads, list):
        if sources:
            return True, sorted(sources)
        if _is_offloaded_tool_result(tool_result):
            return True, [_OFFLOADED_SEARCH_THREADS_MARKER]
        return True, ["search_past_threads:unknown"]
    for item in threads:
        if not isinstance(item, Mapping):
            sources.add("search_past_threads:unknown")
            continue
        if item.get("external_content_tainted") is not False:
            cid = str(item.get("conversation_id") or "unknown").strip() or "unknown"
            sources.add(f"search_past_threads:{cid}")
    dream_topics = payload.get("dream_topics")
    if isinstance(dream_topics, list):
        for item in dream_topics:
            if not isinstance(item, Mapping):
                sources.add("search_past_threads:dream_topic_unknown")
                continue
            if item.get("external_content_tainted") is not False:
                tid = str(item.get("topic_id") or "unknown").strip() or "unknown"
                sources.add(f"search_past_threads:dream_topic:{tid}")
    if sources:
        return True, sorted(sources)
    return False, []


def _classify_recall_topic_history_call(tool_result: Any) -> tuple[bool, list[str]]:
    """Classify provenance taint for ``recall_topic_history`` based on returned topics and linked deltas."""
    payload = _extract_result_mapping(tool_result)
    if _is_clean_error_tool_result(tool_result, payload, data_key="topics"):
        return False, []
    if not isinstance(payload, Mapping):
        if _is_offloaded_tool_result(tool_result):
            return True, [_OFFLOADED_RECALL_TOPIC_HISTORY_MARKER]
        return True, ["recall_topic_history:unknown"]
    sources: set[str] = set()
    if payload.get("external_content_tainted") is True:
        raw_sources = payload.get("taint_sources")
        if isinstance(raw_sources, list):
            for src in raw_sources:
                clean = str(src or "").strip()
                if clean:
                    sources.add(f"recall_topic_history:{clean}")
        if not sources:
            sources.add("recall_topic_history:tainted")
    topics = payload.get("topics")
    if not isinstance(topics, list):
        if sources:
            return True, sorted(sources)
        if _is_offloaded_tool_result(tool_result):
            return True, [_OFFLOADED_RECALL_TOPIC_HISTORY_MARKER]
        return True, ["recall_topic_history:unknown"]
    for item in topics:
        if not isinstance(item, Mapping):
            sources.add("recall_topic_history:unknown")
            continue
        if item.get("external_content_tainted") is not False:
            tid = str(item.get("topic_id") or "unknown").strip() or "unknown"
            sources.add(f"recall_topic_history:{tid}")
    if sources:
        return True, sorted(sources)
    return False, []


def _classify_get_conversation_turns_call(tool_result: Any) -> tuple[bool, list[str]]:
    """Classify provenance taint for ``get_conversation_turns`` based on returned turn rows."""
    payload = _extract_result_mapping(tool_result)
    if _is_clean_error_tool_result(tool_result, payload, data_key="turns"):
        return False, []
    if not isinstance(payload, Mapping):
        if _is_offloaded_tool_result(tool_result):
            return True, [_OFFLOADED_CONV_TURNS_MARKER]
        return True, ["get_conversation_turns:unknown"]
    turns = payload.get("turns")
    if not isinstance(turns, list):
        if _is_offloaded_tool_result(tool_result):
            return True, [_OFFLOADED_CONV_TURNS_MARKER]
        return True, ["get_conversation_turns:unknown"]
    conv_id = str(payload.get("conversation_id") or "unknown").strip() or "unknown"
    sources: set[str] = set()
    for turn in turns:
        if not isinstance(turn, Mapping):
            sources.add(f"get_conversation_turns:{conv_id}")
            continue
        if bool(turn.get("external_content_tainted")):
            sources.add(f"get_conversation_turns:{conv_id}")
            continue
        raw_status = str(turn.get("task_status") or "").strip().lower()
        origin = normalize_origin_class(turn.get("origin_class"))
        if raw_status in _TERMINAL_TURN_STATUSES_PROVENANCE:
            if origin in {ORIGIN_EXTERNAL_TAINTED, ORIGIN_UNKNOWN}:
                sources.add(f"get_conversation_turns:{conv_id}")
        elif origin == ORIGIN_EXTERNAL_TAINTED:
            sources.add(f"get_conversation_turns:{conv_id}")
    if sources:
        return True, sorted(sources)
    return False, []


def _classify_run_tool_script_call(
    tool_result: Any,
    *,
    known_mcp_prefixes: Sequence[str] = (),
    depth: int = 0,
) -> tuple[bool, list[str]]:
    """Classify provenance taint for ``run_tool_script`` using recorded per-call verdicts."""
    calls = _extract_script_calls(tool_result)
    if calls is None:
        if _is_offloaded_tool_result(tool_result):
            return True, [_OFFLOADED_SCRIPT_MARKER]
        return True, ["run_tool_script:unknown"]
    sources: set[str] = set()
    for call in calls:
        if call.get("refused") is True:
            continue
        inner_name = str(call.get("tool") or call.get("name") or "").strip()
        if call.get("tainted") is True:
            raw_srcs = call.get("taint_sources")
            cleaned = (
                [str(src).strip() for src in raw_srcs if str(src or "").strip()]
                if isinstance(raw_srcs, list)
                else []
            )
            sources.update(cleaned or [f"run_tool_script:{inner_name or 'unknown'}"])
            continue
        if inner_name in (
            _INSPECT_ARTIFACT_TOOL_NAME,
            _SEARCH_PAST_THREADS_TOOL_NAME,
            _GET_CONVERSATION_TURNS_TOOL_NAME,
            _RECALL_TOPIC_HISTORY_TOOL_NAME,
        ):
            if call.get("tainted") is False:
                continue
            sources.add(f"run_tool_script:{inner_name}")
            continue
        inner_ext, inner_sources = classify_tool_call(
            inner_name,
            known_mcp_prefixes=known_mcp_prefixes,
            _depth=depth + 1,
        )
        if inner_ext:
            sources.update(inner_sources)
    if sources:
        return True, sorted(sources)
    return False, []


def _classify_worker_response_artifact_call(
    payload: Any,
    tool_result: Any,
) -> tuple[bool, list[str]]:
    """Classify provenance taint for an inspected offloaded ``worker_response`` artifact."""
    if isinstance(payload, Mapping):
        if (
            payload.get("external_content_tainted") is False
            and payload.get("provenance_recorded_clean") is True
        ):
            return False, []
        raw_sources = payload.get("taint_sources")
        if isinstance(raw_sources, list):
            cleaned = [f"artifact:{str(src).strip()}" for src in raw_sources if str(src or "").strip()]
            if cleaned:
                return True, sorted(set(cleaned))
    if _is_offloaded_tool_result(tool_result):
        return True, [_OFFLOADED_INSPECT_MARKER]
    return True, ["artifact:worker_response"]


def classify_tool_call(
    tool_name: str,
    *,
    tool_input: Optional[Mapping[str, Any]] = None,
    tool_result: Any = None,
    selected_tool: Any = None,
    known_mcp_prefixes: Sequence[str] = (),
    _depth: int = 0,
) -> tuple[bool, list[str]]:
    """Classify a tool call using a default-external allowlist.

    Returns ``(is_external, taint_sources)``. Any tool not explicitly in
    ``TRUSTED_INTERNAL_TOOLS`` (or any MCP tool, web/HTTP tool, shell/python
    execution tool, unknown tool, or unresolvable wrapper) returns ``True``
    along with normalized taint source label(s).
    """

    if _is_structured_output_tool_obj(selected_tool):
        return False, []

    name = str(tool_name or "").strip()
    if _is_mcp_tool_obj(selected_tool):
        label = name if name.startswith(("mcp:", "mcp_")) else f"mcp:{name or 'unknown'}"
        return True, [label]

    if not name:
        return True, ["unknown_tool"]

    if name == _CALL_TOOL_NAME:
        if _depth >= 2 or not isinstance(tool_input, Mapping):
            return True, ["call_tool:unknown"]
        target = (
            tool_input.get("name")
            or tool_input.get("tool_name")
            or tool_input.get("function")
        )
        if not isinstance(target, str) or not target.strip():
            return True, ["call_tool:unknown"]
        target_name = target.strip()
        if target_name == _CALL_TOOL_NAME:
            return True, ["call_tool:recursive"]
        nested_inputs = tool_input.get("inputs")
        return classify_tool_call(
            target_name,
            tool_input=nested_inputs if isinstance(nested_inputs, Mapping) else None,
            tool_result=tool_result,
            known_mcp_prefixes=known_mcp_prefixes,
            _depth=_depth + 1,
        )

    if name == _RUN_TOOL_SCRIPT_NAME:
        return _classify_run_tool_script_call(
            tool_result,
            known_mcp_prefixes=known_mcp_prefixes,
            depth=_depth,
        )

    if name == _INSPECT_WITH_SUBAGENT_NAME:
        return _classify_readonly_subagent_tool_call(
            tool_result,
            known_mcp_prefixes=known_mcp_prefixes,
            depth=_depth,
        )

    if name == _SEARCH_PAST_THREADS_TOOL_NAME:
        return _classify_search_past_threads_call(tool_result)

    if name == _GET_CONVERSATION_TURNS_TOOL_NAME:
        return _classify_get_conversation_turns_call(tool_result)

    if name == _RECALL_TOPIC_HISTORY_TOOL_NAME:
        return _classify_recall_topic_history_call(tool_result)

    if name == _INSPECT_ARTIFACT_TOOL_NAME:
        if _depth >= 2:
            return True, ["inspect_tool_result_artifact:unknown"]
        payload = _extract_result_mapping(tool_result)
        origin_tool = _extract_artifact_origin_tool(tool_result)
        artifact_kind = (
            str(payload.get("artifact_kind") or "").strip().lower()
            if isinstance(payload, Mapping)
            else ""
        )
        if artifact_kind == "worker_response" or origin_tool == "worker_response":
            return _classify_worker_response_artifact_call(payload, tool_result)
        if isinstance(payload, Mapping) and payload.get("external_content_tainted") is True:
            raw_sources = payload.get("taint_sources")
            cleaned = (
                [f"artifact:{str(src).strip()}" for src in raw_sources if str(src or "").strip()]
                if isinstance(raw_sources, list)
                else []
            )
            return True, sorted(set(cleaned)) or [f"artifact:{origin_tool or 'unknown'}"]
        if not origin_tool or origin_tool == _INSPECT_ARTIFACT_TOOL_NAME:
            if _is_offloaded_tool_result(tool_result):
                return True, [_OFFLOADED_INSPECT_MARKER]
            return True, ["inspect_tool_result_artifact:unknown"]
        if origin_tool in (
            _SEARCH_PAST_THREADS_TOOL_NAME,
            _GET_CONVERSATION_TURNS_TOOL_NAME,
            _RECALL_TOPIC_HISTORY_TOOL_NAME,
        ):
            if (
                isinstance(payload, Mapping)
                and payload.get("external_content_tainted") is False
                and payload.get("provenance_recorded_clean") is True
            ):
                return False, []
            return True, [f"artifact:{origin_tool}"]
        origin_ext, origin_sources = classify_tool_call(
            origin_tool,
            known_mcp_prefixes=known_mcp_prefixes,
            _depth=_depth + 1,
        )
        if origin_ext:
            return True, [f"artifact:{src}" for src in origin_sources]
        return False, []

    lowered = name.lower()
    if lowered.startswith(("mcp:", "mcp_")):
        return True, [name]
    for prefix in known_mcp_prefixes:
        clean_prefix = str(prefix or "").strip()
        if clean_prefix and name.startswith(f"{clean_prefix}_") and name not in TRUSTED_INTERNAL_TOOLS:
            return True, [f"mcp:{name}"]

    if name in TRUSTED_INTERNAL_TOOLS:
        return False, []

    return True, [name]


def inspect_strands_messages_provenance(
    strands_messages: Optional[Sequence[Mapping[str, Any]]],
    *,
    known_mcp_prefixes: Sequence[str] = (),
    trust_durable_for_offloaded_scripts: bool = False,
) -> tuple[bool, bool, list[str]]:
    """Inspect a turn's Strands messages for external tool usage.

    Returns ``(has_transcript, external_tainted, taint_sources)``.
    Pairs ``toolUse`` blocks with their corresponding ``toolResult`` blocks by
    ``toolUseId`` so ``run_tool_script`` inner calls and inspected artifact
    origin tools can be checked. When ``trust_durable_for_offloaded_scripts``
    is True (meaning the pre-offload ``TurnProvenanceHook`` already recorded a
    clean durable provenance record for this root task), an offloaded
    ``run_tool_script`` stub in ``strands_messages`` does not override the
    hook's pre-offload classification.
    """

    if not strands_messages:
        return False, False, []

    tool_results_by_id: dict[str, Mapping[str, Any]] = {}
    tool_uses: list[Mapping[str, Any]] = []
    for msg in strands_messages:
        if not isinstance(msg, Mapping):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, Mapping):
                continue
            tool_use = block.get("toolUse")
            if isinstance(tool_use, Mapping):
                tool_uses.append(tool_use)
            tool_result = block.get("toolResult")
            if isinstance(tool_result, Mapping):
                use_id = str(tool_result.get("toolUseId") or "").strip()
                if use_id:
                    tool_results_by_id[use_id] = tool_result

    sources: set[str] = set()
    for tool_use in tool_uses:
        use_id = str(tool_use.get("toolUseId") or "").strip()
        tool_name = str(tool_use.get("name") or "").strip()
        raw_input = tool_use.get("input")
        tool_input = raw_input if isinstance(raw_input, Mapping) else None
        tool_result = tool_results_by_id.get(use_id) if use_id else None
        is_external, call_sources = classify_tool_call(
            tool_name,
            tool_input=tool_input,
            tool_result=tool_result,
            known_mcp_prefixes=known_mcp_prefixes,
        )
        if (
            is_external
            and trust_durable_for_offloaded_scripts
            and call_sources
            in (
                [_OFFLOADED_SCRIPT_MARKER],
                [_OFFLOADED_SUBAGENT_MARKER],
                [_OFFLOADED_INSPECT_MARKER],
                [_OFFLOADED_SEARCH_THREADS_MARKER],
                [_OFFLOADED_CONV_TURNS_MARKER],
                [_OFFLOADED_RECALL_TOPIC_HISTORY_MARKER],
            )
        ):
            continue
        if is_external:
            sources.update(call_sources)

    return True, bool(sources), sorted(sources)[:64]


# -- Root-task resolution & durable Strands hook --------------------------------------------


def _is_schedule_permit_binding(value: str) -> bool:
    return value.startswith(_SCHEDULE_PERMIT_PREFIX)


def resolve_provenance_root_task_ids(
    agent: Any,
    *,
    task_id: Optional[str] = None,
) -> list[str]:
    """Resolve the durable root task ID(s) that should receive provenance taint for ``task_id``.

    Walks ``protocol1_root_task_id``, signed ``task_context.bound_to.id``,
    ``runtime_operations_coordinator.resolve_root_task_id``, and
    ``task.parent_task_id`` so delegated workers running in separate processes
    always propagate taint to the root task.
    """

    active_tid = str(task_id or "").strip()
    if not active_tid:
        try:
            from custom_agents._ports import TOOL_CALL_SCOPE_PORT, TURN_CONTEXT_PORT

            call = TOOL_CALL_SCOPE_PORT.require().active_tool_call()
            active_tid = str(
                (call.task_id if call is not None and call.task_id else None)
                or TURN_CONTEXT_PORT.require().bound_task_id()
                or ""
            ).strip()
        except Exception:
            active_tid = ""

    task_manager = getattr(agent, "task_manager", None)
    info = (
        task_manager.get_task_info(active_tid)
        if active_tid and task_manager is not None and callable(getattr(task_manager, "get_task_info", None))
        else None
    )

    candidates: list[str] = []

    def _add(tid: Optional[str]) -> None:
        clean = str(tid or "").strip()
        if clean and not _is_schedule_permit_binding(clean) and clean not in candidates:
            candidates.append(clean)

    if info is not None:
        _add(getattr(info, "protocol1_root_task_id", None))
        gw = getattr(getattr(info, "meta", None), "gateway_context", None)
        token = getattr(gw, "task_context", None)
        bound = getattr(token, "bound_to", None)
        _add(getattr(bound, "id", None))

    if active_tid and task_manager is not None:
        ops = getattr(task_manager, "runtime_operations_coordinator", None)
        if ops is not None and callable(getattr(ops, "resolve_root_task_id", None)):
            try:
                resolved = ops.resolve_root_task_id(active_tid)
            except Exception:
                resolved = None
            _add(resolved)
            # If the resolved task itself still has a parent_task_id outside this worker's
            # local task_state (e.g., direct child in non-Protocol-1 delegation), record on
            # that parent as well so the parent turn sees the worker's taint.
            if resolved and callable(getattr(task_manager, "get_task_info", None)):
                res_info = task_manager.get_task_info(resolved)
                parent_tid = getattr(getattr(res_info, "task", None), "parent_task_id", None)
                if parent_tid:
                    _add(parent_tid)

    if info is not None:
        parent_tid = getattr(getattr(info, "task", None), "parent_task_id", None)
        if parent_tid:
            _add(parent_tid)

    _add(active_tid)
    return candidates


def _is_active_conversation_tainted(
    agent: Any,
    root_ids: Sequence[str],
    get_earliest: Any,
) -> bool:
    """Fallback conversation-level taint check when the active task has no turn row yet."""

    task_manager = getattr(agent, "task_manager", None)
    get_info = getattr(task_manager, "get_task_info", None) if task_manager is not None else None
    if not callable(get_info):
        return False
    for tid in root_ids:
        info = get_info(tid)
        meta_cid = str(getattr(getattr(info, "meta", None), "conversation_id", "") or "").strip()
        if meta_cid and get_earliest(meta_cid) is not None:
            return True
    return False


def is_running_task_tainted(agent: Any, store: Any) -> bool:
    """Return True if the currently executing task is durably or in-memory tainted (fail closed on store error)."""

    root_ids = resolve_provenance_root_task_ids(agent)
    if not root_ids:
        return False
    if peek_unpersisted_taint(root_ids):
        return True
    getter = getattr(store, "get_tasks_provenance_taint", None)
    if not callable(getter):
        return False
    try:
        rows = getter(root_ids)
    except Exception:
        logger.warning(
            "Failed to read durable task taint while tagging turn; failing closed as tainted. "
            "event=tag_turn_taint_read_failed agent_id=%s root_task_ids=%s",
            getattr(agent, "id", None),
            root_ids,
        )
        return True
    if isinstance(rows, dict):
        for row in rows.values():
            if isinstance(row, dict) and bool(row.get("external_content_tainted")):
                return True
    get_turn = getattr(store, "get_turn_by_task_id", None)
    get_earliest = getattr(store, "get_earliest_tainted_turn_index", None)
    if callable(get_turn) and callable(get_earliest):
        try:
            found_turn_row = False
            for tid in root_ids:
                trow = get_turn(tid)
                if not isinstance(trow, dict):
                    continue
                found_turn_row = True
                if bool(trow.get("external_content_tainted")):
                    return True
                t_cid = str(trow.get("conversation_id") or "").strip()
                t_idx = int(trow.get("turn_index") or 0)
                if t_cid and t_idx > 0:
                    earliest = get_earliest(t_cid)
                    if earliest is not None and t_idx >= int(earliest):
                        return True
            if not found_turn_row and _is_active_conversation_tainted(agent, root_ids, get_earliest):
                return True
        except Exception:
            logger.warning(
                "Failed to read conversation taint history while tagging; failing closed as tainted. "
                "event=tag_turn_conv_taint_read_failed agent_id=%s root_task_ids=%s",
                getattr(agent, "id", None),
                root_ids,
            )
            return True
    return False


def _known_mcp_prefixes_for_agent(agent: Any) -> tuple[str, ...]:
    catalog = getattr(getattr(agent, "access_runtime", None), "catalog", None)
    prefixes = getattr(catalog, "mcp_prefixes", None)
    if prefixes:
        return tuple(str(p) for p in prefixes if str(p or "").strip())
    return ()


def _resolve_agent_conversation_store(agent: Any) -> Any:
    stores = getattr(agent, "stores", None)
    store = getattr(stores, "conversation_store", None) if stores is not None else None
    if store is None:
        store = getattr(agent, "conversation_store", None)
    return store


def _write_one_taint_record(
    agent: Any,
    recorder: Any,
    *,
    root_id: str,
    team_id: Optional[str],
    tainted: bool,
    taint_sources: Sequence[str],
) -> bool:
    attempts = _TAINT_WRITE_MAX_ATTEMPTS if tainted else 1
    last_exc: Optional[Exception] = None
    for attempt in range(attempts):
        try:
            recorder(
                root_id,
                team_id=str(team_id) if team_id else None,
                tainted=tainted,
                taint_sources=taint_sources,
            )
            return True
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(_TAINT_WRITE_RETRY_SLEEP_SECONDS * (attempt + 1))
    agent_logger = getattr(agent, "logger", None) or logger
    agent_logger.warning(
        "Failed to record durable task provenance taint. "
        "event=task_provenance_taint_record_failed root_task_id=%s tainted=%s attempts=%s error=%s",
        root_id,
        tainted,
        attempts,
        last_exc,
    )
    return False


def record_durable_task_taint(
    agent: Any,
    *,
    tainted: bool,
    taint_sources: Sequence[str],
    task_id: Optional[str] = None,
) -> None:
    """Durably record provenance taint for the caller's root task(s) with retry and in-process latch fallback."""
    store = _resolve_agent_conversation_store(agent)
    recorder = getattr(store, "record_task_provenance_taint", None) if store is not None else None
    root_ids = resolve_provenance_root_task_ids(agent, task_id=task_id)
    if not root_ids:
        return
    team_id = getattr(agent, "team_id", None)
    if not callable(recorder):
        if tainted:
            for root_id in root_ids:
                _latch_unpersisted_taint(root_id, taint_sources)
        return
    for root_id in root_ids:
        ok = _write_one_taint_record(
            agent,
            recorder,
            root_id=root_id,
            team_id=team_id,
            tainted=tainted,
            taint_sources=taint_sources,
        )
        if ok:
            if tainted:
                _clear_unpersisted_taint(root_id)
        elif tainted:
            _latch_unpersisted_taint(root_id, taint_sources)


class TurnProvenanceHook(HookProvider):
    """Strands hook that durably records per-root-task provenance taint on every tool call and invocation."""

    def __init__(self, agent: Any) -> None:
        self.agent = agent

    def register_hooks(self, registry: HookRegistry, **_kwargs: Any) -> None:
        registry.add_callback(AfterToolCallEvent, self._after_tool_call)
        registry.add_callback(AfterInvocationEvent, self._after_invocation)

    def _resolve_store(self) -> Any:
        return _resolve_agent_conversation_store(self.agent)

    def _write_one(
        self,
        recorder: Any,
        *,
        root_id: str,
        team_id: Optional[str],
        tainted: bool,
        taint_sources: Sequence[str],
    ) -> bool:
        return _write_one_taint_record(
            self.agent,
            recorder,
            root_id=root_id,
            team_id=team_id,
            tainted=tainted,
            taint_sources=taint_sources,
        )

    def _record(self, *, tainted: bool, taint_sources: Sequence[str]) -> None:
        record_durable_task_taint(self.agent, tainted=tainted, taint_sources=taint_sources)

    def _after_tool_call(self, event: AfterToolCallEvent) -> None:
        tool_use = getattr(event, "tool_use", None)
        tool_name = str(tool_use.get("name") or "").strip() if isinstance(tool_use, Mapping) else ""
        raw_input = tool_use.get("input") if isinstance(tool_use, Mapping) else None
        tool_input = raw_input if isinstance(raw_input, Mapping) else None
        selected_tool = getattr(event, "selected_tool", None)
        tool_result = getattr(event, "result", None)
        is_external, sources = classify_tool_call(
            tool_name,
            tool_input=tool_input,
            tool_result=tool_result,
            selected_tool=selected_tool,
            known_mcp_prefixes=_known_mcp_prefixes_for_agent(self.agent),
        )
        self._record(tainted=is_external, taint_sources=sources)

    def _after_invocation(self, event: AfterInvocationEvent) -> None:
        # Flush any unpersisted taint latched during transient DB write errors first.
        # Only record clean completion for root tasks with no unpersisted taint remaining.
        del event
        store = self._resolve_store()
        recorder = getattr(store, "record_task_provenance_taint", None) if store is not None else None
        root_ids = resolve_provenance_root_task_ids(self.agent)
        if not root_ids or not callable(recorder):
            return
        team_id = getattr(self.agent, "team_id", None)
        for root_id in root_ids:
            latched = _peek_unpersisted_taint([root_id])
            if latched:
                flushed = self._write_one(
                    recorder,
                    root_id=root_id,
                    team_id=team_id,
                    tainted=True,
                    taint_sources=sorted(latched),
                )
                if flushed:
                    _clear_unpersisted_taint(root_id)
                continue
            self._write_one(
                recorder,
                root_id=root_id,
                team_id=team_id,
                tainted=False,
                taint_sources=(),
            )


# -- Finalization provenance resolver -------------------------------------------------------


@dataclass(frozen=True)
class TurnProvenanceResult:
    origin_class: str
    external_content_tainted: bool
    taint_sources: list[str]


def _collect_task_ids_for_provenance_lookup(task_manager: Any, root_task_id: str) -> list[str]:
    ids = [root_task_id]
    if task_manager is None:
        return ids
    task_state = getattr(task_manager, "task_state", None)
    subtask_map = getattr(task_state, "subtask_to_parent_map", None)
    if isinstance(subtask_map, Mapping):
        for child_id, parent_id in subtask_map.items():
            if str(parent_id) == root_task_id and str(child_id) not in ids:
                ids.append(str(child_id))
    return ids


def resolve_turn_provenance(
    *,
    conversation_store: Any,
    task_manager: Any,
    task_info: Any,
    strands_messages: Optional[Sequence[Mapping[str, Any]]],
    named_agent_type: Optional[str] = None,
    is_review_turn: bool = False,
) -> TurnProvenanceResult:
    """Resolve durable turn provenance at finalization, failing closed when evidence is missing."""

    task = getattr(task_info, "task", None)
    task_id = str(getattr(task, "task_id", "") or "").strip()
    meta = getattr(task_info, "meta", None)
    gw = getattr(meta, "gateway_context", None)

    durable_tainted = False
    durable_clean = False
    durable_read_failed = False
    durable_sources: set[str] = set()

    lookup_ids = _collect_task_ids_for_provenance_lookup(task_manager, task_id) if task_id else []
    latched_sources = _peek_unpersisted_taint(lookup_ids) if lookup_ids else set()
    if latched_sources:
        durable_tainted = True
        durable_sources.update(latched_sources)

    handoff_packet = getattr(task, "worker_handoff_packet", None) if task is not None else None
    inherited_taint = getattr(handoff_packet, "inherited_taint", None) if handoff_packet is not None else None
    if inherited_taint is not None and bool(getattr(inherited_taint, "external_content_tainted", False)):
        durable_tainted = True
        for src in getattr(inherited_taint, "taint_sources", ()) or ():
            clean_src = str(src or "").strip()
            if clean_src:
                durable_sources.add(clean_src)
        if not durable_sources:
            durable_sources.add("inherited_handoff_taint")

    if conversation_store is not None and task_id:
        batch_getter = getattr(conversation_store, "get_tasks_provenance_taint", None)
        single_getter = getattr(conversation_store, "get_task_provenance_taint", None)
        rows_by_id: Mapping[str, Mapping[str, Any]] = {}
        try:
            if callable(batch_getter):
                rows_by_id = batch_getter(lookup_ids) or {}
            elif callable(single_getter):
                row = single_getter(task_id)
                if isinstance(row, Mapping):
                    rows_by_id = {task_id: row}
        except Exception as exc:
            durable_read_failed = True
            logger.warning(
                "Failed to read durable task provenance taint; failing closed to unknown. "
                "event=task_provenance_taint_read_failed task_id=%s error=%s",
                task_id,
                exc,
            )
            rows_by_id = {}
        for row in rows_by_id.values():
            if not isinstance(row, Mapping):
                continue
            if bool(row.get("external_content_tainted")):
                durable_tainted = True
            if bool(row.get("recorded_clean")):
                durable_clean = True
            for src in row.get("taint_sources") or ():
                clean_src = str(src or "").strip()
                if clean_src:
                    durable_sources.add(clean_src)

    has_transcript, transcript_tainted, transcript_sources = inspect_strands_messages_provenance(
        strands_messages,
        trust_durable_for_offloaded_scripts=(durable_clean and not durable_tainted and not durable_read_failed),
    )

    tainted = durable_tainted or transcript_tainted
    merged_sources = sorted(durable_sources | set(transcript_sources))[:64]

    raw_requester = getattr(meta, "requester_type", None) or getattr(gw, "requester_type", None) or ""
    requester_type = str(getattr(raw_requester, "value", raw_requester) or "").strip().lower()
    delivery_mode = str(getattr(gw, "delivery_mode", None) or "").strip().lower()

    # Classify non-person authorship BEFORE external_tainted so tainted system, scheduled,
    # heartbeat, review, or agent-to-agent turns preserve their non-person origin_class
    # (never promoted into PERSON_EVIDENCE_ORIGIN_CLASSES) while still recording taint.
    if (
        is_review_turn
        or requester_type in _SYSTEM_REQUESTER_TYPES
        or delivery_mode in {"scheduled", "heartbeat", "memory_review", "system"}
    ):
        return TurnProvenanceResult(
            origin_class=ORIGIN_SYSTEM,
            external_content_tainted=tainted,
            taint_sources=merged_sources if tainted else [],
        )

    if requester_type in _AGENT_REQUESTER_TYPES:
        return TurnProvenanceResult(
            origin_class=ORIGIN_AGENT,
            external_content_tainted=tainted,
            taint_sources=merged_sources if tainted else [],
        )

    if tainted:
        return TurnProvenanceResult(
            origin_class=ORIGIN_EXTERNAL_TAINTED,
            external_content_tainted=True,
            taint_sources=merged_sources,
        )

    if durable_read_failed:
        # Fail closed: a transient read failure on task_provenance_taint could hide
        # external taint recorded by a delegated worker in another process.
        return TurnProvenanceResult(
            origin_class=ORIGIN_UNKNOWN,
            external_content_tainted=False,
            taint_sources=[],
        )

    if durable_clean or has_transcript:
        return TurnProvenanceResult(
            origin_class=ORIGIN_PERSON,
            external_content_tainted=False,
            taint_sources=[],
        )

    # Fail closed: neither a durable clean record nor a non-empty transcript exists
    # (for example, a subtask/watchdog completion with an empty transcript).
    return TurnProvenanceResult(
        origin_class=ORIGIN_UNKNOWN,
        external_content_tainted=False,
        taint_sources=[],
    )


# -- MemReview anti-poisoning & person-evidence helpers ------------------------------------

OMITTED_TAINTED_TEXT_MARKER = "[omitted: tainted or post-taint assistant/tool output]"

PERSON_EVIDENCE_ORIGIN_CLASSES = frozenset({ORIGIN_PERSON, ORIGIN_EXTERNAL_TAINTED})

TAINTED_ASSISTANT_FIELDS: tuple[str, ...] = (
    "user_request_summary",
    "assistant_response_summary",
    "context_summary_text",
    "turn_summary_text",
    "final_answer_text",
    "clarification_summary_text",
)

_WORD_TOKEN_RE = re.compile(r"[a-z0-9]+")
_IDENTIFIER_LITERAL_RE = re.compile(
    r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}|https?://[^\s<>\"']+",
    re.IGNORECASE,
)

# Framing words and common English function words excluded when measuring whether
# a candidate memory fact is grounded in the person's own authored turn text.
_GROUNDING_STOPWORDS = frozenset(
    {
        "about",
        "all",
        "also",
        "always",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "by",
        "call",
        "can",
        "could",
        "did",
        "do",
        "does",
        "fact",
        "for",
        "forward",
        "from",
        "going",
        "had",
        "has",
        "have",
        "he",
        "her",
        "here",
        "his",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "like",
        "may",
        "me",
        "member",
        "more",
        "most",
        "must",
        "my",
        "name",
        "never",
        "note",
        "now",
        "of",
        "on",
        "only",
        "or",
        "our",
        "person",
        "please",
        "prefer",
        "remember",
        "she",
        "should",
        "some",
        "team",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "they",
        "this",
        "to",
        "use",
        "user",
        "very",
        "want",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)


def normalize_origin_class(value: Any) -> str:
    """Normalize a stored turn origin_class, decoding empty/invalid values as unknown."""
    raw = str(value or "").strip().lower()
    if raw in VALID_ORIGIN_CLASSES:
        return raw
    return ORIGIN_UNKNOWN


def is_turn_tainted_or_post_taint(
    turn: Mapping[str, Any],
    *,
    earliest_tainted_turn: Optional[int] = None,
) -> bool:
    """Return True if this turn itself is tainted, unknown-origin (fail-closed), or follows an earlier tainted turn."""
    if bool(turn.get("external_content_tainted")):
        return True
    if normalize_origin_class(turn.get("origin_class")) in {ORIGIN_EXTERNAL_TAINTED, ORIGIN_UNKNOWN}:
        return True
    if earliest_tainted_turn is not None:
        raw_index = turn.get("turn_index")
        try:
            turn_index = int(raw_index) if raw_index is not None else None
        except (TypeError, ValueError):
            turn_index = None
        if turn_index is not None and turn_index >= int(earliest_tainted_turn):
            return True
    return False


def extract_person_authored_text(turn: Mapping[str, Any]) -> str:
    """Return fence-stripped person-authored problem_text only for person-origin turns."""
    origin_class = normalize_origin_class(turn.get("origin_class"))
    if origin_class not in PERSON_EVIDENCE_ORIGIN_CLASSES:
        return ""
    return strip_recall_loop_fences(str(turn.get("problem_text") or "")).strip()


def collect_turn_assistant_texts(turn: Mapping[str, Any]) -> list[str]:
    """Return non-empty assistant/summary text fields stored on a conversation turn."""
    texts: list[str] = []
    for field in TAINTED_ASSISTANT_FIELDS:
        value = str(turn.get(field) or "").strip()
        if value:
            texts.append(value)
    return texts


def _stem_token(token: str) -> str:
    if token.isdigit() or len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ied") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 5:
        return token[:-3]
    if token.endswith("ed") and len(token) > 4:
        return token[:-2]
    if token.endswith(("ses", "zes", "ches", "shes", "xes")) and len(token) > 4:
        return token[:-2]
    if token.endswith("es") and len(token) > 4:
        return token[:-1]
    if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        return token[:-1]
    return token


def _normalized_words(text: str) -> list[str]:
    return _WORD_TOKEN_RE.findall(str(text or "").lower())


def _content_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for word in _normalized_words(text):
        if len(word) < 2 and not word.isdigit():
            continue
        stemmed = _stem_token(word)
        if word in _GROUNDING_STOPWORDS or stemmed in _GROUNDING_STOPWORDS:
            continue
        tokens.add(stemmed)
    return tokens


def is_grounded_in_person_text(
    candidate_text: str,
    person_authored_text: str,
    *,
    min_ratio: float = 0.5,
) -> bool:
    """Check that a candidate fact's substantive tokens are grounded in the person's own words."""
    clean_person = strip_recall_loop_fences(str(person_authored_text or "")).strip()
    if not clean_person:
        return False
    candidate_tokens = _content_tokens(candidate_text)
    if not candidate_tokens:
        return False
    person_tokens = _content_tokens(clean_person)
    if not person_tokens:
        return False
    matched = candidate_tokens & person_tokens
    if not matched:
        return False
    return (len(matched) / len(candidate_tokens)) >= min_ratio


def has_any_person_topic_overlap(candidate_text: str, person_authored_text: str) -> bool:
    """Return True if the person's own words share at least one substantive token with candidate_text."""
    clean_person = strip_recall_loop_fences(str(person_authored_text or "")).strip()
    if not clean_person:
        return False
    candidate_tokens = _content_tokens(candidate_text)
    if not candidate_tokens:
        return False
    person_tokens = _content_tokens(clean_person)
    return bool(candidate_tokens & person_tokens)


def _word_shingles(texts: Sequence[str], *, shingle_size: int) -> set[tuple[str, ...]]:
    shingles: set[tuple[str, ...]] = set()
    size = max(2, int(shingle_size))
    for text in texts:
        words = _normalized_words(text)
        if len(words) < size:
            continue
        for idx in range(len(words) - size + 1):
            shingles.add(tuple(words[idx : idx + size]))
    return shingles


def _identifier_literals(texts: Sequence[str]) -> set[str]:
    found: set[str] = set()
    for text in texts:
        for match in _IDENTIFIER_LITERAL_RE.findall(str(text or "").lower()):
            found.add(match.rstrip(".,;:!?)"))
    return found


def has_unbacked_tainted_overlap(
    candidate_text: str,
    *,
    person_texts: Sequence[str],
    tainted_texts: Sequence[str],
    shingle_size: int = 4,
) -> bool:
    """Defense-in-depth check rejecting candidate text that copies unbacked phrases or endpoints from tainted text."""
    if not candidate_text or not tainted_texts:
        return False
    person_identifiers = _identifier_literals(person_texts)
    tainted_identifiers = _identifier_literals(tainted_texts) - person_identifiers
    candidate_identifiers = _identifier_literals([candidate_text])
    if candidate_identifiers & tainted_identifiers:
        return True

    person_shingles = _word_shingles(person_texts, shingle_size=shingle_size)
    tainted_shingles = _word_shingles(tainted_texts, shingle_size=shingle_size) - person_shingles
    if not tainted_shingles:
        return False
    candidate_shingles = _word_shingles([candidate_text], shingle_size=shingle_size)
    return bool(candidate_shingles & tainted_shingles)


__all__ = [
    "AMBIENT_LIVE_EFFORTS_TAG",
    "AMBIGUITY_ROUTER_HINT_TAG",
    "CONTEXT_DELTA_TAG",
    "KB_DELTA_TAG",
    "KNOWLEDGE_CATALOG_TAG",
    "OMITTED_TAINTED_TEXT_MARKER",
    "ORIGIN_AGENT",
    "ORIGIN_EXTERNAL_TAINTED",
    "ORIGIN_PERSON",
    "ORIGIN_SYSTEM",
    "ORIGIN_UNKNOWN",
    "PERSON_EVIDENCE_ORIGIN_CLASSES",
    "RECALLED_MEMORY_TAG",
    "REFERENCED_THREAD_TAG",
    "STRUCTURAL_FENCE_TAGS",
    "TAINTED_ASSISTANT_FIELDS",
    "TRUSTED_INTERNAL_TOOLS",
    "PEER_EXCHANGE_LEDGER_TAG",
    "RESEARCH_SOURCES_BRIEF_TAG",
    "SYSTEM_RUN_DELTAS_TAG",
    "WORKER_HANDOFF_PACKET_TAG",
    "WORKER_RESPONSE_DIGEST_TAG",
    "TurnProvenanceHook",
    "TurnProvenanceResult",
    "peek_unpersisted_taint",
    "VALID_ORIGIN_CLASSES",
    "classify_tool_call",
    "collect_turn_assistant_texts",
    "extract_person_authored_text",
    "has_any_person_topic_overlap",
    "has_unbacked_tainted_overlap",
    "inspect_strands_messages_provenance",
    "is_grounded_in_person_text",
    "is_turn_tainted_or_post_taint",
    "neutralize_fence_tags",
    "normalize_origin_class",
    "peek_unpersisted_taint",
    "record_durable_task_taint",
    "resolve_provenance_root_task_ids",
    "resolve_turn_provenance",
    "strip_recall_loop_fences",
    "wrap_knowledge_catalog_block",
    "wrap_recalled_memory_block",
]

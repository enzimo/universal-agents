"""Zero-LLM deterministic structural turn tagging scoped by interaction class.

Extracts exact ``<prefix>:<value>`` structural tags purely from structured runtime
metadata (WorkLedger records/labels, unwrapped tool call inputs/outputs, attachments,
and active Objective/Schedule metadata). Never invokes an LLM and never guesses tags
from unstructured prose.

Interaction-class scoping:
- ``human_lead``: structural tags + semantic tags (``scope_kind='personal'``).
- ``lead_worker``: structural tags on terminal task outcome only (``scope_kind='task'``),
  persisted against the parent task's conversation turn when linked.
- ``worker_peer`` and ``system_automation``: personal tagging skipped completely.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
import logging
import re
from typing import Any, Optional

from access_catalog.catalog import load_catalog
from access_catalog.tool_use_unwrap import unwrap_tool_use
from topic_tags import (
    SCOPE_KIND_PERSONAL,
    SCOPE_KIND_TASK,
    TAG_KIND_STRUCTURAL,
    TopicTagInputError,
    contains_secret_pattern,
    normalize_structural_tag,
)
from ua_kernel.redaction import redact_text

logger = logging.getLogger(__name__)

INTERACTION_CLASS_HUMAN_LEAD = "human_lead"
INTERACTION_CLASS_LEAD_WORKER = "lead_worker"
INTERACTION_CLASS_WORKER_PEER = "worker_peer"
INTERACTION_CLASS_SYSTEM_AUTOMATION = "system_automation"

STRUCTURAL_TAG_SOURCE = "runtime_structural"
DEFAULT_MAX_STRUCTURAL_TAGS = 10

_GITHUB_URL_RE = re.compile(
    r"https?://(?:www\.)?github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)(?:/(pull|issues)/([1-9][0-9]{0,11}))?",
    re.IGNORECASE,
)
# Reserved top-level GitHub routes that are never repository owners.
_RESERVED_GITHUB_FIRST_SEGMENTS: frozenset[str] = frozenset(
    {
        "settings",
        "features",
        "search",
        "orgs",
        "topics",
        "explore",
        "marketplace",
        "sponsors",
        "notifications",
        "pulls",
        "issues",
        "login",
        "signup",
        "about",
        "pricing",
        "enterprise",
        "apps",
    }
)

# Deterministic mapping from access_catalog tool_id -> concise tool:<domain> slug.
# Meta/wrapper/wait tool IDs (fn:tool_loading, fn:tool_scripts, fn:wait, fn:long_wait)
# are intentionally excluded so wrapper calls do not add noisy tool tags.
TOOL_ID_TO_DOMAIN: dict[str, str] = {
    "code:python": "python",
    "code:shell": "shell",
    "fn:access": "access",
    "fn:access_proposals": "access",
    "fn:access_workflows": "access",
    "fn:agent_management": "delegation",
    "fn:calculator": "calculator",
    "fn:capabilities": "access",
    "fn:change_review": "changes",
    "fn:changes": "changes",
    "fn:communication": "communication",
    "fn:conversations": "conversations",
    "fn:custody": "delegation",
    "fn:diagnostics": "telemetry",
    "fn:execution_control": "execution",
    "fn:execution_plan": "plan",
    "fn:files": "files",
    "fn:heartbeat": "heartbeat",
    "fn:knowledge": "knowledge",
    "fn:knowledge_curation": "knowledge",
    "fn:local_context": "artifacts",
    "fn:memory": "memory",
    "fn:memory_read": "memory",
    "fn:memory_review_inspection": "memory",
    "fn:memory_review_maintenance": "memory",
    "fn:model_lookup": "models",
    "fn:objectives": "objective",
    "fn:own_context": "context",
    "fn:publishing": "publishing",
    "fn:readonly_inspection": "inspection",
    "fn:runtime_control": "runtime",
    "fn:runtime_settings": "runtime",
    "fn:runtime_status": "runtime",
    "fn:schedule_kind_defaults": "schedule",
    "fn:schedule_runs": "schedule",
    "fn:schedules": "schedule",
    "fn:shared_work": "work_ledger",
    "fn:skills": "skills",
    "fn:solution_variations": "variations",
    "fn:steering": "steering",
    "fn:task_queue": "queue",
    "fn:team_skill_plans": "skills",
    "fn:telemetry": "telemetry",
    "fn:tool_setup": "setup",
    "fn:web_research": "web",
    "fn:work_ledger": "work_ledger",
    "fn:worker_pools": "delegation",
}

# Fallback prefixes for external/MCP tools that are not static built-in catalog functions.
_EXTERNAL_PREFIX_TOOL_DOMAINS: tuple[tuple[str, str], ...] = (
    ("github_", "github"),
    ("gh_", "github"),
    ("git_", "git"),
    ("web_", "web"),
    ("http_", "web"),
    ("search_web", "web"),
    ("fetch_", "web"),
    ("email_", "email"),
    ("gmail_", "email"),
    ("mail_", "email"),
    ("calendar_", "calendar"),
    ("mcp_", "mcp"),
)

_KNOWLEDGE_TOOL_IDS: frozenset[str] = frozenset({"fn:knowledge", "fn:knowledge_curation"})


@lru_cache(maxsize=1)
def _catalog_function_to_tool_id() -> dict[str, str]:
    catalog = load_catalog()
    return {fn_name.lower(): fn.tool_id for fn_name, fn in catalog.functions.items()}


@dataclass(frozen=True)
class TurnTaggingPolicy:
    """Resolved tagging permissions for one turn's interaction class."""

    allow_structural: bool
    allow_semantic: bool
    scope_kind: Optional[str]


def decide_tagging_policy(
    interaction_class: Any,
    *,
    is_terminal_outcome: bool = True,
) -> TurnTaggingPolicy:
    """Return deterministic tagging permissions for ``interaction_class``."""

    normalized = str(
        getattr(interaction_class, "value", interaction_class) or ""
    ).strip().lower()
    if normalized == INTERACTION_CLASS_HUMAN_LEAD:
        return TurnTaggingPolicy(
            allow_structural=True,
            allow_semantic=True,
            scope_kind=SCOPE_KIND_PERSONAL,
        )
    if normalized == INTERACTION_CLASS_LEAD_WORKER:
        return TurnTaggingPolicy(
            allow_structural=bool(is_terminal_outcome),
            allow_semantic=False,
            scope_kind=SCOPE_KIND_TASK if is_terminal_outcome else None,
        )
    # WORKER_PEER and SYSTEM_AUTOMATION skip personal tagging completely.
    return TurnTaggingPolicy(
        allow_structural=False,
        allow_semantic=False,
        scope_kind=None,
    )


def derive_turn_interaction_class(
    *,
    is_team_lead: Optional[bool],
    named_agent_type: Optional[str],
    task_info: Any,
    is_review_turn: bool = False,
) -> str:
    """Derive a turn's interaction class string without importing context_engine."""

    task = getattr(task_info, "task", None) if task_info is not None else None
    meta = getattr(task_info, "meta", None) if task_info is not None else None
    if getattr(meta, "peer_edge", None) is not None:
        return INTERACTION_CLASS_WORKER_PEER
    if is_review_turn:
        return INTERACTION_CLASS_SYSTEM_AUTOMATION
    gateway_ctx = getattr(meta, "gateway_context", None) if meta is not None else None
    delivery_mode = str(getattr(gateway_ctx, "delivery_mode", None) or "").strip().lower()
    scheduled_job_id = str(getattr(gateway_ctx, "scheduled_job_id", None) or "").strip()
    has_schedule_run = getattr(gateway_ctx, "schedule_run", None) is not None
    req_raw = getattr(meta, "requester_type", None) if meta is not None else None
    req_val = str(getattr(req_raw, "value", req_raw) or "").strip().lower()
    if (
        scheduled_job_id
        or has_schedule_run
        or delivery_mode in {"scheduled", "system", "heartbeat", "memory_review"}
        or req_val in {"timer", "schedule", "system", "heartbeat"}
    ):
        return INTERACTION_CLASS_SYSTEM_AUTOMATION
    parent_tid = getattr(task, "parent_task_id", None) if task is not None else None
    if parent_tid:
        return INTERACTION_CLASS_LEAD_WORKER
    clean_type = str(named_agent_type or "").strip()
    effective_lead = (
        bool(is_team_lead)
        if is_team_lead is not None
        else clean_type in {"TeamArchitect", "TeamLead", ""}
    )
    if effective_lead:
        if getattr(meta, "manager_escalation", None) is not None or req_val == "agent":
            return INTERACTION_CLASS_SYSTEM_AUTOMATION
        return INTERACTION_CLASS_HUMAN_LEAD
    return INTERACTION_CLASS_LEAD_WORKER


def map_tool_name_to_domain(
    tool_name: str,
    *,
    tool_input: Optional[Mapping[str, Any]] = None,
) -> Optional[str]:
    """Map an executed tool name to its deterministic ``tool:<domain>`` domain slug."""

    clean = str(tool_name or "").strip().lower()
    if not clean:
        return None
    if clean == "secure_cli":
        if isinstance(tool_input, Mapping):
            provider = str(tool_input.get("provider") or "").strip().lower()
            if provider and not contains_secret_pattern(provider) and redact_text(provider) == provider:
                return provider
        return None
    catalog_map = _catalog_function_to_tool_id()
    tool_id = catalog_map.get(clean)
    if tool_id is not None:
        return TOOL_ID_TO_DOMAIN.get(tool_id)
    for prefix, domain in _EXTERNAL_PREFIX_TOOL_DOMAINS:
        if clean.startswith(prefix):
            return domain
    if ":" in clean:
        head = clean.split(":", 1)[0].strip()
        if head and head.replace("_", "").replace("-", "").isalnum():
            return head
    return None


def _safe_candidate(prefix: str, value: Any) -> Optional[str]:
    raw_val = str(value or "").strip()
    if not raw_val:
        return None
    if contains_secret_pattern(raw_val) or redact_text(raw_val) != raw_val:
        logger.debug(
            "Dropped structural tag candidate matching secret/redaction pattern. "
            "event=structural_tag_secret_rejected prefix=%s",
            prefix,
        )
        return None
    raw_tag = f"{prefix}:{raw_val}"
    try:
        return normalize_structural_tag(raw_tag)
    except TopicTagInputError:
        logger.debug(
            "Dropped invalid or overlong structural tag candidate. "
            "event=structural_tag_candidate_dropped prefix=%s raw_len=%s",
            prefix,
            len(raw_tag),
        )
        return None


def _extract_github_from_string(text: str, buckets: dict[str, list[str]]) -> None:
    if "github.com/" not in text.lower():
        return
    for match in _GITHUB_URL_RE.finditer(text):
        slug = match.group(1).rstrip(".")
        if slug.endswith(".git"):
            slug = slug[:-4]
        first_segment = slug.split("/", 1)[0].strip().lower()
        if not first_segment or first_segment in _RESERVED_GITHUB_FIRST_SEGMENTS:
            continue
        buckets["repo"].append(slug)
        kind = (match.group(2) or "").lower()
        number = match.group(3) or ""
        if kind == "pull" and number:
            buckets["pr"].append(number)
        elif kind == "issues" and number:
            buckets["issue"].append(number)


def _scan_structured_mapping(
    data: Mapping[str, Any],
    *,
    tool_name: str,
    buckets: dict[str, list[str]],
    depth: int = 0,
) -> None:
    if depth > 4:
        return
    lower_tool = tool_name.lower()
    owner_val = str(data.get("owner") or data.get("repo_owner") or "").strip()
    repo_val = str(data.get("repo") or data.get("repository") or data.get("repo_slug") or "").strip()
    if repo_val:
        if "/" in repo_val:
            buckets["repo"].append(repo_val)
        elif owner_val:
            buckets["repo"].append(f"{owner_val}/{repo_val}")
        else:
            buckets["repo"].append(repo_val)

    for key in ("pr_number", "pull_number", "pull_request_number", "pr"):
        val = data.get(key)
        if val is not None and str(val).strip().lstrip("#").isdigit():
            buckets["pr"].append(str(val).strip().lstrip("#"))

    for key in ("issue_number", "issue"):
        val = data.get(key)
        if val is not None and str(val).strip().lstrip("#").isdigit():
            buckets["issue"].append(str(val).strip().lstrip("#"))

    for key in ("objective_id",):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            buckets["obj"].append(val.strip())

    for key in ("schedule_id", "scheduled_job_id"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            buckets["sched"].append(val.strip())

    tool_id = _catalog_function_to_tool_id().get(lower_tool)
    is_knowledge_tool = (
        tool_id in _KNOWLEDGE_TOOL_IDS
        or lower_tool.startswith(("knowledge_", "kb_"))
        or "kb_topic_path" in data
        or "topic_path" in data
    )
    if is_knowledge_tool:
        for key in ("page", "target_page", "topic_path", "kb_topic_path", "page_path", "path", "slug"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                buckets["kb"].append(val.strip())

    for key in ("target_named_agent_type", "worker_agent_type", "target_agent_type"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            buckets["worker"].append(val.strip())

    for key in ("url", "html_url", "pr_url", "issue_url", "repo_url", "remote_url"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            _extract_github_from_string(val, buckets)

    for key, val in data.items():
        if isinstance(val, Mapping):
            _scan_structured_mapping(val, tool_name=tool_name, buckets=buckets, depth=depth + 1)
        elif isinstance(val, list) and len(val) <= 20:
            for item in val:
                if isinstance(item, Mapping):
                    _scan_structured_mapping(item, tool_name=tool_name, buckets=buckets, depth=depth + 1)


def extract_tool_names_from_strands_messages(
    strands_messages: Sequence[Mapping[str, Any]] | None,
) -> list[str]:
    """Return ordered deduplicated tool names invoked in ``strands_messages`` (unwrapping ``call_tool``)."""

    names: list[str] = []
    seen: set[str] = set()
    for msg in strands_messages or ():
        if not isinstance(msg, Mapping):
            continue
        for block in msg.get("content") or ():
            if not isinstance(block, Mapping):
                continue
            tool_use = block.get("toolUse")
            if not isinstance(tool_use, Mapping):
                continue
            raw_name = str(tool_use.get("name") or "").strip()
            unwrapped = unwrap_tool_use(tool_use)
            effective_name = str(unwrapped.name or raw_name).strip()
            if effective_name and effective_name not in seen:
                seen.add(effective_name)
                names.append(effective_name)
    return names


def extract_structural_turn_tags(
    *,
    task_info: Any = None,
    strands_messages: Sequence[Mapping[str, Any]] | None = None,
    work_ledger_labels: Iterable[Any] = (),
    subtask_response: Any = None,
    extra_worker_agent_type: Optional[str] = None,
    max_tags: int = DEFAULT_MAX_STRUCTURAL_TAGS,
) -> list[str]:
    """Deterministically extract exact structural tags from structured runtime metadata only."""

    buckets: dict[str, list[str]] = {
        "obj": [],
        "sched": [],
        "repo": [],
        "pr": [],
        "issue": [],
        "kb": [],
        "worker": [],
        "tool": [],
    }

    task = getattr(task_info, "task", None) if task_info is not None else None
    meta = getattr(task_info, "meta", None) if task_info is not None else None
    gateway_ctx = getattr(meta, "gateway_context", None) if meta is not None else None

    # 1. Active Objective and Schedule metadata on task/meta/gateway_context.
    for obj_holder in (task, meta, task_info):
        oid = getattr(obj_holder, "objective_id", None) if obj_holder is not None else None
        if isinstance(oid, str) and oid.strip():
            buckets["obj"].append(oid.strip())
    for sched_holder in (meta, gateway_ctx):
        if sched_holder is None:
            continue
        for attr in ("schedule_id", "scheduled_job_id"):
            sid = getattr(sched_holder, attr, None)
            if isinstance(sid, str) and sid.strip():
                buckets["sched"].append(sid.strip())
        schedule_run = getattr(sched_holder, "schedule_run", None)
        if schedule_run is not None:
            sid = (
                schedule_run.get("schedule_id")
                if isinstance(schedule_run, Mapping)
                else getattr(schedule_run, "schedule_id", None)
            )
            if isinstance(sid, str) and sid.strip():
                buckets["sched"].append(sid.strip())

    # 2. Attachments metadata on task / subtask_response.
    for carrier in (task, subtask_response):
        if carrier is None:
            continue
        for att in getattr(carrier, "attachments", None) or ():
            att_meta = getattr(att, "metadata", None) if not isinstance(att, Mapping) else att.get("metadata")
            if isinstance(att_meta, Mapping):
                _scan_structured_mapping(att_meta, tool_name="attachment", buckets=buckets)

    # 3. WorkLedger labels/records (subtask agent types and structured metadata).
    for label in work_ledger_labels or ():
        if isinstance(label, Mapping):
            label_kind = str(label.get("label_kind") or "").strip().lower()
            meta_dict = label.get("metadata")
            if isinstance(meta_dict, Mapping):
                if label_kind == "subtask":
                    target = meta_dict.get("target")
                    if isinstance(target, str) and target.strip():
                        buckets["worker"].append(target.strip())
                _scan_structured_mapping(meta_dict, tool_name="work_ledger", buckets=buckets)
            _scan_structured_mapping(label, tool_name="work_ledger", buckets=buckets)
        else:
            label_kind = str(getattr(label, "label_kind", "") or "").strip().lower()
            meta_dict = getattr(label, "metadata", None)
            if isinstance(meta_dict, Mapping):
                if label_kind == "subtask":
                    target = meta_dict.get("target")
                    if isinstance(target, str) and target.strip():
                        buckets["worker"].append(target.strip())
                _scan_structured_mapping(meta_dict, tool_name="work_ledger", buckets=buckets)

    if extra_worker_agent_type and str(extra_worker_agent_type).strip():
        buckets["worker"].append(str(extra_worker_agent_type).strip())

    # 4. Structured tool call inputs and tool results in strands_messages.
    tool_name_by_use_id: dict[str, str] = {}
    for msg in strands_messages or ():
        if not isinstance(msg, Mapping):
            continue
        for block in msg.get("content") or ():
            if not isinstance(block, Mapping):
                continue
            tool_use = block.get("toolUse")
            if isinstance(tool_use, Mapping):
                raw_name = str(tool_use.get("name") or "").strip()
                raw_input = tool_use.get("input")
                input_map = raw_input if isinstance(raw_input, Mapping) else {}
                unwrapped = unwrap_tool_use(tool_use)
                effective_name = str(unwrapped.name or raw_name).strip()
                use_id = str(tool_use.get("toolUseId") or "").strip()
                if use_id and effective_name:
                    tool_name_by_use_id[use_id] = effective_name
                effective_input = unwrapped.inputs if isinstance(unwrapped.inputs, Mapping) else input_map
                domain = map_tool_name_to_domain(
                    effective_name,
                    tool_input=effective_input if isinstance(effective_input, Mapping) else None,
                )
                if domain:
                    buckets["tool"].append(domain)
                if isinstance(effective_input, Mapping):
                    _scan_structured_mapping(
                        effective_input,
                        tool_name=effective_name,
                        buckets=buckets,
                    )
            tool_result = block.get("toolResult")
            if isinstance(tool_result, Mapping):
                use_id = str(tool_result.get("toolUseId") or "").strip()
                res_tool_name = tool_name_by_use_id.get(use_id, "tool_result")
                for res_block in tool_result.get("content") or ():
                    if not isinstance(res_block, Mapping):
                        continue
                    json_payload = res_block.get("json")
                    if isinstance(json_payload, Mapping):
                        _scan_structured_mapping(
                            json_payload,
                            tool_name=res_tool_name,
                            buckets=buckets,
                        )

    # 5. Subtask answer tools_used (structured list of tool names on TaskAnswer).
    if subtask_response is not None:
        ans = getattr(subtask_response, "answer", None)
        tools_used = getattr(ans, "tools_used", None) if ans is not None else None
        for tname in tools_used or ():
            domain = map_tool_name_to_domain(str(tname or ""))
            if domain:
                buckets["tool"].append(domain)

    # Assemble in deterministic priority order, capped at max_tags.
    safe_max = max(1, min(int(max_tags or DEFAULT_MAX_STRUCTURAL_TAGS), 20))
    tags: list[str] = []
    seen: set[str] = set()
    for prefix in ("obj", "sched", "repo", "pr", "issue", "kb", "worker", "tool"):
        for raw_val in buckets[prefix]:
            if len(tags) >= safe_max:
                return tags
            normalized = _safe_candidate(prefix, raw_val)
            if normalized and normalized not in seen:
                seen.add(normalized)
                tags.append(normalized)
    return tags


def persist_structural_tags_for_turn(
    *,
    conversation_store: Any,
    conversation_id: str,
    turn_index: int,
    expected_owner_canonical_user_id: str,
    interaction_class: Any,
    team_id: Optional[str],
    agent_id: Optional[str],
    from_tainted_turn: bool,
    task_info: Any = None,
    strands_messages: Sequence[Mapping[str, Any]] | None = None,
    work_ledger_labels: Iterable[Any] = (),
    subtask_response: Any = None,
    extra_worker_agent_type: Optional[str] = None,
    is_terminal_outcome: bool = True,
    max_tags: int = DEFAULT_MAX_STRUCTURAL_TAGS,
    expected_task_id: Optional[str] = None,
) -> list[str]:
    """Extract and atomically persist deterministic structural tags if allowed by interaction_class."""

    policy = decide_tagging_policy(
        interaction_class,
        is_terminal_outcome=is_terminal_outcome,
    )
    if not policy.allow_structural or not policy.scope_kind or conversation_store is None:
        return []
    persist_fn = getattr(conversation_store, "persist_turn_tags_if_turn_alive", None)
    if not callable(persist_fn):
        return []

    tags = extract_structural_turn_tags(
        task_info=task_info,
        strands_messages=strands_messages,
        work_ledger_labels=work_ledger_labels,
        subtask_response=subtask_response,
        extra_worker_agent_type=extra_worker_agent_type,
        max_tags=max_tags,
    )
    if not tags:
        return []

    owner = str(expected_owner_canonical_user_id or "").strip()
    persist_kwargs: dict[str, Any] = {
        "conversation_id": conversation_id,
        "turn_index": int(turn_index),
        "expected_owner_canonical_user_id": owner,
        "tags": tags,
        "team_id": team_id,
        "canonical_user_id": owner if policy.scope_kind == SCOPE_KIND_PERSONAL else "",
        "source": STRUCTURAL_TAG_SOURCE,
        "created_by_agent_id": agent_id,
        "scope_kind": policy.scope_kind,
        "tag_kind": TAG_KIND_STRUCTURAL,
        "from_tainted_turn": bool(from_tainted_turn),
        "max_tags": max_tags,
    }
    if expected_task_id is not None:
        persist_kwargs["expected_task_id"] = expected_task_id
    result = persist_fn(**persist_kwargs)
    return list(result.get("tags") or []) if result.get("persisted") else []


__all__ = [
    "DEFAULT_MAX_STRUCTURAL_TAGS",
    "INTERACTION_CLASS_HUMAN_LEAD",
    "INTERACTION_CLASS_LEAD_WORKER",
    "INTERACTION_CLASS_SYSTEM_AUTOMATION",
    "INTERACTION_CLASS_WORKER_PEER",
    "STRUCTURAL_TAG_SOURCE",
    "TOOL_ID_TO_DOMAIN",
    "TurnTaggingPolicy",
    "decide_tagging_policy",
    "derive_turn_interaction_class",
    "extract_structural_turn_tags",
    "extract_tool_names_from_strands_messages",
    "map_tool_name_to_domain",
    "persist_structural_tags_for_turn",
]

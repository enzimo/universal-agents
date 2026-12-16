"""Rich telemetry capture helpers for per-turn metrics, correlated tool actions, and OTLP spans.

Privacy and correctness invariants:
- Owner and visibility scope derive strictly from ``custom_agents.access_runtime.verified_person_id``
  (C05). Unverified person-origin tasks are stamped ``private_unowned`` (never ``team`` or ``system``).
- Previews are redacted through ``SensitiveContentRules`` (including administrators' custom
  ``blocked_patterns``) and bounded to ``preview_max_chars`` (default 512 chars), with optional
  ``debug_preview`` bounded to ``debug_preview_max_chars`` (default 4 KB, still secret-redacted)
  only when ``debug_preview_enabled`` is True.
- All integer metrics are emitted as whole Python ``int`` (never float) and booleans as ``bool``
  to match the strict Rust ``ua-telemetry`` JSON wire contract (C80).
- Correlated tool-action emission runs fire-and-forget and never alters or delays access decisions
  or tool execution (C06).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Optional
from uuid import uuid4

from custom_agents.otel_runtime import current_trace_context
from knowledge_base.sensitive_content import SensitiveContentRules

LOGGER = logging.getLogger(__name__)

DEFAULT_PREVIEW_MAX_CHARS = 512
DEFAULT_DEBUG_PREVIEW_MAX_CHARS = 4096
_DEFAULT_RULES = SensitiveContentRules()

_SYSTEM_AGENT_TYPES = frozenset({"InternalImprovementAgent"})


@dataclass(frozen=True)
class TelemetryCaptureSettings:
    """Per-agent privacy and preview bounds for rich telemetry emission."""

    preview_max_chars: int = DEFAULT_PREVIEW_MAX_CHARS
    debug_preview_enabled: bool = False
    debug_preview_max_chars: int = DEFAULT_DEBUG_PREVIEW_MAX_CHARS
    rules: SensitiveContentRules = field(default_factory=lambda: _DEFAULT_RULES)


def build_telemetry_redaction_rules(knowledge_config: Any = None) -> SensitiveContentRules:
    """Build ``SensitiveContentRules`` including configured custom ``blocked_patterns`` (C16)."""

    raw_patterns: list[tuple[str, str]] = []
    if isinstance(knowledge_config, Mapping):
        sensitive_cfg = knowledge_config.get("sensitive_content")
        if isinstance(sensitive_cfg, Mapping):
            blocked = sensitive_cfg.get("blocked_patterns")
            if isinstance(blocked, list):
                for idx, entry in enumerate(blocked):
                    if isinstance(entry, Mapping):
                        name = str(entry.get("name") or f"custom_{idx}").strip() or f"custom_{idx}"
                        pattern = str(entry.get("pattern") or "").strip()
                        if pattern:
                            raw_patterns.append((name, pattern))
                    elif isinstance(entry, str) and entry.strip():
                        raw_patterns.append((f"custom_{idx}", entry.strip()))
    if not raw_patterns:
        return _DEFAULT_RULES
    try:
        return SensitiveContentRules.from_patterns(raw_patterns)
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning(
            "Invalid custom sensitive_content.blocked_patterns for telemetry capture; falling back "
            "to fixed rules. event=telemetry_redaction_rules_fallback error=%s",
            exc,
        )
        return _DEFAULT_RULES


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _serialize_for_preview(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw).decode("utf-8", errors="replace")
    try:
        return json.dumps(raw, sort_keys=True, ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001
        return str(raw)


def _truncate_chars(text: str, max_chars: int) -> str:
    limit = max(0, int(max_chars))
    if limit == 0 or not text:
        return ""
    if len(text) <= limit:
        return text
    if limit == 1:
        return "…"
    return text[: limit - 1] + "…"


def redact_and_cap_preview(
    raw: Any,
    *,
    max_chars: int = DEFAULT_PREVIEW_MAX_CHARS,
    rules: SensitiveContentRules | None = None,
) -> tuple[Optional[str], bool, int]:
    """Serialize, redact via ``SensitiveContentRules``, and cap a tool input/output preview.

    Returns ``(preview_or_none, redaction_applied, raw_utf8_bytes)``.
    """

    if raw is None:
        return None, False, 0
    text = _serialize_for_preview(raw)
    raw_bytes = len(text.encode("utf-8", errors="replace"))
    if not text:
        return "", False, 0
    active_rules = rules or _DEFAULT_RULES
    redacted, changed = active_rules.redact(text)
    return _truncate_chars(redacted, max_chars), changed, raw_bytes


def derive_action_id(
    step_tool_call_id: Optional[str],
    *,
    agent_id: Optional[str] = None,
    turn_id: Optional[str] = None,
    call_seq: int = 0,
    raw_tool_use_id: Optional[str] = None,
) -> str:
    """Return the unified correlation key for all phases of one tool call (C06)."""

    cleaned = str(step_tool_call_id or "").strip()
    if cleaned:
        return cleaned
    seed = f"{agent_id or ''}|{turn_id or ''}|{int(call_seq)}|{raw_tool_use_id or ''}"
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:24]
    return f"act_{digest}"


def compute_input_fingerprint(tool_name: str, tool_input: Any) -> str:
    """Return an opaque, deterministic SHA-256 fingerprint of ``(tool_name, tool_input)`` (C06)."""

    serialized = _serialize_for_preview(tool_input)
    digest = hashlib.sha256(f"{tool_name}|{serialized}".encode("utf-8")).hexdigest()[:24]
    return f"fp_{digest}"


def _opt_nonneg_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        if not math.isfinite(value) or value < 0:
            return None
        return int(round(value))
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            parsed = float(stripped)
        except ValueError:
            return None
        if not math.isfinite(parsed) or parsed < 0:
            return None
        return int(round(parsed))
    return None


def _has_unverified_person_claim(agent: Any, msg_meta: Any = None) -> bool:
    """Return True when the task claims a person origin without a verified person identity."""

    metas = []
    if msg_meta is not None:
        metas.append(msg_meta)
    active_meta = getattr(agent, "_active_msg_meta", None) if agent is not None else None
    if active_meta is not None and active_meta is not msg_meta:
        metas.append(active_meta)

    for meta in metas:
        gw = getattr(meta, "gateway_context", None)
        if gw is not None:
            if getattr(gw, "task_context", None) is not None:
                return True
            if str(getattr(gw, "sender_canonical_user_id", "") or "").strip():
                return True
            if str(getattr(gw, "sender_user_id", "") or "").strip():
                return True
        req_type = getattr(meta, "requester_type", None)
        req_val = getattr(req_type, "value", req_type)
        if str(req_val or "").strip().lower() in {"user", "person"}:
            return True
    return False


def _is_system_origin(agent: Any, msg_meta: Any = None) -> bool:
    if agent is not None:
        named_type = str(getattr(agent, "named_agent_type", "") or "").strip()
        if named_type in _SYSTEM_AGENT_TYPES:
            return True
    meta = msg_meta if msg_meta is not None else (
        getattr(agent, "_active_msg_meta", None) if agent is not None else None
    )
    if meta is not None:
        req_type = getattr(meta, "requester_type", None)
        req_val = getattr(req_type, "value", req_type)
        if str(req_val or "").strip().lower() == "system":
            return True
        gw = getattr(meta, "gateway_context", None)
        if gw is not None and getattr(gw, "schedule_run", None) is not None:
            return True
    return False


def resolve_telemetry_visibility(
    agent: Any,
    *,
    msg_meta: Any = None,
    is_system_work: bool = False,
) -> tuple[str, Optional[str]]:
    """Derive ``(visibility_scope, owner_canonical_user_id)`` strictly from verified identity (C05)."""

    from custom_agents.access_runtime import verified_person_id

    verified_owner: Optional[str] = None
    if agent is not None:
        try:
            verified_owner = verified_person_id(agent)
        except Exception:  # noqa: BLE001 - fail closed to unverified
            verified_owner = None

    if verified_owner and str(verified_owner).strip():
        return "person", str(verified_owner).strip()

    if _has_unverified_person_claim(agent, msg_meta=msg_meta):
        return "private_unowned", None

    team_id = str(getattr(agent, "team_id", "") or "").strip() if agent is not None else ""
    if not team_id:
        return "private_unowned", None

    if is_system_work or _is_system_origin(agent, msg_meta=msg_meta):
        return "system", None

    return "team", None


def classify_usage_status(
    *,
    input_tokens: Optional[int],
    output_tokens: Optional[int],
    total_tokens: Optional[int],
) -> str:
    """Classify explicit token usage coverage (``observed`` / ``partial`` / ``missing``)."""

    if input_tokens is not None and output_tokens is not None:
        return "observed"
    if input_tokens is not None or output_tokens is not None or total_tokens is not None:
        return "partial"
    return "missing"


def _mapping_get_any(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def extract_strands_turn_usage(result: Any) -> dict[str, Optional[int]]:
    """Extract raw token, cache, reasoning, latency, cycle, and tool counts from a Strands result."""

    metrics = getattr(result, "metrics", None)
    latest_inv = getattr(metrics, "latest_agent_invocation", None) if metrics is not None else None

    usage_raw = None
    if latest_inv is not None and getattr(latest_inv, "usage", None):
        usage_raw = getattr(latest_inv, "usage", None)
    elif metrics is not None and getattr(metrics, "accumulated_usage", None):
        usage_raw = getattr(metrics, "accumulated_usage", None)

    usage: Mapping[str, Any] = usage_raw if isinstance(usage_raw, Mapping) else {}

    input_tokens = _opt_nonneg_int(_mapping_get_any(usage, "inputTokens", "input_tokens", "prompt_tokens"))
    output_tokens = _opt_nonneg_int(_mapping_get_any(usage, "outputTokens", "output_tokens", "completion_tokens"))
    total_tokens = _opt_nonneg_int(_mapping_get_any(usage, "totalTokens", "total_tokens"))
    cache_read_tokens = _opt_nonneg_int(
        _mapping_get_any(
            usage,
            "cacheReadInputTokens",
            "cache_read_input_tokens",
            "cache_read_tokens",
        )
    )
    cache_write_tokens = _opt_nonneg_int(
        _mapping_get_any(
            usage,
            "cacheWriteInputTokens",
            "cache_write_input_tokens",
            "cache_creation_input_tokens",
            "cache_write_tokens",
        )
    )
    reasoning_tokens = _opt_nonneg_int(
        _mapping_get_any(usage, "reasoningTokens", "reasoning_tokens")
    )

    # Distinguish truly missing usage from an SDK default empty dict of zeros when no cycles ran.
    cycles = getattr(latest_inv, "cycles", None) if latest_inv is not None else None
    if isinstance(cycles, (list, tuple)):
        cycle_count: Optional[int] = len(cycles)
    else:
        cycle_count = _opt_nonneg_int(getattr(metrics, "cycle_count", None)) if metrics is not None else None

    if (
        usage
        and input_tokens == 0
        and output_tokens == 0
        and (total_tokens in (None, 0))
        and not latest_inv
        and (cycle_count in (None, 0))
    ):
        input_tokens = None
        output_tokens = None
        total_tokens = None

    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens

    acc_metrics = getattr(metrics, "accumulated_metrics", None) if metrics is not None else None
    acc_map: Mapping[str, Any] = acc_metrics if isinstance(acc_metrics, Mapping) else {}
    sdk_latency_ms = _opt_nonneg_int(_mapping_get_any(acc_map, "latencyMs", "latency_ms"))
    first_token_ms = _opt_nonneg_int(
        _mapping_get_any(acc_map, "timeToFirstByteMs", "time_to_first_token_ms", "first_token_ms")
    )

    tool_call_count: Optional[int] = None
    tool_metrics = getattr(metrics, "tool_metrics", None) if metrics is not None else None
    if isinstance(tool_metrics, Mapping) and tool_metrics:
        total_calls = 0
        for item in tool_metrics.values():
            call_count = _opt_nonneg_int(getattr(item, "call_count", None))
            if call_count is not None:
                total_calls += call_count
        tool_call_count = total_calls

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "cache_read_tokens": cache_read_tokens,
        "cache_write_tokens": cache_write_tokens,
        "reasoning_tokens": reasoning_tokens,
        "sdk_latency_ms": sdk_latency_ms,
        "first_token_ms": first_token_ms,
        "cycle_count": cycle_count,
        "tool_call_count": tool_call_count,
    }


def build_turn_record(
    *,
    turn_id: Optional[str] = None,
    created_at: Optional[str] = None,
    team_id: Optional[str] = None,
    owner_canonical_user_id: Optional[str] = None,
    visibility_scope: str = "private_unowned",
    conversation_id: Optional[str] = None,
    top_level_task_id: Optional[str] = None,
    task_id: Optional[str] = None,
    parent_task_id: Optional[str] = None,
    objective_id: Optional[str] = None,
    schedule_id: Optional[str] = None,
    agent_id: Optional[str] = None,
    agent_name: Optional[str] = None,
    named_agent_type: Optional[str] = None,
    provider: Optional[str] = None,
    model_id: Optional[str] = None,
    input_tokens: Optional[int] = None,
    output_tokens: Optional[int] = None,
    total_tokens: Optional[int] = None,
    cache_read_tokens: Optional[int] = None,
    cache_write_tokens: Optional[int] = None,
    reasoning_tokens: Optional[int] = None,
    latency_ms: Optional[int | float] = None,
    first_token_ms: Optional[int | float] = None,
    cycle_count: Optional[int] = None,
    tool_call_count: Optional[int] = None,
    failover_occurred: bool = False,
    failover_from_model: Optional[str] = None,
    failover_to_model: Optional[str] = None,
    failover_reason: Optional[str] = None,
    outcome: Optional[str] = None,
    error_kind: Optional[str] = None,
    trace_id: Optional[str] = None,
    span_id: Optional[str] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    capture_settings: Optional[TelemetryCaptureSettings] = None,
) -> dict[str, Any]:
    """Construct a JSON-serializable ``TelemetryTurnRecord`` matching Rust's wire contract."""

    settings = capture_settings or TelemetryCaptureSettings()
    in_tok = _opt_nonneg_int(input_tokens)
    out_tok = _opt_nonneg_int(output_tokens)
    tot_tok = _opt_nonneg_int(total_tokens)
    usage_status = classify_usage_status(
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=tot_tok,
    )
    active_trace_id, active_span_id = current_trace_context()
    clean_failover_reason: Optional[str] = None
    if failover_reason:
        clean_failover_reason, _, _ = redact_and_cap_preview(
            failover_reason,
            max_chars=settings.preview_max_chars,
            rules=settings.rules,
        )

    return {
        "turn_id": str(turn_id or f"turn_{uuid4().hex}"),
        "created_at": created_at or utc_now_iso(),
        "team_id": team_id,
        "owner_canonical_user_id": owner_canonical_user_id,
        "visibility_scope": visibility_scope,
        "conversation_id": conversation_id,
        "top_level_task_id": top_level_task_id,
        "task_id": task_id,
        "parent_task_id": parent_task_id,
        "objective_id": objective_id,
        "schedule_id": schedule_id,
        "agent_id": agent_id,
        "agent_name": agent_name,
        "named_agent_type": named_agent_type,
        "provider": provider,
        "model_id": model_id,
        "usage_status": usage_status,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": tot_tok,
        "cache_read_tokens": _opt_nonneg_int(cache_read_tokens),
        "cache_write_tokens": _opt_nonneg_int(cache_write_tokens),
        "reasoning_tokens": _opt_nonneg_int(reasoning_tokens),
        "latency_ms": _opt_nonneg_int(latency_ms),
        "first_token_ms": _opt_nonneg_int(first_token_ms),
        "cycle_count": _opt_nonneg_int(cycle_count),
        "tool_call_count": _opt_nonneg_int(tool_call_count),
        "failover_occurred": bool(failover_occurred),
        "failover_from_model": failover_from_model,
        "failover_to_model": failover_to_model,
        "failover_reason": clean_failover_reason,
        "outcome": outcome,
        "error_kind": error_kind,
        "trace_id": trace_id or active_trace_id,
        "span_id": span_id or active_span_id,
        "metadata": dict(metadata) if isinstance(metadata, Mapping) else {},
    }


def build_action_record(
    *,
    action_id: str,
    tool_name: str,
    phase: str,
    raw_tool_use_id: Optional[str] = None,
    tool_input: Any = None,
    tool_output: Any = None,
    input_fingerprint: Optional[str] = None,
    created_at: Optional[str] = None,
    team_id: Optional[str] = None,
    owner_canonical_user_id: Optional[str] = None,
    visibility_scope: str = "private_unowned",
    conversation_id: Optional[str] = None,
    top_level_task_id: Optional[str] = None,
    task_id: Optional[str] = None,
    parent_task_id: Optional[str] = None,
    objective_id: Optional[str] = None,
    agent_id: Optional[str] = None,
    agent_name: Optional[str] = None,
    named_agent_type: Optional[str] = None,
    catalog_tool_id: Optional[str] = None,
    operation_name: Optional[str] = None,
    status: Optional[str] = None,
    duration_ms: Optional[int | float] = None,
    error_kind: Optional[str] = None,
    denial_reason: Optional[str] = None,
    attempt_number: int = 1,
    trace_id: Optional[str] = None,
    span_id: Optional[str] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    capture_settings: Optional[TelemetryCaptureSettings] = None,
) -> dict[str, Any]:
    """Construct a JSON-serializable ``TelemetryActionEvent`` with redaction and preview caps."""

    settings = capture_settings or TelemetryCaptureSettings()
    redacted_in, in_redacted, in_bytes = redact_and_cap_preview(
        tool_input,
        max_chars=settings.preview_max_chars,
        rules=settings.rules,
    )
    redacted_out, out_redacted, out_bytes = redact_and_cap_preview(
        tool_output,
        max_chars=settings.preview_max_chars,
        rules=settings.rules,
    )
    debug_in: Optional[str] = None
    debug_out: Optional[str] = None
    dbg_redacted = False
    if settings.debug_preview_enabled:
        if tool_input is not None:
            debug_in, d_in_r, _ = redact_and_cap_preview(
                tool_input,
                max_chars=settings.debug_preview_max_chars,
                rules=settings.rules,
            )
            dbg_redacted = dbg_redacted or d_in_r
        if tool_output is not None:
            debug_out, d_out_r, _ = redact_and_cap_preview(
                tool_output,
                max_chars=settings.debug_preview_max_chars,
                rules=settings.rules,
            )
            dbg_redacted = dbg_redacted or d_out_r

    clean_denial: Optional[str] = None
    denial_redacted = False
    if denial_reason:
        clean_denial, denial_redacted, _ = redact_and_cap_preview(
            denial_reason,
            max_chars=settings.preview_max_chars,
            rules=settings.rules,
        )

    fp = input_fingerprint
    if fp is None and tool_input is not None:
        fp = compute_input_fingerprint(tool_name, tool_input)

    active_trace_id, active_span_id = current_trace_context()

    return {
        "action_id": str(action_id),
        "raw_tool_use_id": str(raw_tool_use_id).strip() if raw_tool_use_id else None,
        "input_fingerprint": fp,
        "created_at": created_at or utc_now_iso(),
        "team_id": team_id,
        "owner_canonical_user_id": owner_canonical_user_id,
        "visibility_scope": visibility_scope,
        "conversation_id": conversation_id,
        "top_level_task_id": top_level_task_id,
        "task_id": task_id,
        "parent_task_id": parent_task_id,
        "objective_id": objective_id,
        "agent_id": agent_id,
        "agent_name": agent_name,
        "named_agent_type": named_agent_type,
        "tool_name": str(tool_name),
        "catalog_tool_id": catalog_tool_id,
        "operation_name": operation_name,
        "phase": str(phase),
        "status": status,
        "duration_ms": _opt_nonneg_int(duration_ms),
        "error_kind": error_kind,
        "denial_reason": clean_denial,
        "attempt_number": max(1, int(attempt_number)),
        "redacted_input_preview": redacted_in,
        "redacted_output_preview": redacted_out,
        "debug_input_preview": debug_in,
        "debug_output_preview": debug_out,
        "input_bytes": in_bytes if tool_input is not None else None,
        "output_bytes": out_bytes if tool_output is not None else None,
        "redaction_applied": bool(in_redacted or out_redacted or dbg_redacted or denial_redacted),
        "trace_id": trace_id or active_trace_id,
        "span_id": span_id or active_span_id,
        "metadata": dict(metadata) if isinstance(metadata, Mapping) else {},
    }


def build_ua_trace_attributes(
    agent: Any,
    *,
    turn_id: Optional[str] = None,
    task_id: Optional[str] = None,
    top_level_task_id: Optional[str] = None,
    parent_task_id: Optional[str] = None,
    objective_id: Optional[str] = None,
    msg_meta: Any = None,
    is_system_work: bool = False,
) -> dict[str, str]:
    """Build allowlisted ``ua.*`` OTLP span attributes with verified owner/visibility stamping."""

    scope, owner = resolve_telemetry_visibility(
        agent, msg_meta=msg_meta, is_system_work=is_system_work
    )
    attrs: dict[str, str] = {"ua.visibility_scope": scope}
    if owner:
        attrs["ua.owner_canonical_user_id"] = owner

    candidates = {
        "ua.team_id": getattr(agent, "team_id", None) if agent is not None else None,
        "ua.agent_id": getattr(agent, "id", None) if agent is not None else None,
        "ua.agent_name": getattr(agent, "name", None) if agent is not None else None,
        "ua.named_agent_type": getattr(agent, "named_agent_type", None) if agent is not None else None,
        "ua.top_level_task_id": top_level_task_id,
        "ua.task_id": task_id,
        "ua.parent_task_id": parent_task_id,
        "ua.objective_id": objective_id,
        "ua.turn_id": turn_id,
    }
    for key, value in candidates.items():
        cleaned = str(value or "").strip()
        if cleaned:
            attrs[key] = cleaned
    return attrs


def get_agent_capture_settings(agent: Any) -> TelemetryCaptureSettings:
    """Resolve ``TelemetryCaptureSettings`` from ``agent`` with safe defaults."""

    existing = getattr(agent, "_telemetry_capture_settings", None)
    if isinstance(existing, TelemetryCaptureSettings):
        return existing
    return TelemetryCaptureSettings(
        preview_max_chars=max(
            64,
            int(getattr(agent, "activity_collector_preview_max_chars", DEFAULT_PREVIEW_MAX_CHARS) or DEFAULT_PREVIEW_MAX_CHARS),
        ),
        debug_preview_enabled=bool(
            getattr(agent, "activity_collector_debug_preview_enabled", False)
        ),
        debug_preview_max_chars=max(
            64,
            int(
                getattr(
                    agent,
                    "activity_collector_debug_preview_max_chars",
                    DEFAULT_DEBUG_PREVIEW_MAX_CHARS,
                )
                or DEFAULT_DEBUG_PREVIEW_MAX_CHARS
            ),
        ),
        rules=build_telemetry_redaction_rules(getattr(agent, "knowledge_config", None)),
    )


def emit_tool_action_safe(
    agent: Any,
    *,
    action_id: str,
    tool_name: str,
    phase: str,
    raw_tool_use_id: Optional[str] = None,
    tool_input: Any = None,
    tool_output: Any = None,
    input_fingerprint: Optional[str] = None,
    task_id: Optional[str] = None,
    catalog_tool_id: Optional[str] = None,
    operation_name: Optional[str] = None,
    status: Optional[str] = None,
    duration_ms: Optional[int | float] = None,
    error_kind: Optional[str] = None,
    denial_reason: Optional[str] = None,
    attempt_number: int = 1,
    metadata: Optional[Mapping[str, Any]] = None,
) -> None:
    """Fire-and-forget wrapper that emits one correlated ``TelemetryActionEvent`` without raising."""

    emitter = getattr(agent, "emit_telemetry_action", None)
    if not callable(emitter):
        return
    try:
        meta = getattr(agent, "_active_msg_meta", None)
        resolved_task_id = task_id or getattr(agent, "_active_task_id", None)
        task_info = None
        tm = getattr(agent, "task_manager", None)
        if resolved_task_id and tm is not None and hasattr(tm, "get_task_info"):
            try:
                task_info = tm.get_task_info(resolved_task_id)
            except Exception:  # noqa: BLE001
                task_info = None

        scope, owner = resolve_telemetry_visibility(agent, msg_meta=meta)
        record = build_action_record(
            action_id=action_id,
            tool_name=tool_name,
            phase=phase,
            raw_tool_use_id=raw_tool_use_id,
            tool_input=tool_input,
            tool_output=tool_output,
            input_fingerprint=input_fingerprint,
            team_id=getattr(agent, "team_id", None),
            owner_canonical_user_id=owner,
            visibility_scope=scope,
            conversation_id=getattr(meta, "conversation_id", None),
            top_level_task_id=getattr(task_info, "top_level_task_id", None) or resolved_task_id,
            task_id=resolved_task_id,
            parent_task_id=getattr(task_info, "parent_task_id", None),
            objective_id=getattr(task_info, "objective_id", None),
            agent_id=getattr(agent, "id", None),
            agent_name=getattr(agent, "name", None),
            named_agent_type=getattr(agent, "named_agent_type", None),
            catalog_tool_id=catalog_tool_id,
            operation_name=operation_name,
            status=status,
            duration_ms=duration_ms,
            error_kind=error_kind,
            denial_reason=denial_reason,
            attempt_number=attempt_number,
            metadata=metadata,
            capture_settings=get_agent_capture_settings(agent),
        )
        emitter(record)
    except Exception:  # noqa: BLE001 - telemetry never impacts tool execution
        LOGGER.debug(
            "Ignored telemetry action capture error. event=telemetry_action_capture_error tool=%s phase=%s",
            tool_name,
            phase,
            exc_info=True,
        )


__all__ = [
    "DEFAULT_DEBUG_PREVIEW_MAX_CHARS",
    "DEFAULT_PREVIEW_MAX_CHARS",
    "TelemetryCaptureSettings",
    "build_action_record",
    "build_telemetry_redaction_rules",
    "build_turn_record",
    "build_ua_trace_attributes",
    "classify_usage_status",
    "compute_input_fingerprint",
    "derive_action_id",
    "emit_tool_action_safe",
    "extract_strands_turn_usage",
    "get_agent_capture_settings",
    "redact_and_cap_preview",
    "resolve_telemetry_visibility",
    "utc_now_iso",
]

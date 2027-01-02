"""Scoped read-only agent telemetry inspection tools (`fn:telemetry`, C04, C05, C112-C114, A6).

Security and privacy invariants:
- Uses ONLY ``ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN`` (never the write-only ingest token,
  shared user token, or admin token).
- Caller identity is derived strictly from ``custom_agents.access_runtime.verified_person_id``
  — NEVER from tool arguments or unverified gateway message fields. Any unexpected exception
  from identity verification fails closed immediately (C113).
- Built-in system maintenance agents (e.g. ``InternalImprovementAgent``) ALWAYS route to
  ``/api/agent/telemetry/system/*`` (team-wide metadata aggregates and structural observations
  only) and are refused row-level actions, timelines, traces, and entity/task/agent groupings.
- Unverified person claims (a task carrying person gateway metadata whose signed token failed
  verification) fail closed instead of falling back to system or team access.
- ``include_debug``, ``team_id``, and ``owner`` are never accepted as model parameters.
- All HTTP calls are non-blocking async ``aiohttp`` requests with strict response byte caps
  and bounded span counts so large traces never block the event loop or overflow model context
  (C114).
"""

from __future__ import annotations

import json
import logging
import os
import urllib.parse
from typing import Any, Mapping

import aiohttp
from strands import tool

from custom_agents.access_runtime import verified_person_id
from custom_agents.telemetry_capture import (
    _has_unverified_person_claim,
    _is_system_origin,
    _lookup_active_task_and_info,
)
from ua_kernel.provider_contract import ToolProvider
from custom_tools.runtime_context import get_agent_ref
from env_secrets import get_env_with_file_fallback
from runtime_settings.telemetry import ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN_ENV

logger = logging.getLogger(__name__)

_SYSTEM_ONLY_AGENT_TYPES = frozenset({"InternalImprovementAgent"})
_SYSTEM_ALLOWED_USAGE_GROUPS = frozenset({"model", "provider", "agent_type", "day"})
_PERSON_ALLOWED_USAGE_GROUPS = frozenset(
    {"model", "provider", "agent", "agent_type", "task", "objective", "schedule", "day"}
)
_DEFAULT_HTTP_TIMEOUT_SECONDS = 15.0
_MAX_AGENT_RESULT_LIMIT = 200
_MAX_AGENT_RESPONSE_BYTES = 262_144  # 256 KiB cap for standard telemetry responses (C114)
_MAX_TRACE_FETCH_BYTES = 524_288  # 512 KiB raw fetch cap before span trimming (C114)
_DEFAULT_TRACE_MAX_SPANS = 30  # C116, C123: 30 full Strands 1.69 model spans (~18.7k tokens) fit directly under the 20k-token per-call limit
_HARD_TRACE_MAX_SPANS = 200


class _TelemetryAccessError(RuntimeError):
    """Plain-language fail-closed access or configuration error returned to the caller."""


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if "\x00" in text:
        raise _TelemetryAccessError("Query parameters must not contain NUL bytes.")
    return text


def _is_system_only_agent(agent: Any) -> bool:
    for attr in ("named_agent_type", "agent_type"):
        val = getattr(agent, attr, None)
        if isinstance(val, str) and val.strip() in _SYSTEM_ONLY_AGENT_TYPES:
            return True
    access_role = getattr(agent, "access_role", None)
    if isinstance(access_role, str) and access_role.strip().lower() == "system":
        return True
    return False


def _resolve_agent_telemetry_audience(agent: Any) -> tuple[str, str | None]:
    """Return ``("person", verified_owner)`` or ``("system", None)``; fail closed on errors or unverified claims."""
    if _is_system_only_agent(agent):
        return "system", None

    try:
        owner = verified_person_id(agent)
    except Exception as exc:  # noqa: BLE001 - C113: fail closed immediately on verification errors
        logger.warning(
            "Telemetry tool failed to verify task person identity. event=telemetry_tool_identity_error error=%s",
            exc,
        )
        raise _TelemetryAccessError(
            "Unable to verify caller identity; telemetry inspection is refused."
        ) from exc

    cleaned_owner = _clean_text(owner) if owner else ""
    if cleaned_owner:
        return "person", cleaned_owner

    _, resolved_info, active_meta = _lookup_active_task_and_info(agent)
    metas = [
        m
        for m in (
            getattr(resolved_info, "meta", None) if resolved_info is not None else None,
            active_meta,
        )
        if m is not None
    ]
    if _has_unverified_person_claim(metas):
        raise _TelemetryAccessError(
            "Unable to verify who this task belongs to; telemetry inspection is refused until identity is verified."
        )

    # C121(4): Restrict system-wide aggregate view to genuine system-origin work
    # (system agents or timer/self-requested runs), matching the documented rule.
    if _is_system_origin(agent, metas):
        return "system", None

    raise _TelemetryAccessError(
        "Telemetry inspection requires either a verified person request or a system maintenance run."
    )


def _resolve_collector_base_url(agent: Any) -> str:
    """Resolve the collector base URL from real ``StrandsAgent`` attributes or env fallback (C112)."""
    activity_client = getattr(agent, "activity_client", None)
    client_settings = getattr(activity_client, "settings", None)
    candidates = (
        getattr(agent, "activity_collector_base_url", None),
        getattr(client_settings, "base_url", None),
        os.environ.get("ACTIVITY_COLLECTOR_BASE_URL"),
    )
    for raw in candidates:
        if isinstance(raw, str) and raw.strip():
            url = raw.strip().rstrip("/")
            parsed = urllib.parse.urlsplit(url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise _TelemetryAccessError(
                    "Activity collector base URL must use http:// or https://."
                )
            return url
    raise _TelemetryAccessError(
        "Telemetry collector is not configured for this agent (missing activity collector base URL)."
    )


def _resolve_agent_query_token(agent: Any) -> str:
    injected = getattr(agent, "_activity_collector_agent_query_token", None)
    if isinstance(injected, str) and injected.strip():
        return injected.strip()
    token = get_env_with_file_fallback(ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN_ENV)
    if token and token.strip():
        return token.strip()
    raise _TelemetryAccessError(
        "Agent telemetry queries are disabled because ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN is not configured."
    )


def _clamp_limit(limit: int, *, default: int = 50, maximum: int = _MAX_AGENT_RESULT_LIMIT) -> int:
    try:
        parsed = int(limit)
    except (TypeError, ValueError):
        return default
    return max(1, min(maximum, parsed))


async def _read_bounded_bytes(resp: aiohttp.ClientResponse, max_bytes: int) -> tuple[bytes, bool]:
    """Read at most ``max_bytes`` from an aiohttp response; returns ``(data, exceeded)`` (C114)."""
    buf = bytearray()
    async for chunk in resp.content.iter_chunked(16_384):
        if len(buf) + len(chunk) > max_bytes:
            return bytes(buf), True
        buf.extend(chunk)
    return bytes(buf), False


async def _fetch_collector_json(
    agent: Any,
    *,
    path: str,
    params: Mapping[str, Any] | None = None,
    max_response_bytes: int = _MAX_AGENT_RESPONSE_BYTES,
    over_limit_hint: str = "Narrow the query with since/until, tool_name, task_id, or a smaller limit.",
) -> dict[str, Any]:
    base_url = _resolve_collector_base_url(agent)
    token = _resolve_agent_query_token(agent)
    clean_params: dict[str, str] = {}
    for key, val in (params or {}).items():
        text = _clean_text(val)
        if text:
            clean_params[key] = text
    url = f"{base_url}{path}"
    timeout = aiohttp.ClientTimeout(total=_DEFAULT_HTTP_TIMEOUT_SECONDS)
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(url, params=clean_params, headers=headers) as resp:
                raw_bytes, exceeded = await _read_bounded_bytes(resp, max_response_bytes)
                if resp.status >= 400:
                    detail = raw_bytes.decode("utf-8", errors="replace").strip()[:300]
                    return {
                        "error": detail or f"Telemetry query rejected (HTTP {resp.status}).",
                        "status": resp.status,
                    }
                if exceeded:
                    return {
                        "error": (
                            f"Telemetry response exceeded the {max_response_bytes // 1024} KiB "
                            f"agent context limit. {over_limit_hint}"
                        ),
                        "truncated": True,
                    }
                try:
                    parsed_json = json.loads(raw_bytes.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    return {"error": "Telemetry collector returned non-JSON output."}
                if isinstance(parsed_json, dict):
                    return parsed_json
                return {"result": parsed_json}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"Unable to reach telemetry collector: {exc}"}


def _require_agent() -> Any:
    agent = get_agent_ref()
    if agent is None:
        raise _TelemetryAccessError("Agent reference not set.")
    return agent


@tool
async def get_telemetry_summary(
    since: str = "",
    until: str = "",
    named_agent_type: str = "",
    provider: str = "",
    model_id: str = "",
    tool_name: str = "",
) -> str:
    """Read a scoped summary of model turns, raw token usage and coverage, tool outcomes, and span counts.

    For a verified person, summarizes that person's own work plus shared team metadata.
    For system maintenance runs (such as InternalImprovementAgent), returns team-wide
    metadata aggregates only without any private person details or previews.
    """
    try:
        agent = _require_agent()
        audience, owner = _resolve_agent_telemetry_audience(agent)
        params: dict[str, Any] = {
            "since": since,
            "until": until,
            "named_agent_type": named_agent_type,
            "provider": provider,
            "model_id": model_id,
            "tool_name": tool_name,
        }
        if audience == "person" and owner:
            params["owner"] = owner
            data = await _fetch_collector_json(
                agent, path="/api/agent/telemetry/person/summary", params=params
            )
        else:
            data = await _fetch_collector_json(
                agent, path="/api/agent/telemetry/system/summary", params=params
            )
        return json.dumps(data, default=str)
    except _TelemetryAccessError as exc:
        return json.dumps({"error": str(exc)})


@tool
async def get_telemetry_usage(
    group_by: str = "model",
    since: str = "",
    until: str = "",
    named_agent_type: str = "",
    provider: str = "",
    model_id: str = "",
) -> str:
    """Read raw token usage, explicit usage coverage (observed/partial/missing), latency percentiles, and failovers.

    ``group_by`` supports ``model``, ``provider``, ``agent_type``, and ``day`` for every caller,
    plus ``agent``, ``task``, ``objective``, and ``schedule`` for verified person-scoped queries.
    ``input_tokens`` includes cached tokens. ``cache_hit_ratio`` covers only ``cache_measured_input_tokens``;
    null means no cache reads were reported, not a miss.
    """
    try:
        agent = _require_agent()
        audience, owner = _resolve_agent_telemetry_audience(agent)
        cleaned_group = (_clean_text(group_by) or "model").lower()
        allowed = (
            _PERSON_ALLOWED_USAGE_GROUPS
            if audience == "person"
            else _SYSTEM_ALLOWED_USAGE_GROUPS
        )
        if cleaned_group not in allowed:
            allowed_list = ", ".join(sorted(allowed))
            return json.dumps(
                {
                    "error": (
                        f"group_by='{cleaned_group}' is not permitted in {audience} telemetry scope. "
                        f"Use one of: {allowed_list}."
                    )
                }
            )
        params: dict[str, Any] = {
            "group_by": cleaned_group,
            "since": since,
            "until": until,
            "named_agent_type": named_agent_type,
            "provider": provider,
            "model_id": model_id,
        }
        if audience == "person" and owner:
            params["owner"] = owner
            data = await _fetch_collector_json(
                agent, path="/api/agent/telemetry/person/usage", params=params
            )
        else:
            data = await _fetch_collector_json(
                agent, path="/api/agent/telemetry/system/usage", params=params
            )
        return json.dumps(data, default=str)
    except _TelemetryAccessError as exc:
        return json.dumps({"error": str(exc)})


@tool
async def get_telemetry_observations(
    since: str = "",
    until: str = "",
    named_agent_type: str = "",
    provider: str = "",
    model_id: str = "",
    tool_name: str = "",
) -> str:
    """Read diagnostic telemetry observations (repeated failures, denial hotspots, retry loops, failovers, coverage gaps) and repeated-tool skill candidates.

    Always returns categorical aggregate observations only — never private free text or payload previews.
    """
    try:
        agent = _require_agent()
        audience, owner = _resolve_agent_telemetry_audience(agent)
        params: dict[str, Any] = {
            "since": since,
            "until": until,
            "named_agent_type": named_agent_type,
            "provider": provider,
            "model_id": model_id,
            "tool_name": tool_name,
        }
        if audience == "person" and owner:
            params["owner"] = owner
            data = await _fetch_collector_json(
                agent, path="/api/agent/telemetry/person/observations", params=params
            )
        else:
            data = await _fetch_collector_json(
                agent, path="/api/agent/telemetry/system/observations", params=params
            )
        return json.dumps(data, default=str)
    except _TelemetryAccessError as exc:
        return json.dumps({"error": str(exc)})


@tool
async def search_telemetry_actions(
    since: str = "",
    until: str = "",
    tool_name: str = "",
    action_id: str = "",
    task_id: str = "",
    top_level_task_id: str = "",
    named_agent_type: str = "",
    limit: int = 50,
) -> str:
    """Search correlated tool actions within a verified person's scope (own previews + team categorical metadata).

    Refused on system maintenance runs (such as InternalImprovementAgent), which receive
    team-wide aggregates via ``get_telemetry_summary``, ``get_telemetry_usage``, and
    ``get_telemetry_observations`` instead.
    """
    try:
        agent = _require_agent()
        audience, owner = _resolve_agent_telemetry_audience(agent)
        if audience != "person" or not owner:
            return json.dumps(
                {
                    "error": (
                        "Row-level tool actions are not available to system maintenance runs; "
                        "use get_telemetry_summary, get_telemetry_usage, or get_telemetry_observations "
                        "for team-wide aggregates."
                    )
                }
            )
        params: dict[str, Any] = {
            "owner": owner,
            "since": since,
            "until": until,
            "tool_name": tool_name,
            "action_id": action_id,
            "task_id": task_id,
            "top_level_task_id": top_level_task_id,
            "named_agent_type": named_agent_type,
            "limit": _clamp_limit(limit),
        }
        data = await _fetch_collector_json(
            agent, path="/api/agent/telemetry/person/actions", params=params
        )
        return json.dumps(data, default=str)
    except _TelemetryAccessError as exc:
        return json.dumps({"error": str(exc)})


@tool
async def get_telemetry_timeline(
    since: str = "",
    until: str = "",
    task_id: str = "",
    top_level_task_id: str = "",
    limit: int = 50,
) -> str:
    """Read a chronological timeline of turns, correlated tool actions, and own-task activity events for a verified person.

    Excludes THINKING events and other people's work; refused on system maintenance runs.
    """
    try:
        agent = _require_agent()
        audience, owner = _resolve_agent_telemetry_audience(agent)
        if audience != "person" or not owner:
            return json.dumps(
                {
                    "error": (
                        "Row-level task timelines are not available to system maintenance runs; "
                        "use get_telemetry_summary, get_telemetry_usage, or get_telemetry_observations "
                        "for team-wide aggregates."
                    )
                }
            )
        params: dict[str, Any] = {
            "owner": owner,
            "since": since,
            "until": until,
            "task_id": task_id,
            "top_level_task_id": top_level_task_id,
            "limit": _clamp_limit(limit),
        }
        data = await _fetch_collector_json(
            agent, path="/api/agent/telemetry/person/timeline", params=params
        )
        return json.dumps(data, default=str)
    except _TelemetryAccessError as exc:
        return json.dumps({"error": str(exc)})


@tool
async def list_telemetry_traces(
    since: str = "",
    until: str = "",
    task_id: str = "",
    top_level_task_id: str = "",
    limit: int = 30,
) -> str:
    """List local metadata-only OTLP traces visible to the verified person (own traces + team traces).

    Refused on system maintenance runs.
    """
    try:
        agent = _require_agent()
        audience, owner = _resolve_agent_telemetry_audience(agent)
        if audience != "person" or not owner:
            return json.dumps(
                {
                    "error": (
                        "Row-level trace listings are not available to system maintenance runs; "
                        "use get_telemetry_summary, get_telemetry_usage, or get_telemetry_observations "
                        "for team-wide aggregates."
                    )
                }
            )
        params: dict[str, Any] = {
            "owner": owner,
            "since": since,
            "until": until,
            "task_id": task_id,
            "top_level_task_id": top_level_task_id,
            "limit": _clamp_limit(limit, default=30),
        }
        data = await _fetch_collector_json(
            agent, path="/api/agent/telemetry/person/traces", params=params
        )
        return json.dumps(data, default=str)
    except _TelemetryAccessError as exc:
        return json.dumps({"error": str(exc)})


@tool
async def get_telemetry_trace(
    trace_id: str,
    max_spans: int = _DEFAULT_TRACE_MAX_SPANS,
) -> str:
    """Inspect the span tree of one local metadata-only OTLP trace visible to the verified person.

    Cuts on the collector to at most ``max_spans`` spans (default 30, maximum 200) and bounds
    response size so large traces never overflow model context. Returns 404 for another person's
    or unverified trace; refused on system maintenance runs.
    """
    try:
        agent = _require_agent()
        audience, owner = _resolve_agent_telemetry_audience(agent)
        if audience != "person" or not owner:
            return json.dumps(
                {
                    "error": (
                        "Trace inspection is not available to system maintenance runs; "
                        "use get_telemetry_summary, get_telemetry_usage, or get_telemetry_observations "
                        "for team-wide aggregates."
                    )
                }
            )
        cleaned_trace = _clean_text(trace_id)
        if not cleaned_trace:
            return json.dumps({"error": "trace_id is required."})
        span_cap = _clamp_limit(
            max_spans,
            default=_DEFAULT_TRACE_MAX_SPANS,
            maximum=_HARD_TRACE_MAX_SPANS,
        )
        encoded = urllib.parse.quote(cleaned_trace, safe="")
        data = await _fetch_collector_json(
            agent,
            path=f"/api/agent/telemetry/person/traces/{encoded}",
            params={"owner": owner, "limit": str(span_cap)},
            max_response_bytes=_MAX_TRACE_FETCH_BYTES,
            over_limit_hint="Pass a smaller max_spans value (for example, max_spans=20).",
        )
        spans = data.get("spans")
        if isinstance(spans, list) and len(spans) > span_cap:
            data = dict(data)
            data["spans"] = spans[:span_cap]
            data["truncated"] = True
            data["returned_span_count"] = span_cap
        return json.dumps(data, default=str)
    except _TelemetryAccessError as exc:
        return json.dumps({"error": str(exc)})


PROVIDER = ToolProvider(
    "telemetry",
    (
        get_telemetry_summary,
        get_telemetry_usage,
        get_telemetry_observations,
        search_telemetry_actions,
        get_telemetry_timeline,
        list_telemetry_traces,
        get_telemetry_trace,
    ),
)

__all__ = [
    "PROVIDER",
    "get_telemetry_observations",
    "get_telemetry_summary",
    "get_telemetry_timeline",
    "get_telemetry_trace",
    "get_telemetry_usage",
    "list_telemetry_traces",
    "search_telemetry_actions",
]

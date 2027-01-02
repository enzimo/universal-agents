"""Rich telemetry capture helpers for per-turn metrics, correlated tool actions, and OTLP spans.

Privacy and correctness invariants:
- Owner and visibility scope derive strictly from verified task identity: ``TaskInfo.owner_person_id``
  (decided once at task admission from verified signed context) or, when no ``TaskInfo`` exists,
  ``custom_agents.access_runtime.verified_person_id`` (C05, C86). Any unverified person claim
  (``PERSON_GATEWAY_FIELDS`` or ``RequesterType.USER_REQUESTER``) fails closed to
  ``private_unowned`` — never ``team`` or ``system``.
- Previews are bounded *before* running ``SensitiveContentRules.redact`` (with a 2,048-char
  margin beyond the largest configured preview cap so secrets straddling the cut boundary are
  still completely redacted) and run in a single pass so multi-MB outputs or binary media blocks
  redact in milliseconds on the event loop (C89).
- ``input_fingerprint`` is a deterministic SHA-256 of ``(tool_name, tool_input)`` used for
  same-action retry correlation and is classified as free-text / owner-private in analytics (C91).
- All integer metrics are emitted as whole Python ``int`` (never float) and booleans as ``bool``
  to match the strict Rust ``ua-telemetry`` JSON wire contract (C80).
- Correlated tool-action emission runs fire-and-forget and never alters or delays access decisions
  or tool execution (C06).
"""

from __future__ import annotations

from ua_kernel.telemetry_context import TelemetryContext

import hashlib
import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Optional
from uuid import uuid4

from custom_agents._ports import RUNTIME_TRACING_PORT
from custom_messages.contracts.routing_v1 import PERSON_GATEWAY_FIELDS
from custom_messages.enums import RequesterType
from ua_kernel.knowledge.sensitive_content import SensitiveContentRules
from ua_kernel.model_request_options import normalize_model_provider

LOGGER = logging.getLogger(__name__)

DEFAULT_PREVIEW_MAX_CHARS = 512
DEFAULT_DEBUG_PREVIEW_MAX_CHARS = 4096
# Margin past the largest requested preview cap so secrets straddling the cut boundary
# (JWTs, PEM headers, URLs with embedded credentials, etc.) are fully redacted before slicing.
_REDACTION_BOUNDARY_MARGIN_CHARS = 2048
_DEFAULT_RULES = SensitiveContentRules()

_SYSTEM_AGENT_TYPES = frozenset({"InternalImprovementAgent"})
_MEDIA_BLOCK_KEYS = ("image", "document", "video", "audio")
_SCHEDULE_PERMIT_PREFIXES = ("schedule_owner_permit:", "schedule_permit:")


@dataclass(frozen=True)
class TelemetryCaptureSettings:
    """Per-agent privacy and preview bounds for rich telemetry emission."""

    preview_max_chars: int = DEFAULT_PREVIEW_MAX_CHARS
    debug_preview_enabled: bool = False
    debug_preview_max_chars: int = DEFAULT_DEBUG_PREVIEW_MAX_CHARS
    rules: SensitiveContentRules = field(default_factory=lambda: _DEFAULT_RULES)


@dataclass(frozen=True)
class PreparedPreview:
    """Pre-computed, bounded, redacted previews and payload byte count for one value.

    ``raw_bytes`` is exact for text, binary, and bounded structured payloads, and uses O(1)
    sampling when a deeply populated container exceeds the preview budget so large JSON tool
    results never stall the event loop (C89, C93).
    """

    preview: Optional[str]
    debug_preview: Optional[str]
    redaction_applied: bool
    raw_bytes: int


@dataclass(frozen=True)
class StrandsMetricsSnapshot:
    """Pre-invocation snapshot of cumulative Strands metrics so per-call deltas are exact (C88)."""

    latency_ms: int = 0
    tool_call_count: int = 0
    invocation_count: int = 0


def build_telemetry_redaction_rules(knowledge_config: Any = None) -> SensitiveContentRules:
    """Build ``SensitiveContentRules`` reusing ``runtime_settings.knowledge.knowledge_settings`` (C16, C91)."""

    if knowledge_config is None:
        return _DEFAULT_RULES
    try:
        from runtime_settings.knowledge import knowledge_settings

        settings = knowledge_settings(knowledge_config)
        patterns = [
            (pattern.name, pattern.pattern)
            for pattern in settings.sensitive_content.blocked_patterns
        ]
        if not patterns:
            return _DEFAULT_RULES
        return SensitiveContentRules.from_patterns(patterns)
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning(
            "Invalid custom sensitive_content.blocked_patterns for telemetry capture; falling back "
            "to fixed rules. event=telemetry_redaction_rules_fallback error=%s",
            exc,
        )
        return _DEFAULT_RULES


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _utf8_len(text: str) -> int:
    # CPython stores an ASCII flag on PyUnicodeObject so isascii() is O(1) and avoids allocation.
    if text.isascii():
        return len(text)
    return len(text.encode("utf-8", errors="replace"))


def _describe_media_block(mapping: Mapping[str, Any]) -> Optional[tuple[str, int]]:
    """Return ``(descriptor, byte_len)`` if ``mapping`` is a Strands binary media block."""

    for media_kind in _MEDIA_BLOCK_KEYS:
        if media_kind not in mapping or len(mapping) != 1:
            continue
        inner = mapping.get(media_kind)
        if not isinstance(inner, Mapping):
            continue
        source = inner.get("source")
        if not isinstance(source, Mapping):
            continue
        raw_bytes = source.get("bytes")
        if isinstance(raw_bytes, (bytes, bytearray, memoryview)):
            fmt = str(inner.get("format") or "binary").strip() or "binary"
            n = len(raw_bytes)
            return f"<{media_kind}/{fmt}, {n:,} bytes>", n
    return None


def _estimate_value_bytes(value: Any, *, depth: int = 0) -> int:
    """Fast O(1)-bounded byte estimate for large containers once the preview budget is full (C93)."""

    if value is None:
        return 4
    if isinstance(value, bool):
        return 4 if value else 5
    if isinstance(value, (int, float)):
        return len(str(value))
    if isinstance(value, str):
        return _utf8_len(value) + 2
    if isinstance(value, (bytes, bytearray, memoryview)):
        return len(value)
    if depth >= 6:
        return 16
    if isinstance(value, Mapping):
        media = _describe_media_block(value)
        if media is not None:
            return media[1]
        n = len(value)
        if n == 0:
            return 2
        sample_limit = 8
        sample_bytes = 0
        sampled = 0
        for k, v in value.items():
            sample_bytes += _utf8_len(str(k)) + 4 + _estimate_value_bytes(v, depth=depth + 1)
            sampled += 1
            if sampled >= sample_limit:
                break
        return 2 + int(round((sample_bytes / sampled) * n)) + max(0, (n - 1) * 2)
    if isinstance(value, (list, tuple)):
        n = len(value)
        if n == 0:
            return 2
        sample_limit = 8
        sample_bytes = 0
        sampled = min(n, sample_limit)
        for idx in range(sampled):
            sample_bytes += _estimate_value_bytes(value[idx], depth=depth + 1)
        return 2 + int(round((sample_bytes / sampled) * n)) + max(0, (n - 1) * 2)
    return _utf8_len(str(value))


class _BoundedPreviewCollector:
    """Collect a bounded deterministic preview string with O(1)-capped byte accounting (C89, C93)."""

    __slots__ = ("_budget", "_collected", "_parts", "total_bytes")

    def __init__(self, char_budget: int) -> None:
        self._budget = max(0, int(char_budget))
        self._collected = 0
        self._parts: list[str] = []
        self.total_bytes = 0

    def _append(self, text: str) -> None:
        remaining = self._budget - self._collected
        if remaining <= 0 or not text:
            return
        if len(text) <= remaining:
            self._parts.append(text)
            self._collected += len(text)
        else:
            self._parts.append(text[:remaining])
            self._collected = self._budget

    def visit(self, value: Any, *, depth: int = 0) -> None:
        if self._collected >= self._budget:
            self.total_bytes += _estimate_value_bytes(value, depth=0)
            return
        if value is None:
            self.total_bytes += 4
            self._append("null")
            return
        if isinstance(value, bool):
            token = "true" if value else "false"
            self.total_bytes += len(token)
            self._append(token)
            return
        if isinstance(value, (int, float)):
            token = json.dumps(value) if (isinstance(value, int) or math.isfinite(value)) else "null"
            self.total_bytes += len(token)
            self._append(token)
            return
        if isinstance(value, str):
            remaining = self._budget - self._collected
            if depth == 0:
                self.total_bytes += _utf8_len(value)
                if remaining > 0:
                    self._append(value[:remaining])
            else:
                if len(value) <= remaining + 16:
                    encoded = json.dumps(value, ensure_ascii=False)
                    self.total_bytes += _utf8_len(encoded)
                    if remaining > 0:
                        self._append(encoded)
                else:
                    # Quote only the needed prefix so a 5 MB nested string never allocates 5 MB.
                    self.total_bytes += _utf8_len(value) + 2
                    if remaining > 0:
                        encoded = json.dumps(value[: remaining + 16], ensure_ascii=False)
                        self._append(encoded)
            return
        if isinstance(value, (bytes, bytearray, memoryview)):
            n = len(value)
            self.total_bytes += n
            descriptor = f"<binary {n:,} bytes>"
            self._append(descriptor if depth == 0 else json.dumps(descriptor))
            return
        if isinstance(value, Mapping):
            media = _describe_media_block(value)
            if media is not None:
                descriptor, byte_len = media
                self.total_bytes += byte_len
                self._append(descriptor if depth == 0 else json.dumps(descriptor))
                return
            if depth >= 16:
                fallback = "<nested>"
                self.total_bytes += len(fallback)
                self._append(json.dumps(fallback))
                return
            self.total_bytes += 2  # {}
            self._append("{")
            total_keys = len(value)
            # Only sort keys for normal-sized mappings (<= 64 keys) so a 100k-key mapping
            # never pays O(n log n) sorting cost on the agent event loop (C100).
            if total_keys <= 64:
                items_iter = iter(sorted(value.items(), key=lambda kv: str(kv[0])))
            else:
                items_iter = iter(value.items())
            for idx, (k, v) in enumerate(items_iter):
                if self._collected >= self._budget:
                    remaining_count = total_keys - idx
                    sample_bytes = _utf8_len(str(k)) + 6 + _estimate_value_bytes(v, depth=0)
                    sampled = 1
                    for rk, rv in items_iter:
                        sample_bytes += _utf8_len(str(rk)) + 6 + _estimate_value_bytes(rv, depth=0)
                        sampled += 1
                        if sampled >= 8:
                            break
                    self.total_bytes += int(round((sample_bytes / sampled) * remaining_count))
                    return
                if idx > 0:
                    self.total_bytes += 2  # ", "
                    self._append(", ")
                key_str = str(k)
                key_json = json.dumps(key_str, ensure_ascii=False)
                self.total_bytes += _utf8_len(key_json) + 2  # ": "
                self._append(key_json)
                self._append(": ")
                self.visit(v, depth=depth + 1)
            self._append("}")
            return
        if isinstance(value, (list, tuple)):
            if depth >= 16:
                fallback = "<nested>"
                self.total_bytes += len(fallback)
                self._append(json.dumps(fallback))
                return
            self.total_bytes += 2  # []
            self._append("[")
            total_len = len(value)
            for idx, item in enumerate(value):
                if self._collected >= self._budget:
                    # Estimate remaining list items in O(1) without walking 100k rows!
                    remaining_count = total_len - idx
                    sample_count = min(remaining_count, 8)
                    sample_bytes = sum(
                        _estimate_value_bytes(value[idx + offset], depth=0) + 2
                        for offset in range(sample_count)
                    )
                    self.total_bytes += int(round((sample_bytes / sample_count) * remaining_count))
                    return
                if idx > 0:
                    self.total_bytes += 2
                    self._append(", ")
                self.visit(item, depth=depth + 1)
            self._append("]")
            return
        text = str(value)
        self.total_bytes += _utf8_len(text)
        remaining = self._budget - self._collected
        if remaining > 0:
            snippet = text[: remaining + 16]
            self._append(snippet if depth == 0 else json.dumps(snippet, ensure_ascii=False))

    def finish(self) -> tuple[str, int]:
        return "".join(self._parts), self.total_bytes


def _truncate_chars(text: str, max_chars: int) -> str:
    limit = max(0, int(max_chars))
    if limit == 0 or not text:
        return ""
    if len(text) <= limit:
        return text
    if limit == 1:
        return "…"
    return text[: limit - 1] + "…"


def prepare_preview(
    raw: Any,
    *,
    capture_settings: Optional[TelemetryCaptureSettings] = None,
) -> PreparedPreview:
    """Compute bounded redacted default + optional debug previews in a single fast pass (C89)."""

    if raw is None:
        return PreparedPreview(
            preview=None,
            debug_preview=None,
            redaction_applied=False,
            raw_bytes=0,
        )
    settings = capture_settings or TelemetryCaptureSettings()
    effective_max = settings.preview_max_chars
    if settings.debug_preview_enabled:
        effective_max = max(effective_max, settings.debug_preview_max_chars)
    window_budget = effective_max + _REDACTION_BOUNDARY_MARGIN_CHARS

    collector = _BoundedPreviewCollector(window_budget)
    collector.visit(raw, depth=0)
    snippet, raw_bytes = collector.finish()
    if not snippet:
        return PreparedPreview(
            preview="",
            debug_preview="" if settings.debug_preview_enabled else None,
            redaction_applied=False,
            raw_bytes=raw_bytes,
        )
    redacted, changed = settings.rules.redact(snippet)
    preview = _truncate_chars(redacted, settings.preview_max_chars)
    debug_preview = (
        _truncate_chars(redacted, settings.debug_preview_max_chars)
        if settings.debug_preview_enabled
        else None
    )
    return PreparedPreview(
        preview=preview,
        debug_preview=debug_preview,
        redaction_applied=changed,
        raw_bytes=raw_bytes,
    )


def redact_and_cap_preview(
    raw: Any,
    *,
    max_chars: int = DEFAULT_PREVIEW_MAX_CHARS,
    rules: SensitiveContentRules | None = None,
) -> tuple[Optional[str], bool, int]:
    """Serialize (bounded), redact via ``SensitiveContentRules``, and cap a preview (C89).

    Returns ``(preview_or_none, redaction_applied, raw_utf8_bytes)``.
    """

    prepared = prepare_preview(
        raw,
        capture_settings=TelemetryCaptureSettings(
            preview_max_chars=max(0, int(max_chars)),
            debug_preview_enabled=False,
            rules=rules or _DEFAULT_RULES,
        ),
    )
    return prepared.preview, prepared.redaction_applied, prepared.raw_bytes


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


def _update_fingerprint_hasher(hasher: "hashlib._Hash", value: Any, *, depth: int = 0) -> None:
    """Stream deterministic representation into ``hasher`` without giant string allocations."""

    if value is None:
        hasher.update(b"N;")
    elif isinstance(value, bool):
        hasher.update(b"B1;" if value else b"B0;")
    elif isinstance(value, int):
        hasher.update(f"I{value};".encode("ascii"))
    elif isinstance(value, float):
        hasher.update(f"F{value!r};".encode("ascii"))
    elif isinstance(value, str):
        encoded = value.encode("utf-8", errors="replace")
        hasher.update(f"S{len(encoded)}:".encode("ascii"))
        hasher.update(encoded)
        hasher.update(b";")
    elif isinstance(value, (bytes, bytearray, memoryview)):
        raw_mv = memoryview(value)
        hasher.update(f"Y{len(raw_mv)}:".encode("ascii"))
        hasher.update(raw_mv)
        hasher.update(b";")
    elif isinstance(value, Mapping):
        if depth >= 16:
            hasher.update(b"M*;")
            return
        hasher.update(b"M{")
        for k, v in sorted(value.items(), key=lambda kv: str(kv[0])):
            _update_fingerprint_hasher(hasher, str(k), depth=depth + 1)
            hasher.update(b"=")
            _update_fingerprint_hasher(hasher, v, depth=depth + 1)
        hasher.update(b"};")
    elif isinstance(value, (list, tuple)):
        if depth >= 16:
            hasher.update(b"L*;")
            return
        hasher.update(b"L[")
        for item in value:
            _update_fingerprint_hasher(hasher, item, depth=depth + 1)
        hasher.update(b"];")
    else:
        encoded = str(value).encode("utf-8", errors="replace")
        hasher.update(f"O{len(encoded)}:".encode("ascii"))
        hasher.update(encoded)
        hasher.update(b";")


def compute_input_fingerprint(tool_name: str, tool_input: Any) -> str:
    """Return a deterministic SHA-256 fingerprint of ``(tool_name, tool_input)`` (C06, C91).

    Classified as owner-private / free-text in analytics APIs (returned only to the owning person
    and administrators) so cross-user input probing is not possible.
    """

    hasher = hashlib.sha256()
    hasher.update(str(tool_name).encode("utf-8", errors="replace"))
    hasher.update(b"|")
    _update_fingerprint_hasher(hasher, tool_input, depth=0)
    return f"fp_{hasher.hexdigest()[:24]}"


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


def _clean_optional_str(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _extract_schedule_id_from_meta(meta: Any) -> Optional[str]:
    """Extract ``schedule_id`` from ``GatewayContext.schedule_run`` (real ``ScheduleRunIdentityV1``)."""

    gw = getattr(meta, "gateway_context", None) if meta is not None else None
    sched_run = getattr(gw, "schedule_run", None) if gw is not None else None
    if sched_run is None:
        return None
    direct = _clean_optional_str(getattr(sched_run, "schedule_id", None))
    if direct:
        return direct
    permit = getattr(sched_run, "permit", None)
    if permit is not None:
        permit_sched = _clean_optional_str(getattr(permit, "schedule_id", None))
        if permit_sched:
            return permit_sched
        bound_to = getattr(permit, "bound_to", None)
        bound_id = _clean_optional_str(getattr(bound_to, "id", None))
        if bound_id:
            for prefix in _SCHEDULE_PERMIT_PREFIXES:
                if bound_id.startswith(prefix):
                    candidate = bound_id[len(prefix) :].strip()
                    if candidate:
                        return candidate
    return None


def _has_unverified_person_claim(metas: list[Any]) -> bool:
    """Return True when any meta carries a person claim from ``PERSON_GATEWAY_FIELDS`` or ``USER_REQUESTER``."""

    for meta in metas:
        gw = getattr(meta, "gateway_context", None)
        if gw is not None:
            for field_name in PERSON_GATEWAY_FIELDS:
                val = getattr(gw, field_name, None)
                if isinstance(val, str):
                    if val.strip():
                        return True
                elif val is not None:
                    return True
        req_type = getattr(meta, "requester_type", None)
        if req_type == RequesterType.USER_REQUESTER:
            return True
        req_val = getattr(req_type, "value", req_type)
        if isinstance(req_val, str) and req_val.strip().lower() == RequesterType.USER_REQUESTER.value:
            return True
    return False


def _is_system_origin(agent: Any, metas: list[Any]) -> bool:
    """Return True only for genuine system-origin work (never a person's ``schedule_run``)."""

    if agent is not None:
        named_type = _clean_optional_str(getattr(agent, "named_agent_type", None))
        if named_type and named_type in _SYSTEM_AGENT_TYPES:
            return True
    for meta in metas:
        req_type = getattr(meta, "requester_type", None)
        if req_type in (RequesterType.TIMER_REQUESTER, RequesterType.SELF_REQUESTER):
            return True
        req_val = getattr(req_type, "value", req_type)
        if isinstance(req_val, str) and req_val.strip().lower() in {
            RequesterType.TIMER_REQUESTER.value,
            RequesterType.SELF_REQUESTER.value,
        }:
            return True
    return False


def _lookup_active_task_and_info_with_status(
    agent: Any,
    *,
    task_id: Optional[str] = None,
    task_info: Any = None,
) -> tuple[Optional[str], Any, Any, bool]:
    """Resolve ``(resolved_task_id, task_info, active_meta, lookup_failed)`` via ``active_task_context`` (F2)."""

    active_tid: Optional[str] = None
    active_meta: Any = None
    lookup_failed = False
    if agent is not None:
        try:
            from custom_agents._ports import TURN_CONTEXT_PORT

            active_tid, active_meta = TURN_CONTEXT_PORT.require().active_task_context(agent)
        except Exception as exc:  # noqa: BLE001 - F2: track failure so callers fail closed
            LOGGER.warning(
                "Active task context lookup failed during telemetry visibility resolution; failing closed. "
                "event=telemetry_visibility_lookup_failed stage=active_task_context error=%s",
                exc,
            )
            lookup_failed = True
            active_tid, active_meta = None, None

    resolved_task_id = _clean_optional_str(task_id) or _clean_optional_str(active_tid)
    resolved_info = task_info
    if resolved_info is None and resolved_task_id and agent is not None:
        tm = getattr(agent, "task_manager", None)
        if tm is not None and hasattr(tm, "get_task_info"):
            try:
                resolved_info = tm.get_task_info(resolved_task_id)
            except Exception as exc:  # noqa: BLE001 - F2: track failure so callers fail closed
                LOGGER.warning(
                    "Task info lookup failed during telemetry visibility resolution; failing closed. "
                    "event=telemetry_visibility_lookup_failed stage=get_task_info task_id=%s error=%s",
                    resolved_task_id,
                    exc,
                )
                lookup_failed = True
                resolved_info = None
    return resolved_task_id, resolved_info, active_meta, lookup_failed


def _lookup_active_task_and_info(
    agent: Any,
    *,
    task_id: Optional[str] = None,
    task_info: Any = None,
) -> tuple[Optional[str], Any, Any]:
    """Resolve ``(resolved_task_id, task_info, active_meta)`` via ``active_task_context(agent)``."""

    resolved_task_id, resolved_info, active_meta, _ = _lookup_active_task_and_info_with_status(
        agent, task_id=task_id, task_info=task_info
    )
    return resolved_task_id, resolved_info, active_meta


def resolve_telemetry_visibility(
    agent: Any,
    *,
    task_id: Optional[str] = None,
    msg_meta: Any = None,
    task_info: Any = None,
) -> tuple[str, Optional[str]]:
    """Derive ``(visibility_scope, owner_canonical_user_id)`` strictly from verified identity (C05, C86, F2).

    Prefers ``TaskInfo.owner_person_id`` (decided once at task admission from verified signed
    identity) and falls back to ``verified_person_id(agent)`` only when no ``TaskInfo`` exists.
    Any lookup/verification exception or unverified person claim fails closed immediately to
    ``("private_unowned", None)``.
    """

    _, resolved_info, active_meta, lookup_failed = _lookup_active_task_and_info_with_status(
        agent, task_id=task_id, task_info=task_info
    )
    if lookup_failed:
        return "private_unowned", None

    metas: list[Any] = []
    for candidate in (
        msg_meta,
        getattr(resolved_info, "meta", None) if resolved_info is not None else None,
        active_meta,
    ):
        if candidate is not None and all(candidate is not existing for existing in metas):
            metas.append(candidate)

    verified_owner: Optional[str] = None
    if resolved_info is not None:
        verified_owner = _clean_optional_str(getattr(resolved_info, "owner_person_id", None))
    elif agent is not None:
        from custom_agents.access_runtime import verified_person_id

        try:
            verified_owner = _clean_optional_str(verified_person_id(agent))
        except Exception as exc:  # noqa: BLE001 - F2: fail closed immediately on verification errors
            LOGGER.warning(
                "Verified person identity lookup failed during telemetry visibility resolution; failing closed. "
                "event=telemetry_visibility_lookup_failed stage=verified_person_id error=%s",
                exc,
            )
            return "private_unowned", None

    if verified_owner:
        return "person", verified_owner

    if _has_unverified_person_claim(metas):
        return "private_unowned", None

    team_id = _clean_optional_str(getattr(agent, "team_id", None)) if agent is not None else None
    if not team_id:
        return "private_unowned", None

    if _is_system_origin(agent, metas):
        return "system", None

    return "team", None


def resolve_telemetry_context(
    agent: Any,
    *,
    task_id: Optional[str] = None,
    msg_meta: Any = None,
    msg_content: Any = None,
    objective_id: Optional[str] = None,
    task_info: Any = None,
) -> TelemetryContext:
    """Resolve verified visibility, owner, and real task lineage once per turn or tool call (C86)."""

    content_tid = _clean_optional_str(getattr(msg_content, "task_id", None))
    resolved_task_id, resolved_info, active_meta = _lookup_active_task_and_info(
        agent,
        task_id=task_id or content_tid,
        task_info=task_info,
    )
    effective_meta = (
        msg_meta
        or (getattr(resolved_info, "meta", None) if resolved_info is not None else None)
        or active_meta
    )
    info_task = getattr(resolved_info, "task", None) if resolved_info is not None else None
    parent_task_id = _clean_optional_str(
        getattr(msg_content, "parent_task_id", None)
    ) or _clean_optional_str(getattr(info_task, "parent_task_id", None))

    top_level_task_id: Optional[str] = None
    tm = getattr(agent, "task_manager", None) if agent is not None else None
    lookup_tid = resolved_task_id or parent_task_id
    if lookup_tid and tm is not None and hasattr(tm, "get_top_level_task_id"):
        try:
            top_level_task_id = _clean_optional_str(tm.get_top_level_task_id(lookup_tid))
        except Exception:  # noqa: BLE001
            top_level_task_id = None
    p1_root = (
        _clean_optional_str(getattr(resolved_info, "protocol1_root_task_id", None))
        if resolved_info is not None
        else None
    )
    if p1_root and (not top_level_task_id or top_level_task_id == resolved_task_id):
        top_level_task_id = p1_root
    if not top_level_task_id:
        top_level_task_id = resolved_task_id

    conversation_id = _clean_optional_str(getattr(effective_meta, "conversation_id", None))
    resolved_objective_id = _clean_optional_str(objective_id) or _clean_optional_str(
        getattr(effective_meta, "objective_id", None)
    )
    schedule_id = _extract_schedule_id_from_meta(effective_meta)

    scope, owner = resolve_telemetry_visibility(
        agent,
        task_id=resolved_task_id,
        msg_meta=effective_meta,
        task_info=resolved_info,
    )
    return TelemetryContext(
        visibility_scope=scope,
        owner_canonical_user_id=owner,
        team_id=_clean_optional_str(getattr(agent, "team_id", None)) if agent is not None else None,
        conversation_id=conversation_id,
        top_level_task_id=top_level_task_id,
        task_id=resolved_task_id,
        parent_task_id=parent_task_id,
        objective_id=resolved_objective_id,
        schedule_id=schedule_id,
        agent_id=_clean_optional_str(getattr(agent, "id", None)) if agent is not None else None,
        agent_name=_clean_optional_str(getattr(agent, "name", None)) if agent is not None else None,
        named_agent_type=_clean_optional_str(getattr(agent, "named_agent_type", None))
        if agent is not None
        else None,
    )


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


def _resolve_event_loop_metrics(source: Any) -> Any:
    if source is None:
        return None
    if hasattr(source, "latest_agent_invocation") or hasattr(source, "accumulated_metrics"):
        return source
    metrics = getattr(source, "metrics", None)
    if metrics is not None:
        return metrics
    return getattr(source, "event_loop_metrics", None)


def latest_invocation_usage_and_cycles(source: Any) -> tuple[dict[str, Any], list[Any]]:
    """Shared reader for the latest Strands ``AgentInvocation`` usage and cycles (C88, C91)."""

    metrics = _resolve_event_loop_metrics(source)
    latest_invocation = getattr(metrics, "latest_agent_invocation", None) if metrics is not None else None
    usage = getattr(latest_invocation, "usage", None)
    cycles = getattr(latest_invocation, "cycles", None)
    return (
        dict(usage) if isinstance(usage, Mapping) else {},
        list(cycles) if isinstance(cycles, (list, tuple)) else [],
    )


def snapshot_strands_metrics(model: Any) -> StrandsMetricsSnapshot:
    """Capture cumulative Strands metrics before an invocation so per-turn deltas are exact (C88)."""

    metrics = _resolve_event_loop_metrics(model)
    if metrics is None:
        return StrandsMetricsSnapshot()
    acc_metrics = getattr(metrics, "accumulated_metrics", None)
    acc_map: Mapping[str, Any] = acc_metrics if isinstance(acc_metrics, Mapping) else {}
    latency_ms = _opt_nonneg_int(_mapping_get_any(acc_map, "latencyMs", "latency_ms")) or 0

    tool_calls = 0
    tool_metrics = getattr(metrics, "tool_metrics", None)
    if isinstance(tool_metrics, Mapping):
        for item in tool_metrics.values():
            call_count = _opt_nonneg_int(getattr(item, "call_count", None))
            if call_count is not None:
                tool_calls += call_count

    invocations = getattr(metrics, "agent_invocations", None)
    invocation_count = len(invocations) if isinstance(invocations, (list, tuple)) else 0
    return StrandsMetricsSnapshot(
        latency_ms=latency_ms,
        tool_call_count=tool_calls,
        invocation_count=invocation_count,
    )


def extract_strands_turn_usage(
    result_or_model: Any,
    *,
    provider: Optional[str] = None,
    model_id: Optional[str] = None,
    before: Optional[StrandsMetricsSnapshot] = None,
) -> dict[str, Optional[int]]:
    """Extract per-invocation token, cache, reasoning, delta latency, cycle, and delta tool counts (C88).

    ``input_tokens`` always includes tokens read from and written to the prompt cache,
    whichever way the provider counts. ``cache_read_tokens`` is ``None`` only when unknown.
    """

    metrics = _resolve_event_loop_metrics(result_or_model)
    invocations = getattr(metrics, "agent_invocations", None) if metrics is not None else None
    after_inv_count = len(invocations) if isinstance(invocations, (list, tuple)) else 0
    latest_inv = getattr(metrics, "latest_agent_invocation", None) if metrics is not None else None

    # If a pre-call snapshot was supplied and Strands did not start a new AgentInvocation
    # (for example, the provider failed before Strands recorded any invocation), do not
    # attribute the previous invocation's tokens to this failed call.
    no_new_invocation = (
        before is not None
        and before.invocation_count > 0
        and after_inv_count <= before.invocation_count
    )

    if no_new_invocation:
        usage: Mapping[str, Any] = {}
        cycles: list[Any] = []
        latest_inv = None
    else:
        inv_usage, cycles = latest_invocation_usage_and_cycles(metrics)
        if inv_usage:
            usage = inv_usage
        elif before is None and metrics is not None and isinstance(getattr(metrics, "accumulated_usage", None), Mapping):
            usage = getattr(metrics, "accumulated_usage")
        else:
            usage = {}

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
    cached_tokens = (cache_read_tokens or 0) + (cache_write_tokens or 0)
    # Anthropic and Bedrock report cached tokens beside the input count, not inside it. Their total
    # includes them, which tells them apart; other totals can differ for unrelated reasons (xAI adds
    # reasoning), so only an exact match counts. More cached tokens than input proves it as well.
    if input_tokens is not None and (
        total_tokens == input_tokens + (output_tokens or 0) + cached_tokens
        or cached_tokens > input_tokens
    ):
        input_tokens += cached_tokens

    if latest_inv is not None:
        cycle_count: Optional[int] = len(cycles)
    elif no_new_invocation:
        cycle_count = 0
    else:
        cycle_count = _opt_nonneg_int(getattr(metrics, "cycle_count", None)) if metrics is not None else None

    if (
        usage
        and input_tokens == 0
        and output_tokens == 0
        and (total_tokens in (None, 0))
        and (cycle_count in (None, 0))
    ):
        input_tokens = None
        output_tokens = None
        total_tokens = None

    # A missing cache read count is a miss, not an unknown, where zeros are left out: by Strands for
    # Anthropic, and by Google's API for Gemini models, also behind LiteLLM.
    # TURN_CACHE_READS_KNOWN_SQL in ua-telemetry applies the same rule to older rows.
    if input_tokens is not None and cache_read_tokens is None:
        normalized_provider = normalize_model_provider(provider)
        if normalized_provider in ("anthropic", "gemini") or "gemini" in str(model_id or "").lower():
            cache_read_tokens = 0

    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens

    acc_metrics = getattr(metrics, "accumulated_metrics", None) if metrics is not None else None
    acc_map: Mapping[str, Any] = acc_metrics if isinstance(acc_metrics, Mapping) else {}
    raw_latency_ms = _opt_nonneg_int(_mapping_get_any(acc_map, "latencyMs", "latency_ms"))
    if before is not None:
        if raw_latency_ms is not None and not no_new_invocation and raw_latency_ms >= before.latency_ms:
            delta_latency = raw_latency_ms - before.latency_ms
            sdk_latency_ms: Optional[int] = delta_latency if (delta_latency > 0 or (cycle_count or 0) > 0) else None
        else:
            sdk_latency_ms = None
    else:
        sdk_latency_ms = raw_latency_ms

    first_token_ms = _opt_nonneg_int(
        _mapping_get_any(acc_map, "timeToFirstByteMs", "time_to_first_token_ms", "first_token_ms")
    )

    tool_call_count: Optional[int] = None
    tool_metrics = getattr(metrics, "tool_metrics", None) if metrics is not None else None
    if isinstance(tool_metrics, Mapping):
        total_calls = 0
        for item in tool_metrics.values():
            call_count = _opt_nonneg_int(getattr(item, "call_count", None))
            if call_count is not None:
                total_calls += call_count
        if before is not None:
            tool_call_count = max(0, total_calls - before.tool_call_count)
        elif tool_metrics:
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
    active_trace_id, active_span_id = RUNTIME_TRACING_PORT.require().current_trace_context()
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
    precomputed_input: Optional[PreparedPreview] = None,
    precomputed_output: Optional[PreparedPreview] = None,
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
    """Construct a JSON-serializable ``TelemetryActionEvent`` with single-pass bounded redaction (C89)."""

    settings = capture_settings or TelemetryCaptureSettings()
    in_prepared = (
        precomputed_input
        if precomputed_input is not None
        else prepare_preview(tool_input, capture_settings=settings)
    )
    out_prepared = (
        precomputed_output
        if precomputed_output is not None
        else prepare_preview(tool_output, capture_settings=settings)
    )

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

    has_input = precomputed_input is not None or tool_input is not None
    has_output = precomputed_output is not None or tool_output is not None
    active_trace_id, active_span_id = RUNTIME_TRACING_PORT.require().current_trace_context()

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
        "redacted_input_preview": in_prepared.preview if has_input else None,
        "redacted_output_preview": out_prepared.preview if has_output else None,
        "debug_input_preview": in_prepared.debug_preview if has_input else None,
        "debug_output_preview": out_prepared.debug_preview if has_output else None,
        "input_bytes": in_prepared.raw_bytes if has_input else None,
        "output_bytes": out_prepared.raw_bytes if has_output else None,
        "redaction_applied": bool(
            in_prepared.redaction_applied or out_prepared.redaction_applied or denial_redacted
        ),
        "trace_id": trace_id or active_trace_id,
        "span_id": span_id or active_span_id,
        "metadata": dict(metadata) if isinstance(metadata, Mapping) else {},
    }


def build_ua_trace_attributes_from_context(
    ctx: TelemetryContext,
    *,
    turn_id: Optional[str] = None,
) -> dict[str, str]:
    """Build allowlisted ``ua.*`` OTLP span attributes from a resolved ``TelemetryContext``."""

    attrs: dict[str, str] = {"ua.visibility_scope": ctx.visibility_scope}
    if ctx.owner_canonical_user_id:
        attrs["ua.owner_canonical_user_id"] = ctx.owner_canonical_user_id

    candidates = {
        "ua.team_id": ctx.team_id,
        "ua.agent_id": ctx.agent_id,
        "ua.agent_name": ctx.agent_name,
        "ua.named_agent_type": ctx.named_agent_type,
        "ua.top_level_task_id": ctx.top_level_task_id,
        "ua.task_id": ctx.task_id,
        "ua.parent_task_id": ctx.parent_task_id,
        "ua.objective_id": ctx.objective_id,
        "ua.turn_id": turn_id,
    }
    for key, value in candidates.items():
        cleaned = _clean_optional_str(value)
        if cleaned:
            attrs[key] = cleaned
    return attrs


def build_ua_trace_attributes(
    agent: Any,
    *,
    turn_id: Optional[str] = None,
    task_id: Optional[str] = None,
    top_level_task_id: Optional[str] = None,
    parent_task_id: Optional[str] = None,
    objective_id: Optional[str] = None,
    msg_meta: Any = None,
) -> dict[str, str]:
    """Build allowlisted ``ua.*`` OTLP span attributes with verified owner/visibility stamping."""

    ctx = resolve_telemetry_context(
        agent,
        task_id=task_id,
        msg_meta=msg_meta,
        objective_id=objective_id,
    )
    if top_level_task_id or parent_task_id:
        ctx = TelemetryContext(
            visibility_scope=ctx.visibility_scope,
            owner_canonical_user_id=ctx.owner_canonical_user_id,
            team_id=ctx.team_id,
            conversation_id=ctx.conversation_id,
            top_level_task_id=_clean_optional_str(top_level_task_id) or ctx.top_level_task_id,
            task_id=ctx.task_id,
            parent_task_id=_clean_optional_str(parent_task_id) or ctx.parent_task_id,
            objective_id=ctx.objective_id,
            schedule_id=ctx.schedule_id,
            agent_id=ctx.agent_id,
            agent_name=ctx.agent_name,
            named_agent_type=ctx.named_agent_type,
        )
    return build_ua_trace_attributes_from_context(ctx, turn_id=turn_id)


def get_agent_capture_settings(agent: Any) -> TelemetryCaptureSettings:
    """Resolve ``TelemetryCaptureSettings`` from ``agent`` with safe defaults."""

    existing = getattr(agent, "telemetry_capture_settings", None)
    if isinstance(existing, TelemetryCaptureSettings):
        return existing
    return TelemetryCaptureSettings(
        preview_max_chars=max(
            64,
            int(
                getattr(
                    agent,
                    "activity_collector_preview_max_chars",
                    DEFAULT_PREVIEW_MAX_CHARS,
                )
                or DEFAULT_PREVIEW_MAX_CHARS
            ),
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
    precomputed_input: Optional[PreparedPreview] = None,
    precomputed_output: Optional[PreparedPreview] = None,
    input_fingerprint: Optional[str] = None,
    task_id: Optional[str] = None,
    telemetry_ctx: Optional[TelemetryContext] = None,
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
        ctx = (
            telemetry_ctx
            if telemetry_ctx is not None
            else resolve_telemetry_context(agent, task_id=task_id)
        )
        record = build_action_record(
            action_id=action_id,
            tool_name=tool_name,
            phase=phase,
            raw_tool_use_id=raw_tool_use_id,
            tool_input=tool_input,
            tool_output=tool_output,
            precomputed_input=precomputed_input,
            precomputed_output=precomputed_output,
            input_fingerprint=input_fingerprint,
            team_id=ctx.team_id,
            owner_canonical_user_id=ctx.owner_canonical_user_id,
            visibility_scope=ctx.visibility_scope,
            conversation_id=ctx.conversation_id,
            top_level_task_id=ctx.top_level_task_id,
            task_id=ctx.task_id or task_id,
            parent_task_id=ctx.parent_task_id,
            objective_id=ctx.objective_id,
            agent_id=ctx.agent_id,
            agent_name=ctx.agent_name,
            named_agent_type=ctx.named_agent_type,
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
    "PreparedPreview",
    "StrandsMetricsSnapshot",
    "TelemetryCaptureSettings",
    "build_action_record",
    "build_telemetry_redaction_rules",
    "build_turn_record",
    "build_ua_trace_attributes",
    "build_ua_trace_attributes_from_context",
    "classify_usage_status",
    "compute_input_fingerprint",
    "derive_action_id",
    "emit_tool_action_safe",
    "extract_strands_turn_usage",
    "get_agent_capture_settings",
    "latest_invocation_usage_and_cycles",
    "prepare_preview",
    "redact_and_cap_preview",
    "resolve_telemetry_context",
    "resolve_telemetry_visibility",
    "snapshot_strands_metrics",
    "utc_now_iso",
]

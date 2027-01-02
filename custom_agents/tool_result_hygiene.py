"""Pure tool-result hygiene classification and replacement payload helpers.

Shared between ingestion-time offloading (``custom_agents.tool_result_offloader``)
and overflow-pressure reduction (``custom_agents.filtered_tool_result_context``).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Dict, Optional

from custom_agents.token_estimation import truncate_to_token_budget
from custom_agents.tool_result_json import summarize_json_text

# Saved results live in state/tool_results, which file tools and the sandbox
# cannot reach; inspect_tool_result_artifact is the one way an agent reads them.
READ_SAVED_RESULT_HINT = (
    "Read parts with inspect_tool_result_artifact("
    'manifest_path=<artifact_manifest_path>, action="read_json", "json_outline", '
    '"read_chars", "head", "grep" or "read_range").'
)
SAVED_RESULT_MESSAGE = f"Full result saved. {READ_SAVED_RESULT_HINT}"
# For a result that was shortened because it could not be saved when it arrived.
SAVED_SHORTENED_RESULT_MESSAGE = (
    f"Only the shortened form of this result was saved; the rest was lost when it arrived. {READ_SAVED_RESULT_HINT}"
)

DEFAULT_SEMANTIC_INGESTION_TRIGGER_TOKENS = 6250
DEFAULT_PRESERVE_HEAD_TOKENS = 300
DEFAULT_PRESERVE_TAIL_TOKENS = 200
DEFAULT_MAX_HYGIENE_PAYLOAD_RATIO = 0.6
MIN_HYGIENE_PREVIEW_TOKENS = 32
_CLASSIFY_SCAN_CHARS = 200_000
_BASE64_RUN_RE = re.compile(r"[A-Za-z0-9+/=]{1200,}")
_BASE64_DATA_URI_RUN_RE = re.compile(r"[A-Za-z0-9+/=]{200,}")
_TIMESTAMP_LOG_RE = re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}")
_TAG_RE = re.compile(r"<[^<>]+>")
_CODE_MODULE_LINE_RE = re.compile(
    r"^\s*(?:import\s|export\s|from\s+\S+\s+import\s|def\s+\w+|class\s+\w+|const\s+\w+\s*=|function\s+\w+|return\s*\()",
    re.MULTILINE,
)

DEFAULT_FILTER_CONFIG: Dict[str, Dict[str, Any]] = {
    "html_document": {"enabled": True, "trigger_tokens": 500},
    "javascript_or_bundle": {"enabled": True, "trigger_tokens": 250},
    "css_or_style_blob": {"enabled": True, "trigger_tokens": 250},
    "base64_or_binary_like": {"enabled": True, "trigger_tokens": 250},
    "minified_or_low_entropy_noise": {"enabled": True, "trigger_tokens": 750},
    "json_large": {
        "enabled": True,
        "trigger_tokens": 7500,
        "comms_json_lenient": True,
        "comms_json_trigger_tokens": 30000,
    },
    "xml_or_svg": {"enabled": True, "trigger_tokens": 1000},
    "log_or_trace": {"enabled": True, "trigger_tokens": 2000},
    "csv_or_table": {"enabled": True, "trigger_tokens": 2000},
    "html_boilerplate_text": {"enabled": True, "trigger_tokens": 1250},
    "agent_transcript": {"enabled": True, "trigger_tokens": 2000},
    "code_file": {"enabled": True, "trigger_tokens": 5000},
}

# Semantic categories carry content the model typically needs to read whole
# when below the per-call budget (e.g. a 2K pytest traceback or 5K source file).
# Their ingestion threshold defaults to max_tokens_per_call (or 6,250 when unset)
# unless an explicit ingestion_trigger_tokens override is configured.
SEMANTIC_FILTER_ORDER: tuple[str, ...] = (
    "json_large",
    "log_or_trace",
    "csv_or_table",
    "agent_transcript",
    "code_file",
)
SEMANTIC_HYGIENE_FILTERS: frozenset[str] = frozenset(SEMANTIC_FILTER_ORDER)

# Pure-noise categories offload eagerly at their low thresholds before the
# model sees them so large markup, bundles, CSS, XML, or binary dumps never
# pollute the cached transcript.
NOISE_FILTER_ORDER: tuple[str, ...] = (
    "html_document",
    "javascript_or_bundle",
    "css_or_style_blob",
    "base64_or_binary_like",
    "minified_or_low_entropy_noise",
    "xml_or_svg",
    "html_boilerplate_text",
)
NOISE_HYGIENE_FILTERS: frozenset[str] = frozenset(NOISE_FILTER_ORDER)

# Content-reading tools that must not be eagerly offloaded at ingestion:
# file_read returns source files the agent explicitly opened, and
# inspect_tool_result_artifact reads bounded slices of already-offloaded results.
EAGER_HYGIENE_EXEMPT_TOOLS: frozenset[str] = frozenset(
    {
        "file_read",
        "inspect_tool_result_artifact",
    }
)

_HTML_DOCUMENT_MARKERS: tuple[str, ...] = (
    "<!doctype html",
    "<html",
    "<head>",
    "<head ",
    "<body>",
    "<body ",
)

_XML_DOCUMENT_MARKERS: tuple[str, ...] = (
    "<?xml",
    "<rss>",
    "<rss ",
    "<feed>",
    "<feed ",
    "<urlset",
    "<sitemapindex",
)

_CSS_PROPERTY_MARKERS: tuple[str, ...] = (
    "@media",
    "font-",
    "display:",
    "color:",
    "margin:",
    "padding:",
)

_JS_BUNDLE_MARKERS: tuple[str, ...] = (
    "<script>",
    "<script ",
    "__next_data__",
    "self.__next_f",
    "self.__webpack",
    "window.__next",
    "window.__webpack",
    "webpackchunk",
    "webpackjsonp",
)

_LOG_TRACE_KEYWORDS: tuple[str, ...] = (
    "Traceback",
    "Exception",
    "Caused by",
    " ERROR ",
    " WARN ",
    " INFO ",
    " DEBUG ",
)

_TRANSCRIPT_ROLE_MARKERS: tuple[str, ...] = (
    "assistant:",
    "user:",
    "tool:",
    "thought:",
    "action:",
    "observation:",
)

_COMMS_JSON_KEYS: frozenset[str] = frozenset(
    {
        "message_class",
        "msg_header",
        "msg_meta",
        "msg_content",
        "selected_message_type",
        "task_id",
        "task",
        "task_query",
    }
)


@dataclass(frozen=True)
class HygieneDecision:
    """Matched hygiene category and human-readable reason for an offloaded text block."""

    filter_name: str
    reason: str


@dataclass(frozen=True)
class _TextMetrics:
    """Precomputed structural ratios shared across hygiene classification passes."""

    markup_ratio: float
    long_line_ratio: float
    space_ratio: float


_UNMATCHED = object()


def positive_int(value: Any) -> Optional[int]:
    """Return ``int(value)`` when strictly positive, else ``None``."""

    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def parse_managed_replacement(text: str) -> Optional[Dict[str, Any]]:
    """Decode an existing offloaded, filtered, or warning JSON payload if present."""

    if not isinstance(text, str):
        return None
    stripped = text.lstrip()
    if not stripped.startswith("{"):
        return None
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError, RecursionError):
        return None
    if isinstance(parsed, dict) and (
        parsed.get("filtered_tool_result")
        or parsed.get("offloaded_tool_result")
        or parsed.get("inner_loop_context_warning")
    ):
        return parsed
    return None


def merged_filter_config(filters: Optional[Mapping[str, Any]], name: str) -> Dict[str, Any]:
    """Merge an operator filter override over the built-in default for ``name``."""

    defaults = dict(DEFAULT_FILTER_CONFIG.get(name, {}))
    override = filters.get(name) if isinstance(filters, Mapping) else None
    if isinstance(override, Mapping):
        defaults.update(override)
    return defaults


def resolve_ingestion_trigger_tokens(
    name: str,
    filter_config: Mapping[str, Any],
    *,
    max_tokens_per_call: Optional[int],
    semantic: Optional[bool] = None,
) -> int:
    """Resolve the token threshold for ingestion-time offloading of ``name``.

    Explicit ``ingestion_trigger_tokens`` always wins. Otherwise pure-noise
    categories use their low ``trigger_tokens`` eagerly, while semantic
    categories default to ``max(max_tokens_per_call or 6250, trigger_tokens)``
    so normal tracebacks and source reads reach the model whole. Pass
    ``semantic=True`` or ``semantic=False`` to override the category default
    (for example, readable HTML fragments use the semantic floor even though
    ``html_document`` is normally a noise filter).
    """

    explicit = positive_int(filter_config.get("ingestion_trigger_tokens"))
    if explicit is not None:
        return explicit
    base_trigger = positive_int(filter_config.get("trigger_tokens")) or 1
    use_semantic = (
        name in SEMANTIC_HYGIENE_FILTERS if semantic is None else semantic
    )
    if use_semantic:
        semantic_floor = positive_int(max_tokens_per_call) or DEFAULT_SEMANTIC_INGESTION_TRIGGER_TOKENS
        return max(semantic_floor, base_trigger)
    return base_trigger


def classify_tool_result_text(
    text: str,
    *,
    filters: Optional[Mapping[str, Any]] = None,
    estimate_tokens: Callable[[str], int],
    text_tokens: Optional[int] = None,
    max_tokens_per_call: Optional[int] = DEFAULT_SEMANTIC_INGESTION_TRIGGER_TOKENS,
) -> Optional[HygieneDecision]:
    """Classify a tool-result text block against all 12 hygiene categories.

    Valid structured JSON is checked first so compact single-line JSON and
    communications payloads are never misrouted to minified-noise detectors.
    Otherwise, payloads with high markup density (markup character ratio at
    least 0.30) or long lines combined with a strong bundle/binary marker
    (webpack/Next markers, ``<script``, or a long base64 run) run the
    pure-noise pass first so HTML pages containing inline ``||`` expressions or
    repeated timestamps and bundled scripts still offload eagerly. Clean text
    — including long-line transcripts, JSON-lines logs, and wide CSV exports —
    runs semantic categories first so tracebacks, logs, tables, transcripts,
    source files, and diffs below their ingestion threshold reach the model
    whole.
    """

    if not text:
        return None
    token_count = text_tokens if text_tokens is not None else estimate_tokens(text)
    normalized = text[:_CLASSIFY_SCAN_CHARS]
    lower = normalized.lower()

    json_decision = _classify_json_semantic(
        text=text,
        filters=filters,
        token_count=token_count,
        max_tokens_per_call=max_tokens_per_call,
    )
    if json_decision is not _UNMATCHED:
        return json_decision  # type: ignore[return-value]

    metrics = _measure_text_metrics(normalized)
    is_minified_or_compact = (
        metrics.long_line_ratio > 0.30 or metrics.space_ratio < 0.08
    )
    has_document_markup = any(
        marker in lower for marker in _HTML_DOCUMENT_MARKERS
    ) or any(marker in lower for marker in _XML_DOCUMENT_MARKERS)
    noise_first = (
        metrics.markup_ratio >= 0.30
        and (
            has_document_markup
            or is_minified_or_compact
            or not _looks_like_code_module(normalized)
        )
    ) or (
        metrics.long_line_ratio > 0.30
        and _has_strong_bundle_or_binary_marker(normalized, lower)
    )

    if noise_first:
        noise_decision = _classify_noise(
            normalized=normalized,
            lower=lower,
            metrics=metrics,
            filters=filters,
            token_count=token_count,
            max_tokens_per_call=max_tokens_per_call,
        )
        if noise_decision is not None:
            return noise_decision
        semantic_after_noise = _classify_non_json_semantic(
            normalized=normalized,
            lower=lower,
            metrics=metrics,
            filters=filters,
            token_count=token_count,
            max_tokens_per_call=max_tokens_per_call,
        )
        if semantic_after_noise is not _UNMATCHED:
            return semantic_after_noise  # type: ignore[return-value]
        return _classify_readable_html_fragment(
            normalized=normalized,
            lower=lower,
            metrics=metrics,
            filters=filters,
            token_count=token_count,
            max_tokens_per_call=max_tokens_per_call,
        )

    semantic_decision = _classify_non_json_semantic(
        normalized=normalized,
        lower=lower,
        metrics=metrics,
        filters=filters,
        token_count=token_count,
        max_tokens_per_call=max_tokens_per_call,
    )
    if semantic_decision is not _UNMATCHED:
        return semantic_decision  # type: ignore[return-value]

    return _classify_noise(
        normalized=normalized,
        lower=lower,
        metrics=metrics,
        filters=filters,
        token_count=token_count,
        max_tokens_per_call=max_tokens_per_call,
    )


def _classify_json_semantic(
    *,
    text: str,
    filters: Optional[Mapping[str, Any]],
    token_count: int,
    max_tokens_per_call: Optional[int],
) -> object:
    stripped = text.strip()
    if not stripped.startswith(("{", "[")):
        return _UNMATCHED
    try:
        parsed = json.loads(stripped)
    except (TypeError, ValueError, RecursionError):
        return _UNMATCHED
    if not _json_large_signal(parsed):
        return _UNMATCHED
    filter_config = merged_filter_config(filters, "json_large")
    if not filter_config.get("enabled", True):
        return None
    threshold = resolve_ingestion_trigger_tokens(
        "json_large",
        filter_config,
        max_tokens_per_call=max_tokens_per_call,
    )
    if bool(filter_config.get("comms_json_lenient", True)) and _looks_like_comms_json(parsed):
        comms_trigger = positive_int(filter_config.get("comms_json_trigger_tokens")) or 30000
        if token_count < max(threshold, comms_trigger):
            return None
    if token_count >= threshold:
        return HygieneDecision(
            filter_name="json_large",
            reason="large or repetitive JSON payload detected",
        )
    return None


def _classify_non_json_semantic(
    *,
    normalized: str,
    lower: str,
    metrics: _TextMetrics,
    filters: Optional[Mapping[str, Any]],
    token_count: int,
    max_tokens_per_call: Optional[int],
) -> object:
    for name in SEMANTIC_FILTER_ORDER:
        if name == "json_large":
            continue
        matcher = _SIMPLE_MATCHERS.get(name)
        if matcher is None:
            continue
        structural_reason = matcher(normalized, lower, metrics)
        if structural_reason is None:
            continue
        filter_config = merged_filter_config(filters, name)
        if not filter_config.get("enabled", True):
            return None
        threshold = resolve_ingestion_trigger_tokens(
            name,
            filter_config,
            max_tokens_per_call=max_tokens_per_call,
        )
        if token_count >= threshold:
            return HygieneDecision(filter_name=name, reason=structural_reason)
        return None
    return _UNMATCHED


def _classify_readable_html_fragment(
    *,
    normalized: str,
    lower: str,
    metrics: _TextMetrics,
    filters: Optional[Mapping[str, Any]],
    token_count: int,
    max_tokens_per_call: Optional[int],
) -> Optional[HygieneDecision]:
    """Classify large readable HTML fragments at the semantic ingestion threshold.

    Full HTML documents and compact/minified tag dumps are handled eagerly by
    ``_match_html_document``. Pretty-printed markup partials (such as scraped
    article bodies, HTML tables, or template partials without ``<html>`` or
    ``<body>`` wrappers) stay whole below the semantic threshold and offload
    under ``html_document`` once they reach it.
    """

    if metrics.markup_ratio < 0.30 or _looks_like_code_module(normalized):
        return None
    if (
        any(marker in lower for marker in _XML_DOCUMENT_MARKERS)
        or "<svg>" in lower
        or "<svg " in lower
    ):
        return None
    if not _has_at_least_n_tags(normalized, minimum=8):
        return None
    filter_config = merged_filter_config(filters, "html_document")
    if not filter_config.get("enabled", True):
        return None
    threshold = resolve_ingestion_trigger_tokens(
        "html_document",
        filter_config,
        max_tokens_per_call=max_tokens_per_call,
        semantic=True,
    )
    if token_count >= threshold:
        return HygieneDecision(
            filter_name="html_document",
            reason="large HTML fragment detected",
        )
    return None


def _has_at_least_n_tags(text: str, *, minimum: int) -> bool:
    count = 0
    for _ in _TAG_RE.finditer(text):
        count += 1
        if count >= minimum:
            return True
    return False


def _classify_noise(
    *,
    normalized: str,
    lower: str,
    metrics: _TextMetrics,
    filters: Optional[Mapping[str, Any]],
    token_count: int,
    max_tokens_per_call: Optional[int],
) -> Optional[HygieneDecision]:
    for name in NOISE_FILTER_ORDER:
        filter_config = merged_filter_config(filters, name)
        if not filter_config.get("enabled", True):
            continue
        threshold = resolve_ingestion_trigger_tokens(
            name,
            filter_config,
            max_tokens_per_call=max_tokens_per_call,
        )
        if token_count < threshold:
            continue
        matcher = _SIMPLE_MATCHERS.get(name)
        if matcher is None:
            continue
        reason = matcher(normalized, lower, metrics)
        if reason:
            return HygieneDecision(filter_name=name, reason=reason)
    return None


def serialize_hygiene_replacement_payload(payload: Mapping[str, Any]) -> str:
    """Serialize a hygiene replacement payload deterministically for budgeting and model output."""

    return json.dumps(payload, indent=2, sort_keys=True)


def build_hygiene_replacement_payload(
    *,
    filter_name: str,
    reason: str,
    text: str,
    artifact_path: str,
    estimate_tokens: Callable[[str], int],
    preserve_head_tokens: int = DEFAULT_PRESERVE_HEAD_TOKENS,
    preserve_tail_tokens: int = DEFAULT_PRESERVE_TAIL_TOKENS,
    artifact_only: bool = False,
    original_chars: Optional[int] = None,
    original_tokens: Optional[int] = None,
    include_offloaded_flag: bool = False,
    tool_name: Optional[str] = None,
    tool_use_id: Optional[str] = None,
    artifact_dir: Optional[str] = None,
    max_payload_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """Build the compact JSON replacement object pointing to a stored artifact manifest."""

    resolved_original_tokens = (
        original_tokens if original_tokens is not None else estimate_tokens(text)
    )
    resolved_original_chars = original_chars if original_chars is not None else len(text)
    head_budget, tail_budget = _bounded_preview_budgets(
        original_tokens=resolved_original_tokens,
        preserve_head_tokens=preserve_head_tokens,
        preserve_tail_tokens=preserve_tail_tokens,
        artifact_only=artifact_only,
    )
    head, tail, retained_tokens = _build_preview_fields(
        text=text,
        original_tokens=resolved_original_tokens,
        head_budget=head_budget,
        tail_budget=tail_budget,
        estimate_tokens=estimate_tokens,
    )
    payload: Dict[str, Any] = {
        "filtered_tool_result": True,
        "filter": filter_name,
        "reason": reason,
        "message": SAVED_RESULT_MESSAGE,
        "artifact_manifest_path": str(artifact_path),
        "original_chars": resolved_original_chars,
        "original_tokens": resolved_original_tokens,
        "retained_tokens": retained_tokens,
        "artifact_only": artifact_only,
        "head": head,
        "tail": tail,
    }
    if include_offloaded_flag:
        payload["offloaded_tool_result"] = True
    if tool_name is not None:
        payload["tool_name"] = tool_name
    if tool_use_id is not None:
        payload["tool_use_id"] = tool_use_id
    if artifact_dir is not None:
        payload["artifact_dir"] = str(artifact_dir)
    if not artifact_only and resolved_original_tokens >= 400:
        outline_budget = min(2600, max(250, resolved_original_chars // 12))
        outline_result = summarize_json_text(text, max_chars_budget=outline_budget)
        if outline_result is not None:
            outline, outline_truncated = outline_result
            payload["json_outline"] = outline
            payload["json_outline_truncated"] = outline_truncated
    if (
        max_payload_tokens is not None
        and not artifact_only
        and (head_budget + tail_budget) > 0
    ):
        initial_tokens = estimate_tokens(serialize_hygiene_replacement_payload(payload))
        if initial_tokens > max_payload_tokens:
            _fit_preview_to_max_payload_tokens(
                payload,
                text=text,
                original_tokens=resolved_original_tokens,
                head_budget=head_budget,
                tail_budget=tail_budget,
                max_payload_tokens=max_payload_tokens,
                initial_tokens=initial_tokens,
                estimate_tokens=estimate_tokens,
            )
    return payload


def _build_preview_fields(
    *,
    text: str,
    original_tokens: int,
    head_budget: int,
    tail_budget: int,
    estimate_tokens: Callable[[str], int],
) -> tuple[str, str, int]:
    head = (
        truncate_to_token_budget(text, max_tokens=head_budget, estimate=estimate_tokens)
        if head_budget > 0
        else ""
    )
    tail = (
        truncate_to_token_budget(
            text,
            max_tokens=tail_budget,
            estimate=estimate_tokens,
            from_tail=True,
        )
        if tail_budget > 0 and original_tokens > head_budget
        else ""
    )
    return head, tail, estimate_tokens(head) + estimate_tokens(tail)


def _scale_preview_budgets(
    *,
    head_tokens: int,
    tail_tokens: int,
    max_retained: int,
) -> tuple[int, int]:
    head = max(0, int(head_tokens))
    tail = max(0, int(tail_tokens))
    total = head + tail
    if total == 0 or max_retained <= 0:
        return 0, 0
    if total <= max_retained:
        return head, tail
    scaled_head = max(1, (head * max_retained) // total) if head > 0 else 0
    scaled_tail = max(0, max_retained - scaled_head) if tail > 0 else 0
    return scaled_head, scaled_tail


def _fit_preview_to_max_payload_tokens(
    payload: Dict[str, Any],
    *,
    text: str,
    original_tokens: int,
    head_budget: int,
    tail_budget: int,
    max_payload_tokens: int,
    initial_tokens: int,
    estimate_tokens: Callable[[str], int],
) -> None:
    """Trim head/tail previews to fit ``max_payload_tokens`` when path/wrapper overhead exceeds the ratio cap.

    Only trims when at least ``MIN_HYGIENE_PREVIEW_TOKENS`` (or the caller's configured preview
    total, if smaller) remains after accounting for the fixed JSON envelope and artifact paths;
    otherwise leaves ``payload`` unchanged so the caller's net-savings gate skips offloading
    tiny payloads rather than emitting preview-less stubs.
    """

    empty_payload = {**payload, "head": "", "tail": "", "retained_tokens": 0}
    overhead_tokens = estimate_tokens(serialize_hygiene_replacement_payload(empty_payload))
    configured_preview = head_budget + tail_budget
    min_preview = min(MIN_HYGIENE_PREVIEW_TOKENS, configured_preview)
    target_preview = min(
        max_payload_tokens - overhead_tokens,
        configured_preview - max(1, initial_tokens - max_payload_tokens),
    )
    if target_preview < min_preview:
        return

    for _ in range(4):
        scaled_head, scaled_tail = _scale_preview_budgets(
            head_tokens=head_budget,
            tail_tokens=tail_budget,
            max_retained=target_preview,
        )
        head, tail, retained = _build_preview_fields(
            text=text,
            original_tokens=original_tokens,
            head_budget=scaled_head,
            tail_budget=scaled_tail,
            estimate_tokens=estimate_tokens,
        )
        candidate = {**payload, "head": head, "tail": tail, "retained_tokens": retained}
        candidate_tokens = estimate_tokens(serialize_hygiene_replacement_payload(candidate))
        if candidate_tokens <= max_payload_tokens:
            payload["head"] = head
            payload["tail"] = tail
            payload["retained_tokens"] = retained
            return
        next_target = target_preview - max(1, candidate_tokens - max_payload_tokens)
        if next_target < min_preview:
            return
        target_preview = next_target


def _bounded_preview_budgets(
    *,
    original_tokens: int,
    preserve_head_tokens: int,
    preserve_tail_tokens: int,
    artifact_only: bool,
) -> tuple[int, int]:
    if artifact_only:
        return 0, 0
    # Never let the head+tail preview grow larger than a compact share of the
    # original text when an operator's preserve_* budgets exceed small noise
    # thresholds (for example, base64 at 500 tokens with 1,000-token defaults).
    max_retained = max(MIN_HYGIENE_PREVIEW_TOKENS, original_tokens // 3)
    return _scale_preview_budgets(
        head_tokens=preserve_head_tokens,
        tail_tokens=preserve_tail_tokens,
        max_retained=max_retained,
    )


def _match_html_document(
    normalized: str, lower: str, metrics: _TextMetrics
) -> Optional[str]:
    if metrics.markup_ratio < 0.30:
        return None
    if any(marker in lower for marker in _HTML_DOCUMENT_MARKERS):
        return "HTML document markup detected"
    if (
        not _looks_like_code_module(normalized)
        and (metrics.long_line_ratio > 0.30 or metrics.space_ratio < 0.08)
        and _count_matches(
            lower, ("<div", "<span", "<script", "<style", "<meta", "<link")
        )
        >= 8
    ):
        return "high HTML tag density detected"
    return None


def _has_strong_bundle_or_binary_marker(normalized: str, lower: str) -> bool:
    return any(marker in lower for marker in _JS_BUNDLE_MARKERS) or bool(
        _BASE64_RUN_RE.search(normalized)
    )


def _match_javascript_or_bundle(
    normalized: str, lower: str, metrics: _TextMetrics
) -> Optional[str]:
    if not (metrics.long_line_ratio > 0.30 or metrics.space_ratio < 0.08):
        return None
    if any(marker in lower for marker in _JS_BUNDLE_MARKERS):
        return "JavaScript/script payload detected"
    if "=>" in normalized or "function(" in normalized:
        return "JavaScript-like minified payload detected"
    return None


def _match_css_or_style_blob(
    _normalized: str, lower: str, metrics: _TextMetrics
) -> Optional[str]:
    prop_count = _count_matches(lower, _CSS_PROPERTY_MARKERS)
    is_minified_or_compact = (
        metrics.long_line_ratio > 0.30 or metrics.space_ratio < 0.08
    )
    if ("<style>" in lower or "<style " in lower) and (
        prop_count >= 4 or is_minified_or_compact
    ):
        return "CSS/style payload detected"
    if prop_count >= 10 and (
        is_minified_or_compact
        or any(marker in lower for marker in _HTML_DOCUMENT_MARKERS)
    ):
        return "CSS/style payload detected"
    return None


def _match_base64_or_binary_like(
    normalized: str, lower: str, metrics: _TextMetrics
) -> Optional[str]:
    if _BASE64_RUN_RE.search(normalized):
        return "long base64-like run detected"
    if ("base64," in lower or "data:image/" in lower) and (
        _BASE64_DATA_URI_RUN_RE.search(normalized)
        or metrics.long_line_ratio > 0.25
        or metrics.space_ratio < 0.08
    ):
        return "base64/data URI payload detected"
    return None


def _match_minified_or_low_entropy_noise(
    _normalized: str, _lower: str, metrics: _TextMetrics
) -> Optional[str]:
    if metrics.long_line_ratio > 0.55 and metrics.space_ratio < 0.08:
        return "minified or low-whitespace payload detected"
    return None


def _match_xml_or_svg(
    normalized: str, lower: str, metrics: _TextMetrics
) -> Optional[str]:
    if metrics.markup_ratio < 0.30:
        return None
    if any(marker in lower for marker in _XML_DOCUMENT_MARKERS):
        return "XML/SVG/feed/sitemap payload detected"
    if ("<svg>" in lower or "<svg " in lower) and not _looks_like_code_module(normalized):
        return "XML/SVG/feed/sitemap payload detected"
    return None


def _match_log_or_trace(
    normalized: str, _lower: str, _metrics: _TextMetrics
) -> Optional[str]:
    # Count matching non-empty lines rather than raw substrings so a
    # single-line minified script containing repeated exception names or date
    # literals cannot be mistaken for a multi-line log or traceback.
    non_empty_lines = [line for line in normalized.splitlines() if line.strip()]
    if _count_matching_lines(non_empty_lines, _LOG_TRACE_KEYWORDS, limit=6) >= 6:
        return "large log or traceback detected"
    timestamp_lines = 0
    for line in non_empty_lines:
        if _TIMESTAMP_LOG_RE.search(line):
            timestamp_lines += 1
            if timestamp_lines >= 10:
                return "timestamped log payload detected"
    return None


def _match_csv_or_table(
    normalized: str, _lower: str, _metrics: _TextMetrics
) -> Optional[str]:
    if _looks_like_csv_or_table(normalized):
        return "large tabular payload detected"
    return None


def _match_html_boilerplate_text(
    _normalized: str, lower: str, _metrics: _TextMetrics
) -> Optional[str]:
    if _count_matches(
        lower, ("cookie", "privacy", "subscribe", "sign in", "related articles", "advertisement")
    ) >= 8:
        return "web boilerplate text detected"
    return None


def _match_agent_transcript(
    _normalized: str, lower: str, _metrics: _TextMetrics
) -> Optional[str]:
    # Require role labels across separate lines so minified JS object literals
    # containing repeated keys like user: or action: do not match as transcripts.
    non_empty_lines = [line for line in lower.splitlines() if line.strip()]
    if _count_matching_lines(non_empty_lines, _TRANSCRIPT_ROLE_MARKERS, limit=8) >= 8:
        return "agent/transcript payload detected"
    return None


def _match_code_file(
    normalized: str, lower: str, metrics: _TextMetrics
) -> Optional[str]:
    if metrics.long_line_ratio > 0.30 or metrics.space_ratio < 0.08:
        return None
    if any(marker in lower for marker in _HTML_DOCUMENT_MARKERS):
        return None
    if (
        metrics.markup_ratio < 0.30
        and _count_matches(
            normalized, ("import ", "def ", "class ", "function ", "const ", "let ", "export ")
        )
        >= 20
    ):
        return "large source-code payload detected"
    # Readable JSX/TSX components combine module statements with high tag density.
    if _looks_like_code_module(normalized) and (
        metrics.markup_ratio >= 0.15
        or _count_matches(
            normalized, ("import ", "export ", "function ", "const ", "return (")
        )
        >= 6
    ):
        return "large source-code payload detected"
    # Readable multi-line CSS source files belong to the semantic source threshold,
    # while minified blobs and inline <style> tags stay under css_or_style_blob.
    if (
        metrics.markup_ratio < 0.30
        and "<style" not in lower
        and normalized.count("{") >= 5
        and normalized.count("}") >= 5
        and _count_matches(lower, _CSS_PROPERTY_MARKERS) >= 10
    ):
        return "large source-code payload detected"
    return None


_SIMPLE_MATCHERS: Dict[str, Callable[[str, str, _TextMetrics], Optional[str]]] = {
    "html_document": _match_html_document,
    "javascript_or_bundle": _match_javascript_or_bundle,
    "css_or_style_blob": _match_css_or_style_blob,
    "base64_or_binary_like": _match_base64_or_binary_like,
    "minified_or_low_entropy_noise": _match_minified_or_low_entropy_noise,
    "xml_or_svg": _match_xml_or_svg,
    "log_or_trace": _match_log_or_trace,
    "csv_or_table": _match_csv_or_table,
    "html_boilerplate_text": _match_html_boilerplate_text,
    "agent_transcript": _match_agent_transcript,
    "code_file": _match_code_file,
}


def _json_large_signal(value: Any) -> bool:
    if isinstance(value, list):
        return len(value) >= 20 or any(_json_large_signal(item) for item in value[:20])
    if isinstance(value, dict):
        if len(value) >= 40:
            return True
        return any(_json_large_signal(item) for item in value.values())
    return False


def _looks_like_comms_json(value: Any) -> bool:
    return isinstance(value, dict) and bool(_COMMS_JSON_KEYS.intersection(value.keys()))


def _count_matches(text: str, needles: Iterable[str]) -> int:
    return sum(text.count(needle) for needle in needles)


def _count_matching_lines(
    lines: Iterable[str],
    needles: tuple[str, ...],
    *,
    limit: int,
) -> int:
    matches = 0
    for line in lines:
        if any(needle in line for needle in needles):
            matches += 1
            if matches >= limit:
                return matches
    return matches


def _long_line_ratio(text: str) -> float:
    lines = text.splitlines() or [text]
    if not lines:
        return 0.0
    return sum(1 for line in lines if len(line) > 500) / len(lines)


def _markup_char_ratio(text: str) -> float:
    if not text:
        return 0.0
    markup_chars = sum(match.end() - match.start() for match in _TAG_RE.finditer(text))
    return markup_chars / len(text)


def _looks_like_code_module(text: str) -> bool:
    return bool(_CODE_MODULE_LINE_RE.search(text))


def _space_ratio(text: str) -> float:
    if not text:
        return 1.0
    return sum(1 for char in text if char.isspace()) / len(text)


def _measure_text_metrics(text: str) -> _TextMetrics:
    return _TextMetrics(
        markup_ratio=_markup_char_ratio(text),
        long_line_ratio=_long_line_ratio(text),
        space_ratio=_space_ratio(text),
    )


def _looks_like_csv_or_table(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) < 25:
        return False
    comma_counts = [line.count(",") for line in lines[:50]]
    pipe_counts = [line.count("|") for line in lines[:50]]
    has_consistent_commas = (
        sum(1 for count in comma_counts[:20] if count >= 3) >= 5
        and len(set(comma_counts[:20])) <= 4
    )
    pipe_freq = Counter(count for count in pipe_counts if count >= 3)
    has_consistent_pipes = any(freq >= 5 for freq in pipe_freq.values())
    return has_consistent_commas or has_consistent_pipes


__all__ = [
    "DEFAULT_FILTER_CONFIG",
    "DEFAULT_MAX_HYGIENE_PAYLOAD_RATIO",
    "DEFAULT_PRESERVE_HEAD_TOKENS",
    "DEFAULT_PRESERVE_TAIL_TOKENS",
    "DEFAULT_SEMANTIC_INGESTION_TRIGGER_TOKENS",
    "EAGER_HYGIENE_EXEMPT_TOOLS",
    "HygieneDecision",
    "MIN_HYGIENE_PREVIEW_TOKENS",
    "NOISE_FILTER_ORDER",
    "NOISE_HYGIENE_FILTERS",
    "READ_SAVED_RESULT_HINT",
    "SAVED_RESULT_MESSAGE",
    "SAVED_SHORTENED_RESULT_MESSAGE",
    "SEMANTIC_FILTER_ORDER",
    "SEMANTIC_HYGIENE_FILTERS",
    "build_hygiene_replacement_payload",
    "classify_tool_result_text",
    "merged_filter_config",
    "parse_managed_replacement",
    "positive_int",
    "resolve_ingestion_trigger_tokens",
    "serialize_hygiene_replacement_payload",
]

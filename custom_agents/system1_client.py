"""Optional non-reasoning System 1 reflex tier client with strict /auth model me isolation.

Provides bounded, cache-free (``cache_config=None``), non-authoritative JSON model
calls used by off-path semantic turn tagging, conditional Layer-4 ambiguity routing,
and oversized worker-response executive compression.

Invariants:
- Strictly optional and fail-open: unconfigured, disabled, unavailable, timed-out,
  or malformed System 1 responses return ``None`` and never fail a turn.
- Always non-reasoning: disables provider reasoning/thinking explicitly per model
  family and refuses mandatory-reasoning models once with a clear warning instead
  of timing out every turn.
- Strict ``/auth model me`` isolation: checks ``PERSON_MODEL_BUNDLE_PORT.team_system1_allowed``
  off the event loop under the single call deadline (fail-closed on missing store,
  read errors, missing person identity, or missing signed context) and runs the
  provider call under the same signed broker context with no-wait lookup so private
  data never touches a team System 1 model or team API key.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
import json
import logging
import re
import threading
import time
from typing import Any, Optional, TypeVar

from pydantic import BaseModel, ValidationError

from custom_agents._ports import PERSON_MODEL_BUNDLE_PORT
from custom_agents.model_keys import (
    ModelKeyNotAllowedError,
    last_call_used_personal_key,
    with_key_context,
)
from custom_agents.person_model_runtime import (
    attach_agent_identity_to_key_context,
    resolve_matching_signed_key_context,
)
from custom_agents.prompt_caching import clone_model_without_cache_config
from custom_agents.strands_model_factory import (
    StrandsModelFactoryConfig,
    build_strands_model,
    is_confirmed_non_reasoning_model,
    is_mandatory_reasoning_model,
)
from runtime_settings.models import System1Settings
from runtime_settings.runtime_paths import infer_instance_root
from ua_kernel.provider_errors import ModelKeyError
from ua_kernel.redaction import redact_text

logger = logging.getLogger(__name__)

_ModelT = TypeVar("_ModelT", bound=BaseModel)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)
_PEM_BEGIN_MARKER_RE = re.compile(
    r"-----\s*BEGIN\s+[A-Z0-9\s]*PRIVATE\s+KEY(?:\s+BLOCK)?\s*-----",
    re.IGNORECASE,
)
_PEM_END_MARKER_RE = re.compile(
    r"-----\s*END\s+[A-Z0-9\s]*PRIVATE\s+KEY(?:\s+BLOCK)?\s*-----",
    re.IGNORECASE,
)
_PEM_INLINE_BLOCK_RE = re.compile(
    r"-----\s*BEGIN\s+[A-Z0-9\s]*PRIVATE\s+KEY(?:\s+BLOCK)?\s*-----.*?-----\s*END\s+[A-Z0-9\s]*PRIVATE\s+KEY(?:\s+BLOCK)?\s*-----",
    re.IGNORECASE,
)
_PEM_LINE_PREFIX_RE = re.compile(r"^(?:\s*(?:[>+|]|-(?!----)|\d+\s*[:|\t]))*\s*")
_PEM_HEADER_LINE_RE = re.compile(r"^(?:Proc-Type|DEK-Info)\s*:", re.IGNORECASE)
_PEM_BASE64_LINE_RE = re.compile(r"^[A-Za-z0-9+/]{12,}={0,2}$")
_PEM_SHORT_TAIL_BASE64_RE = re.compile(r"^[A-Za-z0-9+/]{2,}={0,2}$")
_PEM_LONG_BASE64_RUN_IN_LINE_RE = re.compile(r"[A-Za-z0-9+/]{40,}={0,2}")
_PEM_PADDED_TAIL_IN_LINE_RE = re.compile(
    r"(?:^|[\s:|>+#/*`\"'-])[A-Za-z0-9+/]{2,39}={1,2}(?:\\n|[\s`\"'\\,+]|<br\s*/?>)*$",
    re.IGNORECASE,
)
_PEM_MARKER_BASE64_RUN_RE = re.compile(
    r"[A-Za-z0-9+/]{40,}={0,2}(?:\\n[A-Za-z0-9+/=]{2,})*"
)
_PEM_MARKER_ESCAPED_B64_TAIL_RE = re.compile(r"(?:\\n[A-Za-z0-9+/=]{8,})+")

_SECRET_KEY_WORDS = (
    r"(?:password|passwd|passphrase|api[_-]?key|apikey|access[_-]?token|auth[_-]?token|"
    r"refresh[_-]?token|secret[_-]?access[_-]?key|client[_-]?secret|secret[_-]?key|"
    r"private[_-]?key|secret|token)"
)
_SYSTEM1_EXTRA_SECRET_RE = re.compile(
    r"(?i)"
    r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
    r'|(?:\\?["\'])authorization(?:\\?["\'])\s*[:=]\s*(?:\\?["\'])(?:bearer|basic)\s+[^"\'\\\n]+(?:\\?["\'])?'
    r"|\bauthorization\s*[:=]\s*(?:bearer|basic)\s+\S+"
    r"|\bbearer\s+[A-Za-z0-9._~+/=-]{12,}"
    rf'|(?<![A-Za-z0-9_-])(?:\\?["\'])[A-Za-z0-9_-]*{_SECRET_KEY_WORDS}(?:\\?["\'])\s*[:=]\s*(?:\\?"[^"\\\n]*\\?"|\\?\'[^\'\\\n]*\\?\'|[^\s,}}\]]+)'
    rf'|(?<![A-Za-z0-9_-])[A-Za-z0-9_-]*{_SECRET_KEY_WORDS}\s*[:=]\s*(?:"[^"\n]*"|\'[^\'\n]*\'|\S+)'
)
_CACHE_LOCK = threading.Lock()
_FALLBACK_WARN_EVERY = 5
_MAX_CACHED_SYSTEM1_MODELS = 8


def _strip_pem_line_wrapper(line: str) -> str:
    """Strip optional line numbers, diff/quote prefixes, surrounding quotes, and trailing literal \\n."""

    core = _PEM_LINE_PREFIX_RE.sub("", line).strip()
    if core.endswith(","):
        core = core[:-1].rstrip()
    for quote in ('\\"', "\\'", '"', "'"):
        if core.startswith(quote):
            core = core[len(quote) :]
        if core.endswith(quote):
            core = core[: -len(quote)]
    while core.endswith("\\n") or core.endswith("\\r"):
        core = core[:-2]
    return core.strip()


def _is_pem_key_body_line(line: str, *, allow_short_base64: bool = False) -> bool:
    if _PEM_LONG_BASE64_RUN_IN_LINE_RE.search(line) is not None:
        return True
    if allow_short_base64 and _PEM_PADDED_TAIL_IN_LINE_RE.search(line) is not None:
        return True
    core = _strip_pem_line_wrapper(line)
    if not core:
        return False
    if _PEM_HEADER_LINE_RE.match(core):
        return True
    chunks = [chunk.strip() for chunk in core.split("\\n") if chunk.strip()] if "\\n" in core else [core]
    if not chunks:
        return False
    matcher = _PEM_SHORT_TAIL_BASE64_RE if allow_short_base64 else _PEM_BASE64_LINE_RE
    return all(matcher.match(chunk) is not None for chunk in chunks)


def _scrub_pem_marker_line(line: str, marker_re: re.Pattern[str]) -> tuple[bool, str]:
    """Scrub a PEM BEGIN/END marker and any long/literal-\\n base64 runs on that line."""

    cleaned = marker_re.sub("[REDACTED]", line)
    cleaned = _PEM_MARKER_BASE64_RUN_RE.sub("[REDACTED]", cleaned)
    cleaned = _PEM_MARKER_ESCAPED_B64_TAIL_RE.sub("[REDACTED]", cleaned)
    remainder = _strip_pem_line_wrapper(cleaned.replace("[REDACTED]", ""))
    if not remainder:
        return True, cleaned
    return False, cleaned


def redact_system1_pem_blocks(value: str) -> str:
    """Linearly scrub PEM private key material without deleting ordinary text around unpaired markers.

    Walks lines from any ``BEGIN ... PRIVATE KEY`` marker forward and any unpaired
    ``END ... PRIVATE KEY`` marker backward, removing neighbouring PEM headers,
    base64 key-body lines (including numbered, quoted, blank-separated, or long
    single-line bodies), and base64 runs on marker lines while stopping immediately
    at the first ordinary prose line.
    """

    text = str(value or "")
    if not text or "private key" not in text.lower():
        return text

    # Handle single-line inline BEGIN...END blocks first.
    text = _PEM_INLINE_BLOCK_RE.sub("[REDACTED]", text)
    if "private key" not in text.lower():
        return text

    lines = text.splitlines(keepends=True)
    n = len(lines)
    redacted = [False] * n
    rewritten = list(lines)

    for idx in range(n):
        if redacted[idx]:
            continue
        if _PEM_BEGIN_MARKER_RE.search(rewritten[idx]):
            whole_line, updated_line = _scrub_pem_marker_line(rewritten[idx], _PEM_BEGIN_MARKER_RE)
            if whole_line:
                redacted[idx] = True
            else:
                rewritten[idx] = updated_line
            seen_b64 = False
            pending_blanks: list[int] = []
            j = idx + 1
            while j < n:
                if _PEM_END_MARKER_RE.search(rewritten[j]):
                    for blank_idx in pending_blanks:
                        redacted[blank_idx] = True
                    pending_blanks.clear()
                    end_whole, end_updated = _scrub_pem_marker_line(rewritten[j], _PEM_END_MARKER_RE)
                    if end_whole:
                        redacted[j] = True
                    else:
                        rewritten[j] = end_updated
                    break
                cur = rewritten[j]
                if not _strip_pem_line_wrapper(cur):
                    pending_blanks.append(j)
                    j += 1
                    continue
                if _is_pem_key_body_line(cur, allow_short_base64=seen_b64):
                    for blank_idx in pending_blanks:
                        redacted[blank_idx] = True
                    pending_blanks.clear()
                    if not _PEM_HEADER_LINE_RE.match(_strip_pem_line_wrapper(cur)):
                        seen_b64 = True
                    redacted[j] = True
                    j += 1
                    continue
                break

    for idx in range(n):
        if redacted[idx]:
            continue
        if _PEM_END_MARKER_RE.search(rewritten[idx]):
            whole_line, updated_line = _scrub_pem_marker_line(rewritten[idx], _PEM_END_MARKER_RE)
            if whole_line:
                redacted[idx] = True
            else:
                rewritten[idx] = updated_line
            seen_b64 = False
            pending_blanks = []
            j = idx - 1
            while j >= 0 and not redacted[j]:
                cur = rewritten[j]
                if not _strip_pem_line_wrapper(cur):
                    pending_blanks.append(j)
                    j -= 1
                    continue
                if _is_pem_key_body_line(cur, allow_short_base64=not seen_b64):
                    for blank_idx in pending_blanks:
                        redacted[blank_idx] = True
                    pending_blanks.clear()
                    if not _PEM_HEADER_LINE_RE.match(_strip_pem_line_wrapper(cur)):
                        seen_b64 = True
                    redacted[j] = True
                    j -= 1
                    continue
                break

    out: list[str] = []
    in_redacted_run = False
    for idx in range(n):
        if redacted[idx]:
            if not in_redacted_run:
                newline = "\n" if lines[idx].endswith("\n") else ""
                out.append(f"[REDACTED]{newline}")
                in_redacted_run = True
        else:
            in_redacted_run = False
            out.append(rewritten[idx])
    return "".join(out)


def redact_system1_excerpt_text(value: str) -> str:
    """Scrub provider tokens, PEM blocks, and env/JSON/header credentials before sending text to System 1."""

    text = str(value or "")
    if not text:
        return ""
    text = redact_system1_pem_blocks(text)
    text = redact_text(text)
    text = _SYSTEM1_EXTRA_SECRET_RE.sub("[REDACTED]", text)
    return text


class _System1ToolAttemptError(RuntimeError):
    """Raised if a System 1 model attempts a tool call (tools are never executed)."""


class _System1ReasoningContentError(RuntimeError):
    """Raised if a System 1 model emits reasoning/thinking chunks."""


class _System1OutputSchemaError(RuntimeError):
    """Wraps Pydantic ValidationError from output-schema parsing (distinct from request config errors)."""

    def __init__(self, exc: ValidationError) -> None:
        super().__init__(str(exc))
        self.validation_error = exc


@dataclass(frozen=True)
class ResolvedSystem1Target:
    """Validated team System 1 target ready for non-reasoning model construction."""

    provider: str
    model_id: str
    timeout_ms: int
    post_turn_timeout_ms: int
    worker_compression_timeout_ms: int


def parse_system1_settings(raw: Any) -> System1Settings:
    """Validate raw agent/config ``system1`` mapping into ``System1Settings``."""

    if isinstance(raw, System1Settings):
        return raw
    if isinstance(raw, Mapping):
        try:
            return System1Settings.model_validate(dict(raw))
        except ValidationError as exc:
            fields = [
                (tuple(err.get("loc", ())), err.get("type"))
                for err in exc.errors(include_input=False, include_url=False)
            ]
            logger.warning(
                "Invalid llm.system1 settings ignored; falling back to defaults. "
                "event=system1_invalid_settings validation_errors=%s",
                fields,
            )
            return System1Settings()
    return System1Settings()


def _diagnostics_bucket(agent: Any) -> dict[str, Any]:
    strands_runtime = getattr(agent, "strands_runtime", None)
    diag = getattr(strands_runtime, "system1_diagnostics", None)
    if isinstance(diag, dict):
        return diag
    return {}


def _warn_once(agent: Any, key: str, message: str, *args: Any) -> None:
    diag = _diagnostics_bucket(agent)
    with _CACHE_LOCK:
        warned = diag.setdefault("warned_keys", set())
        if isinstance(warned, set):
            if key in warned:
                return
            warned.add(key)
    logger.warning(message, *args)


def _record_call_outcome(agent: Any, *, succeeded: bool, purpose: str) -> None:
    diag = _diagnostics_bucket(agent)
    if not diag and getattr(agent, "strands_runtime", None) is None:
        return
    with _CACHE_LOCK:
        diag["calls"] = int(diag.get("calls", 0)) + 1
        if not succeeded:
            diag["fallbacks"] = int(diag.get("fallbacks", 0)) + 1
        calls = int(diag["calls"])
        fallbacks = int(diag.get("fallbacks", 0))
    if not succeeded and fallbacks > 0 and (fallbacks == 1 or fallbacks % _FALLBACK_WARN_EVERY == 0):
        logger.warning(
            "System 1 calls are falling back to deterministic paths; check llm.system1 model and timeout_ms. "
            "event=system1_fallback_rate_warning agent_id=%s purpose=%s fallbacks=%s total_calls=%s",
            getattr(agent, "id", None),
            purpose,
            fallbacks,
            calls,
        )


def resolve_system1_target(agent: Any) -> Optional[ResolvedSystem1Target]:
    """Resolve the configured team System 1 target, or None when disabled/unconfigured/unsupported."""

    settings = parse_system1_settings(getattr(agent, "system1", None))
    if settings.enabled == "off":
        return None

    model_id = str(settings.model_id or "").strip()
    provider = str(settings.provider or "").strip()
    if not model_id:
        if settings.enabled == "on":
            _warn_once(
                agent,
                "unconfigured_on",
                "llm.system1.enabled is 'on' without llm.system1.model_id; failing open to deterministic paths. "
                "event=system1_unconfigured_fail_open agent_id=%s",
                getattr(agent, "id", None),
            )
        return None

    if not provider:
        provider = str(getattr(agent, "model_provider", None) or "").strip()
    if not provider:
        _warn_once(
            agent,
            "missing_provider",
            "llm.system1.model_id is set without a provider; failing open to deterministic paths. "
            "event=system1_unconfigured_fail_open agent_id=%s model_id=%s",
            getattr(agent, "id", None),
            model_id,
        )
        return None

    if is_mandatory_reasoning_model(model_id):
        _warn_once(
            agent,
            f"mandatory_reasoning:{provider}:{model_id}",
            "Configured llm.system1 model requires reasoning and cannot run in non-reasoning mode; "
            "disabling System 1 fail-open. Choose a fast non-reasoning model instead. "
            "event=system1_mandatory_reasoning_model_unsupported agent_id=%s provider=%s model_id=%s",
            getattr(agent, "id", None),
            provider,
            model_id,
        )
        return None

    if not is_confirmed_non_reasoning_model(model_id):
        _warn_once(
            agent,
            f"unconfirmed_non_reasoning:{provider}:{model_id}",
            "Configured llm.system1 model is not in a known non-reasoning family; non-reasoning mode "
            "could not be confirmed statically. Monitor fallback rates or choose a fast non-reasoning model. "
            "event=system1_non_reasoning_unconfirmed agent_id=%s provider=%s model_id=%s",
            getattr(agent, "id", None),
            provider,
            model_id,
        )

    candidate = ResolvedSystem1Target(
        provider=provider,
        model_id=model_id,
        timeout_ms=settings.timeout_ms,
        post_turn_timeout_ms=settings.post_turn_timeout_ms,
        worker_compression_timeout_ms=settings.worker_compression_timeout_ms,
    )
    rkey = _route_key(agent, candidate, instance_root=infer_instance_root(agent))
    diag = _diagnostics_bucket(agent)
    with _CACHE_LOCK:
        unsupported_routes = diag.get("unsupported_routes")
        if isinstance(unsupported_routes, set) and rkey in unsupported_routes:
            return None

    return candidate


def _team_system1_allowed(
    agent: Any,
    *,
    person_id: Optional[str],
    key_context: Optional[Mapping[str, Any]],
    system1_provider: Optional[str],
    allow_ownerless_system_work: bool = False,
    broker_timeout_seconds: Optional[float] = None,
) -> bool:
    try:
        port = PERSON_MODEL_BUNDLE_PORT.require()
        return bool(
            port.team_system1_allowed(
                agent,
                person_id=person_id,
                key_context=key_context,
                system1_provider=system1_provider,
                litellm_api_base=getattr(agent, "litellm_api_base", None),
                allow_ownerless_system_work=allow_ownerless_system_work,
                broker_timeout_seconds=broker_timeout_seconds,
            )
        )
    except Exception as exc:  # noqa: BLE001 - isolation check fails closed
        logger.warning(
            "System 1 personal-model isolation check failed; skipping team System 1 fail-closed. "
            "event=system1_isolation_check_failed agent_id=%s person_id=%s error_type=%s",
            getattr(agent, "id", None),
            person_id or "-",
            type(exc).__name__,
        )
        return False


def is_personal_bundle_active(agent: Any) -> bool:
    """Return True (fail-closed) when a personal model bundle is active on the current turn."""

    try:
        return PERSON_MODEL_BUNDLE_PORT.require().active_bundle(agent) is not None
    except Exception as exc:  # noqa: BLE001 - fail closed for personal-model isolation
        logger.debug(
            "Could not verify active personal bundle; failing closed as active. "
            "event=system1_personal_bundle_check_failed agent_id=%s error_type=%s",
            getattr(agent, "id", None),
            type(exc).__name__,
        )
        return True


def is_system1_available(
    agent: Any,
    *,
    person_id: Optional[str] = None,
    key_context: Optional[Mapping[str, Any]] = None,
    model_override: Any = None,
    allow_ownerless_system_work: bool = False,
    broker_timeout_seconds: Optional[float] = None,
) -> bool:
    """Return True when System 1 is configured and allowed by /auth model me isolation."""

    target = resolve_system1_target(agent)
    if model_override is None and target is None:
        return False
    provider = target.provider if target is not None else None
    return _team_system1_allowed(
        agent,
        person_id=person_id,
        key_context=key_context,
        system1_provider=provider,
        allow_ownerless_system_work=allow_ownerless_system_work,
        broker_timeout_seconds=broker_timeout_seconds,
    )


def _route_key(
    agent: Any,
    target: ResolvedSystem1Target,
    *,
    instance_root: Optional[str],
) -> tuple[Any, ...]:
    strands_runtime = getattr(agent, "strands_runtime", None)
    generation = int(getattr(strands_runtime, "strands_generation", 0) or 0)
    return (
        generation,
        target.provider,
        target.model_id,
        str(getattr(agent, "litellm_api_base", None) or ""),
        str(getattr(agent, "litellm_api_mode", None) or "chat_completions"),
        str(instance_root or ""),
    )


def _cache_entry_key(
    route_key: tuple[Any, ...],
    *,
    max_output_tokens: int,
    timeout_seconds: float,
) -> tuple[Any, ...]:
    return (*route_key, int(max_output_tokens), round(float(timeout_seconds), 3))


def _build_or_get_cached_model(
    agent: Any,
    target: ResolvedSystem1Target,
    *,
    max_output_tokens: int,
    timeout_seconds: float,
) -> Optional[Any]:
    instance_root = infer_instance_root(agent)
    rkey = _route_key(agent, target, instance_root=instance_root)
    ekey = _cache_entry_key(
        rkey,
        max_output_tokens=max_output_tokens,
        timeout_seconds=timeout_seconds,
    )
    strands_runtime = getattr(agent, "strands_runtime", None)
    with _CACHE_LOCK:
        cache = (
            getattr(strands_runtime, "system1_model_cache", None)
            if strands_runtime is not None
            else None
        )
        if isinstance(cache, dict):
            existing = cache.get(ekey)
            if existing is not None:
                return existing

    try:
        built = build_strands_model(
            StrandsModelFactoryConfig(
                provider=target.provider,
                model_id=target.model_id,
                temperature=0.0,
                reasoning_effort=None,
                reasoning_summary=None,
                max_output_tokens=max(64, int(max_output_tokens)),
                request_timeout_seconds=max(0.5, timeout_seconds),
                stream_idle_timeout_seconds=max(1.0, timeout_seconds + 1.0),
                model_call_timeout_seconds=max(1.0, timeout_seconds + 1.0),
                litellm_api_base=getattr(agent, "litellm_api_base", None),
                litellm_api_mode=str(getattr(agent, "litellm_api_mode", None) or "chat_completions"),
                openai_codex=getattr(agent, "openai_codex", None),
                xai_oauth=getattr(agent, "xai_oauth", None),
                instance_root=instance_root,
                disable_reasoning=True,
            )
        )
        cache_free = clone_model_without_cache_config(built)
    except Exception as exc:  # noqa: BLE001 - System 1 model build always fails open
        logger.warning(
            "Failed to build System 1 model; falling back to deterministic path. "
            "event=system1_model_build_failed agent_id=%s provider=%s model_id=%s error_type=%s",
            getattr(agent, "id", None),
            target.provider,
            target.model_id,
            type(exc).__name__,
        )
        return None

    if strands_runtime is not None and isinstance(
        getattr(strands_runtime, "system1_model_cache", None), dict
    ):
        with _CACHE_LOCK:
            cache = strands_runtime.system1_model_cache
            # Drop stale entries whenever generation or route changes.
            for stale_key in [k for k in cache if k[: len(rkey)] != rkey]:
                cache.pop(stale_key, None)
            while len(cache) >= _MAX_CACHED_SYSTEM1_MODELS:
                cache.pop(next(iter(cache)))
            cache[ekey] = cache_free
    return cache_free


def select_system1_model(
    agent: Any,
    *,
    person_id: Optional[str] = None,
    key_context: Optional[Mapping[str, Any]] = None,
    max_output_tokens: int = 350,
    timeout_ms: Optional[int] = None,
    model_override: Any = None,
    allow_ownerless_system_work: bool = False,
    broker_timeout_seconds: Optional[float] = None,
) -> Optional[Any]:
    """Return a non-reasoning, cache-free team System 1 model, or None if disabled/isolated."""

    target = resolve_system1_target(agent)
    if model_override is None and target is None:
        return None
    if not _team_system1_allowed(
        agent,
        person_id=person_id,
        key_context=key_context,
        system1_provider=target.provider if target is not None else None,
        allow_ownerless_system_work=allow_ownerless_system_work,
        broker_timeout_seconds=broker_timeout_seconds,
    ):
        return None

    if model_override is not None:
        return clone_model_without_cache_config(model_override)

    assert target is not None
    effective_timeout_s = max(0.05, float(timeout_ms or target.timeout_ms) / 1000.0)
    return _build_or_get_cached_model(
        agent,
        target,
        max_output_tokens=max_output_tokens,
        timeout_seconds=effective_timeout_s,
    )


def _parse_strict_json(raw_text: str, schema: type[_ModelT]) -> _ModelT:
    cleaned = str(raw_text or "").strip()
    if not cleaned:
        raise ValueError("System 1 model returned empty output.")
    fenced = _JSON_FENCE_RE.search(cleaned)
    candidate = fenced.group(1) if fenced else cleaned
    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start >= 0 and end > start:
            candidate = candidate[start : end + 1]
    parsed = json.loads(candidate)
    if not isinstance(parsed, dict):
        raise ValueError("System 1 JSON output must be a JSON object.")
    try:
        return schema.model_validate(parsed)
    except ValidationError as exc:
        raise _System1OutputSchemaError(exc) from exc


async def _collect_stream_text(
    *,
    model: Any,
    system_prompt: str,
    user_prompt: str,
) -> str:
    scoped_model = clone_model_without_cache_config(model)
    messages = [{"role": "user", "content": [{"text": user_prompt}]}]
    text_parts: list[str] = []
    async for event in scoped_model.stream(
        messages=messages,
        tool_specs=None,
        system_prompt=system_prompt,
    ):
        if not isinstance(event, Mapping):
            continue
        start = event.get("contentBlockStart")
        if isinstance(start, Mapping):
            inner_start = start.get("start")
            if isinstance(inner_start, Mapping):
                if inner_start.get("toolUse"):
                    raise _System1ToolAttemptError("System 1 model attempted a tool call.")
                if inner_start.get("reasoningContent") or inner_start.get("thinking"):
                    raise _System1ReasoningContentError(
                        "System 1 model emitted reasoning content."
                    )
        delta = event.get("contentBlockDelta")
        if isinstance(delta, Mapping):
            inner_delta = delta.get("delta")
            if isinstance(inner_delta, Mapping):
                if inner_delta.get("toolUse"):
                    raise _System1ToolAttemptError("System 1 model emitted toolUse delta.")
                if inner_delta.get("reasoningContent") or inner_delta.get("thinking"):
                    raise _System1ReasoningContentError(
                        "System 1 model emitted reasoning content delta."
                    )
                if isinstance(inner_delta.get("text"), str):
                    text_parts.append(inner_delta["text"])
        stop = event.get("messageStop")
        if isinstance(stop, Mapping) and stop.get("stopReason") == "tool_use":
            raise _System1ToolAttemptError("System 1 model stopped with tool_use.")
    return "".join(text_parts)


def _extract_http_status_code(exc: BaseException) -> Optional[int]:
    for attr in ("status_code", "status", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    resp = getattr(exc, "response", None)
    if resp is not None:
        code = getattr(resp, "status_code", None)
        if isinstance(code, int) and not isinstance(code, bool):
            return code
    return None


def is_permanent_non_reasoning_rejection(
    exc: BaseException,
    *,
    model_id: Optional[str] = None,
) -> bool:
    """Detect provider 400/422 parameter refusals when a model cannot disable reasoning.

    Never triggers on rate limits (429), 404, 5xx, context-length errors, or model ids
    containing ``-non-reasoning``.
    """

    status_code = _extract_http_status_code(exc)
    if status_code is not None and status_code not in (400, 422):
        return False

    text = str(exc or "").lower()
    if model_id:
        clean_id = str(model_id).strip().lower()
        for variant in {clean_id, clean_id.rsplit("/", 1)[-1]}:
            if variant:
                text = text.replace(variant, "<model>")
    # Strip generic "-non-reasoning" substrings from any model name quoted by the provider.
    text = text.replace("-non-reasoning", "")

    if status_code is None:
        if any(
            transient in text
            for transient in (
                "429",
                "rate limit",
                "too many requests",
                "500",
                "502",
                "503",
                "504",
                "404",
                "not found",
                "context length",
                "context_length",
                "maximum context",
            )
        ):
            return False
        if not any(
            client_marker in text
            for client_marker in (
                "invalid_request",
                "invalid_argument",
                "invalid argument",
                "bad request",
                "unsupported value",
                "unsupported parameter",
                "error code: 400",
                "http 400",
                "400 ",
                "422 ",
            )
        ):
            return False

    explicit_refusal_phrases = (
        "only works in thinking mode",
        "budget 0 is invalid",
        "thinking_budget",
        "thinking_config",
        "reasoning_effort",
        "reasoning.effort",
        "unsupported value: 'none'",
        'unsupported value: "none"',
        "'none' is not supported",
        '"none" is not supported',
        "thinking cannot be disabled",
        "reasoning cannot be disabled",
        "does not support disabling thinking",
        "does not support disabling reasoning",
        "unsupported parameter: 'reasoning'",
        'unsupported parameter: "reasoning"',
        "unsupported parameter: 'thinking'",
        'unsupported parameter: "thinking"',
    )
    return any(phrase in text for phrase in explicit_refusal_phrases)


def _allowed_schema_field_names(schema: type[BaseModel]) -> frozenset[str]:
    names: set[str] = set()
    visited: set[type[BaseModel]] = set()

    def _collect(model_cls: type[BaseModel]) -> None:
        if model_cls in visited:
            return
        visited.add(model_cls)
        for field_name, field_info in model_cls.model_fields.items():
            names.add(field_name)
            ann = field_info.annotation
            if isinstance(ann, type) and issubclass(ann, BaseModel):
                _collect(ann)

    _collect(schema)
    return frozenset(names)


def _sanitized_validation_errors(
    exc: ValidationError,
    schema: type[BaseModel],
) -> list[tuple[tuple[Any, ...], str]]:
    """Return safe (loc, type) pairs with model-invented field names replaced by '<unknown>'."""

    allowed_fields = _allowed_schema_field_names(schema)
    sanitized: list[tuple[tuple[Any, ...], str]] = []
    for err in exc.errors(include_input=False, include_url=False):
        safe_loc = tuple(
            part
            if isinstance(part, int) or (isinstance(part, str) and part in allowed_fields)
            else "<unknown>"
            for part in (err.get("loc") or ())
        )
        sanitized.append((safe_loc, str(err.get("type") or "unknown")))
    return sanitized


async def invoke_system1_json_async(
    agent: Any,
    *,
    purpose: str,
    system_prompt: str,
    user_prompt: str,
    schema: type[_ModelT],
    timeout_ms: Optional[int] = None,
    max_output_tokens: int = 350,
    person_id: Optional[str] = None,
    key_context: Optional[Mapping[str, Any]] = None,
    model_override: Any = None,
    allow_ownerless_system_work: bool = False,
) -> Optional[_ModelT]:
    """Run one bounded non-reasoning cache-free System 1 JSON call; fail open to None.

    The entire operation — isolation check, model build, and model stream — executes
    off-loop where blocking and under one shared ``asyncio.wait_for`` deadline.
    """

    target = resolve_system1_target(agent)
    if model_override is None and target is None:
        return None
    effective_timeout_ms = int(
        timeout_ms
        if timeout_ms is not None
        else (target.timeout_ms if target is not None else 500)
    )
    timeout_seconds = max(0.05, effective_timeout_ms / 1000.0)
    effective_key_ctx: Optional[dict[str, Any]] = None
    if person_id:
        effective_key_ctx, refusal_event = resolve_matching_signed_key_context(
            person_id,
            key_context,
        )
        if effective_key_ctx is None:
            logger.debug(
                "Skipping System 1 call because signed key context was missing or mismatched. "
                "event=%s agent_id=%s purpose=%s person_id=%s",
                refusal_event or "system1_skipped_missing_signed_context",
                getattr(agent, "id", None),
                purpose,
                person_id,
            )
            return None
        effective_key_ctx = attach_agent_identity_to_key_context(agent, effective_key_ctx)

    async def _run_bounded() -> Optional[_ModelT]:
        started = time.monotonic()
        model = await asyncio.to_thread(
            select_system1_model,
            agent,
            person_id=person_id,
            key_context=effective_key_ctx,
            max_output_tokens=max_output_tokens,
            timeout_ms=effective_timeout_ms,
            model_override=model_override,
            allow_ownerless_system_work=allow_ownerless_system_work,
            broker_timeout_seconds=timeout_seconds,
        )
        if model is None:
            return None
        remaining = max(0.05, timeout_seconds - (time.monotonic() - started))
        with with_key_context(effective_key_ctx, no_wait_timeout_seconds=remaining):
            raw_text = await _collect_stream_text(
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
            if last_call_used_personal_key():
                logger.debug(
                    "Discarding System 1 response because a personal key was resolved during the call. "
                    "event=system1_skipped_personal_key_active agent_id=%s purpose=%s",
                    getattr(agent, "id", None),
                    purpose,
                )
                return None
        return _parse_strict_json(raw_text, schema)

    try:
        parsed = await asyncio.wait_for(_run_bounded(), timeout=timeout_seconds)
    except asyncio.CancelledError:
        raise
    except (ModelKeyNotAllowedError, ModelKeyError) as exc:
        logger.debug(
            "System 1 skipped due to model key policy; failing open. "
            "event=system1_skipped_model_key_error agent_id=%s purpose=%s error_type=%s",
            getattr(agent, "id", None),
            purpose,
            type(exc).__name__,
        )
        return None
    except asyncio.TimeoutError:
        _record_call_outcome(agent, succeeded=False, purpose=purpose)
        logger.warning(
            "System 1 call timed out after %dms; falling back cleanly. "
            "event=system1_call_timeout agent_id=%s purpose=%s timeout_ms=%s",
            effective_timeout_ms,
            getattr(agent, "id", None),
            purpose,
            effective_timeout_ms,
        )
        return None
    except _System1OutputSchemaError as exc:
        _record_call_outcome(agent, succeeded=False, purpose=purpose)
        # Never log rejected input values, msg, ctx, or model-invented extra field names.
        error_summary = _sanitized_validation_errors(exc.validation_error, schema)
        logger.warning(
            "System 1 returned schema-invalid output; falling back cleanly. "
            "event=system1_invalid_output agent_id=%s purpose=%s error_type=ValidationError fields=%s",
            getattr(agent, "id", None),
            purpose,
            error_summary,
        )
        return None
    except _System1ReasoningContentError:
        _record_call_outcome(agent, succeeded=False, purpose=purpose)
        if target is not None:
            rkey = _route_key(agent, target, instance_root=infer_instance_root(agent))
            diag = _diagnostics_bucket(agent)
            with _CACHE_LOCK:
                routes = diag.setdefault("unsupported_routes", set())
                if isinstance(routes, set):
                    routes.add(rkey)
            _warn_once(
                agent,
                f"emitted_reasoning:{rkey}",
                "System 1 model emitted reasoning content; rejecting response and disabling this route fail-open. "
                "event=system1_reasoning_content_rejected agent_id=%s provider=%s model_id=%s purpose=%s",
                getattr(agent, "id", None),
                target.provider,
                target.model_id,
                purpose,
            )
        else:
            logger.warning(
                "System 1 model emitted reasoning content; falling back cleanly. "
                "event=system1_reasoning_content_rejected agent_id=%s purpose=%s",
                getattr(agent, "id", None),
                purpose,
            )
        return None
    except ValidationError as exc:
        # Must precede ValueError because Pydantic's ValidationError subclasses ValueError.
        _record_call_outcome(agent, succeeded=False, purpose=purpose)
        logger.warning(
            "System 1 local request configuration failed validation; falling back cleanly. "
            "event=system1_request_config_error agent_id=%s purpose=%s error_type=%s",
            getattr(agent, "id", None),
            purpose,
            type(exc).__name__,
        )
        return None
    except (json.JSONDecodeError, ValueError, _System1ToolAttemptError) as exc:
        _record_call_outcome(agent, succeeded=False, purpose=purpose)
        logger.warning(
            "System 1 returned invalid or disallowed output; falling back cleanly. "
            "event=system1_invalid_output agent_id=%s purpose=%s error_type=%s",
            getattr(agent, "id", None),
            purpose,
            type(exc).__name__,
        )
        return None
    except Exception as exc:  # noqa: BLE001 - System 1 is strictly non-authoritative and fail-open
        _record_call_outcome(agent, succeeded=False, purpose=purpose)
        if target is not None and is_permanent_non_reasoning_rejection(exc, model_id=target.model_id):
            rkey = _route_key(agent, target, instance_root=infer_instance_root(agent))
            diag = _diagnostics_bucket(agent)
            with _CACHE_LOCK:
                routes = diag.setdefault("unsupported_routes", set())
                if isinstance(routes, set):
                    routes.add(rkey)
            _warn_once(
                agent,
                f"rejected_non_reasoning:{rkey}",
                "System 1 provider rejected non-reasoning request parameters; disabling this System 1 route fail-open. "
                "event=system1_non_reasoning_rejected agent_id=%s provider=%s model_id=%s error_type=%s",
                getattr(agent, "id", None),
                target.provider,
                target.model_id,
                type(exc).__name__,
            )
            return None
        logger.warning(
            "System 1 call failed; falling back cleanly. "
            "event=system1_call_failed agent_id=%s purpose=%s error_type=%s",
            getattr(agent, "id", None),
            purpose,
            type(exc).__name__,
        )
        return None

    if parsed is None:
        return None
    _record_call_outcome(agent, succeeded=True, purpose=purpose)
    return parsed


__all__ = [
    "ResolvedSystem1Target",
    "invoke_system1_json_async",
    "is_permanent_non_reasoning_rejection",
    "is_personal_bundle_active",
    "is_system1_available",
    "parse_system1_settings",
    "redact_system1_excerpt_text",
    "redact_system1_pem_blocks",
    "resolve_system1_target",
    "select_system1_model",
]

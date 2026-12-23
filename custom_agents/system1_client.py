"""Optional non-reasoning System 1 reflex tier client with strict /auth model me isolation.

Provides bounded, cache-free (``cache_config=None``), non-authoritative JSON model
calls used by off-path semantic turn tagging, conditional Layer-4 ambiguity routing,
and oversized worker-response executive compression.

Invariants:
- Strictly optional and fail-open: unconfigured, disabled, unavailable, timed-out,
  or malformed System 1 responses return ``None`` and never fail a turn.
- Always non-reasoning: disables provider reasoning/thinking explicitly and refuses
  mandatory-reasoning models once with a clear warning instead of timing out every turn.
- Strict ``/auth model me`` isolation: checks ``PERSON_MODEL_BUNDLE_PORT.team_system1_allowed``
  before every call (including off-path calls using verified ``person_id`` and signed
  broker key context) and fails open on ``ModelKeyNotAllowedError`` or personal keys
  so private data never touches a team System 1 model or team API key.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
import contextvars
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import logging
import re
import threading
from typing import Any, Optional, TypeVar

from pydantic import BaseModel, ValidationError

from custom_agents._ports import PERSON_MODEL_BUNDLE_PORT
from custom_agents.model_keys import (
    ModelKeyNotAllowedError,
    last_call_used_personal_key,
)
from custom_agents.prompt_caching import clone_model_without_cache_config
from custom_agents.strands_model_factory import (
    StrandsModelFactoryConfig,
    build_strands_model,
    is_mandatory_reasoning_model,
)
from runtime_settings.models import System1Settings
from runtime_settings.runtime_paths import infer_instance_root
from ua_kernel.provider_errors import ModelKeyError

logger = logging.getLogger(__name__)

_ModelT = TypeVar("_ModelT", bound=BaseModel)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)
_CACHE_LOCK = threading.Lock()
_FALLBACK_WARN_EVERY = 5


class _System1ToolAttemptError(RuntimeError):
    """Raised if a System 1 model attempts a tool call (tools are never executed)."""


@dataclass(frozen=True)
class ResolvedSystem1Target:
    """Validated team System 1 target ready for non-reasoning model construction."""

    provider: str
    model_id: str
    timeout_ms: int
    worker_compression_timeout_ms: int


def parse_system1_settings(raw: Any) -> System1Settings:
    """Validate raw agent/config ``system1`` mapping into ``System1Settings``."""

    if isinstance(raw, System1Settings):
        return raw
    if isinstance(raw, Mapping):
        try:
            return System1Settings.model_validate(dict(raw))
        except ValidationError as exc:
            logger.warning(
                "Invalid llm.system1 settings ignored; falling back to defaults. "
                "event=system1_invalid_settings error=%s",
                exc,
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

    diag = _diagnostics_bucket(agent)
    with _CACHE_LOCK:
        unsupported_routes = diag.get("unsupported_routes")
        if isinstance(unsupported_routes, set) and (provider, model_id) in unsupported_routes:
            return None

    return ResolvedSystem1Target(
        provider=provider,
        model_id=model_id,
        timeout_ms=settings.timeout_ms,
        worker_compression_timeout_ms=settings.worker_compression_timeout_ms,
    )


def is_system1_available(
    agent: Any,
    *,
    person_id: Optional[str] = None,
    key_context: Optional[Mapping[str, Any]] = None,
    model_override: Any = None,
) -> bool:
    """Return True when System 1 is configured and allowed by /auth model me isolation."""

    if model_override is None and resolve_system1_target(agent) is None:
        return False
    target = resolve_system1_target(agent)
    provider = target.provider if target is not None else None
    return _team_system1_allowed(
        agent,
        person_id=person_id,
        key_context=key_context,
        system1_provider=provider,
    )


def _team_system1_allowed(
    agent: Any,
    *,
    person_id: Optional[str],
    key_context: Optional[Mapping[str, Any]],
    system1_provider: Optional[str],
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
            )
        )
    except Exception as exc:  # noqa: BLE001 - isolation check fails closed
        logger.warning(
            "System 1 personal-model isolation check failed; skipping team System 1 fail-closed. "
            "event=system1_isolation_check_failed agent_id=%s person_id=%s error=%s",
            getattr(agent, "id", None),
            person_id or "-",
            exc,
        )
        return False


def _cache_key(
    agent: Any,
    target: ResolvedSystem1Target,
    *,
    max_output_tokens: int,
    timeout_seconds: float,
    instance_root: Optional[str],
) -> tuple[Any, ...]:
    strands_runtime = getattr(agent, "strands_runtime", None)
    generation = int(getattr(strands_runtime, "strands_generation", 0) or 0)
    return (
        generation,
        target.provider,
        target.model_id,
        int(max_output_tokens),
        round(float(timeout_seconds), 3),
        str(getattr(agent, "litellm_api_base", None) or ""),
        str(getattr(agent, "litellm_api_mode", None) or "chat_completions"),
        str(instance_root or ""),
    )


def select_system1_model(
    agent: Any,
    *,
    person_id: Optional[str] = None,
    key_context: Optional[Mapping[str, Any]] = None,
    max_output_tokens: int = 350,
    timeout_ms: Optional[int] = None,
    model_override: Any = None,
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
    ):
        return None

    if model_override is not None:
        return clone_model_without_cache_config(model_override)

    assert target is not None
    effective_timeout_s = max(0.05, float(timeout_ms or target.timeout_ms) / 1000.0)
    instance_root = infer_instance_root(agent)
    key = _cache_key(
        agent,
        target,
        max_output_tokens=max_output_tokens,
        timeout_seconds=effective_timeout_s,
        instance_root=instance_root,
    )
    strands_runtime = getattr(agent, "strands_runtime", None)
    with _CACHE_LOCK:
        cached = (
            getattr(strands_runtime, "system1_model_cache", None)
            if strands_runtime is not None
            else None
        )
        if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == key and cached[1] is not None:
            return cached[1]

    try:
        built = build_strands_model(
            StrandsModelFactoryConfig(
                provider=target.provider,
                model_id=target.model_id,
                temperature=0.0,
                reasoning_effort=None,
                reasoning_summary=None,
                max_output_tokens=max(64, int(max_output_tokens)),
                request_timeout_seconds=max(0.5, effective_timeout_s),
                stream_idle_timeout_seconds=max(1.0, effective_timeout_s + 1.0),
                model_call_timeout_seconds=max(1.0, effective_timeout_s + 1.0),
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
            "event=system1_model_build_failed agent_id=%s provider=%s model_id=%s error=%s",
            getattr(agent, "id", None),
            target.provider,
            target.model_id,
            exc,
        )
        return None

    if strands_runtime is not None and hasattr(strands_runtime, "system1_model_cache"):
        with _CACHE_LOCK:
            strands_runtime.system1_model_cache = (key, cache_free)
    return cache_free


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
    return schema.model_validate(parsed)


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
            if isinstance(inner_start, Mapping) and inner_start.get("toolUse"):
                raise _System1ToolAttemptError("System 1 model attempted a tool call.")
        delta = event.get("contentBlockDelta")
        if isinstance(delta, Mapping):
            inner_delta = delta.get("delta")
            if isinstance(inner_delta, Mapping):
                if inner_delta.get("toolUse"):
                    raise _System1ToolAttemptError("System 1 model emitted toolUse delta.")
                if isinstance(inner_delta.get("text"), str):
                    text_parts.append(inner_delta["text"])
        stop = event.get("messageStop")
        if isinstance(stop, Mapping) and stop.get("stopReason") == "tool_use":
            raise _System1ToolAttemptError("System 1 model stopped with tool_use.")
    return "".join(text_parts)


def _is_permanent_non_reasoning_rejection(exc: BaseException) -> bool:
    text = str(exc or "").lower()
    return (
        ("reasoning" in text or "thinking" in text)
        and any(
            marker in text
            for marker in ("unsupported", "invalid_request", "not supported", "cannot be disabled", "does not support")
        )
    )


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
) -> Optional[_ModelT]:
    """Run one bounded non-reasoning cache-free System 1 JSON call; fail open to None."""

    target = resolve_system1_target(agent)
    effective_timeout_ms = int(
        timeout_ms
        if timeout_ms is not None
        else (target.timeout_ms if target is not None else 500)
    )
    model = select_system1_model(
        agent,
        person_id=person_id,
        key_context=key_context,
        max_output_tokens=max_output_tokens,
        timeout_ms=effective_timeout_ms,
        model_override=model_override,
    )
    if model is None:
        return None

    timeout_seconds = max(0.05, effective_timeout_ms / 1000.0)
    try:
        raw_text = await asyncio.wait_for(
            _collect_stream_text(
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            ),
            timeout=timeout_seconds,
        )
        if last_call_used_personal_key():
            logger.debug(
                "Discarding System 1 response because a personal key was resolved during the call. "
                "event=system1_skipped_personal_key_active agent_id=%s purpose=%s",
                getattr(agent, "id", None),
                purpose,
            )
            return None
        parsed = _parse_strict_json(raw_text, schema)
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
    except (json.JSONDecodeError, ValidationError, ValueError, _System1ToolAttemptError) as exc:
        _record_call_outcome(agent, succeeded=False, purpose=purpose)
        logger.warning(
            "System 1 returned invalid or disallowed output; falling back cleanly. "
            "event=system1_invalid_output agent_id=%s purpose=%s error_type=%s error=%s",
            getattr(agent, "id", None),
            purpose,
            type(exc).__name__,
            exc,
        )
        return None
    except Exception as exc:  # noqa: BLE001 - System 1 is strictly non-authoritative and fail-open
        _record_call_outcome(agent, succeeded=False, purpose=purpose)
        if target is not None and _is_permanent_non_reasoning_rejection(exc):
            diag = _diagnostics_bucket(agent)
            with _CACHE_LOCK:
                routes = diag.setdefault("unsupported_routes", set())
                if isinstance(routes, set):
                    routes.add((target.provider, target.model_id))
            _warn_once(
                agent,
                f"rejected_non_reasoning:{target.provider}:{target.model_id}",
                "System 1 provider rejected non-reasoning request parameters; disabling this System 1 route fail-open. "
                "event=system1_non_reasoning_rejected agent_id=%s provider=%s model_id=%s error=%s",
                getattr(agent, "id", None),
                target.provider,
                target.model_id,
                exc,
            )
            return None
        logger.warning(
            "System 1 call failed; falling back cleanly. "
            "event=system1_call_failed agent_id=%s purpose=%s error_type=%s error=%s",
            getattr(agent, "id", None),
            purpose,
            type(exc).__name__,
            exc,
        )
        return None

    _record_call_outcome(agent, succeeded=True, purpose=purpose)
    return parsed


def invoke_system1_json_sync(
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
) -> Optional[_ModelT]:
    """Run ``invoke_system1_json_async`` from synchronous worker threads safely."""

    coro = invoke_system1_json_async(
        agent,
        purpose=purpose,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema=schema,
        timeout_ms=timeout_ms,
        max_output_tokens=max_output_tokens,
        person_id=person_id,
        key_context=key_context,
        model_override=model_override,
    )
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    ctx = contextvars.copy_context()
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(ctx.run, asyncio.run, coro).result()


__all__ = [
    "ResolvedSystem1Target",
    "invoke_system1_json_async",
    "invoke_system1_json_sync",
    "is_system1_available",
    "parse_system1_settings",
    "resolve_system1_target",
    "select_system1_model",
]

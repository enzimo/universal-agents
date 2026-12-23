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
    task_key_context,
    with_key_context,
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
_MAX_CACHED_SYSTEM1_MODELS = 8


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


def is_permanent_non_reasoning_rejection(exc: BaseException) -> bool:
    """Detect provider 400 / invalid-parameter refusals when a model cannot disable reasoning."""

    text = str(exc or "").lower()
    status_code = _extract_http_status_code(exc)
    is_client_error = status_code == 400 or any(
        marker in text
        for marker in (
            "400",
            "bad request",
            "invalid_request",
            "invalid argument",
            "unsupported value",
            "unsupported parameter",
            "not supported",
            "is invalid",
        )
    )
    if not is_client_error:
        return False
    reasoning_param_markers = (
        "reasoning",
        "thinking",
        "thinking_budget",
        "thinking_config",
        "budget 0",
        "value: 'none'",
        'value: "none"',
        "'none' is not supported",
        '"none" is not supported',
        "effort",
    )
    return any(marker in text for marker in reasoning_param_markers)


def _effective_signed_key_context(
    *,
    person_id: Optional[str],
    key_context: Optional[Mapping[str, Any]],
) -> Optional[dict[str, Any]]:
    if key_context and ({"task_context", "schedule_run"} & set(key_context.keys())):
        ctx = dict(key_context)
        if person_id:
            ctx.setdefault("canonical_user_id", str(person_id).strip())
        return ctx
    bound = task_key_context()
    if bound:
        ctx = dict(bound)
        if person_id:
            ctx.setdefault("canonical_user_id", str(person_id).strip())
        return ctx
    return None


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
    effective_key_ctx = _effective_signed_key_context(
        person_id=person_id,
        key_context=key_context,
    )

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
    except ValidationError as exc:
        _record_call_outcome(agent, succeeded=False, purpose=purpose)
        # Never log rejected input values, msg, or ctx (which may quote private turn text).
        error_summary = [
            (tuple(err.get("loc", ())), err.get("type"))
            for err in exc.errors(include_input=False, include_url=False)
        ]
        logger.warning(
            "System 1 returned schema-invalid output; falling back cleanly. "
            "event=system1_invalid_output agent_id=%s purpose=%s error_type=ValidationError fields=%s",
            getattr(agent, "id", None),
            purpose,
            error_summary,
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
        if target is not None and is_permanent_non_reasoning_rejection(exc):
            diag = _diagnostics_bucket(agent)
            with _CACHE_LOCK:
                routes = diag.setdefault("unsupported_routes", set())
                if isinstance(routes, set):
                    routes.add((target.provider, target.model_id))
            _warn_once(
                agent,
                f"rejected_non_reasoning:{target.provider}:{target.model_id}",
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
    "is_system1_available",
    "parse_system1_settings",
    "resolve_system1_target",
    "select_system1_model",
]

"""Provider prompt caching policy, cache-key derivation, and per-call model scoping.

All shared Strands model objects built by ``custom_agents.strands_model_factory``
carry ``cache_config=None`` so any caller that bypasses turn middleware (one-shot
summaries, reviews, probes, or direct invocations) fails closed to no caching.
Turn-level middleware attaches a per-call ``CacheConfig`` by shallow-copying the
model with a plain ``dict`` config and rebinding instance-level stream wrappers,
leaving the shared model untouched across concurrent execution lanes.
"""

from __future__ import annotations

from collections import OrderedDict
import copy
from dataclasses import dataclass, replace
import hashlib
import hmac
import json
import logging
from pathlib import Path
import re
import threading
from typing import Any, AsyncGenerator, Callable, Literal, Mapping, Optional, Sequence

from strands.models.model import CacheConfig
from strands.types.exceptions import (
    ContextWindowOverflowException,
    ModelThrottledException,
)

from custom_agents.model_keys import rebind_model_keys
from custom_agents.model_stream_watchdog import (
    guard_model_stream,
    strip_model_stream_watchdog,
)
from custom_agents.strands_model_factory import (
    XAI_PROVIDER,
    is_openai_reasoning_model,
)
from custom_messages.contracts.runtime_v1 import MEM_REVIEW_AGENT_TYPE
from default_values import LLM_DEFAULTS
from runtime_settings.models import PromptCachingSettings
from ua_kernel.instance_layout import InstanceLayout
from ua_kernel.model_request_options import (
    LITELLM_API_MODE_RESPONSES,
    OPENAI_CODEX_PROVIDER,
    XAI_OAUTH_PROVIDER,
    normalize_litellm_api_mode,
    normalize_model_provider,
)
from custom_transport.protocol1.prompt_cache_scope_key import load_prompt_cache_scope_key
from ua_kernel.provider_errors import iter_exception_chain

logger = logging.getLogger(__name__)

PROMPT_CACHE_SCOPE_DOMAIN = b"universal-agents/prompt-cache-scope/v1\n"
PROMPT_CACHE_DYNAMIC_TRAILING_BLOCKS_KEY = "prompt_cache_dynamic_trailing_blocks"
_TTL_TOKEN_RE = re.compile(
    r"\bttl\b|cache_control\.ttl|cachepoint\.ttl|cache_point\.ttl|prompt_cache_retention",
    re.IGNORECASE,
)
_OPENAI_EXTENDED_RETENTION_TTL = "24h"
_TRACKED_REJECTABLE_TTLS = frozenset({"1h", "5m", _OPENAI_EXTENDED_RETENTION_TTL})

# Instance attributes that Strands models assign on ``self`` after a rejected request
# so later calls skip the unsupported provider feature. Scoped per-call shallow clones
# copy these back to the shared model after each call finishes or fails.
STRANDS_LEARNED_MODEL_ATTRIBUTES: tuple[str, ...] = (
    "_streaming_tool_use_unsupported_model_id",
    "_tool_result_turn_separation_model_id",
    "_rejected_reasoning_model_id",
)

UPKEEP_AGENT_TYPES = frozenset({MEM_REVIEW_AGENT_TYPE})
_EFFORT_RANK: dict[str, int] = {
    "none": 0,
    "minimal": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
    "xhigh": 4,
    "max": 4,
    "ultra": 5,
}
_GROK_REASONING_PREFIXES = (
    "grok-3-mini",
    "grok-4.20-multi-agent",
    "grok-4.3",
    "grok-4.5",
)
_CACHE_POINT_PROVIDERS = frozenset({"anthropic", "bedrock"})
_OPENAI_ROUTING_PROVIDERS = frozenset(
    {"openai", OPENAI_CODEX_PROVIDER, XAI_PROVIDER, XAI_OAUTH_PROVIDER}
)

_TTL_FALLBACK_LOCK = threading.Lock()
_REJECTED_TTL_BY_ROUTE: dict[tuple[str, str], set[str]] = {}

_MISSING_SCOPE_KEY_LOCK = threading.Lock()
_WARNED_MISSING_SCOPE_KEYS: set[str] = set()

_SCOPE_KEY_CACHE_LOCK = threading.Lock()
_SCOPE_KEY_CACHE: dict[str, Optional[bytes]] = {}

_WARM_PREFIX_LOCK = threading.Lock()
_WARM_PREFIX_BY_TASK: OrderedDict[str, dict[str, Any]] = OrderedDict()
_MAX_WARM_PREFIX_ENTRIES = 64


def _strip_message_tracking_ids(raw_messages: Any) -> list[dict[str, Any]]:
    """Deep-copy live Strands messages while dropping non-wire tracking_id annotations."""
    if not isinstance(raw_messages, list):
        return []
    copied: list[dict[str, Any]] = []
    for msg in raw_messages:
        if not isinstance(msg, Mapping):
            continue
        item = {k: copy.deepcopy(v) for k, v in msg.items() if k != "tracking_id"}
        copied.append(item)
    return copied


def record_warm_compaction_prefix(
    *,
    task_id: str,
    provider: str,
    model_id: str,
    system_prompt: Any,
    cache_config: Optional[CacheConfig] = None,
    tool_specs: Any = None,
    messages: Any = None,
    reasoning_effort: Optional[str] = None,
    included_task_ids: Any = None,
    snapshot_revision: Optional[int] = None,
    base_snapshot_sha256: Optional[str] = None,
) -> None:
    """Record an immutable live request prefix snapshot for prefix-matched warm compaction."""

    cleaned_task = str(task_id or "").strip()
    if not cleaned_task or not system_prompt:
        return
    # Follow Strands' split_system_prompt semantics so both string-only providers
    # (OpenAIModel, OpenAIResponsesModel) and block-list providers (AnthropicModel,
    # BedrockModel, LiteLLMModel) receive the identical Layer-1 + Layer-2 system prompt.
    if isinstance(system_prompt, str):
        sys_str: Optional[str] = system_prompt
        sys_blocks: Any = [{"text": system_prompt}]
    elif isinstance(system_prompt, list):
        sys_blocks = copy.deepcopy(system_prompt)
        text_parts = [
            block["text"]
            for block in sys_blocks
            if isinstance(block, Mapping) and isinstance(block.get("text"), str)
        ]
        sys_str = "\n".join(text_parts) if text_parts else None
    else:
        return
    cleaned_included = frozenset(
        str(tid).strip() for tid in (included_task_ids or ()) if str(tid).strip()
    )
    entry = {
        "provider": str(provider or "").strip().lower(),
        "model_id": str(model_id or "").strip().lower(),
        "reasoning_effort": str(reasoning_effort or "").strip().lower() or None,
        "system_prompt": sys_str,
        "system_prompt_content": sys_blocks,
        "tool_specs": copy.deepcopy(list(tool_specs)) if isinstance(tool_specs, Sequence) else None,
        "messages": _strip_message_tracking_ids(messages),
        "included_task_ids": cleaned_included,
        "snapshot_revision": int(snapshot_revision) if snapshot_revision is not None else None,
        "base_snapshot_sha256": str(base_snapshot_sha256 or "").strip() or None,
        "cache_enabled": cache_config is not None,
        "cache_config": copy.copy(cache_config) if cache_config is not None else None,
    }
    with _WARM_PREFIX_LOCK:
        _WARM_PREFIX_BY_TASK[cleaned_task] = entry
        _WARM_PREFIX_BY_TASK.move_to_end(cleaned_task)
        while len(_WARM_PREFIX_BY_TASK) > _MAX_WARM_PREFIX_ENTRIES:
            _WARM_PREFIX_BY_TASK.popitem(last=False)


def pop_warm_compaction_prefix(task_id: Optional[str]) -> Optional[dict[str, Any]]:
    """Pop and return the recorded warm compaction prefix snapshot for ``task_id``."""

    cleaned_task = str(task_id or "").strip()
    if not cleaned_task:
        return None
    with _WARM_PREFIX_LOCK:
        return _WARM_PREFIX_BY_TASK.pop(cleaned_task, None)


@dataclass(frozen=True)
class PromptCachingPolicy:
    """Normalized prompt-caching configuration for one agent."""

    enabled: bool = True
    strategy: Literal["auto", "anthropic"] = "auto"
    ttl: Literal["auto", "5m", "1h"] = "auto"
    upkeep_reasoning_effort: Literal["low", "medium", "off"] = "low"


def prompt_caching_policy_from_mapping(
    raw: Mapping[str, Any] | PromptCachingPolicy | None,
) -> PromptCachingPolicy:
    """Normalize a config dict or policy into a ``PromptCachingPolicy``."""

    if isinstance(raw, PromptCachingPolicy):
        return raw
    defaults = LLM_DEFAULTS.prompt_caching.value
    merged = {**defaults, **dict(raw or {})}
    validated = PromptCachingSettings.model_validate(merged)
    return PromptCachingPolicy(
        enabled=validated.enabled,
        strategy=validated.strategy,
        ttl=validated.ttl,
        upkeep_reasoning_effort=validated.upkeep_reasoning_effort,
    )


def is_upkeep_agent_type(agent_type: str | None) -> bool:
    """Return whether ``agent_type`` is a background maintenance agent."""

    return str(agent_type or "").strip() in UPKEEP_AGENT_TYPES


def _supports_default_upkeep_effort(
    *, provider: str | None, model_id: str | None
) -> bool:
    normalized_model = str(model_id or "").strip().lower()
    if not normalized_model:
        return False
    if is_openai_reasoning_model(normalized_model):
        return True
    normalized_provider = (
        normalize_model_provider(provider) if str(provider or "").strip() else ""
    )
    if normalized_provider in {XAI_PROVIDER, XAI_OAUTH_PROVIDER}:
        return normalized_model.startswith(_GROK_REASONING_PREFIXES)
    return False


def resolve_upkeep_reasoning_effort(
    policy: PromptCachingPolicy | Mapping[str, Any] | None,
    configured_effort: str | None,
    *,
    provider: str | None = None,
    model_id: str | None = None,
    default_provider: str | None = None,
    default_model_id: str | None = None,
) -> Optional[str]:
    """Return bounded reasoning effort for background upkeep calls when applicable.

    When ``default_provider`` / ``default_model_id`` are supplied and the upkeep
    call targets a different model than the agent's main model, the main model's
    ``configured_effort`` is not inherited; only models known to accept default
    reasoning effort receive the upkeep cap.
    """

    resolved_policy = prompt_caching_policy_from_mapping(policy)
    effective_configured = configured_effort
    if (
        (default_provider is not None or default_model_id is not None)
        and _normalized_route_key(provider, model_id)
        != _normalized_route_key(default_provider, default_model_id)
    ):
        effective_configured = None
    normalized_configured = str(effective_configured or "").strip().lower() or None
    cap = resolved_policy.upkeep_reasoning_effort
    if cap == "off":
        return normalized_configured
    cap_rank = _EFFORT_RANK[cap]
    if normalized_configured is not None:
        configured_rank = _EFFORT_RANK.get(normalized_configured)
        if configured_rank is None or configured_rank > cap_rank:
            return cap
        return normalized_configured
    if _supports_default_upkeep_effort(provider=provider, model_id=model_id):
        return cap
    return None


def _normalized_route_key(provider: str | None, model_id: str | None) -> tuple[str, str]:
    normalized_provider = (
        normalize_model_provider(provider) if str(provider or "").strip() else ""
    )
    return (normalized_provider, str(model_id or "").strip().lower())


def is_ttl_rejected(provider: str | None, model_id: str | None, ttl: str) -> bool:
    """Return whether this process already observed ``ttl`` rejected for ``(provider, model_id)``."""

    key = _normalized_route_key(provider, model_id)
    if not key[0] or not key[1]:
        return False
    with _TTL_FALLBACK_LOCK:
        return ttl in _REJECTED_TTL_BY_ROUTE.get(key, ())


def is_extended_ttl_rejected(provider: str | None, model_id: str | None) -> bool:
    """Return whether this process already observed ``ttl='1h'`` rejected for ``(provider, model_id)``."""

    return is_ttl_rejected(provider, model_id, "1h")


def record_ttl_rejected(provider: str | None, model_id: str | None, rejected_ttl: str) -> None:
    """Remember that ``(provider, model_id)`` rejected ``rejected_ttl`` in this process."""

    key = _normalized_route_key(provider, model_id)
    if not key[0] or not key[1] or rejected_ttl not in _TRACKED_REJECTABLE_TTLS:
        return
    with _TTL_FALLBACK_LOCK:
        entry = _REJECTED_TTL_BY_ROUTE.setdefault(key, set())
        entry.add(rejected_ttl)
        if rejected_ttl == "5m":
            entry.add("1h")


def record_extended_ttl_rejected(provider: str | None, model_id: str | None) -> None:
    """Remember that ``(provider, model_id)`` rejected extended cache TTL in this process."""

    record_ttl_rejected(provider, model_id, "1h")


def clear_rejected_extended_ttl_routes() -> None:
    """Reset remembered rejected-TTL routes (for tests)."""

    with _TTL_FALLBACK_LOCK:
        _REJECTED_TTL_BY_ROUTE.clear()


def _step_down_rejected_ttl(
    provider: str | None,
    model_id: str | None,
    ttl: Optional[str],
) -> Optional[str]:
    if ttl == _OPENAI_EXTENDED_RETENTION_TTL and is_ttl_rejected(
        provider, model_id, _OPENAI_EXTENDED_RETENTION_TTL
    ):
        return None
    if ttl == "1h" and is_ttl_rejected(provider, model_id, "1h"):
        ttl = "5m"
    if ttl == "5m" and is_ttl_rejected(provider, model_id, "5m"):
        return None
    return ttl


def resolve_cache_ttl(
    policy: PromptCachingPolicy | Mapping[str, Any] | None,
    *,
    is_team_lead: bool,
    is_scheduled: bool = False,
    is_background_upkeep: bool = False,
    is_one_shot: bool = False,
    provider: str | None = None,
    model_id: str | None = None,
) -> Optional[str]:
    """Resolve provider cache TTL (``'5m'``/``'1h'`` for Claude routes, ``'24h'`` for interactive OpenAI leads), or ``None``."""

    resolved_policy = prompt_caching_policy_from_mapping(policy)
    if not resolved_policy.enabled or is_one_shot:
        return None
    normalized_provider = (
        normalize_model_provider(provider) if str(provider or "").strip() else ""
    )
    if normalized_provider == "openai":
        if (
            resolved_policy.ttl == "auto"
            and is_team_lead
            and not is_scheduled
            and not is_background_upkeep
        ):
            return _step_down_rejected_ttl(
                provider, model_id, _OPENAI_EXTENDED_RETENTION_TTL
            )
        return None
    if resolved_policy.ttl in ("5m", "1h"):
        ttl = resolved_policy.ttl
    elif is_team_lead and not is_scheduled and not is_background_upkeep:
        ttl = "1h"
    else:
        ttl = "5m"
    return _step_down_rejected_ttl(provider, model_id, ttl)


def _litellm_route_takes_cache_points(
    *,
    model_id: str,
    strategy: Literal["auto", "anthropic"],
    model: Any = None,
) -> bool:
    """Return whether a LiteLLM Chat Completions route uses Claude-style cache points."""

    lowered = str(model_id or "").strip().lower()
    if "deepseek" in lowered or getattr(model, "_reasoning_replay_mode", None) == "deepseek_tool_calls":
        return False

    if model is not None:
        from strands.models.litellm import LiteLLMModel, _may_take_cache_points

        if isinstance(model, LiteLLMModel):
            prompt_caching = model.model_info.capabilities.prompt_caching
            if prompt_caching == "cache_points":
                return True
            if strategy != "anthropic" or prompt_caching == "unsupported":
                return False
            backend = model._backend()
            if prompt_caching == "auto" and not (
                backend and "claude" in backend[0].lower()
            ):
                return False
            return _may_take_cache_points(backend)

    if "gemini" in lowered:
        return False
    if "claude" in lowered or lowered.startswith("anthropic/"):
        return True
    return False


def _litellm_route_accepts_cache_key(*, model_id: str, model: Any = None) -> bool:
    """Return whether a LiteLLM Chat Completions route accepts ``prompt_cache_key`` without warnings."""

    if model is not None:
        from strands.models.litellm import LiteLLMModel

        if isinstance(model, LiteLLMModel):
            return bool(model._accepts_prompt_cache_key())

    lowered = str(model_id or "").strip().lower()
    if not lowered or "gemini" in lowered or "claude" in lowered or lowered.startswith("anthropic/"):
        return False
    return True


def _openai_routing_cache_config(
    *,
    normalized_provider: str,
    effective_ttl: Optional[str],
    cache_key: Optional[str],
) -> Optional[CacheConfig]:
    if not cache_key:
        return None
    if normalized_provider == "openai" and effective_ttl == _OPENAI_EXTENDED_RETENTION_TTL:
        return CacheConfig(cache_key=cache_key, ttl=effective_ttl)
    return CacheConfig(cache_key=cache_key)


def build_cache_config(
    *,
    provider: str,
    model_id: str,
    litellm_api_mode: str = "chat_completions",
    policy: PromptCachingPolicy | Mapping[str, Any] | None = None,
    ttl: Optional[str] = None,
    cache_key: Optional[str] = None,
    disable_caching: bool = False,
    model: Any = None,
) -> Optional[CacheConfig]:
    """Build a provider-appropriate Strands ``CacheConfig`` with zero unsupported-field warnings.

    Anthropic, Bedrock, and LiteLLM Claude cache-point routes receive ``strategy``
    and ``ttl`` (``'5m'`` or ``'1h'``). Public OpenAI routes receive ``cache_key``
    plus ``ttl='24h'`` when ``ttl == '24h'`` (mapping to ``prompt_cache_retention``
    without warnings). OpenAI Codex, xAI, OpenAI Chat fallback, LiteLLM Responses,
    and LiteLLM OpenAI-compatible routes receive only ``cache_key`` (leaving
    ``ttl=None`` so Strands does not warn about Claude TTL literals on OpenAI routes).
    """

    resolved_policy = prompt_caching_policy_from_mapping(policy)
    if disable_caching or not resolved_policy.enabled:
        return None

    normalized_provider = normalize_model_provider(provider)
    normalized_api_mode = normalize_litellm_api_mode(litellm_api_mode)
    effective_ttl = _step_down_rejected_ttl(normalized_provider, model_id, ttl)

    if normalized_provider == "gemini":
        return None

    if normalized_provider in _CACHE_POINT_PROVIDERS:
        return CacheConfig(strategy=resolved_policy.strategy, ttl=effective_ttl)

    if normalized_provider in _OPENAI_ROUTING_PROVIDERS or (
        normalized_provider == "litellm"
        and normalized_api_mode == LITELLM_API_MODE_RESPONSES
    ):
        return _openai_routing_cache_config(
            normalized_provider=normalized_provider,
            effective_ttl=effective_ttl,
            cache_key=cache_key,
        )

    if normalized_provider == "litellm":
        if _litellm_route_takes_cache_points(
            model_id=model_id,
            strategy=resolved_policy.strategy,
            model=model,
        ):
            return CacheConfig(strategy=resolved_policy.strategy, ttl=effective_ttl)
        if cache_key and _litellm_route_accepts_cache_key(
            model_id=model_id,
            model=model,
        ):
            return CacheConfig(cache_key=cache_key)
        return None

    # Unlisted providers fall back to OpenAIModel (Chat Completions) in strands_model_factory.
    if not cache_key:
        return None
    return CacheConfig(cache_key=cache_key)


def warm_compaction_cache_config(
    cache_config: Optional[CacheConfig],
    *,
    model: Any = None,
) -> Optional[CacheConfig]:
    """Return a warm-compaction ``CacheConfig`` that reads cached prefixes without writing trailing message entries.

    On cache-point routes (Anthropic, Bedrock, LiteLLM Claude, and OpenAI models
    whose ``model_info`` supports message cache points), disables the trailing
    message cache write marker (``messages_ttl=False``) while preserving
    ``strategy``, ``ttl``, and ``cache_key`` for tools and system prompt reads.
    On routing-key-only routes where Strands warns on ``messages_ttl``, returns
    a shallow copy preserving ``cache_key`` and ``ttl``.
    """

    if cache_config is None:
        return None
    if cache_config.cache_key is None:
        return replace(cache_config, messages_ttl=False)
    prompt_caching_cap = getattr(
        getattr(getattr(model, "model_info", None), "capabilities", None),
        "prompt_caching",
        None,
    )
    if prompt_caching_cap == "cache_points":
        return replace(cache_config, messages_ttl=False)
    return copy.copy(cache_config)


def _warn_missing_scope_key_once(path: Path | None) -> None:
    marker = str(path) if path is not None else "<no-layout>"
    with _MISSING_SCOPE_KEY_LOCK:
        if marker in _WARNED_MISSING_SCOPE_KEYS:
            return
        _WARNED_MISSING_SCOPE_KEYS.add(marker)
    logger.warning(
        "Prompt cache scope key file is missing; falling back to team+agent_type cache scope "
        "without a person identifier. event=prompt_cache_scope_key_missing path=%s",
        marker,
    )


def clear_missing_scope_key_warnings() -> None:
    """Reset one-time missing-key warning tracking (for tests)."""

    with _MISSING_SCOPE_KEY_LOCK:
        _WARNED_MISSING_SCOPE_KEYS.clear()


def _load_cached_prompt_cache_scope_key(layout: InstanceLayout | None) -> Optional[bytes]:
    """Return the instance scope key, caching both loaded and missing/unreadable states per path."""

    if layout is None:
        return None
    cache_key = str(layout.trust_prompt_cache_scope_key_path)
    with _SCOPE_KEY_CACHE_LOCK:
        if cache_key in _SCOPE_KEY_CACHE:
            return _SCOPE_KEY_CACHE[cache_key]
    loaded = load_prompt_cache_scope_key(layout)
    with _SCOPE_KEY_CACHE_LOCK:
        _SCOPE_KEY_CACHE[cache_key] = loaded
    return loaded


def clear_prompt_cache_scope_key_cache() -> None:
    """Clear per-process cached scope keys and missing-key markers (for tests)."""

    with _SCOPE_KEY_CACHE_LOCK:
        _SCOPE_KEY_CACHE.clear()


def _canonical_tool_specs(tool_specs: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for spec in tool_specs or ():
        if isinstance(spec, Mapping):
            normalized.append(dict(spec))
    normalized.sort(key=lambda item: str(item.get("name") or ""))
    return normalized


def compute_prompt_cache_key(
    *,
    team_id: str,
    verified_person_id: str | None,
    agent_type: str,
    model_id: str,
    tool_specs: Sequence[Mapping[str, Any]] | None = None,
    system_prompt: str | None = None,
    layout: InstanceLayout | None = None,
    scope_secret: bytes | None = None,
) -> str:
    """Compute a 36-character ASCII ``ua-<scope16>-<prefix16>`` routing key.

    The scope component uses HMAC-SHA256 with the instance's dedicated prompt-cache
    scope key (``trust/prompt-cache-scope.key.json``) over ``team_id``, an explicit
    ``'person'`` or ``'system'`` scope kind, the verified person id (when present),
    and ``agent_type`` so raw identifiers are never exposed or testable offline.
    If the key file is missing, it logs ``event=prompt_cache_scope_key_missing``
    once and falls back to an unkeyed ``team_id + agent_type`` scope with no person
    identifier.
    """

    key = (
        scope_secret
        if scope_secret is not None
        else _load_cached_prompt_cache_scope_key(layout)
    )
    normalized_team = str(team_id or "").strip()
    normalized_agent_type = str(agent_type or "").strip()
    normalized_person = str(verified_person_id or "").strip() or None

    if key is not None:
        scope_kind = "person" if normalized_person is not None else "system"
        scope_payload = (
            PROMPT_CACHE_SCOPE_DOMAIN
            + f"{normalized_team}\n{scope_kind}\n{normalized_person or ''}\n{normalized_agent_type}".encode(
                "utf-8"
            )
        )
        scope_hash = hmac.new(key, scope_payload, hashlib.sha256).hexdigest()[:16]
    else:
        _warn_missing_scope_key_once(
            layout.trust_prompt_cache_scope_key_path if layout is not None else None
        )
        fallback_payload = (
            PROMPT_CACHE_SCOPE_DOMAIN
            + f"unkeyed\n{normalized_team}\n{normalized_agent_type}".encode("utf-8")
        )
        scope_hash = hashlib.sha256(fallback_payload).hexdigest()[:16]

    prefix_payload = json.dumps(
        {
            "model_id": str(model_id or ""),
            "system_prompt": str(system_prompt or ""),
            "tools": _canonical_tool_specs(tool_specs),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    ).encode("utf-8")
    prefix_hash = hashlib.sha256(prefix_payload).hexdigest()[:16]
    return f"ua-{scope_hash}-{prefix_hash}"


def clone_model_with_cache_config(
    model: Any,
    cache_config: Optional[CacheConfig],
) -> Any:
    """Return a shallow copy of ``model`` with a fresh plain ``dict`` config carrying ``cache_config``.

    Rebinds key-lookup and stream-watchdog wrappers on the shallow copy so
    ``cloned.stream(...)`` executes against ``cloned`` without mutating the
    shared ``model`` instance or holding any ContextVar across async yields.
    """

    if model is None or not isinstance(getattr(model, "config", None), Mapping):
        return model
    cloned = copy.copy(model)
    new_config = dict(model.config)
    if cache_config is None:
        new_config.pop("cache_config", None)
    else:
        new_config["cache_config"] = cache_config
    cloned.config = new_config
    watchdog_limits = strip_model_stream_watchdog(cloned)
    rebind_model_keys(cloned)
    if watchdog_limits is not None:
        guard_model_stream(cloned, watchdog_limits)
    return cloned


def clone_model_without_cache_config(model: Any) -> Any:
    """Ensure one-shot callers invoke ``model`` with ``cache_config`` stripped."""

    if model is None:
        return None
    config = getattr(model, "config", None)
    if isinstance(config, Mapping) and config.get("cache_config") is not None:
        return clone_model_with_cache_config(model, None)
    return model


def sync_learned_model_state(source: Any, target: Any) -> None:
    """Copy provider-fallback attributes learned during a scoped call back to the shared model."""

    if source is None or target is None or source is target:
        return
    for attr in STRANDS_LEARNED_MODEL_ATTRIBUTES:
        if hasattr(source, attr):
            value = getattr(source, attr)
            if value is not None and getattr(target, attr, None) != value:
                setattr(target, attr, value)


def is_cache_ttl_rejection_error(exc: BaseException) -> bool:
    """Return whether ``exc`` looks like a provider rejecting an unsupported cache TTL."""

    chain = list(iter_exception_chain(exc))
    if any(
        isinstance(item, (ModelThrottledException, ContextWindowOverflowException))
        for item in chain
    ):
        return False

    for item in chain:
        status = getattr(item, "status_code", None)
        response = getattr(item, "response", None)
        if status is None and isinstance(response, Mapping):
            meta = response.get("ResponseMetadata")
            if isinstance(meta, Mapping):
                status = meta.get("HTTPStatusCode")
        if status is not None and int(status) not in (400, 422):
            continue
        text = f"{type(item).__name__}: {item}".lower()
        mentions_ttl = bool(_TTL_TOKEN_RE.search(text))
        mentions_cache = (
            "cache_control" in text
            or "cachepoint" in text
            or "cache_point" in text
            or "prompt_cache" in text
            or "ephemeral" in text
        )
        mentions_rejection = any(
            token in text
            for token in (
                "invalid",
                "unsupported",
                "not supported",
                "unknown",
                "unexpected",
                "validation",
                "bad request",
                "not allowed",
                "extra inputs",
                "1h",
                "24h",
            )
        )
        if mentions_ttl and (mentions_cache or mentions_rejection):
            return True
    return False


def fallback_cache_config_for_rejected_ttl(
    cache_config: Optional[CacheConfig],
) -> Optional[CacheConfig]:
    """Step down a rejected cache TTL (``'1h' -> '5m'``, ``'5m' -> None``, ``'24h' -> None``)."""

    if cache_config is None or cache_config.ttl is None:
        return None
    if cache_config.ttl == "1h":
        return replace(cache_config, ttl="5m")
    return replace(cache_config, ttl=None)


async def stream_with_ttl_fallback(
    call_stream: Callable[[Optional[CacheConfig]], AsyncGenerator[Any, None]],
    *,
    provider: str,
    model_id: str,
    cache_config: Optional[CacheConfig],
) -> AsyncGenerator[Any, None]:
    """Stream events, stepping down rejected cache TTLs (``'1h' -> '5m' -> None`` or ``'24h' -> None``) before output."""

    active_config = cache_config
    while True:
        yielded = False
        try:
            async for event in call_stream(active_config):
                yielded = True
                yield event
            return
        except Exception as exc:
            fallback = (
                fallback_cache_config_for_rejected_ttl(active_config)
                if not yielded and is_cache_ttl_rejection_error(exc)
                else None
            )
            if fallback is None:
                raise
            rejected_ttl = active_config.ttl if active_config is not None else None
            if rejected_ttl in _TRACKED_REJECTABLE_TTLS:
                record_ttl_rejected(provider, model_id, rejected_ttl)
            logger.warning(
                "Provider rejected prompt cache TTL; retrying with fallback TTL. "
                "event=prompt_cache_ttl_rejected provider=%s model_id=%s "
                "rejected_ttl=%s fallback_ttl=%s error_type=%s",
                provider,
                model_id,
                rejected_ttl,
                fallback.ttl,
                type(exc).__name__,
            )
            active_config = fallback


def build_upkeep_strands_model(
    *,
    upkeep_provider: Optional[str],
    upkeep_model_id: Optional[str],
    default_provider: Optional[str],
    default_model_id: Optional[str],
    prompt_caching: Any = None,
    reasoning_effort: Optional[str] = None,
    temperature: Optional[float] = None,
    context_window_tokens: Optional[int] = None,
    litellm_api_base: Optional[str] = None,
    litellm_api_mode: str = "chat_completions",
    openai_codex: Optional[Mapping[str, Any]] = None,
    xai_oauth: Optional[Mapping[str, Any]] = None,
    instance_root: Optional[str] = None,
    disable_cache_config: bool = False,
) -> Any:
    """Build an upkeep/fast Strands model with capped reasoning effort and optional cache suppression.

    Shared by conversation compaction, conversation summaries, and disposable
    read-only inspection sub-agents so upkeep reasoning-effort capping applies
    uniformly whether a dedicated upkeep model is configured or the caller's
    default provider/model is reused.
    """
    from custom_agents.strands_model_factory import StrandsModelFactoryConfig, build_strands_model

    provider = str(upkeep_provider or default_provider or "").strip()
    model_id = str(upkeep_model_id or default_model_id or "").strip()
    if not provider or not model_id:
        raise ValueError("Upkeep model selection requires a provider and model_id.")
    upkeep_effort = resolve_upkeep_reasoning_effort(
        prompt_caching,
        reasoning_effort,
        provider=provider,
        model_id=model_id,
        default_provider=default_provider,
        default_model_id=default_model_id,
    )
    built = build_strands_model(
        StrandsModelFactoryConfig(
            provider=provider,
            model_id=model_id,
            temperature=temperature if provider.lower() == "litellm" else None,
            reasoning_effort=upkeep_effort,
            context_window_tokens=context_window_tokens,
            litellm_api_base=litellm_api_base,
            litellm_api_mode=litellm_api_mode,
            openai_codex=openai_codex,
            xai_oauth=xai_oauth,
            instance_root=instance_root,
        )
    )
    return clone_model_without_cache_config(built) if disable_cache_config else built


__all__ = [
    "PROMPT_CACHE_DYNAMIC_TRAILING_BLOCKS_KEY",
    "PROMPT_CACHE_SCOPE_DOMAIN",
    "PromptCachingPolicy",
    "STRANDS_LEARNED_MODEL_ATTRIBUTES",
    "UPKEEP_AGENT_TYPES",
    "build_cache_config",
    "build_upkeep_strands_model",
    "clear_missing_scope_key_warnings",
    "clear_prompt_cache_scope_key_cache",
    "clear_rejected_extended_ttl_routes",
    "clone_model_with_cache_config",
    "clone_model_without_cache_config",
    "compute_prompt_cache_key",
    "fallback_cache_config_for_rejected_ttl",
    "is_cache_ttl_rejection_error",
    "is_extended_ttl_rejected",
    "is_ttl_rejected",
    "is_upkeep_agent_type",
    "pop_warm_compaction_prefix",
    "prompt_caching_policy_from_mapping",
    "record_extended_ttl_rejected",
    "record_ttl_rejected",
    "record_warm_compaction_prefix",
    "resolve_cache_ttl",
    "resolve_upkeep_reasoning_effort",
    "stream_with_ttl_fallback",
    "sync_learned_model_state",
    "warm_compaction_cache_config",
]

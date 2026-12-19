"""Validated request-transport options shared across runtime configuration paths."""

from __future__ import annotations

from typing import Any, Optional


LITELLM_API_MODE_CHAT_COMPLETIONS = "chat_completions"
LITELLM_API_MODE_RESPONSES = "responses"
LITELLM_API_MODES = frozenset(
    {
        LITELLM_API_MODE_CHAT_COMPLETIONS,
        LITELLM_API_MODE_RESPONSES,
    }
)
REASONING_SUMMARY_NATIVE_RESPONSES_PROVIDERS = frozenset(
    {
        "openai",
        "openai-codex",
    }
)

REASONING_SUMMARY_AUTO = "auto"
REASONING_SUMMARY_CONCISE = "concise"
REASONING_SUMMARY_DETAILED = "detailed"
REASONING_SUMMARY_VALUES = frozenset(
    {
        REASONING_SUMMARY_AUTO,
        REASONING_SUMMARY_CONCISE,
        REASONING_SUMMARY_DETAILED,
    }
)


def normalize_litellm_api_mode(value: Any) -> str:
    """Return a canonical LiteLLM transport mode or raise for invalid config."""

    normalized = str(value or LITELLM_API_MODE_CHAT_COMPLETIONS).strip().lower()
    if normalized not in LITELLM_API_MODES:
        allowed = ", ".join(sorted(LITELLM_API_MODES))
        raise ValueError(f"litellm_api_mode must be one of: {allowed}.")
    return normalized


def normalize_reasoning_summary(value: Any) -> Optional[str]:
    """Return a canonical OpenAI reasoning-summary request value."""

    if value in (None, ""):
        return None
    normalized = str(value).strip().lower()
    if normalized not in REASONING_SUMMARY_VALUES:
        allowed = ", ".join(sorted(REASONING_SUMMARY_VALUES))
        raise ValueError(f"reasoning_summary must be null or one of: {allowed}.")
    return normalized


def is_reasoning_summary_responses_transport(
    provider: Any,
    litellm_api_mode: Any = None,
) -> bool:
    """Return whether a canonical provider route can carry reasoning.summary."""

    normalized_provider = str(provider or "").strip().lower()
    if normalized_provider in REASONING_SUMMARY_NATIVE_RESPONSES_PROVIDERS:
        return True
    return (
        normalized_provider == "litellm"
        and normalize_litellm_api_mode(litellm_api_mode)
        == LITELLM_API_MODE_RESPONSES
    )


MODEL_TOOL_LIMIT_FIELD = "max_tools_per_request"
DEFAULT_MAX_TOOLS_PER_REQUEST = 128

MODEL_CAPABILITY_FIELDS = (
    "supports_image_input",
    "supports_audio_input",
    "supports_file_input",
)
MODEL_TUNING_FIELDS = (
    "reasoning_effort",
    "reasoning_summary",
    "litellm_api_mode",
    "context_window_tokens",
)

OPENAI_CODEX_PROVIDER = "openai-codex"
_OPENAI_CODEX_ALIASES = frozenset(
    {
        "codex",
        "openai-codex",
        "openai codex",
        "openai codex oauth",
        "openai subscription",
        "openai-subscription",
        "openai subscription service",
        "chatgpt",
        "chatgpt codex",
    }
)

XAI_OAUTH_PROVIDER = "xai-oauth"
DEFAULT_XAI_OAUTH_MODEL = "grok-4.5"
_XAI_OAUTH_ALIASES = frozenset(
    {
        "xai-oauth",
        "x-ai-oauth",
        "xai grok oauth",
        "xai-grok-oauth",
        "grok-oauth",
    }
)


def normalize_openai_codex_provider(value: Any) -> str:
    """Normalize provider aliases to canonical ``openai-codex``."""

    normalized = str(value or "").strip().lower().replace("_", "-")
    return OPENAI_CODEX_PROVIDER if normalized in _OPENAI_CODEX_ALIASES else normalized


def is_openai_codex_provider(value: Any) -> bool:
    """Return whether ``value`` names the OpenAI Codex OAuth provider."""

    return normalize_openai_codex_provider(value) == OPENAI_CODEX_PROVIDER


def normalize_xai_oauth_provider(value: Any) -> str:
    """Normalize provider aliases to canonical ``xai-oauth``."""

    normalized = str(value or "").strip().lower().replace("_", "-")
    return XAI_OAUTH_PROVIDER if normalized in _XAI_OAUTH_ALIASES else normalized


def is_xai_oauth_provider(value: Any) -> bool:
    """Return whether ``value`` names the xAI OAuth provider."""

    return normalize_xai_oauth_provider(value) == XAI_OAUTH_PROVIDER


def normalize_model_provider(provider: Any) -> str:
    """Normalize any model provider name or OAuth alias to its canonical lower-case key."""

    normalized = normalize_openai_codex_provider(provider)
    if is_openai_codex_provider(normalized):
        return OPENAI_CODEX_PROVIDER
    normalized = normalize_xai_oauth_provider(normalized)
    if is_xai_oauth_provider(normalized):
        return XAI_OAUTH_PROVIDER
    return str(normalized or "").strip().lower()


def resolve_xai_oauth_model_id(
    provider: Any,
    requested_model_id: Any,
    *,
    inherited_provider: Any = None,
    inherited_model_id: Any = None,
) -> str:
    """Resolve model inheritance when selecting the xAI OAuth provider."""

    requested = str(requested_model_id or "").strip()
    if requested:
        return requested
    inherited = str(inherited_model_id or "").strip()
    if is_xai_oauth_provider(provider):
        if is_xai_oauth_provider(inherited_provider) and inherited:
            return inherited
        return DEFAULT_XAI_OAUTH_MODEL
    return inherited

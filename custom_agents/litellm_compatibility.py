"""Compatibility routing helpers for OpenAI-compatible LiteLLM endpoints."""

from __future__ import annotations

import re
from typing import Optional
from urllib.parse import urlsplit

from ua_kernel.model_request_options import (
    OPENAI_CODEX_PROVIDER,
    normalize_model_provider,
)


_SCHEMA_COMPATIBILITY_HOST_SUFFIXES = {
    "fireworks": ("fireworks.ai",),
    "novita": ("novita.ai",),
}
_OPENAI_API_HOST = "api.openai.com"

# Optional Bedrock regional/vendor prefix (e.g. us.anthropic., global.anthropic., openai.)
# stripped when normalizing model IDs for capability classification.
_BEDROCK_MODEL_PREFIX_RE = re.compile(
    r"^(?:(?:us|eu|ap|apac|global)\.)?(?:anthropic|amazon|meta|mistral|cohere|deepseek|openai|google)\."
)
_MODEL_VERSION_SUFFIX_RE = re.compile(r":\d+$")
# Routing/tier suffix on gateway model IDs (e.g. openrouter/openai/gpt-4o:free, :extended).
_ROUTING_TAG_SUFFIX_RE = re.compile(r":[a-z0-9._-]+$")
# Extra vendor/region prefixes that appear on OpenAI model tails across gateways
# (e.g. us-gov.openai.gpt-5.4, in.openai.gpt-5.6-luna, databricks/databricks-gpt-5-4,
# databricks/system.ai.gpt-6-2-astra, snowflake/openai-gpt-5). Applied inside
# is_openai_model_id so normalize_model_id_tail does not alter unrelated classifiers.
_OPENAI_MODEL_TAIL_PREFIX_RE = re.compile(
    r"^(?:(?:us-gov|in)\.openai\.|databricks-|system\.ai\.|openai-)"
)
# Proprietary OpenAI model families: numbered GPT generations (3.5, 4/4o, 5+),
# unnumbered gpt-<alias>-latest aliases, daybreak-red/blue aliases, chatgpt-*,
# chat-latest, codex-mini, and o-series.
# Explicitly excludes open-weight gpt-oss/gpt-j/gpt-neo models and non-OpenAI vendors.
_OPENAI_MODEL_FAMILY_PATTERN = re.compile(
    r"^(?!gpt-(?:oss|j|neo)(?:$|[-.:]))(?:"
    r"gpt-(?:3\.5|4o?|[5-9]|[1-9]\d+)(?:$|[-.])|"
    r"gpt-[a-z0-9-]+-latest$|"
    r"(?:gpt-)?daybreak-(?:red|blue)(?:$|[-.])|"
    r"chatgpt(?:$|[-.])|"
    r"chat-latest$|"
    r"codex-mini(?:$|[-.])|"
    r"o[1-9](?:$|[-.])"
    r")"
)


def api_base_hostname(api_base: object) -> Optional[str]:
    """Return a normalized API hostname without interpreting malformed URLs."""

    value = str(api_base or "").strip()
    if not value:
        return None
    try:
        hostname = urlsplit(value).hostname
    except ValueError:
        return None
    return str(hostname).strip().lower() if hostname else None


def normalize_model_id_tail(model_id: object) -> str:
    """Normalize a model id by stripping routing slashes, Bedrock region/vendor prefixes, and :N suffixes."""

    tail = str(model_id or "").strip().lower().rsplit("/", 1)[-1]
    tail = _BEDROCK_MODEL_PREFIX_RE.sub("", tail)
    tail = _MODEL_VERSION_SUFFIX_RE.sub("", tail)
    return tail


def is_openai_model_id(model_id: object) -> bool:
    """Return whether a model id's normalized tail identifies an OpenAI model family."""

    tail = normalize_model_id_tail(model_id)
    if not tail:
        return False
    if tail.startswith("ft:"):
        tail = tail[3:].split(":", 1)[0]
    else:
        tail = _ROUTING_TAG_SUFFIX_RE.sub("", tail)
    tail = _OPENAI_MODEL_TAIL_PREFIX_RE.sub("", tail)
    return _OPENAI_MODEL_FAMILY_PATTERN.match(tail) is not None


def is_openai_litellm_route(
    *,
    model_id: object,
    api_base: object = None,
) -> bool:
    """Return whether a LiteLLM route targets an OpenAI model.

    A direct ``api.openai.com`` base always targets OpenAI. Otherwise, match the
    normalized model tail against OpenAI model families so every gateway prefix
    (``chatgpt/``, ``vercel_ai_gateway/openai/``, ``openrouter/openai/``,
    ``azure/``, ``bedrock/openai.``, etc.) behaves consistently. An arbitrary
    ``openai/<name>`` prefix is accepted as OpenAI only when no custom
    ``api_base`` is configured, avoiding false positives on OpenAI-compatible
    local servers such as vLLM or Ollama serving non-OpenAI models.
    """

    normalized_api_base = str(api_base or "").strip()
    if normalized_api_base and api_base_hostname(normalized_api_base) == _OPENAI_API_HOST:
        return True
    if is_openai_model_id(model_id):
        return True
    if not normalized_api_base:
        normalized_model_id = str(model_id or "").strip().lower()
        if normalized_model_id.startswith("openai/") and len(normalized_model_id) > len("openai/"):
            return True
    return False


def uses_openai_default_image_detail(
    *,
    provider: object,
    model_id: object,
    api_base: object = None,
) -> bool:
    """Return whether a provider/model/api_base route should default image detail to 'high'."""

    normalized_provider = normalize_model_provider(provider)
    if normalized_provider in {"openai", OPENAI_CODEX_PROVIDER}:
        return True
    if normalized_provider == "litellm":
        return is_openai_litellm_route(model_id=model_id, api_base=api_base)
    return False


def litellm_schema_compatibility_vendor(
    *,
    provider: object,
    model_id: object,
    api_base: object = None,
) -> Optional[str]:
    """Identify endpoint families that require the reduced UA JSON schemas.

    LiteLLM deployments may route a provider through either a provider-prefixed
    model id or a direct OpenAI-compatible API base with an unprefixed model id.
    Both are part of the effective route and must participate in compatibility
    selection.
    """

    if str(provider or "").strip().lower() != "litellm":
        return None

    normalized_model_id = str(model_id or "").strip().lower()
    for vendor in _SCHEMA_COMPATIBILITY_HOST_SUFFIXES:
        if vendor in normalized_model_id:
            return vendor

    hostname = api_base_hostname(api_base)
    if hostname is None:
        return None
    for vendor, suffixes in _SCHEMA_COMPATIBILITY_HOST_SUFFIXES.items():
        if any(hostname == suffix or hostname.endswith(f".{suffix}") for suffix in suffixes):
            return vendor
    return None


def uses_litellm_compatible_schema(
    *,
    provider: object,
    model_id: object,
    api_base: object = None,
) -> bool:
    """Return whether the effective LiteLLM route needs reduced JSON schemas."""

    return litellm_schema_compatibility_vendor(
        provider=provider,
        model_id=model_id,
        api_base=api_base,
    ) is not None

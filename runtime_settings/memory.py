"""Memory configuration validation shared by config loaders and runtime owners."""

import copy
from typing import Annotated, Any

from pydantic import AfterValidator


BUILTIN_HYDRATION_PLUGIN_IDS = frozenset({"coremem", "usermem", "domain_topic_recall", "knowledge_recall"})

MEMORY_REVIEW_SECTION = "review"
FACT_SUMMARY_MIN_CHARS_KEY = "fact_summary_min_chars"
FACT_SUMMARY_MAX_CHARS_KEY = "fact_summary_max_chars"
DEFAULT_FACT_SUMMARY_MIN_CHARS = 400
DEFAULT_FACT_SUMMARY_MAX_CHARS = 240
MIN_FACT_SUMMARY_MIN_CHARS = 50
MIN_FACT_SUMMARY_MAX_CHARS = 20
MAX_FACT_SUMMARY_MAX_CHARS = 4000

_TEAM_REVIEW_PREFIX = f"agent.memory.{MEMORY_REVIEW_SECTION}"


def _merge_memory_mapping(existing: Any, defaults: Any) -> Any:
    if not isinstance(existing, dict) or not isinstance(defaults, dict):
        return copy.deepcopy(existing)
    merged = copy.deepcopy(defaults)
    for key, value in existing.items():
        if key in merged:
            merged[key] = _merge_memory_mapping(value, merged[key])
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _validate_int_threshold(
    review: dict[str, Any],
    key: str,
    minimum: int,
    *,
    maximum: int | None = None,
    path_prefix: str = _TEAM_REVIEW_PREFIX,
) -> int | None:
    if key not in review:
        return None
    raw = review[key]
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"{path_prefix}.{key} must be an integer, got {raw!r}.")
    if raw < minimum:
        raise ValueError(f"{path_prefix}.{key} must be at least {minimum}, got {raw}.")
    if maximum is not None and raw > maximum:
        raise ValueError(f"{path_prefix}.{key} must be at most {maximum}, got {raw}.")
    return raw


def _format_bounds_error(
    effective_max: int,
    effective_min: int,
    *,
    path_prefix: str,
    override_review: dict[str, Any] | None,
) -> str:
    if override_review is None:
        return (
            f"{path_prefix}.{FACT_SUMMARY_MAX_CHARS_KEY} ({effective_max}) must be less than "
            f"{path_prefix}.{FACT_SUMMARY_MIN_CHARS_KEY} ({effective_min})."
        )
    has_max = FACT_SUMMARY_MAX_CHARS_KEY in override_review
    has_min = FACT_SUMMARY_MIN_CHARS_KEY in override_review
    if has_max and not has_min:
        return (
            f"{path_prefix}.{FACT_SUMMARY_MAX_CHARS_KEY} ({effective_max}) must be less than "
            f"{FACT_SUMMARY_MIN_CHARS_KEY} ({effective_min}, from {_TEAM_REVIEW_PREFIX})."
        )
    if has_min and not has_max:
        return (
            f"{FACT_SUMMARY_MAX_CHARS_KEY} ({effective_max}, from {_TEAM_REVIEW_PREFIX}) must be less than "
            f"{path_prefix}.{FACT_SUMMARY_MIN_CHARS_KEY} ({effective_min})."
        )
    return (
        f"{path_prefix}.{FACT_SUMMARY_MAX_CHARS_KEY} ({effective_max}) must be less than "
        f"{path_prefix}.{FACT_SUMMARY_MIN_CHARS_KEY} ({effective_min})."
    )


def validate_fact_summary_bounds(
    config: dict[str, Any],
    *,
    require_both: bool = False,
    path_prefix: str = _TEAM_REVIEW_PREFIX,
    override_review: dict[str, Any] | None = None,
) -> None:
    """Validate fact-summary length settings on a partial or merged memory config."""
    review = config.get(MEMORY_REVIEW_SECTION)
    if review is None:
        return
    if not isinstance(review, dict):
        raise ValueError(f"{path_prefix} must be a mapping.")
    min_chars = _validate_int_threshold(review, FACT_SUMMARY_MIN_CHARS_KEY, MIN_FACT_SUMMARY_MIN_CHARS, path_prefix=path_prefix)
    max_chars = _validate_int_threshold(
        review,
        FACT_SUMMARY_MAX_CHARS_KEY,
        MIN_FACT_SUMMARY_MAX_CHARS,
        maximum=MAX_FACT_SUMMARY_MAX_CHARS,
        path_prefix=path_prefix,
    )
    if require_both:
        effective_min = DEFAULT_FACT_SUMMARY_MIN_CHARS if min_chars is None else min_chars
        effective_max = DEFAULT_FACT_SUMMARY_MAX_CHARS if max_chars is None else max_chars
    elif min_chars is not None and max_chars is not None:
        effective_min, effective_max = min_chars, max_chars
    else:
        return
    if effective_max >= effective_min:
        raise ValueError(
            _format_bounds_error(
                effective_max,
                effective_min,
                path_prefix=path_prefix,
                override_review=override_review,
            )
        )


def _validate_plugin_ids(config: dict[str, Any]) -> None:
    plugins = dict(config.get("plugins") or {})
    configured_ids = set(plugins.get("order") or []) | (set(plugins) - {"order"})
    unknown = configured_ids - BUILTIN_HYDRATION_PLUGIN_IDS
    if unknown:
        raise ValueError(
            f"Unknown memory plugin id(s): {', '.join(sorted(unknown))}. "
            "Remove unsupported entries from agent.memory.plugins and its order; "
            f"supported ids: {', '.join(sorted(BUILTIN_HYDRATION_PLUGIN_IDS))}."
        )


def validate_memory_plugin_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate memory plugin references and per-dict fact-summary bounds."""
    _validate_plugin_ids(config)
    validate_fact_summary_bounds(config, require_both=False)
    return config


def validate_merged_memory_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate a fully merged memory config, enforcing max_chars < min_chars."""
    validate_memory_plugin_config(config)
    validate_fact_summary_bounds(config, require_both=True)
    return config


def validate_agent_type_memory_config(
    base_memory: dict[str, Any],
    agent_type: str,
    override_memory: dict[str, Any],
) -> dict[str, Any]:
    """Merge one agent type's memory override onto ``base_memory`` and validate it with its full path."""
    path_prefix = f"agent_types.{agent_type}.agent.memory.{MEMORY_REVIEW_SECTION}"
    raw_override_review = override_memory.get(MEMORY_REVIEW_SECTION)
    if raw_override_review is not None and not isinstance(raw_override_review, dict):
        raise ValueError(f"{path_prefix} must be a mapping.")
    merged = _merge_memory_mapping(override_memory, base_memory)
    _validate_plugin_ids(merged)
    validate_fact_summary_bounds(
        merged,
        require_both=True,
        path_prefix=path_prefix,
        override_review=raw_override_review if isinstance(raw_override_review, dict) else {},
    )
    return merged


MemoryConfig = Annotated[dict[str, Any], AfterValidator(validate_memory_plugin_config)]

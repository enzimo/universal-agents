"""Memory configuration validation shared by config loaders and runtime owners."""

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


def _validate_int_threshold(review: dict[str, Any], key: str, minimum: int) -> int | None:
    if key not in review:
        return None
    raw = review[key]
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"agent.memory.review.{key} must be an integer, got {raw!r}.")
    if raw < minimum:
        raise ValueError(f"agent.memory.review.{key} must be at least {minimum}, got {raw}.")
    return raw


def validate_fact_summary_bounds(config: dict[str, Any], *, require_both: bool = False) -> None:
    """Validate fact-summary length settings on a partial or merged memory config."""
    review = config.get(MEMORY_REVIEW_SECTION)
    if review is None:
        return
    if not isinstance(review, dict):
        raise ValueError("agent.memory.review must be a mapping.")
    min_chars = _validate_int_threshold(review, FACT_SUMMARY_MIN_CHARS_KEY, MIN_FACT_SUMMARY_MIN_CHARS)
    max_chars = _validate_int_threshold(review, FACT_SUMMARY_MAX_CHARS_KEY, MIN_FACT_SUMMARY_MAX_CHARS)
    if require_both:
        effective_min = DEFAULT_FACT_SUMMARY_MIN_CHARS if min_chars is None else min_chars
        effective_max = DEFAULT_FACT_SUMMARY_MAX_CHARS if max_chars is None else max_chars
    elif min_chars is not None and max_chars is not None:
        effective_min, effective_max = min_chars, max_chars
    else:
        return
    if effective_max >= effective_min:
        raise ValueError(
            f"agent.memory.review.{FACT_SUMMARY_MAX_CHARS_KEY} ({effective_max}) must be less than "
            f"agent.memory.review.{FACT_SUMMARY_MIN_CHARS_KEY} ({effective_min})."
        )


def validate_memory_plugin_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate memory plugin references and per-dict fact-summary bounds."""
    plugins = dict(config.get("plugins") or {})
    configured_ids = set(plugins.get("order") or []) | (set(plugins) - {"order"})
    unknown = configured_ids - BUILTIN_HYDRATION_PLUGIN_IDS
    if unknown:
        raise ValueError(
            f"Unknown memory plugin id(s): {', '.join(sorted(unknown))}. "
            "Remove unsupported entries from agent.memory.plugins and its order; "
            f"supported ids: {', '.join(sorted(BUILTIN_HYDRATION_PLUGIN_IDS))}."
        )
    validate_fact_summary_bounds(config, require_both=False)
    return config


def validate_merged_memory_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate a fully merged memory config, enforcing max_chars < min_chars."""
    validate_memory_plugin_config(config)
    validate_fact_summary_bounds(config, require_both=True)
    return config


MemoryConfig = Annotated[dict[str, Any], AfterValidator(validate_memory_plugin_config)]

"""Web research (Exa, Brave, Crawl4AI screenshot) endpoint constants and reachability rules."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlparse

EXA_API_BASE_URL = "https://api.exa.ai"
EXA_SEARCH_PATH = "/search"
EXA_CONTENTS_PATH = "/contents"
EXA_SEARCH_URL = f"{EXA_API_BASE_URL}{EXA_SEARCH_PATH}"
EXA_CONTENTS_URL = f"{EXA_API_BASE_URL}{EXA_CONTENTS_PATH}"
BRAVE_SEARCH_BASE_URL = "https://api.search.brave.com/res/v1"
BRAVE_WEB_SEARCH_PATH = "/web/search"
BRAVE_LLM_CONTEXT_PATH = "/llm/context"
BRAVE_WEB_SEARCH_URL = f"{BRAVE_SEARCH_BASE_URL}{BRAVE_WEB_SEARCH_PATH}"
BRAVE_LLM_CONTEXT_URL = f"{BRAVE_SEARCH_BASE_URL}{BRAVE_LLM_CONTEXT_PATH}"
CRAWL4AI_CRAWL_PATH = "/crawl"
BRAVE_SAFESEARCH_VALUES = frozenset({"off", "moderate", "strict"})
BRAVE_CONTEXT_THRESHOLD_MODES = frozenset({"disabled", "strict", "balanced", "lenient"})
MIN_SCREENSHOT_VIEWPORT_PX = 1
MAX_SCREENSHOT_VIEWPORT_PX = 4000


def exa_search_input_error(query: Any, num_results: Any) -> str | None:
    """Return the input-validation error preventing ``exa_search`` from reaching the broker, or None."""

    if not str(query or "").strip():
        return "query must not be empty."
    if num_results is not None:
        try:
            in_range = 1 <= num_results <= 100
        except TypeError:
            return "num_results must be between 1 and 100."
        if not in_range:
            return "num_results must be between 1 and 100."
    return None


def normalize_exa_urls(urls: Any) -> list[str]:
    """Return non-empty trimmed URLs for ``exa_get_contents`` (empty stops before the broker)."""

    if not urls or isinstance(urls, (str, bytes, Mapping)):
        return []
    try:
        return [str(url).strip() for url in urls if str(url).strip()]
    except TypeError:
        return []


def brave_web_search_reaches_broker(query: Any, safesearch: Any = "moderate") -> bool:
    """Whether ``brave_web_search_artifact`` arguments pass input checks and reach the broker."""

    return bool(str(query or "").strip()) and safesearch in BRAVE_SAFESEARCH_VALUES


def brave_llm_context_reaches_broker(query: Any, context_threshold_mode: Any = "balanced") -> bool:
    """Whether ``brave_llm_context_artifact`` arguments pass input checks and reach the broker."""

    return bool(str(query or "").strip()) and context_threshold_mode in BRAVE_CONTEXT_THRESHOLD_MODES


def strict_screenshot_viewport_dimension(value: Any, *, field_name: str) -> int:
    """Validate an integer Crawl4AI screenshot viewport dimension in pixels."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer number of pixels")
    if not MIN_SCREENSHOT_VIEWPORT_PX <= value <= MAX_SCREENSHOT_VIEWPORT_PX:
        raise ValueError(
            f"{field_name} must be between {MIN_SCREENSHOT_VIEWPORT_PX} and "
            f"{MAX_SCREENSHOT_VIEWPORT_PX} pixels"
        )
    return value


def parse_screenshot_wait_seconds(wait_seconds: Any) -> float:
    """Validate ``capture_web_screenshot(wait_seconds=...)`` and return the finite delay in seconds."""

    if isinstance(wait_seconds, bool):
        raise ValueError("wait_seconds must be a finite number between 0 and 60")
    try:
        parsed = float(wait_seconds)
    except (TypeError, ValueError) as exc:
        raise ValueError("wait_seconds must be a finite number between 0 and 60") from exc
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 60.0:
        raise ValueError("wait_seconds must be a finite number between 0 and 60")
    return parsed


def screenshot_reaches_broker(
    *,
    url: Any,
    width_px: Any = 1280,
    height_px: Any = 720,
    wait_seconds: Any = 2.0,
    wait_for_images: Any = False,
) -> bool:
    """Whether ``capture_web_screenshot`` arguments pass input checks and reach the broker."""

    try:
        parsed_url = urlparse(str(url or "").strip())
        if (
            parsed_url.scheme not in {"http", "https"}
            or not parsed_url.netloc
            or parsed_url.username is not None
            or parsed_url.password is not None
        ):
            return False
    except ValueError:
        return False
    try:
        strict_screenshot_viewport_dimension(width_px, field_name="width_px")
        strict_screenshot_viewport_dimension(height_px, field_name="height_px")
        parse_screenshot_wait_seconds(wait_seconds)
    except ValueError:
        return False
    return isinstance(wait_for_images, bool)


__all__ = [
    "BRAVE_CONTEXT_THRESHOLD_MODES",
    "BRAVE_LLM_CONTEXT_PATH",
    "BRAVE_LLM_CONTEXT_URL",
    "BRAVE_SAFESEARCH_VALUES",
    "BRAVE_SEARCH_BASE_URL",
    "BRAVE_WEB_SEARCH_PATH",
    "BRAVE_WEB_SEARCH_URL",
    "CRAWL4AI_CRAWL_PATH",
    "EXA_API_BASE_URL",
    "EXA_CONTENTS_PATH",
    "EXA_CONTENTS_URL",
    "EXA_SEARCH_PATH",
    "EXA_SEARCH_URL",
    "MAX_SCREENSHOT_VIEWPORT_PX",
    "MIN_SCREENSHOT_VIEWPORT_PX",
    "brave_llm_context_reaches_broker",
    "brave_web_search_reaches_broker",
    "exa_search_input_error",
    "normalize_exa_urls",
    "parse_screenshot_wait_seconds",
    "screenshot_reaches_broker",
    "strict_screenshot_viewport_dimension",
]

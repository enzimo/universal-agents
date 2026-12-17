"""Memory fact-summary configuration keys and character-count defaults."""

from __future__ import annotations

from typing import Final

FACT_SUMMARY_MIN_CHARS_KEY: Final[str] = "fact_summary_min_chars"
FACT_SUMMARY_MAX_CHARS_KEY: Final[str] = "fact_summary_max_chars"
DEFAULT_FACT_SUMMARY_MIN_CHARS: Final[int] = 400
DEFAULT_FACT_SUMMARY_MAX_CHARS: Final[int] = 240

__all__ = [
    "DEFAULT_FACT_SUMMARY_MAX_CHARS",
    "DEFAULT_FACT_SUMMARY_MIN_CHARS",
    "FACT_SUMMARY_MAX_CHARS_KEY",
    "FACT_SUMMARY_MIN_CHARS_KEY",
]

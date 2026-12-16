"""Pure environment, secret-source, and fact-summary constants shared across layers."""

from __future__ import annotations

from typing import Final

# Removed task-context signing-key env vars (refused at startup; base names).
REMOVED_SIGNING_KEY_ENV_VARS: Final[tuple[str, ...]] = (
    "ACCESS_GATEWAY_SIGNING_KEY",
    "ACCESS_SCHEDULER_SIGNING_KEY",
    "ACCESS_CONTEXT_VERIFY_KEYS",
)

# Removed shared NATS auth env vars (NATS operator mode uses short-lived user JWTs).
REMOVED_NATS_AUTH_ENV_VARS: Final[tuple[str, ...]] = (
    "NATS_USER",
    "NATS_PASSWORD",
    "NATS_CREDENTIALS_FILE",
)

# Default instance secrets source mode.
SECRETS_SOURCE_ENV_FILE: Final[str] = "env_file"

# Fact-summary character-count config keys and defaults.
FACT_SUMMARY_MIN_CHARS_KEY: Final[str] = "fact_summary_min_chars"
FACT_SUMMARY_MAX_CHARS_KEY: Final[str] = "fact_summary_max_chars"
DEFAULT_FACT_SUMMARY_MIN_CHARS: Final[int] = 400
DEFAULT_FACT_SUMMARY_MAX_CHARS: Final[int] = 240

__all__ = [
    "DEFAULT_FACT_SUMMARY_MAX_CHARS",
    "DEFAULT_FACT_SUMMARY_MIN_CHARS",
    "FACT_SUMMARY_MAX_CHARS_KEY",
    "FACT_SUMMARY_MIN_CHARS_KEY",
    "REMOVED_NATS_AUTH_ENV_VARS",
    "REMOVED_SIGNING_KEY_ENV_VARS",
    "SECRETS_SOURCE_ENV_FILE",
]

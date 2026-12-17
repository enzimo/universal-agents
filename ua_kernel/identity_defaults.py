"""Shared authority-context issuer names and default lifetime."""

from __future__ import annotations

from datetime import timedelta

ISSUER_GATEWAY = "gateway"
ISSUER_SCHEDULER = "scheduler"
DEFAULT_CONTEXT_LIFETIME = timedelta(days=7)

__all__ = [
    "DEFAULT_CONTEXT_LIFETIME",
    "ISSUER_GATEWAY",
    "ISSUER_SCHEDULER",
]

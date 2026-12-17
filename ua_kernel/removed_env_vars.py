"""Removed startup environment variable names refused fail-closed in 0.10.

These tuples live in ``ua_kernel`` so launchers, upgrade cleaners, settings
validators, and env-secret loaders share one canonical list without importing
higher runtime layers.
"""

from __future__ import annotations

from typing import Final

# Task-context signing keys that used to live in team.env or Docker secrets.
# From 0.10, only host certificates issued by the installation authority sign
# protocol 1 authority tokens (gateway for people's requests, team services as
# scheduler for scheduled runs and permits), and verifiers read host
# certificates and revocations from UA1_CERTS.
REMOVED_SIGNING_KEY_ENV_VARS: Final[tuple[str, ...]] = (
    "ACCESS_GATEWAY_SIGNING_KEY",
    "ACCESS_SCHEDULER_SIGNING_KEY",
    "ACCESS_CONTEXT_VERIFY_KEYS",
)

# Shared NATS user/password login and static .creds files were deleted in 0.10
# (owner decisions 88 and 89): every installation runs in NATS operator mode
# with one short-lived user JWT per process.
REMOVED_NATS_AUTH_ENV_VARS: Final[tuple[str, ...]] = (
    "NATS_USER",
    "NATS_PASSWORD",
    "NATS_CREDENTIALS_FILE",
)

__all__ = [
    "REMOVED_NATS_AUTH_ENV_VARS",
    "REMOVED_SIGNING_KEY_ENV_VARS",
]

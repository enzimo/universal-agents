"""Trusted-code ``action_digest`` and ``custody_token`` binding for one-time access approvals (C02, A4).

One-time approvals bound to an exact tool action carry:
- ``action_digest``: unpadded base64url SHA-256 of canonical ``(tool_id, operation, level, arguments)``
  matching ``common.schema.json#/$defs/action_digest`` (``^[A-Za-z0-9_-]{1,128}$``).
- ``custody_token``: the task custody revision that asked for the one-time approval, so a
  reassigned or handed-back task on a newer custody token cannot spend an earlier holder's
  one-time approval.

Verified strictly in trusted code (the pre-tool hook's ``before_consume`` gate) BEFORE
``AccessRepository.consume_all`` runs, so any substituted action or stale custody token is
refused without spending the one-time grant.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
from typing import Any, Mapping, Optional

from custom_messages.contracts.access_v2 import GrantLifetime, GrantV1

ACTION_DIGEST_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_SENSITIVE_KEY_PARTS = ("secret", "token", "password", "passwd", "api_key", "apikey", "auth", "cookie", "credential", "private_key")
_SUMMARY_MAX_CHARS = 240
_VALUE_PREVIEW_CHARS = 48


def summarize_refused_action(
    *,
    tool_id: str,
    operation: str,
    level: str,
    arguments: Mapping[str, Any] | None = None,
) -> str:
    """Build a safe, bounded human-readable summary of a refused tool call for Inbox review cards (C02, C27)."""

    op_label = str(operation or tool_id or "action").strip()
    lvl_label = str(level or "").strip().lower()
    parts: list[str] = []
    if isinstance(arguments, Mapping):
        for key in sorted(arguments.keys(), key=str):
            k_str = str(key).strip()
            if not k_str:
                continue
            val = arguments[key]
            lower_k = k_str.lower()
            if any(part in lower_k for part in _SENSITIVE_KEY_PARTS):
                parts.append(f"{k_str}=<redacted>")
                continue
            if isinstance(val, str):
                cleaned = " ".join(val.split())
                if len(cleaned) > _VALUE_PREVIEW_CHARS:
                    parts.append(f"{k_str}=<{len(val)} chars>")
                else:
                    parts.append(f"{k_str}={cleaned!r}")
            elif isinstance(val, (int, float, bool)) or val is None:
                parts.append(f"{k_str}={val!r}")
            elif isinstance(val, (list, tuple, set)):
                parts.append(f"{k_str}=<{len(val)} items>")
            elif isinstance(val, Mapping):
                parts.append(f"{k_str}=<{len(val)} keys>")
            else:
                parts.append(f"{k_str}=<{type(val).__name__}>")
    header = f"{op_label} ({lvl_label})" if lvl_label else op_label
    if not parts:
        return header[:_SUMMARY_MAX_CHARS]
    summary = f"{header}: " + ", ".join(parts)
    if len(summary) > _SUMMARY_MAX_CHARS:
        return summary[: _SUMMARY_MAX_CHARS - 3].rstrip() + "..."
    return summary


def compute_action_digest(
    *,
    tool_id: str,
    operation: str,
    level: str,
    arguments: Mapping[str, Any] | None = None,
) -> str:
    """Compute a deterministic canonical base64url SHA-256 digest for one exact tool call."""

    payload = {
        "tool_id": str(tool_id or "").strip(),
        "operation": str(operation or "").strip(),
        "level": str(level or "").strip().lower(),
        "arguments": dict(arguments) if isinstance(arguments, Mapping) else {},
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return base64.urlsafe_b64encode(hashlib.sha256(canonical).digest()).decode("ascii").rstrip("=")


def validate_action_digest(raw: Any) -> Optional[str]:
    """Validate and normalize an optional ``action_digest`` string per wire schema bounds."""

    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError("action_digest must be a string.")
    cleaned = raw.strip()
    if not cleaned:
        return None
    if not ACTION_DIGEST_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid action_digest format: {cleaned!r}.")
    return cleaned


def verify_one_time_grant_binding(
    grant: GrantV1,
    *,
    expected_action_digest: Optional[str],
    live_custody_token: Optional[int],
) -> Optional[str]:
    """Return a plain-language refusal reason if a one-time grant's binding does not match, else ``None``."""

    if grant.lifetime is not GrantLifetime.ONE_TIME:
        return None
    if grant.action_digest:
        if not expected_action_digest or not hmac.compare_digest(grant.action_digest, expected_action_digest):
            return (
                "This one-time approval is bound to a different action (action_digest mismatch). "
                "Ask for access for this exact action instead."
            )
    if grant.custody_token is not None:
        if live_custody_token is None or int(live_custody_token) != int(grant.custody_token):
            return (
                "This one-time approval was bound to an earlier custody token and cannot be used "
                "after task custody moved. Ask for access again if this action is still needed."
            )
    return None


__all__ = [
    "ACTION_DIGEST_RE",
    "compute_action_digest",
    "summarize_refused_action",
    "validate_action_digest",
    "verify_one_time_grant_binding",
]

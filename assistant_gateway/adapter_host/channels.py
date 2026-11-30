"""Channel-name and session-key guards for the hosted adapter-host boundary.

Hosted chat adapters run outside the gateway process and are authenticated for
an operator-allowlisted set of external chat channels. Local and gateway-owned
channels (such as the operator console ``cli``, local-only delivery ``local``,
and the internal Website / Web Chat ``website`` and ``web_chat``) must never be
claimed, registered, or impersonated across the adapter-host protocol.
"""

from __future__ import annotations

import json
from collections.abc import Iterable


# Local and gateway-internal channel identifiers that hosted adapters may never
# configure, register, submit inbound/command traffic for, or receive deliveries on.
RESERVED_HOSTED_ADAPTER_CHANNELS: frozenset[str] = frozenset(
    {
        "cli",
        "local",
        "website",
        "web_chat",
    }
)


def is_reserved_hosted_adapter_channel(channel_name: str) -> bool:
    """Return whether a channel name matches a reserved local/internal channel."""

    return str(channel_name or "").strip().lower() in RESERVED_HOSTED_ADAPTER_CHANNELS


def validate_hosted_adapter_channel_name(channel_name: str) -> str:
    """Validate one hosted-adapter channel name and return it unchanged if valid.

    Reserved local channels are checked case-insensitively and whitespace-stripped
    first so variants such as ``'CLI'`` or ``' cli '`` always report the reserved
    channel refusal. Non-reserved names must be non-empty and free of surrounding
    whitespace so downstream exact matching never drifts.
    """

    if not isinstance(channel_name, str):
        raise ValueError("Hosted adapter channel name must be a string.")
    stripped = channel_name.strip()
    if not stripped:
        raise ValueError("Hosted adapter channel name must not be empty.")
    if stripped.lower() in RESERVED_HOSTED_ADAPTER_CHANNELS:
        raise ValueError(
            f"Channel {stripped!r} is reserved for local gateway use and cannot "
            "be used by hosted adapters."
        )
    if channel_name != stripped:
        raise ValueError(
            f"Hosted adapter channel name {channel_name!r} must not have "
            "surrounding whitespace."
        )
    return stripped


def validate_hosted_adapter_channel_names(
    channel_names: Iterable[str],
) -> frozenset[str]:
    """Validate a non-empty collection of hosted-adapter channel names."""

    validated = frozenset(
        validate_hosted_adapter_channel_name(name) for name in channel_names
    )
    if not validated:
        raise ValueError(
            "Hosted adapter channel allowlist must contain at least one channel."
        )
    return validated


def parse_registered_channel_names(channel_names_json: str) -> frozenset[str]:
    """Parse persisted ``registration.channel_names_json`` fail-closed."""

    try:
        decoded = json.loads(channel_names_json)
    except (TypeError, ValueError) as exc:
        raise ValueError("Registered adapter channel list is not valid JSON.") from exc
    if not isinstance(decoded, list) or not decoded:
        raise ValueError(
            "Registered adapter channel list must be a non-empty JSON list."
        )
    return validate_hosted_adapter_channel_names(decoded)


def has_reserved_channel_prefix(session_key: str) -> bool:
    """Return whether a session key names or prefixes a reserved local channel."""

    normalized = str(session_key or "").strip().lower()
    if not normalized:
        return False
    if normalized in RESERVED_HOSTED_ADAPTER_CHANNELS:
        return True
    prefix, separator, _rest = normalized.partition(":")
    return bool(separator and prefix in RESERVED_HOSTED_ADAPTER_CHANNELS)


__all__ = [
    "RESERVED_HOSTED_ADAPTER_CHANNELS",
    "has_reserved_channel_prefix",
    "is_reserved_hosted_adapter_channel",
    "parse_registered_channel_names",
    "validate_hosted_adapter_channel_name",
    "validate_hosted_adapter_channel_names",
]

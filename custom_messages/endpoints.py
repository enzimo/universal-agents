"""Model endpoint protocol kinds and address normalization shared across contracts.

This module sits in the cross-process message kernel with stdlib-only imports so
contracts and downstream runtimes share one definition of ``EndpointKind`` and
endpoint address validation without depending on ``model_providers``.
"""

from __future__ import annotations

from enum import StrEnum
from urllib.parse import urlsplit

_DEFAULT_PORTS = {"http": 80, "https": 443}
_MAX_ADDRESS_CHARS = 512


class EndpointKind(StrEnum):
    """What protocol an endpoint speaks, which decides how a key is tested and sent."""

    OPENAI_COMPATIBLE = "openai_compatible"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    XAI = "xai"


class InvalidEndpointAddress(ValueError):
    """An endpoint URL that cannot hold a model key: the message says why, in plain words."""


def checked_endpoint_url(url: object) -> str:
    """A model endpoint URL with its trailing slash removed, or ``InvalidEndpointAddress``.

    Refused: ASCII control characters, internal whitespace, backslashes,
    anything but ``http``/``https``, a missing host, a user name or password
    in the URL (it would end up in the configuration file), and any ``?`` or
    ``#`` suffix (the runtime appends API paths to the URL).
    """

    raw = str(url or "")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        raise InvalidEndpointAddress("The endpoint address must not contain control characters.")
    text = raw.strip()
    if not text:
        raise InvalidEndpointAddress("The endpoint address is empty.")
    if len(text) > _MAX_ADDRESS_CHARS:
        raise InvalidEndpointAddress(f"The endpoint address is longer than {_MAX_ADDRESS_CHARS} characters.")
    if any(ch.isspace() for ch in text):
        raise InvalidEndpointAddress("The endpoint address must not contain whitespace.")
    if "\\" in text:
        raise InvalidEndpointAddress("The endpoint address must not contain backslashes.")
    if "?" in text or "#" in text:
        raise InvalidEndpointAddress("The endpoint address must not contain ? or # parts.")
    try:
        parts = urlsplit(text)
        parts.port  # noqa: B018 - reading the port raises ValueError for a malformed one
    except ValueError as exc:
        raise InvalidEndpointAddress(f"The endpoint address is not a valid URL: {exc}.") from exc
    if parts.scheme.lower() not in _DEFAULT_PORTS:
        raise InvalidEndpointAddress("The endpoint address must start with https:// or http://.")
    if not parts.hostname:
        raise InvalidEndpointAddress("The endpoint address has no host name.")
    if parts.username is not None or parts.password is not None:
        raise InvalidEndpointAddress(
            "The endpoint address contains a user name or password. Enter the key in the key field instead."
        )
    if parts.query or parts.fragment:
        raise InvalidEndpointAddress("The endpoint address must not contain ? or # parts.")
    return text.rstrip("/")


def endpoint_address(url: object) -> str:
    """The address a key belongs to: lower-case scheme and host, and the port unless it is the default."""

    parts = urlsplit(checked_endpoint_url(url))
    scheme = parts.scheme.lower()
    host = str(parts.hostname or "").lower()
    if ":" in host:
        host = f"[{host}]"
    port = parts.port
    suffix = f":{port}" if port is not None and port != _DEFAULT_PORTS[scheme] else ""
    return f"{scheme}://{host}{suffix}"


def display_host(address: str) -> str:
    """The host (and port) people see for an address: ``bifrost.example.com``."""

    return str(address or "").split("://", 1)[-1]


__all__ = [
    "EndpointKind",
    "InvalidEndpointAddress",
    "checked_endpoint_url",
    "display_host",
    "endpoint_address",
]

"""Pure NATS endpoint parsing and non-loopback TLS policy validation."""

from __future__ import annotations

from typing import Any, Final
from urllib.parse import urlsplit

_LOOPBACK_NATS_HOSTS: Final[frozenset[str]] = frozenset({"localhost", "127.0.0.1", "::1"})


def nats_endpoint_host(endpoint: str) -> str:
    """Return the hostname of a NATS endpoint without credentials, or ``<invalid>`` when unparseable.

    An address whose port is not a number between 0 and 65535 is unparseable too. The host
    of such a string says nothing about where a client would connect: two addresses joined
    by a comma (``nats://localhost:4222,nats://hub.example.com:4222``) parse as one address
    with the host ``localhost`` and the port ``4222,nats:``, so reading only the host passed
    a plaintext address on another machine as loopback. ``nats-py`` refuses these strings.
    """

    candidate = str(endpoint or "").strip()
    if not candidate:
        return "<empty>"
    try:
        parsed = urlsplit(candidate if "://" in candidate else f"nats://{candidate}")
        _ = parsed.port  # raises ValueError for a port that is not a valid number
    except ValueError:
        return "<invalid>"
    return (parsed.hostname or "").strip() or "<invalid>"


def is_local_nats_endpoint(endpoint: str) -> bool:
    """Whether ``endpoint`` targets the loopback NATS host (127.0.0.1, localhost, or ::1)."""

    host = nats_endpoint_host(endpoint).lower()
    return host in _LOOPBACK_NATS_HOSTS


def validate_nats_endpoints_tls_policy(
    endpoints: Any,
    *,
    allow_loopback_plaintext: bool = True,
    setting_name: str | None = None,
) -> tuple[str, ...]:
    """Validate that every non-loopback NATS endpoint uses ``tls://`` and no list mixes plaintext with TLS.

    Returns a normalized tuple of endpoints. Never includes raw endpoint strings in error
    messages so embedded URL credentials (``user:password@``) can never leak into logs or
    refusal text. Loopback endpoints (``127.0.0.1``, ``localhost``, ``::1``) may use plaintext
    ``nats://`` when ``allow_loopback_plaintext`` is True, unless mixed in the same server list
    with ``tls://`` endpoints (``nats-py`` enforces TLS uniformly across every server in a
    client's pool).
    """

    normalized: list[str] = []
    has_tls = False
    has_plaintext = False
    where = f" in {setting_name}" if setting_name else ""
    for raw in endpoints:
        endpoint = str(raw or "").strip()
        if not endpoint:
            continue
        try:
            parsed = urlsplit(endpoint if "://" in endpoint else f"nats://{endpoint}")
        except ValueError:
            raise ValueError(
                f"Unreadable NATS address{where}: cannot parse URL. "
                "Provide a valid tls:// address for external NATS servers or a loopback nats:// address."
            ) from None
        scheme = (parsed.scheme or "nats").lower()
        host = nats_endpoint_host(endpoint)
        if host in {"<empty>", "<invalid>"}:
            raise ValueError(
                f"Unreadable NATS address{where}: missing or invalid hostname or port. "
                "Provide one tls:// address for an external NATS server, or one loopback nats:// address, "
                "per entry; several addresses go in NATS_SERVERS or transport.nats_servers."
            )
        local = host.lower() in _LOOPBACK_NATS_HOSTS
        if scheme == "tls":
            has_tls = True
            normalized.append(endpoint)
            continue
        if scheme == "nats" and local and allow_loopback_plaintext:
            has_plaintext = True
            normalized.append(endpoint)
            continue
        if scheme == "nats+tls":
            raise ValueError(
                f"Unsupported NATS scheme {scheme}://{host}{where}: "
                "nats-py does not accept nats+tls://; switch to tls:// "
                "(and set transport.tls.ca_cert_path or NATS_TLS_CA_CERT if using a private CA)."
            )
        if scheme == "nats":
            raise ValueError(
                f"Plaintext NATS endpoint ({scheme}:// host {host!r}){where} is refused for non-loopback connections: "
                "switch external NATS URLs to tls:// before starting "
                "(and set transport.tls.ca_cert_path or NATS_TLS_CA_CERT if using a private CA). "
                "Loopback endpoints (127.0.0.1, localhost, ::1) remain allowed on nats://."
            )
        raise ValueError(
            f"Unsupported NATS endpoint scheme ({scheme}:// host {host!r}){where}: "
            "use tls:// for external NATS servers (or nats:// for loopback 127.0.0.1, localhost, ::1)."
        )
    if has_tls and has_plaintext:
        raise ValueError(
            f"Mixed plaintext nats:// and tls:// NATS endpoints{where} are refused: "
            "nats-py applies TLS to every server in a connection pool. "
            "Use tls:// for every server in the list, or loopback nats:// only."
        )
    return tuple(normalized)


__all__ = [
    "is_local_nats_endpoint",
    "nats_endpoint_host",
    "validate_nats_endpoints_tls_policy",
]

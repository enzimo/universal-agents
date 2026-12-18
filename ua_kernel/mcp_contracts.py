"""Pure MCP connection contract constants and host-list normalization shared across layers."""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from typing import Final, Literal

MCP_CONNECTION_RECORD_SCHEMA_VERSION: Literal[2] = 2
OPERATOR_CONFIGURATION_APPROVER: Final[str] = "instance_config"


class MCPConnectionTransport(StrEnum):
    STREAMABLE_HTTP = "streamable_http"
    LEGACY_SSE = "legacy_sse"
    WEBSOCKET = "websocket"
    STDIO = "stdio"


class MCPConnectionLifecycle(StrEnum):
    PENDING = "pending"
    ACTIVE = "active"
    REJECTED = "rejected"
    DISABLED = "disabled"
    DRIFTED = "drifted"
    REMOVED = "removed"


class LoadFailure(StrEnum):
    """Why one MCP server's tools are not loaded."""

    REFUSED = "refused"  # the broker refused; waits for a change
    NOT_ANSWERING = "not_answering"  # tried again on the schedule
    GAVE_UP = "gave_up"  # administrators were told; waits for a change


def normalize_mcp_private_hosts(values: Iterable[str]) -> tuple[str, ...]:
    """Normalize exact operator-owned private host exceptions."""

    if isinstance(values, (str, bytes)):
        raise ValueError(
            "mcp.network_policy.allowed_private_hosts must be a list of exact hosts."
        )
    normalized: list[str] = []
    for value in values:
        host = str(value or "").strip().rstrip(".").casefold()
        if (
            not host
            or host == "*"
            or "://" in host
            or "/" in host
            or any(character.isspace() for character in host)
        ):
            raise ValueError(
                "mcp.network_policy.allowed_private_hosts entries must be exact "
                "hostnames or IP literals without a scheme, path, or wildcard."
            )
        if host not in normalized:
            normalized.append(host)
    return tuple(normalized)

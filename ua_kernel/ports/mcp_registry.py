"""Cross-layer port Protocol for MCP connection registry operations (P35b)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol


class McpConnectionStoreProtocol(Protocol):
    """Minimal MCP connection store contract used by access-control proposal approval."""

    def require(self, connection_id: str) -> Any:
        """Return the stored connection record or raise when missing."""

    def update_lifecycle(
        self,
        connection_id: str,
        *,
        lifecycle: Any,
        approval: Any,
    ) -> Any:
        """Persist a lifecycle transition and approval record for ``connection_id``."""

    def save(self, record: Any) -> Any:
        """Persist a restored connection record."""


class McpRegistryPort(Protocol):
    """Port implemented by ``mcp_control`` (DP7s) for lower-layer MCP registry operations."""

    def records_dir(self, instance_root: Path) -> Path:
        """Return the instance's MCP connection records directory."""

    def operation_levels_dir(self, instance_root: Path) -> Path:
        """Return the instance's MCP confirmed operation-levels directory."""

    def rebuild_connection_record_json(self, payload: Mapping[str, Any]) -> str:
        """Rebuild a canonical MCP connection record JSON string with recomputed digest."""

    def iter_active_connections(
        self,
        instance_root: Path,
    ) -> tuple[tuple[Any, Mapping[str, Any]], ...]:
        """Return ``(record, confirmed_operation_levels)`` pairs for active MCP connections."""

    def validate_descriptor_endpoint(self, descriptor: Any) -> None:
        """Validate an MCP connection descriptor endpoint or raise ``ValueError``."""

    def validate_connection_record(self, raw: Mapping[str, Any]) -> Any:
        """Validate and return a typed ``MCPConnectionRecordV1`` from a mapping."""


__all__ = ["McpConnectionStoreProtocol", "McpRegistryPort"]

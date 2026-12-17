"""Narrow consumer-tailored MCP registry port Protocols and structural record contracts (P35b, C21)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

from ua_kernel.mcp_contracts import MCPConnectionLifecycle, MCPConnectionTransport


class McpCredentialInjectionProtocol(Protocol):
    """Minimal credential-injection slot contract read by access proposals."""

    @property
    def field_name(self) -> str: ...

    @property
    def target_name(self) -> str: ...


class McpConnectionDescriptorProtocol(Protocol):
    """Structural contract for MCP connection descriptor fields read by ``access_control``."""

    @property
    def connection_name(self) -> str: ...

    @property
    def team_id(self) -> str: ...

    @property
    def capability_id(self) -> str: ...

    @property
    def transport(self) -> MCPConnectionTransport: ...

    @property
    def command(self) -> str | None: ...

    @property
    def args(self) -> Sequence[str]: ...

    @property
    def endpoint(self) -> str | None: ...

    @property
    def server_url_env(self) -> str | None: ...

    @property
    def credential_injections(self) -> Sequence[McpCredentialInjectionProtocol]: ...

    @property
    def requires_legacy_credentials(self) -> bool: ...


class McpApprovalRecordProtocol(Protocol):
    """Minimal approval record contract checked during proposal rollback recovery."""

    @property
    def access_request_id(self) -> str | None: ...


class McpConnectionRecordProtocol(Protocol):
    """Structural contract for MCP connection records inspected by ``access_control.proposals``."""

    @property
    def connection_id(self) -> str: ...

    @property
    def lifecycle(self) -> MCPConnectionLifecycle: ...

    @property
    def record_digest(self) -> str: ...

    @property
    def descriptor(self) -> McpConnectionDescriptorProtocol: ...

    @property
    def approval(self) -> McpApprovalRecordProtocol | None: ...

    def model_dump(
        self,
        *,
        mode: Literal["json", "python"] = ...,
        exclude: Any = ...,
    ) -> dict[str, Any]: ...


class McpConnectionStoreProtocol(Protocol):
    """Minimal MCP connection store contract used by access-control proposal approval."""

    def get(self, connection_id: str) -> McpConnectionRecordProtocol | None:
        """Return the stored connection record if present, otherwise ``None``."""

    def require(self, connection_id: str) -> McpConnectionRecordProtocol:
        """Return the stored connection record or raise when missing."""

    def update_lifecycle(
        self,
        connection_id: str,
        *,
        lifecycle: MCPConnectionLifecycle,
        approval: McpApprovalRecordProtocol,
    ) -> McpConnectionRecordProtocol:
        """Persist a lifecycle transition and approval record for ``connection_id``."""

    def save(self, record: McpConnectionRecordProtocol) -> McpConnectionRecordProtocol:
        """Persist a restored connection record."""


class McpRecordPathsPort(Protocol):
    """Port implemented by ``mcp_control`` (DP7s) for ``runtime_settings.approval_cutover``."""

    def records_dir(self, instance_root: Path) -> Path:
        """Return the instance's MCP connection records directory."""

    def rebuild_connection_record_json(self, payload: Mapping[str, Any]) -> str:
        """Rebuild a canonical MCP connection record JSON string with recomputed digest."""


class McpActiveConnectionsPort(Protocol):
    """Port implemented by ``mcp_control`` (DP7s) for ``access_catalog.catalog``."""

    def records_dir(self, instance_root: Path) -> Path:
        """Return the instance's MCP connection records directory."""

    def operation_levels_dir(self, instance_root: Path) -> Path:
        """Return the instance's MCP confirmed operation-levels directory."""

    def iter_active_connections(
        self,
        instance_root: Path,
    ) -> tuple[tuple[McpConnectionRecordProtocol, Mapping[str, Any]], ...]:
        """Return ``(record, confirmed_operation_levels)`` pairs for active MCP connections."""


class McpRecordValidationPort(Protocol):
    """Port implemented by ``mcp_control`` (DP7s) for ``access_control.proposals``."""

    def validate_descriptor_endpoint(self, descriptor: McpConnectionDescriptorProtocol) -> None:
        """Validate an MCP connection descriptor endpoint or raise ``ValueError``."""

    def validate_connection_record(self, raw: Mapping[str, Any]) -> McpConnectionRecordProtocol:
        """Validate and return a typed MCP connection record from a mapping."""


__all__ = [
    "McpActiveConnectionsPort",
    "McpApprovalRecordProtocol",
    "McpConnectionDescriptorProtocol",
    "McpConnectionRecordProtocol",
    "McpConnectionStoreProtocol",
    "McpCredentialInjectionProtocol",
    "McpRecordPathsPort",
    "McpRecordValidationPort",
]

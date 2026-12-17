"""Shared port errors and process-kind identifiers for cross-layer port wiring."""

from __future__ import annotations

from enum import Enum


class ProcessKind(str, Enum):
    """Distinct process entry points that wire cross-layer runtime ports at startup."""

    AGENT = "agent"
    GATEWAY = "gateway"
    ADAPTER_HOST = "adapter_host"
    BROKER = "broker"
    TEAM_SERVICES = "team_services"
    AUTHORITY = "authority"
    EXECUTION_CONTROLLER = "execution_controller"
    UPGRADE_CHILD = "upgrade_child"
    TEAM_TRANSFER = "team_transfer"
    MCP_SERVER = "mcp_server"
    LAUNCHER = "launcher"
    CLI = "cli"
    OPERATOR_SCRIPT = "operator_script"


class UnwiredPortError(RuntimeError):
    """Raised when a lower-layer port is called before its entry point wired it.

    Subclasses ``RuntimeError`` so existing Protocol 1 defer-and-retry paths that
    catch ``RuntimeError`` for unregistered hooks keep their redelivery semantics
    while startup completeness checks still fail closed immediately.
    """

    def __init__(self, port_name: str, detail: str | None = None) -> None:
        self.port_name = port_name
        message = (
            detail
            if detail is not None
            else (
                f"Runtime port {port_name!r} is not wired; call the process entry point's "
                "runtime_wiring.wire_*_ports() function at startup before invoking this path."
            )
        )
        super().__init__(message)

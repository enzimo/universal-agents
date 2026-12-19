"""Top-level DPc composition-root wiring package.

No library package may import ``runtime_wiring``; only process entry points
(``strands_main``, ``assistant_cli``, ``docker`` launchers, ``mcp.skills_mcp``)
and tests may call into this package to wire concrete implementations into
consumer-layer ports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from runtime_wiring.bootstrap import (
    all_port_slots,
    assert_ports_wired,
    clear_all_ports,
    missing_ports_for,
    wire_adapter_host_ports,
    wire_agent_ports,
    wire_all_runtime_ports,
    wire_authority_ports,
    wire_broker_ports,
    wire_cli_ports,
    wire_execution_controller_ports,
    wire_gateway_ports,
    wire_launcher_ports,
    wire_mcp_server_ports,
    wire_operator_script_ports,
    wire_ports,
    wire_team_services_ports,
    wire_team_transfer_ports,
    wire_upgrade_child_ports,
)

if TYPE_CHECKING:
    from ua_kernel.port_slot import PortSlot

    ALL_PORT_SLOTS: tuple[PortSlot[Any], ...]


def __getattr__(name: str) -> Any:
    if name == "ALL_PORT_SLOTS":
        return all_port_slots()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ALL_PORT_SLOTS",
    "all_port_slots",
    "assert_ports_wired",
    "clear_all_ports",
    "missing_ports_for",
    "wire_adapter_host_ports",
    "wire_agent_ports",
    "wire_all_runtime_ports",
    "wire_authority_ports",
    "wire_broker_ports",
    "wire_cli_ports",
    "wire_execution_controller_ports",
    "wire_gateway_ports",
    "wire_launcher_ports",
    "wire_mcp_server_ports",
    "wire_operator_script_ports",
    "wire_ports",
    "wire_team_services_ports",
    "wire_team_transfer_ports",
    "wire_upgrade_child_ports",
]

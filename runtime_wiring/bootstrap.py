"""Central DPc composition-root port wiring and startup completeness verification.

This module sits in ``DPc`` above all library packages (never importing ``docker``
and never imported by any library package). Every ``PortSlot`` instantiated in
production code is registered in ``ALL_PORT_SLOTS`` (verified by AST guard in
``tests/test_runtime_architecture_boundaries.py``). Every ``wire_<kind>_ports()``
function binds process-lifetime singleton adapters (so repeated startup or restart
calls are idempotent under strict ``PortSlot.bind()``, C10/C13) and ends with
``assert_ports_wired(kind)`` so a missing binding fails startup synchronously
before NATS subscriptions, HTTP servers, or worker pools start.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from runtime_wiring.agent_coordination import (
    AGENT_COORDINATION_PORT_SLOTS,
    wire_agent_coordination_ports,
)
from runtime_wiring.agent_services import (
    AGENT_SERVICES_PORT_SLOTS,
    wire_agent_services_ports,
)
from runtime_wiring.agent_tools import AGENT_TOOLS_PORT_SLOTS, wire_agent_tools_ports
from runtime_wiring.agent_tools_runtime import (
    AGENT_TOOLS_RUNTIME_PORT_SLOTS,
    wire_agent_tools_runtime_ports,
)
from runtime_wiring.lower_stack import LOWER_STACK_PORT_SLOTS, wire_lower_stack_ports
from runtime_wiring.protocol1_hooks import (
    PROTOCOL1_HOOK_PORT_SLOTS,
    wire_protocol1_hook_ports,
)
from runtime_wiring.task_runtime import (
    TASK_RUNTIME_PORT_SLOTS,
    wire_task_runtime_ports,
)
from runtime_wiring.team_services_ports import (
    TEAM_SERVICES_PORT_SLOTS,
    bind_team_services_ports,
)
from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.errors import ProcessKind, UnwiredPortError

# Exhaustive tuple of every module-level PortSlot instantiated in production code.
# Enforced against AST scan in tests/test_runtime_architecture_boundaries.py.
ALL_PORT_SLOTS: tuple[PortSlot[Any], ...] = (
    *LOWER_STACK_PORT_SLOTS,
    *AGENT_TOOLS_PORT_SLOTS,
    *PROTOCOL1_HOOK_PORT_SLOTS,
    *AGENT_SERVICES_PORT_SLOTS,
    *AGENT_TOOLS_RUNTIME_PORT_SLOTS,
    *AGENT_COORDINATION_PORT_SLOTS,
    *TASK_RUNTIME_PORT_SLOTS,
    *TEAM_SERVICES_PORT_SLOTS,
)


def missing_ports_for(kind: ProcessKind) -> tuple[str, ...]:
    """Return sorted names of slots required for ``kind`` that are not yet bound."""
    return tuple(
        sorted(
            slot.name
            for slot in ALL_PORT_SLOTS
            if kind in slot.required_for and not slot.is_bound()
        )
    )


def assert_ports_wired(kind: ProcessKind) -> None:
    """Fail closed at startup if any port required for ``kind`` is still unbound."""
    missing = missing_ports_for(kind)
    if missing:
        joined = ", ".join(missing)
        raise UnwiredPortError(
            missing[0],
            f"Process kind {kind.value!r} is missing required runtime port binding(s): {joined}",
        )


def clear_all_ports() -> None:
    """Clear every registered ``PortSlot`` (used by fail-closed test fixtures)."""
    for slot in ALL_PORT_SLOTS:
        slot.clear()


def _wire_common_ports() -> None:
    """Bind cross-cutting lower-stack, agent-tool, Protocol 1 hook, agent-service, and team-services ports."""
    wire_lower_stack_ports()
    wire_agent_tools_ports()
    wire_protocol1_hook_ports()
    wire_agent_services_ports()
    wire_agent_tools_runtime_ports()
    wire_agent_coordination_ports()
    wire_task_runtime_ports()
    bind_team_services_ports()


def wire_agent_ports() -> None:
    """Wire all runtime ports and relocated hooks for ``strands_main`` agent processes."""
    _wire_common_ports()
    assert_ports_wired(ProcessKind.AGENT)


def wire_gateway_ports() -> None:
    """Wire all runtime ports for the ``assistant_gateway`` process."""
    _wire_common_ports()
    assert_ports_wired(ProcessKind.GATEWAY)


def wire_adapter_host_ports() -> None:
    """Wire all runtime ports for ``assistant_cli run-adapter-host``."""
    _wire_common_ports()
    assert_ports_wired(ProcessKind.ADAPTER_HOST)


def wire_broker_ports() -> None:
    """Wire all runtime ports for ``secure_tool_broker.service``."""
    _wire_common_ports()
    assert_ports_wired(ProcessKind.BROKER)


def wire_team_services_ports() -> None:
    """Wire all runtime ports for ``team_services.process``."""
    _wire_common_ports()
    assert_ports_wired(ProcessKind.TEAM_SERVICES)


def wire_authority_ports() -> None:
    """Wire all runtime ports for ``installation_authority.process``."""
    _wire_common_ports()
    assert_ports_wired(ProcessKind.AUTHORITY)


def wire_execution_controller_ports() -> None:
    """Wire all runtime ports for ``runtime_hosting.controller_service``."""
    _wire_common_ports()
    assert_ports_wired(ProcessKind.EXECUTION_CONTROLLER)


def wire_upgrade_child_ports() -> None:
    """Wire all runtime ports for ``assistant_cli upgrade <step>`` children."""
    _wire_common_ports()
    assert_ports_wired(ProcessKind.UPGRADE_CHILD)


def wire_team_transfer_ports() -> None:
    """Wire all runtime ports for ``assistant_cli team ...`` subcommands (C15)."""
    _wire_common_ports()
    assert_ports_wired(ProcessKind.TEAM_TRANSFER)


def wire_mcp_server_ports() -> None:
    """Wire all runtime ports for standalone MCP server processes such as ``mcp.skills_mcp`` (C14)."""
    _wire_common_ports()
    assert_ports_wired(ProcessKind.MCP_SERVER)


def wire_launcher_ports() -> None:
    """Wire all runtime ports for ``docker`` launchers (``launch_headless``, ``run_bundle``)."""
    _wire_common_ports()
    assert_ports_wired(ProcessKind.LAUNCHER)


def wire_cli_ports() -> None:
    """Wire all runtime ports for general ``assistant_cli`` commands."""
    _wire_common_ports()
    assert_ports_wired(ProcessKind.CLI)


def wire_operator_script_ports() -> None:
    """Wire all runtime ports for ``scripts/*.py`` operator entry points (C16)."""
    _wire_common_ports()
    assert_ports_wired(ProcessKind.OPERATOR_SCRIPT)


_WIRERS_BY_KIND: dict[ProcessKind, Callable[[], None]] = {
    ProcessKind.AGENT: wire_agent_ports,
    ProcessKind.GATEWAY: wire_gateway_ports,
    ProcessKind.ADAPTER_HOST: wire_adapter_host_ports,
    ProcessKind.BROKER: wire_broker_ports,
    ProcessKind.TEAM_SERVICES: wire_team_services_ports,
    ProcessKind.AUTHORITY: wire_authority_ports,
    ProcessKind.EXECUTION_CONTROLLER: wire_execution_controller_ports,
    ProcessKind.UPGRADE_CHILD: wire_upgrade_child_ports,
    ProcessKind.TEAM_TRANSFER: wire_team_transfer_ports,
    ProcessKind.MCP_SERVER: wire_mcp_server_ports,
    ProcessKind.LAUNCHER: wire_launcher_ports,
    ProcessKind.CLI: wire_cli_ports,
    ProcessKind.OPERATOR_SCRIPT: wire_operator_script_ports,
}


def wire_ports(kind: ProcessKind) -> None:
    """Wire and verify every runtime port required for ``kind``."""
    _WIRERS_BY_KIND[kind]()


def wire_all_runtime_ports() -> None:
    """Wire every registered port across all process kinds (used by pytest session setup)."""
    for kind in ProcessKind:
        wire_ports(kind)

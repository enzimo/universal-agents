"""Central DPc composition-root port wiring and startup completeness verification.

This module sits in ``DPc`` above all library packages (never importing ``docker``
and never imported by any library package). Every ``PortSlot`` instantiated in
production code is registered across the wiring groups returned by
``all_port_slots()`` / ``ALL_PORT_SLOTS`` (verified by AST guard in
``tests/test_runtime_architecture_boundaries.py``).

Wiring groups are imported lazily per ``ProcessKind`` and only the slots whose
``required_for`` includes that ``ProcessKind`` are bound (Fix Round 1, F1). In
particular, ``wire_broker_ports()`` imports only ``runtime_wiring.lower_stack``,
keeping ``custom_agents``, ``custom_tools``, ``assistant_gateway``, ``team_services``,
``installation_authority``, and ``strands`` completely out of the broker process,
while ``wire_authority_ports()`` loads only ``lower_stack`` and ``authority_ports``
(keeping heavy upper-layer packages out at startup and loading ``custom_agents.agent_catalog``
lazily only on catalog reads, with ``DEFAULT_TOOLS_CATALOG_PORT`` pre-bound). Unbound slots
fail closed on any unexpected call. Every ``wire_<kind>_ports()`` function ends with
``assert_ports_wired(kind)`` so a missing binding fails startup synchronously before
NATS subscriptions, HTTP servers, or worker pools start.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.errors import ProcessKind, UnwiredPortError

# Wiring-group loader and binder dispatchers (lazy imports keep narrow process kinds
# such as BROKER and AUTHORITY isolated from upper-layer packages).


def _load_lower_stack() -> tuple[tuple[PortSlot[Any], ...], Callable[[ProcessKind | None], None]]:
    from runtime_wiring.lower_stack import LOWER_STACK_PORT_SLOTS, wire_lower_stack_ports

    return LOWER_STACK_PORT_SLOTS, wire_lower_stack_ports


def _load_access_control() -> tuple[tuple[PortSlot[Any], ...], Callable[[ProcessKind | None], None]]:
    from runtime_wiring.access_control_ports import (
        ACCESS_CONTROL_PORT_SLOTS,
        wire_access_control_ports,
    )

    return ACCESS_CONTROL_PORT_SLOTS, wire_access_control_ports


def _load_authority() -> tuple[tuple[PortSlot[Any], ...], Callable[[ProcessKind | None], None]]:
    from runtime_wiring.authority_ports import (
        AUTHORITY_PORT_SLOTS,
        wire_authority_group_ports,
    )

    return AUTHORITY_PORT_SLOTS, wire_authority_group_ports


def _load_agent_tools() -> tuple[tuple[PortSlot[Any], ...], Callable[[ProcessKind | None], None]]:
    from runtime_wiring.agent_tools import AGENT_TOOLS_PORT_SLOTS, wire_agent_tools_ports

    return AGENT_TOOLS_PORT_SLOTS, wire_agent_tools_ports


def _load_protocol1_hooks() -> tuple[tuple[PortSlot[Any], ...], Callable[[ProcessKind | None], None]]:
    from runtime_wiring.protocol1_hooks import (
        PROTOCOL1_HOOK_PORT_SLOTS,
        wire_protocol1_hook_ports,
    )

    return PROTOCOL1_HOOK_PORT_SLOTS, wire_protocol1_hook_ports


def _load_agent_services() -> tuple[tuple[PortSlot[Any], ...], Callable[[ProcessKind | None], None]]:
    from runtime_wiring.agent_services import (
        AGENT_SERVICES_PORT_SLOTS,
        wire_agent_services_ports,
    )

    return AGENT_SERVICES_PORT_SLOTS, wire_agent_services_ports


def _load_agent_tools_runtime() -> tuple[tuple[PortSlot[Any], ...], Callable[[ProcessKind | None], None]]:
    from runtime_wiring.agent_tools_runtime import (
        AGENT_TOOLS_RUNTIME_PORT_SLOTS,
        wire_agent_tools_runtime_ports,
    )

    return AGENT_TOOLS_RUNTIME_PORT_SLOTS, wire_agent_tools_runtime_ports


def _load_agent_coordination() -> tuple[tuple[PortSlot[Any], ...], Callable[[ProcessKind | None], None]]:
    from runtime_wiring.agent_coordination import (
        AGENT_COORDINATION_PORT_SLOTS,
        wire_agent_coordination_ports,
    )

    return AGENT_COORDINATION_PORT_SLOTS, wire_agent_coordination_ports


def _load_task_runtime() -> tuple[tuple[PortSlot[Any], ...], Callable[[ProcessKind | None], None]]:
    from runtime_wiring.task_runtime import TASK_RUNTIME_PORT_SLOTS, wire_task_runtime_ports

    return TASK_RUNTIME_PORT_SLOTS, wire_task_runtime_ports


def _load_team_services() -> tuple[tuple[PortSlot[Any], ...], Callable[[ProcessKind | None], None]]:
    from runtime_wiring.team_services_ports import (
        TEAM_SERVICES_PORT_SLOTS,
        bind_team_services_ports,
    )

    return TEAM_SERVICES_PORT_SLOTS, bind_team_services_ports


_GroupLoader = Callable[[], tuple[tuple[PortSlot[Any], ...], Callable[[ProcessKind | None], None]]]

_ALL_GROUP_LOADERS: tuple[_GroupLoader, ...] = (
    _load_lower_stack,
    _load_access_control,
    _load_authority,
    _load_agent_tools,
    _load_protocol1_hooks,
    _load_agent_services,
    _load_agent_tools_runtime,
    _load_agent_coordination,
    _load_task_runtime,
    _load_team_services,
)

# Per-ProcessKind wiring groups: BROKER and AUTHORITY load only their minimal lower-stack
# groups so upper-layer runtime packages are never imported into those processes (F1).
_GROUP_LOADERS_BY_KIND: dict[ProcessKind, tuple[_GroupLoader, ...]] = {
    ProcessKind.AUTHORITY: (
        _load_lower_stack,
        _load_authority,
    ),
    ProcessKind.BROKER: (
        _load_lower_stack,
    ),
    ProcessKind.AGENT: _ALL_GROUP_LOADERS,
    ProcessKind.GATEWAY: _ALL_GROUP_LOADERS,
    ProcessKind.ADAPTER_HOST: (
        _load_lower_stack,
        _load_access_control,
        _load_authority,
        _load_agent_tools,
        _load_protocol1_hooks,
        _load_agent_services,
        _load_agent_tools_runtime,
        _load_agent_coordination,
        _load_task_runtime,
    ),
    ProcessKind.TEAM_SERVICES: _ALL_GROUP_LOADERS,
    ProcessKind.EXECUTION_CONTROLLER: (
        _load_lower_stack,
        _load_access_control,
        _load_authority,
        _load_agent_tools,
        _load_protocol1_hooks,
        _load_agent_services,
        _load_agent_tools_runtime,
        _load_agent_coordination,
        _load_task_runtime,
    ),
    ProcessKind.UPGRADE_CHILD: (
        _load_lower_stack,
        _load_access_control,
        _load_authority,
        _load_agent_tools,
        _load_protocol1_hooks,
        _load_agent_services,
        _load_agent_tools_runtime,
        _load_agent_coordination,
        _load_task_runtime,
    ),
    ProcessKind.TEAM_TRANSFER: _ALL_GROUP_LOADERS,
    ProcessKind.MCP_SERVER: _ALL_GROUP_LOADERS,
    ProcessKind.LAUNCHER: _ALL_GROUP_LOADERS,
    ProcessKind.CLI: _ALL_GROUP_LOADERS,
    ProcessKind.OPERATOR_SCRIPT: _ALL_GROUP_LOADERS,
}


def all_port_slots() -> tuple[PortSlot[Any], ...]:
    """Return the exhaustive tuple of every registered production ``PortSlot``."""
    slots: list[PortSlot[Any]] = []
    for loader in _ALL_GROUP_LOADERS:
        group_slots, _ = loader()
        slots.extend(group_slots)
    return tuple(slots)


def __getattr__(name: str) -> Any:
    # Lazily expose ALL_PORT_SLOTS so tests and AST guards can import it without forcing
    # narrow process kinds (such as BROKER) to eagerly import upper-layer packages.
    if name == "ALL_PORT_SLOTS":
        return all_port_slots()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _slots_for_kind(kind: ProcessKind) -> tuple[PortSlot[Any], ...]:
    override = globals().get("ALL_PORT_SLOTS")
    if override is not None:
        return tuple(override)
    slots: list[PortSlot[Any]] = []
    for loader in _GROUP_LOADERS_BY_KIND[kind]:
        group_slots, _ = loader()
        slots.extend(group_slots)
    return tuple(slots)


def missing_ports_for(kind: ProcessKind) -> tuple[str, ...]:
    """Return sorted names of slots required for ``kind`` that are not yet bound."""
    return tuple(
        sorted(
            slot.name
            for slot in _slots_for_kind(kind)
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
    override = globals().get("ALL_PORT_SLOTS")
    slots = tuple(override) if override is not None else all_port_slots()
    for slot in slots:
        slot.clear()


def _wire_for_kind(kind: ProcessKind) -> None:
    """Load only ``kind``'s wiring groups, bind only ``kind``'s required slots, and assert completeness."""
    for loader in _GROUP_LOADERS_BY_KIND[kind]:
        _, binder = loader()
        binder(kind)
    assert_ports_wired(kind)


def wire_agent_ports() -> None:
    """Wire all runtime ports and relocated hooks for ``strands_main`` agent processes."""
    _wire_for_kind(ProcessKind.AGENT)


def wire_gateway_ports() -> None:
    """Wire all runtime ports for the ``assistant_gateway`` process."""
    _wire_for_kind(ProcessKind.GATEWAY)


def wire_adapter_host_ports() -> None:
    """Wire all runtime ports for ``assistant_cli run-adapter-host``."""
    _wire_for_kind(ProcessKind.ADAPTER_HOST)


def wire_broker_ports() -> None:
    """Wire only the broker-required runtime ports for ``secure_tool_broker.service``."""
    _wire_for_kind(ProcessKind.BROKER)


def wire_team_services_ports() -> None:
    """Wire all runtime ports for ``team_services.process``."""
    _wire_for_kind(ProcessKind.TEAM_SERVICES)


def wire_authority_ports() -> None:
    """Wire only the authority-required runtime ports for ``installation_authority.process``."""
    _wire_for_kind(ProcessKind.AUTHORITY)


def wire_execution_controller_ports() -> None:
    """Wire all runtime ports for ``runtime_hosting.controller_service``."""
    _wire_for_kind(ProcessKind.EXECUTION_CONTROLLER)


def wire_upgrade_child_ports() -> None:
    """Wire all runtime ports for ``assistant_cli upgrade <step>`` children."""
    _wire_for_kind(ProcessKind.UPGRADE_CHILD)


def wire_team_transfer_ports() -> None:
    """Wire all runtime ports for ``assistant_cli team ...`` subcommands (C15)."""
    _wire_for_kind(ProcessKind.TEAM_TRANSFER)


def wire_mcp_server_ports() -> None:
    """Wire all runtime ports for standalone MCP server processes such as ``mcp.skills_mcp`` (C14)."""
    _wire_for_kind(ProcessKind.MCP_SERVER)


def wire_launcher_ports() -> None:
    """Wire all runtime ports for ``docker`` launchers (``launch_headless``, ``run_bundle``)."""
    _wire_for_kind(ProcessKind.LAUNCHER)


def wire_cli_ports() -> None:
    """Wire all runtime ports for general ``assistant_cli`` commands."""
    _wire_for_kind(ProcessKind.CLI)


def wire_operator_script_ports() -> None:
    """Wire all runtime ports for ``scripts/*.py`` operator entry points (C16)."""
    _wire_for_kind(ProcessKind.OPERATOR_SCRIPT)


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

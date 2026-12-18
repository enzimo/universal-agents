"""Consumer-layer fail-closed PortSlots owned by ``team_services`` (DP9c)."""

from __future__ import annotations

from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.errors import ProcessKind
from ua_kernel.ports.team_services import TaskActivityReaderFactoryPort

TASK_ACTIVITY_READER_FACTORY_PORT: PortSlot[TaskActivityReaderFactoryPort] = PortSlot(
    "team_services.task_activity_reader_factory",
    required_for=frozenset(
        {
            ProcessKind.AGENT,
            ProcessKind.CLI,
            ProcessKind.GATEWAY,
            ProcessKind.LAUNCHER,
            ProcessKind.MCP_SERVER,
            ProcessKind.OPERATOR_SCRIPT,
            ProcessKind.TEAM_SERVICES,
            ProcessKind.TEAM_TRANSFER,
        }
    ),
)

__all__ = ["TASK_ACTIVITY_READER_FACTORY_PORT"]

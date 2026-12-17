"""Consumer-layer fail-closed PortSlots owned by ``secure_tools`` (DP6)."""

from __future__ import annotations

from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.errors import ProcessKind
from ua_kernel.ports.installed_cli import InstalledCliRunnerPort

INSTALLED_CLI_RUNNER_PORT: PortSlot[InstalledCliRunnerPort] = PortSlot(
    "secure_tools.installed_cli_runner",
    required_for=frozenset(
        {
            ProcessKind.ADAPTER_HOST,
            ProcessKind.AGENT,
            ProcessKind.BROKER,
            ProcessKind.CLI,
            ProcessKind.EXECUTION_CONTROLLER,
            ProcessKind.GATEWAY,
            ProcessKind.LAUNCHER,
            ProcessKind.MCP_SERVER,
            ProcessKind.OPERATOR_SCRIPT,
            ProcessKind.TEAM_SERVICES,
            ProcessKind.TEAM_TRANSFER,
            ProcessKind.UPGRADE_CHILD,
        }
    ),
)

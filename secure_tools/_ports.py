"""Consumer-layer fail-closed PortSlots owned by ``secure_tools`` (DP6)."""

from __future__ import annotations

from typing import Any, Protocol

from secure_tools.providers import ToolContext, ToolResult, ValidatedAction
from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.errors import ProcessKind


class InstalledCliRunnerPort(Protocol):
    """Port implemented by ``secure_tool_broker.installed_clis`` (DP6)."""

    def run_installed_cli(
        self,
        tool: Any,
        policy: Any,
        action: ValidatedAction,
        context: ToolContext,
    ) -> ToolResult:
        """Run one checked installed-CLI command and return a ``ToolResult``."""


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

__all__ = [
    "INSTALLED_CLI_RUNNER_PORT",
    "InstalledCliRunnerPort",
]

"""Cross-layer port Protocol for executing approved installed CLIs."""

from __future__ import annotations

from typing import Any, Protocol


class InstalledCliRunnerPort(Protocol):
    """Port implemented by ``secure_tool_broker.installed_clis`` (DP6)."""

    def run_installed_cli(
        self,
        tool: Any,
        policy: Any,
        action: Any,
        context: Any,
    ) -> Any:
        """Run one checked installed-CLI command and return a ``ToolResult``."""


__all__ = ["InstalledCliRunnerPort"]

"""Cross-layer port Protocols for access-catalog and agent-catalog lookups (P17)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol


class AccessCatalogPort(Protocol):
    """Port implemented by ``access_catalog`` (DP5) for tool-name validation."""

    def builtin_tool_function_names(self) -> frozenset[str]:
        """Return built-in catalog function names and dispatcher names."""


class InstanceAgentCatalogPort(Protocol):
    """Port implemented by ``custom_agents.agent_catalog`` (DP9c) for agent-type listings."""

    def agent_types(
        self,
        instance_root: str,
        definition_paths: Sequence[str],
    ) -> Mapping[str, Any]:
        """Return the instance's configured agent types keyed by agent-type name."""


__all__ = ["AccessCatalogPort", "InstanceAgentCatalogPort"]

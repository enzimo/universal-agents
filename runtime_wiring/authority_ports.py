"""DPc lazy-delegating singleton adapters needed by ``ProcessKind.AUTHORITY`` (F1, C71).

Separated from ``runtime_wiring.lower_stack`` so ``ProcessKind.BROKER`` never imports
``installation_authority`` or ``custom_agents`` at startup, while ``ProcessKind.AUTHORITY``
binds both ``INSTANCE_AGENT_CATALOG_PORT`` and ``DEFAULT_TOOLS_CATALOG_PORT`` (which
``custom_agents.agent_catalog.load_agent_catalog`` requires when serving catalog reads).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from custom_agents._agent_service_ports import DefaultToolsCatalogPort
from custom_agents._ports import DEFAULT_TOOLS_CATALOG_PORT
from custom_messages.contracts.tool_catalog_view import ToolCatalogView
from installation_authority._ports import INSTANCE_AGENT_CATALOG_PORT
from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.catalog import InstanceAgentCatalogPort
from ua_kernel.ports.errors import ProcessKind


class _InstanceAgentCatalogAdapter:
    """Lazy-delegating DPc adapter for P17 ``InstanceAgentCatalogPort``."""

    def agent_types(
        self,
        instance_root: str,
        definition_paths: Sequence[str],
    ) -> Mapping[str, Any]:
        from custom_agents.agent_catalog import instance_agent_catalog

        catalog = instance_agent_catalog(instance_root, definition_paths)
        return catalog.agent_types


class _DefaultToolsCatalogAdapter:
    """Lazy-delegating DPc adapter for ``DefaultToolsCatalogPort`` (DP5 ``access_catalog.default_tools``)."""

    def builtin_tool_catalog(self) -> ToolCatalogView:
        from access_catalog.default_tools import builtin_tool_catalog

        return builtin_tool_catalog()

    def default_tool_ids(
        self, agent_type: str, default_tools: Iterable[str], catalog: ToolCatalogView
    ) -> set[str]:
        from access_catalog.default_tools import default_tool_ids

        return default_tool_ids(agent_type, default_tools, catalog)

    def default_tool_labels(self, default_tools: Iterable[str]) -> list[str]:
        from access_catalog.default_tools import default_tool_labels

        return default_tool_labels(default_tools)


_INSTANCE_AGENT_CATALOG_ADAPTER: InstanceAgentCatalogPort = _InstanceAgentCatalogAdapter()
_DEFAULT_TOOLS_CATALOG_ADAPTER: DefaultToolsCatalogPort = _DefaultToolsCatalogAdapter()

_AUTHORITY_BINDINGS: tuple[tuple[PortSlot[Any], Any], ...] = (
    (INSTANCE_AGENT_CATALOG_PORT, _INSTANCE_AGENT_CATALOG_ADAPTER),
    (DEFAULT_TOOLS_CATALOG_PORT, _DEFAULT_TOOLS_CATALOG_ADAPTER),
)

AUTHORITY_PORT_SLOTS: tuple[PortSlot[Any], ...] = tuple(
    slot for slot, _ in _AUTHORITY_BINDINGS
)


def wire_authority_group_ports(kind: ProcessKind | None = None) -> None:
    """Bind authority-used catalog slots required for ``kind`` (or all when ``kind`` is ``None``)."""
    for slot, adapter in _AUTHORITY_BINDINGS:
        if kind is None or kind in slot.required_for:
            slot.bind(adapter)


__all__ = [
    "AUTHORITY_PORT_SLOTS",
    "wire_authority_group_ports",
]

"""DPc lazy-delegating singleton adapter for ``installation_authority._ports`` (Fix Round 1, F1).

Separated from ``runtime_wiring.lower_stack`` so ``ProcessKind.BROKER`` never imports
``installation_authority`` at startup.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from installation_authority._ports import INSTANCE_AGENT_CATALOG_PORT
from ua_kernel.port_slot import PortSlot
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


_INSTANCE_AGENT_CATALOG_ADAPTER = _InstanceAgentCatalogAdapter()

_AUTHORITY_BINDINGS: tuple[tuple[PortSlot[Any], Any], ...] = (
    (INSTANCE_AGENT_CATALOG_PORT, _INSTANCE_AGENT_CATALOG_ADAPTER),
)

AUTHORITY_PORT_SLOTS: tuple[PortSlot[Any], ...] = tuple(
    slot for slot, _ in _AUTHORITY_BINDINGS
)


def wire_authority_group_ports(kind: ProcessKind | None = None) -> None:
    """Bind ``installation_authority._ports`` slots required for ``kind`` (or all when ``kind`` is ``None``)."""
    for slot, adapter in _AUTHORITY_BINDINGS:
        if kind is None or kind in slot.required_for:
            slot.bind(adapter)


__all__ = [
    "AUTHORITY_PORT_SLOTS",
    "wire_authority_group_ports",
]

"""Narrow in-process port for tool access to agent catalog metadata (C39).

Backed by ``custom_tools._ports.AGENT_CATALOG_LOOKUP_PORT`` wired in
``runtime_wiring/agent_tools.py`` so startup verification (``assert_ports_wired``)
and ``clear_all_ports`` cover it with no module-level mutable global.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from custom_tools._ports import AGENT_CATALOG_LOOKUP_PORT
from ua_kernel.ports.agent_catalog import AgentTypeCatalogSummary


def lookup_agent_type(
    additional_paths: Iterable[str | Path],
    *,
    agent_type: str,
    include_configured: bool = True,
) -> AgentTypeCatalogSummary | None:
    return AGENT_CATALOG_LOOKUP_PORT.require()(
        additional_paths,
        agent_type=agent_type,
        include_configured=include_configured,
    )


__all__ = ["lookup_agent_type"]

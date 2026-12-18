"""Narrow in-process port for tool access to agent catalog metadata.

The port keeps tool implementations independent of the catalog hydrator. A
runtime composition root installs the lookup after the catalog module finishes
loading, which prevents the former catalog/tool import cycle.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from ua_kernel.ports.agent_catalog import AgentCatalogLookup, AgentTypeCatalogSummary

_catalog_lookup: AgentCatalogLookup | None = None


def configure_agent_catalog_lookup(lookup: AgentCatalogLookup) -> None:
    """Install the catalog-side adapter during runtime composition."""
    global _catalog_lookup
    _catalog_lookup = lookup


def lookup_agent_type(
    additional_paths: Iterable[str | Path],
    *,
    agent_type: str,
    include_configured: bool = True,
) -> AgentTypeCatalogSummary | None:
    if _catalog_lookup is None:
        raise RuntimeError(
            "Agent catalog lookup is not configured; load the runtime agent catalog "
            "before invoking catalog-dependent tools."
        )
    return _catalog_lookup(
        additional_paths,
        agent_type=agent_type,
        include_configured=include_configured,
    )

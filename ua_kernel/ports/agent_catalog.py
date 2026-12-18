"""Pure agent-catalog summary dataclass and lookup Protocol shared across layers (P17)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class AgentTypeCatalogSummary:
    agent_type: str
    display_name: str
    role: str
    description: str
    source_paths: tuple[str, ...]
    default_tools: tuple[str, ...]
    runtime_config: dict[str, Any]


class AgentCatalogLookup(Protocol):
    def __call__(
        self,
        additional_paths: Iterable[str | Path],
        *,
        agent_type: str,
        include_configured: bool,
    ) -> AgentTypeCatalogSummary | None: ...


class AgentTypeSource(Protocol):
    """Callable source returning the team's current agent-type runtime configs (C39)."""

    def __call__(self) -> Mapping[str, dict[str, Any]]: ...


__all__ = [
    "AgentCatalogLookup",
    "AgentTypeCatalogSummary",
    "AgentTypeSource",
]

"""P29c/P29d ConfigProviders ports: narrow Protocols per implementer DP (DP1, DP9c/DP9s)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class ChannelSecretEntry:
    """One enabled interactive-app channel's required secret references."""

    display_name: str
    secret_reference_names: tuple[str, ...]


@dataclass(frozen=True)
class StartupAgentEntry:
    """One startup agent definition loaded from TEAM_AGENTS.yaml."""

    named_agent_type: str
    count: int
    enabled: bool


@dataclass(frozen=True)
class StartupAgentsSnapshot:
    """Startup agent overrides and merge mode loaded from TEAM_AGENTS.yaml."""

    mode: str
    agents: tuple[StartupAgentEntry, ...]


class InteractiveAppsCatalogPort(Protocol):
    """Interactive app channel secret metadata for instance secrets (P29c, impl: DP1)."""

    def enabled_channel_secret_entries(self, config: Any) -> tuple[ChannelSecretEntry, ...]: ...


class TeamCompositionPort(Protocol):
    """Team composition startup-agent reader (P29d, impl: custom_agents.team_composition)."""

    def load_startup_agents(self, composition_path: Path) -> StartupAgentsSnapshot: ...

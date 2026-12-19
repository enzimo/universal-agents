"""Cross-layer port Protocol for live team-endpoint refresh between turns (P34b)."""

from __future__ import annotations

from typing import Any, Protocol


class ModelRuntimeRefreshPort(Protocol):
    """Port implemented by ``custom_agents.endpoint_refresh`` (DP9s) for ``DP2t`` failover refresh."""

    def refresh_team_endpoint(self, agent: Any) -> bool:
        """Apply a changed saved endpoint to ``agent``; return ``True`` when it switched."""


__all__ = ["ModelRuntimeRefreshPort"]

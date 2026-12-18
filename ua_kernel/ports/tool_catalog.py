"""Cross-layer tool-catalog, diagnostics, SSH broker, and knowledge provider ports (P17b, P27d, P35d, DP7a)."""

from __future__ import annotations

from collections.abc import Awaitable, Mapping
from typing import Any, Protocol

# Explanatory note when an MCP server's tools load automatically before model calls.
MCP_LOADS_ON_ITS_OWN = (
    "MCP server tools load on their own before your next model call while you have access to the server; "
    "nothing to load. find_tools shows a server's load status when its tools are missing."
)


class ToolCatalogPort(Protocol):
    """Tool registry, skill-tool loading, diagnostics, comms, and SSH broker port owned by ``custom_tools`` (DP7a)."""

    def trusted_tools(self) -> Mapping[str, Any]: ...

    def all_provider_tools(self) -> tuple[Any, ...]: ...

    def load_skill_tool_groups(
        self,
        agent: Any,
        skill_name: str,
        metadata: Any,
    ) -> str: ...

    def skill_tools_fallback_note(
        self,
        agent: Any,
        tool_ids: list[str],
    ) -> str: ...

    def create_team_comms(self) -> Any: ...

    def build_runtime_pressure_snapshot(self, agent: Any, task_id: str) -> dict[str, Any]: ...

    def build_runtime_pressure_snapshot_async(
        self,
        agent: Any,
        task_id: str,
    ) -> Awaitable[dict[str, Any]]: ...

    def call_execution_ssh_broker_sync(
        self,
        action: str,
        payload: Mapping[str, Any],
        *,
        reason: str,
        timeout_seconds: float = 30.0,
    ) -> dict[str, Any]: ...

    def current_agent_type_map(self) -> Mapping[str, dict[str, Any]]: ...


class KnowledgeToolProviderPort(Protocol):
    """Knowledge-base tool actor/service adapter port owned by ``custom_tools.providers.knowledge`` (P35d, DP7a)."""

    def knowledge_actor(self, agent: Any) -> Any: ...

    def knowledge_service(self, agent: Any) -> Any: ...

    def knowledge_write_tool_name(self) -> str: ...


__all__ = [
    "KnowledgeToolProviderPort",
    "MCP_LOADS_ON_ITS_OWN",
    "ToolCatalogPort",
]

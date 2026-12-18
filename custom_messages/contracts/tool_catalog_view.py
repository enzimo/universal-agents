"""Read-only structural Protocol view over ``access_catalog.catalog.ToolCatalog`` (DT)."""

from __future__ import annotations

from collections.abc import Mapping, Set as AbstractSet
from typing import Protocol

from custom_messages.contracts.access_v2 import ToolDefinitionV1, ToolSetDefinitionV1


class FunctionBindingView(Protocol):
    """Read-only view of ``access_catalog.catalog.FunctionBinding``."""

    @property
    def tool_id(self) -> str: ...


class ToolCatalogView(Protocol):
    """Read-only structural view of ``access_catalog.catalog.ToolCatalog``."""

    @property
    def tools(self) -> Mapping[str, ToolDefinitionV1]: ...

    @property
    def tool_sets(self) -> Mapping[str, ToolSetDefinitionV1]: ...

    @property
    def functions(self) -> Mapping[str, FunctionBindingView]: ...

    @property
    def not_offered(self) -> AbstractSet[str]: ...

    @property
    def reached_through(self) -> Mapping[str, str]: ...

    @property
    def mcp_prefixes(self) -> Mapping[str, str]: ...

    def tools_in_set(self, tool_set_id: str) -> tuple[ToolDefinitionV1, ...]: ...


__all__ = [
    "FunctionBindingView",
    "ToolCatalogView",
]

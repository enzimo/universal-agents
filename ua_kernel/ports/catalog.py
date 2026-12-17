"""P17a AccessCatalogPort: narrow Protocol for built-in tool catalog metadata (impl: DP5)."""

from __future__ import annotations

from typing import Protocol


class AccessCatalogPort(Protocol):
    """Read-only built-in tool function catalog for config validation (P17a, impl: DP5)."""

    def builtin_tool_function_names(self) -> frozenset[str]: ...

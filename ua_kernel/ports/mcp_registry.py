"""P35b McpRegistryPort: narrow Protocol for MCP connection record storage (impl: DP7s)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol


class McpRegistryPort(Protocol):
    """MCP connection registry paths and schema-v2 record rebuilding (P35b, impl: DP7s)."""

    def records_dir(self, instance_root: Path) -> Path: ...

    def rebuild_connection_record_json(self, payload: Mapping[str, Any]) -> str: ...

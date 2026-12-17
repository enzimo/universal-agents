"""Role Protocol for AgentProcessHost."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Mapping
from typing import Any, Protocol


class HostRuntime(Protocol):
    """Process-level Protocol 1 host runtime view used by agent helpers."""

    loop: asyncio.AbstractEventLoop | None
    team: str
    joined_event: asyncio.Event | None
    stop_event: asyncio.Event | None
    drain_started_event: asyncio.Event

    async def run_on_host_loop(self, coroutine: Awaitable[Any]) -> Any: ...
    async def register_blob(
        self, body: Mapping[str, Any], *, timeout: float | None = None
    ) -> dict[str, Any]: ...
    async def blob_store_handle(self) -> Any: ...

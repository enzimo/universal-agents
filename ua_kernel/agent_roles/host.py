"""Role Protocol for AgentProcessHost."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Mapping
from typing import Any, Protocol


class HostRuntime(Protocol):
    """Read-only host runtime view and loop/blob operations for AgentProcessHost."""

    @property
    def loop(self) -> asyncio.AbstractEventLoop | None: ...
    @property
    def team(self) -> str: ...
    @property
    def joined_event(self) -> asyncio.Event | None: ...
    @property
    def stop_event(self) -> asyncio.Event | None: ...
    @property
    def drain_started_event(self) -> asyncio.Event: ...
    async def run_on_host_loop(self, coroutine: Awaitable[Any]) -> Any: ...
    async def register_blob(
        self, body: Mapping[str, Any], *, timeout: float | None = None
    ) -> dict[str, Any]: ...
    async def blob_store_handle(self) -> Any: ...

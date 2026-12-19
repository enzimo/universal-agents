"""Cohesive cross-layer port Protocols for tracing, context dumps, turn callbacks, and team-view reader (C48, C49, C50)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from contextlib import AbstractContextManager
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, TextIO

CONTEXT_DEBUG_DUMP_INVOCATION_KEY = "universal_agents.context_debug"


class StrandsCallbackHandler(Protocol):
    """Strands callback handler callable invoked with streaming turn events."""

    def __call__(self, **kwargs: Any) -> Any: ...


class ContextDebugDumpPluginProtocol(Protocol):
    """Minimal context-debug-dump plugin handle read by ``LLMTurnExecutor`` (``custom_agents.context_debug_dump.ContextDebugDumpPlugin``)."""

    @property
    def enabled(self) -> bool: ...

    writer: Any
    model_call_observer_status: dict[str, Any]

    def dump_strands_prompt_input(
        self,
        request: Any,
        assembly: Any,
        *,
        strands_prompt_input: Any,
        attempt: int,
    ) -> None: ...


class ContextDumpPruneResultProtocol(Protocol):
    """Prune summary returned by ``ContextDumpMaintenancePort.prune_context_dumps``."""

    def instruction_sentence(self) -> str: ...


class TeamViewReaderHandle(Protocol):
    """Running Protocol 1 team-view cache handle (``custom_agents.team_view_reader.TeamViewReader``)."""

    async def run(self, host: Any, stop: asyncio.Event) -> None: ...


class RuntimeTracingPort(Protocol):
    """Port implemented by ``custom_agents.otel_runtime`` (DP12) for active trace context and spans."""

    def current_trace_context(self) -> tuple[str | None, str | None]: ...

    def start_runtime_span(
        self,
        name: str,
        *,
        enabled: bool,
        attributes: dict[str, Any] | None = None,
    ) -> AbstractContextManager[None]: ...


class ContextDumpMaintenancePort(Protocol):
    """Port implemented by ``custom_agents.context_debug_dump`` (DP12) for maintenance config & pruning."""

    def merge_context_debug_dump_config(self, value: Any) -> dict[str, Any]: ...

    def prune_context_dumps(
        self,
        output_dir: Path,
        *,
        retention_days: int | None = None,
        now: float | None = None,
        logger: logging.Logger | None = None,
    ) -> ContextDumpPruneResultProtocol: ...


class TurnCallbackFactoryPort(Protocol):
    """Port implemented by ``custom_agents.activity_callbacks`` (DP12) for Strands turn callbacks."""

    def create_activity_phase_handler(
        self,
        *,
        emit_activity: Callable[..., None],
        task_id: str | None,
        resolve_name: Any = None,
        is_team_lead: bool = False,
        thinking_debounce_seconds: float | None = None,
        thinking_max_chars: int | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> StrandsCallbackHandler: ...

    def create_terminal_reasoning_handler(
        self,
        *,
        stream: TextIO | None = None,
        label: str | None = None,
    ) -> StrandsCallbackHandler: ...

    def create_terminal_reasoning_diagnostics_handler(
        self,
        *,
        logger: Any,
        agent_id: str,
        task_id: str | None,
    ) -> StrandsCallbackHandler: ...


class TeamViewReaderFactoryPort(Protocol):
    """Port implemented by ``custom_agents.team_view_reader`` (DP12) to build the Protocol 1 team-view reader."""

    def create_team_view_reader(
        self,
        team: str,
        *,
        records_fn: Callable[[], Any] | None = None,
        trust_fn: Callable[[], Any] | None = None,
        fetch_trust_fn: Callable[[bytes], Awaitable[bool]] | None = None,
        clock: Callable[[], datetime] | None = None,
        max_inactive_sequences: int | None = None,
        max_cursors: int | None = None,
        liveness_interval_seconds: float | None = None,
        logger: logging.Logger | None = None,
    ) -> TeamViewReaderHandle: ...


__all__ = [
    "CONTEXT_DEBUG_DUMP_INVOCATION_KEY",
    "ContextDebugDumpPluginProtocol",
    "ContextDumpMaintenancePort",
    "ContextDumpPruneResultProtocol",
    "RuntimeTracingPort",
    "StrandsCallbackHandler",
    "TeamViewReaderFactoryPort",
    "TeamViewReaderHandle",
    "TurnCallbackFactoryPort",
]

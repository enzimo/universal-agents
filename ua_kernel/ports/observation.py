"""Cross-layer port Protocol and key constant for DP12 observation, telemetry, debug dumps, and team view (CP6a)."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from contextlib import AbstractContextManager
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, TextIO

CONTEXT_DEBUG_DUMP_INVOCATION_KEY = "universal_agents.context_debug"


class ObservationTelemetryPort(Protocol):
    """Port implemented by DP12 observation/telemetry modules (``otel_runtime``, ``context_debug_dump``, ``activity_callbacks``, ``team_view_reader``)."""

    def current_trace_context(self) -> tuple[str | None, str | None]: ...

    def start_runtime_span(
        self,
        name: str,
        *,
        enabled: bool,
        attributes: dict[str, Any] | None = None,
    ) -> AbstractContextManager[None]: ...

    def merge_context_debug_dump_config(self, value: Any) -> dict[str, Any]: ...

    def prune_context_dumps(
        self,
        output_dir: Path,
        *,
        retention_days: int = 14,
        now: float | None = None,
        logger: logging.Logger | None = None,
    ) -> Any: ...

    def create_team_view_reader(
        self,
        team: str,
        *,
        records_fn: Callable[[], Any] | None = None,
        trust_fn: Callable[[], Any] | None = None,
        fetch_trust_fn: Callable[[bytes], Awaitable[bool]] | None = None,
        clock: Callable[[], datetime] | None = None,
        max_inactive_sequences: int = 10_000,
        max_cursors: int = 2_048,
        liveness_interval_seconds: float = 5.0,
        logger: logging.Logger | None = None,
    ) -> Any: ...

    def create_activity_phase_handler(
        self,
        *,
        emit_activity: Callable[..., None],
        task_id: str | None,
        resolve_name: Any = None,
        is_team_lead: bool = False,
        thinking_debounce_seconds: float = 1.5,
        thinking_max_chars: int = 180,
        monotonic: Callable[[], float] | None = None,
    ) -> Any: ...

    def create_terminal_reasoning_handler(
        self,
        *,
        stream: TextIO | None = None,
        label: str = "[provider reasoning] ",
    ) -> Any: ...

    def create_terminal_reasoning_diagnostics_handler(
        self,
        *,
        logger: Any,
        agent_id: str,
        task_id: str | None,
    ) -> Any: ...


__all__ = [
    "CONTEXT_DEBUG_DUMP_INVOCATION_KEY",
    "ObservationTelemetryPort",
]

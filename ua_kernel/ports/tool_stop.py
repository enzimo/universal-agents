"""Tool-stop constants, record types, handle Protocol, and factory/process-control port (P16, C36).

The OS process-group signalling (``os.killpg``, ``/proc`` scans) and ``ToolStop``
runtime implementation stay in ``custom_tools/tool_stop.py`` (A4). Pure timing
constants, log record dataclasses, and narrow Protocols live here in ``ua_kernel``
so ``custom_agents`` never imports ``custom_tools``.
"""

from __future__ import annotations

import asyncio
import signal
import threading
import time
from collections.abc import Awaitable, Callable, Coroutine
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any, Protocol

# The key under which a turn's ToolStop travels in Strands' invocation_state.
TOOL_STOP_STATE_KEY = "ua_tool_stop"

# How long a stopped turn waits for its running tool calls to end. A stopped
# command gets SIGTERM, then SIGKILL after one second; reaping it and joining
# its two output readers takes up to about three more seconds
# (custom_tools.shell_execution). The rest is margin, for example for the
# OpenShell client to end its remote command.
TOOL_STOP_GRACE_SECONDS = 10.0

# How long processes a stopped turn's commands left behind get after SIGTERM
# before SIGKILL, the same as the supervisor gives a running command.
BACKGROUND_TERM_GRACE_SECONDS = 1.0

# SIGKILL is delivered asynchronously. Observe exit before acknowledging the
# stop, with a bound for processes stuck in uninterruptible kernel work.
BACKGROUND_KILL_GRACE_SECONDS = 1.0


@dataclass(frozen=True)
class RunningToolCall:
    """One tool call that is still running, for the wait and its log lines."""

    tool_name: str
    tool_use_id: str
    thread_name: str
    started_monotonic: float

    def running_seconds(self) -> float:
        return round(time.monotonic() - self.started_monotonic, 3)


@dataclass(frozen=True)
class EndedGroup:
    """Processes of one recorded group that were signalled, for the log."""

    pgid: int
    tool_name: str
    pids: tuple[int, ...] = field(default=())


class ToolStopHandle(Protocol):
    """Turn-scoped tool-stop handle passed through ``TaskWork`` and Strands turns (<=10 members, C36, C38)."""

    @property
    def agent_id(self) -> str | None: ...

    @property
    def task_id(self) -> str | None: ...

    @property
    def event(self) -> threading.Event: ...

    @property
    def reason(self) -> str | None: ...

    def is_requested(self) -> bool: ...

    def request(self, reason: str) -> bool: ...

    def running(self) -> tuple[RunningToolCall, ...]: ...

    def tool_call(self, tool_name: str, tool_use_id: str) -> AbstractContextManager[threading.Event]: ...

    def wait_until_idle(self, timeout_seconds: float) -> Awaitable[tuple[RunningToolCall, ...]]: ...

    def process_group_recorder(self, tool_name: str) -> Callable[[int], None]: ...


class ToolStopPort(Protocol):
    """Factory and process-group cleanup port owned by ``custom_tools.tool_stop`` (P16, DP7a)."""

    def create_tool_stop(self, agent_id: str, task_id: str | None) -> ToolStopHandle: ...

    def tracked_tool_call(
        self,
        tool_context: Any,
        tool_name: str,
    ) -> AbstractContextManager[ToolStopHandle | None]: ...

    def start_cleanup(
        self,
        tool_stop: ToolStopHandle,
        cleanup: Callable[[], Coroutine[Any, Any, None]],
    ) -> asyncio.Task[None]: ...

    def signal_process_groups(
        self,
        tool_stop: ToolStopHandle,
        sig: signal.Signals,
    ) -> tuple[EndedGroup, ...]: ...

    def live_process_groups(self, tool_stop: ToolStopHandle) -> tuple[EndedGroup, ...]: ...


__all__ = [
    "BACKGROUND_KILL_GRACE_SECONDS",
    "BACKGROUND_TERM_GRACE_SECONDS",
    "EndedGroup",
    "RunningToolCall",
    "TOOL_STOP_GRACE_SECONDS",
    "TOOL_STOP_STATE_KEY",
    "ToolStopHandle",
    "ToolStopPort",
]

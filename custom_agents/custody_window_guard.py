"""Host-side custody window guard for outward / irreversible actions (11A.14).

Tracks each claimed task's custody window on the holding host according to
``contracts/messages/v1/README.md`` ("How each side counts" & "When a window ends"):

- ``host_record`` window (connected hosts): lasts ``seconds`` from the host's last
  acknowledged ``UA1_HOSTS`` record ``issued_at`` (on the host's own clock). Once
  ``seconds`` elapse without an acknowledged write, the window is **latched ended** and
  is NEVER revived by a subsequent ``UA1_HOSTS`` write — only a newer
  ``custody.confirmed(reason="renewed")`` restores it.
- ``reconnection`` window (intermittent hosts): ends at ``ends_at`` on the host's own
  clock; nothing renews it offline until a newer ``custody.confirmed(reason="renewed")``
  arrives.
- Inside its window, the holder runs both in-team and outward actions without asking.
- After its window ends, in-team work continues, while actions that reach outside the team
  or cannot be undone are held until ``custody.confirmed(reason="renewed")`` arrives.
- After ``custody.moved``, custody is permanently lost for that sequence and lower-sequence
  confirmations are ignored.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Optional

from custom_messages.wire.values import parse_timestamp

_OUTWARD_TOOL_PREFIXES = ("http:", "cli:", "mcp:", "procedure:", "code:")
_OUTWARD_FUNCTION_TOOLS = frozenset(
    {
        "fn:publishing",
        "fn:knowledge_publish",
        "fn:communication",
        "fn:internet",
    }
)


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def is_outward_tool(tool_id: str, *, fresh_check: bool = False) -> bool:
    """Classify whether ``tool_id`` reaches outside the team or performs irreversible external work."""

    if fresh_check:
        return True
    if tool_id in _OUTWARD_FUNCTION_TOOLS:
        return True
    return tool_id.startswith(_OUTWARD_TOOL_PREFIXES)


@dataclass(frozen=True)
class TaskCustodyWindowState:
    """Per-task custody window state tracked on the holding host."""

    task_id: str
    custody_token: int
    sequence: int
    renewed_by: str  # "host_record" | "reconnection"
    seconds: Optional[int]
    ends_at: Optional[datetime]
    baseline_at: datetime
    window_ended: bool = False
    custody_moved: bool = False


@dataclass(frozen=True)
class CustodyWindowCheck:
    """Outcome of checking a tool call against the task's local custody window."""

    allowed: bool
    code: str
    reason: str
    hold_until_renewed: bool = False
    custody_lost: bool = False


class HostCustodyWindowGuard:
    """Enforces 11A.14 custody-window bounds on outward actions for one host runtime."""

    def __init__(
        self,
        *,
        clock: Optional[Callable[[], datetime]] = None,
    ) -> None:
        self._clock: Callable[[], datetime] = clock or (lambda: datetime.now(timezone.utc))
        self._lock = threading.Lock()
        self._last_acked_host_record_at: Optional[datetime] = None
        self._tasks: dict[str, TaskCustodyWindowState] = {}

    @property
    def last_acked_host_record_at(self) -> Optional[datetime]:
        with self._lock:
            return self._last_acked_host_record_at

    def on_host_record_acked(self, issued_at: datetime) -> None:
        """Record an acknowledged ``UA1_HOSTS`` write; never revives an already-ended window."""

        issued_utc = _utc(issued_at)
        with self._lock:
            prev = self._last_acked_host_record_at
            for task_id, state in list(self._tasks.items()):
                if state.custody_moved or state.window_ended or state.renewed_by != "host_record":
                    continue
                assert state.seconds is not None
                ref_time = prev if (prev is not None and prev >= state.baseline_at) else state.baseline_at
                if (issued_utc - ref_time) >= timedelta(seconds=state.seconds):
                    # Gap exceeded window.seconds: latch ended; this write cannot revive it.
                    self._tasks[task_id] = replace(state, window_ended=True)
            if prev is None or issued_utc > prev:
                self._last_acked_host_record_at = issued_utc

    def on_custody_confirmed(
        self,
        *,
        task_id: str,
        custody_token: int,
        sequence: int,
        custody_window: Mapping[str, Any],
        now: Optional[datetime] = None,
    ) -> bool:
        """Install or renew a task's custody window if ``sequence`` is strictly higher."""

        now_utc = _utc(now or self._clock())
        renewed_by = str(custody_window.get("renewed_by") or "host_record")
        seconds = int(custody_window["seconds"]) if renewed_by == "host_record" else None
        ends_at = (
            parse_timestamp(str(custody_window["ends_at"]))
            if renewed_by == "reconnection"
            else None
        )
        with self._lock:
            existing = self._tasks.get(task_id)
            if existing is not None and sequence <= existing.sequence:
                return False
            baseline = now_utc
            if renewed_by == "host_record" and self._last_acked_host_record_at is not None:
                if self._last_acked_host_record_at > baseline:
                    baseline = self._last_acked_host_record_at
            self._tasks[task_id] = TaskCustodyWindowState(
                task_id=task_id,
                custody_token=int(custody_token),
                sequence=int(sequence),
                renewed_by=renewed_by,
                seconds=seconds,
                ends_at=ends_at,
                baseline_at=baseline,
                window_ended=False,
                custody_moved=False,
            )
            return True

    def on_custody_moved(self, *, task_id: str, sequence: int) -> bool:
        """Record custody loss and fence out lower-sequence confirmations."""

        with self._lock:
            existing = self._tasks.get(task_id)
            if existing is not None and sequence <= existing.sequence:
                return False
            self._tasks[task_id] = TaskCustodyWindowState(
                task_id=task_id,
                custody_token=existing.custody_token if existing is not None else 0,
                sequence=int(sequence),
                renewed_by=existing.renewed_by if existing is not None else "host_record",
                seconds=existing.seconds if existing is not None else None,
                ends_at=existing.ends_at if existing is not None else None,
                baseline_at=existing.baseline_at if existing is not None else _utc(self._clock()),
                window_ended=True,
                custody_moved=True,
            )
            return True

    def clear_task(self, task_id: str) -> None:
        with self._lock:
            self._tasks.pop(task_id, None)

    def task_state(self, task_id: str) -> Optional[TaskCustodyWindowState]:
        with self._lock:
            return self._tasks.get(task_id)

    def is_window_open(self, task_id: str, *, now: Optional[datetime] = None) -> bool:
        """Return True iff ``task_id`` currently holds an unended custody window at ``now``."""

        now_utc = _utc(now or self._clock())
        with self._lock:
            state = self._tasks.get(task_id)
            if state is None or state.custody_moved or state.window_ended:
                return False
            if state.renewed_by == "reconnection":
                assert state.ends_at is not None
                if now_utc >= state.ends_at:
                    self._tasks[task_id] = replace(state, window_ended=True)
                    return False
                return True
            assert state.seconds is not None
            ref = state.baseline_at
            if self._last_acked_host_record_at is not None and self._last_acked_host_record_at > ref:
                ref = self._last_acked_host_record_at
            if (now_utc - ref) >= timedelta(seconds=state.seconds):
                self._tasks[task_id] = replace(state, window_ended=True)
                return False
            return True

    def check_action(
        self,
        task_id: str,
        *,
        tool_id: str,
        fresh_check: bool = False,
        is_outward: Optional[bool] = None,
        now: Optional[datetime] = None,
    ) -> CustodyWindowCheck:
        """Check whether an action for ``task_id`` may proceed under the local custody window."""

        outward = is_outward_tool(tool_id, fresh_check=fresh_check) if is_outward is None else bool(is_outward)
        with self._lock:
            state = self._tasks.get(task_id)
        if state is None:
            return CustodyWindowCheck(
                allowed=True,
                code="untracked",
                reason="Task has no tracked protocol 1 custody window.",
            )
        if state.custody_moved:
            return CustodyWindowCheck(
                allowed=False,
                code="custody_moved",
                reason="Task custody has moved to another holder; actions are stopped.",
                custody_lost=True,
            )
        if not outward:
            return CustodyWindowCheck(
                allowed=True,
                code="in_team_allowed",
                reason="In-team work continues regardless of custody window expiry.",
            )
        if self.is_window_open(task_id, now=now):
            return CustodyWindowCheck(
                allowed=True,
                code="window_open",
                reason="Task custody window is open.",
            )
        return CustodyWindowCheck(
            allowed=False,
            code="custody_window_ended",
            reason=(
                "The task's custody window ended without renewal; holding outward action "
                "until team services send a renewed custody confirmation."
            ),
            hold_until_renewed=True,
        )


__all__ = [
    "CustodyWindowCheck",
    "HostCustodyWindowGuard",
    "TaskCustodyWindowState",
    "is_outward_tool",
]

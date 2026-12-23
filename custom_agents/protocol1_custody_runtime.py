"""Agent-side protocol 1 custody handshake, confirmation timers, and requester holder checks.

This module owns the host-side Step 7a custody state machine sitting between
``AgentProtocol1WorkBridge`` and ``TaskManager`` / ``TeamCustodyRepository``:

- **Early-custody buffer:** ``custody.confirmed`` or ``custody.moved`` may arrive on
  ``control~<agent>`` before the matching ``task.request`` finishes admitting on
  ``agent~<agent>`` or ``pool~<team>~<type>``. A bounded monotonic buffer holds the
  latest sequence per ``task_id`` and applies it immediately once admission commits.
- **Confirmation-wait timer & ``not_started`` handback:** Every newly admitted protocol 1
  task starts with ``awaiting_custody=True`` and arms an ``ack_wait_seconds`` timer
  (re-armed on restart from ``awaiting_custody_since``). If ``custody.confirmed`` does not
  arrive in time, the task is dropped via ``drop_unconfirmed_protocol1_task(..., sequence=None,
  require_unconfirmed=True)`` (which refuses to drop an already-confirmed task on a race)
  and the host sends ``task.handback(disposition="not_started", reason="custody_confirmation_timeout")``.
- **Decision 43 pool authority attachment:** When ``custody.confirmed`` arrives for a pool
  task admitted without an authority token, this module validates ``custody_window`` against
  the host certificate's ``connection_class``, checks ``bound_to.id == root_task_id``, refuses
  missing authority on non-``system_work`` tasks, resolves ``owner_person_id``, and commits
  the confirmation before waking the first model turn.
- **Requester-side holder checks:** Pure helpers verifying ``task.claimed``, ``task.result``,
  ``task.report``, ``task.question``, and ``task.handback`` against authoritative
  ``team_services_task_custody`` (and ``ScheduleStore.worker_records`` for local
  permit-backed scheduled worker runs).
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
from collections import OrderedDict
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import partial
from typing import Any, Awaitable, Callable, Optional, Protocol

from custom_agents._ports import TASK_MANAGER_CUSTODY_PORT
from storage.team_custody_rules import derive_protocol1_custody_confirmation_from_row
from storage.task_manager_ports import CUSTODY_MOVED_REASSIGNED
from custom_agents.protocol1_delegation import (
    DecodedCustodyConfirmed,
    DecodedCustodyMoved,
    DecodedTaskClaimed,
    DecodedTaskHandback,
    validate_custody_window_for_connection_class,
)
from custom_messages.wire.authority_bindings import AuthorityTokenRecord
from custom_messages.wire.frame import VerifiedFrame
from custom_messages.wire.values import parse_timestamp
from storage.protocol1_durable_types import DeferDelivery, DeliveryRefused
from custom_transport.protocol1.live import utc_now
from storage.delegated_task_repository import ClaimOutcome, DelegatedTaskRepository
from storage.team_custody_fsm import (
    STATE_CANCELLED,
    STATE_CLAIMED,
    STATE_EXPIRED_UNSENT,
    STATE_HANDED_BACK,
    STATE_QUEUED,
    STATE_WITHDRAWN,
    TERMINAL_CUSTODY_STATES,
)
from storage.team_custody_repository import TeamCustodyRepository, TeamTaskCustodyRecord

_LOGGER = logging.getLogger(__name__)

DEFAULT_CUSTODY_ACK_WAIT_SECONDS = 60.0
DEFAULT_CONFIRMATION_TIMEOUT_RETRY_BASE_SECONDS = 1.0
DEFAULT_CONFIRMATION_TIMEOUT_RETRY_MAX_SECONDS = 30.0
DEFAULT_TAKEOVER_RETRY_BASE_SECONDS = 1.0
DEFAULT_TAKEOVER_RETRY_MAX_SECONDS = 30.0
DEFAULT_TAKEOVER_WINDOW_RETRY_MAX_SECONDS = 300.0
DEFAULT_TAKEOVER_STUCK_WARNING_AFTER_SECONDS = 120.0
DEFAULT_TAKEOVER_STUCK_WARNING_ATTEMPTS = 5
DEFAULT_TAKEOVER_STUCK_WARNING_INTERVAL_SECONDS = 300.0
DEFAULT_MAX_BUFFERED_CUSTODY_EVENTS = 2048
CONFIRMATION_TIMEOUT_REASON = "custody_confirmation_timeout"
_EDGE_ROUTE_PREFIX = "edge:"

# Authoritative wire reasons on ``custody.moved`` (C28, C29).
# ``CUSTODY_MOVED_REASSIGNED`` is imported from ``storage.task_manager_ports`` and re-exported here.
CUSTODY_MOVED_CLAIMED_ELSEWHERE = "claimed_elsewhere"
CUSTODY_MOVED_ADOPTED_ELSEWHERE = "adopted_elsewhere"
CUSTODY_MOVED_WITHDRAWN = "withdrawn"
CUSTODY_MOVED_CANCELLED = "cancelled"
# Reasons where a confirmed former holder must stop its delegated subtasks and withdraw
# pending access requests (NOT ``adopted_elsewhere``, where the replacement took over the
# delegation records with the saved work).
CUSTODY_MOVED_STOP_DELEGATED_REASONS = frozenset(
    {
        CUSTODY_MOVED_REASSIGNED,
        CUSTODY_MOVED_WITHDRAWN,
        CUSTODY_MOVED_CANCELLED,
    }
)
CUSTODY_MOVED_RELEASE_REASONS = frozenset(
    {
        CUSTODY_MOVED_ADOPTED_ELSEWHERE,
        CUSTODY_MOVED_REASSIGNED,
        CUSTODY_MOVED_WITHDRAWN,
        CUSTODY_MOVED_CANCELLED,
    }
)

@dataclass(frozen=True)
class PendingCustodyTakeover:
    """Task waiting for ``team_services`` ``custody.decide`` reassignment (Step 7b, A4).

    When ``source_owner_agent_id`` is set, the task remains untouched in that gone owner's
    ``active_task_runtime`` row and is incrementally adopted into this agent only after
    ``team_services`` approves takeover (``outcome == "ok"`` or row already claimed by self).
    """

    task_id: str
    from_holder_agent_id: str
    seen_custody_token: int
    source_owner_agent_id: Optional[str] = None


@dataclass(frozen=True)
class _BufferedCustodyEvent:
    kind: str  # "confirmed" | "moved"
    task_id: str
    custody_token: int
    sequence: int
    reason: str
    custody_window: Optional[dict[str, Any]]
    authority_record: Optional[AuthorityTokenRecord]
    authority_root_task_id: Optional[str]
    authority_bound_type: Optional[str]
    owner_person_id: Optional[str]
    received_at: datetime


@dataclass(frozen=True)
class _AwaitingTaskMeta:
    task_id: str
    reply_target: str
    reply_id: str
    root_task_id: Optional[str]
    parent_task_id: Optional[str]
    origin: str


@dataclass(frozen=True)
class VerifiedTaskProvenance:
    """Verified holder and immutable provenance for a worker ``task.report`` or ``task.question``."""

    holder_agent_id: str
    root_task_id: str
    parent_task_id: Optional[str]
    person_ref: Optional[str]
    schedule_id: Optional[str]
    origin: str
    custody_token: Optional[int]
    from_schedule_occurrence: bool = False


TimeoutHandbackCallback = Callable[[str, str, str], Awaitable[None]]
CompensatingHandbackCallback = Callable[[str, str, str, int], Awaitable[None]]
BeforeConfirmCallback = Callable[[str], Any]
RecoveredClaimCallback = Callable[[str, str, str, Optional[str]], Awaitable[None]]
CustodyDecideCallback = Callable[[str, int], Awaitable[dict[str, Any]]]
CustodyRowLookup = Callable[[str], Optional[TeamTaskCustodyRecord]]
class AdoptOnApprovedCallback(Protocol):
    async def __call__(
        self,
        takeover: PendingCustodyTakeover,
        custody_token: int,
        already_ours: bool,
        /,
        *,
        allow_while_draining: bool = False,
    ) -> str: ...


async def run_tm_op(
    task_manager: Any,
    fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Run one ``TaskManager`` read or write through ``operations_runtime`` (``BlockingIOLane``) when available (F7)."""

    ops_runtime = getattr(task_manager, "operations_runtime", None)
    run_op = getattr(ops_runtime, "run", None)
    if callable(run_op):
        inside = getattr(ops_runtime, "inside_operation", None)
        if not (callable(inside) and inside()):
            return await run_op(fn, *args, **kwargs)
    return fn(*args, **kwargs)


def _parse_awaiting_since(raw_since: str, *, logger: logging.Logger, agent_id: str, task_id: str) -> Optional[datetime]:
    """Parse ``awaiting_custody_since`` in either canonical ``Z`` or ``+00:00`` ISO-8601 format (F10/FA-6)."""

    cleaned = raw_since.strip()
    if not cleaned:
        return None
    try:
        return parse_timestamp(cleaned)
    except ValueError:
        pass
    try:
        parsed = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except ValueError:
        logger.warning(
            "Could not parse awaiting_custody_since timestamp; falling back to full ack_wait_seconds. "
            "event=protocol1_awaiting_since_parse_failed agent_id=%s task_id=%s raw_since=%r",
            agent_id,
            task_id,
            cleaned,
        )
        return None


def _resolve_root_task_id(task_manager: Any, info: Any, meta: Optional[_AwaitingTaskMeta]) -> Optional[str]:
    persisted_root = str(getattr(info, "protocol1_root_task_id", "") or "").strip()
    if persisted_root:
        return persisted_root
    if meta is not None and meta.root_task_id:
        return meta.root_task_id
    gw = getattr(getattr(info, "meta", None), "gateway_context", None)
    token = getattr(gw, "task_context", None)
    bound = getattr(token, "bound_to", None)
    bound_id = str(getattr(bound, "id", "") or "").strip()
    if bound_id:
        return bound_id
    parent_task_id = getattr(info.task, "parent_task_id", None)
    ops_coord = getattr(task_manager, "runtime_operations_coordinator", None)
    if task_manager is not None and ops_coord is None:
        _LOGGER.warning(
            "TaskManager is missing runtime_operations_coordinator while resolving custody root_task_id; using task_id. "
            "event=custody_runtime_missing_runtime_operations_coordinator task_id=%s",
            info.task.task_id,
        )
    if parent_task_id is None:
        if ops_coord is not None:
            resolved = ops_coord.resolve_root_task_id(info.task.task_id)
            if isinstance(resolved, str) and resolved.strip():
                return resolved.strip()
        return str(info.task.task_id)
    tasks_map = getattr(getattr(task_manager, "task_state", None), "tasks", None)
    if isinstance(tasks_map, dict) and parent_task_id in tasks_map and ops_coord is not None:
        resolved = ops_coord.resolve_root_task_id(info.task.task_id)
        if isinstance(resolved, str) and resolved.strip():
            resolved_id = resolved.strip()
            resolved_info = tasks_map.get(resolved_id)
            if resolved_info is not None:
                ancestor_root = str(getattr(resolved_info, "protocol1_root_task_id", "") or "").strip()
                if ancestor_root:
                    return ancestor_root
                if getattr(getattr(resolved_info, "task", None), "parent_task_id", None) is None:
                    return resolved_id
    return None


def _origin_for_task(info: Any, meta: Optional[_AwaitingTaskMeta]) -> str:
    persisted_origin = str(getattr(info, "protocol1_origin", "") or "").strip()
    if persisted_origin:
        return persisted_origin
    if meta is not None and meta.origin:
        return meta.origin
    gw = getattr(getattr(info, "meta", None), "gateway_context", None)
    if gw is not None and getattr(gw, "delivery_ref", None):
        return "person_request"
    if getattr(info.task, "parent_task_id", None):
        return "delegation"
    return "person_request"


def _reply_target_from_task_info(info: Any) -> tuple[str, str]:
    key = str(getattr(getattr(info, "header", None), "response_routing_key", "") or "").strip()
    if key.startswith(_EDGE_ROUTE_PREFIX):
        edge_id = key[len(_EDGE_ROUTE_PREFIX) :].strip()
        if edge_id:
            return "edge", edge_id
    if key:
        return "agent", key
    sender = str(getattr(getattr(info, "header", None), "from_agent_id", "") or "").strip()
    return "agent", sender


class PerTaskLockRegistry:
    """Shared per-task ``asyncio.Lock`` registry used across custody, control, and request admission.

    Lock ordering invariant:
    - All per-task coordination (``_admit_request``, ``handle_task_stop``, ``handle_task_steer``,
      ``register_awaiting_task``, ``handle_custody_confirmed``, ``handle_custody_moved``,
      ``_drop_adopted_task``, ``_on_confirmation_timeout``) acquires AT MOST ONE per-task lock
      from this single shared registry.
    - Settlement / re-arm callbacks (``_notify_takeover_settled`` -> ``handle_takeover_settled``
      -> ``rearm_awaiting_tasks_on_startup``) MUST NEVER be awaited while any per-task lock is held.
    """

    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = {}
        self._refs: dict[str, int] = {}

    @contextlib.asynccontextmanager
    async def lock(self, task_id: str) -> Any:
        entry = self._locks.get(task_id)
        if entry is None:
            entry = asyncio.Lock()
            self._locks[task_id] = entry
        self._refs[task_id] = self._refs.get(task_id, 0) + 1
        try:
            async with entry:
                yield
        finally:
            remaining = self._refs.get(task_id, 1) - 1
            if remaining <= 0:
                self._refs.pop(task_id, None)
                self._locks.pop(task_id, None)
            else:
                self._refs[task_id] = remaining


@dataclass(frozen=True)
class _DroppedTerminalReplyMeta:
    """Reply context retained after an awaiting-custody terminal task is archived without confirmation (F5)."""

    task: Any
    header: Any
    meta: Any
    reason: str
    terminal_state: Any
    reply_target: str
    reply_id: str


class Protocol1CustodyCoordinator:
    """Manage host-side ``awaiting_custody`` state, early-custody buffering, and timeout handbacks."""

    def __init__(
        self,
        *,
        agent_id: str,
        task_manager: Any,
        on_timeout_handback: TimeoutHandbackCallback,
        on_compensating_handback: Optional[CompensatingHandbackCallback] = None,
        on_before_confirm: Optional[BeforeConfirmCallback] = None,
        on_confirmed: Optional[Callable[[str], Any]] = None,
        on_dropped: Optional[Callable[[str, str], Any]] = None,
        on_confirmed_released: Optional[Callable[[str, str], Any]] = None,
        is_draining: Optional[Callable[[], bool]] = None,
        is_task_stopped: Optional[Callable[[str], bool]] = None,
        task_lock_registry: Optional[PerTaskLockRegistry] = None,
        on_takeover_settled: Optional[Callable[[PendingCustodyTakeover, str], Any]] = None,
        on_adopted_task_gone: Optional[Callable[[PendingCustodyTakeover, int], Any]] = None,
        on_adopted_task_draining: Optional[Callable[[PendingCustodyTakeover, int], Any]] = None,
        on_terminal_custody_lost: Optional[Callable[[str, str], Any]] = None,
        on_late_terminal_custody_confirmed: Optional[
            Callable[[Any, Any, Any, str, Any, int], Any]
        ] = None,
        custody_row_lookup: Optional[CustodyRowLookup] = None,
        ack_wait_seconds: float = DEFAULT_CUSTODY_ACK_WAIT_SECONDS,
        takeover_stuck_warning_after_seconds: float = DEFAULT_TAKEOVER_STUCK_WARNING_AFTER_SECONDS,
        max_buffered_events: int = DEFAULT_MAX_BUFFERED_CUSTODY_EVENTS,
        clock: Callable[[], datetime] = utc_now,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._agent_id = agent_id
        self._task_manager = task_manager
        self._on_timeout_handback = on_timeout_handback
        self._on_compensating_handback = on_compensating_handback
        self._on_before_confirm = on_before_confirm
        self._on_confirmed = on_confirmed
        self._on_dropped = on_dropped
        self._on_confirmed_released = on_confirmed_released
        self._is_draining = is_draining
        self._is_task_stopped = is_task_stopped
        self._on_takeover_settled = on_takeover_settled
        self._on_adopted_task_gone = on_adopted_task_gone
        self._on_adopted_task_draining = on_adopted_task_draining
        self._on_terminal_custody_lost = on_terminal_custody_lost
        self._on_late_terminal_custody_confirmed = on_late_terminal_custody_confirmed
        self._custody_row_lookup = custody_row_lookup
        self._ack_wait_seconds = max(0.01, float(ack_wait_seconds))
        self._takeover_stuck_warning_after_seconds = max(0.0, float(takeover_stuck_warning_after_seconds))
        self._max_buffered_events = max(16, int(max_buffered_events))
        self._max_watermark_entries = max(256, self._max_buffered_events * 4)
        self._clock = clock
        self._logger = logger
        self._pending_custody: OrderedDict[str, _BufferedCustodyEvent] = OrderedDict()
        self._high_water_sequence: OrderedDict[str, int] = OrderedDict()
        self._min_custody_token: OrderedDict[str, int] = OrderedDict()
        self._last_custody_token: OrderedDict[str, int] = OrderedDict()
        self._dropped_at: OrderedDict[str, datetime] = OrderedDict()
        self._timed_out_meta: OrderedDict[str, tuple[str, str]] = OrderedDict()
        self._dropped_terminal_reply_meta: OrderedDict[str, _DroppedTerminalReplyMeta] = OrderedDict()
        self._awaiting_meta: dict[str, _AwaitingTaskMeta] = {}
        self._awaiting_timers: dict[str, asyncio.Task[None]] = {}
        self._pending_takeovers: dict[str, PendingCustodyTakeover] = {}
        self._takeover_tasks: dict[str, asyncio.Task[None]] = {}
        self._in_flight_decide_task_ids: set[str] = set()
        self._uncertain_decide_task_ids: set[str] = set()
        self._uncertain_wake_events: dict[str, asyncio.Event] = {}
        self._approved_unsettled_takeover_task_ids: set[str] = set()
        self._settlement_tasks: set[asyncio.Task[Any]] = set()
        self._lock_registry: PerTaskLockRegistry = (
            task_lock_registry if task_lock_registry is not None else PerTaskLockRegistry()
        )
        self._task_locks = self._lock_registry._locks
        self._task_lock_refs = self._lock_registry._refs
        self._closed = False

    @property
    def task_lock_registry(self) -> PerTaskLockRegistry:
        return self._lock_registry

    def set_is_task_stopped(self, checker: Optional[Callable[[str], bool]]) -> None:
        self._is_task_stopped = checker

    def last_custody_token(self, task_id: str) -> Optional[int]:
        """Return the last confirmed ``custody_token`` observed for ``task_id``, if cached."""

        token = self._last_custody_token.get(task_id)
        return int(token) if isinstance(token, int) and token >= 1 else None

    def _record_last_custody_token(self, task_id: str, custody_token: int) -> None:
        tok = int(custody_token)
        if tok < 1:
            return
        self._last_custody_token[task_id] = tok
        self._last_custody_token.move_to_end(task_id)
        while len(self._last_custody_token) > self._max_watermark_entries:
            self._last_custody_token.popitem(last=False)

    @contextlib.asynccontextmanager
    async def _task_lock(self, task_id: str) -> Any:
        async with self._lock_registry.lock(task_id):
            yield

    def _record_timed_out_meta(self, task_id: str, reply_target: str, reply_id: str) -> None:
        self._timed_out_meta[task_id] = (reply_target, reply_id)
        self._timed_out_meta.move_to_end(task_id)
        while len(self._timed_out_meta) > self._max_watermark_entries:
            self._timed_out_meta.popitem(last=False)

    def verified_requester_for_task(self, task_id: str) -> Optional[tuple[str, str]]:
        """Return verified ``(reply_target, reply_id)`` recorded for an awaiting, timed-out, or dropped task (C37)."""

        cleaned = str(task_id or "").strip()
        if not cleaned:
            return None
        meta = self._awaiting_meta.get(cleaned)
        if meta is not None and meta.reply_target and meta.reply_id:
            return (meta.reply_target, meta.reply_id)
        timed_out = self._timed_out_meta.get(cleaned)
        if timed_out is not None and timed_out[0] and timed_out[1]:
            return (timed_out[0], timed_out[1])
        dropped = self._dropped_terminal_reply_meta.get(cleaned)
        if dropped is not None and dropped.reply_target and dropped.reply_id:
            return (dropped.reply_target, dropped.reply_id)
        return None

    def record_terminal_awaiting_custody_archived(
        self,
        task_id: str,
        *,
        task: Any,
        header: Any,
        meta: Any,
        reason: str,
        terminal_state: Any,
        reply_target: str = "",
        reply_id: str = "",
        sequence: Optional[int] = None,
        custody_token: Optional[int] = None,
    ) -> None:
        """Record drop watermark + reply metadata when an awaiting-custody terminal task is archived (F5).

        If a late ``custody.confirmed`` arrives afterwards, ``handle_custody_confirmed`` uses
        this entry to emit a closing result (or fallback compensating handback) instead of
        buffering the confirmation forever.
        """
        self._cancel_timer(task_id)
        existing_meta = self._awaiting_meta.pop(task_id, None)
        resolved_target = reply_target or (existing_meta.reply_target if existing_meta is not None else "")
        resolved_id = reply_id or (existing_meta.reply_id if existing_meta is not None else "")
        self._record_dropped(
            task_id,
            sequence=sequence if (sequence is not None and sequence > 0) else None,
            min_custody_token=max(2, int(custody_token or 0) + 1),
        )
        self._dropped_terminal_reply_meta[task_id] = _DroppedTerminalReplyMeta(
            task=task,
            header=header,
            meta=meta,
            reason=reason,
            terminal_state=terminal_state,
            reply_target=resolved_target,
            reply_id=resolved_id,
        )
        self._dropped_terminal_reply_meta.move_to_end(task_id)
        while len(self._dropped_terminal_reply_meta) > self._max_watermark_entries:
            self._dropped_terminal_reply_meta.popitem(last=False)
        if resolved_target:
            self._record_timed_out_meta(task_id, resolved_target, resolved_id)

    @property
    def buffered_event_count(self) -> int:
        return len(self._pending_custody)

    @property
    def active_timer_count(self) -> int:
        return len(self._awaiting_timers)

    def _record_high_water_sequence(self, task_id: str, sequence: int) -> None:
        seq = max(0, int(sequence))
        if seq <= 0:
            return
        existing = self._high_water_sequence.get(task_id, 0)
        if seq > existing:
            self._high_water_sequence[task_id] = seq
        if task_id in self._high_water_sequence:
            self._high_water_sequence.move_to_end(task_id)
        while len(self._high_water_sequence) > self._max_watermark_entries:
            self._high_water_sequence.popitem(last=False)

    def _record_min_custody_token(self, task_id: str, min_token: int) -> None:
        """Raise the bounded per-task minimum custody_token floor after a drop or timeout (C29)."""

        floor = max(0, int(min_token))
        if floor <= 0:
            return
        existing = self._min_custody_token.get(task_id, 0)
        if floor > existing:
            self._min_custody_token[task_id] = floor
        if task_id in self._min_custody_token:
            self._min_custody_token.move_to_end(task_id)
        while len(self._min_custody_token) > self._max_watermark_entries:
            self._min_custody_token.popitem(last=False)

    def _record_dropped(
        self,
        task_id: str,
        *,
        sequence: Optional[int] = None,
        min_custody_token: Optional[int] = None,
    ) -> None:
        self._pending_custody.pop(task_id, None)
        if sequence is not None:
            self._record_high_water_sequence(task_id, sequence)
        if min_custody_token is not None:
            self._record_min_custody_token(task_id, min_custody_token)
        self._dropped_at[task_id] = self._clock()
        self._dropped_at.move_to_end(task_id)
        while len(self._dropped_at) > self._max_watermark_entries:
            self._dropped_at.popitem(last=False)

    def record_unconfirmed_stop(
        self,
        task_id: str,
        *,
        task: Any,
        header: Any,
        meta: Any,
        reason: str,
        reply_target: str,
        reply_id: str,
        sequence: Optional[int] = None,
        custody_token: int = 0,
    ) -> None:
        """Mark an awaiting-custody task as locally stopped so late ``custody.confirmed`` sends a cancelled ``task.result`` (A1.4, C05)."""

        from custom_messages.enums import ProgressState

        self._cancel_timer(task_id)
        existing_meta = self._awaiting_meta.pop(task_id, None)
        self._pending_custody.pop(task_id, None)
        resolved_target = reply_target or (existing_meta.reply_target if existing_meta is not None else "agent")
        resolved_id = reply_id or (existing_meta.reply_id if existing_meta is not None else "")
        self.record_terminal_awaiting_custody_archived(
            task_id,
            task=task,
            header=header,
            meta=meta,
            reason=reason,
            terminal_state=ProgressState.CANCELLED,
            reply_target=resolved_target,
            reply_id=resolved_id,
            sequence=sequence,
            custody_token=custody_token,
        )

    def clear_unconfirmed_stop_reply(self, task_id: str) -> None:
        """Clear pending late-confirm cancelled reply metadata once a compensating reply already succeeded (C05)."""

        self._dropped_terminal_reply_meta.pop(task_id, None)
        self._timed_out_meta.pop(task_id, None)

    def record_task_closed(self, task_id: str, *, sequence: Optional[int] = None) -> None:
        """Record a terminal task's high-water sequence and clear any lingering custody state (C25)."""

        self._cancel_timer(task_id)
        self._cancel_takeover_task(task_id)
        popped_takeover = self._pending_takeovers.pop(task_id, None)
        self._awaiting_meta.pop(task_id, None)
        self._pending_custody.pop(task_id, None)
        self._timed_out_meta.pop(task_id, None)
        self._discard_peer_exchange_ledger_if_root_closed(task_id)
        if (
            popped_takeover is not None
            and popped_takeover.source_owner_agent_id is not None
            and not self._closed
            and not self._draining_now()
        ):
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None:
                settlement_task = loop.create_task(
                    self._notify_takeover_settled(popped_takeover, "dropped"),
                    name=f"p1_takeover_settled_closed_{self._agent_id}_{task_id}",
                )
                self._settlement_tasks.add(settlement_task)
                settlement_task.add_done_callback(self._settlement_tasks.discard)
        if sequence is not None:
            self._record_high_water_sequence(task_id, sequence)
        else:
            ops_runtime = getattr(self._task_manager, "operations_runtime", None)
            loop = getattr(ops_runtime, "loop", None)
            inside = getattr(ops_runtime, "inside_operation", None)
            safe_direct = (
                ops_runtime is None
                or loop is None
                or not loop.is_running()
                or (callable(inside) and inside())
            )
            if safe_direct:
                info = self._task_manager.get_task_info(task_id)
                info_seq = int(getattr(info, "custody_sequence", 0) or 0) if info is not None else 0
                if info_seq > 0:
                    self._record_high_water_sequence(task_id, info_seq)

    def _discard_peer_exchange_ledger_if_root_closed(self, task_id: str) -> None:
        """Discard root-scoped peer exchange ledger entries when a root task or its last local task closes."""

        ledger = getattr(self._task_manager, "peer_exchange_ledger", None)
        if ledger is None or not callable(getattr(ledger, "close_root_task", None)):
            return
        root_ids: set[str] = set()
        if task_id:
            root_ids.add(task_id)
        ops_runtime = getattr(self._task_manager, "operations_runtime", None)
        loop = getattr(ops_runtime, "loop", None)
        inside = getattr(ops_runtime, "inside_operation", None)
        safe_direct = (
            ops_runtime is None
            or loop is None
            or not loop.is_running()
            or (callable(inside) and inside())
        )
        if safe_direct:
            info = self._task_manager.get_task_info(task_id)
            resolved_root = _resolve_root_task_id(self._task_manager, info, getattr(info, "meta", None))
            if resolved_root:
                root_ids.add(resolved_root)
            tasks_map = getattr(self._task_manager, "tasks", None)
            is_terminal = getattr(self._task_manager, "is_terminal_state", None)
            for root_id in list(root_ids):
                has_other_open = False
                if isinstance(tasks_map, dict) and callable(is_terminal) and root_id != task_id:
                    for other_tid, other_info in tasks_map.items():
                        if other_tid == task_id or is_terminal(getattr(other_info, "state", None)):
                            continue
                        other_root = _resolve_root_task_id(
                            self._task_manager, other_info, getattr(other_info, "meta", None)
                        )
                        if other_root == root_id:
                            has_other_open = True
                            break
                if not has_other_open:
                    ledger.close_root_task(root_id)
        else:
            ledger.close_root_task(task_id)

    def _buffer_event(self, event: _BufferedCustodyEvent) -> None:
        existing = self._pending_custody.get(event.task_id)
        if existing is not None and existing.sequence >= event.sequence:
            return
        self._pending_custody[event.task_id] = event
        self._pending_custody.move_to_end(event.task_id)
        while len(self._pending_custody) > self._max_buffered_events:
            evicted_task_id, evicted = self._pending_custody.popitem(last=False)
            self._logger.warning(
                "Evicted oldest buffered early custody event because buffer reached capacity. "
                "event=protocol1_early_custody_buffer_evicted agent_id=%s task_id=%s kind=%s sequence=%d",
                self._agent_id,
                evicted_task_id,
                evicted.kind,
                evicted.sequence,
            )

    def _cancel_timer(self, task_id: str) -> None:
        timer = self._awaiting_timers.pop(task_id, None)
        try:
            current = asyncio.current_task()
        except RuntimeError:
            current = None
        if timer is not None and timer is not current and not timer.done():
            timer.cancel()

    def _cancel_takeover_task(self, task_id: str) -> None:
        task = self._takeover_tasks.pop(task_id, None)
        try:
            current = asyncio.current_task()
        except RuntimeError:
            current = None
        if task is not None and task is not current and not task.done():
            task.cancel()

    def register_pending_takeover(
        self,
        task_id: str,
        *,
        from_holder_agent_id: str,
        seen_custody_token: int,
        source_owner_agent_id: Optional[str] = None,
    ) -> None:
        """Record a gone-holder task that must transfer custody via ``custody.decide`` (A4, C30)."""

        self._pending_takeovers[task_id] = PendingCustodyTakeover(
            task_id=task_id,
            from_holder_agent_id=from_holder_agent_id,
            seen_custody_token=max(1, int(seen_custody_token)),
            source_owner_agent_id=source_owner_agent_id,
        )

    def pending_takeovers(self) -> tuple[PendingCustodyTakeover, ...]:
        """Snapshot of currently pending gone-holder takeovers (C37)."""

        return tuple(self._pending_takeovers.values())

    def pending_takeover_source_owners(self) -> frozenset[str]:
        """Source owner ids that still have at least one pending pre-adoption takeover (C35)."""

        return frozenset(
            tk.source_owner_agent_id
            for tk in self._pending_takeovers.values()
            if tk.source_owner_agent_id
        )

    def has_in_flight_takeovers(self) -> bool:
        """True while any takeover attempt sent ``custody.decide`` (including lost-answer retry) or is settling (C46, C51)."""

        return bool(
            self._in_flight_decide_task_ids
            or self._uncertain_decide_task_ids
            or self._approved_unsettled_takeover_task_ids
        )

    def has_pending_takeovers(self) -> bool:
        """True while any gone-holder custody takeover is pending or in flight (C37, C44, C46, C51)."""

        if self._draining_now():
            # While draining, keep reporting work for any in-flight/uncertain custody.decide RPC,
            # any approved takeover still settling (handback/adoption), or already-adopted takeover.
            if (
                self._in_flight_decide_task_ids
                or self._uncertain_decide_task_ids
                or self._approved_unsettled_takeover_task_ids
            ):
                return True
            for tid, tk in self._pending_takeovers.items():
                if tk.source_owner_agent_id is None:
                    return True
                task = self._takeover_tasks.get(tid)
                if task is not None and not task.done():
                    return True
            return any(not task.done() for task in self._takeover_tasks.values())
        if self._pending_takeovers:
            return True
        return any(not task.done() for task in self._takeover_tasks.values())

    def has_pending_pre_adoption_takeover(self, task_id: str) -> bool:
        """True while ``task_id`` is waiting on ``custody.decide`` before being adopted into memory (C35)."""

        tk = self._pending_takeovers.get(task_id)
        return tk is not None and tk.source_owner_agent_id is not None

    def pending_takeover_from_holder(self, task_id: str) -> Optional[str]:
        """Former holder id for a pending pre-adoption takeover, if any (C35)."""

        tk = self._pending_takeovers.get(task_id)
        if tk is None or tk.source_owner_agent_id is None:
            return None
        return tk.from_holder_agent_id

    def any_pending_takeover_from_holder(self, task_id: str) -> Optional[str]:
        """Former holder id for any pending takeover (pre-adoption or post-adoption), if any (F2)."""

        tk = self._pending_takeovers.get(task_id)
        if tk is None:
            return None
        return tk.from_holder_agent_id

    def _draining_now(self) -> bool:
        return bool(self._is_draining is not None and self._is_draining())

    def cancel_pending_takeovers(self, *, reason: str = "contract_drain") -> int:
        """Cancel unstarted pre-adoption takeover loops while letting in-flight RPCs and adopted tasks finish (C37, C44)."""

        cancelled_ids: list[str] = []
        deferred_in_flight: list[str] = []
        for tid in sorted(set(self._pending_takeovers) | set(self._takeover_tasks)):
            wake = self._uncertain_wake_events.get(tid)
            if wake is not None:
                wake.set()
            tk = self._pending_takeovers.get(tid)
            if tk is not None and tk.source_owner_agent_id is None:
                # Task is already adopted in memory; leave its custody takeover loop running (C44).
                continue
            if (
                tid in self._in_flight_decide_task_ids
                or tid in self._uncertain_decide_task_ids
                or tid in self._approved_unsettled_takeover_task_ids
            ):
                # An attempt is already in flight, waiting to verify a lost custody.decide answer
                # (C51), or settling approved custody (handback/adoption); never cancel it mid-attempt
                # so an 'ok' outcome hands back or adopts cleanly without stranding custody.
                deferred_in_flight.append(tid)
                continue
            self._pending_takeovers.pop(tid, None)
            task = self._takeover_tasks.pop(tid, None)
            if task is not None and not task.done():
                task.cancel()
            cancelled_ids.append(tid)
        if cancelled_ids or deferred_in_flight:
            self._logger.info(
                "Cancelled %d pending pre-adoption gone-holder takeover(s) because agent is draining "
                "(%d in-flight custody.decide RPC(s) allowed to finish and hand back). "
                "event=protocol1_takeover_cancelled_for_drain agent_id=%s reason=%s task_ids=%s in_flight_task_ids=%s",
                len(cancelled_ids),
                len(deferred_in_flight),
                self._agent_id,
                reason,
                cancelled_ids,
                deferred_in_flight,
            )
        return len(cancelled_ids)

    def _pop_pending_takeover_for_settlement(
        self,
        task_id: str,
        *,
        outcome: str,
        takeover: Optional[PendingCustodyTakeover] = None,
        notify_settlement: bool = True,
    ) -> Optional[PendingCustodyTakeover]:
        """Synchronously pop ``task_id`` from ``_pending_takeovers`` and return it if settlement should run outside locks."""

        popped = self._pending_takeovers.pop(task_id, None)
        settled = popped or takeover
        if settled is None:
            return None
        if (
            not notify_settlement
            or popped is None
            or settled.source_owner_agent_id is None
            or self._closed
            or self._draining_now()
        ):
            return None
        return settled

    def _schedule_takeover_settlement(self, takeover: PendingCustodyTakeover, outcome: str) -> None:
        if takeover.source_owner_agent_id is None or self._on_takeover_settled is None or self._closed:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        settlement_task = loop.create_task(
            self._notify_takeover_settled(takeover, outcome),
            name=f"p1_takeover_settled_{self._agent_id}_{takeover.task_id}",
        )
        self._settlement_tasks.add(settlement_task)
        settlement_task.add_done_callback(self._settlement_tasks.discard)

    async def _finish_pending_takeover(
        self,
        task_id: str,
        *,
        outcome: str,
        takeover: Optional[PendingCustodyTakeover] = None,
        notify_settlement: bool = True,
    ) -> None:
        """Single state transition removing ``task_id`` from ``_pending_takeovers`` and notifying owner settlement once (C41).

        MUST ONLY be awaited when no ``_task_lock(task_id)`` is held.
        """

        settled = self._pop_pending_takeover_for_settlement(
            task_id,
            outcome=outcome,
            takeover=takeover,
            notify_settlement=notify_settlement,
        )
        if settled is not None:
            await self._notify_takeover_settled(settled, outcome)

    async def _notify_takeover_settled(self, takeover: PendingCustodyTakeover, outcome: str) -> None:
        if takeover.source_owner_agent_id is None or self._on_takeover_settled is None:
            return
        try:
            await self._invoke_callback(self._on_takeover_settled, takeover, outcome)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - settlement follow-up must not crash takeover loop
            self._logger.warning(
                "Post-takeover owner settlement follow-up failed. "
                "event=protocol1_takeover_settlement_followup_failed agent_id=%s task_id=%s "
                "source_owner=%s outcome=%s error=%s",
                self._agent_id,
                takeover.task_id,
                takeover.source_owner_agent_id,
                outcome,
                exc,
            )

    async def _invoke_callback(self, callback: Optional[Callable[..., Any]], *args: Any) -> Any:
        if callback is None:
            return None
        result = callback(*args)
        if inspect.isawaitable(result):
            return await result
        return result

    async def _read_task_info_and_root(
        self,
        task_id: str,
        meta: Optional[_AwaitingTaskMeta],
    ) -> tuple[Any, Optional[str]]:
        def _read() -> tuple[Any, Optional[str]]:
            info = self._task_manager.get_task_info(task_id)
            if info is None:
                return None, None
            return info, _resolve_root_task_id(self._task_manager, info, meta)

        info_and_root: tuple[Any, Optional[str]] = await run_tm_op(self._task_manager, _read)
        return info_and_root

    def _validate_confirmed_authority(
        self,
        *,
        info: Any,
        meta: Optional[_AwaitingTaskMeta],
        expected_root: Optional[str],
        authority_record: Optional[AuthorityTokenRecord],
        authority_bound_type: Optional[str],
        authority_root_task_id: Optional[str],
    ) -> None:
        if authority_record is not None:
            if authority_bound_type != "root_task" or not authority_root_task_id:
                self._logger.warning(
                    "Refused custody.confirmed whose authority token is not a root_task token. "
                    "event=protocol1_custody_confirmed_bad_authority agent_id=%s task_id=%s bound_type=%s",
                    self._agent_id,
                    info.task.task_id,
                    authority_bound_type or "-",
                )
                raise DeliveryRefused("not_holder", task_id=info.task.task_id)
            if expected_root and authority_root_task_id != expected_root:
                self._logger.warning(
                    "Refused custody.confirmed whose authority root_task_id disagreed with task. "
                    "event=protocol1_custody_confirmed_root_mismatch agent_id=%s task_id=%s "
                    "expected_root=%s actual_root=%s",
                    self._agent_id,
                    info.task.task_id,
                    expected_root,
                    authority_root_task_id,
                )
                raise DeliveryRefused("not_holder", task_id=info.task.task_id)

        existing_gw = getattr(info.meta, "gateway_context", None)
        has_existing_context = getattr(existing_gw, "task_context", None) is not None
        if not has_existing_context and authority_record is None:
            origin = _origin_for_task(info, meta)
            if origin != "system_work":
                self._logger.warning(
                    "Refused custody.confirmed without required authority token for non-system task. "
                    "event=protocol1_custody_confirmed_missing_authority agent_id=%s task_id=%s origin=%s",
                    self._agent_id,
                    info.task.task_id,
                    origin,
                )
                raise DeliveryRefused("not_holder", task_id=info.task.task_id)

    def _has_terminalization_record(self, task_id: str) -> bool:
        execution_state = getattr(self._task_manager, "execution_state", None)
        records = getattr(execution_state, "terminalization_records", None)
        return isinstance(records, dict) and task_id in records

    def _terminal_task_eligible_for_custody_loss(
        self,
        task_id: str,
        *,
        sequence: Optional[int],
        require_unconfirmed: bool,
        custody_token: Optional[int],
    ) -> bool:
        """Apply ``drop_unconfirmed_protocol1_task``'s guards before archiving a terminal task (F4)."""
        if not self._has_terminalization_record(task_id):
            return False
        return TASK_MANAGER_CUSTODY_PORT.require().can_drop_protocol1_task(
            self._task_manager,
            task_id,
            sequence=sequence,
            require_unconfirmed=require_unconfirmed,
            custody_token=custody_token,
        )

    async def _finish_terminal_task_on_custody_loss(
        self,
        task_id: str,
        *,
        outcome: str,
        sequence: Optional[int] = None,
        require_unconfirmed: bool = True,
        custody_token: Optional[int] = None,
    ) -> bool:
        """Finish local effects and archive a pending terminal task without replying (C02, F4)."""
        eligible = await run_tm_op(
            self._task_manager,
            partial(
                self._terminal_task_eligible_for_custody_loss,
                task_id,
                sequence=sequence,
                require_unconfirmed=require_unconfirmed,
                custody_token=custody_token,
            ),
        )
        if not eligible:
            return False
        if self._on_terminal_custody_lost is not None:
            return bool(await self._invoke_callback(self._on_terminal_custody_lost, task_id, outcome))
        self._logger.info(
            "Finishing remaining local effects and archiving terminal task without sending a reply. "
            "event=protocol1_terminal_custody_outcome agent_id=%s task_id=%s outcome=%s",
            self._agent_id,
            task_id,
            outcome,
        )
        mark = getattr(self._task_manager, "mark_terminal_requester_notified", None)
        if callable(mark):
            await run_tm_op(self._task_manager, partial(mark, task_id, clear_awaiting_custody=True))
        finish = getattr(self._task_manager, "finish_task_terminalization", None)
        if callable(finish):
            await run_tm_op(
                self._task_manager,
                partial(finish, task_id, spaced_pass=False, defer_archive_until_notified=False),
            )
        return True

    async def _apply_confirmed_custody(
        self,
        *,
        task_id: str,
        custody_token: int,
        sequence: int,
        custody_window: dict[str, Any],
        owner_person_id: Optional[str],
        authority_record: Optional[AuthorityTokenRecord],
        deferred_settlements: Optional[list[tuple[PendingCustodyTakeover, str]]] = None,
    ) -> str:
        """Apply confirmation through ``operations_runtime`` with pre-clear finalization and atomic sequence advance (F7/F22)."""

        if self._on_before_confirm is not None:
            staged = await run_tm_op(
                self._task_manager,
                partial(TASK_MANAGER_CUSTODY_PORT.require().confirm_protocol1_custody, self._task_manager),
                task_id,
                custody_token=custody_token,
                sequence=sequence,
                custody_window=custody_window,
                owner_person_id=owner_person_id,
                task_context=authority_record,
                clear_awaiting=False,
                advance_sequence=False,
            )
            if not staged:
                return "stale"
            before_ok = await self._invoke_callback(self._on_before_confirm, task_id)
            if before_ok is False:
                self._record_last_custody_token(task_id, custody_token)
                self._cancel_timer(task_id)
                self._awaiting_meta.pop(task_id, None)
                self._pending_custody.pop(task_id, None)
                self._record_high_water_sequence(task_id, sequence)
                return "dropped"

        applied = await run_tm_op(
            self._task_manager,
            partial(TASK_MANAGER_CUSTODY_PORT.require().confirm_protocol1_custody, self._task_manager),
            task_id,
            custody_token=custody_token,
            sequence=sequence,
            custody_window=custody_window,
            owner_person_id=owner_person_id,
            task_context=authority_record,
            clear_awaiting=True,
            advance_sequence=(self._on_confirmed is None),
        )
        if not applied:
            return "stale"

        self._record_last_custody_token(task_id, custody_token)
        self._dropped_at.pop(task_id, None)
        self._timed_out_meta.pop(task_id, None)
        self._dropped_terminal_reply_meta.pop(task_id, None)
        self._pending_custody.pop(task_id, None)
        settled = self._pop_pending_takeover_for_settlement(task_id, outcome="already_confirmed")
        if settled is not None:
            if deferred_settlements is not None:
                deferred_settlements.append((settled, "already_confirmed"))
            else:
                self._schedule_takeover_settlement(settled, "already_confirmed")
        self._cancel_takeover_task(task_id)
        self._cancel_timer(task_id)
        self._awaiting_meta.pop(task_id, None)

        if self._on_confirmed is not None:
            await self._invoke_callback(self._on_confirmed, task_id)
            await run_tm_op(
                self._task_manager,
                partial(TASK_MANAGER_CUSTODY_PORT.require().advance_protocol1_custody_sequence, self._task_manager),
                task_id,
                sequence=sequence,
            )
        self._record_high_water_sequence(task_id, sequence)
        return "confirmed"

    async def _emit_late_terminal_closing_result(self, task_id: str, custody_token: int) -> bool:
        entry = self._dropped_terminal_reply_meta.get(task_id)
        if entry is None:
            return False
        self._logger.warning(
            "Received late custody.confirmed after awaiting-custody terminal task was archived; "
            "emitting closing terminal response. "
            "event=protocol1_late_terminal_custody_closing_result agent_id=%s task_id=%s "
            "custody_token=%d terminal_state=%s",
            self._agent_id,
            task_id,
            custody_token,
            getattr(entry.terminal_state, "value", str(entry.terminal_state)),
        )
        if self._on_late_terminal_custody_confirmed is not None:
            await self._invoke_callback(
                self._on_late_terminal_custody_confirmed,
                entry.task,
                entry.header,
                entry.meta,
                entry.reason,
                entry.terminal_state,
                custody_token,
            )
            self._dropped_terminal_reply_meta.pop(task_id, None)
            self._timed_out_meta.pop(task_id, None)
            return True
        if entry.reply_target:
            if self._on_compensating_handback is not None:
                await self._on_compensating_handback(
                    task_id, entry.reply_target, entry.reply_id, custody_token
                )
            else:
                await self._on_timeout_handback(task_id, entry.reply_target, entry.reply_id)
            self._dropped_terminal_reply_meta.pop(task_id, None)
            self._timed_out_meta.pop(task_id, None)
            return True
        self._dropped_terminal_reply_meta.pop(task_id, None)
        self._timed_out_meta.pop(task_id, None)
        return False

    async def _emit_compensating_handback(self, task_id: str, custody_token: int) -> None:
        meta = self._timed_out_meta.get(task_id)
        if meta is None:
            return
        reply_target, reply_id = meta
        self._logger.warning(
            "Received late custody.confirmed after local confirmation timeout; emitting compensating not_started handback. "
            "event=protocol1_custody_compensating_handback agent_id=%s task_id=%s custody_token=%d "
            "reply_target=%s reply_id=%s",
            self._agent_id,
            task_id,
            custody_token,
            reply_target,
            reply_id or "-",
        )
        if self._on_compensating_handback is not None:
            await self._on_compensating_handback(task_id, reply_target, reply_id, custody_token)
        else:
            await self._on_timeout_handback(task_id, reply_target, reply_id)

    async def register_awaiting_task(
        self,
        task_id: str,
        *,
        reply_target: str,
        reply_id: str,
        root_task_id: Optional[str] = None,
        parent_task_id: Optional[str] = None,
        origin: str = "delegation",
        initial_delay_seconds: Optional[float] = None,
        admitted_at: Optional[datetime] = None,
        fresh_admission: bool = False,
        arm_timer: bool = True,
    ) -> str:
        """Record an admitted ``awaiting_custody`` task, apply any buffered custody frame, or arm its timer."""

        deferred_settlements: list[tuple[PendingCustodyTakeover, str]] = []
        async with self._task_lock(task_id):
            outcome = await self._register_awaiting_task_locked(
                task_id,
                reply_target=reply_target,
                reply_id=reply_id,
                root_task_id=root_task_id,
                parent_task_id=parent_task_id,
                origin=origin,
                initial_delay_seconds=initial_delay_seconds,
                admitted_at=admitted_at,
                fresh_admission=fresh_admission,
                arm_timer=arm_timer,
                deferred_settlements=deferred_settlements,
            )
        for settled_takeover, settled_outcome in deferred_settlements:
            await self._notify_takeover_settled(settled_takeover, settled_outcome)
        return outcome

    async def register_adopted_awaiting_task_locked(
        self,
        task_id: str,
        *,
        send_recovered_claim: Optional[RecoveredClaimCallback] = None,
        already_ours: bool = False,
    ) -> str:
        """Register an incrementally adopted task while the caller already holds ``_task_lock(task_id)``."""

        info, root_task_id = await self._read_task_info_and_root(task_id, None)
        if info is None:
            return "dropped"
        reply_target, reply_id = _reply_target_from_task_info(info)
        parent_task_id = getattr(info.task, "parent_task_id", None)
        origin = _origin_for_task(info, None)
        outcome = await self._register_awaiting_task_locked(
            task_id,
            reply_target=reply_target,
            reply_id=reply_id,
            root_task_id=root_task_id,
            parent_task_id=parent_task_id,
            origin=origin,
            initial_delay_seconds=self._ack_wait_seconds,
            fresh_admission=False,
            arm_timer=True,
        )
        if outcome == "awaiting" and already_ours and send_recovered_claim is not None:
            await send_recovered_claim(task_id, reply_target, reply_id, parent_task_id)
        return outcome

    async def _register_awaiting_task_locked(
        self,
        task_id: str,
        *,
        reply_target: str,
        reply_id: str,
        root_task_id: Optional[str] = None,
        parent_task_id: Optional[str] = None,
        origin: str = "delegation",
        initial_delay_seconds: Optional[float] = None,
        admitted_at: Optional[datetime] = None,
        fresh_admission: bool = False,
        arm_timer: bool = True,
        deferred_settlements: Optional[list[tuple[PendingCustodyTakeover, str]]] = None,
    ) -> str:
        if self._is_task_stopped is not None and self._is_task_stopped(task_id):
            self._cancel_timer(task_id)
            self._awaiting_meta.pop(task_id, None)
            self._pending_custody.pop(task_id, None)
            return "dropped"
        info, resolved_root = await self._read_task_info_and_root(task_id, None)
        if info is None:
            self._cancel_timer(task_id)
            self._awaiting_meta.pop(task_id, None)
            self._pending_custody.pop(task_id, None)
            return "dropped"
        if not info.protocol1_custody:
            self._cancel_timer(task_id)
            self._awaiting_meta.pop(task_id, None)
            return "ignored"
        if not info.awaiting_custody:
            self._cancel_timer(task_id)
            self._awaiting_meta.pop(task_id, None)
            self._pending_custody.pop(task_id, None)
            self._dropped_at.pop(task_id, None)
            self._timed_out_meta.pop(task_id, None)
            self._dropped_terminal_reply_meta.pop(task_id, None)
            return "confirmed"

        self._dropped_at.pop(task_id, None)
        self._timed_out_meta.pop(task_id, None)
        self._dropped_terminal_reply_meta.pop(task_id, None)
        normalized_root = (
            root_task_id.strip() if isinstance(root_task_id, str) and root_task_id.strip() else None
        ) or resolved_root
        meta = _AwaitingTaskMeta(
            task_id=task_id,
            reply_target=reply_target,
            reply_id=reply_id,
            root_task_id=normalized_root,
            parent_task_id=parent_task_id,
            origin=origin,
        )
        self._awaiting_meta[task_id] = meta

        buffered = self._pending_custody.pop(task_id, None)
        if buffered is not None:
            high_water = self._high_water_sequence.get(task_id, 0)
            min_token = self._min_custody_token.get(task_id, 0)
            if (
                fresh_admission
                or buffered.sequence <= high_water
                or buffered.custody_token < min_token
                or (admitted_at is not None and buffered.received_at < admitted_at)
            ):
                self._record_high_water_sequence(task_id, buffered.sequence)
                self._logger.info(
                    "Discarded stale buffered custody frame during awaiting-task registration. "
                    "event=protocol1_stale_buffered_custody_discarded agent_id=%s task_id=%s "
                    "kind=%s sequence=%d high_water=%d custody_token=%d min_custody_token=%d fresh_admission=%s",
                    self._agent_id,
                    task_id,
                    buffered.kind,
                    buffered.sequence,
                    high_water,
                    buffered.custody_token,
                    min_token,
                    fresh_admission,
                )
                buffered = None

        if buffered is not None:
            if buffered.kind == "moved":
                handled_terminal = await self._finish_terminal_task_on_custody_loss(
                    task_id,
                    outcome=f"custody_moved:{buffered.reason}",
                    sequence=buffered.sequence,
                    require_unconfirmed=False,
                    custody_token=buffered.custody_token,
                )
                dropped = (
                    True
                    if handled_terminal
                    else await run_tm_op(
                        self._task_manager,
                        partial(TASK_MANAGER_CUSTODY_PORT.require().drop_unconfirmed_protocol1_task, self._task_manager),
                        task_id,
                        sequence=buffered.sequence,
                        require_unconfirmed=False,
                        notify_released=False,
                        custody_token=buffered.custody_token,
                    )
                )
                self._cancel_timer(task_id)
                self._awaiting_meta.pop(task_id, None)
                if dropped:
                    self._record_dropped(
                        task_id,
                        sequence=buffered.sequence,
                        min_custody_token=max(2, buffered.custody_token + 1),
                    )
                    await self._invoke_callback(self._on_dropped, task_id, buffered.reason)
                    return "dropped"
                self._record_high_water_sequence(task_id, buffered.sequence)
                return "stale"

            try:
                self._validate_confirmed_authority(
                    info=info,
                    meta=meta,
                    expected_root=normalized_root,
                    authority_record=buffered.authority_record,
                    authority_bound_type=buffered.authority_bound_type,
                    authority_root_task_id=buffered.authority_root_task_id,
                )
            except DeliveryRefused:
                # Never allow an unauthorized pool task to start from a buffered confirmation.
                if arm_timer:
                    self.arm_confirmation_timer(task_id, delay_seconds=initial_delay_seconds)
                return "awaiting"
            return await self._apply_confirmed_custody(
                task_id=task_id,
                custody_token=buffered.custody_token,
                sequence=buffered.sequence,
                custody_window=dict(buffered.custody_window or {}),
                owner_person_id=buffered.owner_person_id,
                authority_record=buffered.authority_record,
                deferred_settlements=deferred_settlements,
            )

        if arm_timer:
            self.arm_confirmation_timer(task_id, delay_seconds=initial_delay_seconds)
        return "awaiting"

    def arm_confirmation_timer(self, task_id: str, *, delay_seconds: Optional[float] = None) -> None:
        """Arm (or replace) the confirmation-wait timeout timer for ``task_id``."""

        self._cancel_timer(task_id)
        if self._closed:
            return
        delay = self._ack_wait_seconds if delay_seconds is None else max(0.0, float(delay_seconds))
        self._awaiting_timers[task_id] = asyncio.create_task(
            self._run_confirmation_timer(task_id, delay),
            name=f"p1_custody_wait_{self._agent_id}_{task_id}",
        )

    def _timeout_retry_delay(self, retry_attempt: int) -> float:
        base = min(self._ack_wait_seconds, DEFAULT_CONFIRMATION_TIMEOUT_RETRY_BASE_SECONDS)
        cap = min(self._ack_wait_seconds, DEFAULT_CONFIRMATION_TIMEOUT_RETRY_MAX_SECONDS)
        return min(cap, base * float(1 << min(max(retry_attempt - 1, 0), 5)))

    async def _run_confirmation_timer(
        self,
        task_id: str,
        delay_seconds: float,
        *,
        retry_attempt: int = 0,
    ) -> None:
        rearm_delay: Optional[float] = None
        next_retry_attempt = retry_attempt
        try:
            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)
            await self._on_confirmation_timeout(task_id)
        except asyncio.CancelledError:
            return
        except Exception:
            next_retry_attempt = retry_attempt + 1
            self._logger.exception(
                "Confirmation-wait timeout handler failed for protocol 1 task. "
                "event=protocol1_custody_timeout_handler_failed agent_id=%s task_id=%s retry_attempt=%d",
                self._agent_id,
                task_id,
                next_retry_attempt,
            )
            # C45: Re-arm a bounded retry if the task is still awaiting_custody so a transient
            # handback enqueue failure never strands the task until process restart.
            if not self._closed:
                try:
                    info = await run_tm_op(self._task_manager, self._task_manager.get_task_info, task_id)
                except asyncio.CancelledError:
                    return
                except Exception:
                    still_awaiting = task_id in self._awaiting_meta
                else:
                    still_awaiting = bool(
                        info is not None
                        and getattr(info, "protocol1_custody", False)
                        and getattr(info, "awaiting_custody", False)
                    )
                if still_awaiting:
                    rearm_delay = self._timeout_retry_delay(next_retry_attempt)
        finally:
            current = asyncio.current_task()
            is_current = self._awaiting_timers.get(task_id) is current
            if is_current:
                self._awaiting_timers.pop(task_id, None)
            if rearm_delay is not None and is_current and not self._closed:
                self._logger.warning(
                    "Re-arming confirmation-wait timeout retry after transient handback failure. "
                    "event=protocol1_custody_timeout_retry_armed agent_id=%s task_id=%s "
                    "retry_attempt=%d delay_seconds=%.3f",
                    self._agent_id,
                    task_id,
                    next_retry_attempt,
                    rearm_delay,
                )
                self._awaiting_timers[task_id] = asyncio.create_task(
                    self._run_confirmation_timer(task_id, rearm_delay, retry_attempt=next_retry_attempt),
                    name=f"p1_custody_wait_{self._agent_id}_{task_id}",
                )

    def _former_holders_for_task(self, task_id: str, info: Any) -> set[str]:
        former_holders: set[str] = set()
        raw_from = getattr(info, "takeover_from_agent_id", None)
        if isinstance(raw_from, str) and raw_from.strip():
            former_holders.add(raw_from.strip())
        pending_takeover = self._pending_takeovers.get(task_id)
        if pending_takeover is not None:
            if pending_takeover.from_holder_agent_id:
                former_holders.add(str(pending_takeover.from_holder_agent_id))
            if pending_takeover.source_owner_agent_id:
                former_holders.add(str(pending_takeover.source_owner_agent_id))
        return former_holders

    async def _confirm_terminal_task_from_custody_row(
        self,
        task_id: str,
        info: Any,
        custody_row: Any,
        *,
        deferred_settlements: list[tuple[PendingCustodyTakeover, str]],
        reason: str,
    ) -> bool:
        """Confirm an unarchived terminal task directly from a ``STATE_CLAIMED`` row held by this agent (C12, C13)."""
        row_token, row_seq, row_window = derive_protocol1_custody_confirmation_from_row(
            info, custody_row
        )
        self._logger.info(
            "Confirming adopted terminal task from team_services_task_custody row held by this agent. "
            "event=protocol1_terminal_custody_confirmed_from_row agent_id=%s task_id=%s custody_token=%d reason=%s",
            self._agent_id,
            task_id,
            row_token,
            reason,
        )
        outcome = await self._apply_confirmed_custody(
            task_id=task_id,
            custody_token=row_token,
            sequence=row_seq,
            custody_window=row_window,
            owner_person_id=None,
            authority_record=None,
            deferred_settlements=deferred_settlements,
        )
        return outcome == "confirmed"

    async def _handle_terminal_confirmation_timeout_locked(
        self,
        task_id: str,
        info: Any,
        *,
        deferred_settlements: list[tuple[PendingCustodyTakeover, str]],
    ) -> bool:
        """Resolve a confirmation timeout for a task with a ``TaskTerminalizationRecord`` by reading custody first (C12)."""
        custody_row = (
            await asyncio.to_thread(self._custody_row_lookup, task_id)
            if self._custody_row_lookup is not None
            else None
        )
        if (
            custody_row is not None
            and custody_row.state == STATE_CLAIMED
            and custody_row.holder_agent_id == self._agent_id
        ):
            return await self._confirm_terminal_task_from_custody_row(
                task_id,
                info,
                custody_row,
                deferred_settlements=deferred_settlements,
                reason=CONFIRMATION_TIMEOUT_REASON,
            )

        if (
            custody_row is not None
            and custody_row.state == STATE_CLAIMED
            and not bool(getattr(custody_row, "stop_requested", False))
            and custody_row.holder_agent_id
            and str(custody_row.holder_agent_id) in self._former_holders_for_task(task_id, info)
        ):
            self._logger.info(
                "Confirmation timed out for an adopted terminal task whose custody is still on the gone former holder; "
                "re-arming wait timer under awaiting_custody_since bound. "
                "event=protocol1_terminal_custody_timeout_still_on_former_holder agent_id=%s task_id=%s former_holder=%s",
                self._agent_id,
                task_id,
                custody_row.holder_agent_id,
            )
            self.arm_confirmation_timer(task_id)
            return False

        existing_record = await run_tm_op(
            self._task_manager,
            lambda: getattr(
                getattr(self._task_manager, "execution_state", None),
                "terminalization_records",
                {},
            ).get(task_id),
        )
        reason_text = (
            getattr(existing_record, "reason", None)
            or "Task failed before custody confirmation arrived."
        )
        meta = self._awaiting_meta.get(task_id)
        if meta is not None:
            reply_target, reply_id = meta.reply_target, meta.reply_id
        else:
            reply_target, reply_id = _reply_target_from_task_info(info)
        handled_terminal = await self._finish_terminal_task_on_custody_loss(
            task_id,
            outcome=CONFIRMATION_TIMEOUT_REASON,
            sequence=None,
            require_unconfirmed=True,
        )
        if not handled_terminal:
            self._awaiting_meta.pop(task_id, None)
            return False
        info_seq = int(getattr(info, "custody_sequence", 0) or 0)
        info_token = int(getattr(info, "custody_token", 0) or 0)
        self.record_terminal_awaiting_custody_archived(
            task_id,
            task=info.task,
            header=info.header,
            meta=info.meta,
            reason=reason_text,
            terminal_state=info.state,
            reply_target=reply_target,
            reply_id=reply_id,
            sequence=info_seq if info_seq > 0 else None,
            custody_token=info_token,
        )
        await self._invoke_callback(self._on_dropped, task_id, CONFIRMATION_TIMEOUT_REASON)
        return True

    async def _on_confirmation_timeout(self, task_id: str) -> bool:
        """Persist/enqueue ``not_started`` handback BEFORE dropping an unconfirmed task (F7/F10/F12)."""

        deferred_settlements: list[tuple[PendingCustodyTakeover, str]] = []
        result = False
        async with self._task_lock(task_id):
            info = await run_tm_op(self._task_manager, self._task_manager.get_task_info, task_id)
            if info is None or not getattr(info, "protocol1_custody", False) or not getattr(info, "awaiting_custody", False):
                self._awaiting_meta.pop(task_id, None)
                return False
            info_seq = int(getattr(info, "custody_sequence", 0) or 0)
            info_token = int(getattr(info, "custody_token", 0) or 0)
            meta = self._awaiting_meta.get(task_id)
            if meta is not None:
                reply_target, reply_id = meta.reply_target, meta.reply_id
            else:
                reply_target, reply_id = _reply_target_from_task_info(info)

            if await run_tm_op(self._task_manager, self._has_terminalization_record, task_id):
                result = await self._handle_terminal_confirmation_timeout_locked(
                    task_id,
                    info,
                    deferred_settlements=deferred_settlements,
                )
            else:
                self._logger.warning(
                    "Protocol 1 task confirmation timed out before custody.confirmed; handing back not_started and dropping. "
                    "event=protocol1_custody_confirmation_timeout agent_id=%s task_id=%s reply_target=%s "
                    "reply_id=%s ack_wait_seconds=%.2f",
                    self._agent_id,
                    task_id,
                    reply_target,
                    reply_id or "-",
                    self._ack_wait_seconds,
                )
                # F10 (FA-1/CON-6): Persist/enqueue task.handback BEFORE dropping the local task so a
                # failure or crash before durable handback enqueue leaves the task recoverable on restart.
                await self._on_timeout_handback(task_id, reply_target, reply_id)

                dropped = await run_tm_op(
                    self._task_manager,
                    partial(TASK_MANAGER_CUSTODY_PORT.require().drop_unconfirmed_protocol1_task, self._task_manager),
                    task_id,
                    sequence=None,
                    require_unconfirmed=True,
                    notify_released=False,
                )
                if not dropped:
                    self._awaiting_meta.pop(task_id, None)
                    return False

                self._cancel_timer(task_id)
                self._awaiting_meta.pop(task_id, None)
                self._record_dropped(
                    task_id,
                    sequence=info_seq if info_seq > 0 else None,
                    min_custody_token=max(2, info_token + 1),
                )
                self._record_timed_out_meta(task_id, reply_target, reply_id)
                await self._invoke_callback(self._on_dropped, task_id, CONFIRMATION_TIMEOUT_REASON)
                result = True

        for settled_takeover, settled_outcome in deferred_settlements:
            await self._notify_takeover_settled(settled_takeover, settled_outcome)
        return result

    async def handle_custody_confirmed(
        self,
        decoded: DecodedCustodyConfirmed,
        verified: VerifiedFrame,
        *,
        host_connection_class: str,
        person_resolver: Optional[Callable[[str], Optional[str]]] = None,
    ) -> str:
        """Apply (or buffer) a verified ``custody.confirmed`` frame from ``team_services``."""

        validate_custody_window_for_connection_class(
            decoded.custody_window,
            connection_class=host_connection_class,
        )
        window_guard = getattr(self, "_custody_window_guard", None)
        if window_guard is not None:
            window_guard.on_custody_confirmed(
                task_id=decoded.task_id,
                custody_token=decoded.custody_token,
                sequence=decoded.sequence,
                custody_window=decoded.custody_window,
            )
        remote_decider = getattr(self, "_remote_access_decider", None)
        if decoded.access_list is not None and remote_decider is not None:
            auth_token = verified.authority.token if verified.authority is not None else None
            expected_root = (
                str(auth_token.bound_to.id)
                if auth_token is not None and getattr(auth_token.bound_to, "type", None) == "root_task"
                else None
            )
            raw_person = getattr(auth_token, "person", None) if auth_token is not None else None
            expected_person = str(raw_person).strip() if isinstance(raw_person, str) and raw_person.strip() else None
            is_system = auth_token is not None and expected_person is None and bool(getattr(auth_token, "schedule_id", None))
            remote_decider.install_task_access_list(
                decoded.access_list,
                expected_holder=self._agent_id,
                expected_task_id=decoded.task_id,
                expected_root_task_id=expected_root,
                expected_person_ref=expected_person,
                is_system_work=is_system,
                at_prefix="/body/access_list",
            )
        owner_person_id: Optional[str] = None
        authority_bound_type: Optional[str] = None
        authority_root_task_id: Optional[str] = None
        if verified.authority is not None:
            bound = verified.authority.token.bound_to
            authority_bound_type = str(bound.type)
            authority_root_task_id = str(bound.id)
            person_ref = verified.authority.token.person
            if person_ref and person_resolver is not None:
                owner_person_id = person_resolver(str(person_ref))
                if not owner_person_id:
                    self._logger.warning(
                        "Refused custody.confirmed whose authority person_ref is unknown to this team. "
                        "event=protocol1_custody_confirmed_unknown_person agent_id=%s task_id=%s person_ref=%s",
                        self._agent_id,
                        decoded.task_id,
                        person_ref,
                    )
                    raise DeliveryRefused("task_unknown", task_id=decoded.task_id)

        deferred_settlements: list[tuple[PendingCustodyTakeover, str]] = []
        async with self._task_lock(decoded.task_id):
            high_water = self._high_water_sequence.get(decoded.task_id, 0)
            if decoded.sequence <= high_water:
                return "stale"
            min_token = self._min_custody_token.get(decoded.task_id, 0)
            if decoded.custody_token < min_token:
                if decoded.task_id in self._dropped_terminal_reply_meta:
                    await self._emit_late_terminal_closing_result(
                        decoded.task_id, decoded.custody_token
                    )
                elif decoded.task_id in self._timed_out_meta:
                    await self._emit_compensating_handback(decoded.task_id, decoded.custody_token)
                self._record_high_water_sequence(decoded.task_id, decoded.sequence)
                self._record_min_custody_token(decoded.task_id, max(min_token, decoded.custody_token + 1))
                self._logger.info(
                    "Discarded late custody.confirmed whose custody_token is below the post-drop floor. "
                    "event=protocol1_stale_custody_token_discarded agent_id=%s task_id=%s "
                    "kind=custody.confirmed custody_token=%d min_custody_token=%d sequence=%d",
                    self._agent_id,
                    decoded.task_id,
                    decoded.custody_token,
                    min_token,
                    decoded.sequence,
                )
                return "stale"

            meta = self._awaiting_meta.get(decoded.task_id)
            info, expected_root = await self._read_task_info_and_root(decoded.task_id, meta)
            if info is None:
                if decoded.task_id not in self._dropped_at:
                    pop_fn = getattr(
                        self._task_manager,
                        "pop_timed_out_awaiting_custody_archive",
                        None,
                    )
                    if callable(pop_fn):
                        archived_meta = await run_tm_op(
                            self._task_manager, pop_fn, decoded.task_id
                        )
                        if archived_meta is not None:
                            self.record_terminal_awaiting_custody_archived(
                                archived_meta.task_id,
                                task=archived_meta.task,
                                header=archived_meta.header,
                                meta=archived_meta.meta,
                                reason=archived_meta.reason,
                                terminal_state=archived_meta.terminal_state,
                                sequence=archived_meta.sequence,
                                custody_token=archived_meta.custody_token,
                            )
                if decoded.task_id in self._dropped_at:
                    if decoded.task_id in self._dropped_terminal_reply_meta:
                        await self._emit_late_terminal_closing_result(
                            decoded.task_id, decoded.custody_token
                        )
                    elif decoded.task_id in self._timed_out_meta:
                        await self._emit_compensating_handback(decoded.task_id, decoded.custody_token)
                    self._record_high_water_sequence(decoded.task_id, decoded.sequence)
                    self._record_min_custody_token(decoded.task_id, max(2, decoded.custody_token + 1))
                    self._logger.info(
                        "Discarded late custody.confirmed for a task already dropped on this worker. "
                        "event=protocol1_late_custody_confirmed_discarded_after_drop agent_id=%s "
                        "task_id=%s sequence=%d custody_token=%d",
                        self._agent_id,
                        decoded.task_id,
                        decoded.sequence,
                        decoded.custody_token,
                    )
                    return "stale"
                self._buffer_event(
                    _BufferedCustodyEvent(
                        kind="confirmed",
                        task_id=decoded.task_id,
                        custody_token=decoded.custody_token,
                        sequence=decoded.sequence,
                        reason=decoded.reason,
                        custody_window=dict(decoded.custody_window),
                        authority_record=decoded.authority_token_record,
                        authority_root_task_id=authority_root_task_id,
                        authority_bound_type=authority_bound_type,
                        owner_person_id=owner_person_id,
                        received_at=self._clock(),
                    )
                )
                return "buffered"

            if decoded.task_id in self._dropped_terminal_reply_meta:
                await self._emit_late_terminal_closing_result(
                    decoded.task_id, decoded.custody_token
                )
                self._record_high_water_sequence(decoded.task_id, decoded.sequence)
                self._record_min_custody_token(decoded.task_id, max(2, decoded.custody_token + 1))
                return "stale"

            if not info.protocol1_custody:
                self._logger.warning(
                    "Ignored custody.confirmed for non-protocol-1 local task. "
                    "event=protocol1_custody_confirmed_legacy_ignored agent_id=%s task_id=%s",
                    self._agent_id,
                    decoded.task_id,
                )
                return "ignored"

            self._validate_confirmed_authority(
                info=info,
                meta=meta,
                expected_root=expected_root,
                authority_record=decoded.authority_token_record,
                authority_bound_type=authority_bound_type,
                authority_root_task_id=authority_root_task_id,
            )
            outcome = await self._apply_confirmed_custody(
                task_id=decoded.task_id,
                custody_token=decoded.custody_token,
                sequence=decoded.sequence,
                custody_window=dict(decoded.custody_window),
                owner_person_id=owner_person_id,
                authority_record=decoded.authority_token_record,
                deferred_settlements=deferred_settlements,
            )
        for settled_takeover, settled_outcome in deferred_settlements:
            await self._notify_takeover_settled(settled_takeover, settled_outcome)
        return outcome

    async def handle_custody_moved(self, decoded: DecodedCustodyMoved) -> str:
        """Apply (or buffer) a verified ``custody.moved`` frame from ``team_services``."""

        window_guard = getattr(self, "_custody_window_guard", None)
        if window_guard is not None:
            window_guard.on_custody_moved(
                task_id=decoded.task_id,
                sequence=decoded.sequence,
            )

        settled_takeover: Optional[PendingCustodyTakeover] = None
        async with self._task_lock(decoded.task_id):
            high_water = self._high_water_sequence.get(decoded.task_id, 0)
            if decoded.sequence <= high_water:
                return "stale"
            min_token = self._min_custody_token.get(decoded.task_id, 0)
            if decoded.custody_token < min_token:
                self._record_high_water_sequence(decoded.task_id, decoded.sequence)
                self._logger.info(
                    "Discarded late custody.moved whose custody_token is below the post-drop floor. "
                    "event=protocol1_stale_custody_token_discarded agent_id=%s task_id=%s "
                    "kind=custody.moved custody_token=%d min_custody_token=%d sequence=%d reason=%s",
                    self._agent_id,
                    decoded.task_id,
                    decoded.custody_token,
                    min_token,
                    decoded.sequence,
                    decoded.reason,
                )
                return "stale"

            info = await run_tm_op(self._task_manager, self._task_manager.get_task_info, decoded.task_id)
            if info is None:
                if decoded.task_id in self._dropped_at:
                    self._record_high_water_sequence(decoded.task_id, decoded.sequence)
                    self._record_min_custody_token(decoded.task_id, max(2, decoded.custody_token + 1))
                    self._logger.info(
                        "Discarded late custody.moved for a task already dropped on this worker. "
                        "event=protocol1_late_custody_moved_discarded_after_drop agent_id=%s "
                        "task_id=%s sequence=%d reason=%s",
                        self._agent_id,
                        decoded.task_id,
                        decoded.sequence,
                        decoded.reason,
                    )
                    return "stale"
                self._buffer_event(
                    _BufferedCustodyEvent(
                        kind="moved",
                        task_id=decoded.task_id,
                        custody_token=decoded.custody_token,
                        sequence=decoded.sequence,
                        reason=decoded.reason,
                        custody_window=None,
                        authority_record=None,
                        authority_root_task_id=None,
                        authority_bound_type=None,
                        owner_person_id=None,
                        received_at=self._clock(),
                    )
                )
                return "buffered"

            if not info.protocol1_custody:
                return "ignored"

            was_confirmed = not bool(getattr(info, "awaiting_custody", False))
            should_notify_released = decoded.reason in CUSTODY_MOVED_STOP_DELEGATED_REASONS
            handled_terminal = await self._finish_terminal_task_on_custody_loss(
                decoded.task_id,
                outcome=f"custody_moved:{decoded.reason}",
                sequence=decoded.sequence,
                require_unconfirmed=False,
                custody_token=decoded.custody_token,
            )
            dropped = (
                True
                if handled_terminal
                else await run_tm_op(
                    self._task_manager,
                    partial(TASK_MANAGER_CUSTODY_PORT.require().drop_unconfirmed_protocol1_task, self._task_manager),
                    decoded.task_id,
                    sequence=decoded.sequence,
                    require_unconfirmed=False,
                    notify_released=should_notify_released,
                    custody_token=decoded.custody_token,
                    release_reason=decoded.reason,
                )
            )
            if not dropped:
                return "stale"

            self._cancel_timer(decoded.task_id)
            self._cancel_takeover_task(decoded.task_id)
            settled_takeover = self._pop_pending_takeover_for_settlement(decoded.task_id, outcome="dropped")
            self._awaiting_meta.pop(decoded.task_id, None)
            self._timed_out_meta.pop(decoded.task_id, None)
            self._record_dropped(
                decoded.task_id,
                sequence=decoded.sequence,
                min_custody_token=max(2, decoded.custody_token + 1),
            )
            if was_confirmed and self._on_confirmed_released is not None:
                await self._invoke_callback(self._on_confirmed_released, decoded.task_id, decoded.reason)
            await self._invoke_callback(self._on_dropped, decoded.task_id, decoded.reason)
        if settled_takeover is not None:
            await self._notify_takeover_settled(settled_takeover, "dropped")
        return "dropped"

    async def _drop_adopted_task(self, task_id: str, *, reason: str) -> bool:
        """Drop a pending takeover task cleanly without sending any result or error.

        Drops the task from ``TaskManager`` and releases ``_task_lock(task_id)`` BEFORE awaiting
        takeover settlement so ``handle_takeover_settled`` -> ``rearm_awaiting_tasks_on_startup``
        cannot self-deadlock on ``_task_lock(task_id)`` (CON-1).
        """

        settled_takeover: Optional[PendingCustodyTakeover] = None
        async with self._task_lock(task_id):
            settled_takeover = self._pop_pending_takeover_for_settlement(task_id, outcome="dropped")
            self._cancel_timer(task_id)
            self._awaiting_meta.pop(task_id, None)
            handled_terminal = await self._finish_terminal_task_on_custody_loss(
                task_id,
                outcome=reason,
                sequence=None,
                require_unconfirmed=True,
            )
            dropped = (
                True
                if handled_terminal
                else await run_tm_op(
                    self._task_manager,
                    partial(TASK_MANAGER_CUSTODY_PORT.require().drop_unconfirmed_protocol1_task, self._task_manager),
                    task_id,
                    sequence=None,
                    require_unconfirmed=True,
                    notify_released=False,
                )
            )
            if dropped:
                self._record_dropped(task_id)
                await self._invoke_callback(self._on_dropped, task_id, reason)
        if settled_takeover is not None:
            await self._notify_takeover_settled(settled_takeover, "dropped")
        return bool(dropped)

    async def _is_still_awaiting_custody(self, task_id: str) -> bool:
        info = await run_tm_op(self._task_manager, self._task_manager.get_task_info, task_id)
        return bool(
            info is not None
            and getattr(info, "protocol1_custody", False)
            and getattr(info, "awaiting_custody", False)
        )

    @staticmethod
    def _transient_backoff(attempt: int) -> float:
        return min(
            DEFAULT_TAKEOVER_RETRY_MAX_SECONDS,
            DEFAULT_TAKEOVER_RETRY_BASE_SECONDS * float(1 << min(attempt, 5)),
        )

    async def _check_custody_row_settled(
        self,
        takeover: PendingCustodyTakeover,
        *,
        lookup_custody_row: Optional[CustodyRowLookup],
    ) -> Optional[tuple[str, Optional[TeamTaskCustodyRecord]]]:
        """Inspect ``team_services_task_custody`` for a definitive settlement.

        Returns ``("already_ours", row)``, ``("settled_elsewhere", row)``, ``("same_holder", row)``,
        or ``None`` when no lookup is available or the row was not found.
        """

        if lookup_custody_row is None:
            return None
        row = await asyncio.to_thread(lookup_custody_row, takeover.task_id)
        if row is None:
            return None
        if (
            row.state in TERMINAL_CUSTODY_STATES
            or bool(getattr(row, "stop_requested", False))
            or row.state in {STATE_HANDED_BACK, STATE_QUEUED}
        ):
            return "settled_elsewhere", row
        if row.state == STATE_CLAIMED:
            if row.holder_agent_id == self._agent_id:
                return "already_ours", row
            if row.holder_agent_id == takeover.from_holder_agent_id:
                return "same_holder", row
            if row.holder_agent_id:
                return "settled_elsewhere", row
        return None

    async def _complete_approved_takeover(
        self,
        takeover: PendingCustodyTakeover,
        *,
        new_custody_token: int,
        already_ours: bool,
        adopt_on_approved: Optional[AdoptOnApprovedCallback],
        transient_retry_attempt: int,
    ) -> tuple[str, Optional[float], PendingCustodyTakeover]:
        """Finalize an approved takeover: hand back if draining, incrementally adopt if pre-adoption, else arm timer."""

        task_id = takeover.task_id
        self._approved_unsettled_takeover_task_ids.add(task_id)
        if takeover.source_owner_agent_id is not None:
            allow_while_draining = False
            if self._draining_now():
                # C44 / C46 (Probes N, N2a, N2b): team_services already moved custody to us; NEVER drop custody silently!
                # Hand back custody with the new token (or adopt if an edge-bound lead request).
                if self._on_adopted_task_draining is not None:
                    try:
                        drain_action = await self._invoke_callback(
                            self._on_adopted_task_draining,
                            takeover,
                            new_custody_token,
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        delay = self._transient_backoff(transient_retry_attempt)
                        self._logger.warning(
                            "Failed handing back approved takeover custody during contract drain; retrying (C44). "
                            "event=protocol1_takeover_drain_handback_retry agent_id=%s task_id=%s "
                            "custody_token=%d delay_seconds=%.2f error=%s",
                            self._agent_id,
                            task_id,
                            new_custody_token,
                            delay,
                            exc,
                        )
                        return "retry_transient", delay, takeover
                    if drain_action == "adopt":
                        allow_while_draining = True
                    else:
                        await self._finish_pending_takeover(
                            task_id,
                            outcome="contract_drain",
                            takeover=takeover,
                            notify_settlement=False,
                        )
                        self._approved_unsettled_takeover_task_ids.discard(task_id)
                        return "dropped", None, takeover
                else:
                    # Fallback when no drain callback is wired (lightweight unit test): adopt so drain can hand back.
                    allow_while_draining = True
            if adopt_on_approved is None:
                delay = self._transient_backoff(transient_retry_attempt)
                self._logger.warning(
                    "team_services approved pre-adoption takeover but no adopt_on_approved callback was supplied; "
                    "retrying. event=protocol1_takeover_adopt_retry agent_id=%s task_id=%s source_owner=%s",
                    self._agent_id,
                    task_id,
                    takeover.source_owner_agent_id,
                )
                return "retry_transient", delay, takeover
            try:
                adopt_status = await adopt_on_approved(
                    takeover,
                    new_custody_token,
                    already_ours,
                    allow_while_draining=allow_while_draining,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                delay = self._transient_backoff(transient_retry_attempt)
                self._logger.warning(
                    "Incremental snapshot adoption after custody.decide approval failed transiently; "
                    "retrying without losing custody. event=protocol1_takeover_adopt_retry "
                    "agent_id=%s task_id=%s source_owner=%s attempt=%d delay_seconds=%.2f error=%s",
                    self._agent_id,
                    task_id,
                    takeover.source_owner_agent_id,
                    transient_retry_attempt + 1,
                    delay,
                    exc,
                )
                return "retry_transient", delay, takeover
            if adopt_status == "draining":
                # Race (Probe N2b): contract drain began inside adopt_on_approved after custody moved to us;
                # retry immediately (0s delay) while keeping task_id protected in _approved_unsettled_takeover_task_ids
                # so the drain-handback branch above runs with new_custody_token instead of stranding custody!
                return "retry_transient", 0.0, takeover
            if adopt_status == "gone":
                self._logger.warning(
                    "team_services approved custody takeover, but saved task was already gone from the former "
                    "holder's runtime snapshot; handing back/closing custody so the requester is not stranded (C38). "
                    "event=protocol1_takeover_saved_task_gone agent_id=%s task_id=%s from_holder=%s "
                    "source_owner=%s custody_token=%d",
                    self._agent_id,
                    task_id,
                    takeover.from_holder_agent_id,
                    takeover.source_owner_agent_id,
                    new_custody_token,
                )
                if self._on_adopted_task_gone is not None:
                    try:
                        await self._invoke_callback(self._on_adopted_task_gone, takeover, new_custody_token)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        delay = self._transient_backoff(transient_retry_attempt)
                        self._logger.warning(
                            "Failed to hand back custody for gone saved task after takeover approval; retrying. "
                            "event=protocol1_takeover_gone_handback_retry agent_id=%s task_id=%s "
                            "from_holder=%s delay_seconds=%.2f error=%s",
                            self._agent_id,
                            task_id,
                            takeover.from_holder_agent_id,
                            delay,
                            exc,
                        )
                        return "retry_transient", delay, takeover
                await self._finish_pending_takeover(task_id, outcome="gone", takeover=takeover)
                self._approved_unsettled_takeover_task_ids.discard(task_id)
                return "dropped", None, takeover
            self._logger.info(
                "team_services approved gone-holder custody takeover and task was incrementally adopted. "
                "event=protocol1_takeover_approved agent_id=%s task_id=%s from_holder=%s "
                "source_owner=%s custody_token=%d already_ours=%s",
                self._agent_id,
                task_id,
                takeover.from_holder_agent_id,
                takeover.source_owner_agent_id,
                new_custody_token,
                already_ours,
            )
            await self._finish_pending_takeover(task_id, outcome="adopted", takeover=takeover)
            self._approved_unsettled_takeover_task_ids.discard(task_id)
            return "ok", None, takeover

        await self._finish_pending_takeover(task_id, outcome="adopted", takeover=takeover)
        if await self._is_still_awaiting_custody(task_id):
            self.arm_confirmation_timer(task_id)
        self._logger.info(
            "team_services approved gone-holder custody takeover via custody.decide. "
            "event=protocol1_takeover_approved agent_id=%s task_id=%s from_holder=%s custody_token=%d already_ours=%s",
            self._agent_id,
            task_id,
            takeover.from_holder_agent_id,
            new_custody_token,
            already_ours,
        )
        self._approved_unsettled_takeover_task_ids.discard(task_id)
        return "ok", None, takeover

    async def _drop_pending_takeover(
        self,
        takeover: PendingCustodyTakeover,
        *,
        reason: str,
    ) -> None:
        if takeover.source_owner_agent_id is not None:
            await self._finish_pending_takeover(takeover.task_id, outcome="dropped", takeover=takeover)
            return
        await self._drop_adopted_task(takeover.task_id, reason=reason)

    async def run_custody_takeover_once(
        self,
        takeover: PendingCustodyTakeover,
        *,
        send_custody_decide: CustodyDecideCallback,
        lookup_custody_row: Optional[CustodyRowLookup] = None,
        adopt_on_approved: Optional[AdoptOnApprovedCallback] = None,
        window_retry_attempt: int = 0,
        transient_retry_attempt: int = 0,
        stale_retry_attempt: int = 0,
        should_log_refusal: Optional[Callable[[tuple[str, str]], bool]] = None,
    ) -> tuple[str, Optional[float], PendingCustodyTakeover]:
        """Execute one ``custody.decide`` attempt for a gone-holder takeover (A4, C30, C33, C41, C44, Lead Ruling #22).

        Zero silent work loss: NEVER deletes work on transient errors, repeated
        ``custody_window_open``, or any refusal while ``team_services_task_custody`` still names
        the former holder (or is missing during a transient race). Deletes/drops ONLY on
        ``request_closed`` or an authoritative custody row proving the task is terminal,
        stopping, handed back, queued, or claimed by another agent.

        Returns ``(status, retry_delay_seconds, next_takeover)`` where status is one of:
        ``"ok"``, ``"already_confirmed"``, ``"retry_window"``, ``"retry_transient"``,
        ``"retry_stale"``, or ``"dropped"``.
        """

        task_id = takeover.task_id
        if self._closed:
            await self._finish_pending_takeover(
                task_id, outcome="closed", takeover=takeover, notify_settlement=False
            )
            return "already_confirmed", None, takeover
        if self._draining_now() and takeover.source_owner_agent_id is not None:
            # Before cancelling for drain, check if custody already moved to us on a prior attempt (C44).
            if lookup_custody_row is not None:
                pre_settled = await self._check_custody_row_settled(
                    takeover, lookup_custody_row=lookup_custody_row
                )
                if pre_settled is not None and pre_settled[0] == "already_ours":
                    pre_row = pre_settled[1]
                    new_tok = (
                        int(pre_row.custody_token)
                        if pre_row is not None and pre_row.custody_token >= 1
                        else takeover.seen_custody_token
                    )
                    self._uncertain_decide_task_ids.discard(task_id)
                    return await self._complete_approved_takeover(
                        takeover,
                        new_custody_token=new_tok,
                        already_ours=True,
                        adopt_on_approved=adopt_on_approved,
                        transient_retry_attempt=transient_retry_attempt,
                    )
                if pre_settled is not None:
                    self._uncertain_decide_task_ids.discard(task_id)
            else:
                self._uncertain_decide_task_ids.discard(task_id)
            self._uncertain_decide_task_ids.discard(task_id)
            await self._finish_pending_takeover(
                task_id, outcome="contract_drain", takeover=takeover, notify_settlement=False
            )
            self._logger.info(
                "Skipped pending pre-adoption takeover because agent is draining for another contract. "
                "event=protocol1_takeover_cancelled_for_drain agent_id=%s task_id=%s source_owner=%s",
                self._agent_id,
                task_id,
                takeover.source_owner_agent_id,
            )
            return "dropped", None, takeover

        if takeover.source_owner_agent_id is None:
            if not await self._is_still_awaiting_custody(task_id):
                await self._finish_pending_takeover(task_id, outcome="already_confirmed", takeover=takeover)
                return "already_confirmed", None, takeover
        else:
            existing_info = await run_tm_op(self._task_manager, self._task_manager.get_task_info, task_id)
            if existing_info is not None:
                if (
                    not getattr(existing_info, "awaiting_custody", False)
                    and not getattr(existing_info, "needs_takeover_transition", False)
                ):
                    await self._finish_pending_takeover(task_id, outcome="already_confirmed", takeover=takeover)
                    return "already_confirmed", None, takeover
                if getattr(existing_info, "needs_takeover_transition", False):
                    # C38 Probe L: DB adoption committed on an earlier attempt, but post-commit
                    # transitions raised before completing; finish adoption idempotently!
                    tok = int(getattr(existing_info, "custody_token", None) or takeover.seen_custody_token)
                    return await self._complete_approved_takeover(
                        takeover,
                        new_custody_token=max(1, tok),
                        already_ours=True,
                        adopt_on_approved=adopt_on_approved,
                        transient_retry_attempt=transient_retry_attempt,
                    )
                # C41 Probe U: Task is already in memory with awaiting_custody=True after a post-transition
                # failure (e.g. register_adopted_awaiting_task_locked failed once). Keep source_owner_agent_id
                # intact so settlement still fires when this takeover finishes!
                if lookup_custody_row is not None:
                    pre_settled = await self._check_custody_row_settled(
                        takeover, lookup_custody_row=lookup_custody_row
                    )
                    if pre_settled is not None:
                        pre_kind, pre_row = pre_settled
                        if pre_kind == "already_ours":
                            new_tok = (
                                int(pre_row.custody_token)
                                if pre_row is not None and pre_row.custody_token >= 1
                                else int(getattr(existing_info, "custody_token", None) or takeover.seen_custody_token)
                            )
                            self._uncertain_decide_task_ids.discard(task_id)
                            return await self._complete_approved_takeover(
                                takeover,
                                new_custody_token=max(1, new_tok),
                                already_ours=True,
                                adopt_on_approved=adopt_on_approved,
                                transient_retry_attempt=transient_retry_attempt,
                            )
                        if pre_kind == "settled_elsewhere":
                            self._uncertain_decide_task_ids.discard(task_id)
                            await self._drop_adopted_task(task_id, reason="settled_elsewhere")
                            return "dropped", None, takeover
                        self._uncertain_decide_task_ids.discard(task_id)
            elif lookup_custody_row is not None:
                pre_settled = await self._check_custody_row_settled(
                    takeover, lookup_custody_row=lookup_custody_row
                )
                if pre_settled is not None:
                    pre_kind, pre_row = pre_settled
                    if pre_kind == "already_ours":
                        new_tok = int(pre_row.custody_token) if pre_row is not None and pre_row.custody_token >= 1 else takeover.seen_custody_token
                        self._uncertain_decide_task_ids.discard(task_id)
                        return await self._complete_approved_takeover(
                            takeover,
                            new_custody_token=new_tok,
                            already_ours=True,
                            adopt_on_approved=adopt_on_approved,
                            transient_retry_attempt=transient_retry_attempt,
                        )
                    if pre_kind == "settled_elsewhere":
                        self._uncertain_decide_task_ids.discard(task_id)
                        self._logger.info(
                            "Pre-adoption takeover skipped because team_services custody already settled elsewhere. "
                            "event=protocol1_takeover_refused agent_id=%s task_id=%s from_holder=%s "
                            "authoritative_state=%s authoritative_holder=%s",
                            self._agent_id,
                            task_id,
                            takeover.from_holder_agent_id,
                            pre_row.state if pre_row is not None else "-",
                            (pre_row.holder_agent_id or "-") if pre_row is not None else "-",
                        )
                        await self._drop_pending_takeover(takeover, reason="settled_elsewhere")
                        return "dropped", None, takeover
                    self._uncertain_decide_task_ids.discard(task_id)

        attempt_index = transient_retry_attempt + stale_retry_attempt
        # C46: Keep task_id protected from cancel_pending_takeovers across the ENTIRE attempt —
        # from sending custody.decide through post-answer settlement (hand-back, adoption, or drop).
        self._in_flight_decide_task_ids.add(task_id)
        try:
            try:
                reply = await send_custody_decide(task_id, takeover.seen_custody_token)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self._draining_now() and takeover.source_owner_agent_id is not None:
                    # If the RPC timed out after team_services committed ok while draining, check custody row!
                    if lookup_custody_row is not None:
                        post_settled = await self._check_custody_row_settled(
                            takeover, lookup_custody_row=lookup_custody_row
                        )
                        if post_settled is not None and post_settled[0] == "already_ours":
                            post_row = post_settled[1]
                            new_tok = (
                                int(post_row.custody_token)
                                if post_row is not None and post_row.custody_token >= 1
                                else takeover.seen_custody_token
                            )
                            return await self._complete_approved_takeover(
                                takeover,
                                new_custody_token=new_tok,
                                already_ours=True,
                                adopt_on_approved=adopt_on_approved,
                                transient_retry_attempt=attempt_index,
                            )
                    self._uncertain_decide_task_ids.discard(task_id)
                    await self._finish_pending_takeover(
                        task_id, outcome="contract_drain", takeover=takeover, notify_settlement=False
                    )
                    return "dropped", None, takeover
                # C51: custody.decide failed without a definite reply; team_services may have
                # committed the reassignment before the timeout/disconnect. Keep task_id protected
                # from drain cancellation until the next attempt reads the authoritative custody row.
                self._uncertain_decide_task_ids.add(task_id)
                delay = self._transient_backoff(attempt_index)
                sig = ("exception", type(exc).__name__)
                if should_log_refusal is None or should_log_refusal(sig):
                    self._logger.warning(
                        "Transient custody.decide error during gone-holder takeover; keeping saved work intact and retrying. "
                        "event=protocol1_takeover_retry_transient agent_id=%s task_id=%s attempt=%d delay_seconds=%.2f error=%s",
                        self._agent_id,
                        task_id,
                        attempt_index + 1,
                        delay,
                        exc,
                    )
                return "retry_transient", delay, takeover

            # Definite reply received from team_services; answer is no longer uncertain.
            self._uncertain_decide_task_ids.discard(task_id)
            outcome = str(reply.get("outcome") or "")
            message = str(reply.get("message") or "-")
            if outcome == "ok":
                raw_tok = reply.get("custody_token")
                new_tok = int(raw_tok) if isinstance(raw_tok, int) and not isinstance(raw_tok, bool) and raw_tok >= 1 else takeover.seen_custody_token
                return await self._complete_approved_takeover(
                    takeover,
                    new_custody_token=new_tok,
                    already_ours=False,
                    adopt_on_approved=adopt_on_approved,
                    transient_retry_attempt=attempt_index,
                )

            if outcome == "custody_window_open":
                if self._draining_now() and takeover.source_owner_agent_id is not None:
                    await self._finish_pending_takeover(
                        task_id, outcome="contract_drain", takeover=takeover, notify_settlement=False
                    )
                    return "dropped", None, takeover
                now = self._clock()
                if now.tzinfo is None:
                    now = now.replace(tzinfo=timezone.utc)
                raw_ends = reply.get("window_ends_at")
                delay = DEFAULT_TAKEOVER_RETRY_MAX_SECONDS
                if isinstance(raw_ends, str) and raw_ends.strip():
                    try:
                        ends_at = parse_timestamp(raw_ends)
                        delay = min(
                            DEFAULT_TAKEOVER_WINDOW_RETRY_MAX_SECONDS,
                            max(0.05, (ends_at - now).total_seconds() + 0.1),
                        )
                    except ValueError:
                        delay = DEFAULT_TAKEOVER_RETRY_MAX_SECONDS
                self._logger.info(
                    "Former holder's custody window is still open; leaving saved work intact and scheduling custody.decide retry. "
                    "event=protocol1_takeover_window_open agent_id=%s task_id=%s from_holder=%s "
                    "window_ends_at=%s delay_seconds=%.2f attempt=%d",
                    self._agent_id,
                    task_id,
                    takeover.from_holder_agent_id,
                    raw_ends or "-",
                    delay,
                    window_retry_attempt + 1,
                )
                return "retry_window", delay, takeover

            if outcome == "request_closed":
                self._logger.warning(
                    "team_services reported task is closed; dropping pending takeover without sending a result. "
                    "event=protocol1_takeover_refused agent_id=%s task_id=%s from_holder=%s outcome=%s message=%s",
                    self._agent_id,
                    task_id,
                    takeover.from_holder_agent_id,
                    outcome,
                    message,
                )
                await self._drop_pending_takeover(takeover, reason=outcome)
                return "dropped", None, takeover

            settled = await self._check_custody_row_settled(takeover, lookup_custody_row=lookup_custody_row)
            if settled is not None:
                state_kind, row = settled
                if state_kind == "already_ours":
                    new_tok = int(row.custody_token) if row is not None and row.custody_token >= 1 else takeover.seen_custody_token
                    return await self._complete_approved_takeover(
                        takeover,
                        new_custody_token=new_tok,
                        already_ours=True,
                        adopt_on_approved=adopt_on_approved,
                        transient_retry_attempt=attempt_index,
                    )
                if state_kind == "settled_elsewhere":
                    self._logger.warning(
                        "Task custody settled elsewhere in team_services; dropping pending takeover without sending a result. "
                        "event=protocol1_takeover_refused agent_id=%s task_id=%s from_holder=%s outcome=%s "
                        "authoritative_state=%s authoritative_holder=%s",
                        self._agent_id,
                        task_id,
                        takeover.from_holder_agent_id,
                        outcome or "settled_elsewhere",
                        row.state if row is not None else "-",
                        (row.holder_agent_id or "-") if row is not None else "-",
                    )
                    await self._drop_pending_takeover(takeover, reason=outcome or "settled_elsewhere")
                    return "dropped", None, takeover

            # C33: Authoritative custody row is STILL claimed by from_holder_agent_id (or missing during a
            # transient race / lookup unavailable). Never delete work based on refusal wording or non-settling
            # outcomes; retry at capped backoff and throttle repeated identical refusal warnings.
            if self._draining_now() and takeover.source_owner_agent_id is not None:
                await self._finish_pending_takeover(
                    task_id, outcome="contract_drain", takeover=takeover, notify_settlement=False
                )
                return "dropped", None, takeover
            if outcome == "stale_custody":
                raw_current = reply.get("current_custody_token")
                updated_takeover = takeover
                if isinstance(raw_current, int) and not isinstance(raw_current, bool) and raw_current >= 1:
                    updated_takeover = replace(takeover, seen_custody_token=int(raw_current))
                    self._pending_takeovers[task_id] = updated_takeover
                delay = 0.0 if stale_retry_attempt == 0 else self._transient_backoff(attempt_index)
                sig = ("stale_custody", str(updated_takeover.seen_custody_token))
                if stale_retry_attempt == 0 or should_log_refusal is None or should_log_refusal(sig):
                    self._logger.info(
                        "Retrying custody.decide with updated custody_token while former holder still holds task. "
                        "event=protocol1_takeover_stale_retry agent_id=%s task_id=%s current_custody_token=%d "
                        "stale_attempt=%d delay_seconds=%.2f",
                        self._agent_id,
                        task_id,
                        updated_takeover.seen_custody_token,
                        stale_retry_attempt + 1,
                        delay,
                    )
                return "retry_stale", delay, updated_takeover

            delay = self._transient_backoff(attempt_index)
            row_obj = settled[1] if settled is not None else None
            sig = (outcome or "unknown", message)
            if should_log_refusal is None or should_log_refusal(sig):
                self._logger.warning(
                    "team_services refused custody.decide while custody has not settled elsewhere; "
                    "keeping saved work intact and retrying at capped backoff. "
                    "event=protocol1_takeover_retry_refused agent_id=%s task_id=%s from_holder=%s "
                    "outcome=%s attempt=%d delay_seconds=%.2f authoritative_state=%s authoritative_holder=%s message=%s",
                    self._agent_id,
                    task_id,
                    takeover.from_holder_agent_id,
                    outcome or "unknown",
                    attempt_index + 1,
                    delay,
                    row_obj.state if row_obj is not None else "-",
                    (row_obj.holder_agent_id or "-") if row_obj is not None else "-",
                    message,
                )
            else:
                self._logger.debug(
                    "Repeated custody.decide refusal while custody remains with former holder (throttled). "
                    "event=protocol1_takeover_retry_refused agent_id=%s task_id=%s outcome=%s attempt=%d delay_seconds=%.2f",
                    self._agent_id,
                    task_id,
                    outcome or "unknown",
                    attempt_index + 1,
                    delay,
                )
            return "retry_transient", delay, takeover
        finally:
            self._in_flight_decide_task_ids.discard(task_id)

    async def _run_takeover_loop(
        self,
        takeover: PendingCustodyTakeover,
        *,
        send_custody_decide: CustodyDecideCallback,
        lookup_custody_row: Optional[CustodyRowLookup] = None,
        adopt_on_approved: Optional[AdoptOnApprovedCallback] = None,
    ) -> None:
        current = takeover
        window_attempts = 0
        transient_attempts = 0
        stale_attempts = 0
        started_at = self._clock()
        if started_at.tzinfo is None:
            started_at = started_at.replace(tzinfo=timezone.utc)
        last_stuck_warn_at: Optional[datetime] = None
        last_refusal_sig: Optional[tuple[str, str]] = None
        last_refusal_logged_at: Optional[datetime] = None

        def _should_log_refusal(signature: tuple[str, str]) -> bool:
            nonlocal last_refusal_sig, last_refusal_logged_at
            now_dt = self._clock()
            if now_dt.tzinfo is None:
                now_dt = now_dt.replace(tzinfo=timezone.utc)
            if (
                signature != last_refusal_sig
                or last_refusal_logged_at is None
                or (now_dt - last_refusal_logged_at).total_seconds()
                >= DEFAULT_TAKEOVER_STUCK_WARNING_INTERVAL_SECONDS
            ):
                last_refusal_sig = signature
                last_refusal_logged_at = now_dt
                return True
            return False

        try:
            while not self._closed:
                try:
                    status, delay, next_takeover = await self.run_custody_takeover_once(
                        current,
                        send_custody_decide=send_custody_decide,
                        lookup_custody_row=lookup_custody_row,
                        adopt_on_approved=adopt_on_approved,
                        window_retry_attempt=window_attempts,
                        transient_retry_attempt=transient_attempts,
                        stale_retry_attempt=stale_attempts,
                        should_log_refusal=_should_log_refusal,
                    )
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    delay = self._transient_backoff(transient_attempts + stale_attempts)
                    status = "retry_transient"
                    next_takeover = current
                    self._logger.exception(
                        "Unexpected error in gone-holder takeover loop; keeping pending takeover active and retrying. "
                        "event=protocol1_takeover_loop_error agent_id=%s task_id=%s delay_seconds=%.2f error=%s",
                        self._agent_id,
                        current.task_id,
                        delay,
                        exc,
                    )
                current = next_takeover
                if status in ("ok", "already_confirmed", "dropped"):
                    return
                if status == "retry_window":
                    window_attempts += 1
                elif status == "retry_transient":
                    transient_attempts += 1
                elif status == "retry_stale":
                    stale_attempts += 1
                total_attempts = window_attempts + transient_attempts + stale_attempts
                now = self._clock()
                if now.tzinfo is None:
                    now = now.replace(tzinfo=timezone.utc)
                elapsed = max(0.0, (now - started_at).total_seconds())
                should_warn = (
                    total_attempts >= DEFAULT_TAKEOVER_STUCK_WARNING_ATTEMPTS
                    or elapsed >= self._takeover_stuck_warning_after_seconds
                )
                if should_warn and (
                    last_stuck_warn_at is None
                    or (now - last_stuck_warn_at).total_seconds() >= DEFAULT_TAKEOVER_STUCK_WARNING_INTERVAL_SECONDS
                ):
                    last_stuck_warn_at = now
                    self._logger.warning(
                        "Pending gone-holder takeover is still waiting for team_services custody confirmation; "
                        "keeping saved work intact and continuing retries. "
                        "event=protocol1_takeover_delayed agent_id=%s task_id=%s from_holder=%s "
                        "last_status=%s attempts=%d elapsed_seconds=%.1f",
                        self._agent_id,
                        current.task_id,
                        current.from_holder_agent_id,
                        status,
                        total_attempts,
                        elapsed,
                    )
                if delay is not None and delay > 0:
                    if current.task_id in self._uncertain_decide_task_ids:
                        wake = self._uncertain_wake_events.setdefault(current.task_id, asyncio.Event())
                        wake.clear()
                        if self._draining_now():
                            continue
                        sleep_task = asyncio.create_task(asyncio.sleep(delay))
                        wake_task = asyncio.create_task(wake.wait())
                        try:
                            _done, pending = await asyncio.wait(
                                (sleep_task, wake_task),
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            for p in pending:
                                p.cancel()
                            if pending:
                                await asyncio.gather(*pending, return_exceptions=True)
                        except BaseException:
                            sleep_task.cancel()
                            wake_task.cancel()
                            await asyncio.gather(sleep_task, wake_task, return_exceptions=True)
                            raise
                    else:
                        await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return
        finally:
            self._in_flight_decide_task_ids.discard(takeover.task_id)
            self._uncertain_decide_task_ids.discard(takeover.task_id)
            self._uncertain_wake_events.pop(takeover.task_id, None)
            self._approved_unsettled_takeover_task_ids.discard(takeover.task_id)
            current_task = asyncio.current_task()
            if self._takeover_tasks.get(takeover.task_id) is current_task:
                self._takeover_tasks.pop(takeover.task_id, None)

    def _schedule_takeover(
        self,
        takeover: PendingCustodyTakeover,
        *,
        send_custody_decide: CustodyDecideCallback,
        lookup_custody_row: Optional[CustodyRowLookup] = None,
        adopt_on_approved: Optional[AdoptOnApprovedCallback] = None,
    ) -> bool:
        existing = self._takeover_tasks.get(takeover.task_id)
        if existing is not None and not existing.done():
            return False
        if self._closed:
            return False
        self._takeover_tasks[takeover.task_id] = asyncio.create_task(
            self._run_takeover_loop(
                takeover,
                send_custody_decide=send_custody_decide,
                lookup_custody_row=lookup_custody_row,
                adopt_on_approved=adopt_on_approved,
            ),
            name=f"p1_custody_takeover_{self._agent_id}_{takeover.task_id}",
        )
        return True

    async def rearm_awaiting_tasks_on_startup(
        self,
        *,
        send_recovered_claim: Optional[RecoveredClaimCallback] = None,
        send_custody_decide: Optional[CustodyDecideCallback] = None,
        lookup_custody_row: Optional[CustodyRowLookup] = None,
        adopt_on_approved: Optional[AdoptOnApprovedCallback] = None,
    ) -> int:
        """Re-arm confirmation timers, run pending ``custody.decide`` takeovers, or resend recovered ``task.claimed``."""

        now = self._clock()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)

        def _snapshot_awaiting_tasks() -> list[
            tuple[str, str, str, Optional[str], Optional[str], str, Optional[str], Optional[int], Optional[str]]
        ]:
            items: list[
                tuple[str, str, str, Optional[str], Optional[str], str, Optional[str], Optional[int], Optional[str]]
            ] = []
            for task_id, info in list(self._task_manager.task_state.tasks.items()):
                if not getattr(info, "protocol1_custody", False) or not getattr(info, "awaiting_custody", False):
                    continue
                reply_target, reply_id = _reply_target_from_task_info(info)
                root_task_id = _resolve_root_task_id(self._task_manager, info, None)
                parent_task_id = getattr(info.task, "parent_task_id", None)
                origin = _origin_for_task(info, None)
                raw_since = getattr(info, "awaiting_custody_since", None)
                raw_token = getattr(info, "custody_token", None)
                token_val = int(raw_token) if isinstance(raw_token, int) and not isinstance(raw_token, bool) and raw_token >= 1 else None
                raw_from = getattr(info, "takeover_from_agent_id", None)
                from_holder = str(raw_from).strip() or None if isinstance(raw_from, str) else None
                items.append(
                    (
                        task_id,
                        reply_target,
                        reply_id,
                        root_task_id,
                        parent_task_id,
                        origin,
                        raw_since if isinstance(raw_since, str) else None,
                        token_val,
                        from_holder,
                    )
                )
            return items

        awaiting_entries = await run_tm_op(self._task_manager, _snapshot_awaiting_tasks)
        handled_task_ids: set[str] = set()
        rearmed = 0
        for (
            task_id,
            reply_target,
            reply_id,
            root_task_id,
            parent_task_id,
            origin,
            raw_since,
            info_token,
            persisted_from_holder,
        ) in awaiting_entries:
            handled_task_ids.add(task_id)
            takeover = self._pending_takeovers.get(task_id)
            row: Optional[TeamTaskCustodyRecord] = None
            effective_lookup = lookup_custody_row or self._custody_row_lookup
            if effective_lookup is not None and (takeover is not None or persisted_from_holder is not None or send_custody_decide is not None):
                row = await asyncio.to_thread(effective_lookup, task_id)

            if takeover is None and persisted_from_holder is not None and send_custody_decide is not None:
                if (
                    row is not None
                    and row.state == STATE_CLAIMED
                    and row.holder_agent_id == self._agent_id
                    and bool(getattr(row, "stop_requested", False))
                    and await run_tm_op(self._task_manager, self._has_terminalization_record, task_id)
                ):
                    deferred_settlements: list[tuple[PendingCustodyTakeover, str]] = []
                    async with self._task_lock(task_id):
                        current_info = await run_tm_op(self._task_manager, self._task_manager.get_task_info, task_id)
                        if (
                            current_info is not None
                            and getattr(current_info, "protocol1_custody", False)
                            and getattr(current_info, "awaiting_custody", False)
                        ):
                            await self._confirm_terminal_task_from_custody_row(
                                task_id,
                                current_info,
                                row,
                                deferred_settlements=deferred_settlements,
                                reason="rearm_stop_requested_held_by_self",
                            )
                    for settled_takeover, settled_outcome in deferred_settlements:
                        await self._notify_takeover_settled(settled_takeover, settled_outcome)
                    continue
                if row is not None and (
                    row.state in TERMINAL_CUSTODY_STATES
                    or bool(getattr(row, "stop_requested", False))
                    or row.state in {STATE_HANDED_BACK, STATE_QUEUED}
                ):
                    await self._drop_adopted_task(task_id, reason="request_closed")
                    continue
                if row is not None and row.state == STATE_CLAIMED and row.holder_agent_id == self._agent_id:
                    # Custody already moved to this replacement before its restart; await custody.confirmed
                    # with a fresh ack window and trigger re-emission via recovered task.claimed.
                    outcome = await self.register_awaiting_task(
                        task_id,
                        reply_target=reply_target,
                        reply_id=reply_id,
                        root_task_id=root_task_id,
                        parent_task_id=parent_task_id,
                        origin=origin,
                        initial_delay_seconds=self._ack_wait_seconds,
                        arm_timer=True,
                        fresh_admission=False,
                    )
                    if outcome == "awaiting":
                        rearmed += 1
                        if send_recovered_claim is not None:
                            await send_recovered_claim(task_id, reply_target, reply_id, parent_task_id)
                    continue
                if (
                    row is not None
                    and row.state == STATE_CLAIMED
                    and row.holder_agent_id
                    and row.holder_agent_id != persisted_from_holder
                ):
                    await self._drop_adopted_task(task_id, reason="claimed_elsewhere")
                    continue
                takeover = PendingCustodyTakeover(
                    task_id=task_id,
                    from_holder_agent_id=persisted_from_holder,
                    seen_custody_token=max(1, int((row.custody_token if row is not None else None) or info_token or 1)),
                )
                self._pending_takeovers[task_id] = takeover

            if takeover is None and row is not None and send_custody_decide is not None:
                if (
                    row.state == STATE_CLAIMED
                    and row.holder_agent_id
                    and row.holder_agent_id != self._agent_id
                ):
                    takeover = PendingCustodyTakeover(
                        task_id=task_id,
                        from_holder_agent_id=row.holder_agent_id,
                        seen_custody_token=max(1, int(row.custody_token or info_token or 1)),
                    )
                    self._pending_takeovers[task_id] = takeover

            if takeover is not None and send_custody_decide is not None:
                if takeover.source_owner_agent_id is not None:
                    takeover = replace(takeover, source_owner_agent_id=None)
                    self._pending_takeovers[task_id] = takeover
                outcome = await self.register_awaiting_task(
                    task_id,
                    reply_target=reply_target,
                    reply_id=reply_id,
                    root_task_id=root_task_id,
                    parent_task_id=parent_task_id,
                    origin=origin,
                    fresh_admission=False,
                    arm_timer=False,
                )
                if outcome == "awaiting":
                    rearmed += 1
                    self._schedule_takeover(
                        takeover,
                        send_custody_decide=send_custody_decide,
                        lookup_custody_row=lookup_custody_row,
                        adopt_on_approved=adopt_on_approved,
                    )
                continue

            existing_timer = self._awaiting_timers.get(task_id)
            if existing_timer is not None and not existing_timer.done():
                continue
            remaining = self._ack_wait_seconds
            if isinstance(raw_since, str) and raw_since.strip():
                since = _parse_awaiting_since(
                    raw_since,
                    logger=self._logger,
                    agent_id=self._agent_id,
                    task_id=task_id,
                )
                if since is not None:
                    elapsed = max(0.0, (now - since).total_seconds())
                    remaining = max(0.0, self._ack_wait_seconds - elapsed)
            if remaining <= 0.0:
                outcome = await self.register_awaiting_task(
                    task_id,
                    reply_target=reply_target,
                    reply_id=reply_id,
                    root_task_id=root_task_id,
                    parent_task_id=parent_task_id,
                    origin=origin,
                    initial_delay_seconds=0.0,
                    arm_timer=False,
                )
                if outcome == "awaiting":
                    await self._on_confirmation_timeout(task_id)
                continue
            outcome = await self.register_awaiting_task(
                task_id,
                reply_target=reply_target,
                reply_id=reply_id,
                root_task_id=root_task_id,
                parent_task_id=parent_task_id,
                origin=origin,
                initial_delay_seconds=remaining,
                arm_timer=True,
            )
            if outcome == "awaiting":
                rearmed += 1
                if send_recovered_claim is not None:
                    await send_recovered_claim(task_id, reply_target, reply_id, parent_task_id)

        # C30 / C37: Start pre-adoption custody.decide takeover loops for tasks still untouched in a gone owner's
        # snapshot, unless this agent is draining for another contract (in which case cancel them).
        if self._draining_now():
            self.cancel_pending_takeovers(reason="contract_drain")
        elif send_custody_decide is not None:
            for task_id, takeover in list(self._pending_takeovers.items()):
                if task_id in handled_task_ids or takeover.source_owner_agent_id is None:
                    continue
                if self._schedule_takeover(
                    takeover,
                    send_custody_decide=send_custody_decide,
                    lookup_custody_row=lookup_custody_row,
                    adopt_on_approved=adopt_on_approved,
                ):
                    rearmed += 1
        return rearmed

    async def close(self) -> None:
        """Cancel all active confirmation-wait and takeover tasks cleanly on shutdown."""

        self._closed = True
        self._in_flight_decide_task_ids.clear()
        self._approved_unsettled_takeover_task_ids.clear()
        timers = list(self._awaiting_timers.values())
        self._awaiting_timers.clear()
        takeover_tasks = list(self._takeover_tasks.values())
        self._takeover_tasks.clear()
        settlement_tasks = list(self._settlement_tasks)
        self._settlement_tasks.clear()
        all_tasks = [*timers, *takeover_tasks, *settlement_tasks]
        for task in all_tasks:
            if not task.done():
                task.cancel()
        if all_tasks:
            await asyncio.gather(*all_tasks, return_exceptions=True)


# -- Requester-side custody & holder verification helpers ---------------------------------------


def verify_requester_task_claimed(
    team_custody_repo: TeamCustodyRepository,
    delegated_repo: DelegatedTaskRepository,
    *,
    team_id: str,
    decoded: DecodedTaskClaimed,
    claimant_agent_name: Optional[str] = None,
    handed_over_by: frozenset[str] = frozenset(),
    now: Optional[datetime] = None,
    defer_delay_seconds: float = 0.25,
    logger: logging.Logger = _LOGGER,
) -> Optional[ClaimOutcome]:
    """Record a delegated task claim ONLY when ``team_services_task_custody`` confirms the claimant won (C01).

    Raises ``DeferDelivery`` when ``team_services`` has not yet committed the claim so the
    requester does not prematurely ignore a winner or accept an unverified loser.
    """

    row = team_custody_repo.get(team_id, decoded.task_id)
    if row is None or row.state == STATE_QUEUED:
        raise DeferDelivery(
            delay_seconds=defer_delay_seconds,
            reason=f"team_services custody claim not yet committed for {decoded.task_id}",
        )
    if row.state != STATE_CLAIMED or row.holder_agent_id != decoded.claimant_agent_id:
        logger.info(
            "Ignored delegated task.claimed because team_services custody names another state/holder. "
            "event=requester_claim_ignored_non_holder team_id=%s task_id=%s claimant=%s "
            "authoritative_state=%s authoritative_holder=%s",
            team_id,
            decoded.task_id,
            decoded.claimant_agent_id,
            row.state,
            row.holder_agent_id or "-",
        )
        return None
    claimed_at = row.claimed_at or now or utc_now()
    return delegated_repo.record_claim(
        team_id=team_id,
        task_id=decoded.task_id,
        worker_agent_id=decoded.claimant_agent_id,
        worker_agent_name=claimant_agent_name,
        claimed_at=claimed_at,
        handed_over_by=handed_over_by,
    )


def verify_requester_task_result_holder(
    team_custody_repo: TeamCustodyRepository,
    delegated_repo: Optional[DelegatedTaskRepository],
    *,
    team_id: str,
    task_id: str,
    sender_agent_id: str,
    custody_token: Optional[int],
    receiver_agent_id: Optional[str] = None,
    receiver_is_lead: bool = False,
    allow_cancelled_terminal: bool = False,
    sender_is_team_services: bool = False,
    logger: logging.Logger = _LOGGER,
) -> str:
    """Verify sender, recipient, and ``custody_token`` on a delegated ``task.result`` (raises ``DeliveryRefused``)."""

    row = team_custody_repo.get(team_id, task_id)
    if row is not None:
        if sender_is_team_services and row.is_terminal:
            if receiver_agent_id is not None and not receiver_is_lead and (
                row.requester_target != "agent" or row.requester_id != receiver_agent_id
            ):
                logger.warning(
                    "Non-requester agent refused team_services adopted task.result. "
                    "event=requester_task_result_wrong_recipient team_id=%s task_id=%s receiver=%s "
                    "expected_requester=%s:%s",
                    team_id,
                    task_id,
                    receiver_agent_id,
                    row.requester_target,
                    row.requester_id,
                )
                raise DeliveryRefused(
                    "not_holder",
                    task_id=task_id,
                    current_custody_token=row.custody_token if row.custody_token >= 1 else None,
                )
            if custody_token is not None and row.custody_token >= 1 and custody_token != row.custody_token:
                raise DeliveryRefused(
                    "stale_custody",
                    task_id=task_id,
                    current_custody_token=row.custody_token,
                )
            return row.holder_agent_id or "team_services"
        cancelled_prior_holder_match = bool(
            allow_cancelled_terminal
            and row.state in {STATE_CANCELLED, STATE_WITHDRAWN}
            and sender_agent_id
            and sender_agent_id in {row.holder_agent_id, row.prior_holder_agent_id}
        )
        if not cancelled_prior_holder_match and (
            not sender_agent_id
            or row.holder_agent_id != sender_agent_id
            or row.state in {STATE_QUEUED, STATE_HANDED_BACK, STATE_EXPIRED_UNSENT, STATE_CANCELLED, STATE_WITHDRAWN}
        ):
            logger.warning(
                "Requester refused delegated task.result from non-holder agent. "
                "event=requester_task_result_not_holder team_id=%s task_id=%s sender=%s expected_holder=%s state=%s",
                team_id,
                task_id,
                sender_agent_id or "-",
                row.holder_agent_id or "-",
                row.state,
            )
            raise DeliveryRefused(
                "not_holder",
                task_id=task_id,
                current_custody_token=row.custody_token if row.custody_token >= 1 else None,
            )
        if receiver_agent_id is not None and not receiver_is_lead and (
            row.requester_target != "agent" or row.requester_id != receiver_agent_id
        ):
            logger.warning(
                "Non-requester agent refused delegated task.result/progress/account. "
                "event=requester_task_result_wrong_recipient team_id=%s task_id=%s sender=%s "
                "receiver=%s expected_requester=%s:%s",
                team_id,
                task_id,
                sender_agent_id,
                receiver_agent_id,
                row.requester_target,
                row.requester_id,
            )
            raise DeliveryRefused(
                "not_holder",
                task_id=task_id,
                current_custody_token=row.custody_token if row.custody_token >= 1 else None,
            )
        if custody_token is not None and row.custody_token >= 1 and custody_token != row.custody_token:
            logger.warning(
                "Requester refused delegated task.result with stale custody_token. "
                "event=requester_task_result_stale_custody team_id=%s task_id=%s sender=%s "
                "token=%d expected_token=%d",
                team_id,
                task_id,
                sender_agent_id,
                custody_token,
                row.custody_token,
            )
            raise DeliveryRefused(
                "stale_custody",
                task_id=task_id,
                current_custody_token=row.custody_token,
            )
        return sender_agent_id

    if delegated_repo is not None:
        record = delegated_repo.get(team_id, task_id)
        if record is not None and sender_is_team_services:
            if receiver_agent_id is not None and not receiver_is_lead and record.requester_agent_id != receiver_agent_id:
                logger.warning(
                    "Non-requester agent refused team_services adopted task.result against delegated record. "
                    "event=requester_task_result_wrong_recipient team_id=%s task_id=%s "
                    "receiver=%s expected_requester=%s",
                    team_id,
                    task_id,
                    receiver_agent_id,
                    record.requester_agent_id,
                )
                raise DeliveryRefused("not_holder", task_id=task_id)
            return record.holder_agent_id or "team_services"
        if record is not None and sender_agent_id and record.holder_agent_id == sender_agent_id:
            if receiver_agent_id is not None and not receiver_is_lead and record.requester_agent_id != receiver_agent_id:
                logger.warning(
                    "Non-requester agent refused delegated task.result against delegated record. "
                    "event=requester_task_result_wrong_recipient team_id=%s task_id=%s sender=%s "
                    "receiver=%s expected_requester=%s",
                    team_id,
                    task_id,
                    sender_agent_id,
                    receiver_agent_id,
                    record.requester_agent_id,
                )
                raise DeliveryRefused("not_holder", task_id=task_id)
            return sender_agent_id

    logger.warning(
        "Requester refused delegated task.result because no custody or delegated record matches sender. "
        "event=requester_task_result_not_holder team_id=%s task_id=%s sender=%s",
        team_id,
        task_id,
        sender_agent_id or "-",
    )
    raise DeliveryRefused("not_holder", task_id=task_id)


def verify_report_or_question_holder(
    team_custody_repo: TeamCustodyRepository,
    schedule_store: Any,
    *,
    team_id: str,
    task_id: str,
    sender_agent_id: str,
    receiver_agent_id: Optional[str] = None,
    receiver_is_lead: bool = False,
    require_lead_receiver: bool = False,
    logger: logging.Logger = _LOGGER,
) -> VerifiedTaskProvenance:
    """Verify holder, recipient role/requester, and provenance for a worker ``task.report`` or ``task.question`` (C03/F26).

    Accepts ``sender_agent_id == row.holder_agent_id`` on both ``claimed`` and terminal
    non-cancelled ``team_services_task_custody`` rows (so post-``task.result`` reports still
    verify using immutable provenance columns after ``authority_token_json`` is scrubbed),
    and falls back to ``ScheduleStore.worker_records.for_task`` for local permit-backed
    scheduled worker runs.
    """

    if require_lead_receiver and not receiver_is_lead:
        logger.warning(
            "Non-lead agent refused worker report/escalation question requiring TeamLead recipient. "
            "event=requester_report_question_lead_required team_id=%s task_id=%s sender=%s receiver=%s",
            team_id,
            task_id,
            sender_agent_id or "-",
            receiver_agent_id or "-",
        )
        raise DeliveryRefused("not_holder", task_id=task_id)

    row: Optional[TeamTaskCustodyRecord] = team_custody_repo.get(team_id, task_id)
    if row is not None:
        if (
            not sender_agent_id
            or row.holder_agent_id != sender_agent_id
            or row.state in {STATE_QUEUED, STATE_HANDED_BACK, STATE_EXPIRED_UNSENT, STATE_CANCELLED}
        ):
            logger.warning(
                "Requester refused worker report/question from non-holder agent. "
                "event=requester_report_question_not_holder team_id=%s task_id=%s sender=%s "
                "custody_state=%s custody_holder=%s",
                team_id,
                task_id,
                sender_agent_id or "-",
                row.state,
                row.holder_agent_id or "-",
            )
            raise DeliveryRefused("not_holder", task_id=task_id)
        if receiver_agent_id is not None and not receiver_is_lead and (
            row.requester_target != "agent" or row.requester_id != receiver_agent_id
        ):
            logger.warning(
                "Non-requester agent refused worker report/question. "
                "event=requester_report_question_wrong_recipient team_id=%s task_id=%s sender=%s "
                "receiver=%s expected_requester=%s:%s",
                team_id,
                task_id,
                sender_agent_id,
                receiver_agent_id,
                row.requester_target,
                row.requester_id,
            )
            raise DeliveryRefused("not_holder", task_id=task_id)
        return VerifiedTaskProvenance(
            holder_agent_id=sender_agent_id,
            root_task_id=row.root_task_id,
            parent_task_id=row.parent_task_id,
            person_ref=row.person_ref,
            schedule_id=row.schedule_id,
            origin=row.origin,
            custody_token=row.custody_token if row.custody_token >= 1 else None,
            from_schedule_occurrence=False,
        )

    worker_records = getattr(schedule_store, "worker_records", None) if schedule_store is not None else None
    if worker_records is not None:
        occurrence = worker_records.for_task(task_id, team_id)
        if occurrence is not None and sender_agent_id and occurrence.agent_id == sender_agent_id:
            if receiver_agent_id is not None and not receiver_is_lead:
                logger.warning(
                    "Non-lead agent refused scheduled worker report/question. "
                    "event=requester_report_question_lead_required team_id=%s task_id=%s sender=%s receiver=%s",
                    team_id,
                    task_id,
                    sender_agent_id,
                    receiver_agent_id,
                )
                raise DeliveryRefused("not_holder", task_id=task_id)
            return VerifiedTaskProvenance(
                holder_agent_id=sender_agent_id,
                root_task_id=task_id,
                parent_task_id=None,
                person_ref=None,
                schedule_id=occurrence.schedule_id,
                origin="schedule_run",
                custody_token=None,
                from_schedule_occurrence=True,
            )

    logger.warning(
        "Requester refused worker report/question with no matching custody or schedule occurrence. "
        "event=requester_report_question_not_holder team_id=%s task_id=%s sender=%s",
        team_id,
        task_id,
        sender_agent_id or "-",
    )
    raise DeliveryRefused("not_holder", task_id=task_id)


def _validate_handback_custody_token(
    decoded: DecodedTaskHandback,
    row: TeamTaskCustodyRecord,
    *,
    team_id: str,
    logger: logging.Logger,
) -> None:
    """Enforce C01/C26/C35 custody_token matching on ``task.handback`` against authoritative custody."""

    current_token = row.custody_token if row.custody_token >= 1 else None
    if decoded.custody_token is None:
        if decoded.disposition == "not_started" and row.progress_state in {"not_started", "accepted"}:
            return
        logger.warning(
            "Requester refused task.handback with omitted custody_token outside unstarted not_started. "
            "event=requester_task_handback_stale_custody team_id=%s task_id=%s sender=%s "
            "disposition=%s progress_state=%s expected_token=%d",
            team_id,
            decoded.task_id,
            decoded.sender_agent_id,
            decoded.disposition,
            row.progress_state,
            row.custody_token,
        )
        raise DeliveryRefused(
            "stale_custody",
            task_id=decoded.task_id,
            current_custody_token=current_token,
        )
    if row.custody_token >= 1 and int(decoded.custody_token) != row.custody_token:
        logger.warning(
            "Requester refused task.handback with stale custody_token. "
            "event=requester_task_handback_stale_custody team_id=%s task_id=%s sender=%s "
            "token=%d expected_token=%d",
            team_id,
            decoded.task_id,
            decoded.sender_agent_id,
            decoded.custody_token,
            row.custody_token,
        )
        raise DeliveryRefused(
            "stale_custody",
            task_id=decoded.task_id,
            current_custody_token=row.custody_token,
        )


@dataclass(frozen=True)
class VerifiedHandbackDecision:
    """Outcome of verifying a worker ``task.handback`` against authoritative ``team_services`` custody."""

    should_process: bool
    custody_row: Optional[TeamTaskCustodyRecord]
    delegated_requeued: bool = False


def verify_requester_task_handback_details(
    team_custody_repo: TeamCustodyRepository,
    delegated_repo: Optional[DelegatedTaskRepository],
    *,
    team_id: str,
    decoded: DecodedTaskHandback,
    schedule_store: Any = None,
    defer_delay_seconds: float = 0.25,
    logger: logging.Logger = _LOGGER,
) -> VerifiedHandbackDecision:
    """Verify a worker ``task.handback`` against ``team_services_task_custody`` (Step 7b, A3).

    Supports both delegated subtasks (requeueing ``delegated_tasks``) and scheduled worker runs
    (including locally-claimed runs seeded on ``work.team`` by ``team_services``, C02).
    """

    row = team_custody_repo.get(team_id, decoded.task_id)
    if row is None:
        # C02: Locally-claimed scheduled worker runs have no team_services row until the copy-first
        # task.handback lands on work.team and seeds STATE_HANDED_BACK. Defer briefly if a matching
        # schedule occurrence exists for this worker instead of dead-lettering as task_unknown.
        worker_records = getattr(schedule_store, "worker_records", None) if schedule_store is not None else None
        occurrence = (
            worker_records.for_task(decoded.task_id, team_id)
            if worker_records is not None
            else None
        )
        if occurrence is not None and decoded.sender_agent_id and occurrence.agent_id == decoded.sender_agent_id:
            raise DeferDelivery(
                delay_seconds=defer_delay_seconds,
                reason=f"team_services scheduled handback seed not yet committed for {decoded.task_id}",
            )
        raise DeliveryRefused("task_unknown", task_id=decoded.task_id)
    if row.is_terminal:
        return VerifiedHandbackDecision(False, row, False)
    current_token = row.custody_token if row.custody_token >= 1 else None
    if row.state == STATE_QUEUED:
        # F24 (CON-7): Only treat a queued-state handback as an already-processed redelivery when
        # it matches the recorded last_handback_id (or carries an older custody_token from the prior
        # holder). Never short-circuit a fresh attempt-2 not_started handback from the same worker
        # solely because prior_holder_agent_id stayed set across redispatch.
        if (
            row.last_handback_id
            and decoded.handback_id
            and row.last_handback_id == decoded.handback_id
        ):
            return VerifiedHandbackDecision(False, row, False)
        if (
            decoded.sender_agent_id
            and row.prior_holder_agent_id == decoded.sender_agent_id
            and decoded.custody_token is not None
            and row.custody_token >= 1
            and int(decoded.custody_token) <= row.custody_token
        ):
            return VerifiedHandbackDecision(False, row, False)
        if decoded.disposition == "not_started" and decoded.custody_token is None:
            # team_services may have lagged past ack_wait_seconds before committing claim + handback copies.
            raise DeferDelivery(
                delay_seconds=defer_delay_seconds,
                reason=f"team_services claim/handback copy not yet committed for queued task {decoded.task_id}",
            )
        logger.warning(
            "Requester refused task.handback for queued task from non-prior-holder agent. "
            "event=requester_task_handback_not_holder team_id=%s task_id=%s sender=%s "
            "prior_holder=%s disposition=%s",
            team_id,
            decoded.task_id,
            decoded.sender_agent_id or "-",
            row.prior_holder_agent_id or "-",
            decoded.disposition,
        )
        raise DeliveryRefused("not_holder", task_id=decoded.task_id, current_custody_token=current_token)
    if row.state == STATE_CLAIMED:
        if decoded.sender_agent_id and row.holder_agent_id == decoded.sender_agent_id:
            _validate_handback_custody_token(decoded, row, team_id=team_id, logger=logger)
            # Wait briefly for team_services to process the copy-first task.handback before redispatching.
            raise DeferDelivery(
                delay_seconds=defer_delay_seconds,
                reason=f"team_services handback copy not yet committed for {decoded.task_id}",
            )
        if decoded.sender_agent_id and row.prior_holder_agent_id == decoded.sender_agent_id:
            # Another worker already holds the task (already redispatched and re-claimed).
            if decoded.custody_token is not None and row.custody_token >= 1 and int(decoded.custody_token) >= row.custody_token:
                raise DeliveryRefused(
                    "stale_custody",
                    task_id=decoded.task_id,
                    current_custody_token=row.custody_token,
                )
            return VerifiedHandbackDecision(False, row, False)
        logger.warning(
            "Requester refused task.handback from unrelated non-holder while claimed. "
            "event=requester_task_handback_not_holder team_id=%s task_id=%s sender=%s "
            "holder=%s prior_holder=%s",
            team_id,
            decoded.task_id,
            decoded.sender_agent_id or "-",
            row.holder_agent_id or "-",
            row.prior_holder_agent_id or "-",
        )
        raise DeliveryRefused("not_holder", task_id=decoded.task_id, current_custody_token=current_token)
    if row.state == STATE_HANDED_BACK:
        if not decoded.sender_agent_id or row.prior_holder_agent_id != decoded.sender_agent_id:
            logger.warning(
                "Requester refused task.handback from non-prior-holder agent. "
                "event=requester_task_handback_not_holder team_id=%s task_id=%s sender=%s prior_holder=%s",
                team_id,
                decoded.task_id,
                decoded.sender_agent_id,
                row.prior_holder_agent_id or "-",
            )
            raise DeliveryRefused("not_holder", task_id=decoded.task_id, current_custody_token=current_token)
        _validate_handback_custody_token(decoded, row, team_id=team_id, logger=logger)
        if delegated_repo is not None:
            existing_delegated = delegated_repo.get(team_id, decoded.task_id)
            if existing_delegated is not None:
                requeued = delegated_repo.mark_requeued(
                    team_id=team_id,
                    task_id=decoded.task_id,
                    publish_sequence=None,
                    from_holder_agent_id=decoded.sender_agent_id,
                )
                return VerifiedHandbackDecision(requeued is not None, row, requeued is not None)
        return VerifiedHandbackDecision(True, row, False)
    raise DeliveryRefused("not_holder", task_id=decoded.task_id, current_custody_token=current_token)


def verify_requester_task_handback(
    team_custody_repo: TeamCustodyRepository,
    delegated_repo: DelegatedTaskRepository,
    *,
    team_id: str,
    decoded: DecodedTaskHandback,
    schedule_store: Any = None,
    defer_delay_seconds: float = 0.25,
    logger: logging.Logger = _LOGGER,
) -> bool:
    """Verify a worker ``task.handback`` against ``team_services_task_custody`` and requeue holder state."""

    return verify_requester_task_handback_details(
        team_custody_repo,
        delegated_repo,
        team_id=team_id,
        decoded=decoded,
        schedule_store=schedule_store,
        defer_delay_seconds=defer_delay_seconds,
        logger=logger,
    ).should_process


__all__ = [
    "CONFIRMATION_TIMEOUT_REASON",
    "CUSTODY_MOVED_ADOPTED_ELSEWHERE",
    "CUSTODY_MOVED_CANCELLED",
    "CUSTODY_MOVED_CLAIMED_ELSEWHERE",
    "CUSTODY_MOVED_RELEASE_REASONS",
    "CUSTODY_MOVED_STOP_DELEGATED_REASONS",
    "CUSTODY_MOVED_WITHDRAWN",
    "DEFAULT_CUSTODY_ACK_WAIT_SECONDS",
    "DEFAULT_MAX_BUFFERED_CUSTODY_EVENTS",
    "PendingCustodyTakeover",
    "Protocol1CustodyCoordinator",
    "RecoveredClaimCallback",
    "TimeoutHandbackCallback",
    "VerifiedHandbackDecision",
    "VerifiedTaskProvenance",
    "run_tm_op",
    "verify_report_or_question_holder",
    "verify_requester_task_claimed",
    "verify_requester_task_handback",
    "verify_requester_task_handback_details",
    "verify_requester_task_result_holder",
]

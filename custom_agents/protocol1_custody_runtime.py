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
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Optional

from custom_agents.task_manager import (
    confirm_protocol1_custody,
    drop_unconfirmed_protocol1_task,
)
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
from custom_transport.protocol1.durable_receiver import DeferDelivery, DeliveryRefused
from custom_transport.protocol1.live import utc_now
from storage.delegated_task_repository import ClaimOutcome, DelegatedTaskRepository
from storage.team_custody_repository import (
    STATE_CLAIMED,
    STATE_EXPIRED_UNSENT,
    STATE_HANDED_BACK,
    STATE_QUEUED,
    TeamCustodyRepository,
    TeamTaskCustodyRecord,
)

_LOGGER = logging.getLogger(__name__)

DEFAULT_CUSTODY_ACK_WAIT_SECONDS = 60.0
DEFAULT_MAX_BUFFERED_CUSTODY_EVENTS = 2048
CONFIRMATION_TIMEOUT_REASON = "custody_confirmation_timeout"
_EDGE_ROUTE_PREFIX = "edge:"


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
RecoveredClaimCallback = Callable[[str, str, str, Optional[str]], Awaitable[None]]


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
    resolver = getattr(task_manager, "resolve_root_task_id", None)
    if parent_task_id is None:
        if callable(resolver):
            resolved = resolver(info.task.task_id)
            if isinstance(resolved, str) and resolved.strip():
                return resolved.strip()
        return str(info.task.task_id)
    tasks_map = getattr(getattr(task_manager, "task_state", None), "tasks", None)
    if isinstance(tasks_map, dict) and parent_task_id in tasks_map and callable(resolver):
        resolved = resolver(info.task.task_id)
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


class Protocol1CustodyCoordinator:
    """Manage host-side ``awaiting_custody`` state, early-custody buffering, and timeout handbacks."""

    def __init__(
        self,
        *,
        agent_id: str,
        task_manager: Any,
        on_timeout_handback: TimeoutHandbackCallback,
        on_confirmed: Optional[Callable[[str], Any]] = None,
        on_dropped: Optional[Callable[[str, str], Any]] = None,
        ack_wait_seconds: float = DEFAULT_CUSTODY_ACK_WAIT_SECONDS,
        max_buffered_events: int = DEFAULT_MAX_BUFFERED_CUSTODY_EVENTS,
        clock: Callable[[], datetime] = utc_now,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._agent_id = agent_id
        self._task_manager = task_manager
        self._on_timeout_handback = on_timeout_handback
        self._on_confirmed = on_confirmed
        self._on_dropped = on_dropped
        self._ack_wait_seconds = max(0.01, float(ack_wait_seconds))
        self._max_buffered_events = max(16, int(max_buffered_events))
        self._max_watermark_entries = max(256, self._max_buffered_events * 4)
        self._clock = clock
        self._logger = logger
        self._pending_custody: OrderedDict[str, _BufferedCustodyEvent] = OrderedDict()
        self._high_water_sequence: OrderedDict[str, int] = OrderedDict()
        self._min_custody_token: OrderedDict[str, int] = OrderedDict()
        self._dropped_at: OrderedDict[str, datetime] = OrderedDict()
        self._awaiting_meta: dict[str, _AwaitingTaskMeta] = {}
        self._awaiting_timers: dict[str, asyncio.Task[None]] = {}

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

    def record_task_closed(self, task_id: str, *, sequence: Optional[int] = None) -> None:
        """Record a terminal task's high-water sequence and clear any lingering custody state (C25)."""

        self._cancel_timer(task_id)
        self._awaiting_meta.pop(task_id, None)
        self._pending_custody.pop(task_id, None)
        if sequence is not None:
            self._record_high_water_sequence(task_id, sequence)
        else:
            info = self._task_manager.get_task_info(task_id)
            info_seq = int(getattr(info, "custody_sequence", 0) or 0) if info is not None else 0
            if info_seq > 0:
                self._record_high_water_sequence(task_id, info_seq)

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

    async def _invoke_callback(self, callback: Optional[Callable[..., Any]], *args: Any) -> None:
        if callback is None:
            return
        result = callback(*args)
        if inspect.isawaitable(result):
            await result

    def _validate_confirmed_authority(
        self,
        *,
        info: Any,
        meta: Optional[_AwaitingTaskMeta],
        authority_record: Optional[AuthorityTokenRecord],
        authority_bound_type: Optional[str],
        authority_root_task_id: Optional[str],
    ) -> None:
        expected_root = _resolve_root_task_id(self._task_manager, info, meta)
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

        info = self._task_manager.get_task_info(task_id)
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
            return "confirmed"

        self._dropped_at.pop(task_id, None)
        normalized_root = (
            root_task_id.strip() if isinstance(root_task_id, str) and root_task_id.strip() else None
        ) or _resolve_root_task_id(self._task_manager, info, None)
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
                dropped = drop_unconfirmed_protocol1_task(
                    self._task_manager,
                    task_id,
                    sequence=buffered.sequence,
                    require_unconfirmed=False,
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
                    authority_record=buffered.authority_record,
                    authority_bound_type=buffered.authority_bound_type,
                    authority_root_task_id=buffered.authority_root_task_id,
                )
            except DeliveryRefused:
                # Never allow an unauthorized pool task to start from a buffered confirmation.
                if arm_timer:
                    self.arm_confirmation_timer(task_id, delay_seconds=initial_delay_seconds)
                return "awaiting"
            applied = confirm_protocol1_custody(
                self._task_manager,
                task_id,
                custody_token=buffered.custody_token,
                sequence=buffered.sequence,
                custody_window=buffered.custody_window or {},
                owner_person_id=buffered.owner_person_id,
                task_context=buffered.authority_record,
            )
            self._cancel_timer(task_id)
            self._awaiting_meta.pop(task_id, None)
            if applied:
                self._record_high_water_sequence(task_id, buffered.sequence)
                await self._invoke_callback(self._on_confirmed, task_id)
                return "confirmed"
            return "stale"

        if arm_timer:
            self.arm_confirmation_timer(task_id, delay_seconds=initial_delay_seconds)
        return "awaiting"

    def arm_confirmation_timer(self, task_id: str, *, delay_seconds: Optional[float] = None) -> None:
        """Arm (or replace) the confirmation-wait timeout timer for ``task_id``."""

        self._cancel_timer(task_id)
        delay = self._ack_wait_seconds if delay_seconds is None else max(0.0, float(delay_seconds))
        self._awaiting_timers[task_id] = asyncio.create_task(
            self._run_confirmation_timer(task_id, delay),
            name=f"p1_custody_wait_{self._agent_id}_{task_id}",
        )

    async def _run_confirmation_timer(self, task_id: str, delay_seconds: float) -> None:
        try:
            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)
            await self._on_confirmation_timeout(task_id)
        except asyncio.CancelledError:
            return
        except Exception:
            self._logger.exception(
                "Confirmation-wait timeout handler failed for protocol 1 task. "
                "event=protocol1_custody_timeout_handler_failed agent_id=%s task_id=%s",
                self._agent_id,
                task_id,
            )
        finally:
            current = asyncio.current_task()
            if self._awaiting_timers.get(task_id) is current:
                self._awaiting_timers.pop(task_id, None)

    async def _on_confirmation_timeout(self, task_id: str) -> bool:
        """Drop an unconfirmed task after ``ack_wait_seconds`` and emit ``not_started`` handback."""

        info = self._task_manager.get_task_info(task_id)
        info_seq = int(getattr(info, "custody_sequence", 0) or 0) if info is not None else 0
        info_token = int(getattr(info, "custody_token", 0) or 0) if info is not None else 0
        meta = self._awaiting_meta.get(task_id)
        dropped = drop_unconfirmed_protocol1_task(
            self._task_manager,
            task_id,
            sequence=None,
            require_unconfirmed=True,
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
        if meta is not None:
            reply_target, reply_id = meta.reply_target, meta.reply_id
        elif info is not None:
            reply_target, reply_id = _reply_target_from_task_info(info)
        else:
            reply_target, reply_id = "edge", ""

        self._logger.warning(
            "Protocol 1 task confirmation timed out before custody.confirmed; dropping and handing back not_started. "
            "event=protocol1_custody_confirmation_timeout agent_id=%s task_id=%s reply_target=%s "
            "reply_id=%s ack_wait_seconds=%.2f",
            self._agent_id,
            task_id,
            reply_target,
            reply_id or "-",
            self._ack_wait_seconds,
        )
        await self._on_timeout_handback(task_id, reply_target, reply_id)
        await self._invoke_callback(self._on_dropped, task_id, CONFIRMATION_TIMEOUT_REASON)
        return True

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

        high_water = self._high_water_sequence.get(decoded.task_id, 0)
        if decoded.sequence <= high_water:
            return "stale"
        min_token = self._min_custody_token.get(decoded.task_id, 0)
        if decoded.custody_token < min_token:
            self._record_high_water_sequence(decoded.task_id, decoded.sequence)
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

        info = self._task_manager.get_task_info(decoded.task_id)
        if info is None:
            if decoded.task_id in self._dropped_at:
                self._record_high_water_sequence(decoded.task_id, decoded.sequence)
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

        if not info.protocol1_custody:
            self._logger.warning(
                "Ignored custody.confirmed for non-protocol-1 local task. "
                "event=protocol1_custody_confirmed_legacy_ignored agent_id=%s task_id=%s",
                self._agent_id,
                decoded.task_id,
            )
            return "ignored"

        meta = self._awaiting_meta.get(decoded.task_id)
        self._validate_confirmed_authority(
            info=info,
            meta=meta,
            authority_record=decoded.authority_token_record,
            authority_bound_type=authority_bound_type,
            authority_root_task_id=authority_root_task_id,
        )
        applied = confirm_protocol1_custody(
            self._task_manager,
            decoded.task_id,
            custody_token=decoded.custody_token,
            sequence=decoded.sequence,
            custody_window=decoded.custody_window,
            owner_person_id=owner_person_id,
            task_context=decoded.authority_token_record,
        )
        if not applied:
            return "stale"

        self._record_high_water_sequence(decoded.task_id, decoded.sequence)
        self._dropped_at.pop(decoded.task_id, None)
        self._pending_custody.pop(decoded.task_id, None)
        self._cancel_timer(decoded.task_id)
        self._awaiting_meta.pop(decoded.task_id, None)
        await self._invoke_callback(self._on_confirmed, decoded.task_id)
        return "confirmed"

    async def handle_custody_moved(self, decoded: DecodedCustodyMoved) -> str:
        """Apply (or buffer) a verified ``custody.moved`` frame from ``team_services``."""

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

        info = self._task_manager.get_task_info(decoded.task_id)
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

        dropped = drop_unconfirmed_protocol1_task(
            self._task_manager,
            decoded.task_id,
            sequence=decoded.sequence,
            require_unconfirmed=False,
        )
        if not dropped:
            return "stale"

        self._cancel_timer(decoded.task_id)
        self._awaiting_meta.pop(decoded.task_id, None)
        self._record_dropped(
            decoded.task_id,
            sequence=decoded.sequence,
            min_custody_token=max(2, decoded.custody_token + 1),
        )
        await self._invoke_callback(self._on_dropped, decoded.task_id, decoded.reason)
        return "dropped"

    async def rearm_awaiting_tasks_on_startup(
        self,
        *,
        send_recovered_claim: Optional[RecoveredClaimCallback] = None,
    ) -> int:
        """Re-arm confirmation timers (and optionally resend recovered ``task.claimed``) after restart."""

        now = self._clock()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        rearmed = 0
        for task_id, info in list(self._task_manager.task_state.tasks.items()):
            if not getattr(info, "protocol1_custody", False) or not getattr(info, "awaiting_custody", False):
                continue
            reply_target, reply_id = _reply_target_from_task_info(info)
            root_task_id = _resolve_root_task_id(self._task_manager, info, None)
            parent_task_id = getattr(info.task, "parent_task_id", None)
            origin = _origin_for_task(info, None)
            remaining = self._ack_wait_seconds
            raw_since = getattr(info, "awaiting_custody_since", None)
            if isinstance(raw_since, str) and raw_since.strip():
                with contextlib.suppress(Exception):
                    since = parse_timestamp(raw_since)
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
        return rearmed

    async def close(self) -> None:
        """Cancel all active confirmation-wait timers cleanly on shutdown."""

        timers = list(self._awaiting_timers.values())
        self._awaiting_timers.clear()
        for timer in timers:
            if not timer.done():
                timer.cancel()
        if timers:
            await asyncio.gather(*timers, return_exceptions=True)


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
    logger: logging.Logger = _LOGGER,
) -> str:
    """Verify sender and ``custody_token`` on a delegated ``task.result`` (raises ``DeliveryRefused``)."""

    row = team_custody_repo.get(team_id, task_id)
    if row is not None:
        if not sender_agent_id or row.holder_agent_id != sender_agent_id:
            logger.warning(
                "Requester refused delegated task.result from non-holder agent. "
                "event=requester_task_result_not_holder team_id=%s task_id=%s sender=%s expected_holder=%s",
                team_id,
                task_id,
                sender_agent_id or "-",
                row.holder_agent_id or "-",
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
        if record is not None and sender_agent_id and record.holder_agent_id == sender_agent_id:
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
    logger: logging.Logger = _LOGGER,
) -> VerifiedTaskProvenance:
    """Verify holder and provenance for a worker ``task.report`` or ``task.question`` (C03).

    Accepts ``sender_agent_id == row.holder_agent_id`` on both ``claimed`` and terminal
    ``team_services_task_custody`` rows (so post-``task.result`` reports still verify using
    immutable provenance columns after ``authority_token_json`` is scrubbed), and falls back
    to ``ScheduleStore.worker_records.for_task`` for local permit-backed scheduled worker runs.
    """

    row: Optional[TeamTaskCustodyRecord] = team_custody_repo.get(team_id, task_id)
    if row is not None:
        if (
            not sender_agent_id
            or row.holder_agent_id != sender_agent_id
            or row.state in {STATE_QUEUED, STATE_HANDED_BACK, STATE_EXPIRED_UNSENT}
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


def verify_requester_task_handback(
    team_custody_repo: TeamCustodyRepository,
    delegated_repo: DelegatedTaskRepository,
    *,
    team_id: str,
    decoded: DecodedTaskHandback,
    defer_delay_seconds: float = 0.25,
    logger: logging.Logger = _LOGGER,
) -> bool:
    """Verify a worker ``task.handback`` against ``team_services_task_custody`` and requeue holder state.

    Returns ``True`` when the requester should redispatch a fresh ``task.request``, ``False``
    when the handback is already superseded or closed, raises ``DeferDelivery`` while waiting
    for ``team_services`` to commit pending claim/handback copies, and raises ``DeliveryRefused``
    for unauthorized senders or stale custody tokens (C26).
    """

    row = team_custody_repo.get(team_id, decoded.task_id)
    if row is None:
        raise DeliveryRefused("task_unknown", task_id=decoded.task_id)
    if row.is_terminal:
        return False
    current_token = row.custody_token if row.custody_token >= 1 else None
    if row.state == STATE_QUEUED:
        if decoded.sender_agent_id and row.prior_holder_agent_id == decoded.sender_agent_id:
            # Already handed back by this worker and redispatched back to STATE_QUEUED.
            return False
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
            return False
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
        requeued = delegated_repo.mark_requeued(
            team_id=team_id,
            task_id=decoded.task_id,
            publish_sequence=None,
            from_holder_agent_id=decoded.sender_agent_id,
        )
        return requeued is not None
    raise DeliveryRefused("not_holder", task_id=decoded.task_id, current_custody_token=current_token)


__all__ = [
    "CONFIRMATION_TIMEOUT_REASON",
    "DEFAULT_CUSTODY_ACK_WAIT_SECONDS",
    "DEFAULT_MAX_BUFFERED_CUSTODY_EVENTS",
    "Protocol1CustodyCoordinator",
    "RecoveredClaimCallback",
    "TimeoutHandbackCallback",
    "VerifiedTaskProvenance",
    "verify_report_or_question_holder",
    "verify_requester_task_claimed",
    "verify_requester_task_handback",
    "verify_requester_task_result_holder",
]

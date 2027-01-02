"""Resumable per-user SSE event broker and stream for /api/workspace/events/stream.

Design invariants:
- Cursors have the form ``ws1:<stream_id>:<state_seq>:<transcript_cursor>``.
  ``thread.message`` events page directly from the durable transcript store
  (``application.transcripts.list_events``) in bounded batches without entering
  the in-memory ring buffer, so long disconnects never overflow and durable
  message resume survives broker restarts.
- ``thread.status``, ``inbox.*``, ``objective.updated``, and ``task.updated``
  are snapshot-diffed domains stored in a bounded per-user ring buffer
  (bounded by both ``MAX_STATE_EVENTS_PER_USER`` and
  ``MAX_STATE_EVENT_BYTES_PER_USER``). They reflect latest state rather than every
  intermediate transition. Within a single ``stream_id``, ``seq``
  (``state_seq + transcript_seq``) is strictly monotonic. On a broker restart
  or idle-eviction (new ``stream_id``), the stream replays missed durable
  messages first and then emits one single atomic ``event: resync`` frame with
  its own cursor carrying all current domain snapshots plus ``stale_domains``
  for any probe that failed during resync.
- All domain probes run OUTSIDE the per-user lock with individual timeouts so a
  slow or failing backend never blocks replay, heartbeats, or other domains.
  Each domain tracks its own running future so a timed-out probe cannot pile up
  worker threads in the default executor, and repeated failures apply bounded
  backoff.
- Dirty flags are captured and cleared BEFORE probing so a ``notify()`` arriving
  mid-probe is preserved for the next refresh. Subscribers wake via a monotonic
  generation counter on an ``asyncio.Condition`` so one tab never clears a
  wakeup meant for another.
- ``thread.status`` reuses ``conversation.read_owner_threads_for_states`` and
  ``conversation.build_owner_thread_states`` so coordination refreshes stay
  active even when an external workspace client is the only viewer.
- Objective and task probes run only when the user already has an existing Web
  Chat thread (never fabricating synthetic sessions) and always use
  ``chat_id='web-chat'``.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
import functools
import hashlib
import json
import logging
import re
import secrets
import time
from typing import Any

from aiohttp import web

from assistant_gateway.application.access_inbox_ports import NoticeQuery
from assistant_gateway.application.route_context import GatewayRouteContextV1
from assistant_gateway.application.transcript_service import TranscriptCursorError
from assistant_gateway.application.website_application import (
    WEB_CHAT_CHAT_ID,
    WebTaskListRequestV1,
    WebsiteGatewayApplication,
)
from assistant_gateway.interactive_apps.website_handlers.conversation import (
    build_owner_thread_states,
    read_owner_threads_for_states,
)
from assistant_gateway.interactive_apps.website_handlers.workspace_auth import (
    WorkspaceAuthSupport,
)
from custom_messages.contracts.common_v1 import contract_sha256
from custom_messages.contracts.runtime_v1 import DELIVERY_CHANNEL_WEBSITE

LOGGER = logging.getLogger(__name__)

CURSOR_VERSION = "ws1"
_STREAM_ID_RE = re.compile(r"^ws_[0-9a-f]{12}$")
_SEQ_RE = re.compile(r"^[0-9]{1,19}$")
_TRANSCRIPT_CURSOR_RE = re.compile(r"^[A-Za-z0-9_-]{1,4000}$")
_EMPTY_TASK_INVENTORY_DIGEST = contract_sha256({"tasks": []})

MAX_USERS_IN_BROKER = 512
MAX_STATE_EVENTS_PER_USER = 1000
MAX_STATE_EVENT_BYTES_PER_USER = 1024 * 1024
MAX_PROBED_TASK_AGENTS = 16
TRANSCRIPT_PAGE_LIMIT = 100
MAX_BACKOFF_MULTIPLIER = 4

DEFAULT_POLL_INTERVAL_SECONDS = 1.0
DEFAULT_THREAD_STATUS_INTERVAL_SECONDS = 2.0
DEFAULT_INBOX_INTERVAL_SECONDS = 5.0
DEFAULT_OBJECTIVES_INTERVAL_SECONDS = 15.0
DEFAULT_TASKS_INTERVAL_SECONDS = 15.0
DEFAULT_HEARTBEAT_SECONDS = 15.0
DEFAULT_PROBE_TIMEOUT_SECONDS = 3.0
DEFAULT_WRITE_TIMEOUT_SECONDS = 10.0
PROBE_ERROR_LOG_INTERVAL_SECONDS = 60.0

DOMAIN_THREAD_STATUS = "thread_status"
DOMAIN_INBOX = "inbox"
DOMAIN_OBJECTIVES = "objectives"
DOMAIN_TASKS = "tasks"
ALL_SNAPSHOT_DOMAINS: tuple[str, ...] = (
    DOMAIN_THREAD_STATUS,
    DOMAIN_INBOX,
    DOMAIN_OBJECTIVES,
    DOMAIN_TASKS,
)


class WorkspaceEventCursorError(ValueError):
    """Raised when a client supplies a syntactically malformed cursor."""


class WorkspaceCursorResetRequired(RuntimeError):
    """Raised when a client cursor can no longer be resumed incrementally."""

    def __init__(self, reason: str, *, current_cursor: str) -> None:
        super().__init__(reason)
        self.reason = reason
        self.current_cursor = current_cursor


@dataclass(frozen=True)
class WorkspaceCursor:
    """Parsed components of a ``ws1:<stream_id>:<state_seq>:<transcript_cursor>`` cursor."""

    stream_id: str
    state_seq: int
    transcript_cursor: str

    def format(self) -> str:
        return format_workspace_cursor(
            stream_id=self.stream_id,
            state_seq=self.state_seq,
            transcript_cursor=self.transcript_cursor,
        )


def format_workspace_cursor(
    *,
    stream_id: str,
    state_seq: int,
    transcript_cursor: str,
) -> str:
    return f"{CURSOR_VERSION}:{stream_id}:{int(state_seq)}:{transcript_cursor}"


def parse_workspace_cursor(raw_cursor: str) -> WorkspaceCursor:
    """Strictly parse a ``ws1:<stream_id>:<state_seq>:<transcript_cursor>`` cursor."""

    text = str(raw_cursor or "").strip()
    parts = text.split(":", 3)
    if len(parts) != 4 or parts[0] != CURSOR_VERSION:
        raise WorkspaceEventCursorError("Event cursor format is invalid.")
    _, stream_id, raw_seq, transcript_cursor = parts
    if not _STREAM_ID_RE.fullmatch(stream_id):
        raise WorkspaceEventCursorError("Event cursor stream_id is invalid.")
    if not _SEQ_RE.fullmatch(raw_seq):
        raise WorkspaceEventCursorError(
            "Event cursor sequence must be a non-negative ASCII integer."
        )
    if not _TRANSCRIPT_CURSOR_RE.fullmatch(transcript_cursor):
        raise WorkspaceEventCursorError("Event cursor transcript segment is invalid.")
    return WorkspaceCursor(
        stream_id=stream_id,
        state_seq=int(raw_seq),
        transcript_cursor=transcript_cursor,
    )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _stable_digest_and_size(value: Any) -> tuple[str, int]:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), len(encoded)


def _stable_digest(value: Any) -> str:
    return _stable_digest_and_size(value)[0]


@dataclass(frozen=True)
class WorkspaceStateEvent:
    """One non-transcript state-change event stored in the bounded per-user ring buffer."""

    state_seq: int
    event_type: str
    timestamp: str
    data: dict[str, Any]
    size_bytes: int = 0


@dataclass
class _ProbeSnapshot:
    thread_status: dict[str, Any] | None = None
    inbox_waiting: dict[str, dict[str, Any]] | None = None
    inbox_counts: dict[str, int] | None = None
    inbox_resolved: dict[str, dict[str, Any] | None] = field(default_factory=dict)
    objectives: dict[str, dict[str, Any]] | None = None
    tasks_by_agent: dict[str, dict[str, Any]] | None = None
    tasks_failed_agents: set[str] = field(default_factory=set)
    succeeded_domains: set[str] = field(default_factory=set)
    failed_domains: set[str] = field(default_factory=set)


class UserEventStream:
    """Per-user state-change journal and shared deduplicated domain poller."""

    def __init__(
        self,
        owner: str,
        *,
        max_events: int = MAX_STATE_EVENTS_PER_USER,
        max_event_bytes: int = MAX_STATE_EVENT_BYTES_PER_USER,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.owner = owner
        self.stream_id = f"ws_{secrets.token_hex(6)}"
        self._max_events = max(1, int(max_events))
        self._max_event_bytes = max(1, int(max_event_bytes))
        self._clock = clock
        self._state_lock = asyncio.Lock()
        self._events: deque[WorkspaceStateEvent] = deque()
        self._events_bytes: int = 0
        self._latest_state_seq: int = 0
        self._initialized: bool = False
        self._subscribers: int = 0
        self._wakeup_cond = asyncio.Condition()
        self._wakeup_generation: int = 0
        self._notify_tasks: set[asyncio.Task[None]] = set()
        self._dirty_domains: set[str] = set()
        self._dirty_generation: int = 0
        self._last_probed_at: dict[str, float] = {}
        self._domain_failures: dict[str, int] = {}
        self._domain_inflight: dict[str, asyncio.Task[Any]] = {}
        self._last_error_logged_at: dict[str, float] = {}
        self._inflight_refresh: asyncio.Task[None] | None = None
        self._inflight_force_all: bool = False
        self._inflight_dirty_gen: int = 0

        # Current authoritative snapshots for snapshot-diffed domains.
        self._thread_status_digest: str | None = None
        self._thread_status_payload: dict[str, Any] | None = None
        self._inbox_waiting: dict[str, str] = {}
        self._inbox_waiting_cards: dict[str, dict[str, Any]] = {}
        self._inbox_counts: dict[str, int] | None = None
        self._objectives: dict[str, tuple[str, dict[str, Any]]] = {}
        self._objectives_loaded: bool = False
        self._tasks_by_agent: dict[str, tuple[str, dict[str, Any]]] = {}
        self._stale_domains: set[str] = set()
        self._last_access_at: float = float(clock())

    @property
    def latest_state_seq(self) -> int:
        return self._latest_state_seq

    @property
    def oldest_retained_seq(self) -> int:
        if not self._events:
            return self._latest_state_seq + 1
        return self._events[0].state_seq

    @property
    def retained_bytes(self) -> int:
        return self._events_bytes

    @property
    def subscribers(self) -> int:
        return self._subscribers

    @property
    def wakeup_generation(self) -> int:
        return self._wakeup_generation

    def add_subscriber(self) -> None:
        self._subscribers += 1
        self._last_access_at = float(self._clock())

    def remove_subscriber(self) -> None:
        self._subscribers = max(0, self._subscribers - 1)
        self._last_access_at = float(self._clock())

    def mark_dirty(self, domains: tuple[str, ...] | None = None) -> None:
        targets = domains if domains is not None else ALL_SNAPSHOT_DOMAINS
        self._dirty_domains.update(targets)
        self._dirty_generation += 1
        for domain in targets:
            self._domain_failures.pop(domain, None)
        self._bump_wakeup()

    def _bump_wakeup(self) -> None:
        self._wakeup_generation += 1
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _notify_all() -> None:
            async with self._wakeup_cond:
                self._wakeup_cond.notify_all()

        task = loop.create_task(_notify_all())
        self._notify_tasks.add(task)
        task.add_done_callback(self._notify_tasks.discard)

    async def wait_for_generation(self, seen_generation: int, timeout: float) -> tuple[int, bool]:
        """Wait until ``wakeup_generation`` advances past ``seen_generation`` or ``timeout`` elapses."""

        if self._wakeup_generation != seen_generation:
            return self._wakeup_generation, True
        try:
            async with self._wakeup_cond:
                await asyncio.wait_for(
                    self._wakeup_cond.wait_for(
                        lambda: self._wakeup_generation != seen_generation
                    ),
                    timeout=max(0.01, timeout),
                )
            return self._wakeup_generation, True
        except TimeoutError:
            return self._wakeup_generation, False

    def events_after(self, after_state_seq: int) -> list[WorkspaceStateEvent]:
        """Return retained state events strictly after ``after_state_seq``."""

        if after_state_seq > self._latest_state_seq:
            raise WorkspaceCursorResetRequired(
                "Event cursor sequence is ahead of the current stream.",
                current_cursor="",
            )
        if after_state_seq < self.oldest_retained_seq - 1:
            raise WorkspaceCursorResetRequired(
                "Event cursor fell behind the retained event window.",
                current_cursor="",
            )
        return [ev for ev in self._events if ev.state_seq > after_state_seq]

    def resync_payload(self) -> dict[str, Any]:
        """Build one atomic full-state resync payload for all snapshot domains."""

        inbox_block: dict[str, Any] | None = None
        if self._inbox_counts is not None:
            inbox_block = {
                "counts": dict(self._inbox_counts),
                "pending_request_ids": sorted(self._inbox_waiting_cards.keys()),
                "requests": [
                    dict(card)
                    for _, card in sorted(self._inbox_waiting_cards.items())
                ],
            }
        objectives_list: list[dict[str, Any]] | None = (
            [dict(self._objectives[obj_id][1]) for obj_id in sorted(self._objectives.keys())]
            if self._objectives_loaded
            else None
        )
        tasks_map = {
            agent_id: dict(self._tasks_by_agent[agent_id][1])
            for agent_id in sorted(self._tasks_by_agent.keys())
        }
        return {
            "thread_status": (
                dict(self._thread_status_payload)
                if self._thread_status_payload is not None
                else None
            ),
            "inbox": inbox_block,
            "objectives": objectives_list,
            "tasks_by_agent": tasks_map,
            "stale_domains": sorted(self._stale_domains),
        }

    def _evict_bytes_locked(
        self,
        *,
        protect_from_seq: int | None = None,
    ) -> None:
        """Trim oldest retained events until within ``_max_event_bytes``.

        Never evicts the sole newest event, and when ``protect_from_seq`` is
        given, never evicts events added by the current refresh so a single
        large snapshot refresh does not disconnect an up-to-date reader (C40).
        """

        while len(self._events) > 1 and self._events_bytes > self._max_event_bytes:
            oldest = self._events[0]
            if protect_from_seq is not None and oldest.state_seq >= protect_from_seq:
                break
            evicted = self._events.popleft()
            self._events_bytes = max(0, self._events_bytes - evicted.size_bytes)

    def _append_locked(
        self,
        event_type: str,
        data: dict[str, Any],
        *,
        size_bytes: int | None = None,
        evict_bytes: bool = True,
    ) -> WorkspaceStateEvent:
        self._latest_state_seq += 1
        measured_bytes = (
            max(0, int(size_bytes))
            if size_bytes is not None
            else len(
                json.dumps(data, separators=(",", ":"), default=str).encode("utf-8")
            )
        )
        event = WorkspaceStateEvent(
            state_seq=self._latest_state_seq,
            event_type=event_type,
            timestamp=_utc_now_iso(),
            data=data,
            size_bytes=measured_bytes,
        )
        while len(self._events) >= self._max_events:
            evicted = self._events.popleft()
            self._events_bytes = max(0, self._events_bytes - evicted.size_bytes)
        self._events.append(event)
        self._events_bytes += event.size_bytes
        if evict_bytes:
            self._evict_bytes_locked()
        return event


class WorkspaceEventBroker:
    """Coordinate per-user SSE event streams with staggered, isolated domain polling."""

    def __init__(
        self,
        *,
        application: WebsiteGatewayApplication,
        auth: WorkspaceAuthSupport,
        max_users: int = MAX_USERS_IN_BROKER,
        max_events_per_user: int = MAX_STATE_EVENTS_PER_USER,
        max_event_bytes_per_user: int = MAX_STATE_EVENT_BYTES_PER_USER,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        thread_status_interval_seconds: float = DEFAULT_THREAD_STATUS_INTERVAL_SECONDS,
        inbox_interval_seconds: float = DEFAULT_INBOX_INTERVAL_SECONDS,
        objectives_interval_seconds: float = DEFAULT_OBJECTIVES_INTERVAL_SECONDS,
        tasks_interval_seconds: float = DEFAULT_TASKS_INTERVAL_SECONDS,
        heartbeat_seconds: float = DEFAULT_HEARTBEAT_SECONDS,
        probe_timeout_seconds: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
        write_timeout_seconds: float = DEFAULT_WRITE_TIMEOUT_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        logger: logging.Logger | None = None,
    ) -> None:
        self.application = application
        self.auth = auth
        self._max_users = max(1, int(max_users))
        self._max_events_per_user = max(1, int(max_events_per_user))
        self._max_event_bytes_per_user = max(1, int(max_event_bytes_per_user))
        self.poll_interval_seconds = max(0.01, float(poll_interval_seconds))
        self._domain_intervals: dict[str, float] = {
            DOMAIN_THREAD_STATUS: max(0.0, float(thread_status_interval_seconds)),
            DOMAIN_INBOX: max(0.0, float(inbox_interval_seconds)),
            DOMAIN_OBJECTIVES: max(0.0, float(objectives_interval_seconds)),
            DOMAIN_TASKS: max(0.0, float(tasks_interval_seconds)),
        }
        self.heartbeat_seconds = max(0.05, float(heartbeat_seconds))
        self.probe_timeout_seconds = max(0.05, float(probe_timeout_seconds))
        self.write_timeout_seconds = max(0.5, float(write_timeout_seconds))
        self._clock = clock
        self._logger = logger or LOGGER
        self._streams: OrderedDict[str, UserEventStream] = OrderedDict()
        self._last_cap_warn_at: float | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closing: bool = False

    @property
    def closing(self) -> bool:
        return self._closing

    async def close(self, _app: web.Application | None = None) -> None:
        """Stop all open SSE streams and cancel/drain tracked background tasks on shutdown (F7/C27)."""

        self._closing = True
        streams = list(self._streams.values())
        pending: list[asyncio.Task[Any]] = []
        for stream in streams:
            if stream._inflight_refresh is not None and not stream._inflight_refresh.done():
                pending.append(stream._inflight_refresh)
            for probe_task in list(stream._domain_inflight.values()):
                if not probe_task.done():
                    pending.append(probe_task)
            for notify_task in list(stream._notify_tasks):
                if not notify_task.done():
                    pending.append(notify_task)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        # Wake every waiting stream directly AFTER cancelling tracked tasks so the
        # wake-up itself is never cancelled before wait_for_generation observes it (C27).
        for stream in streams:
            stream._wakeup_generation += 1
            async with stream._wakeup_cond:
                stream._wakeup_cond.notify_all()

    def _capture_loop(self) -> None:
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            return

    def stream_for(self, owner: str) -> UserEventStream:
        """Return or create the per-user ``UserEventStream`` with idle LRU bounding."""

        self._capture_loop()
        existing = self._streams.get(owner)
        if existing is not None:
            self._streams.move_to_end(owner)
            existing._last_access_at = float(self._clock())
            return existing
        while len(self._streams) >= self._max_users:
            evicted = False
            for candidate_owner, candidate in list(self._streams.items()):
                if candidate.subscribers == 0:
                    self._streams.pop(candidate_owner, None)
                    evicted = True
                    break
            if not evicted:
                now = float(self._clock())
                if (
                    self._last_cap_warn_at is None
                    or (now - self._last_cap_warn_at) >= PROBE_ERROR_LOG_INTERVAL_SECONDS
                ):
                    self._last_cap_warn_at = now
                    self._logger.warning(
                        "Workspace event broker exceeded max_users because all streams "
                        "have active subscribers. event=workspace_api_broker_cap_exceeded "
                        "active_streams=%d max_users=%d",
                        len(self._streams),
                        self._max_users,
                    )
                break
        created = UserEventStream(
            owner,
            max_events=self._max_events_per_user,
            max_event_bytes=self._max_event_bytes_per_user,
            clock=self._clock,
        )
        self._streams[owner] = created
        return created

    def _notify_on_loop(
        self,
        owner: str,
        domains: tuple[str, ...] | None,
    ) -> None:
        stream = self._streams.get(owner)
        if stream is not None:
            stream.mark_dirty(domains)

    def notify(
        self,
        owner: str,
        *,
        domains: tuple[str, ...] | None = None,
    ) -> None:
        """Wake active SSE subscribers for ``owner`` safely from either the loop or a worker thread."""

        loop = self._loop
        if loop is not None and not loop.is_closed():
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is not loop:
                loop.call_soon_threadsafe(self._notify_on_loop, owner, domains)
                return
        self._notify_on_loop(owner, domains)

    @staticmethod
    def _has_runnable_dirty_domains(stream: UserEventStream) -> bool:
        """Return True only when at least one dirty domain is not blocked in _domain_inflight (C26)."""

        for domain in stream._dirty_domains:
            running = stream._domain_inflight.get(domain)
            if running is None or running.done():
                return True
        return False

    async def refresh_owner(
        self,
        owner: str,
        *,
        force_all: bool = False,
        baseline_only: bool = False,
    ) -> UserEventStream:
        """Run one deduplicated domain refresh for ``owner`` with probes outside the lock (F9/C26/C27/C30)."""

        stream = self.stream_for(owner)
        dirty_repeats = 0
        force_all_waits = 0
        while not self._closing:
            inflight = stream._inflight_refresh
            if inflight is not None and not inflight.done():
                inflight_was_full = stream._inflight_force_all
                seen_dirty_gen = stream._inflight_dirty_gen
                try:
                    await asyncio.shield(inflight)
                except asyncio.CancelledError:
                    current = asyncio.current_task()
                    if self._closing and (current is None or current.cancelling() == 0):
                        return stream
                    raise
                if self._closing:
                    return stream
                if force_all and not inflight_was_full:
                    if force_all_waits >= 3:
                        return stream
                    force_all_waits += 1
                    continue
                if (
                    not baseline_only
                    and dirty_repeats < 2
                    and stream._dirty_generation != seen_dirty_gen
                    and self._has_runnable_dirty_domains(stream)
                ):
                    force_all = False
                    dirty_repeats += 1
                    continue
                return stream

            seen_dirty_gen = stream._dirty_generation
            task = asyncio.create_task(
                self._run_refresh(
                    stream,
                    force_all=force_all,
                    baseline_only=baseline_only,
                )
            )
            stream._inflight_refresh = task
            stream._inflight_force_all = force_all
            stream._inflight_dirty_gen = seen_dirty_gen

            def _on_refresh_done(
                done_task: asyncio.Task[None],
                target: UserEventStream = stream,
            ) -> None:
                if target._inflight_refresh is done_task:
                    target._inflight_refresh = None
                    target._inflight_force_all = False
                    target._inflight_dirty_gen = 0
                if not done_task.cancelled():
                    exc = done_task.exception()
                    if exc is not None:
                        self._logger.warning(
                            "Workspace event refresh failed. "
                            "event=workspace_api_refresh_failed canonical_user_id=%s",
                            target.owner,
                            exc_info=exc,
                        )

            task.add_done_callback(_on_refresh_done)
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if self._closing and (current is None or current.cancelling() == 0):
                    return stream
                raise
            if (
                self._closing
                or baseline_only
                or dirty_repeats >= 2
                or stream._dirty_generation == seen_dirty_gen
                or not self._has_runnable_dirty_domains(stream)
            ):
                return stream
            force_all = False
            dirty_repeats += 1
        return stream

    async def _run_refresh(
        self,
        stream: UserEventStream,
        *,
        force_all: bool,
        baseline_only: bool,
    ) -> None:
        now = float(self._clock())
        async with stream._state_lock:
            is_first = not stream._initialized
            due_domains = self._select_due_domains_locked(
                stream, now=now, force_all=(force_all or is_first)
            )
            # Capture and clear dirty flags BEFORE probing so any notify() arriving
            # while probes are running survives into the next refresh (C14).
            stream._dirty_domains.difference_update(due_domains)
            previous_waiting_ids = set(stream._inbox_waiting.keys())
        if not due_domains:
            return

        snapshot = await self._collect_probes(
            stream,
            due_domains=due_domains,
            previous_waiting_ids=previous_waiting_ids,
        )

        # If thread status changed and objectives/tasks were not already probed,
        # refresh objectives/tasks promptly (C03) without clobbering inflight probes.
        extra_domains: list[str] = []
        if (
            not is_first
            and not baseline_only
            and snapshot.thread_status is not None
            and _stable_digest(snapshot.thread_status) != stream._thread_status_digest
        ):
            async with stream._state_lock:
                for candidate in (DOMAIN_OBJECTIVES, DOMAIN_TASKS):
                    if candidate in due_domains:
                        continue
                    running = stream._domain_inflight.get(candidate)
                    if running is not None and not running.done():
                        self._log_probe_stalled(stream, candidate)
                        continue
                    extra_domains.append(candidate)
                if extra_domains:
                    stream._dirty_domains.difference_update(extra_domains)
        if extra_domains:
            extra_snapshot = await self._collect_probes(
                stream,
                due_domains=tuple(extra_domains),
                previous_waiting_ids=previous_waiting_ids,
            )
            if extra_snapshot.objectives is not None:
                snapshot.objectives = extra_snapshot.objectives
            if extra_snapshot.tasks_by_agent is not None:
                snapshot.tasks_by_agent = extra_snapshot.tasks_by_agent
                snapshot.tasks_failed_agents = extra_snapshot.tasks_failed_agents
            snapshot.succeeded_domains.update(extra_snapshot.succeeded_domains)
            snapshot.failed_domains.update(extra_snapshot.failed_domains)

        completed_at = float(self._clock())
        async with stream._state_lock:
            emit_diffs = (not baseline_only) and stream._initialized
            emitted_any = self._apply_snapshot_locked(
                stream,
                snapshot=snapshot,
                emit_diffs=emit_diffs,
            )
            for domain in snapshot.succeeded_domains:
                stream._last_probed_at[domain] = completed_at
                stream._domain_failures.pop(domain, None)
                if domain == DOMAIN_TASKS and snapshot.tasks_failed_agents:
                    # Partial per-agent task failure leaves the tasks snapshot incomplete.
                    stream._stale_domains.add(DOMAIN_TASKS)
                else:
                    stream._stale_domains.discard(domain)
            for domain in snapshot.failed_domains:
                stream._last_probed_at[domain] = completed_at
                stream._domain_failures[domain] = min(
                    MAX_BACKOFF_MULTIPLIER,
                    stream._domain_failures.get(domain, 0) + 1,
                )
                stream._stale_domains.add(domain)
            stream._initialized = True
            if emitted_any:
                stream._bump_wakeup()

    def _select_due_domains_locked(
        self,
        stream: UserEventStream,
        *,
        now: float,
        force_all: bool,
    ) -> tuple[str, ...]:
        due: list[str] = []
        for domain in ALL_SNAPSHOT_DOMAINS:
            # Skip any domain whose previous probe task is still blocked (C15).
            running = stream._domain_inflight.get(domain)
            if running is not None and not running.done():
                self._log_probe_stalled(stream, domain)
                continue
            if force_all or domain in stream._dirty_domains:
                due.append(domain)
                continue
            last = stream._last_probed_at.get(domain)
            failures = stream._domain_failures.get(domain, 0)
            multiplier = 1 << min(failures, 2) if failures > 0 else 1
            interval = self._domain_intervals[domain] * multiplier
            if last is None or (now - last) >= interval:
                due.append(domain)
        return tuple(due)

    async def _run_domain_probe(
        self,
        stream: UserEventStream,
        domain: str,
        coro_factory: Callable[[], Any],
        *,
        timeout_seconds: float | None = None,
    ) -> tuple[bool, Any]:
        """Run one domain probe tracked in ``stream._domain_inflight`` without canceling running threads."""

        running = stream._domain_inflight.get(domain)
        if running is not None and not running.done():
            self._log_probe_stalled(stream, domain)
            return False, None
        task: asyncio.Task[Any] = asyncio.create_task(coro_factory())
        stream._domain_inflight[domain] = task
        caller_detached = False

        def _on_probe_done(done_task: asyncio.Task[Any]) -> None:
            if stream._domain_inflight.get(domain) is done_task:
                stream._domain_inflight.pop(domain, None)
            if not done_task.cancelled():
                exc = done_task.exception()
                if exc is not None and caller_detached:
                    self._log_probe_failure(stream, domain)
            if caller_detached and not self._closing and domain in stream._dirty_domains:
                stream._bump_wakeup()

        task.add_done_callback(_on_probe_done)
        effective_timeout = (
            self.probe_timeout_seconds
            if timeout_seconds is None
            else max(0.05, float(timeout_seconds))
        )
        try:
            result = await asyncio.wait_for(
                asyncio.shield(task),
                timeout=effective_timeout,
            )
            return True, result
        except TimeoutError:
            caller_detached = True
            self._log_probe_failure(stream, domain)
            if task.done() and not self._closing and domain in stream._dirty_domains:
                stream._bump_wakeup()
            return False, None
        except asyncio.CancelledError:
            caller_detached = True
            raise
        except Exception:
            self._log_probe_failure(stream, domain)
            return False, None
        finally:
            if task.done() and stream._domain_inflight.get(domain) is task:
                stream._domain_inflight.pop(domain, None)

    async def _collect_probes(
        self,
        stream: UserEventStream,
        *,
        due_domains: tuple[str, ...],
        previous_waiting_ids: set[str],
    ) -> _ProbeSnapshot:
        owner = stream.owner
        snapshot = _ProbeSnapshot()
        thread_session_key: str | None = None
        default_session_failed = False
        if DOMAIN_OBJECTIVES in due_domains or DOMAIN_TASKS in due_domains:
            ok, resolved_key = await self._run_domain_probe(
                stream,
                "default_session",
                lambda: asyncio.to_thread(self.auth.default_session_key, owner),
            )
            if ok:
                thread_session_key = resolved_key
            else:
                default_session_failed = True
                if DOMAIN_OBJECTIVES in due_domains:
                    snapshot.failed_domains.add(DOMAIN_OBJECTIVES)
                if DOMAIN_TASKS in due_domains:
                    snapshot.failed_domains.add(DOMAIN_TASKS)

        probe_coros: list[Any] = []
        probe_names: list[str] = []
        if DOMAIN_THREAD_STATUS in due_domains:
            probe_names.append(DOMAIN_THREAD_STATUS)
            probe_coros.append(
                self._run_domain_probe(
                    stream,
                    DOMAIN_THREAD_STATUS,
                    lambda: self._probe_thread_status(stream),
                )
            )
        if DOMAIN_INBOX in due_domains:
            probe_names.append(DOMAIN_INBOX)
            probe_coros.append(
                self._run_domain_probe(
                    stream,
                    DOMAIN_INBOX,
                    lambda: self._probe_inbox(stream, previous_waiting_ids),
                )
            )
        if DOMAIN_OBJECTIVES in due_domains and not default_session_failed:
            if thread_session_key is not None:
                probe_names.append(DOMAIN_OBJECTIVES)
                probe_coros.append(
                    self._run_domain_probe(
                        stream,
                        DOMAIN_OBJECTIVES,
                        functools.partial(self._probe_objectives, stream, thread_session_key),
                    )
                )
            else:
                # No existing Web Chat thread (active or archived) -> clear cached objectives without fabricating a session (C01/F8/C42).
                snapshot.objectives = {}
                snapshot.succeeded_domains.add(DOMAIN_OBJECTIVES)
        if DOMAIN_TASKS in due_domains and not default_session_failed:
            if thread_session_key is not None:
                probe_names.append(DOMAIN_TASKS)
                probe_coros.append(
                    self._run_domain_probe(
                        stream,
                        DOMAIN_TASKS,
                        functools.partial(self._probe_tasks, stream, thread_session_key),
                        # Give outer task wrapper headroom above inner per-agent timeouts so
                        # one hanging agent hits its own timeout while healthy agents succeed (F8).
                        timeout_seconds=(self.probe_timeout_seconds * 2.0) + 0.1,
                    )
                )
            else:
                # No existing Web Chat thread (active or archived) -> clear cached tasks without fabricating a session (C01/F8/C42).
                snapshot.tasks_by_agent = {}
                snapshot.succeeded_domains.add(DOMAIN_TASKS)

        if not probe_coros:
            return snapshot
        results = await asyncio.gather(*probe_coros)
        for name, (ok, result) in zip(probe_names, results, strict=True):
            if not ok:
                snapshot.failed_domains.add(name)
                continue
            snapshot.succeeded_domains.add(name)
            if name == DOMAIN_THREAD_STATUS:
                snapshot.thread_status = result
            elif name == DOMAIN_INBOX:
                waiting, counts, resolved = result
                snapshot.inbox_waiting = waiting
                snapshot.inbox_counts = counts
                snapshot.inbox_resolved = resolved
            elif name == DOMAIN_OBJECTIVES:
                snapshot.objectives = result
            elif name == DOMAIN_TASKS:
                tasks_map, failed_agents = result
                snapshot.tasks_by_agent = tasks_map
                snapshot.tasks_failed_agents = failed_agents
        return snapshot

    async def _probe_thread_status(self, stream: UserEventStream) -> dict[str, Any]:
        """Reuse the shared thread-state helper so coordination refreshes stay active (C16)."""

        owner = stream.owner
        listed, saved_ask_refs = await asyncio.to_thread(
            read_owner_threads_for_states, self.application, owner
        )
        states = await build_owner_thread_states(
            self.application,
            owner=owner,
            listed=listed,
            saved_ask_refs=saved_ask_refs,
        )
        return dict(states.model_dump(mode="json"))

    async def _probe_inbox(
        self,
        stream: UserEventStream,
        previous_waiting_ids: set[str],
    ) -> tuple[dict[str, dict[str, Any]], dict[str, int], dict[str, dict[str, Any] | None]]:
        owner = stream.owner
        inbox_payload, counts_payload = await asyncio.gather(
            self.application.access_inbox.inbox(
                owner, NoticeQuery(unread_only=True, offset=0, limit=20)
            ),
            self.application.access_inbox.counts(owner),
        )
        raw_reviews = (
            inbox_payload.get("requests")
            or inbox_payload.get("reviews")
            or []
        )
        waiting: dict[str, dict[str, Any]] = {}
        for item in raw_reviews:
            if not isinstance(item, dict):
                continue
            req_id = str(item.get("request_id") or item.get("id") or "").strip()
            if req_id:
                waiting[req_id] = dict(item)
        counts = {
            str(key): int(value)
            for key, value in dict(counts_payload).items()
            if isinstance(value, int) and not isinstance(value, bool)
        }
        disappeared = sorted(previous_waiting_ids - set(waiting.keys()))
        resolved: dict[str, dict[str, Any] | None] = {}
        for req_id in disappeared[:20]:
            try:
                review = await self.application.access_inbox.review(owner, req_id)
                resolved[req_id] = dict(review) if isinstance(review, dict) else None
            except Exception:
                self._log_probe_failure(stream, "inbox_review")
                resolved[req_id] = None
        return waiting, counts, resolved

    async def _probe_objectives(
        self,
        stream: UserEventStream,
        session_key: str,
    ) -> dict[str, dict[str, Any]]:
        owner = stream.owner
        context = GatewayRouteContextV1(
            session_key=session_key,
            channel_name=DELIVERY_CHANNEL_WEBSITE,
            user_id=owner,
            chat_id=WEB_CHAT_CHAT_ID,
            canonical_user_id=owner,
        )
        result = await self.application.operations.list_web_chat_objectives(
            context,
            fail_on_root_thread_lookup_error=True,
        )
        dumped = result.model_dump(mode="json")
        objectives: dict[str, dict[str, Any]] = {}
        for item in dumped.get("objectives", ()):
            if not isinstance(item, dict):
                continue
            obj_id = str(item.get("objective_id") or "").strip()
            if obj_id:
                objectives[obj_id] = item
        return objectives

    async def _probe_tasks(
        self,
        stream: UserEventStream,
        session_key: str,
    ) -> tuple[dict[str, dict[str, Any]], set[str]]:
        """Probe observed team agents concurrently with per-agent error/timeout isolation (F8)."""

        owner = stream.owner
        team = await asyncio.wait_for(
            asyncio.to_thread(
                lambda: self.application.operations.list_web_chat_team_members(
                    presence_only=True
                )
            ),
            timeout=self.probe_timeout_seconds,
        )
        members = list(team.model_dump(mode="json").get("members", ()))
        agent_ids: list[str] = []
        for member in members:
            if not isinstance(member, dict):
                continue
            agent_id = str(member.get("agent_id") or "").strip()
            if agent_id and agent_id not in agent_ids:
                agent_ids.append(agent_id)
            if len(agent_ids) >= MAX_PROBED_TASK_AGENTS:
                break
        if not agent_ids:
            return {}, set()
        context = GatewayRouteContextV1(
            session_key=session_key,
            channel_name=DELIVERY_CHANNEL_WEBSITE,
            user_id=owner,
            chat_id=WEB_CHAT_CHAT_ID,
            canonical_user_id=owner,
        )

        async def _probe_one_agent(agent_id: str) -> dict[str, Any]:
            page = await asyncio.wait_for(
                self.application.operations.list_web_chat_tasks(
                    WebTaskListRequestV1(
                        context=context,
                        agent_id=agent_id,
                        view="active",
                        offset=0,
                        limit=20,
                    )
                ),
                timeout=self.probe_timeout_seconds,
            )
            return {"agent_id": agent_id, **page.model_dump(mode="json")}

        results = await asyncio.gather(
            *(_probe_one_agent(agent_id) for agent_id in agent_ids),
            return_exceptions=True,
        )
        tasks_by_agent: dict[str, dict[str, Any]] = {}
        failed_agents: set[str] = set()
        for agent_id, result in zip(agent_ids, results, strict=True):
            if isinstance(result, BaseException):
                if isinstance(result, asyncio.CancelledError):
                    raise result
                failed_agents.add(agent_id)
                self._log_probe_failure(stream, f"tasks:{agent_id}")
                continue
            tasks_by_agent[agent_id] = result
        if failed_agents and not tasks_by_agent:
            raise RuntimeError("All observed team agent task probes failed.")
        return tasks_by_agent, failed_agents

    def _apply_snapshot_locked(
        self,
        stream: UserEventStream,
        *,
        snapshot: _ProbeSnapshot,
        emit_diffs: bool,
    ) -> bool:
        refresh_start_seq = stream._latest_state_seq + 1
        emitted = False
        if snapshot.thread_status is not None:
            emitted |= self._apply_thread_status_locked(
                stream, snapshot.thread_status, emit_diffs=emit_diffs
            )
        if snapshot.inbox_waiting is not None and snapshot.inbox_counts is not None:
            emitted |= self._apply_inbox_locked(
                stream,
                waiting=snapshot.inbox_waiting,
                counts=snapshot.inbox_counts,
                resolved=snapshot.inbox_resolved,
                emit_diffs=emit_diffs,
            )
        if snapshot.objectives is not None:
            emitted |= self._apply_objectives_locked(
                stream, snapshot.objectives, emit_diffs=emit_diffs
            )
        if snapshot.tasks_by_agent is not None:
            emitted |= self._apply_tasks_locked(
                stream,
                snapshot.tasks_by_agent,
                failed_agents=snapshot.tasks_failed_agents,
                emit_diffs=emit_diffs,
            )
        if emitted:
            stream._evict_bytes_locked(protect_from_seq=refresh_start_seq)
        return emitted

    @staticmethod
    def _apply_thread_status_locked(
        stream: UserEventStream,
        status_payload: dict[str, Any],
        *,
        emit_diffs: bool,
    ) -> bool:
        digest, payload_bytes = _stable_digest_and_size(status_payload)
        changed = stream._thread_status_digest != digest
        stream._thread_status_digest = digest
        stream._thread_status_payload = dict(status_payload)
        if changed and emit_diffs:
            stream._append_locked(
                "thread.status",
                stream._thread_status_payload,
                size_bytes=payload_bytes,
                evict_bytes=False,
            )
            return True
        return False

    @staticmethod
    def _apply_inbox_locked(
        stream: UserEventStream,
        *,
        waiting: dict[str, dict[str, Any]],
        counts: dict[str, int],
        resolved: dict[str, dict[str, Any] | None],
        emit_diffs: bool,
    ) -> bool:
        emitted = False
        prev_waiting = stream._inbox_waiting
        prev_counts = stream._inbox_counts
        new_waiting_info = {
            req_id: _stable_digest_and_size(card) for req_id, card in waiting.items()
        }
        new_waiting_digests = {
            req_id: digest for req_id, (digest, _) in new_waiting_info.items()
        }
        if emit_diffs:
            _, counts_bytes = _stable_digest_and_size(counts)
            for req_id in sorted(waiting.keys()):
                digest, card_bytes = new_waiting_info[req_id]
                if prev_waiting.get(req_id) != digest:
                    stream._append_locked(
                        "inbox.request",
                        {
                            "request_id": req_id,
                            "request": dict(waiting[req_id]),
                            "counts": dict(counts),
                        },
                        size_bytes=card_bytes
                        + counts_bytes
                        + len(req_id.encode("utf-8"))
                        + 40,
                        evict_bytes=False,
                    )
                    emitted = True
            for req_id in sorted(set(prev_waiting.keys()) - set(waiting.keys())):
                stream._append_locked(
                    "inbox.decision",
                    {
                        "request_id": req_id,
                        "review": resolved.get(req_id),
                        "counts": dict(counts),
                    },
                    evict_bytes=False,
                )
                emitted = True
            unread_changed = (
                prev_counts is not None
                and prev_counts.get("unread_notices") != counts.get("unread_notices")
            ) or (
                prev_counts is None and int(counts.get("unread_notices") or 0) > 0
            )
            if unread_changed:
                stream._append_locked(
                    "inbox.notices",
                    {"counts": dict(counts)},
                    size_bytes=counts_bytes + 12,
                    evict_bytes=False,
                )
                emitted = True
        stream._inbox_waiting = new_waiting_digests
        stream._inbox_waiting_cards = {
            req_id: dict(card) for req_id, card in waiting.items()
        }
        stream._inbox_counts = dict(counts)
        return emitted

    @staticmethod
    def _apply_objectives_locked(
        stream: UserEventStream,
        objectives: dict[str, dict[str, Any]],
        *,
        emit_diffs: bool,
    ) -> bool:
        emitted = False
        prev = stream._objectives
        next_map: dict[str, tuple[str, dict[str, Any]]] = {}
        for obj_id in sorted(objectives.keys()):
            obj = objectives[obj_id]
            digest, obj_bytes = _stable_digest_and_size(obj)
            obj_copy = dict(obj)
            next_map[obj_id] = (digest, obj_copy)
            if emit_diffs and (obj_id not in prev or prev[obj_id][0] != digest):
                stream._append_locked(
                    "objective.updated",
                    {"action": "upserted", "objective": obj_copy},
                    size_bytes=obj_bytes + 34,
                    evict_bytes=False,
                )
                emitted = True
        if emit_diffs:
            for removed_id in sorted(set(prev.keys()) - set(next_map.keys())):
                stream._append_locked(
                    "objective.updated",
                    {"action": "removed", "objective_id": removed_id},
                    evict_bytes=False,
                )
                emitted = True
        stream._objectives = next_map
        stream._objectives_loaded = True
        return emitted

    @staticmethod
    def _apply_tasks_locked(
        stream: UserEventStream,
        tasks_by_agent: dict[str, dict[str, Any]],
        *,
        failed_agents: set[str] | None = None,
        emit_diffs: bool,
    ) -> bool:
        emitted = False
        prev = stream._tasks_by_agent
        failed = failed_agents or set()
        next_map: dict[str, tuple[str, dict[str, Any]]] = {}
        for agent_id in sorted(tasks_by_agent.keys()):
            payload = tasks_by_agent[agent_id]
            digest, payload_bytes = _stable_digest_and_size(payload)
            payload_copy = dict(payload)
            next_map[agent_id] = (digest, payload_copy)
            if emit_diffs and (agent_id not in prev or prev[agent_id][0] != digest):
                stream._append_locked(
                    "task.updated",
                    payload_copy,
                    size_bytes=payload_bytes,
                    evict_bytes=False,
                )
                emitted = True
        # Preserve transiently failed agents' cached entries; emit removal for truly departed agents (F8).
        for prev_agent_id in sorted(set(prev.keys()) - set(next_map.keys())):
            if prev_agent_id in failed:
                next_map[prev_agent_id] = prev[prev_agent_id]
                continue
            if emit_diffs:
                stream._append_locked(
                    "task.updated",
                    {
                        "agent_id": prev_agent_id,
                        "removed": True,
                        "tasks": [],
                        "total": 0,
                        "queued_count": 0,
                        "current_count": 0,
                        "inventory_digest": _EMPTY_TASK_INVENTORY_DIGEST,
                    },
                    evict_bytes=False,
                )
                emitted = True
        stream._tasks_by_agent = next_map
        return emitted

    def _log_probe_failure(self, stream: UserEventStream, probe: str) -> None:
        now = float(self._clock())
        last = stream._last_error_logged_at.get(probe)
        if last is not None and (now - last) < PROBE_ERROR_LOG_INTERVAL_SECONDS:
            return
        stream._last_error_logged_at[probe] = now
        self._logger.warning(
            "Workspace event stream probe failed; other domains continue normally. "
            "event=workspace_api_stream_probe_failed canonical_user_id=%s probe=%s",
            stream.owner,
            probe,
            exc_info=True,
        )

    def _log_probe_stalled(self, stream: UserEventStream, probe: str) -> None:
        key = f"stalled:{probe}"
        now = float(self._clock())
        last = stream._last_error_logged_at.get(key)
        if last is not None and (now - last) < PROBE_ERROR_LOG_INTERVAL_SECONDS:
            return
        stream._last_error_logged_at[key] = now
        self._logger.warning(
            "Skipping workspace stream probe while previous probe is still running. "
            "event=workspace_api_stream_probe_stalled canonical_user_id=%s probe=%s",
            stream.owner,
            probe,
        )


def _format_sse_frame(
    *,
    event_id: str | None,
    event_type: str,
    payload: dict[str, Any],
) -> bytes:
    lines: list[str] = []
    if event_id:
        lines.append(f"id: {event_id}")
    lines.append(f"event: {event_type}")
    lines.append("data: " + json.dumps(payload, separators=(",", ":")))
    return ("\n".join(lines) + "\n\n").encode("utf-8")


async def _write_frame(
    response: web.StreamResponse,
    frame: bytes,
    *,
    timeout: float,
) -> None:
    await asyncio.wait_for(response.write(frame), timeout=timeout)


def _resolve_requested_cursor(request: web.Request) -> WorkspaceCursor | None:
    """Resolve resume cursor; Last-Event-ID takes precedence over ?after= per SSE spec."""

    last_event_id = str(request.headers.get("Last-Event-ID") or "").strip()
    after_query = str(request.query.get("after") or "").strip()
    raw = last_event_id or after_query
    if not raw:
        return None
    return parse_workspace_cursor(raw)


async def _drain_transcript_messages(
    *,
    application: WebsiteGatewayApplication,
    owner: str,
    stream_id: str,
    state_seq: int,
    transcript_cursor: str,
    response: web.StreamResponse,
    write_timeout: float,
    first_page: Any = None,
    page_gate: Callable[[], Awaitable[bool]] | None = None,
) -> tuple[str, int, int, bool]:
    """Page durable transcript events directly without buffering in memory.

    When ``first_page`` is provided (for example after cursor validation on the
    restart path), it is drained before fetching subsequent pages so the frame
    format stays in one place (C23). When ``page_gate`` is provided, it is
    checked before fetching each subsequent page so revoked sessions or a
    closing broker stop multi-page catchup immediately.

    Returns ``(updated_transcript_cursor, updated_transcript_seq, emitted_count, stopped)``.
    """

    current_tc = transcript_cursor
    current_tseq = await asyncio.to_thread(
        application.transcripts.cursor_sequence, current_tc
    )
    emitted = 0
    prefetched = first_page
    while True:
        if prefetched is not None:
            page = prefetched
            prefetched = None
        else:
            page = await asyncio.to_thread(
                application.transcripts.list_events,
                owner_canonical_user_id=owner,
                after_cursor=current_tc,
                limit=TRANSCRIPT_PAGE_LIMIT,
            )
        if not page.messages:
            current_tc = page.next_cursor
            current_tseq = await asyncio.to_thread(
                application.transcripts.cursor_sequence, current_tc
            )
            break
        for idx, msg in enumerate(page.messages):
            msg_seq = int(msg.event_sequence)
            if idx == len(page.messages) - 1:
                msg_tc = page.next_cursor
            else:
                msg_tc = application.transcripts.event_cursor_for_sequence(
                    msg_seq,
                    reference_cursor=page.next_cursor,
                )
            cursor_str = format_workspace_cursor(
                stream_id=stream_id,
                state_seq=state_seq,
                transcript_cursor=msg_tc,
            )
            dumped = msg.model_dump(mode="json")
            payload = {
                "cursor": cursor_str,
                "seq": state_seq + msg_seq,
                "state_seq": state_seq,
                "transcript_seq": msg_seq,
                "stream_id": stream_id,
                "type": "thread.message",
                "timestamp": dumped["created_at_utc"],
                "data": dumped,
            }
            await _write_frame(
                response,
                _format_sse_frame(
                    event_id=cursor_str,
                    event_type="thread.message",
                    payload=payload,
                ),
                timeout=write_timeout,
            )
            current_tc = msg_tc
            current_tseq = msg_seq
            emitted += 1
        if not page.has_more:
            break
        if page_gate is not None and not await page_gate():
            return current_tc, current_tseq, emitted, True
    return current_tc, current_tseq, emitted, False


async def stream_workspace_events(
    request: web.Request,
    *,
    auth: WorkspaceAuthSupport,
    broker: WorkspaceEventBroker,
) -> web.StreamResponse:
    """Serve a resumable, user-scoped SSE stream at GET /api/workspace/events/stream."""

    # Authenticate and validate cursor syntax BEFORE sending 200 SSE headers.
    web_session = auth.require_workspace_session(request)
    owner = str(web_session.canonical_user_id or "").strip()
    if not owner:
        raise web.HTTPForbidden(
            text="External workspace event stream requires a registered user."
        )
    try:
        requested_cursor = _resolve_requested_cursor(request)
    except WorkspaceEventCursorError as exc:
        raise web.HTTPBadRequest(text=str(exc)) from exc
    if broker.closing:
        raise web.HTTPServiceUnavailable(
            text="External workspace event stream is shutting down."
        )

    response = web.StreamResponse(
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-store",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        }
    )
    await response.prepare(request)

    stream = broker.stream_for(owner)
    stream.add_subscriber()
    write_timeout = broker.write_timeout_seconds

    async def _check_page_gate() -> bool:
        if (
            broker.closing
            or request.transport is None
            or request.transport.is_closing()
        ):
            return False
        try:
            await asyncio.to_thread(auth.require_workspace_session, request)
        except (web.HTTPUnauthorized, web.HTTPForbidden):
            await _write_frame(
                response,
                _format_sse_frame(
                    event_id=None,
                    event_type="unauthorized",
                    payload={"reason": "session_invalid"},
                ),
                timeout=write_timeout,
            )
            return False
        return True

    try:
        (
            state_seq,
            transcript_cursor,
            transcript_seq,
            seen_generation,
            should_continue,
        ) = await _initialize_client_stream(
            broker=broker,
            stream=stream,
            requested_cursor=requested_cursor,
            response=response,
            write_timeout=write_timeout,
            page_gate=_check_page_gate,
        )
        if not should_continue:
            return response

        last_frame_at = float(broker._clock())
        while (
            not broker.closing
            and request.transport is not None
            and not request.transport.is_closing()
        ):
            seen_generation, _woke = await stream.wait_for_generation(
                seen_generation, broker.poll_interval_seconds
            )
            if (
                broker.closing
                or request.transport is None
                or request.transport.is_closing()
            ):
                break

            # Re-verify bearer session and active token standing off the loop.
            if not await _check_page_gate():
                break

            # 1. Drain any new durable transcript messages directly in bounded pages.
            try:
                transcript_cursor, transcript_seq, msg_count, stopped = (
                    await _drain_transcript_messages(
                        application=broker.application,
                        owner=owner,
                        stream_id=stream.stream_id,
                        state_seq=state_seq,
                        transcript_cursor=transcript_cursor,
                        response=response,
                        write_timeout=write_timeout,
                        page_gate=_check_page_gate,
                    )
                )
            except TranscriptCursorError as exc:
                await _emit_cursor_reset(
                    broker=broker,
                    stream=stream,
                    response=response,
                    reason=str(exc),
                    write_timeout=write_timeout,
                )
                break
            if stopped:
                break

            # 2. Run deduplicated snapshot domain refresh (probes run outside lock).
            await broker.refresh_owner(owner, force_all=False, baseline_only=False)
            if (
                broker.closing
                or request.transport is None
                or request.transport.is_closing()
            ):
                break

            # 3. Emit any newly appended state events after state_seq.
            try:
                async with stream._state_lock:
                    pending_state = stream.events_after(state_seq)
            except WorkspaceCursorResetRequired as exc:
                await _emit_cursor_reset(
                    broker=broker,
                    stream=stream,
                    response=response,
                    reason=exc.reason,
                    write_timeout=write_timeout,
                )
                break

            state_count = 0
            for ev in pending_state:
                cursor_str = format_workspace_cursor(
                    stream_id=stream.stream_id,
                    state_seq=ev.state_seq,
                    transcript_cursor=transcript_cursor,
                )
                payload = {
                    "cursor": cursor_str,
                    "seq": ev.state_seq + transcript_seq,
                    "state_seq": ev.state_seq,
                    "transcript_seq": transcript_seq,
                    "stream_id": stream.stream_id,
                    "type": ev.event_type,
                    "timestamp": ev.timestamp,
                    "data": ev.data,
                }
                await _write_frame(
                    response,
                    _format_sse_frame(
                        event_id=cursor_str,
                        event_type=ev.event_type,
                        payload=payload,
                    ),
                    timeout=write_timeout,
                )
                state_seq = ev.state_seq
                state_count += 1

            now = float(broker._clock())
            if msg_count > 0 or state_count > 0:
                last_frame_at = now
            elif (now - last_frame_at) >= broker.heartbeat_seconds:
                await _write_frame(response, b": heartbeat\n\n", timeout=write_timeout)
                last_frame_at = now
    except (ConnectionError, TimeoutError):
        LOGGER.info(
            "Workspace SSE stream disconnected. event=workspace_api_stream_disconnected "
            "canonical_user_id=%s",
            owner,
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        LOGGER.exception(
            "Workspace SSE stream failed unexpectedly. event=workspace_api_stream_failed "
            "canonical_user_id=%s",
            owner,
        )
    finally:
        stream.remove_subscriber()
    return response


async def _initialize_client_stream(
    *,
    broker: WorkspaceEventBroker,
    stream: UserEventStream,
    requested_cursor: WorkspaceCursor | None,
    response: web.StreamResponse,
    write_timeout: float,
    page_gate: Callable[[], Awaitable[bool]] | None = None,
) -> tuple[int, str, int, int, bool]:
    """Perform initial baseline or resume handshake; returns (state_seq, tc, tseq, seen_gen, continue)."""

    owner = stream.owner
    if requested_cursor is None:
        # Capture wakeup generation BEFORE handshake I/O so any revocation or state
        # wakeup arriving during refresh_owner or frame writes triggers promptly.
        seen_generation = stream.wakeup_generation
        transcript_cursor = await asyncio.to_thread(
            broker.application.transcripts.snapshot_cursor
        )
        transcript_seq = await asyncio.to_thread(
            broker.application.transcripts.cursor_sequence, transcript_cursor
        )
        await broker.refresh_owner(
            owner,
            force_all=not stream._initialized,
            baseline_only=not stream._initialized,
        )
        if broker.closing:
            return 0, "", 0, seen_generation, False
        state_seq = stream.latest_state_seq
        cursor_str = format_workspace_cursor(
            stream_id=stream.stream_id,
            state_seq=state_seq,
            transcript_cursor=transcript_cursor,
        )
        await _write_frame(
            response,
            _format_sse_frame(
                event_id=cursor_str,
                event_type="ready",
                payload={
                    "cursor": cursor_str,
                    "seq": state_seq + transcript_seq,
                    "state_seq": state_seq,
                    "transcript_seq": transcript_seq,
                    "stream_id": stream.stream_id,
                    "type": "ready",
                    "timestamp": _utc_now_iso(),
                    "data": {"canonical_user_id": owner},
                },
            ),
            timeout=write_timeout,
        )
        return state_seq, transcript_cursor, transcript_seq, seen_generation, True

    is_restart = requested_cursor.stream_id != stream.stream_id
    initial_state_seq = stream.latest_state_seq if is_restart else requested_cursor.state_seq

    if is_restart:
        # Validate the client's durable transcript cursor BEFORE calling refresh_owner so
        # a replaced transcript stream emits cursor_reset_required without probing (F4/C19).
        try:
            requested_tseq = await asyncio.to_thread(
                broker.application.transcripts.cursor_sequence,
                requested_cursor.transcript_cursor,
            )
            first_page = await asyncio.to_thread(
                broker.application.transcripts.list_events,
                owner_canonical_user_id=owner,
                after_cursor=requested_cursor.transcript_cursor,
                limit=TRANSCRIPT_PAGE_LIMIT,
            )
        except TranscriptCursorError as exc:
            await _emit_cursor_reset(
                broker=broker,
                stream=stream,
                response=response,
                reason=str(exc),
                write_timeout=write_timeout,
            )
            return 0, "", 0, stream.wakeup_generation, False

        seen_generation = stream.wakeup_generation
        # Pass baseline_only=not stream._initialized so live subscribers on an already-
        # initialized stream never lose diff events when another client reconnects stale (F4).
        await broker.refresh_owner(
            owner,
            force_all=True,
            baseline_only=not stream._initialized,
        )
        if broker.closing:
            return 0, "", 0, seen_generation, False

        # Emit ONE atomic resync frame FIRST carrying (new_stream_id, latest_state_seq,
        # requested transcript_cursor) so a disconnect right after resync safely drains
        # all missed messages on reconnect without losing the resync (C19).
        async with stream._state_lock:
            resync_data = stream.resync_payload()
            state_seq = stream.latest_state_seq
        resync_cursor = format_workspace_cursor(
            stream_id=stream.stream_id,
            state_seq=state_seq,
            transcript_cursor=requested_cursor.transcript_cursor,
        )
        await _write_frame(
            response,
            _format_sse_frame(
                event_id=resync_cursor,
                event_type="resync",
                payload={
                    "cursor": resync_cursor,
                    "seq": state_seq + requested_tseq,
                    "state_seq": state_seq,
                    "transcript_seq": requested_tseq,
                    "stream_id": stream.stream_id,
                    "type": "resync",
                    "timestamp": _utc_now_iso(),
                    "data": resync_data,
                },
            ),
            timeout=write_timeout,
        )

        # Now drain the pre-fetched page and any remaining durable transcript pages via the shared helper (C23).
        try:
            transcript_cursor, transcript_seq, _, stopped = await _drain_transcript_messages(
                application=broker.application,
                owner=owner,
                stream_id=stream.stream_id,
                state_seq=state_seq,
                transcript_cursor=requested_cursor.transcript_cursor,
                response=response,
                write_timeout=write_timeout,
                first_page=first_page,
                page_gate=page_gate,
            )
        except TranscriptCursorError as exc:
            await _emit_cursor_reset(
                broker=broker,
                stream=stream,
                response=response,
                reason=str(exc),
                write_timeout=write_timeout,
            )
            return 0, "", 0, seen_generation, False
        if stopped:
            return state_seq, transcript_cursor, transcript_seq, seen_generation, False
        return state_seq, transcript_cursor, transcript_seq, seen_generation, True

    # Validate BOTH state_seq and durable transcript cursor BEFORE calling refresh_owner so
    # bogus or out-of-range same-stream cursors cannot amplify into full backend probes.
    try:
        async with stream._state_lock:
            stream.events_after(requested_cursor.state_seq)
    except WorkspaceCursorResetRequired as exc:
        await _emit_cursor_reset(
            broker=broker,
            stream=stream,
            response=response,
            reason=exc.reason,
            write_timeout=write_timeout,
        )
        return 0, "", 0, stream.wakeup_generation, False

    try:
        await asyncio.to_thread(
            broker.application.transcripts.cursor_sequence,
            requested_cursor.transcript_cursor,
        )
        first_page = await asyncio.to_thread(
            broker.application.transcripts.list_events,
            owner_canonical_user_id=owner,
            after_cursor=requested_cursor.transcript_cursor,
            limit=TRANSCRIPT_PAGE_LIMIT,
        )
    except TranscriptCursorError as exc:
        await _emit_cursor_reset(
            broker=broker,
            stream=stream,
            response=response,
            reason=str(exc),
            write_timeout=write_timeout,
        )
        return 0, "", 0, stream.wakeup_generation, False

    seen_generation = stream.wakeup_generation
    await broker.refresh_owner(owner, force_all=True, baseline_only=False)
    if broker.closing:
        return 0, "", 0, seen_generation, False
    try:
        async with stream._state_lock:
            pending_state = stream.events_after(requested_cursor.state_seq)
    except WorkspaceCursorResetRequired as exc:
        await _emit_cursor_reset(
            broker=broker,
            stream=stream,
            response=response,
            reason=exc.reason,
            write_timeout=write_timeout,
        )
        return 0, "", 0, seen_generation, False

    try:
        transcript_cursor, transcript_seq, _, stopped = await _drain_transcript_messages(
            application=broker.application,
            owner=owner,
            stream_id=stream.stream_id,
            state_seq=initial_state_seq,
            transcript_cursor=requested_cursor.transcript_cursor,
            response=response,
            write_timeout=write_timeout,
            first_page=first_page,
            page_gate=page_gate,
        )
    except TranscriptCursorError as exc:
        await _emit_cursor_reset(
            broker=broker,
            stream=stream,
            response=response,
            reason=str(exc),
            write_timeout=write_timeout,
        )
        return 0, "", 0, seen_generation, False
    if stopped:
        return initial_state_seq, transcript_cursor, transcript_seq, seen_generation, False

    state_seq = initial_state_seq

    emitted_any = bool(pending_state)
    for ev in pending_state:
        cursor_str = format_workspace_cursor(
            stream_id=stream.stream_id,
            state_seq=ev.state_seq,
            transcript_cursor=transcript_cursor,
        )
        await _write_frame(
            response,
            _format_sse_frame(
                event_id=cursor_str,
                event_type=ev.event_type,
                payload={
                    "cursor": cursor_str,
                    "seq": ev.state_seq + transcript_seq,
                    "state_seq": ev.state_seq,
                    "transcript_seq": transcript_seq,
                    "stream_id": stream.stream_id,
                    "type": ev.event_type,
                    "timestamp": ev.timestamp,
                    "data": ev.data,
                },
            ),
            timeout=write_timeout,
        )
        state_seq = ev.state_seq

    if not emitted_any:
        await _write_frame(response, b": connected\n\n", timeout=write_timeout)

    return state_seq, transcript_cursor, transcript_seq, seen_generation, True


async def _emit_cursor_reset(
    *,
    broker: WorkspaceEventBroker,
    stream: UserEventStream,
    response: web.StreamResponse,
    reason: str,
    write_timeout: float,
) -> None:
    current_tc = await asyncio.to_thread(broker.application.transcripts.snapshot_cursor)
    current_cursor = format_workspace_cursor(
        stream_id=stream.stream_id,
        state_seq=stream.latest_state_seq,
        transcript_cursor=current_tc,
    )
    await _write_frame(
        response,
        _format_sse_frame(
            event_id=None,
            event_type="cursor_reset_required",
            payload={
                "current_cursor": current_cursor,
                "reason": reason,
            },
        ),
        timeout=write_timeout,
    )


__all__ = [
    "ALL_SNAPSHOT_DOMAINS",
    "CURSOR_VERSION",
    "DOMAIN_INBOX",
    "DOMAIN_OBJECTIVES",
    "DOMAIN_TASKS",
    "DOMAIN_THREAD_STATUS",
    "MAX_PROBED_TASK_AGENTS",
    "MAX_STATE_EVENT_BYTES_PER_USER",
    "MAX_STATE_EVENTS_PER_USER",
    "MAX_USERS_IN_BROKER",
    "UserEventStream",
    "WorkspaceCursor",
    "WorkspaceCursorResetRequired",
    "WorkspaceEventBroker",
    "WorkspaceEventCursorError",
    "WorkspaceStateEvent",
    "format_workspace_cursor",
    "parse_workspace_cursor",
    "stream_workspace_events",
]

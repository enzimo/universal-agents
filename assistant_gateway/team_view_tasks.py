"""Gateway reader and cache for all five ``UA1_TEAM_VIEW_<team>`` entry types.

Watches signed records written by ``team_services`` (``team_services.team_view``) under
``UA1_TEAM_VIEW_<team>`` (``roster``, ``task``, ``request``, ``objective``, ``topologies``)
and verifies every record against the gateway's ``TrustStore`` before caching it. On cache
miss or holder/custody_token mismatch, ``lookup_task(..., refresh=True)`` performs a direct
``StateRecords.read_report`` read against ``UA1_TEAM_VIEW_<team>`` so watch lag never causes
false refusals for a legitimate holder.

Every record's key is verified both via ``require_record_key`` and against the entry type's
deterministic key builder so a valid record copied under another entry's bucket key cannot
spoof another item.

Also tracks watch liveness freshness (``last_watch_alive_at``) so status queries can serve
person-scoped cached status with explicit cache age when ``team_services`` is unreachable.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, Awaitable, Callable, Mapping, Optional, cast

from pydantic import MISSING

from custom_agents.team_view_reader import (
    TeamViewEntry,
    TeamViewObjectiveEntry,
    TeamViewRequestEntry,
    TeamViewRosterEntry,
    TeamViewTaskEntry,
    TeamViewTopologiesEntry,
    parse_verified_team_view_entry,
)
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.trust import VerifiedRecord
from custom_messages.wire.values import parse_timestamp
from custom_transport.protocol1.state_records import StateRecords, require_record_key
from team_services.team_view import TEAM_VIEW_RECORD, team_view_task_key

_LOGGER = logging.getLogger(__name__)
_WATCH_BACKOFF_SECONDS = (1.0, 2.0, 5.0, 10.0, 30.0)
_DEFAULT_MAX_INACTIVE_SEQUENCES = 10_000
_DEFAULT_WATCH_LIVENESS_INTERVAL_SECONDS = 5.0


def _present(value: Any) -> Any:
    return None if value is MISSING else value


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _format_cache_age(age_seconds: float) -> str:
    whole = max(0, int(age_seconds))
    if whole < 1:
        return "just now"
    if whole < 60:
        return f"{whole}s ago"
    minutes, rem_secs = divmod(whole, 60)
    if minutes < 60:
        return f"{minutes}m {rem_secs}s ago" if rem_secs else f"{minutes}m ago"
    hours, rem_mins = divmod(minutes, 60)
    return f"{hours}h {rem_mins}m ago" if rem_mins else f"{hours}h ago"


@dataclass(frozen=True)
class VerifiedTeamViewTask:
    """One verified ``team_view`` ``entry='task'`` record from ``UA1_TEAM_VIEW_<team>``."""

    key: str
    task_id: str
    request_id: str
    number: int
    requester: str
    state: str
    since: datetime
    holder: Optional[str] = None
    custody_token: Optional[int] = None
    custody_window: Optional[Mapping[str, Any]] = None
    objective_id: Optional[str] = None
    sequence: int = 0
    writer_runtime: str = ""


@dataclass(frozen=True)
class OfflineCachedStatus:
    """Person-scoped cached team-view status served while ``team_services`` is unreachable (C09)."""

    as_of: datetime
    age_seconds: float
    roster: tuple[TeamViewRosterEntry, ...]
    requests: tuple[TeamViewRequestEntry, ...]
    tasks: tuple[VerifiedTeamViewTask, ...]
    objectives: tuple[TeamViewObjectiveEntry, ...]
    topologies: Optional[TeamViewTopologiesEntry] = None


def _task_entry_to_verified_task(entry: TeamViewTaskEntry) -> VerifiedTeamViewTask:
    return VerifiedTeamViewTask(
        key=entry.key,
        task_id=entry.task_id,
        request_id=entry.request_id,
        number=entry.number,
        requester=entry.requester,
        state=entry.state,
        since=entry.since,
        holder=entry.holder,
        custody_token=entry.custody_token,
        custody_window=entry.custody_window,
        objective_id=entry.objective_id,
        sequence=entry.sequence,
        writer_runtime=entry.writer_runtime,
    )


def _to_verified_task(
    team: str,
    key: str,
    verified: VerifiedRecord,
) -> Optional[VerifiedTeamViewTask]:
    """Validate task entry invariants and project a ``VerifiedRecord`` into ``VerifiedTeamViewTask``."""

    require_record_key(verified, key)
    body = verified.body
    entry_kind = _present(getattr(body, "entry", None))
    if entry_kind != "task":
        raise FrameRefused("invalid_body", f"expected team_view entry='task', got {entry_kind!r}", at="/body/entry")
    task_id = str(_present(getattr(body, "task_id", None)) or "")
    expected_key = team_view_task_key(team, task_id)
    if key != expected_key:
        raise FrameRefused(
            "invalid_body",
            f"team_view task entry for {task_id!r} stored under mismatched key {key!r}",
            at="/key",
        )
    raw_since = _present(getattr(body, "since", None))
    since = parse_timestamp(str(raw_since)) if isinstance(raw_since, str) and raw_since else _utc_now()
    raw_holder = _present(getattr(body, "holder", None))
    holder = str(raw_holder).strip() if isinstance(raw_holder, str) and raw_holder.strip() else None
    raw_token = _present(getattr(body, "custody_token", None))
    custody_token = int(raw_token) if isinstance(raw_token, int) else None
    raw_window = _present(getattr(body, "custody_window", None))
    custody_window: Optional[Mapping[str, Any]] = None
    if raw_window is not None:
        if hasattr(raw_window, "model_dump"):
            custody_window = MappingProxyType(dict(raw_window.model_dump(exclude_none=True)))
        elif isinstance(raw_window, Mapping):
            custody_window = MappingProxyType(dict(raw_window))
    raw_objective = _present(getattr(body, "objective_id", None))
    objective_id = str(raw_objective).strip() if isinstance(raw_objective, str) and raw_objective.strip() else None
    return VerifiedTeamViewTask(
        key=key,
        task_id=task_id,
        request_id=str(_present(getattr(body, "request_id", None)) or ""),
        number=int(_present(getattr(body, "number", 1)) or 1),
        requester=str(_present(getattr(body, "requester", None)) or ""),
        state=str(_present(getattr(body, "state", None)) or ""),
        since=since,
        holder=holder,
        custody_token=custody_token,
        custody_window=custody_window,
        objective_id=objective_id,
        sequence=int(verified.document.sequence),
        writer_runtime=str(getattr(verified.document.writer, "runtime", "")),
    )


class GatewayTeamViewTasks:
    """Watches and caches verified ``UA1_TEAM_VIEW_<team>`` entries (all 5 types) for the gateway."""

    def __init__(
        self,
        team: str,
        *,
        records_fn: Optional[Callable[[], Optional[StateRecords]]] = None,
        trust_fn: Optional[Callable[[], Any]] = None,
        fetch_trust_fn: Optional[Callable[[bytes], Awaitable[bool]]] = None,
        clock: Callable[[], datetime] = _utc_now,
        max_inactive_sequences: int = _DEFAULT_MAX_INACTIVE_SEQUENCES,
        liveness_interval_seconds: float = _DEFAULT_WATCH_LIVENESS_INTERVAL_SECONDS,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        if not team or "." in team:
            raise ValueError(f"Invalid team id for GatewayTeamViewTasks: {team!r}")
        if max_inactive_sequences < 1:
            raise ValueError(f"max_inactive_sequences must be >= 1, got {max_inactive_sequences!r}")
        self.team = team
        self._records_fn = records_fn
        self._trust_fn = trust_fn
        self._fetch_trust_fn = fetch_trust_fn
        self._clock = clock
        self._max_inactive_sequences = int(max_inactive_sequences)
        self._liveness_interval_seconds = max(0.05, float(liveness_interval_seconds))
        self._logger = logger
        self._host: Optional[Any] = None
        # Task-specific maps preserved for Step 7a/7b/8 callers; _entries_by_key stores all 5 types.
        self._by_key: dict[str, VerifiedTeamViewTask] = {}
        self._by_task_id: dict[str, VerifiedTeamViewTask] = {}
        self._entries_by_key: dict[str, TeamViewEntry] = {}
        self._roster_by_agent: dict[str, TeamViewRosterEntry] = {}
        self._requests_by_id: dict[str, TeamViewRequestEntry] = {}
        self._objectives_by_id: dict[str, TeamViewObjectiveEntry] = {}
        self._topologies: Optional[TeamViewTopologiesEntry] = None
        # Monotonic sequence tracking per (key, writer_runtime) so stale copies never regress state.
        # Active keys in _entries_by_key are always retained; inactive/deleted slots are LRU-bounded (C18)
        # and deleted slots carry a tombstone rejecting <= prev_seq to prevent resurrection (C19).
        self._sequences: dict[tuple[str, str], tuple[int, str]] = {}
        self._key_writers: dict[str, set[str]] = {}
        self._inactive_slots: OrderedDict[tuple[str, str], bool] = OrderedDict()
        self._delete_generations: OrderedDict[str, int] = OrderedDict()
        self._cache_generation: int = 0
        self._key_cache_generations: dict[str, int] = {}
        # C09: Set on initial catch-up, refreshed while watch is alive and connected, frozen on disconnect.
        self._last_watch_alive_at: Optional[datetime] = None
        self.ready = asyncio.Event()
        self.running = False

    def bind_host(self, host: Any) -> None:
        """Attach a joined ``MessageHost`` so direct ``read_report`` lookups work immediately."""

        self._host = host

    @property
    def is_connected(self) -> bool:
        """Whether this reader is backed by a live ``StateRecords`` source (watch or direct ``read_report``)."""

        return self._active_records() is not None or self.running or self.ready.is_set()

    @property
    def last_watch_alive_at(self) -> Optional[datetime]:
        """UTC timestamp when the ``UA1_TEAM_VIEW_<team>`` watch was last confirmed live (C09)."""

        return self._last_watch_alive_at

    def cache_age_seconds(self, *, now: Optional[datetime] = None) -> Optional[float]:
        """Age in seconds since ``last_watch_alive_at``, or ``None`` before initial catch-up (C09)."""

        alive = self._last_watch_alive_at
        if alive is None:
            return None
        moment = (now or self._now()).astimezone(timezone.utc)
        return max(0.0, (moment - alive.astimezone(timezone.utc)).total_seconds())

    def _active_records(self) -> Optional[StateRecords]:
        if self._host is not None:
            records = getattr(self._host, "records", None)
            if records is not None:
                return cast(StateRecords, records)
        return self._records_fn() if self._records_fn is not None else None

    def _active_trust_store(self) -> Any:
        if self._host is not None:
            trust = getattr(self._host, "trust", None)
            if trust is not None:
                return getattr(trust, "store", trust)
        if self._trust_fn is not None:
            trust = self._trust_fn()
            return getattr(trust, "store", trust) if trust is not None else None
        records = self._active_records()
        if records is not None:
            trust = getattr(records, "_trust", None)
            return getattr(trust, "store", trust) if trust is not None else None
        return None

    def _active_fetch_trust(self) -> Optional[Callable[[bytes], Awaitable[bool]]]:
        if self._host is not None:
            fn = getattr(self._host, "fetch_trust", None)
            if callable(fn):
                fetch_fn: Callable[[bytes], Awaitable[bool]] = fn
                return fetch_fn
        if self._fetch_trust_fn is not None:
            return self._fetch_trust_fn
        records = self._active_records()
        if records is not None:
            fn = getattr(records, "_fetch_trust", None)
            if callable(fn):
                record_fetch_fn: Callable[[bytes], Awaitable[bool]] = fn
                return record_fetch_fn
        return None

    def _now(self) -> datetime:
        if self._host is not None:
            clock_fn = getattr(self._host, "clock", None)
            if callable(clock_fn):
                value = clock_fn()
                if isinstance(value, datetime):
                    return value.astimezone(timezone.utc)
        return self._clock().astimezone(timezone.utc)

    def _connection_alive(self) -> bool:
        if self._host is not None:
            nc = getattr(self._host, "nc", None)
            if nc is not None and hasattr(nc, "is_connected"):
                return bool(nc.is_connected)
        return True

    def cached_task(self, task_id: str) -> Optional[VerifiedTeamViewTask]:
        """Return the currently cached verified entry for ``task_id`` without network I/O."""

        return self._by_task_id.get(task_id) if task_id else None

    def cached_roster(self) -> tuple[TeamViewRosterEntry, ...]:
        return tuple(self._roster_by_agent[aid] for aid in sorted(self._roster_by_agent))

    def cached_requests(self, *, person_ref: Optional[str] = None) -> tuple[TeamViewRequestEntry, ...]:
        items = [self._requests_by_id[rid] for rid in sorted(self._requests_by_id)]
        if person_ref is not None:
            items = [item for item in items if item.person == person_ref]
        return tuple(items)

    def cached_tasks(self, *, person_ref: Optional[str] = None) -> tuple[VerifiedTeamViewTask, ...]:
        items = [self._by_task_id[tid] for tid in sorted(self._by_task_id)]
        if person_ref is not None:
            allowed_reqs = {
                req.request_id for req in self._requests_by_id.values() if req.person == person_ref
            }
            items = [item for item in items if item.request_id in allowed_reqs]
        return tuple(items)

    def cached_objectives(self, *, person_ref: Optional[str] = None) -> tuple[TeamViewObjectiveEntry, ...]:
        items = [self._objectives_by_id[oid] for oid in sorted(self._objectives_by_id)]
        if person_ref is not None:
            items = [item for item in items if item.owner == person_ref]
        return tuple(items)

    def cached_topologies(self) -> Optional[TeamViewTopologiesEntry]:
        return self._topologies

    def offline_status_snapshot(
        self,
        *,
        person_ref: Optional[str],
        now: Optional[datetime] = None,
    ) -> Optional[OfflineCachedStatus]:
        """Build a person-scoped offline status snapshot from cached ``UA1_TEAM_VIEW_<team>`` entries (C09)."""

        alive = self._last_watch_alive_at
        if alive is None:
            return None
        age = self.cache_age_seconds(now=now)
        assert age is not None
        if person_ref:
            requests = self.cached_requests(person_ref=person_ref)
            tasks = self.cached_tasks(person_ref=person_ref)
            objectives = self.cached_objectives(person_ref=person_ref)
        else:
            requests = ()
            tasks = ()
            objectives = ()
        return OfflineCachedStatus(
            as_of=alive,
            age_seconds=age,
            roster=self.cached_roster(),
            requests=requests,
            tasks=tasks,
            objectives=objectives,
            topologies=self._topologies,
        )

    def render_offline_task_progress(
        self,
        person_ref: Optional[str],
        *,
        now: Optional[datetime] = None,
    ) -> Optional[str]:
        """Render cached task progress with explicit cache age when ``team_services`` is unreachable."""

        if not person_ref:
            return None
        snap = self.offline_status_snapshot(person_ref=person_ref, now=now)
        if snap is None:
            return None
        header = (
            f"Team services are currently unreachable. Showing cached status "
            f"(as of {format_timestamp(snap.as_of)}, {_format_cache_age(snap.age_seconds)}):"
        )
        lines = [header]
        if not snap.requests and not snap.tasks:
            lines.append("No active tasks were in the cached team view.")
            return "\n".join(lines)
        for req in snap.requests:
            lines.append(f"- Request {req.request_id}: {req.state} (lead: {req.lead})")
        for task in snap.tasks:
            holder = task.holder or "unassigned"
            state_label = task.state.replace("_", " ")
            lines.append(f"- Task #{task.number} ({task.task_id}): {state_label}, holder: {holder}")
        return "\n".join(lines)

    def render_offline_inventory(
        self,
        person_ref: Optional[str],
        *,
        now: Optional[datetime] = None,
    ) -> Optional[str]:
        """Render cached task/request/roster inventory with explicit cache age when ``team_services`` is unreachable."""

        if not person_ref:
            return None
        snap = self.offline_status_snapshot(person_ref=person_ref, now=now)
        if snap is None:
            return None
        header = (
            f"Team services are currently unreachable. Showing cached status "
            f"(as of {format_timestamp(snap.as_of)}, {_format_cache_age(snap.age_seconds)}):"
        )
        lines = [header]
        if snap.requests:
            lines.append("Open requests:")
            for req in snap.requests:
                lines.append(f"- {req.request_id}: {req.state} (lead: {req.lead})")
        if snap.tasks:
            lines.append("Tasks:")
            for task in snap.tasks:
                holder = task.holder or "unassigned"
                lines.append(f"- #{task.number} ({task.task_id}): {task.state.replace('_', ' ')} (holder: {holder})")
        if not snap.requests and not snap.tasks:
            lines.append("No active tasks were in the cached team view.")
        if snap.roster:
            lines.append("Team members:")
            for member in snap.roster:
                label = member.display_name or member.agent
                lines.append(f"- {label} ({member.agent_type}, {member.role}): {member.availability}")
        return "\n".join(lines)

    def render_offline_objectives(
        self,
        person_ref: Optional[str],
        *,
        now: Optional[datetime] = None,
    ) -> Optional[str]:
        """Render cached open Objectives with explicit cache age when ``team_services`` is unreachable."""

        if not person_ref:
            return None
        snap = self.offline_status_snapshot(person_ref=person_ref, now=now)
        if snap is None:
            return None
        header = (
            f"Team services are currently unreachable. Showing cached Objectives "
            f"(as of {format_timestamp(snap.as_of)}, {_format_cache_age(snap.age_seconds)}):"
        )
        lines = [header]
        if not snap.objectives:
            lines.append("No open Objectives were in the cached team view.")
            return "\n".join(lines)
        for obj in snap.objectives:
            lines.append(f'- {obj.objective_id}: "{obj.title}" ({obj.state})')
        return "\n".join(lines)

    def _mark_inactive_slot(self, slot: tuple[str, str], *, deleted: bool) -> None:
        """Move ``slot`` into the bounded inactive LRU (with optional deleted tombstone, C18/C19)."""

        existing_deleted = self._inactive_slots.get(slot, False)
        self._inactive_slots[slot] = bool(deleted or existing_deleted)
        self._inactive_slots.move_to_end(slot)
        while len(self._inactive_slots) > self._max_inactive_sequences:
            (evicted_key, evicted_writer), _ = self._inactive_slots.popitem(last=False)
            active = self._entries_by_key.get(evicted_key)
            if active is None or active.writer_runtime != evicted_writer:
                self._sequences.pop((evicted_key, evicted_writer), None)
                writers = self._key_writers.get(evicted_key)
                if writers is not None:
                    writers.discard(evicted_writer)
                    if not writers:
                        self._key_writers.pop(evicted_key, None)

    def _remove_entry_indexes(self, key: str, removed: Optional[TeamViewEntry]) -> None:
        task_removed = self._by_key.pop(key, None)
        if task_removed is not None and self._by_task_id.get(task_removed.task_id) == task_removed:
            self._by_task_id.pop(task_removed.task_id, None)
        if isinstance(removed, TeamViewRosterEntry):
            if self._roster_by_agent.get(removed.agent) == removed:
                self._roster_by_agent.pop(removed.agent, None)
        elif isinstance(removed, TeamViewRequestEntry):
            if self._requests_by_id.get(removed.request_id) == removed:
                self._requests_by_id.pop(removed.request_id, None)
        elif isinstance(removed, TeamViewObjectiveEntry):
            if self._objectives_by_id.get(removed.objective_id) == removed:
                self._objectives_by_id.pop(removed.objective_id, None)
        elif isinstance(removed, TeamViewTopologiesEntry):
            if self._topologies == removed:
                self._topologies = None

    def _delete_cached_key(self, key: str) -> None:
        gen = self._delete_generations.get(key, 0) + 1
        self._delete_generations[key] = gen
        self._delete_generations.move_to_end(key)
        while len(self._delete_generations) > self._max_inactive_sequences:
            self._delete_generations.popitem(last=False)
        removed = self._entries_by_key.pop(key, None)
        self._key_cache_generations.pop(key, None)
        self._remove_entry_indexes(key, removed)
        for writer_runtime in tuple(self._key_writers.get(key, ())):
            self._mark_inactive_slot((key, writer_runtime), deleted=True)

    def _evict_unseen_cached_key_on_catchup(self, key: str) -> None:
        """Evict a pre-watch cached key not seen during initial catch-up without tombstoning (F9)."""

        removed = self._entries_by_key.pop(key, None)
        self._key_cache_generations.pop(key, None)
        self._remove_entry_indexes(key, removed)
        for writer_runtime in tuple(self._key_writers.get(key, ())):
            self._mark_inactive_slot((key, writer_runtime), deleted=False)

    def _accept_verified_entry(self, key: str, verified: VerifiedRecord) -> TeamViewEntry:
        entry = parse_verified_team_view_entry(self.team, key, verified, fallback_now=self._now())
        slot = (key, entry.writer_runtime)
        prev = self._sequences.get(slot)
        was_deleted = self._inactive_slots.get(slot, False)
        if prev is not None:
            prev_seq, prev_digest = prev
            if entry.sequence < prev_seq or (
                entry.sequence == prev_seq and (verified.digest != prev_digest or was_deleted)
            ):
                raise FrameRefused(
                    "replayed",
                    "an older team_view record or conflicting content for its sequence",
                    at="/sequence",
                )
        self._sequences[slot] = (entry.sequence, verified.digest)
        self._key_writers.setdefault(key, set()).add(entry.writer_runtime)
        self._inactive_slots.pop(slot, None)

        previous = self._entries_by_key.get(key)
        if previous is not None:
            if type(previous) is not type(entry):
                self._remove_entry_indexes(key, previous)
            elif previous.writer_runtime != entry.writer_runtime:
                self._mark_inactive_slot((key, previous.writer_runtime), deleted=False)

        self._entries_by_key[key] = entry
        if isinstance(entry, TeamViewTaskEntry):
            task = _task_entry_to_verified_task(entry)
            prev_task = self._by_key.get(key)
            if prev_task is not None and prev_task.task_id != task.task_id:
                if self._by_task_id.get(prev_task.task_id) == prev_task:
                    self._by_task_id.pop(prev_task.task_id, None)
            self._by_key[key] = task
            self._by_task_id[task.task_id] = task
        elif isinstance(entry, TeamViewRosterEntry):
            self._roster_by_agent[entry.agent] = entry
        elif isinstance(entry, TeamViewRequestEntry):
            self._requests_by_id[entry.request_id] = entry
        elif isinstance(entry, TeamViewObjectiveEntry):
            self._objectives_by_id[entry.objective_id] = entry
        elif isinstance(entry, TeamViewTopologiesEntry):
            self._topologies = entry

        self._cache_generation += 1
        self._key_cache_generations[key] = self._cache_generation
        return entry

    def _accept_verified(self, key: str, verified: VerifiedRecord) -> Optional[VerifiedTeamViewTask]:
        entry = self._accept_verified_entry(key, verified)
        if isinstance(entry, TeamViewTaskEntry):
            return self._by_key.get(key)
        raise FrameRefused(
            "invalid_body",
            f"expected team_view entry='task' for direct task lookup, got {type(entry).__name__}",
            at="/body/entry",
        )

    async def _verify_and_cache_raw(self, key: str, raw: bytes) -> Optional[TeamViewEntry]:
        trust_store = self._active_trust_store()
        if trust_store is None:
            return None
        now = self._now()
        try:
            verified = trust_store.verify(raw, record=TEAM_VIEW_RECORD, now=now)
        except FrameRefused as refused:
            fetch_trust = self._active_fetch_trust()
            if refused.code != "unknown_key" or fetch_trust is None or not await fetch_trust(raw):
                self._logger.warning(
                    "Gateway refused invalid UA1_TEAM_VIEW entry. "
                    "event=gateway_team_view_task_refused team=%s key=%s code=%s detail=%s",
                    self.team,
                    key,
                    refused.code,
                    refused.detail,
                )
                return None
            try:
                verified = trust_store.verify(raw, record=TEAM_VIEW_RECORD, now=now)
            except FrameRefused as retry_refused:
                self._logger.warning(
                    "Gateway refused invalid UA1_TEAM_VIEW entry after trust fetch. "
                    "event=gateway_team_view_task_refused team=%s key=%s code=%s detail=%s",
                    self.team,
                    key,
                    retry_refused.code,
                    retry_refused.detail,
                )
                return None
        try:
            return self._accept_verified_entry(key, verified)
        except FrameRefused as refused:
            self._logger.warning(
                "Gateway refused invalid UA1_TEAM_VIEW entry. "
                "event=gateway_team_view_task_refused team=%s key=%s code=%s detail=%s",
                self.team,
                key,
                refused.code,
                refused.detail,
            )
            return None

    async def lookup_task(
        self,
        task_id: str,
        *,
        refresh: bool = False,
    ) -> Optional[VerifiedTeamViewTask]:
        """Return verified ``UA1_TEAM_VIEW_<team>`` task entry, falling back to direct ``read_report``."""

        if not task_id:
            return None
        if not refresh:
            cached = self._by_task_id.get(task_id)
            if cached is not None:
                return cached
        records = self._active_records()
        if records is None:
            return self._by_task_id.get(task_id)
        key = team_view_task_key(self.team, task_id)
        delete_gen_before = self._delete_generations.get(key, 0)
        try:
            stored = await records.read_report(TEAM_VIEW_RECORD, key, now=self._now())
        except FrameRefused as refused:
            self._logger.warning(
                "Gateway refused invalid UA1_TEAM_VIEW task entry during direct lookup. "
                "event=gateway_team_view_task_refused team=%s task_id=%s key=%s code=%s detail=%s",
                self.team,
                task_id,
                key,
                refused.code,
                refused.detail,
            )
            return None
        if stored is None:
            self._delete_cached_key(key)
            self._by_task_id.pop(task_id, None)
            return None
        if self._delete_generations.get(key, 0) != delete_gen_before:
            # A concurrent watch delete removed this key while read_report was awaiting I/O;
            # never resurrect the pre-delete snapshot (C19).
            return self._by_task_id.get(task_id)
        try:
            return self._accept_verified(key, stored.record)
        except FrameRefused as refused:
            self._logger.warning(
                "Gateway refused UA1_TEAM_VIEW task entry during direct lookup. "
                "event=gateway_team_view_task_refused team=%s task_id=%s key=%s code=%s detail=%s",
                self.team,
                task_id,
                key,
                refused.code,
                refused.detail,
            )
            return self._by_task_id.get(task_id) if refused.code == "replayed" else None

    async def _watch_once(self, records: StateRecords, stop: asyncio.Event) -> None:
        team_prefix = f"{self.team}."
        caught_up = asyncio.Event()
        seen_on_init: set[str] = set()
        watch_start_gen = self._cache_generation
        pre_existing_keys = set(self._entries_by_key)
        reconciled = False

        def _reconcile_caught_up() -> None:
            nonlocal reconciled
            if reconciled:
                return
            # F9: Only evict keys that were already cached before this watch started and were not
            # seen during catch-up nor freshly inserted/refreshed by lookup_task since watch start,
            # and never stamp a deleted tombstone on catch-up eviction.
            for stale_key in pre_existing_keys:
                if stale_key in seen_on_init:
                    continue
                if self._key_cache_generations.get(stale_key, 0) > watch_start_gen:
                    continue
                self._evict_unseen_cached_key_on_catchup(stale_key)
            reconciled = True
            self._last_watch_alive_at = self._now()
            self.ready.set()

        async def _consume() -> None:
            async for key, raw in records.watch(
                TEAM_VIEW_RECORD,
                ">",
                team=self.team,
                caught_up=caught_up,
            ):
                if stop.is_set():
                    return
                if not reconciled and caught_up.is_set():
                    _reconcile_caught_up()
                if not key.startswith(team_prefix):
                    continue
                if not reconciled:
                    seen_on_init.add(key)
                if raw is None:
                    self._delete_cached_key(key)
                else:
                    await self._verify_and_cache_raw(key, raw)
                if reconciled:
                    self._last_watch_alive_at = self._now()

        async def _mark_caught_up() -> None:
            await caught_up.wait()
            _reconcile_caught_up()

        async def _liveness_heartbeat() -> None:
            await caught_up.wait()
            while not stop.is_set():
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=self._liveness_interval_seconds)
                if stop.is_set():
                    return
                if reconciled and self._connection_alive():
                    self._last_watch_alive_at = self._now()

        consume_task = asyncio.create_task(_consume(), name=f"gateway_team_view_tasks_watch_{self.team}")
        caught_up_task = asyncio.create_task(_mark_caught_up(), name=f"gateway_team_view_tasks_init_{self.team}")
        liveness_task = asyncio.create_task(_liveness_heartbeat(), name=f"gateway_team_view_liveness_{self.team}")
        stop_task = asyncio.create_task(stop.wait(), name=f"gateway_team_view_tasks_stop_{self.team}")
        try:
            done, _ = await asyncio.wait(
                {consume_task, stop_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if consume_task in done:
                consume_task.result()
        finally:
            for task in (consume_task, caught_up_task, liveness_task, stop_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(
                consume_task, caught_up_task, liveness_task, stop_task, return_exceptions=True
            )

    async def run(self, host: Any, stop: asyncio.Event) -> None:
        """Watch ``UA1_TEAM_VIEW_<team>`` entries until ``stop``, reconnecting on errors."""

        self._host = host
        self.running = True
        attempt = 0
        try:
            while not stop.is_set():
                records = self._active_records()
                if records is None:
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(stop.wait(), timeout=1.0)
                    continue
                try:
                    await self._watch_once(records, stop)
                    attempt = 0
                    if not stop.is_set():
                        with contextlib.suppress(asyncio.TimeoutError):
                            await asyncio.wait_for(stop.wait(), timeout=0.5)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    delay = _WATCH_BACKOFF_SECONDS[min(attempt, len(_WATCH_BACKOFF_SECONDS) - 1)]
                    attempt += 1
                    self._logger.warning(
                        "Gateway UA1_TEAM_VIEW watcher stopped unexpectedly; retrying after backoff. "
                        "event=gateway_team_view_tasks_watch_failed team=%s attempt=%d retry_in_seconds=%.1f",
                        self.team,
                        attempt,
                        delay,
                        exc_info=True,
                    )
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(stop.wait(), timeout=delay)
        finally:
            self.running = False
            self.ready.clear()
            if self._host is host:
                self._host = None


__all__ = [
    "GatewayTeamViewTasks",
    "OfflineCachedStatus",
    "VerifiedTeamViewTask",
]

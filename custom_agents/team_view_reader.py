"""Shared verified ``UA1_TEAM_VIEW_<team>`` cache and agent-side change-only turn digest.

Provides:
- ``VerifiedTeamViewCache``: single shared implementation of the ``UA1_TEAM_VIEW_<team>``
  watcher, ``TrustStore`` + key-to-body verification, monotonic ``(key, writer_runtime)``
  sequence and bounded deleted-slot tombstone tracking, F9 catch-up eviction, watch
  liveness freshness (``last_watch_alive_at``), and ``team_services`` liveness tracking
  (``team_services_last_seen_at``) used by both agents (``TeamViewReader``) and the
  gateway (``assistant_gateway.team_view_tasks.GatewayTeamViewTasks``) (C22, C23).
- ``TeamViewReader``: thin agent-side wrapper adding immutable snapshots and compact,
  bounded, person-scoped, role-scoped turn digests with:
  - Authority-bound scoping (C03) via ``verified_meta_team_view_scope``.
  - Timestamp-free entry fingerprinting (C06).
  - Per-``(agent_id, role, person_ref, request_id)`` cursors committed only after context
    assembly succeeds (C07), emitting ``Team View (current):`` on the first turn,
    ``Team View Changes:`` with ``Still open:`` when relevant entries change, and
    ``Team View (still open):`` (or ``""`` when no open work exists) on unchanged
    consecutive stateless turns so empty-conversation turns retain baseline context (C21).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional, Union, cast

from pydantic import MISSING

from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.trust import VerifiedRecord
from custom_messages.wire.values import parse_timestamp
from custom_transport.protocol1.state_records import StateRecords, require_record_key
from custom_messages.team_view_keys import (
    TEAM_VIEW_RECORD,
    team_view_objective_key,
    team_view_request_key,
    team_view_roster_key,
    team_view_task_key,
    team_view_topologies_key,
)

_LOGGER = logging.getLogger(__name__)
_WATCH_BACKOFF_SECONDS = (1.0, 2.0, 5.0, 10.0, 30.0)
_DEFAULT_MAX_INACTIVE_SEQUENCES = 10_000
_DEFAULT_MAX_CURSORS = 2_048
_DEFAULT_WATCH_LIVENESS_INTERVAL_SECONDS = 5.0

# Bounded caps for standing digest sections (C21).
_MAX_STANDING_ROSTER = 20
_MAX_STANDING_REQUESTS = 10
_MAX_STANDING_TASKS = 20
_MAX_STANDING_OBJECTIVES = 10


def _present(value: Any) -> Any:
    return None if value is MISSING else value


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _noop() -> None:
    return None


@dataclass(frozen=True)
class TeamViewRosterEntry:
    """Verified ``entry='roster'`` record from ``UA1_TEAM_VIEW_<team>``."""

    key: str
    agent: str
    display_name: Optional[str]
    agent_type: str
    role: str
    availability: str
    updated_at: datetime
    sequence: int = 0
    writer_runtime: str = ""
    issued_at: Optional[datetime] = None

    def fingerprint(self) -> tuple[Any, ...]:
        return ("roster", self.agent, self.display_name, self.agent_type, self.role, self.availability)


@dataclass(frozen=True)
class TeamViewTaskEntry:
    """Verified ``entry='task'`` record from ``UA1_TEAM_VIEW_<team>``."""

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
    issued_at: Optional[datetime] = None

    def fingerprint(self) -> tuple[Any, ...]:
        return ("task", self.task_id, self.request_id, self.number, self.holder, self.state, self.objective_id)


@dataclass(frozen=True)
class TeamViewRequestEntry:
    """Verified ``entry='request'`` record from ``UA1_TEAM_VIEW_<team>``."""

    key: str
    request_id: str
    topology: str
    intent_version: int
    lead: str
    person: str
    state: str
    opened_at: datetime
    sequence: int = 0
    writer_runtime: str = ""
    issued_at: Optional[datetime] = None

    def fingerprint(self) -> tuple[Any, ...]:
        return ("request", self.request_id, self.topology, self.intent_version, self.lead, self.state)


@dataclass(frozen=True)
class TeamViewObjectiveEntry:
    """Verified ``entry='objective'`` record from ``UA1_TEAM_VIEW_<team>``."""

    key: str
    objective_id: str
    title: str
    state: str
    owner: str
    updated_at: datetime
    sequence: int = 0
    writer_runtime: str = ""
    issued_at: Optional[datetime] = None

    def fingerprint(self) -> tuple[Any, ...]:
        return ("objective", self.objective_id, self.title, self.state)


@dataclass(frozen=True)
class TeamViewTopologiesEntry:
    """Verified ``entry='topologies'`` record from ``UA1_TEAM_VIEW_<team>``."""

    key: str
    allowed: tuple[str, ...]
    default: str
    sequence: int = 0
    writer_runtime: str = ""
    issued_at: Optional[datetime] = None

    def fingerprint(self) -> tuple[Any, ...]:
        return ("topologies", self.allowed, self.default)


TeamViewEntry = Union[
    TeamViewRosterEntry,
    TeamViewTaskEntry,
    TeamViewRequestEntry,
    TeamViewObjectiveEntry,
    TeamViewTopologiesEntry,
]


@dataclass(frozen=True)
class TeamViewSnapshot:
    """Consistent, immutable point-in-time view of all five ``UA1_TEAM_VIEW_<team>`` entry types."""

    team: str
    roster: Mapping[str, TeamViewRosterEntry]
    tasks: Mapping[str, TeamViewTaskEntry]
    requests: Mapping[str, TeamViewRequestEntry]
    objectives: Mapping[str, TeamViewObjectiveEntry]
    topologies: Optional[TeamViewTopologiesEntry]
    last_watch_alive_at: Optional[datetime] = None


@dataclass(frozen=True)
class TeamViewDigestResult:
    """Rendered team-view digest text paired with a commit callback that advances the scope cursor (C07)."""

    text: str
    commit: Callable[[], None] = _noop


def parse_verified_team_view_entry(
    team: str,
    key: str,
    verified: VerifiedRecord,
    *,
    fallback_now: Optional[datetime] = None,
) -> TeamViewEntry:
    """Validate key-to-body binding and project a ``VerifiedRecord`` into a typed entry."""

    require_record_key(verified, key)
    if not key.startswith(f"{team}."):
        raise FrameRefused("invalid_body", f"team_view key {key!r} does not belong to team {team!r}", at="/key")
    body = verified.body
    entry_kind = _present(getattr(body, "entry", None))
    sequence = int(verified.document.sequence)
    writer_runtime = str(getattr(verified.document.writer, "runtime", ""))
    default_time = fallback_now or _utc_now()
    raw_issued = _present(getattr(verified.document, "issued_at", None))
    issued_at = parse_timestamp(str(raw_issued)) if isinstance(raw_issued, str) and raw_issued else None

    if entry_kind == "roster":
        agent = str(_present(getattr(body, "agent", None)) or "")
        expected = team_view_roster_key(team, agent)
        if key != expected:
            raise FrameRefused("invalid_body", f"team_view roster key mismatch for {agent!r}", at="/key")
        raw_name = _present(getattr(body, "display_name", None))
        display_name = str(raw_name).strip() if isinstance(raw_name, str) and raw_name.strip() else None
        raw_updated = _present(getattr(body, "updated_at", None))
        updated_at = parse_timestamp(str(raw_updated)) if isinstance(raw_updated, str) and raw_updated else default_time
        return TeamViewRosterEntry(
            key=key,
            agent=agent,
            display_name=display_name,
            agent_type=str(_present(getattr(body, "agent_type", None)) or ""),
            role=str(_present(getattr(body, "role", None)) or ""),
            availability=str(_present(getattr(body, "availability", None)) or ""),
            updated_at=updated_at,
            sequence=sequence,
            writer_runtime=writer_runtime,
            issued_at=issued_at,
        )

    if entry_kind == "task":
        task_id = str(_present(getattr(body, "task_id", None)) or "")
        expected = team_view_task_key(team, task_id)
        if key != expected:
            raise FrameRefused("invalid_body", f"team_view task key mismatch for {task_id!r}", at="/key")
        raw_since = _present(getattr(body, "since", None))
        since = parse_timestamp(str(raw_since)) if isinstance(raw_since, str) and raw_since else default_time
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
        return TeamViewTaskEntry(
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
            sequence=sequence,
            writer_runtime=writer_runtime,
            issued_at=issued_at,
        )

    if entry_kind == "request":
        request_id = str(_present(getattr(body, "request_id", None)) or "")
        expected = team_view_request_key(team, request_id)
        if key != expected:
            raise FrameRefused("invalid_body", f"team_view request key mismatch for {request_id!r}", at="/key")
        raw_opened = _present(getattr(body, "opened_at", None))
        opened_at = parse_timestamp(str(raw_opened)) if isinstance(raw_opened, str) and raw_opened else default_time
        return TeamViewRequestEntry(
            key=key,
            request_id=request_id,
            topology=str(_present(getattr(body, "topology", None)) or ""),
            intent_version=int(_present(getattr(body, "intent_version", 0)) or 0),
            lead=str(_present(getattr(body, "lead", None)) or ""),
            person=str(_present(getattr(body, "person", None)) or ""),
            state=str(_present(getattr(body, "state", None)) or ""),
            opened_at=opened_at,
            sequence=sequence,
            writer_runtime=writer_runtime,
            issued_at=issued_at,
        )

    if entry_kind == "objective":
        objective_id = str(_present(getattr(body, "objective_id", None)) or "")
        expected = team_view_objective_key(team, objective_id)
        if key != expected:
            raise FrameRefused("invalid_body", f"team_view objective key mismatch for {objective_id!r}", at="/key")
        raw_updated = _present(getattr(body, "updated_at", None))
        updated_at = parse_timestamp(str(raw_updated)) if isinstance(raw_updated, str) and raw_updated else default_time
        return TeamViewObjectiveEntry(
            key=key,
            objective_id=objective_id,
            title=str(_present(getattr(body, "title", None)) or ""),
            state=str(_present(getattr(body, "state", None)) or ""),
            owner=str(_present(getattr(body, "owner", None)) or ""),
            updated_at=updated_at,
            sequence=sequence,
            writer_runtime=writer_runtime,
            issued_at=issued_at,
        )

    if entry_kind == "topologies":
        expected = team_view_topologies_key(team)
        if key != expected:
            raise FrameRefused("invalid_body", f"team_view topologies key must be {expected!r}", at="/key")
        raw_allowed = _present(getattr(body, "allowed", None)) or ()
        allowed = tuple(str(item) for item in raw_allowed if str(item))
        return TeamViewTopologiesEntry(
            key=key,
            allowed=allowed,
            default=str(_present(getattr(body, "default", None)) or ""),
            sequence=sequence,
            writer_runtime=writer_runtime,
            issued_at=issued_at,
        )

    raise FrameRefused("invalid_body", f"unsupported team_view entry {entry_kind!r}", at="/body/entry")


class VerifiedTeamViewCache:
    """Shared verified cache and KV watcher for all five ``UA1_TEAM_VIEW_<team>`` entry types (C23)."""

    _REFUSED_LOG_EVENT: str = "team_view_entry_refused"
    _WATCH_FAILED_LOG_EVENT: str = "team_view_watch_failed"
    _WATCH_NAME_PREFIX: str = "team_view"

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
            raise ValueError(f"Invalid team id for {type(self).__name__}: {team!r}")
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

        self._entries_by_key: dict[str, TeamViewEntry] = {}
        self._roster_by_agent: dict[str, TeamViewRosterEntry] = {}
        self._tasks_by_id: dict[str, TeamViewTaskEntry] = {}
        self._requests_by_id: dict[str, TeamViewRequestEntry] = {}
        self._objectives_by_id: dict[str, TeamViewObjectiveEntry] = {}
        self._topologies: Optional[TeamViewTopologiesEntry] = None

        self._sequences: dict[tuple[str, str], tuple[int, str]] = {}
        self._key_writers: dict[str, set[str]] = {}
        self._inactive_slots: OrderedDict[tuple[str, str], bool] = OrderedDict()
        self._delete_generations: OrderedDict[str, int] = OrderedDict()
        self._cache_generation: int = 0
        self._key_cache_generations: dict[str, int] = {}

        # C09 + C22: Watch liveness (frozen on disconnect) and team_services last-confirmed timestamp.
        self._last_watch_alive_at: Optional[datetime] = None
        self._team_services_last_seen_at: Optional[datetime] = None
        self._latest_entry_issued_at: Optional[datetime] = None

        self.ready = asyncio.Event()
        self.running = False

    def bind_host(self, host: Any) -> None:
        self._host = host

    @property
    def is_connected(self) -> bool:
        return self._active_records() is not None or self.running or self.ready.is_set()

    @property
    def last_watch_alive_at(self) -> Optional[datetime]:
        """UTC timestamp when the ``UA1_TEAM_VIEW_<team>`` watch was last proven live (C09)."""

        return self._last_watch_alive_at

    @property
    def team_services_last_seen_at(self) -> Optional[datetime]:
        """UTC timestamp when ``team_services`` was last confirmed alive (reply or signed entry, C22)."""

        timestamps = [
            ts for ts in (self._team_services_last_seen_at, self._latest_entry_issued_at) if ts is not None
        ]
        return max(timestamps) if timestamps else None

    def record_team_services_seen(self, at: Optional[datetime] = None) -> None:
        """Record a live response from ``team_services`` for accurate offline staleness reporting (C22)."""

        moment = (at or self._now()).astimezone(timezone.utc)
        if self._team_services_last_seen_at is None or moment > self._team_services_last_seen_at:
            self._team_services_last_seen_at = moment

    def effective_as_of(self, *, writer_unreachable: bool = False) -> Optional[datetime]:
        """Effective freshness timestamp of the cache (C09, C22, F12).

        Returns ``None`` before initial catch-up. When ``writer_unreachable`` is True (serving
        offline cached status while ``team_services`` is down), bounds ``last_watch_alive_at``
        by ``team_services_last_seen_at`` (the latest of the last ``svc.team.*`` reply and the
        newest signed entry's ``issued_at``) and returns ``None`` if ``team_services`` has
        never been confirmed, so an empty live NATS watch never reports ``just now`` for an
        unconfirmed cache.
        """

        alive = self._last_watch_alive_at
        if alive is None:
            return None
        if not writer_unreachable:
            return alive
        writer_seen = self.team_services_last_seen_at
        if writer_seen is None:
            return None
        return min(alive, writer_seen)

    def cache_age_seconds(
        self,
        *,
        now: Optional[datetime] = None,
        writer_unreachable: bool = False,
    ) -> Optional[float]:
        """Age in seconds since ``effective_as_of``, or ``None`` before initial catch-up (C09, C22)."""

        as_of = self.effective_as_of(writer_unreachable=writer_unreachable)
        if as_of is None:
            return None
        moment = (now or self._now()).astimezone(timezone.utc)
        return max(0.0, (moment - as_of.astimezone(timezone.utc)).total_seconds())

    def _active_records(self) -> Optional[StateRecords]:
        if self._host is not None:
            records = getattr(self._host, "records", None)
            if records is not None:
                return cast(StateRecords, records)
        return self._records_fn() if self._records_fn is not None else None

    def roster_agent(self, agent_id: str) -> Optional[TeamViewRosterEntry]:
        return self._roster_by_agent.get(agent_id) if agent_id else None

    async def lookup_roster_agent(
        self,
        agent_id: str,
        *,
        refresh: bool = False,
    ) -> Optional[TeamViewRosterEntry]:
        """Return verified ``UA1_TEAM_VIEW_<team>`` roster entry, doing a direct KV read on miss (C02)."""

        if not agent_id:
            return None
        if not refresh:
            cached = self._roster_by_agent.get(agent_id)
            if cached is not None:
                return cached
        records = self._active_records()
        if records is None:
            return self._roster_by_agent.get(agent_id)
        key = team_view_roster_key(self.team, agent_id)
        delete_gen_before = self._delete_generations.get(key, 0)
        try:
            stored = await records.read_report(TEAM_VIEW_RECORD, key, now=self._now())
        except FrameRefused as refused:
            self._logger.warning(
                "Refused invalid UA1_TEAM_VIEW roster entry during direct lookup. "
                "event=team_view_roster_lookup_refused team=%s agent_id=%s key=%s code=%s detail=%s",
                self.team,
                agent_id,
                key,
                refused.code,
                refused.detail,
            )
            return None
        if stored is None:
            self._delete_cached_key(key)
            return None
        if self._delete_generations.get(key, 0) != delete_gen_before:
            return self._roster_by_agent.get(agent_id)
        try:
            entry = self._accept_verified_entry(key, stored.record)
            return entry if isinstance(entry, TeamViewRosterEntry) else self._roster_by_agent.get(agent_id)
        except FrameRefused as refused:
            self._logger.warning(
                "Refused UA1_TEAM_VIEW roster entry during direct lookup. "
                "event=team_view_roster_lookup_refused team=%s agent_id=%s key=%s code=%s detail=%s",
                self.team,
                agent_id,
                key,
                refused.code,
                refused.detail,
            )
            return self._roster_by_agent.get(agent_id) if refused.code == "replayed" else None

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

    def _on_entries_mutated(self) -> None:
        """Hook for subclasses (e.g., ``TeamViewReader``) to rebuild read-only snapshots on data changes."""

    def _mark_inactive_slot(self, slot: tuple[str, str], *, deleted: bool) -> None:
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
        if isinstance(removed, TeamViewRosterEntry):
            if self._roster_by_agent.get(removed.agent) == removed:
                self._roster_by_agent.pop(removed.agent, None)
        elif isinstance(removed, TeamViewTaskEntry):
            if self._tasks_by_id.get(removed.task_id) == removed:
                self._tasks_by_id.pop(removed.task_id, None)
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
        self._on_entries_mutated()

    def _evict_unseen_cached_key_on_catchup(self, key: str) -> None:
        removed = self._entries_by_key.pop(key, None)
        self._key_cache_generations.pop(key, None)
        self._remove_entry_indexes(key, removed)
        for writer_runtime in tuple(self._key_writers.get(key, ())):
            self._mark_inactive_slot((key, writer_runtime), deleted=False)

    def _index_entry(self, key: str, entry: TeamViewEntry) -> None:
        if isinstance(entry, TeamViewRosterEntry):
            self._roster_by_agent[entry.agent] = entry
        elif isinstance(entry, TeamViewTaskEntry):
            self._tasks_by_id[entry.task_id] = entry
        elif isinstance(entry, TeamViewRequestEntry):
            self._requests_by_id[entry.request_id] = entry
        elif isinstance(entry, TeamViewObjectiveEntry):
            self._objectives_by_id[entry.objective_id] = entry
        elif isinstance(entry, TeamViewTopologiesEntry):
            self._topologies = entry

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
        self._index_entry(key, entry)
        if entry.issued_at is not None and (
            self._latest_entry_issued_at is None or entry.issued_at > self._latest_entry_issued_at
        ):
            self._latest_entry_issued_at = entry.issued_at
        self._cache_generation += 1
        self._key_cache_generations[key] = self._cache_generation
        self._on_entries_mutated()
        return entry

    async def _verify_and_cache_raw(self, key: str, raw: bytes) -> Optional[TeamViewEntry]:
        trust_store = self._active_trust_store()
        if trust_store is None:
            return None
        now = self._now()
        try:
            verified = trust_store.verify(raw, record=TEAM_VIEW_RECORD, now=now)
        except FrameRefused as refused:
            fetch_trust = self._active_fetch_trust()
            if refused.code != "unknown_key" or fetch_trust is None:
                self._logger.warning(
                    "Refused invalid UA1_TEAM_VIEW entry. "
                    "event=%s team=%s key=%s code=%s detail=%s",
                    self._REFUSED_LOG_EVENT,
                    self.team,
                    key,
                    refused.code,
                    refused.detail,
                )
                return None
            # Always retry verify() after awaiting fetch_trust(raw): another concurrent
            # watcher on the same MessageHost (such as host_runtime or team_agents) can
            # add the same writer certificate to the shared TrustStore while our fetch is
            # in flight, making take_trust_record()/add() return False ("already present")
            # even though the certificate is now trusted and verify() will succeed.
            await fetch_trust(raw)
            try:
                verified = trust_store.verify(raw, record=TEAM_VIEW_RECORD, now=now)
            except FrameRefused as retry_refused:
                self._logger.warning(
                    "Refused invalid UA1_TEAM_VIEW entry after trust fetch. "
                    "event=%s team=%s key=%s code=%s detail=%s",
                    self._REFUSED_LOG_EVENT,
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
                "Refused invalid UA1_TEAM_VIEW entry. "
                "event=%s team=%s key=%s code=%s detail=%s",
                self._REFUSED_LOG_EVENT,
                self.team,
                key,
                refused.code,
                refused.detail,
            )
            return None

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
            evicted = False
            for stale_key in pre_existing_keys:
                if stale_key in seen_on_init:
                    continue
                if self._key_cache_generations.get(stale_key, 0) > watch_start_gen:
                    continue
                self._evict_unseen_cached_key_on_catchup(stale_key)
                evicted = True
            reconciled = True
            self._last_watch_alive_at = self._now()
            if evicted:
                self._on_entries_mutated()
            self.ready.set()

        async def _consume() -> None:
            async with contextlib.aclosing(
                records.watch(
                    TEAM_VIEW_RECORD,
                    ">",
                    team=self.team,
                    caught_up=caught_up,
                )
            ) as changes:
                async for key, raw in changes:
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
                    # C23: Update watch liveness timestamp only (no full snapshot rebuild on idle ticks).
                    self._last_watch_alive_at = self._now()

        consume_task = asyncio.create_task(_consume(), name=f"{self._WATCH_NAME_PREFIX}_watch_{self.team}")
        caught_up_task = asyncio.create_task(_mark_caught_up(), name=f"{self._WATCH_NAME_PREFIX}_init_{self.team}")
        liveness_task = asyncio.create_task(
            _liveness_heartbeat(), name=f"{self._WATCH_NAME_PREFIX}_liveness_{self.team}"
        )
        stop_task = asyncio.create_task(stop.wait(), name=f"{self._WATCH_NAME_PREFIX}_stop_{self.team}")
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
        """Watch ``UA1_TEAM_VIEW_<team>`` until ``stop``, reconnecting on transient failures."""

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
                        "UA1_TEAM_VIEW watcher stopped unexpectedly; retrying after backoff. "
                        "event=%s team=%s attempt=%d retry_in_seconds=%.1f",
                        self._WATCH_FAILED_LOG_EVENT,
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


def _format_roster_line(entry: TeamViewRosterEntry) -> str:
    label = entry.display_name or entry.agent
    id_suffix = f" [id:{entry.agent}]" if entry.display_name and entry.display_name != entry.agent else ""
    return f"- {label}{id_suffix} ({entry.agent_type}, {entry.role}): {entry.availability}"


def _format_request_line(entry: TeamViewRequestEntry) -> str:
    return (
        f"- request {entry.request_id}: state={entry.state}, "
        f"topology={entry.topology}, lead={entry.lead}"
    )


def _format_task_line(entry: TeamViewTaskEntry) -> str:
    holder = entry.holder or "unassigned"
    obj_part = f", objective={entry.objective_id}" if entry.objective_id else ""
    return f"- task #{entry.number} ({entry.task_id}): state={entry.state}, holder={holder}{obj_part}"


def _format_objective_line(entry: TeamViewObjectiveEntry) -> str:
    return f'- objective {entry.objective_id} ("{entry.title}"): state={entry.state}'


def _format_topologies_line(entry: TeamViewTopologiesEntry) -> str:
    return f"- topologies: default={entry.default}, allowed={', '.join(entry.allowed)}"


def _entry_label(entry: TeamViewEntry) -> str:
    if isinstance(entry, TeamViewRosterEntry):
        return f"roster {entry.display_name or entry.agent} ({entry.agent})"
    if isinstance(entry, TeamViewTaskEntry):
        return f"task #{entry.number} ({entry.task_id})"
    if isinstance(entry, TeamViewRequestEntry):
        return f"request {entry.request_id}"
    if isinstance(entry, TeamViewObjectiveEntry):
        return f'objective {entry.objective_id} ("{entry.title}")'
    return "topologies"


def _format_entry_line(entry: TeamViewEntry) -> str:
    if isinstance(entry, TeamViewRosterEntry):
        return _format_roster_line(entry)
    if isinstance(entry, TeamViewTaskEntry):
        return _format_task_line(entry)
    if isinstance(entry, TeamViewRequestEntry):
        return _format_request_line(entry)
    if isinstance(entry, TeamViewObjectiveEntry):
        return _format_objective_line(entry)
    return _format_topologies_line(entry)


def _entry_sort_key(entry: TeamViewEntry) -> tuple[int, str]:
    if isinstance(entry, TeamViewRosterEntry):
        return (0, entry.agent)
    if isinstance(entry, TeamViewRequestEntry):
        return (1, entry.request_id)
    if isinstance(entry, TeamViewTaskEntry):
        return (2, f"{entry.request_id}:{entry.number:06d}:{entry.task_id}")
    if isinstance(entry, TeamViewObjectiveEntry):
        return (3, entry.objective_id)
    return (4, entry.key)


def _ordered_entries(entries: Iterable[TeamViewEntry]) -> list[TeamViewEntry]:
    return sorted(entries, key=_entry_sort_key)


def _bounded_standing_lines(entries: Iterable[TeamViewEntry]) -> list[str]:
    """Render a compact, bounded standing list by category (C21)."""

    roster: list[TeamViewRosterEntry] = []
    requests: list[TeamViewRequestEntry] = []
    tasks: list[TeamViewTaskEntry] = []
    objectives: list[TeamViewObjectiveEntry] = []
    topologies: list[TeamViewTopologiesEntry] = []
    for item in _ordered_entries(entries):
        if isinstance(item, TeamViewRosterEntry):
            roster.append(item)
        elif isinstance(item, TeamViewRequestEntry):
            requests.append(item)
        elif isinstance(item, TeamViewTaskEntry):
            tasks.append(item)
        elif isinstance(item, TeamViewObjectiveEntry):
            objectives.append(item)
        elif isinstance(item, TeamViewTopologiesEntry):
            topologies.append(item)

    lines: list[str] = []
    for bucket, cap, plural in (
        (roster, _MAX_STANDING_ROSTER, "roster entries"),
        (requests, _MAX_STANDING_REQUESTS, "requests"),
        (tasks, _MAX_STANDING_TASKS, "tasks"),
        (objectives, _MAX_STANDING_OBJECTIVES, "objectives"),
    ):
        for item in bucket[:cap]:
            lines.append(_format_entry_line(item))
        if len(bucket) > cap:
            lines.append(f"- ... (+{len(bucket) - cap} more {plural})")
    for item in topologies:
        lines.append(_format_entry_line(item))
    return lines


class TeamViewReader(VerifiedTeamViewCache):
    """Agent-side ``UA1_TEAM_VIEW_<team>`` reader adding thread-safe snapshots and turn digests."""

    _REFUSED_LOG_EVENT = "agent_team_view_entry_refused"
    _WATCH_FAILED_LOG_EVENT = "agent_team_view_watch_failed"
    _WATCH_NAME_PREFIX = "agent_team_view"

    def __init__(
        self,
        team: str,
        *,
        records_fn: Optional[Callable[[], Optional[StateRecords]]] = None,
        trust_fn: Optional[Callable[[], Any]] = None,
        fetch_trust_fn: Optional[Callable[[bytes], Awaitable[bool]]] = None,
        clock: Callable[[], datetime] = _utc_now,
        max_inactive_sequences: int = _DEFAULT_MAX_INACTIVE_SEQUENCES,
        max_cursors: int = _DEFAULT_MAX_CURSORS,
        liveness_interval_seconds: float = _DEFAULT_WATCH_LIVENESS_INTERVAL_SECONDS,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        super().__init__(
            team,
            records_fn=records_fn,
            trust_fn=trust_fn,
            fetch_trust_fn=fetch_trust_fn,
            clock=clock,
            max_inactive_sequences=max_inactive_sequences,
            liveness_interval_seconds=liveness_interval_seconds,
            logger=logger,
        )
        self._max_cursors = max(1, int(max_cursors))
        self._snapshot: TeamViewSnapshot = TeamViewSnapshot(
            team=team,
            roster=MappingProxyType({}),
            tasks=MappingProxyType({}),
            requests=MappingProxyType({}),
            objectives=MappingProxyType({}),
            topologies=None,
            last_watch_alive_at=None,
        )
        # C07 + C21: Per-(agent_id, role, person_ref, request_id) digest cursor, thread-safe.
        self._cursor_lock = threading.Lock()
        self._cursors: OrderedDict[tuple[str, tuple[str, str, str]], dict[str, tuple[tuple[Any, ...], str]]] = (
            OrderedDict()
        )

    def _on_entries_mutated(self) -> None:
        self._snapshot = TeamViewSnapshot(
            team=self.team,
            roster=MappingProxyType(dict(self._roster_by_agent)),
            tasks=MappingProxyType(dict(self._tasks_by_id)),
            requests=MappingProxyType(dict(self._requests_by_id)),
            objectives=MappingProxyType(dict(self._objectives_by_id)),
            topologies=self._topologies,
            last_watch_alive_at=self._last_watch_alive_at,
        )

    def snapshot(self) -> TeamViewSnapshot:
        """Read-only snapshot safe to read from any thread without locks."""

        snap = self._snapshot
        if snap.last_watch_alive_at == self._last_watch_alive_at:
            return snap
        return TeamViewSnapshot(
            team=snap.team,
            roster=snap.roster,
            tasks=snap.tasks,
            requests=snap.requests,
            objectives=snap.objectives,
            topologies=snap.topologies,
            last_watch_alive_at=self._last_watch_alive_at,
        )

    def roster_agent(self, agent_id: str) -> Optional[TeamViewRosterEntry]:
        return self._snapshot.roster.get(agent_id) if agent_id else None

    def cached_task(self, task_id: str) -> Optional[TeamViewTaskEntry]:
        return self._snapshot.tasks.get(task_id) if task_id else None

    # -- Person-scoped, change-only turn digest (A3, C03, C06, C07, C21) --------------

    def _scoped_entries(
        self,
        snap: TeamViewSnapshot,
        *,
        is_team_lead: bool,
        person_ref: Optional[str],
        request_id: Optional[str],
    ) -> dict[str, TeamViewEntry]:
        """Select only the entries visible to this agent's role, verified person, and request."""

        visible: dict[str, TeamViewEntry] = {}
        for agent_id in sorted(snap.roster):
            item = snap.roster[agent_id]
            visible[item.key] = item
        if snap.topologies is not None:
            visible[snap.topologies.key] = snap.topologies

        if is_team_lead:
            if not person_ref:
                return visible
            visible_request_ids: set[str] = set()
            for req_id in sorted(snap.requests):
                req = snap.requests[req_id]
                if req.person == person_ref:
                    visible[req.key] = req
                    visible_request_ids.add(req.request_id)
            if request_id:
                existing_req = snap.requests.get(request_id)
                if existing_req is None or existing_req.person == person_ref:
                    visible_request_ids.add(request_id)
            for task_id in sorted(snap.tasks):
                task = snap.tasks[task_id]
                if task.request_id in visible_request_ids:
                    visible[task.key] = task
            for obj_id in sorted(snap.objectives):
                obj = snap.objectives[obj_id]
                if obj.owner == person_ref:
                    visible[obj.key] = obj
            return visible

        if not request_id or not person_ref:
            return visible
        req_entry = snap.requests.get(request_id)
        if req_entry is not None:
            if req_entry.person != person_ref:
                return visible
            visible[req_entry.key] = req_entry
        referenced_objectives: set[str] = set()
        for task_id in sorted(snap.tasks):
            task = snap.tasks[task_id]
            if task.request_id == request_id:
                visible[task.key] = task
                if task.objective_id:
                    referenced_objectives.add(task.objective_id)
        for obj_id in sorted(referenced_objectives):
            maybe_obj = snap.objectives.get(obj_id)
            if maybe_obj is not None and maybe_obj.owner == person_ref:
                visible[maybe_obj.key] = maybe_obj
        return visible

    def build_turn_digest(
        self,
        *,
        agent_id: str,
        is_team_lead: bool,
        person_ref: Optional[str],
        request_id: Optional[str] = None,
    ) -> TeamViewDigestResult:
        """Build a person-scoped change-only digest without advancing the cursor until ``commit()`` runs (C07, C21).

        - Cursors are keyed by ``(agent_id, role, person_ref, request_id)`` for both leads and
          workers so parallel lanes and new requests never consume each other's baseline (C21).
        - On the first turn of a scope, emits a bounded standing snapshot (``Team View (current):``).
        - On later turns of the same scope with no meaningful changes, emits a compact
          ``Team View (still open):`` summary when open requests, tasks, or objectives remain
          in scope, or ``""`` when no open work exists (A3, C06, C21).
        - On later turns of the same scope when entries changed or disappeared, emits a
          ``Team View Changes:`` delta together with a bounded ``Still open:`` list of
          still-open work items in scope so stateless turns retain full context (C21).
        """

        if not agent_id:
            return TeamViewDigestResult("", _noop)
        snap = self._snapshot
        scoped = self._scoped_entries(
            snap,
            is_team_lead=is_team_lead,
            person_ref=person_ref,
            request_id=request_id,
        )
        current_state: dict[str, tuple[tuple[Any, ...], str]] = {
            key: (entry.fingerprint(), _entry_label(entry))
            for key, entry in scoped.items()
        }
        scope_key = (
            "lead" if is_team_lead else "worker",
            person_ref or "",
            request_id or "",
        )
        cursor_key = (agent_id, scope_key)

        with self._cursor_lock:
            previous = self._cursors.get(cursor_key)

        if previous is None:
            if not current_state:
                return TeamViewDigestResult("", _noop)
            lines = ["Team View (current):"]
            lines.extend(_bounded_standing_lines(scoped.values()))
        else:
            changed_entries = [
                scoped[key]
                for key in scoped
                if previous.get(key, (None, ""))[0] != current_state[key][0]
            ]
            removed_labels = [
                previous[key][1]
                for key in sorted(previous)
                if key not in current_state
            ]
            open_work = [
                entry
                for entry in scoped.values()
                if isinstance(entry, (TeamViewRequestEntry, TeamViewTaskEntry, TeamViewObjectiveEntry))
            ]
            if not changed_entries and not removed_labels:
                # C21: Every model turn starts with an empty conversation, so keep a bounded
                # standing view of active work items (requests, tasks, objectives) visible on
                # later turns while omitting unchanged roster/topologies. When no open work
                # exists in scope, emit nothing so idle/system turns stay silent (A3, C06).
                if not open_work:
                    return TeamViewDigestResult("", _noop)
                lines = ["Team View (still open):"]
                lines.extend(_bounded_standing_lines(open_work))
            else:
                changed_keys = {entry.key for entry in changed_entries}
                lines = ["Team View Changes:"]
                lines.extend(_format_entry_line(entry) for entry in _ordered_entries(changed_entries))
                for label in removed_labels:
                    lines.append(f"- removed {label}")
                # C21: Include still-open work items (requests, tasks, objectives) not already
                # listed in the delta so stateless empty-conversation turns retain standing work.
                still_open_work = [entry for entry in open_work if entry.key not in changed_keys]
                if still_open_work:
                    lines.append("Still open:")
                    lines.extend(_bounded_standing_lines(still_open_work))

        def _commit() -> None:
            with self._cursor_lock:
                self._cursors[cursor_key] = current_state
                self._cursors.move_to_end(cursor_key)
                while len(self._cursors) > self._max_cursors:
                    self._cursors.popitem(last=False)

        return TeamViewDigestResult("\n".join(lines), _commit)

    def render_turn_digest(
        self,
        *,
        agent_id: str,
        is_team_lead: bool,
        person_ref: Optional[str],
        request_id: Optional[str] = None,
        advance_cursor: bool = True,
    ) -> str:
        """Render the person-scoped change-only digest and optionally advance the cursor."""

        result = self.build_turn_digest(
            agent_id=agent_id,
            is_team_lead=is_team_lead,
            person_ref=person_ref,
            request_id=request_id,
        )
        if advance_cursor:
            result.commit()
        return result.text


def team_view_digest_for_agent(
    agent: Any,
    meta: Any,
    *,
    request_id: Optional[str] = None,
) -> TeamViewDigestResult:
    """Build the verified, person-scoped change-only team-view digest for ``agent``'s turn (C03, C07)."""

    from custom_agents.access_runtime import verified_meta_team_view_scope
    from custom_agents.agent_requests import process_host

    host = process_host()
    reader = getattr(host, "team_view_reader", None) if host is not None else None
    if reader is None or not getattr(reader, "ready", None) or not reader.ready.is_set():
        return TeamViewDigestResult("", _noop)
    person_ref, verified_request_id = verified_meta_team_view_scope(agent, meta)
    result = reader.build_turn_digest(
        agent_id=str(getattr(agent, "id", "") or ""),
        is_team_lead=bool(getattr(agent, "is_team_lead", False)),
        person_ref=person_ref,
        request_id=verified_request_id or request_id,
    )
    return cast(TeamViewDigestResult, result)


__all__ = [
    "TeamViewDigestResult",
    "TeamViewEntry",
    "TeamViewObjectiveEntry",
    "TeamViewReader",
    "TeamViewRequestEntry",
    "TeamViewRosterEntry",
    "TeamViewSnapshot",
    "TeamViewTaskEntry",
    "TeamViewTopologiesEntry",
    "VerifiedTeamViewCache",
    "parse_verified_team_view_entry",
    "team_view_digest_for_agent",
]

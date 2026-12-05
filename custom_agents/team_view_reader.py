"""Agent-side ``UA1_TEAM_VIEW_<team>`` watcher, verified cache, and change-only turn digest.

Watches all five signed entry types written by ``team_services.team_view`` under
``UA1_TEAM_VIEW_<team>`` (``roster``, ``task``, ``request``, ``objective``, ``topologies``),
verifies every record against the host's ``TrustStore`` and deterministic key invariants,
tracks watch liveness freshness (``last_watch_alive_at``), and renders a compact,
person-scoped, change-only digest for prompt context assembly:

- **Authority-bound scoping (C03):** Turn ``person_ref`` and ``request_id`` come strictly
  from the turn's verified authority token (``verified_meta_team_view_scope``). Unverified
  message fields never select another person's requests, tasks, or Objectives, and no chat
  IDs, canonical user IDs, or raw person details appear in the digest.
- **Timestamp-free fingerprinting (C06):** Entry fingerprints cover only meaningful fields
  (excluding ``updated_at``, ``since``, ``opened_at``, and ``sequence``) so routine record
  refreshes produce zero digest output.
- **Per-(agent, scope) commit-on-use cursor (C07):** Digest cursors are keyed by
  ``(agent_id, role, person_ref, request_id_for_worker)`` and advance only when the
  returned ``commit()`` callback runs after context assembly succeeds.
- **Watch freshness (C09):** ``last_watch_alive_at`` is ``None`` until initial catch-up,
  updates on delivered KV events and periodic watch liveness checks while connected, and
  freezes on disconnect.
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
from typing import Any, Awaitable, Callable, Mapping, Optional, Union, cast

from pydantic import MISSING

from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.trust import VerifiedRecord
from custom_messages.wire.values import parse_timestamp
from custom_transport.protocol1.state_records import StateRecords, require_record_key
from team_services.team_view import (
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
        )

    raise FrameRefused("invalid_body", f"unsupported team_view entry {entry_kind!r}", at="/body/entry")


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


class TeamViewReader:
    """Watches ``UA1_TEAM_VIEW_<team>`` across all 5 entry types and builds person-scoped turn digests."""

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
        if not team or "." in team:
            raise ValueError(f"Invalid team id for TeamViewReader: {team!r}")
        self.team = team
        self._records_fn = records_fn
        self._trust_fn = trust_fn
        self._fetch_trust_fn = fetch_trust_fn
        self._clock = clock
        self._max_inactive_sequences = max(1, int(max_inactive_sequences))
        self._max_cursors = max(1, int(max_cursors))
        self._liveness_interval_seconds = max(0.05, float(liveness_interval_seconds))
        self._logger = logger
        self._host: Optional[Any] = None

        self._by_key: dict[str, TeamViewEntry] = {}
        self._sequences: dict[tuple[str, str], tuple[int, str]] = {}
        self._key_writers: dict[str, set[str]] = {}
        self._inactive_slots: OrderedDict[tuple[str, str], bool] = OrderedDict()
        self._cache_generation: int = 0
        self._key_cache_generations: dict[str, int] = {}
        self._last_watch_alive_at: Optional[datetime] = None

        self._snapshot: TeamViewSnapshot = TeamViewSnapshot(
            team=team,
            roster=MappingProxyType({}),
            tasks=MappingProxyType({}),
            requests=MappingProxyType({}),
            objectives=MappingProxyType({}),
            topologies=None,
            last_watch_alive_at=None,
        )
        # C07: Per-(agent_id, scope) digest cursor, thread-safe for concurrent turns.
        self._cursor_lock = threading.Lock()
        self._cursors: OrderedDict[tuple[str, tuple[str, str, str]], dict[str, tuple[tuple[Any, ...], str]]] = (
            OrderedDict()
        )
        self.ready = asyncio.Event()
        self.running = False

    def bind_host(self, host: Any) -> None:
        self._host = host

    @property
    def last_watch_alive_at(self) -> Optional[datetime]:
        """UTC timestamp when the ``UA1_TEAM_VIEW_<team>`` watch was last proven live (C09)."""

        return self._last_watch_alive_at

    def cache_age_seconds(self, *, now: Optional[datetime] = None) -> Optional[float]:
        """Age in seconds since ``last_watch_alive_at``, or ``None`` before initial catch-up (C09)."""

        alive = self._last_watch_alive_at
        if alive is None:
            return None
        moment = (now or self._now()).astimezone(timezone.utc)
        return max(0.0, (moment - alive.astimezone(timezone.utc)).total_seconds())

    def snapshot(self) -> TeamViewSnapshot:
        """Read-only snapshot safe to read from any thread without locks."""

        return self._snapshot

    def roster_agent(self, agent_id: str) -> Optional[TeamViewRosterEntry]:
        return self._snapshot.roster.get(agent_id) if agent_id else None

    def cached_task(self, task_id: str) -> Optional[TeamViewTaskEntry]:
        return self._snapshot.tasks.get(task_id) if task_id else None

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

    def _rebuild_snapshot(self) -> None:
        roster: dict[str, TeamViewRosterEntry] = {}
        tasks: dict[str, TeamViewTaskEntry] = {}
        requests: dict[str, TeamViewRequestEntry] = {}
        objectives: dict[str, TeamViewObjectiveEntry] = {}
        topologies: Optional[TeamViewTopologiesEntry] = None
        for entry in self._by_key.values():
            if isinstance(entry, TeamViewRosterEntry):
                roster[entry.agent] = entry
            elif isinstance(entry, TeamViewTaskEntry):
                tasks[entry.task_id] = entry
            elif isinstance(entry, TeamViewRequestEntry):
                requests[entry.request_id] = entry
            elif isinstance(entry, TeamViewObjectiveEntry):
                objectives[entry.objective_id] = entry
            elif isinstance(entry, TeamViewTopologiesEntry):
                topologies = entry
        self._snapshot = TeamViewSnapshot(
            team=self.team,
            roster=MappingProxyType(roster),
            tasks=MappingProxyType(tasks),
            requests=MappingProxyType(requests),
            objectives=MappingProxyType(objectives),
            topologies=topologies,
            last_watch_alive_at=self._last_watch_alive_at,
        )

    def _mark_inactive_slot(self, slot: tuple[str, str], *, deleted: bool) -> None:
        existing_deleted = self._inactive_slots.get(slot, False)
        self._inactive_slots[slot] = bool(deleted or existing_deleted)
        self._inactive_slots.move_to_end(slot)
        while len(self._inactive_slots) > self._max_inactive_sequences:
            (evicted_key, evicted_writer), _ = self._inactive_slots.popitem(last=False)
            active = self._by_key.get(evicted_key)
            if active is None or active.writer_runtime != evicted_writer:
                self._sequences.pop((evicted_key, evicted_writer), None)
                writers = self._key_writers.get(evicted_key)
                if writers is not None:
                    writers.discard(evicted_writer)
                    if not writers:
                        self._key_writers.pop(evicted_key, None)

    def _delete_cached_key(self, key: str) -> None:
        self._by_key.pop(key, None)
        self._key_cache_generations.pop(key, None)
        for writer_runtime in tuple(self._key_writers.get(key, ())):
            self._mark_inactive_slot((key, writer_runtime), deleted=True)
        self._rebuild_snapshot()

    def _evict_unseen_cached_key_on_catchup(self, key: str) -> None:
        self._by_key.pop(key, None)
        self._key_cache_generations.pop(key, None)
        for writer_runtime in tuple(self._key_writers.get(key, ())):
            self._mark_inactive_slot((key, writer_runtime), deleted=False)

    def _accept_verified(self, key: str, verified: VerifiedRecord) -> TeamViewEntry:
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
        previous = self._by_key.get(key)
        if previous is not None and previous.writer_runtime != entry.writer_runtime:
            self._mark_inactive_slot((key, previous.writer_runtime), deleted=False)
        self._by_key[key] = entry
        self._cache_generation += 1
        self._key_cache_generations[key] = self._cache_generation
        self._rebuild_snapshot()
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
            if refused.code != "unknown_key" or fetch_trust is None or not await fetch_trust(raw):
                self._logger.warning(
                    "Agent TeamViewReader refused invalid UA1_TEAM_VIEW entry. "
                    "event=agent_team_view_entry_refused team=%s key=%s code=%s detail=%s",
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
                    "Agent TeamViewReader refused invalid UA1_TEAM_VIEW entry after trust fetch. "
                    "event=agent_team_view_entry_refused team=%s key=%s code=%s detail=%s",
                    self.team,
                    key,
                    retry_refused.code,
                    retry_refused.detail,
                )
                return None
        try:
            return self._accept_verified(key, verified)
        except FrameRefused as refused:
            self._logger.warning(
                "Agent TeamViewReader refused invalid UA1_TEAM_VIEW entry. "
                "event=agent_team_view_entry_refused team=%s key=%s code=%s detail=%s",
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
        pre_existing_keys = set(self._by_key)
        reconciled = False

        def _touch_alive() -> None:
            self._last_watch_alive_at = self._now()
            self._rebuild_snapshot()

        def _reconcile_caught_up() -> None:
            nonlocal reconciled
            if reconciled:
                return
            for stale_key in pre_existing_keys:
                if stale_key in seen_on_init:
                    continue
                if self._key_cache_generations.get(stale_key, 0) > watch_start_gen:
                    continue
                self._evict_unseen_cached_key_on_catchup(stale_key)
            reconciled = True
            _touch_alive()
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
                    _touch_alive()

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
                    _touch_alive()

        consume_task = asyncio.create_task(_consume(), name=f"agent_team_view_watch_{self.team}")
        caught_up_task = asyncio.create_task(_mark_caught_up(), name=f"agent_team_view_init_{self.team}")
        liveness_task = asyncio.create_task(_liveness_heartbeat(), name=f"agent_team_view_liveness_{self.team}")
        stop_task = asyncio.create_task(stop.wait(), name=f"agent_team_view_stop_{self.team}")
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
            await asyncio.gather(consume_task, caught_up_task, liveness_task, stop_task, return_exceptions=True)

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
                        "Agent UA1_TEAM_VIEW watcher stopped unexpectedly; retrying after backoff. "
                        "event=agent_team_view_watch_failed team=%s attempt=%d retry_in_seconds=%.1f",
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

    # -- Person-scoped, change-only turn digest (A3, C03, C06, C07) -------------------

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

        # Worker scope: roster + topologies + only its own request (when owned by person_ref),
        # tasks of that request, and objectives referenced by those tasks & owned by person_ref.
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
        """Build a person-scoped change-only digest without advancing the cursor until ``commit()`` runs (C07)."""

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
            "" if is_team_lead else (request_id or ""),
        )
        cursor_key = (agent_id, scope_key)

        with self._cursor_lock:
            previous = self._cursors.get(cursor_key)

        if previous is None:
            if not current_state:
                return TeamViewDigestResult("", _noop)
            lines = ["Team View (current):"]
            lines.extend(_format_entry_line(entry) for entry in _ordered_entries(scoped.values()))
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
            if not changed_entries and not removed_labels:
                return TeamViewDigestResult("", _noop)
            lines = ["Team View Changes:"]
            lines.extend(_format_entry_line(entry) for entry in _ordered_entries(changed_entries))
            for label in removed_labels:
                lines.append(f"- removed {label}")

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


def _ordered_entries(entries: Any) -> list[TeamViewEntry]:
    return sorted(entries, key=_entry_sort_key)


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
    "parse_verified_team_view_entry",
    "team_view_digest_for_agent",
]

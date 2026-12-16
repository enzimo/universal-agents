"""Single writer for all five ``UA1_TEAM_VIEW_<team>`` entry types owned by ``team_services``.

Every entry lives under a three-part KV-safe key ``<team>.<entry>.<id>`` matching
``state_key`` (``^[A-Za-z0-9_-]{1,64}$``) and ``TrustStore._check_state_report``:

- ``<team>.roster.<agent_id>``: live and temporarily offline team members derived from
  ``TeamAgents``; written only when ``(display_name, agent_type, role, availability)``
  changes (avoiding refresh churn), marked ``offline`` on temporary host drops, and
  deleted when the agent leaves for good.
- ``<team>.task.<sha256_unpadded(task_id)>``: authoritative task custody view maintained
  by ``TeamViewTaskWriter`` (preserved unchanged for Step 7a/7b/8 behavior).
- ``<team>.request.<sha256_unpadded(request_id)>``: open person-scoped request summary
  derived from open custody rows; emits ``topology="hub_and_spoke"`` and
  ``intent_version=0`` until the later unified request-record step stores per-request
  topology and intent version, and deletes when no open tasks remain or the person departs.
- ``<team>.objective.<sha256_unpadded(objective_id)>``: open Objective summary for
  ``proposed``, ``active``, ``paused``, and ``blocked`` states only; maps
  ``owner_canonical_user_id`` through ``PeopleDirectory`` to the active person's opaque
  ``person_ref`` (omitting and deleting when unmapped or inactive), deletes on closed or
  deleting states and person departure, and reconciles on a short background interval so
  Objective edits made in the team lead process appear within seconds.
- ``<team>.topologies.current``: team topology policy (``allowed=["hub_and_spoke"]``,
  ``default="hub_and_spoke"``).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import re
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterable, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Optional

from access_control.people_directory import PeopleDirectory
from custom_messages.records.objectives import ObjectiveRecord
from custom_messages.wire.encoding import b64url, format_timestamp
from custom_transport.protocol1.state_records import StateRecords, rising_sequence
from custom_transport.protocol1.team_agents import READER_STOPPED, TeamAgent, TeamAgents
from storage.objective_repository import ObjectiveRepository
from storage.team_custody_repository import (
    EDGE_TERMINAL_VIEW_TTL_SECONDS,
    STATE_HANDED_BACK,
    TeamCustodyRepository,
    TeamTaskCustodyRecord,
    is_untransferred_legacy_migration,
)
from team_services.service import OperationFamily
from team_services.wire_helpers import AGENT_TYPE_RE as _AGENT_TYPE_RE

_LOGGER = logging.getLogger(__name__)
TEAM_VIEW_RECORD = "team_view"
TOPOLOGIES_KEY_ID = "current"
DEFAULT_TOPOLOGY = "hub_and_spoke"
DEFAULT_ALLOWED_TOPOLOGIES: tuple[str, ...] = (DEFAULT_TOPOLOGY,)
VALID_TOPOLOGIES = frozenset({"hub_and_spoke", "same_type_peers", "all_peers", "nested"})
VALID_ROSTER_ROLES = frozenset({"lead", "worker"})
VALID_ROSTER_AVAILABILITIES = frozenset({"available", "busy", "paused", "exiting", "offline"})
UNREACHABLE_ROSTER_AVAILABILITIES = frozenset({"offline", "exiting"})
VALID_REQUEST_STATES = frozenset({"open", "held", "paused", "closing"})
OPEN_OBJECTIVE_TEAM_VIEW_STATES = frozenset({"proposed", "active", "paused", "blocked"})
DEFAULT_OBJECTIVE_SYNC_INTERVAL_SECONDS = 2.0
DEFAULT_MAX_OBJECTIVE_WRITES_PER_PASS = 100

_AGENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
_PERSON_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$")
_STATE_KEY_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _validate_team_id(team_id: str) -> None:
    if not team_id or "." in team_id or not _STATE_KEY_TOKEN_RE.fullmatch(team_id):
        raise ValueError(f"Invalid team_id for team_view key: {team_id!r}")


def _parse_iso_timestamp(raw: Optional[str], fallback: datetime) -> datetime:
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
            return _utc(parsed)
        except ValueError:
            pass
    return _utc(fallback)


def team_view_roster_key(team_id: str, agent_id: str) -> str:
    """KV-safe three-part key for a roster entry in ``UA1_TEAM_VIEW_<team>``."""

    _validate_team_id(team_id)
    if not agent_id or not _AGENT_ID_RE.fullmatch(agent_id):
        raise ValueError(f"Invalid agent_id for team_view roster key: {agent_id!r}")
    return f"{team_id}.roster.{agent_id}"


def team_view_task_key(team_id: str, task_id: str) -> str:
    """Deterministic, collision-free, KV-safe key for one task entry in ``UA1_TEAM_VIEW_<team>``."""

    _validate_team_id(team_id)
    if not task_id:
        raise ValueError("task_id must be non-empty for team_view key")
    digest = b64url(hashlib.sha256(task_id.encode("utf-8")).digest())
    return f"{team_id}.task.{digest}"


def team_view_request_key(team_id: str, request_id: str) -> str:
    """Deterministic, collision-free, KV-safe key for one request entry in ``UA1_TEAM_VIEW_<team>``."""

    _validate_team_id(team_id)
    if not request_id:
        raise ValueError("request_id must be non-empty for team_view key")
    digest = b64url(hashlib.sha256(request_id.encode("utf-8")).digest())
    return f"{team_id}.request.{digest}"


def team_view_objective_key(team_id: str, objective_id: str) -> str:
    """Deterministic, collision-free, KV-safe key for one objective entry in ``UA1_TEAM_VIEW_<team>``."""

    _validate_team_id(team_id)
    if not objective_id:
        raise ValueError("objective_id must be non-empty for team_view key")
    digest = b64url(hashlib.sha256(objective_id.encode("utf-8")).digest())
    return f"{team_id}.objective.{digest}"


def team_view_topologies_key(team_id: str) -> str:
    """KV-safe key for the team's topologies policy entry in ``UA1_TEAM_VIEW_<team>``."""

    _validate_team_id(team_id)
    return f"{team_id}.topologies.{TOPOLOGIES_KEY_ID}"


def roster_availability_for_agent_state(
    state: str,
    *,
    accepting_work: bool = True,
    other_contract: Optional[str] = None,
) -> str:
    """Map an ``UA1_AGENTS`` state string to a ``team_view`` roster ``availability`` value."""

    normalized = str(state or "").strip().lower()
    if normalized == "busy":
        return "busy"
    if normalized == "paused":
        return "paused"
    if normalized in ("exiting", "stopped"):
        return "exiting"
    if normalized == "idle":
        if accepting_work and other_contract is None:
            return "available"
        return "paused"
    return "offline"


def team_view_roster_body(
    *,
    agent: str,
    agent_type: str,
    role: str,
    availability: str,
    updated_at: datetime,
    display_name: Optional[str] = None,
) -> dict[str, Any]:
    """Build a ``team_view.schema.json`` ``entry='roster'`` body."""

    if not _AGENT_ID_RE.fullmatch(agent):
        raise ValueError(f"Invalid roster agent id: {agent!r}")
    if not _AGENT_TYPE_RE.fullmatch(agent_type):
        raise ValueError(f"Invalid roster agent_type: {agent_type!r}")
    if role not in VALID_ROSTER_ROLES:
        raise ValueError(f"Invalid roster role: {role!r}")
    if availability not in VALID_ROSTER_AVAILABILITIES:
        raise ValueError(f"Invalid roster availability: {availability!r}")
    body: dict[str, Any] = {
        "entry": "roster",
        "agent": agent,
        "agent_type": agent_type,
        "role": role,
        "availability": availability,
        "updated_at": format_timestamp(_utc(updated_at)),
    }
    cleaned_name = str(display_name or "").strip()[:80]
    if cleaned_name:
        body["display_name"] = cleaned_name
    return body


_MIRRORED_OCCURRENCE_STATES = frozenset({"admitted", "finished"})


def _scheduled_occurrence_progress_state(raw_state: Optional[str], *, finished: bool) -> str:
    """Map ``ScheduleOccurrenceV1.state`` onto a valid ``team_view.schema.json`` ``progress_state``."""

    normalized = str(raw_state or "").strip().lower()
    if normalized == "finished":
        return "completed"
    if normalized in {"expired", "superseded"}:
        return "cancelled"
    if normalized == "admitted":
        return "in_progress"
    return "completed" if finished else "in_progress"


def team_view_scheduled_occurrence_body(
    *,
    task_id: str,
    holder_agent_id: str,
    state: str,
    since: datetime,
) -> dict[str, Any]:
    """Build a ``team_view.schema.json`` ``entry='task'`` body for a locally-claimed scheduled run."""

    if not _RECORD_ID_RE.fullmatch(task_id):
        raise ValueError(f"Invalid scheduled occurrence task_id for team_view: {task_id!r}")
    if not _AGENT_ID_RE.fullmatch(holder_agent_id):
        raise ValueError(f"Invalid scheduled occurrence holder for team_view: {holder_agent_id!r}")
    return {
        "entry": "task",
        "task_id": task_id,
        "request_id": task_id,
        "number": 1,
        "requester": "scheduler",
        "holder": holder_agent_id,
        "state": state,
        "since": format_timestamp(_utc(since)),
    }


def team_view_task_body(record: TeamTaskCustodyRecord) -> dict[str, Any]:
    """Build a ``team_view.schema.json`` ``entry='task'`` body from a custody row."""

    since = record.claimed_at if record.claimed_at is not None else record.created_at
    body: dict[str, Any] = {
        "entry": "task",
        "task_id": record.task_id,
        "request_id": record.request_id,
        "number": int(record.task_number),
        "requester": record.requester_id,
        "state": record.progress_state,
        "since": format_timestamp(since),
    }
    if record.holder_agent_id:
        body["holder"] = record.holder_agent_id
    if record.custody_token >= 1:
        body["custody_token"] = int(record.custody_token)
    window = record.custody_window
    if window is not None and not record.is_terminal:
        body["custody_window"] = window
    if record.objective_id:
        body["objective_id"] = record.objective_id
    return body


def team_view_request_body(
    *,
    request_id: str,
    lead: str,
    person: str,
    state: str,
    opened_at: datetime,
    topology: str = DEFAULT_TOPOLOGY,
    intent_version: int = 0,
) -> dict[str, Any]:
    """Build a ``team_view.schema.json`` ``entry='request'`` body.

    Emits ``topology="hub_and_spoke"`` and ``intent_version=0`` without adding columns to
    ``team_services_task_custody``; a later unified request-record step will supply
    per-request topology and intent_version values.
    """

    if not _RECORD_ID_RE.fullmatch(request_id):
        raise ValueError(f"Invalid request_id for team_view request body: {request_id!r}")
    if not _AGENT_ID_RE.fullmatch(lead):
        raise ValueError(f"Invalid lead agent_id for team_view request body: {lead!r}")
    if not _PERSON_REF_RE.fullmatch(person):
        raise ValueError(f"Invalid person_ref for team_view request body: {person!r}")
    if state not in VALID_REQUEST_STATES:
        raise ValueError(f"Invalid request state for team_view request body: {state!r}")
    if topology not in VALID_TOPOLOGIES:
        raise ValueError(f"Invalid request topology for team_view request body: {topology!r}")
    if intent_version < 0:
        raise ValueError(f"Invalid intent_version for team_view request body: {intent_version!r}")
    return {
        "entry": "request",
        "request_id": request_id,
        "topology": topology,
        "intent_version": int(intent_version),
        "lead": lead,
        "person": person,
        "state": state,
        "opened_at": format_timestamp(_utc(opened_at)),
    }


def team_view_objective_body(
    objective: ObjectiveRecord,
    *,
    owner_person_ref: str,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """Build a ``team_view.schema.json`` ``entry='objective'`` body for an open Objective."""

    if not _RECORD_ID_RE.fullmatch(objective.objective_id):
        raise ValueError(f"Invalid objective_id for team_view objective body: {objective.objective_id!r}")
    if not _PERSON_REF_RE.fullmatch(owner_person_ref):
        raise ValueError(f"Invalid owner person_ref for team_view objective body: {owner_person_ref!r}")
    state = objective.status.value
    if state not in OPEN_OBJECTIVE_TEAM_VIEW_STATES:
        raise ValueError(f"Objective {objective.objective_id!r} is in non-open state {state!r}")
    cleaned_title = str(objective.title or "").strip()[:200] or objective.objective_id[:200]
    fallback = _utc(now or datetime.now(timezone.utc))
    updated = _parse_iso_timestamp(objective.updated_at or objective.created_at, fallback)
    return {
        "entry": "objective",
        "objective_id": objective.objective_id,
        "title": cleaned_title,
        "state": state,
        "owner": owner_person_ref,
        "updated_at": format_timestamp(updated),
    }


def team_view_topologies_body(
    *,
    allowed: Sequence[str] = DEFAULT_ALLOWED_TOPOLOGIES,
    default: str = DEFAULT_TOPOLOGY,
) -> dict[str, Any]:
    """Build a ``team_view.schema.json`` ``entry='topologies'`` body."""

    deduped = list(dict.fromkeys(str(item) for item in allowed if str(item)))
    if not deduped or len(deduped) > 4:
        raise ValueError(f"allowed topologies must contain 1..4 valid entries: {allowed!r}")
    for item in deduped:
        if item not in VALID_TOPOLOGIES:
            raise ValueError(f"Unknown topology {item!r}")
    if default not in deduped:
        raise ValueError(f"Default topology {default!r} must be included in allowed {deduped!r}")
    return {
        "entry": "topologies",
        "allowed": deduped,
        "default": default,
    }


def _stored_sequence(raw: Optional[tuple[int, bytes]]) -> int:
    if raw is None:
        return 0
    try:
        document = json.loads(raw[1].decode("utf-8"))
        return int(document.get("sequence", 0))
    except Exception:
        return 0


def _stored_body(raw: Optional[tuple[int, bytes]]) -> Optional[Mapping[str, Any]]:
    if raw is None:
        return None
    try:
        document = json.loads(raw[1].decode("utf-8"))
        body = document.get("body")
        return body if isinstance(body, Mapping) else None
    except Exception:
        return None


def _derive_request_state(
    rows: Sequence[TeamTaskCustodyRecord],
    *,
    has_active_steering_hold: bool = False,
) -> str:
    root_rows = [row for row in rows if row.task_id == row.root_task_id or row.parent_task_id is None]
    primary = root_rows or list(rows)
    if any(row.stop_requested for row in primary) or all(row.stop_requested for row in rows):
        return "closing"
    # C03: Explicit request-level pause (requests.pause) takes precedence over progress_state.
    if (
        any(row.request_paused for row in primary)
        or all(row.progress_state == "paused" for row in primary)
        or all(row.progress_state == "paused" for row in rows)
    ):
        return "paused"
    if has_active_steering_hold:
        return "held"
    if any(row.progress_state == "waiting" or row.state == STATE_HANDED_BACK for row in primary):
        return "held"
    return "open"


def _derive_request_lead(
    rows: Sequence[TeamTaskCustodyRecord],
    *,
    live_lead_agent_id: Optional[str] = None,
) -> Optional[str]:
    root_rows = [row for row in rows if row.task_id == row.root_task_id or row.parent_task_id is None]
    for row in root_rows:
        for candidate in (
            row.holder_agent_id,
            row.prior_holder_agent_id,
            row.target_id if row.target_kind == "agent" else None,
        ):
            if candidate and _AGENT_ID_RE.fullmatch(candidate):
                return candidate
    for row in rows:
        if row.requester_target == "agent" and row.requester_id and _AGENT_ID_RE.fullmatch(row.requester_id):
            return row.requester_id
    if live_lead_agent_id and _AGENT_ID_RE.fullmatch(live_lead_agent_id):
        return live_lead_agent_id
    return None


def _derive_request_person_ref(rows: Sequence[TeamTaskCustodyRecord]) -> Optional[str]:
    root_rows = [row for row in rows if row.task_id == row.root_task_id or row.parent_task_id is None]
    for row in (*root_rows, *rows):
        if row.person_ref and _PERSON_REF_RE.fullmatch(row.person_ref):
            return row.person_ref
    return None


class TeamViewTaskWriter:
    """Writes, deletes, and reconciles signed ``<team>.task.*`` entries in ``UA1_TEAM_VIEW_<team>``."""

    DEFAULT_MAX_DELETED_ROSTER_SEQUENCES = 2048

    def __init__(
        self,
        *,
        team_id: str,
        records_fn: Callable[[], Optional[StateRecords]],
        repository: TeamCustodyRepository,
        schedule_store: Optional[Any] = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        logger: logging.Logger = _LOGGER,
        max_deleted_roster_sequences: int = DEFAULT_MAX_DELETED_ROSTER_SEQUENCES,
    ) -> None:
        self._team_id = team_id
        self._records_fn = records_fn
        self._repository = repository
        self._schedule_store = schedule_store
        self._clock = clock
        self._logger = logger
        self._last_sequences: dict[str, int] = {}
        self._scheduled_occurrence_snapshots: dict[str, tuple[str, str]] = {}
        # Grace deadlines for entries mirrored directly by run_context.sign before
        # schedule_occurrences admission commits (or for schedules without occurrence rows).
        self._signed_scheduled_run_deadlines: dict[str, datetime] = {}
        # F5: Bounded LRU cache of sequences for recently deleted roster keys so
        # restarting stable-ID agents keep monotonic sequences within 1 ms without
        # unbounded growth from ephemeral workers.
        self._max_deleted_roster_sequences = max(1, int(max_deleted_roster_sequences))
        self._deleted_roster_sequences: OrderedDict[str, int] = OrderedDict()
        # C15: per-key refcounted lock serializing concurrent writes / deletes on the same key.
        self._key_locks: dict[str, list[Any]] = {}
        self._startup_reconciled: bool = False

    @property
    def team_id(self) -> str:
        return self._team_id

    @property
    def startup_reconciled(self) -> bool:
        """Whether initial startup reconciliation of ``UA1_TEAM_VIEW_<team>`` has succeeded (F11)."""

        return self._startup_reconciled

    @contextlib.asynccontextmanager
    async def _lock_key(self, key: str) -> AsyncIterator[None]:
        entry = self._key_locks.get(key)
        if entry is None:
            lock = asyncio.Lock()
            entry = [lock, 0]
            self._key_locks[key] = entry
        else:
            lock = entry[0]
        entry[1] += 1
        try:
            async with lock:
                yield
        finally:
            entry[1] -= 1
            if entry[1] <= 0 and self._key_locks.get(key) is entry:
                self._key_locks.pop(key, None)

    @contextlib.asynccontextmanager
    async def _lock_task(self, task_id: str) -> AsyncIterator[None]:
        async with self._lock_key(team_view_task_key(self._team_id, task_id)):
            yield

    async def _put_signed_entry(
        self,
        records: StateRecords,
        key: str,
        body: dict[str, Any],
        *,
        moment: datetime,
        min_previous_sequence: int = 0,
    ) -> int:
        prev_seq = self._last_sequences.get(key)
        if prev_seq is None:
            prev_seq = self._deleted_roster_sequences.pop(key, None)
        if prev_seq is None:
            prev_seq = _stored_sequence(await records.raw(TEAM_VIEW_RECORD, key))
        sequence = rising_sequence(max(prev_seq, min_previous_sequence), moment)
        document = records.signed(TEAM_VIEW_RECORD, key, body, sequence=sequence, issued_at=moment)
        await records.put(TEAM_VIEW_RECORD, key, document)
        self._last_sequences[key] = sequence
        return sequence

    def _retire_sequence_for_deleted_key(self, key: str) -> None:
        prev_seq = self._last_sequences.pop(key, None)
        if prev_seq is None or not key.startswith(f"{self._team_id}.roster."):
            return
        self._deleted_roster_sequences[key] = prev_seq
        self._deleted_roster_sequences.move_to_end(key)
        while len(self._deleted_roster_sequences) > self._max_deleted_roster_sequences:
            self._deleted_roster_sequences.popitem(last=False)

    async def _delete_key(self, records: StateRecords, key: str) -> bool:
        """Delete ``key`` from ``UA1_TEAM_VIEW_<team>`` with CAS retry; returns True when absent."""

        for _ in range(3):
            revision = await records.revision(TEAM_VIEW_RECORD, key)
            if revision == 0:
                self._retire_sequence_for_deleted_key(key)
                return True
            if await records.delete(TEAM_VIEW_RECORD, key, last_revision=revision):
                self._retire_sequence_for_deleted_key(key)
                return True
        return False

    async def delete_task(self, task_id: str) -> bool:
        """Delete the KV entry for ``task_id`` directly when records are available."""

        records = self._records_fn()
        if records is None:
            return False
        key = team_view_task_key(self._team_id, task_id)
        async with self._lock_key(key):
            return await self._delete_key(records, key)

    async def sync_record(
        self,
        record: TeamTaskCustodyRecord,
        *,
        now: Optional[datetime] = None,
        force: bool = False,
    ) -> bool:
        """Mirror the latest committed SQL row for ``record.task_id`` into ``UA1_TEAM_VIEW_<team>`` (C15)."""

        records = self._records_fn()
        if records is None:
            return False
        key = team_view_task_key(self._team_id, record.task_id)
        async with self._lock_key(key):
            latest = await asyncio.to_thread(self._repository.get, self._team_id, record.task_id)
            if latest is None:
                return await self._delete_key(records, key)

            moment = _utc(now or self._clock())
            if latest.updated_at > moment:
                moment = _utc(latest.updated_at)

            if latest.should_delete_team_view(moment):
                deleted = await self._delete_key(records, key)
                if deleted:
                    await asyncio.to_thread(
                        self._repository.clear_terminal_team_view_deadline,
                        self._team_id,
                        latest.task_id,
                        expected_sequence=latest.team_view_sequence,
                    )
                return deleted

            if (
                not force
                and not latest.team_view_dirty
                and latest.team_view_sequence > record.team_view_sequence
            ):
                return True

            body = team_view_task_body(latest)
            await self._put_signed_entry(
                records,
                key,
                body,
                moment=moment,
                min_previous_sequence=latest.team_view_sequence - 1,
            )
            await asyncio.to_thread(
                self._repository.mark_team_view_synced,
                self._team_id,
                latest.task_id,
                expected_sequence=latest.team_view_sequence,
            )
            return True

    async def sync_scheduled_occurrence(
        self,
        *,
        task_id: str,
        holder_agent_id: str,
        state: str = "in_progress",
        since: Optional[datetime] = None,
        now: Optional[datetime] = None,
        force: bool = False,
        from_run_sign: bool = False,
    ) -> bool:
        """Mirror a locally-claimed scheduled run into ``UA1_TEAM_VIEW_<team>`` when not in custody.

        Gateway Layer 3 checks ``UA1_TEAM_VIEW_<team>`` to distinguish direct worker scheduled
        runs from delegated subtasks (F1, C02, C04). Locally-claimed scheduled occurrences do
        not enter ``team_services_task_custody`` unless handed back, so mirroring them here keeps
        gateway verification authoritative without creating synthetic custody rows.
        """

        records = self._records_fn()
        if records is None or not task_id or not holder_agent_id:
            return False
        if not _RECORD_ID_RE.fullmatch(task_id) or not _AGENT_ID_RE.fullmatch(holder_agent_id):
            return False
        key = team_view_task_key(self._team_id, task_id)
        async with self._lock_key(key):
            # Custody rows remain the single source of truth whenever a task enters custody
            # (e.g. after a scheduled run hands back and is re-dispatched through work.team).
            if await asyncio.to_thread(self._repository.get, self._team_id, task_id) is not None:
                self._scheduled_occurrence_snapshots.pop(task_id, None)
                self._signed_scheduled_run_deadlines.pop(task_id, None)
                return False
            moment = _utc(now or self._clock())
            if from_run_sign:
                self._signed_scheduled_run_deadlines[task_id] = moment + timedelta(
                    seconds=EDGE_TERMINAL_VIEW_TTL_SECONDS
                )
            snapshot = (holder_agent_id, state)
            if not force and self._scheduled_occurrence_snapshots.get(task_id) == snapshot:
                return True
            started = _utc(since or moment)
            body = team_view_scheduled_occurrence_body(
                task_id=task_id,
                holder_agent_id=holder_agent_id,
                state=state,
                since=started,
            )
            await self._put_signed_entry(records, key, body, moment=moment)
            self._scheduled_occurrence_snapshots[task_id] = snapshot
            return True

    def _list_recent_scheduled_occurrences(self, *, now: datetime) -> tuple[Any, ...]:
        worker_records = getattr(self._schedule_store, "worker_records", None)
        if worker_records is None or not callable(getattr(worker_records, "recent_occurrences", None)):
            return ()
        cutoff = _utc(now) - timedelta(seconds=EDGE_TERMINAL_VIEW_TTL_SECONDS)
        recent = tuple(worker_records.recent_occurrences(self._team_id, finished_after=cutoff))
        return tuple(
            occ
            for occ in recent
            if str(getattr(occ, "state", "") or "").strip().lower() in _MIRRORED_OCCURRENCE_STATES
            and not self._is_scheduled_occurrence_owner_departed(occ)
        )

    def _is_scheduled_occurrence_owner_departed(self, occurrence: Any) -> bool:
        return False

    async def _sync_scheduled_occurrences(
        self,
        *,
        now: datetime,
        force: bool = False,
        occurrences: Optional[tuple[Any, ...]] = None,
    ) -> tuple[int, int, bool]:
        records = self._records_fn()
        if records is None or (self._schedule_store is None and not self._signed_scheduled_run_deadlines):
            return 0, 0, True
        recent = (
            occurrences
            if occurrences is not None
            else (
                await asyncio.to_thread(self._list_recent_scheduled_occurrences, now=now)
                if self._schedule_store is not None
                else ()
            )
        )
        active_ids: set[str] = set()
        synced = 0
        deleted = 0
        all_ok = True
        for occ in recent:
            task_id = str(getattr(occ, "task_id", "") or "").strip()
            holder_id = str(getattr(occ, "agent_id", "") or "").strip()
            if not task_id or not holder_id:
                continue
            active_ids.add(task_id)
            # Once the durable occurrence row exists, it governs retention instead of the
            # pre-admission run_context.sign grace deadline.
            self._signed_scheduled_run_deadlines.pop(task_id, None)
            occ_state = _scheduled_occurrence_progress_state(
                getattr(occ, "state", None),
                finished=getattr(occ, "finished_at_utc", None) is not None,
            )
            since = getattr(occ, "admitted_at_utc", None) or getattr(occ, "created_at_utc", None) or now
            try:
                was_same = not force and self._scheduled_occurrence_snapshots.get(task_id) == (
                    holder_id,
                    occ_state,
                )
                if await self.sync_scheduled_occurrence(
                    task_id=task_id,
                    holder_agent_id=holder_id,
                    state=occ_state,
                    since=since,
                    now=now,
                    force=force,
                ):
                    if not was_same:
                        synced += 1
            except Exception:
                all_ok = False
                self._logger.exception(
                    "Could not sync scheduled occurrence team_view task entry; next upkeep retries. "
                    "event=team_view_scheduled_occurrence_sync_failed team=%s task_id=%s",
                    self._team_id,
                    task_id,
                )

        moment = _utc(now)
        for stale_task_id in list(self._scheduled_occurrence_snapshots.keys()):
            if stale_task_id in active_ids:
                continue
            grace_deadline = self._signed_scheduled_run_deadlines.get(stale_task_id)
            if grace_deadline is not None and grace_deadline > moment:
                continue
            try:
                if await asyncio.to_thread(self._repository.get, self._team_id, stale_task_id) is not None:
                    self._scheduled_occurrence_snapshots.pop(stale_task_id, None)
                    self._signed_scheduled_run_deadlines.pop(stale_task_id, None)
                    continue
                if await self.delete_task(stale_task_id):
                    self._scheduled_occurrence_snapshots.pop(stale_task_id, None)
                    self._signed_scheduled_run_deadlines.pop(stale_task_id, None)
                    deleted += 1
                else:
                    all_ok = False
            except Exception:
                all_ok = False
                self._logger.exception(
                    "Could not delete expired scheduled occurrence team_view task entry; next upkeep retries. "
                    "event=team_view_scheduled_occurrence_delete_failed team=%s task_id=%s",
                    self._team_id,
                    stale_task_id,
                )
        return synced, deleted, all_ok

    async def _reconcile_tasks_startup(self, *, now: datetime) -> tuple[int, int, bool]:
        records = self._records_fn()
        if records is None:
            return 0, 0, False
        active_rows = await asyncio.to_thread(
            self._repository.list_active_team_view_rows,
            self._team_id,
            now=now,
        )
        recent_occurrences = (
            await asyncio.to_thread(self._list_recent_scheduled_occurrences, now=now)
            if self._schedule_store is not None
            else ()
        )
        expected_by_key: dict[str, Any] = {
            team_view_task_key(self._team_id, row.task_id): row for row in active_rows
        }
        for occ in recent_occurrences:
            occ_task_id = str(getattr(occ, "task_id", "") or "").strip()
            occ_holder = str(getattr(occ, "agent_id", "") or "").strip()
            if (
                occ_task_id
                and occ_holder
                and _RECORD_ID_RE.fullmatch(occ_task_id)
                and _AGENT_ID_RE.fullmatch(occ_holder)
            ):
                expected_by_key.setdefault(team_view_task_key(self._team_id, occ_task_id), occ)
        prefix = f"{self._team_id}.task."
        existing_keys = await records.keys(TEAM_VIEW_RECORD, prefix, team=self._team_id)

        deleted = 0
        all_ok = True
        for key in existing_keys:
            if key not in expected_by_key:
                async with self._lock_key(key):
                    if await self._delete_key(records, key):
                        deleted += 1
                    else:
                        all_ok = False

        published = 0
        for row in active_rows:
            if await TeamViewTaskWriter.sync_record(self, row, now=now, force=True):
                published += 1
            else:
                all_ok = False

        occ_pub, occ_del, occ_ok = await self._sync_scheduled_occurrences(
            now=now,
            force=True,
            occurrences=recent_occurrences,
        )
        published += occ_pub
        deleted += occ_del
        all_ok = all_ok and occ_ok

        # Clear any remaining dirty rows whose target state is deletion.
        dirty_rows = await asyncio.to_thread(self._repository.list_dirty_team_view_rows, self._team_id)
        for row in dirty_rows:
            if row.should_delete_team_view(now):
                if await TeamViewTaskWriter.sync_record(self, row, now=now):
                    deleted += 1
                else:
                    all_ok = False

        return published, deleted, all_ok

    async def reconcile_startup(self, *, now: Optional[datetime] = None) -> tuple[int, int]:
        """Reconcile ``UA1_TEAM_VIEW_<team>`` task keys against ``team_services_task_custody`` at startup."""

        moment = _utc(now or self._clock())
        published, deleted, all_ok = await self._reconcile_tasks_startup(now=moment)
        if all_ok:
            self._startup_reconciled = True
        self._logger.info(
            "Reconciled team view task entries at startup. "
            "event=team_view_tasks_reconciled team=%s published=%d deleted=%d complete=%s",
            self._team_id,
            published,
            deleted,
            all_ok,
        )
        return published, deleted

    async def flush_dirty_and_expired(self, *, now: Optional[datetime] = None) -> tuple[int, int]:
        """Retry any dirty team-view writes and delete expired edge-terminal entries (C08)."""

        records = self._records_fn()
        if records is None:
            return 0, 0
        moment = _utc(now or self._clock())
        synced = 0
        deleted = 0

        dirty_rows = await asyncio.to_thread(self._repository.list_dirty_team_view_rows, self._team_id)
        for row in dirty_rows:
            try:
                was_delete = row.should_delete_team_view(moment)
                if await self.sync_record(row, now=moment):
                    if was_delete:
                        deleted += 1
                    else:
                        synced += 1
            except Exception:
                self._logger.exception(
                    "Could not flush dirty team_view task entry; next upkeep retries. "
                    "event=team_view_task_sync_failed team=%s task_id=%s",
                    self._team_id,
                    row.task_id,
                )

        due_rows = await asyncio.to_thread(
            self._repository.list_due_terminal_team_view_deletes,
            self._team_id,
            now=moment,
        )
        for row in due_rows:
            try:
                if await self.sync_record(row, now=moment):
                    deleted += 1
            except Exception:
                self._logger.exception(
                    "Could not delete expired terminal team_view task entry; next upkeep retries. "
                    "event=team_view_task_delete_failed team=%s task_id=%s",
                    self._team_id,
                    row.task_id,
                )
        occ_synced, occ_deleted, _occ_ok = await self._sync_scheduled_occurrences(now=moment)
        synced += occ_synced
        deleted += occ_deleted
        return synced, deleted


class TeamViewWriter(TeamViewTaskWriter):
    """Full 5-entry ``UA1_TEAM_VIEW_<team>`` writer (roster, task, request, objective, topologies)."""

    def __init__(
        self,
        *,
        team_id: str,
        records_fn: Callable[[], Optional[StateRecords]],
        repository: TeamCustodyRepository,
        host: Any = None,
        team_agents: Optional[TeamAgents] = None,
        objective_repository: Optional[ObjectiveRepository] = None,
        schedule_store: Optional[Any] = None,
        people: Optional[PeopleDirectory] = None,
        allowed_topologies: Sequence[str] = DEFAULT_ALLOWED_TOPOLOGIES,
        default_topology: str = DEFAULT_TOPOLOGY,
        objective_sync_interval_seconds: float = DEFAULT_OBJECTIVE_SYNC_INTERVAL_SECONDS,
        max_objective_writes_per_pass: int = DEFAULT_MAX_OBJECTIVE_WRITES_PER_PASS,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        logger: logging.Logger = _LOGGER,
    ) -> None:
        super().__init__(
            team_id=team_id,
            records_fn=records_fn,
            repository=repository,
            schedule_store=schedule_store,
            clock=clock,
            logger=logger,
        )
        self._host = host
        self._team_agents = team_agents
        self._objective_repository = objective_repository
        self._people = people
        self._allowed_topologies = tuple(allowed_topologies)
        self._default_topology = default_topology
        self._objective_sync_interval_seconds = max(0.05, float(objective_sync_interval_seconds))
        self._max_objective_writes_per_pass = max(0, int(max_objective_writes_per_pass))
        # C06: fingerprint roster writes on (display_name, agent_type, role, availability) only.
        self._roster_snapshots: dict[str, tuple[Optional[str], str, str, str]] = {}
        self._request_bodies: dict[str, dict[str, Any]] = {}
        self._objective_snapshots: dict[str, tuple[str, str, str, str]] = {}
        # C32: Global monotonic mutation counter + active-scan stamp maps (empty at steady state)
        # so periodic bulk reconcilers never overwrite or delete concurrent live sync_* mutations
        # without doing per-key DB re-reads or retaining unbounded per-key history.
        self._mutation_seq: int = 0
        self._active_request_scan_seqs: list[int] = []
        self._request_mutated_at: dict[str, int] = {}
        self._active_objective_scan_seqs: list[int] = []
        self._objective_mutated_at: dict[str, int] = {}
        self._topologies_published: Optional[dict[str, Any]] = None
        self._departed_person_refs: set[str] = set()
        self._departed_person_ids: set[str] = set()
        # C18: Independent per-entry-type startup readiness flags so a fault in one entry type
        # never degrades the Step 7a task mirror or triggers repeated forced task writes.
        self._requests_reconciled: bool = False
        self._objectives_reconciled: bool = False
        self._topologies_reconciled: bool = False
        self._roster_reconciled: bool = False
        # C19/F11: Per-pass objective scan cache so unchanged passes skip the bulk people query.
        self._has_objective_scan: bool = False
        self._last_objective_scan_rows: dict[str, tuple[str, str, Optional[str], Optional[str]]] = {}
        self._last_objective_expected: dict[str, tuple[dict[str, Any], tuple[str, str, str, str]]] = {}

    def _record_request_mutation(self, key: str) -> None:
        self._mutation_seq += 1
        if self._active_request_scan_seqs:
            self._request_mutated_at[key] = self._mutation_seq

    def _record_objective_mutation(self, key: str) -> None:
        self._mutation_seq += 1
        if self._active_objective_scan_seqs:
            self._objective_mutated_at[key] = self._mutation_seq

    @contextlib.contextmanager
    def _track_request_scan(self) -> Any:
        scan_seq = self._mutation_seq
        self._active_request_scan_seqs.append(scan_seq)
        try:
            yield scan_seq
        finally:
            self._active_request_scan_seqs.remove(scan_seq)
            if not self._active_request_scan_seqs:
                self._request_mutated_at.clear()
            else:
                floor = min(self._active_request_scan_seqs)
                for old_key in [k for k, seq in self._request_mutated_at.items() if seq <= floor]:
                    self._request_mutated_at.pop(old_key, None)

    @contextlib.contextmanager
    def _track_objective_scan(self) -> Any:
        scan_seq = self._mutation_seq
        self._active_objective_scan_seqs.append(scan_seq)
        try:
            yield scan_seq
        finally:
            self._active_objective_scan_seqs.remove(scan_seq)
            if not self._active_objective_scan_seqs:
                self._objective_mutated_at.clear()
            else:
                floor = min(self._active_objective_scan_seqs)
                for old_key in [k for k, seq in self._objective_mutated_at.items() if seq <= floor]:
                    self._objective_mutated_at.pop(old_key, None)

    def family(self) -> OperationFamily:
        """Expose full team-view startup preparation, background sync, and periodic upkeep."""

        return OperationFamily(
            handlers={},
            prepare=self.prepare_once,
            run=self.run,
            upkeep=self.maintain,
        )

    async def prepare_once(self) -> None:
        await self.reconcile_all(now=self._clock(), force=False)

    def _live_lead_agent_id(self) -> Optional[str]:
        if self._team_agents is None:
            return None
        lead = self._team_agents.lead()
        return lead.agent if lead is not None else None

    def _person_ref_is_active(self, person_ref: str, person: Any) -> bool:
        """Single decision rule for whether ``person_ref`` is active across live sync and bulk sweeps (C35)."""

        if not person_ref or not _PERSON_REF_RE.fullmatch(person_ref):
            return False
        if person is not None:
            if person.active:
                self._departed_person_refs.discard(person_ref)
                return True
            return False
        return person_ref not in self._departed_person_refs

    async def _is_person_active_ref(self, person_ref: str) -> bool:
        if not person_ref or not _PERSON_REF_RE.fullmatch(person_ref):
            return False
        person = (
            await asyncio.to_thread(self._people.person_by_ref, person_ref)
            if self._people is not None
            else None
        )
        return self._person_ref_is_active(person_ref, person)

    async def _resolve_active_objective_owner_ref(self, objective: ObjectiveRecord) -> Optional[str]:
        """Map ``owner_canonical_user_id`` to an active person's opaque ``person_ref`` (C03)."""

        owner_id = str(objective.owner_canonical_user_id or "").strip()
        if not owner_id:
            self._logger.debug(
                "Omitting Objective without owner from UA1_TEAM_VIEW. "
                "event=team_view_objective_omitted team=%s objective_id=%s reason=no_owner",
                self._team_id,
                objective.objective_id,
            )
            return None
        if self._people is None:
            self._logger.debug(
                "Omitting Objective from UA1_TEAM_VIEW because PeopleDirectory is unavailable. "
                "event=team_view_objective_omitted team=%s objective_id=%s reason=no_people_directory",
                self._team_id,
                objective.objective_id,
            )
            return None
        person = await asyncio.to_thread(self._people.person, owner_id)
        if not person.active:
            self._logger.debug(
                "Omitting Objective owned by inactive/departed person from UA1_TEAM_VIEW. "
                "event=team_view_objective_omitted team=%s objective_id=%s reason=owner_inactive",
                self._team_id,
                objective.objective_id,
            )
            return None
        ref = str(person.person_ref or "").strip()
        if not ref or not _PERSON_REF_RE.fullmatch(ref):
            self._logger.debug(
                "Omitting Objective whose owner has no opaque person_ref from UA1_TEAM_VIEW. "
                "event=team_view_objective_omitted team=%s objective_id=%s reason=missing_person_ref",
                self._team_id,
                objective.objective_id,
            )
            return None
        self._departed_person_refs.discard(ref)
        return ref

    # -- Entry 1: roster --------------------------------------------------------------

    async def _write_roster_live_locked(
        self,
        records: StateRecords,
        key: str,
        agent: TeamAgent,
        *,
        moment: datetime,
        force: bool = False,
    ) -> bool:
        """Write one live ``<team>.roster.<agent_id>`` entry while caller holds ``_lock_key(key)`` (C06, C33)."""

        if not _AGENT_ID_RE.fullmatch(agent.agent) or not _AGENT_TYPE_RE.fullmatch(agent.agent_type):
            self._logger.debug(
                "Skipped roster write for agent with non-contract identifier. "
                "event=team_view_roster_skipped team=%s agent=%s agent_type=%s",
                self._team_id,
                agent.agent,
                agent.agent_type,
            )
            return False
        display_name = str(agent.display_name or "").strip()[:80] or None
        role = "lead" if agent.is_lead else "worker"
        availability = roster_availability_for_agent_state(
            agent.state,
            accepting_work=agent.accepting_work,
            other_contract=agent.other_contract,
        )
        sig = (display_name, agent.agent_type, role, availability)
        if not force and self._roster_snapshots.get(agent.agent) == sig:
            return False
        body = team_view_roster_body(
            agent=agent.agent,
            agent_type=agent.agent_type,
            role=role,
            availability=availability,
            updated_at=moment,
            display_name=display_name,
        )
        await self._put_signed_entry(records, key, body, moment=moment)
        self._roster_snapshots[agent.agent] = sig
        return True

    async def _write_roster_offline_locked(
        self,
        records: StateRecords,
        key: str,
        agent_id: str,
        *,
        fallback_agent: Optional[TeamAgent],
        moment: datetime,
        force: bool = False,
    ) -> bool:
        """Write one offline ``<team>.roster.<agent_id>`` entry while caller holds ``_lock_key(key)`` (C06, C33)."""

        if not _AGENT_ID_RE.fullmatch(agent_id):
            return False
        cached = self._roster_snapshots.get(agent_id)
        if fallback_agent is not None:
            display_name = str(fallback_agent.display_name or "").strip()[:80] or None
            agent_type = fallback_agent.agent_type
            role = "lead" if fallback_agent.is_lead else "worker"
        elif cached is not None:
            display_name, agent_type, role, _prev_availability = cached
        else:
            return False
        if not _AGENT_TYPE_RE.fullmatch(agent_type):
            return False
        sig = (display_name, agent_type, role, "offline")
        if not force and self._roster_snapshots.get(agent_id) == sig:
            return False
        body = team_view_roster_body(
            agent=agent_id,
            agent_type=agent_type,
            role=role,
            availability="offline",
            updated_at=moment,
            display_name=display_name,
        )
        await self._put_signed_entry(records, key, body, moment=moment)
        self._roster_snapshots[agent_id] = sig
        return True

    async def sync_roster_agent(
        self,
        agent: TeamAgent,
        *,
        now: Optional[datetime] = None,
        force: bool = False,
    ) -> bool:
        """Write ``<team>.roster.<agent_id>`` only when meaningful roster fields changed (C06, C33)."""

        records = self._records_fn()
        if records is None:
            return False
        if not _AGENT_ID_RE.fullmatch(agent.agent) or not _AGENT_TYPE_RE.fullmatch(agent.agent_type):
            self._logger.debug(
                "Skipped roster write for agent with non-contract identifier. "
                "event=team_view_roster_skipped team=%s agent=%s agent_type=%s",
                self._team_id,
                agent.agent,
                agent.agent_type,
            )
            return False
        key = team_view_roster_key(self._team_id, agent.agent)
        async with self._lock_key(key):
            return await self._write_roster_live_locked(
                records,
                key,
                agent,
                moment=_utc(now or self._clock()),
                force=force,
            )

    async def mark_roster_offline(
        self,
        agent_id: str,
        *,
        fallback_agent: Optional[TeamAgent] = None,
        now: Optional[datetime] = None,
        force: bool = False,
    ) -> bool:
        """Mark a temporarily missing agent ``offline`` in ``<team>.roster.<agent_id>`` (C33)."""

        records = self._records_fn()
        if records is None or not _AGENT_ID_RE.fullmatch(agent_id):
            return False
        key = team_view_roster_key(self._team_id, agent_id)
        async with self._lock_key(key):
            return await self._write_roster_offline_locked(
                records,
                key,
                agent_id,
                fallback_agent=fallback_agent,
                moment=_utc(now or self._clock()),
                force=force,
            )

    async def delete_roster_agent(self, agent_id: str) -> bool:
        """Delete ``<team>.roster.<agent_id>`` when an agent leaves for good."""

        records = self._records_fn()
        if records is None or not _AGENT_ID_RE.fullmatch(agent_id):
            return False
        key = team_view_roster_key(self._team_id, agent_id)
        async with self._lock_key(key):
            deleted = await self._delete_key(records, key)
            if deleted:
                self._roster_snapshots.pop(agent_id, None)
            return deleted

    async def sync_roster_changes(
        self,
        agent_ids: Iterable[str],
        *,
        now: Optional[datetime] = None,
    ) -> tuple[int, int]:
        """Apply incremental ``TeamAgents`` changes to ``<team>.roster.*``."""

        agents = self._team_agents
        if agents is None:
            return 0, 0
        moment = _utc(now or self._clock())
        written = 0
        deleted = 0
        for agent_id in dict.fromkeys(agent_ids):
            live = agents.agent(agent_id)
            if live is not None:
                if await self.sync_roster_agent(live, now=moment):
                    written += 1
                continue
            if agents.left_for_good(agent_id):
                if await self.delete_roster_agent(agent_id):
                    deleted += 1
                continue
            if agents.departure_reason(agent_id) == READER_STOPPED:
                continue
            if await self.mark_roster_offline(
                agent_id,
                fallback_agent=agents.departed_agent(agent_id),
                now=moment,
            ):
                written += 1
        return written, deleted

    async def reconcile_roster(
        self,
        *,
        now: Optional[datetime] = None,
        force: bool = False,
    ) -> tuple[int, int]:
        """Reconcile ``<team>.roster.*`` against the current ``TeamAgents`` view (F4 race-safe)."""

        records = self._records_fn()
        agents = self._team_agents
        if records is None or agents is None or not agents.ready.is_set():
            return 0, 0
        moment = _utc(now or self._clock())
        live_map = dict(agents.live())
        expected_live_keys = {
            team_view_roster_key(self._team_id, aid): item
            for aid, item in live_map.items()
            if _AGENT_ID_RE.fullmatch(aid) and _AGENT_TYPE_RE.fullmatch(item.agent_type)
        }
        prefix = f"{self._team_id}.roster."
        existing_keys = await records.keys(TEAM_VIEW_RECORD, prefix, team=self._team_id)

        written = 0
        deleted = 0
        for key in existing_keys:
            if key in expected_live_keys:
                continue
            agent_id = key.removeprefix(prefix)
            # Re-check authoritative TeamAgents state inside _lock_key(key) (F4, C33) so a live
            # agent joining/re-appearing concurrently is never deleted or overwritten offline.
            async with self._lock_key(key):
                current_live = agents.live().get(agent_id)
                if current_live is not None:
                    continue
                departed = agents.departed_agent(agent_id)
                if departed is not None and not agents.left_for_good(agent_id):
                    if await self._write_roster_offline_locked(
                        records,
                        key,
                        agent_id,
                        fallback_agent=departed,
                        moment=moment,
                        force=force,
                    ):
                        written += 1
                    continue
                if await self._delete_key(records, key):
                    self._roster_snapshots.pop(agent_id, None)
                    deleted += 1

        for key, agent in expected_live_keys.items():
            # Re-read the freshest TeamAgent inside _lock_key(key) (F4, C33) so a concurrent live
            # status transition or departure is never overwritten with a stale sweep snapshot.
            async with self._lock_key(key):
                current_live = agents.live().get(agent.agent)
                if current_live is None:
                    continue
                if await self._write_roster_live_locked(
                    records,
                    key,
                    current_live,
                    moment=moment,
                    force=force,
                ):
                    written += 1
        return written, deleted

    # -- Entry 2 + 3: task & request --------------------------------------------------

    async def sync_record(
        self,
        record: TeamTaskCustodyRecord,
        *,
        now: Optional[datetime] = None,
        force: bool = False,
    ) -> bool:
        """Mirror a custody row to ``<team>.task.*`` and sync its ``<team>.request.*`` entry."""

        moment = _utc(now or self._clock())
        ok = await super().sync_record(record, now=moment, force=force)
        if record.request_id:
            try:
                await self.sync_request(record.request_id, now=moment, force=force)
            except Exception:
                self._logger.warning(
                    "Could not mirror request entry to UA1_TEAM_VIEW; upkeep will reconcile. "
                    "event=team_view_request_sync_failed team=%s request_id=%s",
                    self._team_id,
                    record.request_id,
                    exc_info=True,
                )
        return ok

    def is_agent_reachable(self, agent_id: str) -> bool:
        """Return whether ``agent_id`` is reachable from authoritative live ``TeamAgents`` (or cached roster fallback)."""

        aid = str(agent_id or "").strip()
        if not aid:
            return False
        agents = self._team_agents
        if agents is not None:
            ready = getattr(agents, "ready", None)
            is_ready = bool(ready.is_set()) if ready is not None and callable(getattr(ready, "is_set", None)) else True
            if is_ready and callable(getattr(agents, "agent", None)):
                return agents.agent(aid) is not None
        snap = self._roster_snapshots.get(aid)
        if snap is None:
            return True
        return snap[3] != "offline"

    async def sync_request(
        self,
        request_id: str,
        *,
        now: Optional[datetime] = None,
        force: bool = False,
    ) -> bool:
        """Write or delete ``<team>.request.<digest>`` from the request's open custody rows (C04, C05)."""

        records = self._records_fn()
        if records is None or not request_id:
            return False
        key = team_view_request_key(self._team_id, request_id)
        async with self._lock_key(key):
            open_rows = await asyncio.to_thread(
                self._repository.list_open_for_request,
                self._team_id,
                request_id,
            )
            open_rows = [row for row in open_rows if not is_untransferred_legacy_migration(row)]
            if not open_rows:
                deleted = await self._delete_key(records, key)
                if deleted:
                    self._request_bodies.pop(key, None)
                    self._record_request_mutation(key)
                return deleted

            person_ref = _derive_request_person_ref(open_rows)
            if person_ref is None or not await self._is_person_active_ref(person_ref):
                deleted = await self._delete_key(records, key)
                if deleted:
                    self._request_bodies.pop(key, None)
                    self._record_request_mutation(key)
                return deleted

            if not _RECORD_ID_RE.fullmatch(request_id):
                self._logger.debug(
                    "Skipped team_view request entry with non-record_id request_id. "
                    "event=team_view_request_skipped team=%s request_id=%s",
                    self._team_id,
                    request_id,
                )
                return False

            lead = _derive_request_lead(open_rows, live_lead_agent_id=self._live_lead_agent_id())
            if lead is None:
                self._logger.debug(
                    "Deferred team_view request entry until a lead agent_id is known. "
                    "event=team_view_request_lead_unknown team=%s request_id=%s",
                    self._team_id,
                    request_id,
                )
                return False

            opened_at = min(_utc(row.created_at) for row in open_rows)
            root_task_id = open_rows[0].root_task_id
            intent_rec = await asyncio.to_thread(
                self._repository.get_request_intent, self._team_id, root_task_id
            )
            open_holds = await asyncio.to_thread(
                self._repository.list_open_steering_sessions_for_root, self._team_id, root_task_id
            )
            has_hold = any(s.has_active_hold for s in open_holds)
            body = team_view_request_body(
                request_id=request_id,
                lead=lead,
                person=person_ref,
                state=_derive_request_state(open_rows, has_active_steering_hold=has_hold),
                opened_at=opened_at,
                topology=self._default_topology,
                intent_version=intent_rec.version if intent_rec is not None else 0,
            )
            if not force and self._request_bodies.get(key) == body:
                self._record_request_mutation(key)
                return False
            moment = _utc(now or self._clock())
            await self._put_signed_entry(records, key, body, moment=moment)
            self._request_bodies[key] = body
            self._record_request_mutation(key)
            return True

    async def reconcile_requests(
        self,
        *,
        now: Optional[datetime] = None,
        force: bool = False,
    ) -> tuple[int, int]:
        """Reconcile ``<team>.request.*`` from one bulk custody scan, skipping keys mutated mid-sweep (F4, C32)."""

        records = self._records_fn()
        if records is None:
            return 0, 0
        moment = _utc(now or self._clock())
        with self._track_request_scan() as scan_seq:
            open_rows = await asyncio.to_thread(self._repository.list_open_team_rows, self._team_id)
            by_request: dict[str, list[TeamTaskCustodyRecord]] = {}
            for row in open_rows:
                if is_untransferred_legacy_migration(row) or not row.request_id:
                    continue
                by_request.setdefault(row.request_id, []).append(row)

            # Bulk-load people keyed by person_ref once per sweep when PeopleDirectory.people()
            # is available, then apply the exact same _person_ref_is_active rule as sync_request (C32, C35).
            people_by_ref: Optional[dict[str, Any]] = None
            if self._people is not None and by_request:
                bulk_fn = getattr(self._people, "people", None)
                if callable(bulk_fn):
                    people_map = await asyncio.to_thread(bulk_fn)
                    people_by_ref = {
                        str(person.person_ref).strip(): person
                        for person in people_map.values()
                        if person.person_ref
                    }

            intent_versions = await asyncio.to_thread(
                self._repository.list_request_intent_versions, self._team_id
            )
            held_roots = await asyncio.to_thread(
                self._repository.active_steering_hold_roots, self._team_id
            )
            expected_bodies: dict[str, dict[str, Any]] = {}
            live_lead = self._live_lead_agent_id()
            for request_id, rows in by_request.items():
                if not _RECORD_ID_RE.fullmatch(request_id):
                    continue
                person_ref = _derive_request_person_ref(rows)
                if person_ref is None:
                    continue
                if people_by_ref is not None:
                    if not self._person_ref_is_active(person_ref, people_by_ref.get(person_ref)):
                        continue
                elif not await self._is_person_active_ref(person_ref):
                    continue
                lead = _derive_request_lead(rows, live_lead_agent_id=live_lead)
                if lead is None:
                    continue
                opened_at = min(_utc(row.created_at) for row in rows)
                root_tid = rows[0].root_task_id
                key = team_view_request_key(self._team_id, request_id)
                expected_bodies[key] = team_view_request_body(
                    request_id=request_id,
                    lead=lead,
                    person=person_ref,
                    state=_derive_request_state(
                        rows, has_active_steering_hold=root_tid in held_roots
                    ),
                    opened_at=opened_at,
                    topology=self._default_topology,
                    intent_version=intent_versions.get(root_tid, 0),
                )

            prefix = f"{self._team_id}.request."
            existing_keys = await records.keys(TEAM_VIEW_RECORD, prefix, team=self._team_id)
            stale_keys = (set(existing_keys) | set(self._request_bodies.keys())) - set(expected_bodies.keys())

            deleted = 0
            for key in sorted(stale_keys):
                async with self._lock_key(key):
                    if self._request_mutated_at.get(key, 0) > scan_seq:
                        # A concurrent live sync_request/depart mutated this key after our bulk scan (F4, C32).
                        continue
                    if await self._delete_key(records, key):
                        self._request_bodies.pop(key, None)
                        deleted += 1

            published = 0
            for key, body in expected_bodies.items():
                async with self._lock_key(key):
                    if self._request_mutated_at.get(key, 0) > scan_seq:
                        # A concurrent live sync_request/depart wrote a newer state after our bulk scan (F4, C32).
                        continue
                    if not force and self._request_bodies.get(key) == body:
                        continue
                    await self._put_signed_entry(records, key, body, moment=moment)
                    self._request_bodies[key] = body
                    published += 1
            return published, deleted

    # -- Entry 4: objective -----------------------------------------------------------

    async def delete_objective(self, objective_id: str) -> bool:
        """Delete ``<team>.objective.<digest>`` directly."""

        records = self._records_fn()
        if records is None or not objective_id:
            return False
        key = team_view_objective_key(self._team_id, objective_id)
        async with self._lock_key(key):
            deleted = await self._delete_key(records, key)
            if deleted:
                self._objective_snapshots.pop(key, None)
                self._record_objective_mutation(key)
            return deleted

    async def sync_objective(
        self,
        objective: ObjectiveRecord,
        *,
        now: Optional[datetime] = None,
        force: bool = False,
    ) -> bool:
        """Write an open Objective (with active owner ``person_ref``) or delete it when closed/inactive (C03, C04)."""

        records = self._records_fn()
        if records is None or not objective.objective_id:
            return False
        key = team_view_objective_key(self._team_id, objective.objective_id)
        if objective.status.value not in OPEN_OBJECTIVE_TEAM_VIEW_STATES:
            return await self.delete_objective(objective.objective_id)

        owner_ref = await self._resolve_active_objective_owner_ref(objective)
        if owner_ref is None:
            await self.delete_objective(objective.objective_id)
            return False

        if not _RECORD_ID_RE.fullmatch(objective.objective_id):
            self._logger.debug(
                "Omitting Objective with non-record_id identifier from UA1_TEAM_VIEW. "
                "event=team_view_objective_omitted team=%s objective_id=%s reason=invalid_objective_id",
                self._team_id,
                objective.objective_id,
            )
            return False

        moment = _utc(now or self._clock())
        body = team_view_objective_body(objective, owner_person_ref=owner_ref, now=moment)
        sig = (body["title"], body["state"], body["owner"], body["updated_at"])
        async with self._lock_key(key):
            if not force and self._objective_snapshots.get(key) == sig:
                self._record_objective_mutation(key)
                return False
            await self._put_signed_entry(records, key, body, moment=moment)
            self._objective_snapshots[key] = sig
            self._record_objective_mutation(key)
            return True

    def _resolve_active_objective_owner_ref_from_map(
        self,
        objective: ObjectiveRecord,
        people_map: Mapping[str, Any],
    ) -> Optional[str]:
        """Resolve an active owner's opaque ``person_ref`` from a pre-fetched ``people()`` map (C03, C19)."""

        owner_id = str(objective.owner_canonical_user_id or "").strip()
        if not owner_id:
            self._logger.debug(
                "Omitting Objective without owner from UA1_TEAM_VIEW. "
                "event=team_view_objective_omitted team=%s objective_id=%s reason=no_owner",
                self._team_id,
                objective.objective_id,
            )
            return None
        if self._people is None:
            self._logger.debug(
                "Omitting Objective from UA1_TEAM_VIEW because PeopleDirectory is unavailable. "
                "event=team_view_objective_omitted team=%s objective_id=%s reason=no_people_directory",
                self._team_id,
                objective.objective_id,
            )
            return None
        person = people_map.get(owner_id)
        if person is None or not person.active:
            self._logger.debug(
                "Omitting Objective owned by inactive/departed person from UA1_TEAM_VIEW. "
                "event=team_view_objective_omitted team=%s objective_id=%s reason=owner_inactive",
                self._team_id,
                objective.objective_id,
            )
            return None
        ref = str(person.person_ref or "").strip()
        if not ref or not _PERSON_REF_RE.fullmatch(ref):
            self._logger.debug(
                "Omitting Objective whose owner has no opaque person_ref from UA1_TEAM_VIEW. "
                "event=team_view_objective_omitted team=%s objective_id=%s reason=missing_person_ref",
                self._team_id,
                objective.objective_id,
            )
            return None
        self._departed_person_refs.discard(ref)
        return ref

    async def _load_people_map_once(self, owner_ids: Iterable[str]) -> dict[str, Any]:
        """Load the team's people map once per objective sync pass (C19)."""

        if self._people is None:
            return {}
        bulk_fn = getattr(self._people, "people", None)
        if callable(bulk_fn):
            return dict(await asyncio.to_thread(bulk_fn))
        # Fallback for minimal test stubs exposing only person(owner_id): look up each unique owner once.
        result: dict[str, Any] = {}
        for oid in dict.fromkeys(owner_ids):
            if oid:
                result[oid] = await asyncio.to_thread(self._people.person, oid)
        return result

    async def sync_objectives_from_repository(
        self,
        *,
        now: Optional[datetime] = None,
        max_writes_per_pass: Optional[int] = None,
        delete_untracked_kv_keys: bool = False,
        force: bool = False,
    ) -> tuple[int, int]:
        """Diff ``ObjectiveRepository`` against ``UA1_TEAM_VIEW_<team>`` objective entries (C02, C03, C04, C19)."""

        records = self._records_fn()
        if records is None or self._objective_repository is None:
            return 0, 0
        moment = _utc(now or self._clock())
        with self._track_objective_scan() as scan_seq:
            raw_objectives = await asyncio.to_thread(
                self._objective_repository.list_team_objectives,
                team_id=self._team_id,
                include_closed=False,
            )
            # Keep the newest row per objective_id if legacy owner_agent_id scopes coexist.
            deduped: dict[str, ObjectiveRecord] = {}
            for item in raw_objectives:
                existing = deduped.get(item.objective_id)
                if existing is None or str(item.updated_at or "") >= str(existing.updated_at or ""):
                    deduped[item.objective_id] = item

            scan_rows: dict[str, tuple[str, str, Optional[str], Optional[str]]] = {
                oid: (item.status.value, item.title, item.updated_at, item.owner_canonical_user_id)
                for oid, item in deduped.items()
            }
            # C19: Skip even the single bulk people read when objectives are unchanged since the last
            # pass (departures already delete KV entries directly via stop_person_objectives and
            # depart_person_entries, and maintain() passes delete_untracked_kv_keys=True to re-verify).
            all_expected_synced = (
                len(self._objective_snapshots) == len(self._last_objective_expected)
                and all(
                    self._objective_snapshots.get(k) == sig
                    for k, (_body, sig) in self._last_objective_expected.items()
                )
            )
            if (
                not force
                and not delete_untracked_kv_keys
                and self._has_objective_scan
                and scan_rows == self._last_objective_scan_rows
                and all_expected_synced
            ):
                return 0, 0

            open_owner_ids = [
                str(item.owner_canonical_user_id or "").strip()
                for item in deduped.values()
                if item.status.value in OPEN_OBJECTIVE_TEAM_VIEW_STATES and item.owner_canonical_user_id
            ]
            people_map = await self._load_people_map_once(open_owner_ids) if open_owner_ids else {}

            expected: dict[str, tuple[dict[str, Any], tuple[str, str, str, str]]] = {}
            for item in deduped.values():
                if item.status.value not in OPEN_OBJECTIVE_TEAM_VIEW_STATES:
                    continue
                if not _RECORD_ID_RE.fullmatch(item.objective_id):
                    self._logger.debug(
                        "Omitting Objective with non-record_id identifier from UA1_TEAM_VIEW. "
                        "event=team_view_objective_omitted team=%s objective_id=%s reason=invalid_objective_id",
                        self._team_id,
                        item.objective_id,
                    )
                    continue
                owner_ref = self._resolve_active_objective_owner_ref_from_map(item, people_map)
                if owner_ref is None:
                    continue
                key = team_view_objective_key(self._team_id, item.objective_id)
                body = team_view_objective_body(item, owner_person_ref=owner_ref, now=moment)
                sig = (body["title"], body["state"], body["owner"], body["updated_at"])
                expected[key] = (body, sig)

            stale_keys = set(self._objective_snapshots.keys()) - set(expected.keys())
            if delete_untracked_kv_keys:
                prefix = f"{self._team_id}.objective."
                existing_keys = await records.keys(TEAM_VIEW_RECORD, prefix, team=self._team_id)
                stale_keys |= set(existing_keys) - set(expected.keys())

            deleted = 0
            for key in sorted(stale_keys):
                async with self._lock_key(key):
                    if self._objective_mutated_at.get(key, 0) > scan_seq:
                        # A concurrent live sync_objective/delete_objective mutated this key after our scan (F4, C32).
                        continue
                    if await self._delete_key(records, key):
                        self._objective_snapshots.pop(key, None)
                        deleted += 1

            write_limit = (
                self._max_objective_writes_per_pass
                if max_writes_per_pass is None
                else max(0, int(max_writes_per_pass))
            )
            published = 0
            for key, (body, sig) in expected.items():
                if write_limit > 0 and published >= write_limit:
                    break
                async with self._lock_key(key):
                    if self._objective_mutated_at.get(key, 0) > scan_seq:
                        # A concurrent live sync_objective/delete_objective wrote a newer state after our scan (F4, C32).
                        continue
                    if not force and self._objective_snapshots.get(key) == sig:
                        continue
                    await self._put_signed_entry(records, key, body, moment=moment)
                    self._objective_snapshots[key] = sig
                    published += 1
            self._has_objective_scan = True
            self._last_objective_scan_rows = scan_rows
            self._last_objective_expected = expected
            return published, deleted

    # -- Entry 5: topologies ----------------------------------------------------------

    async def sync_topologies(
        self,
        *,
        now: Optional[datetime] = None,
        force: bool = False,
    ) -> bool:
        """Write ``<team>.topologies.current`` when missing or changed."""

        records = self._records_fn()
        if records is None:
            return False
        body = team_view_topologies_body(
            allowed=self._allowed_topologies,
            default=self._default_topology,
        )
        key = team_view_topologies_key(self._team_id)
        async with self._lock_key(key):
            if not force and self._topologies_published == body:
                return False
            moment = _utc(now or self._clock())
            await self._put_signed_entry(records, key, body, moment=moment)
            self._topologies_published = body
            return True

    async def _reconcile_topologies_startup(self, *, now: datetime) -> tuple[int, int]:
        records = self._records_fn()
        if records is None:
            return 0, 0
        expected_key = team_view_topologies_key(self._team_id)
        prefix = f"{self._team_id}.topologies."
        existing_keys = await records.keys(TEAM_VIEW_RECORD, prefix, team=self._team_id)
        deleted = 0
        for key in existing_keys:
            if key != expected_key:
                async with self._lock_key(key):
                    if await self._delete_key(records, key):
                        deleted += 1
        published = 1 if await self.sync_topologies(now=now, force=True) else 0
        return published, deleted

    # -- Person departure cleanup (C04) -----------------------------------------------

    def _is_scheduled_occurrence_owner_departed(self, occurrence: Any) -> bool:
        owner_id = str(getattr(occurrence, "owner_canonical_user_id", "") or "").strip()
        if not owner_id:
            return False
        if owner_id in self._departed_person_ids:
            return True
        if self._people is not None:
            person_now = self._people.person(owner_id)
            if not person_now.active:
                self._departed_person_ids.add(owner_id)
                return True
        return False

    async def depart_person_entries(
        self,
        person_ref: str,
        *,
        request_ids: Iterable[str] = (),
        now: Optional[datetime] = None,
    ) -> int:
        """Delete ``request``, ``objective``, and scheduled-occurrence task entries for a departed ``person_ref`` (C04)."""

        moment = _utc(now or self._clock())
        if not person_ref:
            return 0
        person = (
            await asyncio.to_thread(self._people.person_by_ref, person_ref)
            if self._people is not None
            else None
        )
        if person is None or not person.active:
            self._departed_person_refs.add(person_ref)
            if person is not None and person.person_id:
                self._departed_person_ids.add(person.person_id)

        records = self._records_fn()
        if records is None:
            return 0

        req_keys: set[str] = {
            team_view_request_key(self._team_id, rid)
            for rid in request_ids
            if rid
        }
        for key, body in list(self._request_bodies.items()):
            if body.get("person") == person_ref:
                req_keys.add(key)
        for key in await records.keys(TEAM_VIEW_RECORD, f"{self._team_id}.request.", team=self._team_id):
            if key in req_keys:
                continue
            stored = _stored_body(await records.raw(TEAM_VIEW_RECORD, key))
            if stored is not None and stored.get("person") == person_ref:
                req_keys.add(key)

        obj_keys: set[str] = {
            key for key, sig in list(self._objective_snapshots.items()) if sig[2] == person_ref
        }
        for key in await records.keys(TEAM_VIEW_RECORD, f"{self._team_id}.objective.", team=self._team_id):
            if key in obj_keys:
                continue
            stored = _stored_body(await records.raw(TEAM_VIEW_RECORD, key))
            if stored is not None and stored.get("owner") == person_ref:
                obj_keys.add(key)

        deleted = 0
        for key in sorted(req_keys):
            async with self._lock_key(key):
                if await self._delete_key(records, key):
                    self._request_bodies.pop(key, None)
                    self._record_request_mutation(key)
                    deleted += 1
        for key in sorted(obj_keys):
            async with self._lock_key(key):
                if await self._delete_key(records, key):
                    self._objective_snapshots.pop(key, None)
                    self._record_objective_mutation(key)
                    deleted += 1
        if person is not None and person.person_id and self._schedule_store is not None:
            worker_records = getattr(self._schedule_store, "worker_records", None)
            if worker_records is not None and callable(getattr(worker_records, "recent_occurrences", None)):
                cutoff = moment - timedelta(seconds=EDGE_TERMINAL_VIEW_TTL_SECONDS)
                all_recent = await asyncio.to_thread(
                    worker_records.recent_occurrences,
                    self._team_id,
                    finished_after=cutoff,
                )
                for occ in all_recent:
                    if str(getattr(occ, "owner_canonical_user_id", "") or "").strip() != person.person_id:
                        continue
                    occ_task_id = str(getattr(occ, "task_id", "") or "").strip()
                    if not occ_task_id:
                        continue
                    if await self.delete_task(occ_task_id):
                        self._scheduled_occurrence_snapshots.pop(occ_task_id, None)
                        self._signed_scheduled_run_deadlines.pop(occ_task_id, None)
                        deleted += 1
        return deleted

    # -- Startup reconciliation, upkeep, and background runner ------------------------

    async def reconcile_all(
        self,
        *,
        now: Optional[datetime] = None,
        force: bool = False,
    ) -> tuple[int, int]:
        """Reconcile all five ``UA1_TEAM_VIEW_<team>`` entry types with isolated fault boundaries (C18).

        Does NOT override ``TeamViewTaskWriter.reconcile_startup`` so ``TeamCustodyService`` stays
        strictly on the Step 7a task-only mirror and a failure in request, objective, topology,
        or roster reconciliation never degrades task mirroring or triggers repeated forced task writes.
        """

        records = self._records_fn()
        if records is None:
            return 0, 0
        moment = _utc(now or self._clock())
        task_pub = task_del = 0
        req_pub = req_del = 0
        obj_pub = obj_del = 0
        topo_pub = topo_del = 0
        roster_pub = roster_del = 0

        if force or not self._startup_reconciled:
            try:
                task_pub, task_del = await self.reconcile_startup(now=moment)
            except Exception:
                self._logger.warning(
                    "Team view startup reconciliation failed for task entries; upkeep will retry. "
                    "event=team_view_reconcile_entry_failed team=%s entry=task",
                    self._team_id,
                    exc_info=True,
                )

        if force or not self._requests_reconciled:
            try:
                req_pub, req_del = await self.reconcile_requests(now=moment, force=True)
                self._requests_reconciled = True
            except Exception:
                self._logger.warning(
                    "Team view startup reconciliation failed for request entries; upkeep will retry. "
                    "event=team_view_reconcile_entry_failed team=%s entry=request",
                    self._team_id,
                    exc_info=True,
                )

        if force or not self._objectives_reconciled:
            try:
                obj_pub, obj_del = await self.sync_objectives_from_repository(
                    now=moment,
                    max_writes_per_pass=0,
                    delete_untracked_kv_keys=True,
                    force=True,
                )
                self._objectives_reconciled = True
            except Exception:
                self._logger.warning(
                    "Team view startup reconciliation failed for objective entries; upkeep will retry. "
                    "event=team_view_reconcile_entry_failed team=%s entry=objective",
                    self._team_id,
                    exc_info=True,
                )

        if force or not self._topologies_reconciled:
            try:
                topo_pub, topo_del = await self._reconcile_topologies_startup(now=moment)
                if topo_pub >= 1:
                    self._topologies_reconciled = True
            except Exception:
                self._logger.warning(
                    "Team view startup reconciliation failed for topologies entry; upkeep will retry. "
                    "event=team_view_reconcile_entry_failed team=%s entry=topologies",
                    self._team_id,
                    exc_info=True,
                )

        if (force or not self._roster_reconciled) and self._team_agents is not None and self._team_agents.ready.is_set():
            try:
                roster_pub, roster_del = await self.reconcile_roster(now=moment, force=True)
                self._roster_reconciled = True
            except Exception:
                self._logger.warning(
                    "Team view startup reconciliation failed for roster entries; upkeep will retry. "
                    "event=team_view_reconcile_entry_failed team=%s entry=roster",
                    self._team_id,
                    exc_info=True,
                )

        total_pub = task_pub + req_pub + obj_pub + topo_pub + roster_pub
        total_del = task_del + req_del + obj_del + topo_del + roster_del
        self._logger.info(
            "Reconciled full UA1_TEAM_VIEW entries. "
            "event=team_view_reconciled team=%s tasks=%d/%d requests=%d/%d objectives=%d/%d "
            "topologies=%d/%d roster=%d/%d ready=tasks:%s,requests:%s,objectives:%s,topologies:%s,roster:%s",
            self._team_id,
            task_pub,
            task_del,
            req_pub,
            req_del,
            obj_pub,
            obj_del,
            topo_pub,
            topo_del,
            roster_pub,
            roster_del,
            self._startup_reconciled,
            self._requests_reconciled,
            self._objectives_reconciled,
            self._topologies_reconciled,
            self._roster_reconciled,
        )
        return total_pub, total_del

    async def maintain(self, *, now: Optional[datetime] = None) -> None:
        """Periodic upkeep retrying any unready entry type and healing drift with isolated faults (C18)."""

        moment = _utc(now or self._clock())
        needs_reconcile = (
            not self._startup_reconciled
            or not self._requests_reconciled
            or not self._objectives_reconciled
            or not self._topologies_reconciled
            or (
                not self._roster_reconciled
                and self._team_agents is not None
                and self._team_agents.ready.is_set()
            )
        )
        if needs_reconcile:
            await self.reconcile_all(now=moment, force=False)

        for step_name, step_fn in (
            ("topologies", lambda: self.sync_topologies(now=moment, force=False)),
            ("requests", lambda: self.reconcile_requests(now=moment, force=False)),
            (
                "objectives",
                lambda: self.sync_objectives_from_repository(
                    now=moment,
                    delete_untracked_kv_keys=True,
                    force=False,
                ),
            ),
        ):
            try:
                await step_fn()
            except Exception:
                self._logger.warning(
                    "Team view upkeep step failed; continuing remaining entry types. "
                    "event=team_view_maintain_step_failed team=%s step=%s",
                    self._team_id,
                    step_name,
                    exc_info=True,
                )
        if self._team_agents is not None and self._team_agents.ready.is_set():
            try:
                await self.reconcile_roster(now=moment, force=False)
                self._roster_reconciled = True
            except Exception:
                self._logger.warning(
                    "Team view upkeep step failed; continuing remaining entry types. "
                    "event=team_view_maintain_step_failed team=%s step=roster",
                    self._team_id,
                    exc_info=True,
                )

    async def _run_roster_loop(self, stop: asyncio.Event) -> None:
        agents = self._team_agents
        started_by_us = False
        if agents is None:
            if self._host is None:
                return
            agents = TeamAgents(self._host, self._team_id, logger=self._logger)
            self._team_agents = agents

        pending_agents: set[str] = set()
        changed_event = asyncio.Event()

        def _on_agents_changed(changed: frozenset[str]) -> None:
            pending_agents.update(changed)
            changed_event.set()

        agents.listen(_on_agents_changed)
        agents_task: Optional[asyncio.Task[None]] = None
        if not agents.running:
            started_by_us = True
            agents_task = asyncio.create_task(
                agents.run(stop),
                name=f"team_view_roster_agents_{self._team_id}",
            )
        try:
            if not agents.ready.is_set():
                wait_ready = asyncio.create_task(agents.ready.wait())
                wait_stop = asyncio.create_task(stop.wait())
                _done, pending = await asyncio.wait(
                    {wait_ready, wait_stop},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                if stop.is_set():
                    return

            try:
                await self.reconcile_roster(force=False)
                self._roster_reconciled = True
                await self.reconcile_requests(force=False)
            except asyncio.CancelledError:
                raise
            except Exception:
                self._logger.warning(
                    "Initial team_view roster reconciliation failed; upkeep will retry. "
                    "event=team_view_roster_reconcile_failed team=%s",
                    self._team_id,
                    exc_info=True,
                )

            while not stop.is_set():
                if not pending_agents:
                    changed_event.clear()
                    wait_change = asyncio.create_task(changed_event.wait())
                    wait_stop = asyncio.create_task(stop.wait())
                    _done, pending = await asyncio.wait(
                        {wait_change, wait_stop},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    if stop.is_set():
                        break
                batch = list(pending_agents)
                pending_agents.clear()
                if batch:
                    try:
                        await self.sync_roster_changes(batch)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        self._logger.warning(
                            "Could not sync team_view roster changes; upkeep will reconcile. "
                            "event=team_view_roster_sync_failed team=%s agents=%d",
                            self._team_id,
                            len(batch),
                            exc_info=True,
                        )
        finally:
            if started_by_us and agents_task is not None:
                agents_task.cancel()
                await asyncio.gather(agents_task, return_exceptions=True)

    async def _run_objective_sync_loop(self, stop: asyncio.Event) -> None:
        """Short-interval Objective sync loop so lead-process edits propagate within seconds (C02)."""

        if self._objective_repository is None:
            return
        while not stop.is_set():
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=self._objective_sync_interval_seconds)
            if stop.is_set():
                return
            try:
                await self.sync_objectives_from_repository()
            except asyncio.CancelledError:
                raise
            except Exception:
                self._logger.warning(
                    "Short-interval team_view Objective sync pass failed; retrying on next tick. "
                    "event=team_view_objective_sync_failed team=%s",
                    self._team_id,
                    exc_info=True,
                )

    async def run(self, stop: asyncio.Event) -> None:
        """Run the background roster watch and short-interval Objective sync loop until ``stop``."""

        tasks: list[asyncio.Task[None]] = []
        if self._team_agents is not None or self._host is not None:
            tasks.append(
                asyncio.create_task(
                    self._run_roster_loop(stop),
                    name=f"team_view_roster_loop_{self._team_id}",
                )
            )
        if self._objective_repository is not None:
            tasks.append(
                asyncio.create_task(
                    self._run_objective_sync_loop(stop),
                    name=f"team_view_objective_loop_{self._team_id}",
                )
            )
        if not tasks:
            await stop.wait()
            return
        try:
            await stop.wait()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


__all__ = [
    "DEFAULT_ALLOWED_TOPOLOGIES",
    "DEFAULT_MAX_OBJECTIVE_WRITES_PER_PASS",
    "DEFAULT_OBJECTIVE_SYNC_INTERVAL_SECONDS",
    "DEFAULT_TOPOLOGY",
    "OPEN_OBJECTIVE_TEAM_VIEW_STATES",
    "TEAM_VIEW_RECORD",
    "TOPOLOGIES_KEY_ID",
    "TeamViewTaskWriter",
    "TeamViewWriter",
    "VALID_REQUEST_STATES",
    "VALID_ROSTER_AVAILABILITIES",
    "VALID_ROSTER_ROLES",
    "VALID_TOPOLOGIES",
    "roster_availability_for_agent_state",
    "team_view_objective_body",
    "team_view_objective_key",
    "team_view_request_body",
    "team_view_request_key",
    "team_view_roster_body",
    "team_view_roster_key",
    "team_view_task_body",
    "team_view_task_key",
    "team_view_topologies_body",
    "team_view_topologies_key",
]

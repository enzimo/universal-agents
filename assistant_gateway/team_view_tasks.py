"""Gateway reader and cache for all five ``UA1_TEAM_VIEW_<team>`` entry types.

Thin gateway wrapper around ``custom_agents.team_view_reader.VerifiedTeamViewCache`` (C23)
that adds:
- ``VerifiedTeamViewTask`` compatibility maps and direct ``lookup_task(..., refresh=True)``
  reads via ``StateRecords.read_report`` (preserving C19 delete-generation guards so watch lag
  never causes false refusals and concurrent deletes are never resurrected).
- Person-scoped offline cached status snapshots and renderers when ``team_services`` is
  unreachable, bounding freshness by ``min(last_watch_alive_at, team_services_last_seen_at)``
  so a live NATS watch never reports ``just now`` while ``team_services`` is down (C09, C22).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Mapping, Optional

from custom_agents.team_view_reader import (
    TeamViewEntry,
    TeamViewObjectiveEntry,
    TeamViewRequestEntry,
    TeamViewRosterEntry,
    TeamViewTaskEntry,
    TeamViewTopologiesEntry,
    VerifiedTeamViewCache,
)
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.trust import VerifiedRecord
from custom_transport.protocol1.state_records import StateRecords
from custom_messages.team_view_keys import TEAM_VIEW_RECORD, team_view_task_key

_LOGGER = logging.getLogger(__name__)
_DEFAULT_MAX_INACTIVE_SEQUENCES = 10_000
_DEFAULT_WATCH_LIVENESS_INTERVAL_SECONDS = 5.0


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
    """Person-scoped cached team-view status served while ``team_services`` is unreachable (C09, C22)."""

    as_of: datetime
    age_seconds: float
    roster: tuple[TeamViewRosterEntry, ...]
    requests: tuple[TeamViewRequestEntry, ...]
    tasks: tuple[VerifiedTeamViewTask, ...]
    objectives: tuple[TeamViewObjectiveEntry, ...]
    topologies: Optional[TeamViewTopologiesEntry] = None
    bounded_by_writer: bool = False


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


class GatewayTeamViewTasks(VerifiedTeamViewCache):
    """Watches and caches verified ``UA1_TEAM_VIEW_<team>`` entries (all 5 types) for the gateway."""

    _REFUSED_LOG_EVENT = "gateway_team_view_task_refused"
    _WATCH_FAILED_LOG_EVENT = "gateway_team_view_tasks_watch_failed"
    _WATCH_NAME_PREFIX = "gateway_team_view_tasks"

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
        # Task-specific maps preserved for Step 7a/7b/8 callers.
        self._by_key: dict[str, VerifiedTeamViewTask] = {}
        self._by_task_id: dict[str, VerifiedTeamViewTask] = {}

    def _index_entry(self, key: str, entry: TeamViewEntry) -> None:
        super()._index_entry(key, entry)
        if isinstance(entry, TeamViewTaskEntry):
            task = _task_entry_to_verified_task(entry)
            prev_task = self._by_key.get(key)
            if prev_task is not None and prev_task.task_id != task.task_id:
                if self._by_task_id.get(prev_task.task_id) == prev_task:
                    self._by_task_id.pop(prev_task.task_id, None)
            self._by_key[key] = task
            self._by_task_id[task.task_id] = task

    def _remove_entry_indexes(self, key: str, removed: Optional[TeamViewEntry]) -> None:
        task_removed = self._by_key.pop(key, None)
        if task_removed is not None and self._by_task_id.get(task_removed.task_id) == task_removed:
            self._by_task_id.pop(task_removed.task_id, None)
        super()._remove_entry_indexes(key, removed)

    def _accept_verified(self, key: str, verified: VerifiedRecord) -> Optional[VerifiedTeamViewTask]:
        entry = self._accept_verified_entry(key, verified)
        if isinstance(entry, TeamViewTaskEntry):
            return self._by_key.get(key)
        raise FrameRefused(
            "invalid_body",
            f"expected team_view entry='task' for direct task lookup, got {type(entry).__name__}",
            at="/body/entry",
        )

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
        """Build a person-scoped offline status snapshot bounded by writer freshness (C09, C22)."""

        as_of = self.effective_as_of(writer_unreachable=True)
        if as_of is None:
            return None
        age = self.cache_age_seconds(now=now, writer_unreachable=True)
        assert age is not None
        bounded_by_writer = bool(
            self._last_watch_alive_at is not None and as_of < self._last_watch_alive_at
        )
        if person_ref:
            requests = self.cached_requests(person_ref=person_ref)
            tasks = self.cached_tasks(person_ref=person_ref)
            objectives = self.cached_objectives(person_ref=person_ref)
        else:
            requests = ()
            tasks = ()
            objectives = ()
        return OfflineCachedStatus(
            as_of=as_of,
            age_seconds=age,
            roster=self.cached_roster(),
            requests=requests,
            tasks=tasks,
            objectives=objectives,
            topologies=self._topologies,
            bounded_by_writer=bounded_by_writer,
        )

    @staticmethod
    def _offline_header(subject: str, snap: OfflineCachedStatus) -> str:
        ts = format_timestamp(snap.as_of)
        age = _format_cache_age(snap.age_seconds)
        if snap.bounded_by_writer:
            return (
                f"Team services are currently unreachable. Showing {subject} "
                f"(team services last confirmed at {ts}, {age}):"
            )
        return f"Team services are currently unreachable. Showing {subject} (as of {ts}, {age}):"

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
        lines = [self._offline_header("cached status", snap)]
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
        lines = [self._offline_header("cached status", snap)]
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
        lines = [self._offline_header("cached Objectives", snap)]
        if not snap.objectives:
            lines.append("No open Objectives were in the cached team view.")
            return "\n".join(lines)
        for obj in snap.objectives:
            lines.append(f'- {obj.objective_id}: "{obj.title}" ({obj.state})')
        return "\n".join(lines)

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


__all__ = [
    "GatewayTeamViewTasks",
    "OfflineCachedStatus",
    "VerifiedTeamViewTask",
]

"""Single writer for ``UA1_TEAM_VIEW_<team>`` task entries owned by ``team_services``.

Every task entry lives under the deterministic KV-safe key
``<team>.task.<sha256_unpadded(task_id)>`` (43-character unpadded base64url digest of
the UTF-8 ``task_id``), matching ``state_key`` (``^[A-Za-z0-9_-]{1,64}$``) and
``TrustStore._check_state_report``'s three-part key invariant for any ``record_id``.

Write lifecycle:
- ``task.request`` copy -> published with ``state="not_started"`` (no ``holder``).
- ``task.claimed`` -> updated with ``state="accepted"``, ``holder``, ``custody_token``,
  and ``custody_window``.
- ``task.progress`` / ``task.account`` -> updated with mapped ``progress_state``.
- ``task.handback`` (delegated) -> updated with ``state="not_started"``, ``holder`` omitted.
- Terminal ``task.result`` (delegated subtask) -> deleted immediately.
- Terminal ``task.result`` (edge-bound root task) -> updated to terminal ``state`` keeping
  ``holder`` and ``custody_token`` so copy-first publishing never races the gateway's holder
  check, then deleted on ``delivery.receipt`` or after the 7-day fallback TTL in upkeep.
- Expired-unsent copies and person departure -> deleted immediately.
- Startup reconciliation (``reconcile_startup`` while holding the team lock) -> mirrors all
  active custody rows and removes stale ``<team>.task.*`` keys left by crashes.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from custom_messages.wire.encoding import b64url, format_timestamp
from custom_transport.protocol1.state_records import StateRecords, rising_sequence
from storage.team_custody_repository import TeamCustodyRepository, TeamTaskCustodyRecord

_LOGGER = logging.getLogger(__name__)
TEAM_VIEW_RECORD = "team_view"


def team_view_task_key(team_id: str, task_id: str) -> str:
    """Deterministic, collision-free, KV-safe key for one task entry in ``UA1_TEAM_VIEW_<team>``."""

    if not team_id or "." in team_id:
        raise ValueError(f"Invalid team_id for team_view key: {team_id!r}")
    if not task_id:
        raise ValueError("task_id must be non-empty for team_view key")
    digest = b64url(hashlib.sha256(task_id.encode("utf-8")).digest())
    return f"{team_id}.task.{digest}"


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


def _stored_sequence(raw: Optional[tuple[int, bytes]]) -> int:
    if raw is None:
        return 0
    try:
        document = json.loads(raw[1].decode("utf-8"))
        return int(document.get("sequence", 0))
    except Exception:
        return 0


class TeamViewTaskWriter:
    """Writes, deletes, and reconciles signed ``<team>.task.*`` entries in ``UA1_TEAM_VIEW_<team>``."""

    def __init__(
        self,
        *,
        team_id: str,
        records_fn: Callable[[], Optional[StateRecords]],
        repository: TeamCustodyRepository,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._records_fn = records_fn
        self._repository = repository
        self._clock = clock
        self._logger = logger
        self._last_sequences: dict[str, int] = {}
        # C15: per-task refcounted lock serializing concurrent sync_record / delete_task calls.
        self._task_locks: dict[str, list[Any]] = {}
        self._startup_reconciled: bool = False

    @property
    def team_id(self) -> str:
        return self._team_id

    @property
    def startup_reconciled(self) -> bool:
        """Whether initial startup reconciliation of ``UA1_TEAM_VIEW_<team>`` has succeeded (F11)."""

        return self._startup_reconciled

    @contextlib.asynccontextmanager
    async def _lock_task(self, task_id: str) -> AsyncIterator[None]:
        entry = self._task_locks.get(task_id)
        if entry is None:
            lock = asyncio.Lock()
            entry = [lock, 0]
            self._task_locks[task_id] = entry
        else:
            lock = entry[0]
        entry[1] += 1
        try:
            async with lock:
                yield
        finally:
            entry[1] -= 1
            if entry[1] <= 0 and self._task_locks.get(task_id) is entry:
                self._task_locks.pop(task_id, None)

    async def _delete_key(self, records: StateRecords, key: str) -> bool:
        """Delete ``key`` from ``UA1_TEAM_VIEW_<team>`` with CAS retry; returns True when absent."""

        for _ in range(3):
            revision = await records.revision(TEAM_VIEW_RECORD, key)
            if revision == 0:
                self._last_sequences.pop(key, None)
                return True
            if await records.delete(TEAM_VIEW_RECORD, key, last_revision=revision):
                self._last_sequences.pop(key, None)
                return True
        return False

    async def delete_task(self, task_id: str) -> bool:
        """Delete the KV entry for ``task_id`` directly when records are available."""

        records = self._records_fn()
        if records is None:
            return False
        key = team_view_task_key(self._team_id, task_id)
        async with self._lock_task(task_id):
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
        async with self._lock_task(record.task_id):
            latest = await asyncio.to_thread(self._repository.get, self._team_id, record.task_id)
            if latest is None:
                return await self._delete_key(records, key)

            moment = (now or self._clock()).astimezone(timezone.utc)
            if latest.updated_at > moment:
                moment = latest.updated_at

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

            prev_seq = self._last_sequences.get(key)
            if prev_seq is None:
                prev_seq = _stored_sequence(await records.raw(TEAM_VIEW_RECORD, key))
            sequence = rising_sequence(max(prev_seq, latest.team_view_sequence - 1), moment)
            body = team_view_task_body(latest)
            document = records.signed(TEAM_VIEW_RECORD, key, body, sequence=sequence, issued_at=moment)
            await records.put(TEAM_VIEW_RECORD, key, document)
            self._last_sequences[key] = sequence
            await asyncio.to_thread(
                self._repository.mark_team_view_synced,
                self._team_id,
                latest.task_id,
                expected_sequence=latest.team_view_sequence,
            )
            return True

    async def reconcile_startup(self, *, now: Optional[datetime] = None) -> tuple[int, int]:
        """Reconcile ``UA1_TEAM_VIEW_<team>`` task keys against ``team_services_task_custody`` at startup."""

        records = self._records_fn()
        if records is None:
            return 0, 0
        moment = now or self._clock()
        active_rows = await asyncio.to_thread(
            self._repository.list_active_team_view_rows,
            self._team_id,
            now=moment,
        )
        expected_by_key = {team_view_task_key(self._team_id, row.task_id): row for row in active_rows}
        prefix = f"{self._team_id}.task."
        existing_keys = await records.keys(TEAM_VIEW_RECORD, prefix, team=self._team_id)

        deleted = 0
        all_ok = True
        for key in existing_keys:
            if key not in expected_by_key:
                if await self._delete_key(records, key):
                    deleted += 1
                else:
                    all_ok = False

        published = 0
        for row in active_rows:
            if await self.sync_record(row, now=moment, force=True):
                published += 1
            else:
                all_ok = False

        # Clear any remaining dirty rows whose target state is deletion.
        dirty_rows = await asyncio.to_thread(self._repository.list_dirty_team_view_rows, self._team_id)
        for row in dirty_rows:
            if row.should_delete_team_view(moment):
                if await self.sync_record(row, now=moment):
                    deleted += 1
                else:
                    all_ok = False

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
        moment = now or self._clock()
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
        return synced, deleted


__all__ = [
    "TEAM_VIEW_RECORD",
    "TeamViewTaskWriter",
    "team_view_task_body",
    "team_view_task_key",
]

"""Gateway reader and cache for ``UA1_TEAM_VIEW_<team>`` task entries.

Watches signed ``<team>.task.*`` records written by ``team_services`` (``team_services.team_view``)
and verifies every record against the gateway's ``TrustStore`` before caching it. On cache miss
or holder/custody_token mismatch, ``lookup_task(..., refresh=True)`` performs a direct
``StateRecords.read_report`` read against ``UA1_TEAM_VIEW_<team>`` so watch lag never causes
false refusals for a legitimate holder.

Every record's key is verified both via ``require_record_key`` and against
``team_view_task_key(team, body.task_id)`` so a valid record copied under another task's bucket
key cannot spoof another task's holder.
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

from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.trust import VerifiedRecord
from custom_messages.wire.values import parse_timestamp
from custom_transport.protocol1.state_records import StateRecords, require_record_key
from team_services.team_view import TEAM_VIEW_RECORD, team_view_task_key

_LOGGER = logging.getLogger(__name__)
_WATCH_BACKOFF_SECONDS = (1.0, 2.0, 5.0, 10.0, 30.0)
_DEFAULT_MAX_INACTIVE_SEQUENCES = 10_000


def _present(value: Any) -> Any:
    return None if value is MISSING else value


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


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
    """Watches and reads verified ``<team>.task.*`` entries in ``UA1_TEAM_VIEW_<team>``."""

    def __init__(
        self,
        team: str,
        *,
        records_fn: Optional[Callable[[], Optional[StateRecords]]] = None,
        trust_fn: Optional[Callable[[], Any]] = None,
        fetch_trust_fn: Optional[Callable[[bytes], Awaitable[bool]]] = None,
        clock: Callable[[], datetime] = _utc_now,
        max_inactive_sequences: int = _DEFAULT_MAX_INACTIVE_SEQUENCES,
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
        self._logger = logger
        self._host: Optional[Any] = None
        self._by_key: dict[str, VerifiedTeamViewTask] = {}
        self._by_task_id: dict[str, VerifiedTeamViewTask] = {}
        # Monotonic sequence tracking per (key, writer_runtime) so stale copies never regress state.
        # Active keys in _by_key are always retained; inactive/deleted slots are LRU-bounded (C18)
        # and deleted slots carry a tombstone rejecting <= prev_seq to prevent resurrection (C19).
        self._sequences: dict[tuple[str, str], tuple[int, str]] = {}
        self._key_writers: dict[str, set[str]] = {}
        self._inactive_slots: OrderedDict[tuple[str, str], bool] = OrderedDict()
        self._delete_generations: OrderedDict[str, int] = OrderedDict()
        self._cache_generation: int = 0
        self._key_cache_generations: dict[str, int] = {}
        self.ready = asyncio.Event()
        self.running = False

    def bind_host(self, host: Any) -> None:
        """Attach a joined ``MessageHost`` so direct ``read_report`` lookups work immediately."""

        self._host = host

    @property
    def is_connected(self) -> bool:
        """Whether this reader is backed by a live ``StateRecords`` source (watch or direct ``read_report``)."""

        return self._active_records() is not None or self.running or self.ready.is_set()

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

    def cached_task(self, task_id: str) -> Optional[VerifiedTeamViewTask]:
        """Return the currently cached verified entry for ``task_id`` without network I/O."""

        return self._by_task_id.get(task_id) if task_id else None

    def _mark_inactive_slot(self, slot: tuple[str, str], *, deleted: bool) -> None:
        """Move ``slot`` into the bounded inactive LRU (with optional deleted tombstone, C18/C19)."""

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
        gen = self._delete_generations.get(key, 0) + 1
        self._delete_generations[key] = gen
        self._delete_generations.move_to_end(key)
        while len(self._delete_generations) > self._max_inactive_sequences:
            self._delete_generations.popitem(last=False)
        removed = self._by_key.pop(key, None)
        self._key_cache_generations.pop(key, None)
        if removed is not None and self._by_task_id.get(removed.task_id) == removed:
            self._by_task_id.pop(removed.task_id, None)
        for writer_runtime in tuple(self._key_writers.get(key, ())):
            self._mark_inactive_slot((key, writer_runtime), deleted=True)

    def _evict_unseen_cached_key_on_catchup(self, key: str) -> None:
        """Evict a pre-watch cached key not seen during initial catch-up without tombstoning (F9).

        Only genuine KV delete events (``raw is None`` or ``read_report`` returning ``None``)
        record a deleted tombstone in ``_inactive_slots``. Catch-up eviction must leave live
        watch events and direct refreshes at the same sequence acceptable.
        """

        removed = self._by_key.pop(key, None)
        self._key_cache_generations.pop(key, None)
        if removed is not None and self._by_task_id.get(removed.task_id) == removed:
            self._by_task_id.pop(removed.task_id, None)
        for writer_runtime in tuple(self._key_writers.get(key, ())):
            self._mark_inactive_slot((key, writer_runtime), deleted=False)

    def _accept_verified(self, key: str, verified: VerifiedRecord) -> Optional[VerifiedTeamViewTask]:
        task = _to_verified_task(self.team, key, verified)
        if task is None:
            return None
        slot = (key, task.writer_runtime)
        prev = self._sequences.get(slot)
        was_deleted = self._inactive_slots.get(slot, False)
        if prev is not None:
            prev_seq, prev_digest = prev
            if task.sequence < prev_seq or (
                task.sequence == prev_seq and (verified.digest != prev_digest or was_deleted)
            ):
                raise FrameRefused(
                    "replayed",
                    "an older team_view task record or conflicting content for its sequence",
                    at="/sequence",
                )
        self._sequences[slot] = (task.sequence, verified.digest)
        self._key_writers.setdefault(key, set()).add(task.writer_runtime)
        self._inactive_slots.pop(slot, None)
        previous = self._by_key.get(key)
        if previous is not None:
            if previous.task_id != task.task_id and self._by_task_id.get(previous.task_id) == previous:
                self._by_task_id.pop(previous.task_id, None)
            if previous.writer_runtime != task.writer_runtime:
                self._mark_inactive_slot((key, previous.writer_runtime), deleted=False)
        self._by_key[key] = task
        self._by_task_id[task.task_id] = task
        self._cache_generation += 1
        self._key_cache_generations[key] = self._cache_generation
        return task

    async def _verify_and_cache_raw(self, key: str, raw: bytes) -> Optional[VerifiedTeamViewTask]:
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
                    "Gateway refused invalid UA1_TEAM_VIEW task entry. "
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
                    "Gateway refused invalid UA1_TEAM_VIEW task entry after trust fetch. "
                    "event=gateway_team_view_task_refused team=%s key=%s code=%s detail=%s",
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
                "Gateway refused invalid UA1_TEAM_VIEW task entry. "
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
        prefix_filter = f"{self.team}.task.*"
        caught_up = asyncio.Event()
        seen_on_init: set[str] = set()
        watch_start_gen = self._cache_generation
        pre_existing_keys = set(self._by_key)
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
            self.ready.set()

        async def _consume() -> None:
            async for key, raw in records.watch(
                TEAM_VIEW_RECORD,
                prefix_filter,
                team=self.team,
                caught_up=caught_up,
            ):
                if stop.is_set():
                    return
                if not reconciled and caught_up.is_set():
                    _reconcile_caught_up()
                if not reconciled:
                    seen_on_init.add(key)
                if raw is None:
                    self._delete_cached_key(key)
                else:
                    await self._verify_and_cache_raw(key, raw)

        async def _mark_caught_up() -> None:
            await caught_up.wait()
            _reconcile_caught_up()

        consume_task = asyncio.create_task(_consume(), name=f"gateway_team_view_tasks_watch_{self.team}")
        caught_up_task = asyncio.create_task(_mark_caught_up(), name=f"gateway_team_view_tasks_init_{self.team}")
        stop_task = asyncio.create_task(stop.wait(), name=f"gateway_team_view_tasks_stop_{self.team}")
        try:
            done, _ = await asyncio.wait(
                {consume_task, stop_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if consume_task in done:
                consume_task.result()
        finally:
            for task in (consume_task, caught_up_task, stop_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(consume_task, caught_up_task, stop_task, return_exceptions=True)

    async def run(self, host: Any, stop: asyncio.Event) -> None:
        """Watch ``UA1_TEAM_VIEW_<team>`` task entries until ``stop``, reconnecting on errors."""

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
                        "Gateway UA1_TEAM_VIEW task watcher stopped unexpectedly; retrying after backoff. "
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
    "VerifiedTeamViewTask",
]

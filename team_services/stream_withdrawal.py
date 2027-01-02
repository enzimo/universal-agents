"""Team-services withdrawal of unclaimed ``task.request`` frames from durable work streams (Decision 53).

Requesters hold no ``$JS.API.STREAM.MSG.DELETE`` grants on protocol 1 work streams.
When ``team_services`` receives ``task.stop`` for an unclaimed task (``queued`` or
``handed_back``), it transitions custody to ``withdrawn`` first (so any racing claim
receives ``custody.moved(reason="withdrawn")``) and then calls
:class:`StreamWithdrawalService` to remove matching ``task.request`` frames by
``task_id`` from the targeted work stream(s) using ``$JS.API.STREAM.MSG.GET``
(narrowed via ``next_by_subj``) and ``$JS.API.STREAM.MSG.DELETE``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT
from custom_messages.wire.partitions import agent_partition
from custom_transport.protocol1.dead_letters import (
    delete_stream_message,
    get_stream_message,
)
from storage.team_custody_repository import TeamTaskCustodyRecord

_LOGGER = logging.getLogger(__name__)

HEADER_KIND = "UA-Kind"
TASK_REQUEST_KIND = "task.request"
DEFAULT_API_TIMEOUT_SECONDS = 5.0
DEFAULT_MAX_SCAN_PER_STREAM = 10_000


@dataclass(frozen=True)
class WithdrawalTarget:
    """One JetStream work stream and narrowed ``next_by_subj`` filter to scan."""

    stream: str
    filter_subject: str


@dataclass(frozen=True)
class StreamWithdrawalResult:
    """Summary of withdrawing matching ``task.request`` frames for one ``task_id``."""

    task_id: str
    deleted_count: int
    scanned_count: int
    deleted_sequences: tuple[tuple[str, int], ...] = ()
    errors: tuple[str, ...] = ()


def _pool_stream(team_id: str) -> str:
    return f"UA1_POOL_WORK_{team_id}"


def _edge_stream(team_id: str) -> str:
    return f"UA1_EDGE_WORK_{team_id}"


def _partition_stream(team_id: str, partition: int) -> str:
    return f"UA1_PART_{team_id}~{partition}"


def _matches_task_request(raw_bytes: bytes, headers: Mapping[str, str], task_id: str) -> bool:
    """Return True iff the stored message is a ``task.request`` frame whose ``body.task_id == task_id``.

    Never raises: a work stream stores what was published before any receiver verifies it. A document
    nested deeper than the parser follows raises ``RecursionError``, which is not a ``ValueError``; it
    used to end the scan of its stream, so a withdrawn request stored after it was never deleted.
    """

    header_kind = headers.get(HEADER_KIND)
    if header_kind is not None and header_kind != TASK_REQUEST_KIND:
        return False
    if not raw_bytes:
        return False
    try:
        frame = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return False
    if not isinstance(frame, Mapping):
        return False
    if frame.get("kind") != TASK_REQUEST_KIND:
        return False
    body = frame.get("body")
    if not isinstance(body, Mapping):
        return False
    return str(body.get("task_id") or "") == task_id


def targets_for_withdrawal(
    team_id: str,
    *,
    partition_count: int,
    target_kind: Optional[str] = None,
    target_id: Optional[str] = None,
    extra_targets: Sequence[tuple[str, str]] = (),
) -> list[WithdrawalTarget]:
    """Build deduplicated narrowed ``(stream, next_by_subj)`` targets for a task withdrawal (C07)."""

    pairs: list[tuple[Optional[str], Optional[str]]] = [(target_kind, target_id), *extra_targets]
    seen: set[WithdrawalTarget] = set()
    ordered: list[WithdrawalTarget] = []

    def _add(stream: str, filter_subject: str) -> None:
        item = WithdrawalTarget(stream=stream, filter_subject=filter_subject)
        if item not in seen:
            seen.add(item)
            ordered.append(item)

    matched_specific = False
    for kind, ident in pairs:
        norm_kind = str(kind or "").strip()
        norm_id = str(ident or "").strip()
        if norm_kind == "pool":
            matched_specific = True
            subj = (
                f"ua.v1.{team_id}.*.work.pool.{norm_id}"
                if norm_id
                else f"ua.v1.{team_id}.*.work.pool.*"
            )
            _add(_pool_stream(team_id), subj)
        elif norm_kind == "agent":
            matched_specific = True
            if norm_id:
                part = agent_partition(team_id, norm_id, partition_count)
                _add(_partition_stream(team_id, part), f"ua.v1.{team_id}.*.work.agent.{norm_id}.{part}")
            else:
                for part in range(partition_count):
                    _add(_partition_stream(team_id, part), f"ua.v1.{team_id}.*.work.agent.*.{part}")
        elif norm_kind == "edge":
            matched_specific = True
            subj = (
                f"ua.v1.{team_id}.*.work.edge.{norm_id}"
                if norm_id
                else f"ua.v1.{team_id}.*.work.edge.*"
            )
            _add(_edge_stream(team_id), subj)

    if not matched_specific:
        _add(_pool_stream(team_id), f"ua.v1.{team_id}.*.work.pool.*")
        for part in range(partition_count):
            _add(_partition_stream(team_id, part), f"ua.v1.{team_id}.*.work.agent.*.{part}")
    return ordered


class StreamWithdrawalService:
    """Deletes unclaimed ``task.request`` frames from work streams via JetStream direct API."""

    def __init__(
        self,
        *,
        team_id: str,
        nc_fn: Callable[[], Any],
        partition_count_fn: Callable[[], int] = lambda: DEFAULT_PARTITION_COUNT,
        api_timeout_seconds: float = DEFAULT_API_TIMEOUT_SECONDS,
        max_scan_per_stream: int = DEFAULT_MAX_SCAN_PER_STREAM,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._nc_fn = nc_fn
        self._partition_count_fn = partition_count_fn
        self._api_timeout_seconds = max(0.5, float(api_timeout_seconds))
        self._max_scan_per_stream = max(1, int(max_scan_per_stream))
        self._logger = logger

    def _targets_for(
        self,
        *,
        record: Optional[TeamTaskCustodyRecord],
        target_kind: Optional[str],
        target_id: Optional[str],
        extra_targets: Sequence[tuple[str, str]],
    ) -> list[WithdrawalTarget]:
        partitions = max(1, int(self._partition_count_fn()))
        effective_kind = target_kind if target_kind is not None else (record.target_kind if record else None)
        effective_id = target_id if target_id is not None else (record.target_id if record else None)
        return targets_for_withdrawal(
            self._team_id,
            partition_count=partitions,
            target_kind=effective_kind,
            target_id=effective_id,
            extra_targets=extra_targets,
        )

    async def withdraw_task(
        self,
        task_id: str,
        *,
        record: Optional[TeamTaskCustodyRecord] = None,
        target_kind: Optional[str] = None,
        target_id: Optional[str] = None,
        extra_targets: Sequence[tuple[str, str]] = (),
    ) -> StreamWithdrawalResult:
        """Scan targeted work streams and delete every ``task.request`` matching ``task_id``."""

        if not task_id:
            return StreamWithdrawalResult(task_id="", deleted_count=0, scanned_count=0)
        nc = self._nc_fn()
        if nc is None:
            return StreamWithdrawalResult(
                task_id=task_id,
                deleted_count=0,
                scanned_count=0,
                errors=("nats_unavailable",),
            )
        targets = self._targets_for(
            record=record,
            target_kind=target_kind,
            target_id=target_id,
            extra_targets=extra_targets,
        )
        deleted_sequences: list[tuple[str, int]] = []
        errors: list[str] = []
        total_scanned = 0

        for target in targets:
            scanned, deleted_here, error = await self._scan_and_delete(nc, target, task_id)
            total_scanned += scanned
            deleted_sequences.extend((target.stream, seq) for seq in deleted_here)
            if error is not None:
                errors.append(error)

        if deleted_sequences:
            self._logger.info(
                "Withdrew unclaimed task.request messages from work stream(s). "
                "event=team_services_task_withdrawn_from_stream team=%s task_id=%s "
                "deleted=%d scanned=%d streams=%s",
                self._team_id,
                task_id,
                len(deleted_sequences),
                total_scanned,
                sorted({stream for stream, _ in deleted_sequences}),
            )
        return StreamWithdrawalResult(
            task_id=task_id,
            deleted_count=len(deleted_sequences),
            scanned_count=total_scanned,
            deleted_sequences=tuple(deleted_sequences),
            errors=tuple(errors),
        )

    async def _scan_and_delete(
        self,
        nc: Any,
        target: WithdrawalTarget,
        task_id: str,
    ) -> tuple[int, list[int], Optional[str]]:
        next_seq = 1
        scanned = 0
        deleted: list[int] = []
        try:
            while scanned < self._max_scan_per_stream:
                msg = await get_stream_message(
                    nc,
                    target.stream,
                    seq=next_seq,
                    next_by_subj=target.filter_subject,
                    timeout=self._api_timeout_seconds,
                )
                if msg is None:
                    break
                scanned += 1
                next_seq = msg.seq + 1
                if not _matches_task_request(msg.data, msg.headers, task_id):
                    continue
                if await delete_stream_message(
                    nc,
                    target.stream,
                    msg.seq,
                    timeout=self._api_timeout_seconds,
                ):
                    deleted.append(msg.seq)
            if scanned >= self._max_scan_per_stream:
                self._logger.warning(
                    "Stream withdrawal hit scan cap before end of stream. "
                    "event=team_services_stream_withdrawal_scan_capped team=%s task_id=%s "
                    "stream=%s filter=%s scanned=%d deleted=%d",
                    self._team_id,
                    task_id,
                    target.stream,
                    target.filter_subject,
                    scanned,
                    len(deleted),
                )
            return scanned, deleted, None
        except Exception as exc:  # noqa: BLE001 - best-effort across remaining streams
            self._logger.warning(
                "Could not withdraw task.request from work stream; custody state remains withdrawn. "
                "event=team_services_stream_withdrawal_failed team=%s task_id=%s stream=%s "
                "filter=%s error=%s",
                self._team_id,
                task_id,
                target.stream,
                target.filter_subject,
                exc,
            )
            return scanned, deleted, f"{target.stream}:{exc}"


__all__ = [
    "DEFAULT_API_TIMEOUT_SECONDS",
    "DEFAULT_MAX_SCAN_PER_STREAM",
    "StreamWithdrawalResult",
    "StreamWithdrawalService",
    "WithdrawalTarget",
    "targets_for_withdrawal",
]

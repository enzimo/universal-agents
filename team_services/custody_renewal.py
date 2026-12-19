"""Team-services custody-window renewal emitter (11A.14).

Sends ``custody.confirmed(reason="renewed")`` (with incremented ``custody_sequence``,
NO authority token, and updated ``access_list`` when the holder's host certificate names
``tools``) for active ``STATE_CLAIMED`` tasks that have NOT moved, in the three situations
defined in ``contracts/messages/v1/README.md`` ("When a window ends"):

1. **Gap recovery:** a verified ``UA1_HOSTS`` record for the holder's host arrives after a
   gap (more than ``window.seconds`` after the previous seen record for a ``host_record``
   window, or after the previous host record expired for a ``reconnection`` window).
2. **Team-services startup:** during ``prepare()``, for every host that currently holds an
   unexpired ``UA1_HOSTS`` record (because ``team_services`` cannot know whether a gap
   occurred while it was stopped).
3. **Proactive reconnection renewal:** for a ``reconnection`` window (5 days), before
   ``ends_at`` while the holder's ``UA1_HOSTS`` record stays current (within
   ``proactive_lead_seconds``, default 24 hours), so an intermittent host that stays online
   never loses its window.

Never renews a task while the holder's host has no current (unexpired) ``UA1_HOSTS`` record
or when the holder's host certificate is revoked.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Optional

from custom_messages.wire.values import parse_timestamp
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from custom_transport.protocol1.state_records import StateRecords
from custom_transport.protocol1.trust_state import PersistentTrustStore
from storage.protocol1_durable_repository import NewDurableOutboxEntry
from storage.team_custody_fsm import STATE_CLAIMED
from storage.team_custody_repository import TeamCustodyRepository, TeamTaskCustodyRecord
from team_services.access_lists import TaskAccessListBuilder, task_access_list_content_digest
from team_services.custody import (
    CONNECTED_CUSTODY_WINDOW_SECONDS,
    custody_window_for_host,
    holder_host_retired,
)

_LOGGER = logging.getLogger(__name__)

# Renew 5-day reconnection windows proactively when <= 24 hours remain while host is live.
DEFAULT_PROACTIVE_RECONNECTION_RENEW_LEAD_SECONDS = 24 * 60 * 60


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


@dataclass(frozen=True)
class ObservedHostLiveness:
    """Last verified ``UA1_HOSTS`` timestamps for one host runtime."""

    issued_at: datetime
    expires_at: datetime


class CustodyWindowRenewalService:
    """Tracks host liveness gaps and emits ``custody.confirmed(reason="renewed")`` (11A.14)."""

    def __init__(
        self,
        *,
        team_id: str,
        custody_repository: TeamCustodyRepository,
        outbox_fn: Callable[[], Optional[Protocol1DurableOutbox]],
        installation_fn: Callable[[], Optional[str]],
        trust_fn: Callable[[], Optional[PersistentTrustStore]],
        records_fn: Callable[[], Optional[StateRecords]],
        access_list_builder: Optional[TaskAccessListBuilder] = None,
        proactive_lead_seconds: int = DEFAULT_PROACTIVE_RECONNECTION_RENEW_LEAD_SECONDS,
        clock: Optional[Callable[[], datetime]] = None,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._repository = custody_repository
        self._outbox_fn = outbox_fn
        self._installation_fn = installation_fn
        self._trust_fn = trust_fn
        self._records_fn = records_fn
        self._access_list_builder = access_list_builder
        self._proactive_lead = timedelta(seconds=max(1, int(proactive_lead_seconds)))
        self._clock: Callable[[], datetime] = clock or (lambda: datetime.now(timezone.utc))
        self._logger = logger
        self._observed_hosts: dict[str, ObservedHostLiveness] = {}

    def _host_connection_class(self, runtime_id: str) -> str:
        trust = self._trust_fn()
        installation = self._installation_fn()
        if trust is None or not installation:
            return "connected"
        with trust.lock:
            certs = trust.store.certificates_of_runtime(installation, runtime_id)
            if not certs:
                return "connected"
            return str(getattr(certs[-1], "connection_class", "connected") or "connected")

    def _has_current_host_record(self, runtime_id: str, now: datetime) -> bool:
        obs = self._observed_hosts.get(runtime_id)
        if obs is None:
            return False
        return obs.expires_at > _utc(now)

    async def on_startup_live_host(
        self,
        runtime_id: str,
        *,
        issued_at: datetime,
        expires_at: datetime,
        now: Optional[datetime] = None,
    ) -> int:
        """Record a live host seen at startup and renew all its active claimed tasks."""

        now_utc = _utc(now or self._clock())
        issued_utc = _utc(issued_at)
        expires_utc = _utc(expires_at)
        self._observed_hosts[runtime_id] = ObservedHostLiveness(issued_utc, expires_utc)
        if expires_utc <= now_utc:
            return 0
        return await self._renew_tasks_for_host(
            runtime_id,
            trigger="startup",
            now=now_utc,
            predicate=lambda _row: True,
        )

    async def on_host_record_observed(
        self,
        runtime_id: str,
        *,
        issued_at: datetime,
        expires_at: datetime,
        now: Optional[datetime] = None,
    ) -> int:
        """Process a newly verified ``UA1_HOSTS`` record and renew tasks after a gap or near expiry."""

        now_utc = _utc(now or self._clock())
        issued_utc = _utc(issued_at)
        expires_utc = _utc(expires_at)
        previous = self._observed_hosts.get(runtime_id)
        if previous is None or issued_utc >= previous.issued_at:
            self._observed_hosts[runtime_id] = ObservedHostLiveness(issued_utc, expires_utc)
        if expires_utc <= now_utc:
            return 0

        def _needs_renewal(row: TeamTaskCustodyRecord) -> bool:
            window = row.custody_window or {
                "renewed_by": "host_record",
                "seconds": CONNECTED_CUSTODY_WINDOW_SECONDS,
            }
            if window.get("renewed_by") == "reconnection":
                if previous is not None and issued_utc > previous.expires_at:
                    return True
                raw_ends = window.get("ends_at")
                if isinstance(raw_ends, str) and raw_ends:
                    ends_at = parse_timestamp(raw_ends)
                    if ends_at - now_utc <= self._proactive_lead:
                        return True
                return False
            # host_record window: renew when returning after a gap > window.seconds.
            seconds = int(window.get("seconds") or CONNECTED_CUSTODY_WINDOW_SECONDS)
            if previous is not None and (issued_utc - previous.issued_at) > timedelta(seconds=seconds):
                return True
            return False

        return await self._renew_tasks_for_host(
            runtime_id,
            trigger="host_record_observed",
            now=now_utc,
            predicate=_needs_renewal,
        )

    async def maintain(self) -> int:
        """Proactively renew ``reconnection`` windows nearing expiry while their host is live."""

        now_utc = _utc(self._clock())
        open_rows = await asyncio.to_thread(self._repository.list_open_team_rows, self._team_id)
        renewed = 0
        for row in open_rows:
            if row.state != STATE_CLAIMED or not row.holder_agent_id or not row.holder_runtime_id:
                continue
            window = row.custody_window
            if not isinstance(window, Mapping) or window.get("renewed_by") != "reconnection":
                continue
            raw_ends = window.get("ends_at")
            if not isinstance(raw_ends, str) or not raw_ends:
                continue
            ends_at = parse_timestamp(raw_ends)
            if ends_at - now_utc > self._proactive_lead:
                continue
            if not self._has_current_host_record(row.holder_runtime_id, now_utc):
                continue
            if await self._renew_single_task(row, trigger="proactive_reconnection", now=now_utc):
                renewed += 1
        return renewed

    async def _renew_tasks_for_host(
        self,
        runtime_id: str,
        *,
        trigger: str,
        now: datetime,
        predicate: Callable[[TeamTaskCustodyRecord], bool],
    ) -> int:
        open_rows = await asyncio.to_thread(self._repository.list_open_team_rows, self._team_id)
        renewed = 0
        for row in open_rows:
            if (
                row.state != STATE_CLAIMED
                or row.holder_runtime_id != runtime_id
                or not row.holder_agent_id
            ):
                continue
            if not predicate(row):
                continue
            if await self._renew_single_task(row, trigger=trigger, now=now):
                renewed += 1
        return renewed

    async def _renew_single_task(
        self,
        row: TeamTaskCustodyRecord,
        *,
        trigger: str,
        now: datetime,
    ) -> bool:
        outbox = self._outbox_fn()
        installation = self._installation_fn()
        trust = self._trust_fn()
        records = self._records_fn()
        if outbox is None or not installation or not row.holder_agent_id or not row.holder_runtime_id:
            return False

        # Never renew for a retired (revoked) host.
        if trust is not None:
            if await holder_host_retired(
                row,
                installation=installation,
                records=records,
                trust=trust,
                now=now,
            ):
                return False

        holder_agent_id = row.holder_agent_id
        connection_class = self._host_connection_class(row.holder_runtime_id)
        new_window = custody_window_for_host(connection_class, now)

        needs_access_list = (
            self._access_list_builder is not None
            and self._access_list_builder.host_tools_for_runtime(row.holder_runtime_id) is not None
        )
        preview_access_list: Optional[dict[str, Any]] = None
        access_digest: Optional[str] = None
        if needs_access_list and self._access_list_builder is not None:
            preview_access_list = await asyncio.to_thread(
                self._access_list_builder.build_for_custody_row,
                row,
                sequence=max(1, int(row.access_list_sequence) + 1),
                now=now,
            )
            if preview_access_list is not None:
                access_digest = task_access_list_content_digest(preview_access_list)

        audience = {
            "installation": installation,
            "team": self._team_id,
            "target": "agent",
            "id": holder_agent_id,
        }

        def _build_outbox(updated: TeamTaskCustodyRecord) -> NewDurableOutboxEntry:
            body: dict[str, Any] = {
                "task_id": updated.task_id,
                "custody_token": int(updated.custody_token),
                "sequence": int(updated.custody_sequence),
                "reason": "renewed",
                "custody_window": dict(new_window),
            }
            if preview_access_list is not None:
                final_list = dict(preview_access_list)
                final_list["sequence"] = max(1, int(updated.access_list_sequence))
                body["access_list"] = final_list
            return outbox.prepare_entry(
                kind="custody.confirmed",
                team=self._team_id,
                body=body,
                audience=dict(audience),
                # Per contract: renewed carries NO authority token so renewal works after token expiry.
                authority=None,
                correlation={
                    "task_id": updated.task_id,
                    "holder": holder_agent_id,
                    "reason": "renewed",
                    "trigger": trigger,
                },
            )

        committed = await asyncio.to_thread(
            self._repository.commit_custody_confirmation_update,
            team_id=self._team_id,
            task_id=row.task_id,
            expected_holder_agent_id=holder_agent_id,
            expected_custody_token=int(row.custody_token),
            new_custody_window=new_window,
            bump_access_list_sequence=preview_access_list is not None,
            access_list_digest=access_digest,
            now=now,
            build_confirmed_outbox=_build_outbox,
        )
        if committed is None:
            return False
        updated_row, entry = committed
        try:
            await outbox.publish_entry(entry.message_id)
        except Exception:
            self._logger.warning(
                "Could not immediately publish renewed custody.confirmed; outbox upkeep will retry. "
                "event=team_custody_renewed_publish_deferred team=%s task_id=%s holder=%s trigger=%s",
                self._team_id,
                updated_row.task_id,
                holder_agent_id,
                trigger,
                exc_info=True,
            )
        self._logger.info(
            "Renewed task custody window. event=team_custody_window_renewed "
            "team=%s task_id=%s holder=%s runtime=%s sequence=%d trigger=%s",
            self._team_id,
            updated_row.task_id,
            holder_agent_id,
            row.holder_runtime_id,
            updated_row.custody_sequence,
            trigger,
        )
        return True


__all__ = [
    "CustodyWindowRenewalService",
    "DEFAULT_PROACTIVE_RECONNECTION_RENEW_LEAD_SECONDS",
    "ObservedHostLiveness",
]

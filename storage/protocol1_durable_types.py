"""Shared Protocol 1 durable delivery, outbox, and team-service family contracts (DS layer)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Optional, Protocol

from custom_messages.wire.frame import ReplayKey, VerifiedFrame
from storage.protocol1_durable_repository import (
    DurableOutboxEntry,
    NewDurableOutboxEntry,
    Protocol1DurableOutboxRepository,
)
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus

DeliveryRefusalReason = Literal[
    "edge_not_allowed",
    "not_holder",
    "stale_custody",
    "task_unknown",
    "task_closed",
]

Handler = Callable[[VerifiedFrame], Awaitable[dict[str, Any]]]
Upkeep = Callable[[], Awaitable[None]]
BackgroundRunner = Callable[[asyncio.Event], Coroutine[Any, Any, None]]


@dataclass(frozen=True)
class OperationFamily:
    """One family of people's commands: its handlers, the kinds that run side by side, and its upkeep."""

    handlers: Mapping[str, Handler]
    side_by_side: frozenset[str] = field(default_factory=frozenset)
    upkeep: Optional[Upkeep] = None
    # Called by the process after requests drain, before its connection closes.
    close: Optional[Callable[[], None]] = None
    # Called by the process after acquiring the team lock and before serving svc.team.
    prepare: Optional[Upkeep] = None
    # Long-running background task started once serving and cancelled immediately on LockLost or stop.
    run: Optional[BackgroundRunner] = None
    # Which protocol 1 service address serves these handlers ("svc.team" or "svc.scheduler").
    address: str = "svc.team"


class DeliveryRefused(Exception):
    """Semantic/application delivery refusal raised by a handler to emit ``delivery.refused``."""

    def __init__(
        self,
        reason: DeliveryRefusalReason,
        *,
        task_id: Optional[str] = None,
        current_custody_token: Optional[int] = None,
        reply_edge: Optional[str] = None,
        detail: str = "",
        notify_team_services: bool = False,
    ) -> None:
        super().__init__(detail or reason)
        self.reason: DeliveryRefusalReason = reason
        self.task_id = task_id
        self.current_custody_token = current_custody_token
        self.reply_edge = reply_edge
        self.detail = detail
        self.notify_team_services = bool(notify_team_services)


class DeferDelivery(Exception):
    """Typed short-delay NAK raised by a handler when a prerequisite has not yet committed."""

    def __init__(
        self,
        delay_seconds: float = 0.25,
        *,
        reason: str = "",
        progressive: bool = True,
        max_delay_seconds: float = 30.0,
    ) -> None:
        super().__init__(reason or f"defer delivery {delay_seconds}s")
        self.delay_seconds = max(0.01, float(delay_seconds))
        self.reason = reason
        self.progressive = bool(progressive)
        self.max_delay_seconds = max(self.delay_seconds, float(max_delay_seconds))

    def delay_for_delivery(self, delivered: Optional[int]) -> float:
        """Compute the NAK delay for attempt ``delivered`` (1-indexed), scaling exponentially when enabled (F12)."""

        if not self.progressive or delivered is None or delivered <= 1:
            return self.delay_seconds
        exponent = min(16, int(delivered) - 1)
        return min(self.max_delay_seconds, self.delay_seconds * (2.0**exponent))


@dataclass(frozen=True)
class DurableDelivery:
    """One verified durable frame handed to a domain handler along with its ``ReplayAdmission``."""

    verified: VerifiedFrame
    admission: ReplayAdmission
    message: Any
    stored_at: datetime
    arrived_on: str


DurableHandler = Callable[[DurableDelivery], Awaitable[ReplayStatus]]


@dataclass(frozen=True)
class IdempotentOutboxEntry:
    """Frame parameters returned lazily by ``publish_or_enqueue_idempotent`` only when signing is needed."""

    team: str
    body: Mapping[str, Any]
    audience: Mapping[str, Any]
    agent: Optional[str] = None
    authority: Optional[Mapping[str, Any]] = None
    copy_authority: Optional[Mapping[str, Any]] = None
    lifetime_seconds: Optional[int] = None
    correlation: Optional[Mapping[str, Any]] = None
    traceparent: Optional[str] = None
    tracestate: Optional[str] = None


class DurableOutboxHandle(Protocol):
    """Narrow handle over ``protocol1_durable.durable_outbox.Protocol1DurableOutbox`` used by domain services."""

    @property
    def owner_scope(self) -> str: ...

    @property
    def partitions(self) -> Optional[int]: ...

    @property
    def repository(self) -> Protocol1DurableOutboxRepository: ...

    def prepare_entry(
        self,
        *,
        kind: str,
        team: str,
        body: Mapping[str, Any],
        audience: Mapping[str, Any],
        agent: Optional[str] = None,
        authority: Optional[Mapping[str, Any]] = None,
        copy_authority: Optional[Mapping[str, Any]] = None,
        lifetime_seconds: Optional[int] = None,
        issued_at: Optional[datetime] = None,
        correlation: Optional[Mapping[str, Any]] = None,
        traceparent: Optional[str] = None,
        tracestate: Optional[str] = None,
    ) -> NewDurableOutboxEntry: ...

    def get_entry(self, message_id: str) -> Optional[DurableOutboxEntry]: ...

    def signal_wakeup(self) -> None: ...

    async def publish_entry(
        self,
        message_id: str,
        *,
        wait_if_in_flight: bool = True,
    ) -> Any: ...

    async def enqueue_and_publish_with_replay_ledger(
        self,
        *,
        replay_ledger: Protocol1ReplayLedger,
        replay_admission: ReplayAdmission,
        kind: str,
        team: str,
        body: Mapping[str, Any],
        audience: Mapping[str, Any],
        agent: Optional[str] = None,
        authority: Optional[Mapping[str, Any]] = None,
        copy_authority: Optional[Mapping[str, Any]] = None,
        lifetime_seconds: Optional[int] = None,
        correlation: Optional[Mapping[str, Any]] = None,
        traceparent: Optional[str] = None,
        tracestate: Optional[str] = None,
        delay_publish_until_utc: Optional[datetime] = None,
        replay_lookup: Optional[Callable[[ReplayKey], Optional[str]]] = None,
        extra_entries: Sequence[NewDurableOutboxEntry] = (),
    ) -> tuple[ReplayStatus, Optional[Any]]: ...

    async def publish_or_enqueue_idempotent(
        self,
        *,
        kind: str,
        idempotency_key: str,
        build_entry: Callable[[], Awaitable[IdempotentOutboxEntry] | IdempotentOutboxEntry],
        publish_now: bool = True,
    ) -> Any: ...


__all__ = [
    "BackgroundRunner",
    "DeferDelivery",
    "DeliveryRefusalReason",
    "DeliveryRefused",
    "DurableDelivery",
    "DurableHandler",
    "DurableOutboxHandle",
    "Handler",
    "IdempotentOutboxEntry",
    "OperationFamily",
    "Upkeep",
]

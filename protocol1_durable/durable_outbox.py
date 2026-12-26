"""Persistent protocol 1 durable outbox: sign once at enqueue, copy-before-primary, and retry unchanged.

``contracts/messages/v1/README.md`` ("Task dispatch and retries", "Durable copies",
"Stream sizes", "NATS headers"):

- **Sign once at enqueue:** Every durable frame is validated against its contract schema,
  signed once with the host's current key, checked against ``MAX_FRAME_BYTES`` and
  ``MAX_HEADER_BYTES``, and persisted to ``Protocol1DurableOutboxRepository`` before any
  JetStream publish is attempted.
- **Retry unchanged:** Retries publish the exact saved UTF-8 bytes with the exact saved
  headers (``UA-Kind``, ``UA-Id``, ``Nats-Msg-Id``). Because queued work is verified
  against the certificate valid at issue time ("Trust over time"), retries across
  certificate/session renewals and past NATS's 120 s duplicate window keep the same
  ``(installation, runtime, membership_epoch, message_id)`` and frame digest — recognized
  as a duplicate rather than refused as ``replayed`` or admitted twice. A drainer running
  after a worker process has exited needs no signing key or ``HostIdentity``.
- **Copy-first rule:** For kinds with ``copy_to`` (``task.request``, ``task.result``), a
  separate copy frame for ``team_services`` (its own ``message_id`` and copy
  ``idempotency_key``) is signed and persisted on the same outbox entry and must be
  acknowledged by ``UA1_TEAM_WORK_<team>`` before the primary frame is published.
- **Stream full (10077), transport, and unexpected-error backoff:** Refusals with JetStream
  error ``10077`` (``stream_full``) or transport errors mark the entry ``retry_scheduled``
  with capped exponential backoff (``1s -> 2s -> 5s -> 10s -> 30s -> 60s``), logging each
  backoff transition and a periodic reminder every 10 minutes (with attempt count and age)
  while an entry remains unsent. Unclassified publish errors (for example client-side
  ``ValueError`` or ``TypeError``) are contained per entry: logged at ``ERROR`` with
  ``event=protocol1_outbox_publish_failed`` and backed off with reason ``unexpected_error``
  so one bad entry moves behind newer rows instead of wedging the whole outbox, and expires
  cleanly if the error persists.
- **Expiry handling:** If a frame or its carried authority token expires before JetStream
  accepts it, the outbox never re-signs in place: it marks the entry ``expired``, logs
  ``event=protocol1_outbox_expired`` with identifiers only, and invokes the caller's
  ``on_expired`` failure reporter under the per-entry ``_in_flight`` guard (retrying failed
  reports with capped backoff across restarts).
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Awaitable, Callable, Final, Mapping, Optional, Sequence

from nats.errors import Error as NatsError
from nats.errors import TimeoutError as NatsTimeoutError
from nats.js.errors import APIError, NoStreamResponseError

from custom_messages.wire.frame import (
    DURABLE,
    HEADER_ID,
    HEADER_KIND,
    HEADER_MSG_ID,
    ReplayKey,
    expected_idempotency_key,
    sign_frame,
)
from custom_messages.wire.kinds import KINDS, MAX_FRAME_BYTES, MAX_HEADER_BYTES
from custom_messages.wire.partitions import agent_partition
from custom_messages.wire.values import parse_timestamp
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.ids import new_message_id
from custom_transport.protocol1.live import build_frame, request_subject, utc_now
from custom_transport.send_barrier import before_send
from storage.config import StorageSettings
from storage.protocol1_durable_repository import (
    STATUS_EXPIRED,
    STATUS_PENDING_SIGN,
    STATUS_PUBLISHED,
    STATUS_RETRY_SCHEDULED,
    DurableOutboxEntry,
    NewDurableOutboxEntry,
    OutboxBacklog,
    OutboxStatus,
    Protocol1DurableOutboxRepository,
)
from storage.protocol1_durable_types import IdempotentOutboxEntry
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus

_LOGGER = logging.getLogger(__name__)

# JetStream error code for stream byte, message, or per-subject limit reached (README "Stream sizes").
JS_ERR_STREAM_FULL: Final = 10077
# Capped exponential backoff for retryable durable outbox publishes (plan.md C02).
OUTBOX_BACKOFF_SECONDS: Final[tuple[float, ...]] = (1.0, 2.0, 5.0, 10.0, 30.0, 60.0)
# Periodic reminder interval for an entry that stays unsent past the initial backoff steps (C16).
PERIODIC_WARNING_INTERVAL_SECONDS: Final = 600.0
# W3C Trace Context tracestate length limit (README "NATS headers").
MAX_TRACESTATE_CHARS: Final = 512
DEFAULT_PUBLISH_TIMEOUT_SECONDS: Final = 5.0
DEFAULT_DRAIN_POLL_SECONDS: Final = 1.0

REASON_STREAM_FULL: Final = "stream_full"
REASON_TRANSPORT_ERROR: Final = "transport_error"
REASON_UNEXPECTED_ERROR: Final = "unexpected_error"
REASON_EXPIRED: Final = "expired"
REASON_PENDING_SIGN: Final = "pending_sign"
REASON_PENDING_SIGN_UNRECOVERABLE: Final = "pending_sign_unrecoverable"

ExpiredCallback = Callable[[DurableOutboxEntry], Awaitable[None] | None]
PendingSignUnrecoverableCallback = Callable[
    [DurableOutboxEntry, HostIdentity, Optional[str], datetime], Optional[str]
]


class DurableOutboxError(RuntimeError):
    """Base error for invalid protocol 1 durable outbox inputs or state."""


class DurableFrameTooLarge(DurableOutboxError):
    """Signed frame exceeds the contract's ``MAX_FRAME_BYTES`` limit."""


class DurableHeadersTooLarge(DurableOutboxError):
    """Encoded NATS header block exceeds the contract's ``MAX_HEADER_BYTES`` limit."""


@dataclass(frozen=True)
class SignedDurableFrame:
    """One signed protocol 1 durable frame ready to persist and publish unchanged."""

    message_id: str
    kind: str
    subject: str
    headers: dict[str, str]
    frame_text: str
    idempotency_key: str
    issued_at_utc: datetime
    expires_at_utc: datetime
    authority_expires_at_utc: Optional[datetime]

    @property
    def frame_bytes(self) -> bytes:
        return self.frame_text.encode("utf-8")


@dataclass(frozen=True)
class PublishAttemptResult:
    """Outcome of one publish or drain attempt for a durable outbox entry."""

    entry: DurableOutboxEntry
    status: OutboxStatus
    published: bool = False
    expired: bool = False
    reason: Optional[str] = None


@dataclass
class _InFlightSlot:
    """Cross-thread synchronization slot for one in-flight outbox entry (F7 / CON-2)."""

    done: threading.Event = field(default_factory=threading.Event)
    loop: Optional[asyncio.AbstractEventLoop] = None
    async_done: Optional[asyncio.Event] = None
    result: Optional[PublishAttemptResult] = None


def nats_header_block_bytes(headers: Mapping[str, str]) -> int:
    """Exact byte length of ``headers`` in NATS's ``NATS/1.0`` wire header format."""

    total = len(b"NATS/1.0\r\n") + len(b"\r\n")
    for key, value in headers.items():
        total += len(f"{key}:{value}\r\n".encode("utf-8"))
    return total


def durable_headers(
    frame: Mapping[str, Any],
    *,
    traceparent: Optional[str] = None,
    tracestate: Optional[str] = None,
) -> dict[str, str]:
    """Build and size-check NATS headers for a durable protocol 1 frame (README "NATS headers")."""

    headers: dict[str, str] = {
        HEADER_KIND: str(frame["kind"]),
        HEADER_ID: str(frame["message_id"]),
        HEADER_MSG_ID: str(frame["idempotency_key"]),
    }
    if traceparent:
        headers["traceparent"] = str(traceparent)
    if tracestate:
        if len(tracestate) > MAX_TRACESTATE_CHARS:
            raise DurableHeadersTooLarge(
                f"tracestate length {len(tracestate)} exceeds maximum {MAX_TRACESTATE_CHARS} characters"
            )
        headers["tracestate"] = str(tracestate)
    size = nats_header_block_bytes(headers)
    if size > MAX_HEADER_BYTES:
        raise DurableHeadersTooLarge(
            f"Headers for {frame['kind']} ({frame['message_id']}) take {size} bytes, exceeding {MAX_HEADER_BYTES}"
        )
    return headers


def stream_name_for_subject(subject: str, *, partitions: Optional[int] = None) -> str:
    """Best-effort protocol 1 stream name for structured logs and expiry diagnostics."""

    tokens = subject.split(".")
    # Standard team subject: ua.v1.<team>.<sender>.work.<target>[.<id>]
    if len(tokens) < 6 or tokens[0] != "ua" or tokens[1] != "v1" or tokens[4] != "work":
        return subject
    team = tokens[2]
    route = tokens[5]
    if route == "edge":
        return f"UA1_EDGE_WORK_{team}"
    if route == "team":
        return f"UA1_TEAM_WORK_{team}"
    if route == "pool":
        return f"UA1_POOL_WORK_{team}"
    if route in {"agent", "control"} and len(tokens) >= 7:
        if partitions is not None:
            return f"UA1_PART_{team}~{agent_partition(team, tokens[6], partitions)}"
        return f"UA1_PART_{team}"
    return subject


def _extract_task_ids(body: Mapping[str, Any]) -> tuple[Optional[str], Optional[str]]:
    task_id = body.get("task_id")
    root_task_id = body.get("root_task_id")
    work = body.get("work")
    if root_task_id is None and isinstance(work, Mapping):
        root_task_id = work.get("root_task_id")
    task_str = str(task_id) if isinstance(task_id, str) and task_id else None
    root_str = str(root_task_id) if isinstance(root_task_id, str) and root_task_id else None
    return task_str, root_str


def _authority_expiry(authority: Optional[Mapping[str, Any]]) -> Optional[datetime]:
    if not isinstance(authority, Mapping):
        return None
    raw = authority.get("expires_at")
    if not isinstance(raw, str) or not raw:
        return None
    return parse_timestamp(raw)


def sign_durable_frame(
    *,
    identity: HostIdentity,
    kind: str,
    team: str,
    body: Mapping[str, Any],
    audience: Mapping[str, Any],
    issued_at: datetime,
    agent: Optional[str] = None,
    authority: Optional[Mapping[str, Any]] = None,
    causation_id: Optional[str] = None,
    lifetime_seconds: Optional[int] = None,
    traceparent: Optional[str] = None,
    tracestate: Optional[str] = None,
    message_id: Optional[str] = None,
) -> SignedDurableFrame:
    """Validate, build, sign once, and size-check one protocol 1 durable frame."""

    spec = KINDS.get(kind)
    if spec is None or spec.delivery_class != DURABLE:
        raise DurableOutboxError(f"{kind!r} is not a durable protocol 1 message kind")
    subject = request_subject(kind, audience, identity.runtime)
    unsigned = build_frame(
        kind,
        body,
        audience,
        issuer=identity.issuer(team, agent=agent),
        issued=issued_at,
        subject=subject,
        authority=authority,
        causation_id=causation_id,
        lifetime_seconds=lifetime_seconds,
        message_id=message_id,
    )
    signed = sign_frame(unsigned, identity.keys.application_key)
    frame_text = json.dumps(signed, separators=(",", ":"), ensure_ascii=False)
    frame_bytes = frame_text.encode("utf-8")
    if len(frame_bytes) > MAX_FRAME_BYTES:
        raise DurableFrameTooLarge(
            f"Signed {kind} frame ({signed['message_id']}) is {len(frame_bytes)} bytes, exceeding {MAX_FRAME_BYTES}"
        )
    headers = durable_headers(signed, traceparent=traceparent, tracestate=tracestate)
    return SignedDurableFrame(
        message_id=str(signed["message_id"]),
        kind=kind,
        subject=subject,
        headers=headers,
        frame_text=frame_text,
        idempotency_key=str(signed["idempotency_key"]),
        issued_at_utc=parse_timestamp(str(signed["issued_at"])),
        expires_at_utc=parse_timestamp(str(signed["expires_at"])),
        authority_expires_at_utc=_authority_expiry(authority),
    )


def backoff_seconds_for_attempt(attempt_count: int) -> float:
    """Return the capped backoff delay for 1-based ``attempt_count``."""

    index = max(0, min(int(attempt_count) - 1, len(OUTBOX_BACKOFF_SECONDS) - 1))
    return OUTBOX_BACKOFF_SECONDS[index]


def _classify_publish_error(exc: BaseException) -> Optional[str]:
    if isinstance(exc, APIError) and exc.err_code == JS_ERR_STREAM_FULL:
        return REASON_STREAM_FULL
    if isinstance(exc, (NoStreamResponseError, NatsTimeoutError, APIError, NatsError, ConnectionError, OSError)):
        return REASON_TRANSPORT_ERROR
    return None


def _effective_expiry(
    primary: SignedDurableFrame,
    copy_frame: Optional[SignedDurableFrame],
) -> tuple[datetime, Optional[datetime]]:
    candidates = [primary.expires_at_utc]
    authority_expiries: list[datetime] = []
    if primary.authority_expires_at_utc is not None:
        candidates.append(primary.authority_expires_at_utc)
        authority_expiries.append(primary.authority_expires_at_utc)
    if copy_frame is not None:
        candidates.append(copy_frame.expires_at_utc)
        if copy_frame.authority_expires_at_utc is not None:
            candidates.append(copy_frame.authority_expires_at_utc)
            authority_expiries.append(copy_frame.authority_expires_at_utc)
    return min(candidates), (min(authority_expiries) if authority_expiries else None)


def jetstream_for_host(host: Any) -> Any:
    """Return the JetStream context for a joined ``MessageHost`` inside the protocol 1 transport boundary."""

    return host.nc.jetstream()


class Protocol1DurableOutbox:
    """Sign-once persistent durable outbox with copy-before-primary publishing and background draining.

    ``identity_provider`` may be ``None`` when running a drain-only instance (for example after
    a worker process has ended): draining only publishes already-signed bytes from storage.
    """

    def __init__(
        self,
        repository: Protocol1DurableOutboxRepository,
        js: Any,
        *,
        owner_scope: str,
        identity_provider: Optional[Callable[[], HostIdentity]] = None,
        can_sign: Optional[Callable[[HostIdentity, str, Optional[str], datetime], bool]] = None,
        pending_sign_unrecoverable: Optional[PendingSignUnrecoverableCallback] = None,
        clock: Callable[[], datetime] = utc_now,
        on_expired: Optional[ExpiredCallback] = None,
        partitions: Optional[int] = None,
        publish_timeout_seconds: float = DEFAULT_PUBLISH_TIMEOUT_SECONDS,
        periodic_warning_interval_seconds: float = PERIODIC_WARNING_INTERVAL_SECONDS,
        run_on_js_loop: Optional[Callable[[Awaitable[Any]], Awaitable[Any]]] = None,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        if not owner_scope or not owner_scope.strip():
            raise ValueError("owner_scope must be a non-empty string")
        self._repo = repository
        self._js = js
        self.owner_scope = owner_scope
        self._identity_provider = identity_provider
        self._can_sign = can_sign
        self._pending_sign_unrecoverable = pending_sign_unrecoverable
        self._clock = clock
        self._on_expired = on_expired
        self._partitions = partitions
        self._publish_timeout_seconds = float(publish_timeout_seconds)
        self._periodic_warning_interval_seconds = max(1.0, float(periodic_warning_interval_seconds))
        self._run_on_js_loop = run_on_js_loop
        self._logger = logger
        self._in_flight_lock = threading.Lock()
        self._in_flight: dict[str, _InFlightSlot] = {}
        self._wakeup = asyncio.Event()
        self._drainer_loop: Optional[asyncio.AbstractEventLoop] = None
        self._pending_unsigned_generation: int = 0

    @property
    def repository(self) -> Protocol1DurableOutboxRepository:
        """Underlying persistent outbox repository."""

        return self._repo

    @property
    def partitions(self) -> Optional[int]:
        """Configured installation partition count, if known."""

        return self._partitions

    def get_entry(self, message_id: str) -> Optional[DurableOutboxEntry]:
        """Load one persisted outbox entry by primary ``message_id``."""

        return self._repo.get(message_id)

    def _is_in_flight(self, message_id: str) -> bool:
        with self._in_flight_lock:
            return message_id in self._in_flight

    def _claim_in_flight(self, message_id: str) -> tuple[bool, _InFlightSlot]:
        try:
            running_loop: Optional[asyncio.AbstractEventLoop] = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        with self._in_flight_lock:
            existing = self._in_flight.get(message_id)
            if existing is not None:
                return False, existing
            slot = _InFlightSlot(
                loop=running_loop,
                async_done=asyncio.Event() if running_loop is not None else None,
            )
            self._in_flight[message_id] = slot
            return True, slot

    def _release_in_flight(
        self,
        message_id: str,
        slot: _InFlightSlot,
        *,
        result: Optional[PublishAttemptResult] = None,
    ) -> None:
        with self._in_flight_lock:
            if result is not None:
                slot.result = result
            if self._in_flight.get(message_id) is slot:
                self._in_flight.pop(message_id, None)
            slot.done.set()
            if slot.async_done is not None and slot.loop is not None and not slot.loop.is_closed():
                try:
                    running = asyncio.get_running_loop()
                except RuntimeError:
                    running = None
                if running is slot.loop:
                    slot.async_done.set()
                else:
                    try:
                        slot.loop.call_soon_threadsafe(slot.async_done.set)
                    except RuntimeError:
                        pass

    async def _wait_for_slot(self, slot: _InFlightSlot) -> None:
        if slot.done.is_set():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not None and running is slot.loop and slot.async_done is not None:
            await slot.async_done.wait()
            return
        await asyncio.to_thread(slot.done.wait)

    async def wait_in_flight(self, *, timeout: float = 5.0) -> None:
        """Wait up to ``timeout`` seconds for currently in-flight publish/expiry attempts to settle (F7)."""

        with self._in_flight_lock:
            slots = list(self._in_flight.values())
        if not slots:
            return
        try:
            await asyncio.wait_for(
                asyncio.gather(*(self._wait_for_slot(slot) for slot in slots), return_exceptions=True),
                timeout=max(0.01, float(timeout)),
            )
        except asyncio.TimeoutError:
            pass

    def _signal_wakeup(self) -> None:
        loop = self._drainer_loop
        if loop is None or loop.is_closed():
            self._wakeup.set()
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            self._wakeup.set()
        else:
            try:
                loop.call_soon_threadsafe(self._wakeup.set)
            except RuntimeError:
                pass

    @classmethod
    def for_draining(
        cls,
        repository: Protocol1DurableOutboxRepository,
        js: Any,
        *,
        owner_scope: str,
        clock: Callable[[], datetime] = utc_now,
        on_expired: Optional[ExpiredCallback] = None,
        partitions: Optional[int] = None,
        publish_timeout_seconds: float = DEFAULT_PUBLISH_TIMEOUT_SECONDS,
        periodic_warning_interval_seconds: float = PERIODIC_WARNING_INTERVAL_SECONDS,
        logger: logging.Logger = _LOGGER,
    ) -> "Protocol1DurableOutbox":
        """Create a drain-only outbox with no signing identity (retries exact saved bytes).

        Because a drain-only outbox holds no ``HostIdentity``, its ``on_expired`` reporter
        must not try to sign and enqueue new frames (such as ``person.notify``) on this
        outbox: it should only record the failed delivery locally (for example in local task
        state) and leave signing a notice to the next process that holds the host's identity.
        """

        return cls(
            repository,
            js,
            owner_scope=owner_scope,
            identity_provider=None,
            clock=clock,
            on_expired=on_expired,
            partitions=partitions,
            publish_timeout_seconds=publish_timeout_seconds,
            periodic_warning_interval_seconds=periodic_warning_interval_seconds,
            logger=logger,
        )

    def pending_backlog(self) -> OutboxBacklog:
        """Current count of unsent entries and oldest unsent timestamp for this ``owner_scope``."""

        return self._repo.pending_backlog(self.owner_scope)

    def _require_identity(self) -> HostIdentity:
        if self._identity_provider is None:
            raise DurableOutboxError("Cannot enqueue new frames on a drain-only outbox with no HostIdentity.")
        return self._identity_provider()

    def shares_storage(self, other: StorageSettings) -> bool:
        """Whether this outbox and ``other`` point to the same SQLite or PostgreSQL store."""

        mine = self._repo.settings
        if mine.postgres_dsn or other.postgres_dsn:
            return bool(mine.postgres_dsn and other.postgres_dsn and mine.postgres_dsn == other.postgres_dsn)
        if not mine.sqlite_path or not other.sqlite_path:
            return False
        return Path(mine.sqlite_path).resolve() == Path(other.sqlite_path).resolve()

    def signal_wakeup(self) -> None:
        """Wake the background drainer after an entry was inserted in a caller's transaction."""

        self._signal_wakeup()

    def notify_identity_renewed(self) -> int:
        """Make ``pending_sign`` rows immediately due after host cert/session renewal and wake the drainer (C01)."""

        woken = self._repo.wake_pending_sign(self.owner_scope, now_utc=self._clock())
        self._signal_wakeup()
        return woken

    @property
    def pending_unsigned_generation(self) -> int:
        """Monotonic counter incremented whenever a pre-join unsigned receipt is persisted (C29)."""

        return self._pending_unsigned_generation

    def save_pending_unsigned_receipt(
        self,
        receipt_id: str,
        payload: Mapping[str, Any],
        *,
        now_utc: Optional[datetime] = None,
    ) -> None:
        """Persist an unsigned delivery receipt for signing once the host joins and wake the drainer (C26, C29)."""

        self._repo.save_pending_unsigned_receipt(
            self.owner_scope,
            receipt_id,
            payload,
            now_utc=now_utc if now_utc is not None else self._clock(),
        )
        self._pending_unsigned_generation += 1
        self._signal_wakeup()

    def list_pending_unsigned_receipts(self, *, limit: int = 100) -> list[tuple[str, dict[str, Any]]]:
        """Return up to ``limit`` persisted pre-join unsigned receipts for this outbox's owner scope (C26, C29)."""

        return self._repo.list_pending_unsigned_receipts(self.owner_scope, limit=limit)

    def delete_pending_unsigned_receipt(self, receipt_id: str) -> None:
        """Remove a persisted pre-join unsigned receipt after it has been signed and enqueued (C26, C29)."""

        self._repo.delete_pending_unsigned_receipt(self.owner_scope, receipt_id)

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
    ) -> NewDurableOutboxEntry:
        """Sign primary (and durable copy when ``copy_to`` applies) without persisting yet."""

        return self._prepare_entry(
            kind=kind,
            team=team,
            body=body,
            audience=audience,
            agent=agent,
            authority=authority,
            copy_authority=copy_authority,
            lifetime_seconds=lifetime_seconds,
            issued_at=issued_at,
            correlation=correlation,
            traceparent=traceparent,
            tracestate=tracestate,
        )

    def _identity_covers(
        self,
        identity: HostIdentity,
        *,
        team: str,
        agent: Optional[str],
        moment: datetime,
    ) -> bool:
        if self._can_sign is not None:
            return bool(self._can_sign(identity, team, agent, moment))
        return identity.can_sign_at(team=team, agent=agent, moment=moment)

    def _prepare_pending_sign_entry(
        self,
        *,
        identity: HostIdentity,
        kind: str,
        team: str,
        body: Mapping[str, Any],
        audience: Mapping[str, Any],
        now: datetime,
        agent: Optional[str],
        authority: Optional[Mapping[str, Any]],
        copy_authority: Optional[Mapping[str, Any]],
        lifetime_seconds: Optional[int],
        correlation: Optional[Mapping[str, Any]],
        traceparent: Optional[str],
        tracestate: Optional[str],
        next_attempt_at_utc: Optional[datetime],
    ) -> NewDurableOutboxEntry:
        """Persist an unsigned ``pending_sign`` entry with fixed ids until cert/session renewal (Lead ruling C01)."""

        spec = KINDS.get(kind)
        if spec is None or spec.delivery_class != DURABLE:
            raise DurableOutboxError(f"{kind!r} is not a durable protocol 1 message kind")
        assert spec.body_model is not None
        body_copy = dict(body)
        spec.body_model.validate_python(body_copy)
        audience_copy = dict(audience)
        primary_subject = request_subject(kind, audience_copy, identity.runtime)
        primary_msg_id = new_message_id(int(now.timestamp() * 1000))
        stable_issuer: dict[str, Any] = {
            "installation": identity.installation,
            "team": team,
            "runtime": identity.runtime,
        }
        if agent is not None:
            stable_issuer["agent"] = agent
        primary_idem = expected_idempotency_key(
            {
                "kind": kind,
                "message_id": primary_msg_id,
                "issuer": stable_issuer,
                "audience": audience_copy,
                "body": body_copy,
            },
            spec,
            False,
            None,
        )
        durable_headers(
            {
                "kind": kind,
                "message_id": primary_msg_id,
                "idempotency_key": primary_idem,
            },
            traceparent=traceparent,
            tracestate=tracestate,
        )
        lifetime = min(lifetime_seconds or spec.expiry_seconds, spec.expiry_seconds)
        expires_at = now + timedelta(seconds=lifetime)
        auth_expiries: list[datetime] = []
        primary_auth_exp = _authority_expiry(authority)
        if primary_auth_exp is not None:
            auth_expiries.append(primary_auth_exp)
        effective_copy_auth = copy_authority if copy_authority is not None else authority
        copy_msg_id: Optional[str] = None
        copy_subject: Optional[str] = None
        copy_idem: Optional[str] = None
        if spec.copies and str(audience_copy.get("target")) not in spec.copies:
            if len(spec.copies) != 1 or spec.copies[0] != "team_services":
                raise DurableOutboxError(f"Unsupported copy_to targets {spec.copies!r} for kind {kind!r}")
            copy_audience = {
                "installation": str(audience_copy.get("installation", identity.installation)),
                "team": team,
                "target": "team_services",
                "id": team,
            }
            copy_subject = request_subject(kind, copy_audience, identity.runtime)
            copy_msg_id = new_message_id(int(now.timestamp() * 1000))
            copy_idem = expected_idempotency_key(
                {
                    "kind": kind,
                    "message_id": copy_msg_id,
                    "causation_id": primary_msg_id,
                    "issuer": stable_issuer,
                    "audience": copy_audience,
                    "body": body_copy,
                },
                spec,
                False,
                None,
            )
            durable_headers(
                {
                    "kind": kind,
                    "message_id": copy_msg_id,
                    "idempotency_key": copy_idem,
                },
                traceparent=traceparent,
                tracestate=tracestate,
            )
            copy_auth_exp = _authority_expiry(effective_copy_auth)
            if copy_auth_exp is not None:
                auth_expiries.append(copy_auth_exp)
        auth_expiry = min(auth_expiries) if auth_expiries else None
        effective_expiry = min(expires_at, auth_expiry) if auth_expiry is not None else expires_at
        task_id, root_task_id = _extract_task_ids(body_copy)
        pending_payload: dict[str, Any] = {
            "body": body_copy,
            "audience": audience_copy,
            "agent": agent,
            "authority": dict(authority) if isinstance(authority, Mapping) else None,
            "copy_authority": dict(copy_authority) if isinstance(copy_authority, Mapping) else None,
            "lifetime_seconds": lifetime_seconds,
            "traceparent": traceparent,
            "tracestate": tracestate,
        }
        return NewDurableOutboxEntry(
            message_id=primary_msg_id,
            owner_scope=self.owner_scope,
            team_id=team,
            kind=kind,
            task_id=task_id,
            root_task_id=root_task_id,
            correlation=dict(correlation or {}),
            primary_subject=primary_subject,
            primary_headers={},
            primary_frame_text="",
            primary_idempotency_key=primary_idem,
            created_at_utc=now,
            expires_at_utc=expires_at,
            authority_expires_at_utc=auth_expiry,
            effective_expires_at_utc=effective_expiry,
            copy_message_id=copy_msg_id,
            copy_subject=copy_subject,
            copy_headers=None,
            copy_frame_text=None,
            copy_idempotency_key=copy_idem,
            next_attempt_at_utc=next_attempt_at_utc,
            status=STATUS_PENDING_SIGN,
            pending_sign_payload=pending_payload,
        )

    def _prepare_entry(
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
        next_attempt_at_utc: Optional[datetime] = None,
    ) -> NewDurableOutboxEntry:
        identity = self._require_identity()
        now = issued_at if issued_at is not None else self._clock()
        if not self._identity_covers(identity, team=team, agent=agent, moment=now):
            return self._prepare_pending_sign_entry(
                identity=identity,
                kind=kind,
                team=team,
                body=body,
                audience=audience,
                now=now,
                agent=agent,
                authority=authority,
                copy_authority=copy_authority,
                lifetime_seconds=lifetime_seconds,
                correlation=correlation,
                traceparent=traceparent,
                tracestate=tracestate,
                next_attempt_at_utc=next_attempt_at_utc,
            )
        primary = sign_durable_frame(
            identity=identity,
            kind=kind,
            team=team,
            body=body,
            audience=audience,
            issued_at=now,
            agent=agent,
            authority=authority,
            lifetime_seconds=lifetime_seconds,
            traceparent=traceparent,
            tracestate=tracestate,
        )
        copy_frame = self._build_copy_frame(
            identity=identity,
            kind=kind,
            team=team,
            body=body,
            primary_audience=audience,
            primary_message_id=primary.message_id,
            issued_at=now,
            agent=agent,
            authority=copy_authority if copy_authority is not None else authority,
            lifetime_seconds=lifetime_seconds,
            traceparent=traceparent,
            tracestate=tracestate,
        )
        effective_expiry, auth_expiry = _effective_expiry(primary, copy_frame)
        task_id, root_task_id = _extract_task_ids(body)
        return NewDurableOutboxEntry(
            message_id=primary.message_id,
            owner_scope=self.owner_scope,
            team_id=team,
            kind=kind,
            task_id=task_id,
            root_task_id=root_task_id,
            correlation=dict(correlation or {}),
            primary_subject=primary.subject,
            primary_headers=primary.headers,
            primary_frame_text=primary.frame_text,
            primary_idempotency_key=primary.idempotency_key,
            created_at_utc=now,
            expires_at_utc=primary.expires_at_utc,
            authority_expires_at_utc=auth_expiry,
            effective_expires_at_utc=effective_expiry,
            copy_message_id=None if copy_frame is None else copy_frame.message_id,
            copy_subject=None if copy_frame is None else copy_frame.subject,
            copy_headers=None if copy_frame is None else copy_frame.headers,
            copy_frame_text=None if copy_frame is None else copy_frame.frame_text,
            copy_idempotency_key=None if copy_frame is None else copy_frame.idempotency_key,
            next_attempt_at_utc=next_attempt_at_utc,
        )

    def _enqueue_entry(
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
        correlation: Optional[Mapping[str, Any]] = None,
        traceparent: Optional[str] = None,
        tracestate: Optional[str] = None,
        next_attempt_at_utc: Optional[datetime] = None,
        deduplicate_unsent: bool = False,
        deduplicate_published: bool = False,
        signal_wakeup: bool = True,
    ) -> DurableOutboxEntry:
        new_entry = self._prepare_entry(
            kind=kind,
            team=team,
            body=body,
            audience=audience,
            agent=agent,
            authority=authority,
            copy_authority=copy_authority,
            lifetime_seconds=lifetime_seconds,
            correlation=correlation,
            traceparent=traceparent,
            tracestate=tracestate,
            next_attempt_at_utc=next_attempt_at_utc,
        )
        stored = self._repo.enqueue(
            new_entry,
            deduplicate_unsent=deduplicate_unsent,
            deduplicate_published=deduplicate_published,
        )
        if signal_wakeup:
            self._signal_wakeup()
        return stored

    def enqueue(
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
        correlation: Optional[Mapping[str, Any]] = None,
        traceparent: Optional[str] = None,
        tracestate: Optional[str] = None,
        deduplicate_unsent: bool = False,
    ) -> DurableOutboxEntry:
        """Sign primary (and durable copy when ``copy_to`` applies) once and persist before publishing."""

        return self._enqueue_entry(
            kind=kind,
            team=team,
            body=body,
            audience=audience,
            agent=agent,
            authority=authority,
            copy_authority=copy_authority,
            lifetime_seconds=lifetime_seconds,
            correlation=correlation,
            traceparent=traceparent,
            tracestate=tracestate,
            deduplicate_unsent=deduplicate_unsent,
            signal_wakeup=True,
        )

    def _enqueue_with_replay_entry(
        self,
        *,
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
        next_attempt_at_utc: Optional[datetime] = None,
        signal_wakeup: bool = True,
        extra_entries: Sequence[NewDurableOutboxEntry] = (),
    ) -> tuple[ReplayStatus, Optional[DurableOutboxEntry]]:
        new_entry = self._prepare_entry(
            kind=kind,
            team=team,
            body=body,
            audience=audience,
            agent=agent,
            authority=authority,
            copy_authority=copy_authority,
            lifetime_seconds=lifetime_seconds,
            correlation=correlation,
            traceparent=traceparent,
            tracestate=tracestate,
            next_attempt_at_utc=next_attempt_at_utc,
        )
        status, stored = self._repo.enqueue_with_replay(
            new_entry,
            replay_admission,
            extra_entries=extra_entries,
        )
        if stored is not None and signal_wakeup:
            self._signal_wakeup()
        return status, stored

    def enqueue_with_replay(
        self,
        *,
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
    ) -> tuple[ReplayStatus, Optional[DurableOutboxEntry]]:
        """Atomically record ``replay_admission`` and persist a signed outbox entry in one transaction (C24)."""

        return self._enqueue_with_replay_entry(
            replay_admission=replay_admission,
            kind=kind,
            team=team,
            body=body,
            audience=audience,
            agent=agent,
            authority=authority,
            copy_authority=copy_authority,
            lifetime_seconds=lifetime_seconds,
            correlation=correlation,
            traceparent=traceparent,
            tracestate=tracestate,
            signal_wakeup=True,
        )

    def _build_copy_frame(
        self,
        *,
        identity: HostIdentity,
        kind: str,
        team: str,
        body: Mapping[str, Any],
        primary_audience: Mapping[str, Any],
        primary_message_id: str,
        issued_at: datetime,
        agent: Optional[str],
        authority: Optional[Mapping[str, Any]],
        lifetime_seconds: Optional[int],
        traceparent: Optional[str],
        tracestate: Optional[str],
        copy_message_id: Optional[str] = None,
    ) -> Optional[SignedDurableFrame]:
        spec = KINDS[kind]
        if not spec.copies or str(primary_audience.get("target")) in spec.copies:
            return None
        if len(spec.copies) != 1 or spec.copies[0] != "team_services":
            raise DurableOutboxError(f"Unsupported copy_to targets {spec.copies!r} for kind {kind!r}")
        copy_audience = {
            "installation": str(primary_audience.get("installation", identity.installation)),
            "team": team,
            "target": "team_services",
            "id": team,
        }
        return sign_durable_frame(
            identity=identity,
            kind=kind,
            team=team,
            body=body,
            audience=copy_audience,
            issued_at=issued_at,
            agent=agent,
            authority=authority,
            causation_id=primary_message_id,
            lifetime_seconds=lifetime_seconds,
            traceparent=traceparent,
            tracestate=tracestate,
            message_id=copy_message_id,
        )

    def cancel_unsent_for_task(self, *, team_id: str, kind: str, task_id: str) -> int:
        """Cancel unsent outbox entries for ``(team_id, kind, task_id)`` in this owner scope (F12)."""

        return self._repo.cancel_unsent_for_task(
            self.owner_scope,
            team_id=team_id,
            kind=kind,
            task_id=task_id,
        )

    async def enqueue_and_publish(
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
        correlation: Optional[Mapping[str, Any]] = None,
        traceparent: Optional[str] = None,
        tracestate: Optional[str] = None,
        deduplicate_unsent: bool = False,
    ) -> PublishAttemptResult:
        """Persist a signed durable entry and attempt immediate publication (retries scheduled on failure)."""

        # Defer drainer wakeup until the immediate publish attempt fails/defers (or is interrupted)
        # so a concurrent drainer on another loop cannot claim the row first (F7 / CON-2).
        entry = self._enqueue_entry(
            kind=kind,
            team=team,
            body=body,
            audience=audience,
            agent=agent,
            authority=authority,
            copy_authority=copy_authority,
            lifetime_seconds=lifetime_seconds,
            correlation=correlation,
            traceparent=traceparent,
            tracestate=tracestate,
            deduplicate_unsent=deduplicate_unsent,
            signal_wakeup=False,
        )
        completed_cleanly = False
        try:
            result = await self.publish_entry(entry.message_id)
            completed_cleanly = result.published or result.expired
            return result
        finally:
            if not completed_cleanly:
                self._signal_wakeup()

    async def publish_or_enqueue_idempotent(
        self,
        *,
        kind: str,
        idempotency_key: str,
        build_entry: Callable[[], Awaitable[IdempotentOutboxEntry] | IdempotentOutboxEntry],
        publish_now: bool = True,
    ) -> PublishAttemptResult:
        """Reuse a published or active outbox entry for ``idempotency_key``, else lazily sign, enqueue, and publish.

        Checks published and active rows in one query before invoking ``build_entry``, and
        deduplicates transactionally against both published and active rows inside ``enqueue``
        so concurrent drainers or callers cannot sign and publish a duplicate frame (F10 / CON-5 / ARC-2).
        When ``publish_now=False`` (for example, while the NATS client is disconnected/reconnecting, C27),
        persists the signed row and wakes the background drainer without blocking on a publish timeout.
        """

        existing = await asyncio.to_thread(
            self._repo.find_existing_by_idempotency_key,
            self.owner_scope,
            kind=kind,
            idempotency_key=idempotency_key,
        )
        if existing is not None:
            return await self._result_for_existing_idempotent_entry(existing, publish_now=publish_now)

        built = build_entry()
        if inspect.isawaitable(built):
            built = await built
        assert isinstance(built, IdempotentOutboxEntry)

        new_entry = self._prepare_entry(
            kind=kind,
            team=built.team,
            body=built.body,
            audience=built.audience,
            agent=built.agent,
            authority=built.authority,
            copy_authority=built.copy_authority,
            lifetime_seconds=built.lifetime_seconds,
            correlation=built.correlation,
            traceparent=built.traceparent,
            tracestate=built.tracestate,
        )
        stored = await asyncio.to_thread(
            self._repo.enqueue,
            new_entry,
            deduplicate_unsent=True,
            deduplicate_published=True,
        )
        if stored.message_id != new_entry.message_id:
            return await self._result_for_existing_idempotent_entry(stored, publish_now=publish_now)

        if not publish_now:
            self._signal_wakeup()
            return PublishAttemptResult(
                entry=stored,
                status=stored.status,
                published=False,
                expired=False,
                reason="disconnected_deferred",
            )

        completed_cleanly = False
        try:
            result = await self.publish_entry(stored.message_id)
            completed_cleanly = result.published or result.expired
            return result
        finally:
            if not completed_cleanly:
                self._signal_wakeup()

    async def _result_for_existing_idempotent_entry(
        self,
        entry: DurableOutboxEntry,
        *,
        publish_now: bool = True,
    ) -> PublishAttemptResult:
        if entry.status == STATUS_PUBLISHED:
            return PublishAttemptResult(
                entry=entry,
                status=entry.status,
                published=True,
                expired=False,
            )
        if not publish_now:
            self._signal_wakeup()
            return PublishAttemptResult(
                entry=entry,
                status=entry.status,
                published=False,
                expired=(entry.status == STATUS_EXPIRED),
                reason=entry.last_logged_reason or entry.last_error_code or "disconnected_deferred",
            )
        now = self._clock()
        if entry.next_attempt_at_utc > now and entry.effective_expires_at_utc > now:
            return PublishAttemptResult(
                entry=entry,
                status=entry.status,
                published=False,
                expired=False,
                reason=entry.last_logged_reason or entry.last_error_code or "retry_scheduled",
            )
        return await self.publish_entry(entry.message_id)

    async def enqueue_and_publish_with_replay(
        self,
        *,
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
        extra_entries: Sequence[NewDurableOutboxEntry] = (),
    ) -> tuple[ReplayStatus, Optional[PublishAttemptResult]]:
        """Atomically record ``replay_admission`` and enqueue the entry (plus ``extra_entries``), publishing only when NEW (C24, C07)."""

        now = self._clock()
        defer_publish = delay_publish_until_utc is not None and delay_publish_until_utc > now
        status, entry = self._enqueue_with_replay_entry(
            replay_admission=replay_admission,
            kind=kind,
            team=team,
            body=body,
            audience=audience,
            agent=agent,
            authority=authority,
            copy_authority=copy_authority,
            lifetime_seconds=lifetime_seconds,
            correlation=correlation,
            traceparent=traceparent,
            tracestate=tracestate,
            next_attempt_at_utc=delay_publish_until_utc if defer_publish else None,
            signal_wakeup=False,
            extra_entries=extra_entries,
        )
        if status is not ReplayStatus.NEW or entry is None:
            return status, None
        if defer_publish:
            self._signal_wakeup()
            return status, PublishAttemptResult(
                entry=entry,
                status=entry.status,
                published=False,
                expired=False,
                reason="deferred_duplicate_window",
            )
        completed_cleanly = False
        try:
            result = await self.publish_entry(entry.message_id)
            extra_ok = True
            for extra in extra_entries:
                extra_res = await self.publish_entry(extra.message_id)
                if not (extra_res.published or extra_res.expired):
                    extra_ok = False
            completed_cleanly = (result.published or result.expired) and extra_ok
            return status, result
        finally:
            if not completed_cleanly:
                self._signal_wakeup()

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
    ) -> tuple[ReplayStatus, Optional[PublishAttemptResult]]:
        """Record ``replay_admission`` and enqueue+publish across shared or separate replay storage (F10 / ARC-1 / C07)."""

        if self.shares_storage(replay_ledger.settings):
            return await self.enqueue_and_publish_with_replay(
                replay_admission=replay_admission,
                kind=kind,
                team=team,
                body=body,
                audience=audience,
                agent=agent,
                authority=authority,
                copy_authority=copy_authority,
                lifetime_seconds=lifetime_seconds,
                correlation=correlation,
                traceparent=traceparent,
                tracestate=tracestate,
                delay_publish_until_utc=delay_publish_until_utc,
                extra_entries=extra_entries,
            )

        existing_digest = (
            replay_lookup(replay_admission.replay_key)
            if replay_lookup is not None
            else await asyncio.to_thread(replay_ledger.lookup, replay_admission.replay_key)
        )
        now = self._clock()
        defer_publish = delay_publish_until_utc is not None and delay_publish_until_utc > now
        enqueued: Optional[DurableOutboxEntry] = None
        extra_stored: list[DurableOutboxEntry] = []
        if existing_digest is None:
            enqueued = await asyncio.to_thread(
                self._enqueue_entry,
                kind=kind,
                team=team,
                body=body,
                audience=audience,
                agent=agent,
                authority=authority,
                copy_authority=copy_authority,
                lifetime_seconds=lifetime_seconds,
                correlation=correlation,
                traceparent=traceparent,
                tracestate=tracestate,
                next_attempt_at_utc=delay_publish_until_utc if defer_publish else None,
                deduplicate_unsent=True,
                signal_wakeup=False,
            )
            for extra in extra_entries:
                extra_stored.append(
                    await asyncio.to_thread(
                        self._repo.enqueue,
                        extra,
                        deduplicate_unsent=True,
                    )
                )
        status = await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)
        if status is not ReplayStatus.NEW or enqueued is None:
            return status, None
        if defer_publish:
            self._signal_wakeup()
            return status, PublishAttemptResult(
                entry=enqueued,
                status=enqueued.status,
                published=False,
                expired=False,
                reason="deferred_duplicate_window",
            )
        completed_cleanly = False
        try:
            publish_result = await self.publish_entry(enqueued.message_id)
            extra_ok = True
            for stored_extra in extra_stored:
                extra_res = await self.publish_entry(stored_extra.message_id)
                if not (extra_res.published or extra_res.expired):
                    extra_ok = False
            completed_cleanly = (publish_result.published or publish_result.expired) and extra_ok
            return status, publish_result
        finally:
            if not completed_cleanly:
                self._signal_wakeup()

    async def publish_entry(
        self,
        message_id: str,
        *,
        wait_if_in_flight: bool = True,
    ) -> PublishAttemptResult:
        """Attempt to publish one persisted outbox entry (copy first, then primary), unchanged."""

        claimed, slot = self._claim_in_flight(message_id)
        if not claimed:
            if wait_if_in_flight:
                await self._wait_for_slot(slot)
                if slot.result is not None:
                    return slot.result
            existing = self._repo.get(message_id)
            if existing is None:
                raise DurableOutboxError(f"Outbox entry {message_id!r} was not found")
            return PublishAttemptResult(
                entry=existing,
                status=existing.status,
                published=(existing.status == STATUS_PUBLISHED),
                expired=(existing.status == STATUS_EXPIRED),
                reason=(REASON_EXPIRED if existing.status == STATUS_EXPIRED else existing.last_error_code),
            )

        outcome: Optional[PublishAttemptResult] = None
        try:
            entry = self._repo.get(message_id)
            if entry is None:
                raise DurableOutboxError(f"Outbox entry {message_id!r} was not found")
            if entry.status == STATUS_PUBLISHED:
                outcome = PublishAttemptResult(entry=entry, status=STATUS_PUBLISHED, published=True)
                return outcome
            if entry.status == STATUS_EXPIRED:
                if entry.failure_reported_at_utc is None and (
                    entry.next_report_at_utc is None or self._clock() >= entry.next_report_at_utc
                ):
                    entry = await self._report_expired(entry)
                outcome = PublishAttemptResult(entry=entry, status=STATUS_EXPIRED, expired=True, reason=REASON_EXPIRED)
                return outcome
            outcome = await self._publish_loaded(entry)
            return outcome
        finally:
            self._release_in_flight(message_id, slot, result=outcome)

    def _defer_pending_sign_error(
        self,
        entry: DurableOutboxEntry,
        *,
        now: datetime,
        error: Exception,
    ) -> PublishAttemptResult:
        attempt = entry.attempt_count + 1
        delay = backoff_seconds_for_attempt(attempt)
        next_at = now + timedelta(seconds=delay)
        should_log = self._should_log_deferred(entry, attempt=attempt, reason=REASON_UNEXPECTED_ERROR, now=now)
        if should_log:
            self._logger.error(
                "Protocol 1 durable outbox pending-sign finalization failed; backed off so later entries proceed. "
                "event=protocol1_outbox_pending_sign_failed reason=%s message_id=%s kind=%s task_id=%s "
                "attempt=%d retry_in_seconds=%.1f error_type=%s error=%s",
                REASON_UNEXPECTED_ERROR,
                entry.message_id,
                entry.kind,
                entry.task_id or "-",
                attempt,
                delay,
                type(error).__name__,
                error,
            )
        updated = (
            self._repo.schedule_retry(
                entry.message_id,
                attempt_count=attempt,
                next_attempt_at_utc=next_at,
                error_code=REASON_UNEXPECTED_ERROR,
                error_message=f"{type(error).__name__}: {error}",
                logged_reason=REASON_UNEXPECTED_ERROR if should_log else entry.last_logged_reason,
                last_logged_at_utc=now if should_log else entry.last_logged_at_utc,
                updated_at_utc=now,
                keep_pending_sign=True,
            )
            or entry
        )
        return PublishAttemptResult(
            entry=updated,
            status=STATUS_PENDING_SIGN,
            published=False,
            expired=False,
            reason=REASON_UNEXPECTED_ERROR,
        )

    async def _finalize_pending_sign_entry(
        self,
        entry: DurableOutboxEntry,
        *,
        now: datetime,
    ) -> tuple[Optional[DurableOutboxEntry], Optional[PublishAttemptResult]]:
        """Sign a ``pending_sign`` entry once after cert/session renewal and save copy + primary atomically (C01)."""

        if self._identity_provider is None:
            return None, PublishAttemptResult(
                entry=entry,
                status=STATUS_PENDING_SIGN,
                published=False,
                expired=False,
                reason=REASON_PENDING_SIGN,
            )
        payload = entry.pending_sign_payload
        if not isinstance(payload, Mapping):
            return None, self._defer_pending_sign_error(
                entry,
                now=now,
                error=DurableOutboxError(
                    f"Pending-sign outbox entry {entry.message_id!r} is missing pending_sign_payload"
                ),
            )
        try:
            identity = self._identity_provider()
        except Exception as exc:
            return None, self._defer_pending_sign_error(entry, now=now, error=exc)
        agent = payload.get("agent")
        agent_str = str(agent) if isinstance(agent, str) and agent else None
        try:
            covers = self._identity_covers(identity, team=entry.team_id, agent=agent_str, moment=now)
        except Exception as exc:
            return None, self._defer_pending_sign_error(entry, now=now, error=exc)
        if not covers:
            if self._pending_sign_unrecoverable is not None:
                unrecoverable = self._pending_sign_unrecoverable(entry, identity, agent_str, now)
                if unrecoverable:
                    reason_text = (
                        unrecoverable.strip()
                        if isinstance(unrecoverable, str) and unrecoverable.strip()
                        else "Pending-sign entry cannot obtain a signing session on this host."
                    )
                    return None, await self._expire_entry(
                        entry,
                        now,
                        unrecoverable_reason=reason_text,
                    )
            attempt = entry.attempt_count + 1
            delay = backoff_seconds_for_attempt(attempt)
            next_at = now + timedelta(seconds=delay)
            should_log = self._should_log_deferred(entry, attempt=attempt, reason=REASON_PENDING_SIGN, now=now)
            if should_log:
                log_fn = self._logger.info if attempt == 1 else self._logger.warning
                log_fn(
                    "Outbox entry waiting for certificate/session renewal before first signing. "
                    "event=protocol1_outbox_pending_sign_deferred message_id=%s kind=%s task_id=%s "
                    "attempt=%d retry_in_seconds=%.1f",
                    entry.message_id,
                    entry.kind,
                    entry.task_id or "-",
                    attempt,
                    delay,
                )
            updated = (
                self._repo.schedule_retry(
                    entry.message_id,
                    attempt_count=attempt,
                    next_attempt_at_utc=next_at,
                    error_code=REASON_PENDING_SIGN,
                    error_message="Waiting for valid host certificate and agent session before first signing.",
                    logged_reason=REASON_PENDING_SIGN if should_log else entry.last_logged_reason,
                    last_logged_at_utc=now if should_log else entry.last_logged_at_utc,
                    updated_at_utc=now,
                    keep_pending_sign=True,
                )
                or entry
            )
            return None, PublishAttemptResult(
                entry=updated,
                status=STATUS_PENDING_SIGN,
                published=False,
                expired=False,
                reason=REASON_PENDING_SIGN,
            )

        try:
            spec = KINDS[entry.kind]
            raw_lifetime = payload.get("lifetime_seconds")
            requested_lifetime = (
                int(raw_lifetime)
                if isinstance(raw_lifetime, int) and not isinstance(raw_lifetime, bool) and raw_lifetime > 0
                else spec.expiry_seconds
            )
            remaining_seconds = max(1, int((entry.expires_at_utc - now).total_seconds()))
            effective_lifetime = min(requested_lifetime, spec.expiry_seconds, remaining_seconds)
            body = payload["body"]
            audience = payload["audience"]
            authority = payload.get("authority")
            copy_authority = payload.get("copy_authority")
            traceparent = payload.get("traceparent")
            tracestate = payload.get("tracestate")

            primary = sign_durable_frame(
                identity=identity,
                kind=entry.kind,
                team=entry.team_id,
                body=body,
                audience=audience,
                issued_at=now,
                agent=agent_str,
                authority=authority,
                lifetime_seconds=effective_lifetime,
                traceparent=traceparent,
                tracestate=tracestate,
                message_id=entry.message_id,
            )
            copy_frame = self._build_copy_frame(
                identity=identity,
                kind=entry.kind,
                team=entry.team_id,
                body=body,
                primary_audience=audience,
                primary_message_id=primary.message_id,
                issued_at=now,
                agent=agent_str,
                authority=copy_authority if copy_authority is not None else authority,
                lifetime_seconds=effective_lifetime,
                traceparent=traceparent,
                tracestate=tracestate,
                copy_message_id=entry.copy_message_id,
            )
            if primary.idempotency_key != entry.primary_idempotency_key:
                raise DurableOutboxError(
                    f"Pending-sign primary idempotency key mismatch for {entry.message_id}: "
                    f"{primary.idempotency_key!r} != {entry.primary_idempotency_key!r}"
                )
            if (
                copy_frame is not None
                and entry.copy_idempotency_key is not None
                and copy_frame.idempotency_key != entry.copy_idempotency_key
            ):
                raise DurableOutboxError(
                    f"Pending-sign copy idempotency key mismatch for {entry.message_id}: "
                    f"{copy_frame.idempotency_key!r} != {entry.copy_idempotency_key!r}"
                )
            effective_expiry, _ = _effective_expiry(primary, copy_frame)
            finalized = self._repo.finalize_pending_sign(
                entry.message_id,
                primary_subject=primary.subject,
                primary_headers=primary.headers,
                primary_frame_text=primary.frame_text,
                primary_idempotency_key=primary.idempotency_key,
                expires_at_utc=primary.expires_at_utc,
                effective_expires_at_utc=min(effective_expiry, entry.effective_expires_at_utc),
                signed_at_utc=now,
                copy_message_id=None if copy_frame is None else copy_frame.message_id,
                copy_subject=None if copy_frame is None else copy_frame.subject,
                copy_headers=None if copy_frame is None else copy_frame.headers,
                copy_frame_text=None if copy_frame is None else copy_frame.frame_text,
                copy_idempotency_key=None if copy_frame is None else copy_frame.idempotency_key,
            )
            if finalized is None:
                raise DurableOutboxError(
                    f"Outbox entry {entry.message_id!r} disappeared during pending-sign finalization"
                )
        except Exception as exc:
            return None, self._defer_pending_sign_error(entry, now=now, error=exc)
        return finalized, None

    async def _publish_loaded(self, entry: DurableOutboxEntry) -> PublishAttemptResult:
        now = self._clock()
        if now >= entry.effective_expires_at_utc:
            return await self._expire_entry(entry, now)

        if entry.is_pending_sign:
            finalized, deferred = await self._finalize_pending_sign_entry(entry, now=now)
            if deferred is not None:
                return deferred
            assert finalized is not None
            entry = finalized

        if entry.copy_pending:
            assert entry.copy_subject is not None and entry.copy_headers is not None and entry.copy_frame_bytes is not None
            copy_error = await self._send_saved_frame(
                entry=entry,
                subject=entry.copy_subject,
                payload=entry.copy_frame_bytes,
                headers=entry.copy_headers,
                is_copy=True,
            )
            if copy_error is not None:
                return copy_error
            updated = self._repo.mark_copy_published(entry.message_id, published_at_utc=self._clock())
            if updated is not None:
                entry = updated

        now = self._clock()
        if now >= entry.effective_expires_at_utc:
            return await self._expire_entry(entry, now)

        primary_error = await self._send_saved_frame(
            entry=entry,
            subject=entry.primary_subject,
            payload=entry.primary_frame_bytes,
            headers=entry.primary_headers,
            is_copy=False,
        )
        if primary_error is not None:
            return primary_error

        published_entry = self._repo.mark_published(entry.message_id, published_at_utc=self._clock()) or entry
        return PublishAttemptResult(entry=published_entry, status=STATUS_PUBLISHED, published=True)

    def _resolve_js(self) -> Any:
        js = self._js() if callable(self._js) else self._js
        if js is None:
            raise RuntimeError("Protocol 1 JetStream handle is not connected yet")
        return js

    async def publish_signed_frame(self, signed: SignedDurableFrame) -> None:
        """Publish one already-signed durable frame directly to JetStream without persisting an outbox row.

        Used by kept-result owners (``GatewayToolSetups``, ``GatewayCredentialWorkflow``) that manage
        their own durable retries and lead-change re-addressing (#164 / C02) so no stale outbox row
        can ever flush to an old lead after lead change.
        """

        await before_send()

        async def _publish_once() -> None:
            js = self._resolve_js()
            await js.publish(
                signed.subject,
                signed.frame_bytes,
                headers=dict(signed.headers),
                timeout=self._publish_timeout_seconds,
            )

        if self._run_on_js_loop is not None:
            await self._run_on_js_loop(_publish_once())
        else:
            await _publish_once()

    async def _send_saved_frame(
        self,
        *,
        entry: DurableOutboxEntry,
        subject: str,
        payload: bytes,
        headers: Mapping[str, str],
        is_copy: bool,
    ) -> Optional[PublishAttemptResult]:
        try:
            await before_send()

            async def _publish_once() -> None:
                js = self._resolve_js()
                await js.publish(
                    subject,
                    payload,
                    headers=dict(headers),
                    timeout=self._publish_timeout_seconds,
                )

            if self._run_on_js_loop is not None:
                await self._run_on_js_loop(_publish_once())
            else:
                await _publish_once()
            return None
        except Exception as exc:
            reason = _classify_publish_error(exc) or REASON_UNEXPECTED_ERROR
            return self._record_deferred(entry=entry, subject=subject, reason=reason, error=exc, is_copy=is_copy)

    def _should_log_deferred(self, entry: DurableOutboxEntry, *, attempt: int, reason: str, now: datetime) -> bool:
        if attempt <= len(OUTBOX_BACKOFF_SECONDS) or reason != entry.last_logged_reason:
            return True
        if entry.last_logged_at_utc is None:
            return True
        return (now - entry.last_logged_at_utc).total_seconds() >= self._periodic_warning_interval_seconds

    def _log_deferred_publish(
        self,
        *,
        entry: DurableOutboxEntry,
        subject: str,
        reason: str,
        error: Exception,
        is_copy: bool,
        attempt: int,
        delay: float,
        age_seconds: float,
    ) -> None:
        stream = stream_name_for_subject(subject, partitions=self._partitions)
        if reason == REASON_UNEXPECTED_ERROR:
            self._logger.error(
                "Protocol 1 durable outbox publish failed with an unexpected error; backed off so later entries proceed. "
                "event=protocol1_outbox_publish_failed reason=%s message_id=%s kind=%s task_id=%s "
                "stream=%s subject=%s copy=%s attempt=%d age_seconds=%.1f retry_in_seconds=%.1f "
                "error_type=%s error=%s",
                reason,
                entry.message_id,
                entry.kind,
                entry.task_id or "-",
                stream,
                subject,
                "true" if is_copy else "false",
                attempt,
                age_seconds,
                delay,
                type(error).__name__,
                error,
            )
            return
        self._logger.warning(
            "Deferred protocol 1 durable outbox publish; will retry saved frame unchanged. "
            "event=protocol1_outbox_publish_deferred reason=%s message_id=%s kind=%s task_id=%s "
            "stream=%s subject=%s copy=%s attempt=%d age_seconds=%.1f retry_in_seconds=%.1f error=%s",
            reason,
            entry.message_id,
            entry.kind,
            entry.task_id or "-",
            stream,
            subject,
            "true" if is_copy else "false",
            attempt,
            age_seconds,
            delay,
            error,
        )

    def _record_deferred(
        self,
        *,
        entry: DurableOutboxEntry,
        subject: str,
        reason: str,
        error: Exception,
        is_copy: bool,
    ) -> PublishAttemptResult:
        now = self._clock()
        attempt = entry.attempt_count + 1
        delay = backoff_seconds_for_attempt(attempt)
        next_at = now + timedelta(seconds=delay)
        age_seconds = max(0.0, (now - entry.created_at_utc).total_seconds())
        should_log = self._should_log_deferred(entry, attempt=attempt, reason=reason, now=now)
        if should_log:
            self._log_deferred_publish(
                entry=entry,
                subject=subject,
                reason=reason,
                error=error,
                is_copy=is_copy,
                attempt=attempt,
                delay=delay,
                age_seconds=age_seconds,
            )
        updated = self._repo.schedule_retry(
            entry.message_id,
            attempt_count=attempt,
            next_attempt_at_utc=next_at,
            error_code=reason,
            error_message=f"{type(error).__name__}: {error}" if reason == REASON_UNEXPECTED_ERROR else str(error),
            logged_reason=reason if should_log else entry.last_logged_reason,
            last_logged_at_utc=now if should_log else entry.last_logged_at_utc,
            updated_at_utc=now,
        )
        return PublishAttemptResult(
            entry=updated or entry,
            status=STATUS_RETRY_SCHEDULED,
            reason=reason,
        )

    async def _expire_entry(
        self,
        entry: DurableOutboxEntry,
        now: datetime,
        *,
        unrecoverable_reason: Optional[str] = None,
    ) -> PublishAttemptResult:
        token_expired = (
            unrecoverable_reason is None
            and entry.authority_expires_at_utc is not None
            and now >= entry.authority_expires_at_utc
        )
        if unrecoverable_reason is not None:
            why = unrecoverable_reason
            error_code = REASON_PENDING_SIGN_UNRECOVERABLE
        elif token_expired:
            why = "Authority token expired before JetStream accepted the saved frame."
            error_code = REASON_EXPIRED
        else:
            why = "Frame expired before JetStream accepted the saved frame."
            error_code = REASON_EXPIRED
        stream = stream_name_for_subject(
            entry.copy_subject if entry.copy_pending and entry.copy_subject else entry.primary_subject,
            partitions=self._partitions,
        )
        expired_entry = (
            self._repo.mark_expired(
                entry.message_id,
                expired_at_utc=now,
                reason=why,
                error_code=error_code,
            )
            or entry
        )
        self._logger.error(
            "Protocol 1 durable outbox entry expired unsent; frame was not re-signed. "
            "event=protocol1_outbox_expired message_id=%s kind=%s task_id=%s stream=%s "
            "copy_published=%s token_expired=%s attempts=%d reason=%s",
            expired_entry.message_id,
            expired_entry.kind,
            expired_entry.task_id or "-",
            stream,
            "true" if expired_entry.copy_published_at_utc is not None else "false",
            "true" if token_expired else "false",
            expired_entry.attempt_count,
            why,
        )
        reported_entry = await self._report_expired(expired_entry)
        return PublishAttemptResult(
            entry=reported_entry,
            status=STATUS_EXPIRED,
            expired=True,
            reason=error_code,
        )

    def _log_expiry_report_failure(
        self,
        entry: DurableOutboxEntry,
        *,
        report_attempt: int,
        delay: float,
        error: Exception,
    ) -> None:
        if report_attempt == 1:
            self._logger.error(
                "Failed to report expired protocol 1 outbox entry; will retry with backoff. "
                "event=protocol1_outbox_expiry_report_failed message_id=%s kind=%s task_id=%s "
                "report_attempt=%d retry_in_seconds=%.1f error_type=%s error=%s",
                entry.message_id,
                entry.kind,
                entry.task_id or "-",
                report_attempt,
                delay,
                type(error).__name__,
                error,
                exc_info=True,
            )
            return
        periodic_steps = max(1, int(round(self._periodic_warning_interval_seconds / OUTBOX_BACKOFF_SECONDS[-1])))
        if report_attempt <= len(OUTBOX_BACKOFF_SECONDS) or (report_attempt - len(OUTBOX_BACKOFF_SECONDS)) % periodic_steps == 0:
            self._logger.error(
                "Retrying failed expiry report for protocol 1 outbox entry failed again. "
                "event=protocol1_outbox_expiry_report_failed message_id=%s kind=%s task_id=%s "
                "report_attempt=%d retry_in_seconds=%.1f error_type=%s error=%s",
                entry.message_id,
                entry.kind,
                entry.task_id or "-",
                report_attempt,
                delay,
                type(error).__name__,
                error,
            )

    async def _report_expired(self, entry: DurableOutboxEntry) -> DurableOutboxEntry:
        if entry.failure_reported_at_utc is not None:
            return entry
        if self._on_expired is None:
            # No external expiry callback is registered (e.g., drain-only outbox): mark reported
            # after event=protocol1_outbox_expired was logged so drain_once() never spins and
            # prune_completed() can reclaim the row (F14 / GEN-2 / FA-5).
            return self._repo.mark_failure_reported(entry.message_id, reported_at_utc=self._clock()) or entry
        try:
            outcome = self._on_expired(entry)
            if inspect.isawaitable(outcome):
                await outcome
        except Exception as exc:
            now = self._clock()
            report_attempt = entry.report_attempt_count + 1
            delay = backoff_seconds_for_attempt(report_attempt)
            next_report = now + timedelta(seconds=delay)
            self._log_expiry_report_failure(entry, report_attempt=report_attempt, delay=delay, error=exc)
            updated = self._repo.schedule_report_retry(
                entry.message_id,
                report_attempt_count=report_attempt,
                next_report_at_utc=next_report,
                error_message=f"{type(exc).__name__}: {exc}",
                updated_at_utc=now,
            )
            return updated or entry
        return self._repo.mark_failure_reported(entry.message_id, reported_at_utc=self._clock()) or entry

    async def _drain_one_entry(self, entry: DurableOutboxEntry) -> None:
        try:
            await self.publish_entry(entry.message_id, wait_if_in_flight=False)
        except Exception as exc:
            self._logger.error(
                "Unexpected error draining protocol 1 durable outbox entry; continuing remaining entries. "
                "event=protocol1_outbox_publish_failed message_id=%s kind=%s task_id=%s error_type=%s error=%s",
                entry.message_id,
                entry.kind,
                entry.task_id or "-",
                type(exc).__name__,
                exc,
                exc_info=True,
            )

    async def _drain_one_expired(self, expired: DurableOutboxEntry) -> None:
        claimed, slot = self._claim_in_flight(expired.message_id)
        if not claimed:
            return
        try:
            current = self._repo.get(expired.message_id)
            if current is None or current.status != STATUS_EXPIRED or current.failure_reported_at_utc is not None:
                return
            await self._report_expired(current)
        except Exception as exc:
            self._logger.error(
                "Unexpected error reporting expired protocol 1 durable outbox entry; continuing remaining entries. "
                "event=protocol1_outbox_expiry_report_failed message_id=%s kind=%s task_id=%s error_type=%s error=%s",
                expired.message_id,
                expired.kind,
                expired.task_id or "-",
                type(exc).__name__,
                exc,
                exc_info=True,
            )
        finally:
            self._release_in_flight(expired.message_id, slot)

    async def drain_once(self, *, limit: int = 100) -> int:
        """Process due unsent entries and due unreported expired entries; returns count handled."""

        handled = 0
        seen_in_pass: set[str] = set()
        now = self._clock()
        for entry in self._repo.list_due(
            self.owner_scope,
            now_utc=now,
            limit=limit,
            include_pending_sign=(self._identity_provider is not None),
        ):
            if self._is_in_flight(entry.message_id):
                continue
            seen_in_pass.add(entry.message_id)
            await self._drain_one_entry(entry)
            handled += 1
        if self._on_expired is not None:
            for expired in self._repo.list_unreported_expired(self.owner_scope, now_utc=now, limit=limit):
                if expired.message_id in seen_in_pass or self._is_in_flight(expired.message_id):
                    continue
                seen_in_pass.add(expired.message_id)
                await self._drain_one_expired(expired)
                handled += 1
        return handled

    async def run_drainer(
        self,
        stop: asyncio.Event,
        *,
        poll_interval_seconds: float = DEFAULT_DRAIN_POLL_SECONDS,
        batch_limit: int = 100,
        on_drain_tick: Optional[Callable[[], Awaitable[None]]] = None,
    ) -> None:
        """Continuously drain due outbox entries until ``stop`` is set; transient errors never stop the loop."""

        self._drainer_loop = asyncio.get_running_loop()
        try:
            while not stop.is_set():
                self._wakeup.clear()
                try:
                    if on_drain_tick is not None:
                        await on_drain_tick()
                    await self.drain_once(limit=batch_limit)
                except Exception:
                    self._logger.exception(
                        "Protocol 1 durable outbox drain iteration failed; continuing. "
                        "event=protocol1_outbox_drain_error owner_scope=%s",
                        self.owner_scope,
                    )
                if stop.is_set():
                    break
                stop_wait = asyncio.create_task(stop.wait())
                wake_wait = asyncio.create_task(self._wakeup.wait())
                try:
                    await asyncio.wait(
                        (stop_wait, wake_wait),
                        timeout=poll_interval_seconds,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    for task in (stop_wait, wake_wait):
                        if not task.done():
                            task.cancel()
                            try:
                                await task
                            except asyncio.CancelledError:
                                pass
        finally:
            self._drainer_loop = None


__all__ = [
    "DEFAULT_DRAIN_POLL_SECONDS",
    "DEFAULT_PUBLISH_TIMEOUT_SECONDS",
    "DurableFrameTooLarge",
    "DurableHeadersTooLarge",
    "DurableOutboxError",
    "ExpiredCallback",
    "JS_ERR_STREAM_FULL",
    "MAX_TRACESTATE_CHARS",
    "OUTBOX_BACKOFF_SECONDS",
    "PERIODIC_WARNING_INTERVAL_SECONDS",
    "PendingSignUnrecoverableCallback",
    "Protocol1DurableOutbox",
    "PublishAttemptResult",
    "REASON_EXPIRED",
    "REASON_PENDING_SIGN",
    "REASON_PENDING_SIGN_UNRECOVERABLE",
    "REASON_STREAM_FULL",
    "REASON_TRANSPORT_ERROR",
    "REASON_UNEXPECTED_ERROR",
    "SignedDurableFrame",
    "backoff_seconds_for_attempt",
    "durable_headers",
    "nats_header_block_bytes",
    "sign_durable_frame",
    "stream_name_for_subject",
]

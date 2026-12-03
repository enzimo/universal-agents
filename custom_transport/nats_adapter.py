"""NATS/JetStream transport adapter for structured agent messages."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import inspect
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from typing import Any, Callable, Iterable, Optional
from urllib.parse import urlsplit

from pydantic import ValidationError

from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.transport_codec import decode_envelope, encode_envelope
from custom_transport.base import (
    ConsumerScope,
    DeliveryHandler,
    FetchPolicy,
    InboundDelivery,
    SubscriptionDelivery,
    SubscriptionHandle,
    TransportClosedBeforeSendError,
    TransportPublishOptions,
    TransportReconnectingError,
)
from custom_transport.dead_letters import (
    HEADER_COPY_ID,
    HEADER_DELIVERY_COUNT,
    HEADER_ERROR,
    HEADER_MESSAGE_CLASS,
    HEADER_MESSAGE_ID,
    HEADER_ORIGINAL_SEQUENCE,
    HEADER_ORIGINAL_STREAM,
    HEADER_ORIGINAL_SUBJECT,
    HEADER_REASON,
    HEADER_RAW_SUBJECT,
    HEADER_RECEIVER,
    HEADER_RELEASE,
    HEADER_SET_ASIDE_AT,
    REASON_UNDECODABLE,
    DeadLetterRecord,
    StoppedReceiver,
)
from custom_transport.jetstream_account import reported_bytes, request_account_info
from custom_transport.nats_pull import (
    CONSUMER_METADATA_SCHEMA,
    ENDED,
    POOL_ACK_WAIT_SECONDS,
    POOL_MAX_DELIVER,
    PullRunner,
    RETURNED,
    UNHANDLED_RETURN_DELAY_SECONDS,
    delivery_count,
    ensure_pull_consumer,
    return_or_end,
)
from custom_transport.nats_consumer_reconciler import AgentConsumer, NatsConsumerReconciler
from custom_transport.nats_consumer_state import StreamConsumerCapacity, server_version_of
from custom_transport.nats_topology import NatsStreamTopology, NatsTopologyMismatch
from custom_transport.send_barrier import before_send
from custom_transport.subjects import NatsSubjectMapper
from custom_transport.unexpected_close import (
    UnexpectedCloseHandler,
    format_error_summary,
)
from release_version import release_version


_CONSUMER_DELETE_TIMEOUT_SECONDS = 3.0
# How long a publish waits while NATS is temporarily reconnecting before failing
# with TransportReconnectingError instead of handing the message to nats-py's
# outbound buffer where it would be delivered late after a long outage.
PUBLISH_RECONNECT_WAIT_SECONDS = 10.0
# Bounded attempt count for the initial connect() handshake so unreachable
# addresses or bad credentials at startup fail instead of hanging forever.
# Once connect() succeeds, max_reconnect_attempts switches to -1 (unlimited).
DEFAULT_INITIAL_CONNECT_MAX_RECONNECT_ATTEMPTS = 60
DEFAULT_RECONNECT_TIME_WAIT_SECONDS = 2.0
# Credential refusals without a successful connection in between, during
# initial connect or reconnect, before stopping retries and failing/closing
# unexpectedly (the NATS Go client also stops after 2). Only a successful
# connection resets the count: the server drops the socket after refusing, and
# nats-py often reports that drop as a separate ConnectionResetError, so
# resetting on any other error could postpone the stop indefinitely.
_MAX_AUTH_REFUSALS_WITHOUT_CONNECTION = 2
# Thin out repeated connect/reconnect failure logs during long outages: log the
# first attempt, then every N attempts or once per interval, without tracebacks.
_RECONNECT_LOG_EVERY_ATTEMPTS = 30
_RECONNECT_LOG_EVERY_SECONDS = 60.0
# Backoff delays between transient post-reconnect stream validation retries
# (~30 seconds total) so clustered JetStream leader elections settle before we
# give up on verifying that streams survived the outage.
_RECONNECT_VALIDATE_RETRY_DELAYS_SECONDS: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 15.0)
_CREDENTIAL_REFUSAL_MARKERS = (
    "authorization violation",
    "authentication expired",
    "authentication revoked",
)
# Consumer roles. A worker queue is shared by every worker of one type.
NAMED_WORKER_CONSUMER_ROLE = "named_worker"
# Legacy message classes moved to protocol 1 in steps 6a, 6b, 7a, and 7b: refused on
# every non-operational legacy NATS subject (gateway, agent, or pool). Step 8 (.operational
# gateway commands, lead->gateway TaskSteering STATUS/INTERRUPT_REQUEST replies on gateway
# response routes, ScheduledMessage) and Step 9 (AccessRequestResolvedV1) remain allowed.
_PROTOCOL1_MOVED_ALWAYS_MESSAGE_CLASSES = frozenset({
    "Task",
    "TaskQuery",
    "AfterActionReport",
    "DelegatedTaskClaimedV1",
    "WorkerTaskHandbackV1",
    "ControlInstruction",
    "UserNotification",
    "SecureCredentialCollectionRequest",
    "SecureCredentialCollectionResult",
    "SignupAutomationRequest",
    "SignupAutomationResult",
    "ToolSetupRequestV1",
    "ToolSetupResultV1",
})
_GATEWAY_REPLY_STEERING_TYPES = frozenset({"status", "interrupt_request"})
# Step 8 operational fanout carries only gateway task progress, parent-task status probes,
# and gateway->lead thread steering (with their replies).
_OPERATIONAL_ALLOWED_MESSAGE_CLASSES = frozenset({
    "TaskProgressStatus",
    "TaskStatus",
    "TaskSteering",
})
# What happened to an unreadable Core NATS message: nothing can give it back.
_DROPPED = "dropped"
# Longest text taken from an unreadable message into a log line.
_LOGGED_TEXT_LIMIT = 120
_LOGGED_ERROR_LIMIT = 5


def _strip_url_credentials(raw_url: Any) -> str:
    """Format a NATS URL or ParseResult as scheme://host:port without userinfo."""

    if raw_url is None:
        return "unknown"
    if isinstance(raw_url, str):
        parsed = urlsplit(raw_url)
    else:
        parsed = raw_url
    scheme = getattr(parsed, "scheme", None) or "nats"
    hostname = getattr(parsed, "hostname", None)
    port = getattr(parsed, "port", None)
    if hostname:
        host = f"[{hostname}]" if ":" in hostname else hostname
        return f"{scheme}://{host}:{port}" if port is not None else f"{scheme}://{host}"
    return "unknown"


def _safe_server_label(nc: Any, fallback_servers: Iterable[str]) -> str:
    """Server address for structured logs, stripped of any credentials."""

    connected_url = getattr(nc, "connected_url", None) if nc is not None else None
    if connected_url is not None:
        label = _strip_url_credentials(connected_url)
        if label != "unknown":
            return label
    labels = [_strip_url_credentials(server) for server in fallback_servers if server]
    return ",".join(labels) if labels else "unknown"


def _is_credential_refusal(exc: BaseException) -> bool:
    """Whether NATS refused the client's credentials rather than a transient outage."""

    if type(exc).__name__ == "AuthorizationError":
        return True
    try:
        from nats.errors import AuthorizationError, Error as NatsError
    except ImportError:  # pragma: no cover
        return False
    if isinstance(exc, AuthorizationError):
        return True
    if not isinstance(exc, NatsError):
        return False
    message = str(exc).lower()
    return any(marker in message for marker in _CREDENTIAL_REFUSAL_MARKERS)


@dataclass
class _ConnectionLifecycle:
    """Per-connect() state so late callbacks from an old client cannot race a new one."""

    deliberate_close: bool = False
    unexpected_close_notified: bool = False
    initial_connecting: bool = False
    connecting_client: Any = None
    reconnecting: bool = False
    disconnected_logged: bool = False
    aborting: bool = False
    reconnect_attempts: int = 0
    auth_refusals_since_connected: int = 0
    last_reconnect_log_at: Optional[float] = None
    last_reconnect_log_attempt: int = 0
    fatal_error: Optional[BaseException] = None
    connected_event: asyncio.Event = field(default_factory=asyncio.Event)
    force_close_task: Optional[asyncio.Task[Any]] = None
    validate_task: Optional[asyncio.Task[Any]] = None


def _undecodable_identity(data: Any) -> tuple[Optional[str], Optional[str]]:
    """The message id and type named in an unreadable message, when it has them.

    Only these two identifiers are logged, shortened; message content is not.
    """

    try:
        document = json.loads(data)
    except Exception:
        return None, None
    if not isinstance(document, dict):
        return None, None
    header = document.get("msg_header")
    content = document.get("msg_content")
    message_id = header.get("message_id") if isinstance(header, dict) else None
    message_class = content.get("message_class") if isinstance(content, dict) else None
    return (
        str(message_id)[:_LOGGED_TEXT_LIMIT] if message_id is not None else None,
        str(message_class)[:_LOGGED_TEXT_LIMIT] if message_class is not None else None,
    )


def _has_legacy_signed_context(data: Any) -> bool:
    """Whether unreadable envelope bytes carry a pre-protocol-1 SignedTaskContextV1 or SignedSchedulePermitV1 (C07)."""

    try:
        document = json.loads(data)
    except Exception:
        return False
    if not isinstance(document, dict):
        return False
    meta = document.get("msg_meta")
    gateway = meta.get("gateway_context") if isinstance(meta, dict) else None
    if not isinstance(gateway, dict):
        return False
    task_context = gateway.get("task_context")
    if (
        isinstance(task_context, dict)
        and "context" in task_context
        and "key_id" in task_context
        and "signature" in task_context
        and "token_id" not in task_context
    ):
        return True
    schedule_run = gateway.get("schedule_run")
    permit = schedule_run.get("permit") if isinstance(schedule_run, dict) else None
    return (
        isinstance(permit, dict)
        and "permit" in permit
        and "key_id" in permit
        and "signature" in permit
        and "token_id" not in permit
    )


def _metadata_stored_at(metadata: Any) -> Optional[datetime]:
    """Server-assigned UTC timestamp when JetStream stored a message (Decision 52), or ``None``."""

    raw = getattr(metadata, "timestamp", None) if metadata is not None else None
    if not isinstance(raw, datetime):
        return None
    if raw.tzinfo is None:
        return raw.replace(tzinfo=timezone.utc)
    return raw.astimezone(timezone.utc)


def _decode_error_summary(exc: ValueError) -> str:
    """Where and why decoding failed, without the rejected values."""

    if isinstance(exc, ValidationError):
        parts = [
            f"{'.'.join(str(part) for part in error['loc']) or '<root>'}: {error['type']}"
            for error in exc.errors(include_input=False, include_url=False)[:_LOGGED_ERROR_LIMIT]
        ]
        return "; ".join(parts) or type(exc).__name__
    if isinstance(exc, json.JSONDecodeError):
        # The message names the position only, never the document.
        return f"JSONDecodeError: {exc.msg} at position {exc.pos}"
    if isinstance(exc, UnicodeDecodeError):
        return f"UnicodeDecodeError at position {exc.start}"
    return f"{type(exc).__name__}: {str(exc)[:_LOGGED_TEXT_LIMIT]}"


@dataclass(frozen=True)
class _DeadLetterCopy:
    """What ``_set_aside`` publishes for one message, and the identifiers it logs."""

    original_subject: str
    stream_sequence: str
    message_id: Optional[str]
    message_class: Optional[str]
    copy_id: str
    original_headers: dict[str, str]
    headers: dict[str, str]


def _dead_letter_copy(
    msg: Any, *, reason: str, error: str, receiver: str
) -> _DeadLetterCopy:
    """Separate accepted original headers from the copy's small diagnostics."""

    original_subject = str(getattr(msg, "subject", "") or "")
    stream = sequence = published_at = ""
    with contextlib.suppress(Exception):
        stream = str(getattr(msg.metadata, "stream", "") or "")
        sequence = str(
            getattr(getattr(msg.metadata, "sequence", None), "stream", "") or ""
        )
        published_at = str(getattr(msg.metadata, "timestamp", "") or "")
    message_id, message_class = _undecodable_identity(getattr(msg, "data", b""))
    original_headers = {
        str(key): str(value)
        for key, value in dict(getattr(msg, "headers", None) or {}).items()
        if not str(key).lower().startswith("nats-")
    }
    # Source timestamps survive redelivery and distinguish stream incarnations
    # after a memory-backed broker restarts. Content also distinguishes copies
    # lacking a decoded message id. Receiver/current time are deliberately out.
    identity = json.dumps(
        [original_subject, stream, sequence, published_at, original_headers],
        sort_keys=True,
    )
    digest = sha256(identity.encode())
    digest.update(bytes(getattr(msg, "data", b"") or b""))
    copy_id = digest.hexdigest()
    headers = {
        HEADER_COPY_ID: copy_id,
        HEADER_REASON: reason,
        HEADER_ERROR: str(error)[: _LOGGED_TEXT_LIMIT * 4],
        HEADER_ORIGINAL_SUBJECT: original_subject,
        HEADER_ORIGINAL_STREAM: stream,
        HEADER_ORIGINAL_SEQUENCE: sequence,
        HEADER_DELIVERY_COUNT: str(delivery_count(msg) or ""),
        HEADER_RECEIVER: receiver,
        HEADER_RELEASE: release_version(),
        HEADER_SET_ASIDE_AT: datetime.now(timezone.utc).isoformat(),
        HEADER_MESSAGE_CLASS: message_class or "",
    }
    message_id = (
        message_id
        or original_headers.get(HEADER_MESSAGE_ID, "")[:_LOGGED_TEXT_LIMIT]
        or None
    )
    if message_id:
        headers[HEADER_MESSAGE_ID] = message_id
    headers["Nats-Msg-Id"] = f"dead-letter:{copy_id}"
    return _DeadLetterCopy(
        original_subject,
        sequence,
        message_id,
        message_class,
        copy_id,
        original_headers,
        headers,
    )


def _nats_payload_size(payload: bytes, headers: Optional[dict[str, str]]) -> int:
    """Conservative wire size, including the UTF-8 NATS header block.

    nats-py's own limit check counts only the body. Header normalization can
    shorten these values, so counting them before normalization is safe.
    ``None`` sends no header block; an empty dict would still add twelve bytes.
    """

    if headers is None:
        return len(payload)
    return (
        len(payload)
        + len(b"NATS/1.0\r\n\r\n")
        + sum(
            len(key.encode()) + len(value.encode()) + 4
            for key, value in headers.items()
        )
    )


@dataclass(frozen=True)
class ConsumerQueueState:
    """What a durable consumer reports about its queue (JetStream consumer info).

    ``waiting``: messages not yet handed to any receiver. ``asking``: open pull
    requests, which for a worker queue is the number of idle workers asking for
    work. ``unacknowledged``: messages handed out but not yet acknowledged.
    """

    waiting: int
    asking: int
    unacknowledged: int


async def protocol1_pool_queue_state(
    js: Any,
    team_id: str,
    agent_type: str,
) -> Optional[ConsumerQueueState]:
    """Read a protocol 1 pool consumer on ``UA1_POOL_WORK_<team>`` using ``CONSUMER.INFO`` only.

    Uses only the generated ``lead_host`` grant ``$JS.API.CONSUMER.INFO.UA1_POOL_WORK_<team>.*``.
    Never creates consumers (``InstallationAuthority`` owns pool consumer topology) and never
    reads stream messages (``STREAM.MSG.GET``). Returns ``None`` when the consumer or stream
    does not exist yet (``NotFoundError``); propagates other JetStream/transport errors so the
    pool controller can distinguish lasting NATS refusals from temporary 503/timeout failures.
    """

    from nats.js.errors import NotFoundError

    from custom_messages.wire.queues import pool_consumer, pool_stream_name
    from custom_transport.protocol1.contract_files import transport as contract_transport

    transport = contract_transport()
    stream_name = pool_stream_name(transport, team_id)
    consumer = pool_consumer(transport, team_id, agent_type)
    try:
        info = await js.consumer_info(stream_name, consumer.name)
    except NotFoundError:
        return None
    return ConsumerQueueState(
        waiting=int(getattr(info, "num_pending", 0) or 0),
        asking=int(getattr(info, "num_waiting", 0) or 0),
        unacknowledged=int(getattr(info, "num_ack_pending", 0) or 0),
    )


@dataclass(frozen=True)
class JetStreamAccountUsage:
    """What the NATS server reports about this account's stored messages (JetStream account info).

    ``storage``/``memory``: bytes used on disk and in memory. A limit is None
    when the account has none (the server reports -1, or 0); the server may
    still have its own, which the account information does not show.
    ``reserved_storage``/``reserved_memory``: what the account's streams set
    aside with their byte limits, which NATS checks a new or changed stream
    against; None when the server did not report the figure, never 0 in its
    place (``custom_transport.jetstream_account.reported_bytes``).
    """

    storage: int
    memory: int
    max_storage: int | None
    max_memory: int | None
    reserved_storage: int | None
    reserved_memory: int | None


# The stream list request: every stream with its configuration and state, up to 256 a page.
STREAM_LIST_SUBJECT = "$JS.API.STREAM.LIST"
# The longest one page of the stream list may take to arrive. In a cluster the server waits up to
# 4 seconds for the servers holding the streams and then names those that did not answer as
# missing; twice that lets such a reply arrive instead of turning a slow cluster into a timeout.
STREAM_LIST_TIMEOUT_SECONDS = 8.0


@dataclass(frozen=True)
class JetStreamStreamUsage:
    """One stream's byte limit and what it stores, as the stream list reports them (metadata only).

    ``max_bytes`` is None when the stream has no byte limit (the server reports -1).
    """

    name: str
    max_bytes: int | None
    stored_bytes: int
    messages: int


@dataclass(frozen=True)
class JetStreamStreamList:
    """The stream list's answer: the streams the server measured, and those it could not.

    ``missing`` names streams the server knows but could not read: in a cluster, streams whose
    servers did not answer in time or are all offline; on any server, streams it cannot load
    (the reply's ``missing``, which also covers its ``offline``). Their sizes are unknown, so
    they are never in ``streams``.
    """

    streams: list[JetStreamStreamUsage]
    missing: tuple[str, ...] = ()


def _positive_limit(value: Any) -> int | None:
    """A JetStream account limit, or None for "no limit" (-1) and "not allowed here" (0)."""

    try:
        limit = int(value)
    except (TypeError, ValueError):
        return None
    return limit if limit > 0 else None


@dataclass(frozen=True)
class NatsTransportConfig:
    servers: list[str] = field(default_factory=lambda: ["nats://127.0.0.1:4222"])
    name: Optional[str] = None
    subject_prefix: str = ""
    jetstream_enabled: bool = True
    storage: str = "file"
    replicas: int = 1
    ack_wait_seconds: float = 3600.0
    max_deliver: int = 5
    # Worker queues acknowledge at admission (custom_transport.nats_pull). Not
    # an operator setting; tests shorten it to observe redelivery quickly.
    pool_ack_wait_seconds: float = POOL_ACK_WAIT_SECONDS
    duplicate_window_seconds: float = 600.0
    work_max_age_seconds: Optional[float] = 604800.0
    process_consumer_inactive_threshold_seconds: float = 300.0
    user: Optional[str] = None
    password: Optional[str] = None
    credentials_file: Optional[str] = None
    # This process's protocol 1 runtime id: its NATS reply inbox becomes
    # _INBOX.<runtime>., which the message contract requires (transport.yaml
    # reply_inbox_prefix) so a host's credential can grant it only its own replies.
    # None keeps nats-py's shared _INBOX prefix.
    reply_inbox_runtime: Optional[str] = None
    # Optional nats-py connect timeout (used by TrustReader so an unreachable
    # NATS server fails fast instead of waiting on nats-py's default timeout).
    connect_timeout: Optional[float] = None
    # Reconnect policy after the initial connect succeeds: -1 keeps reconnecting
    # through outages of any length. Not an operator setting; tests and short-lived
    # readers (such as TrustReader) may override reconnect_time_wait_seconds,
    # initial_connect_max_reconnect_attempts, or max_reconnect_attempts.
    max_reconnect_attempts: int = -1
    initial_connect_max_reconnect_attempts: int = DEFAULT_INITIAL_CONNECT_MAX_RECONNECT_ATTEMPTS
    reconnect_time_wait_seconds: float = DEFAULT_RECONNECT_TIME_WAIT_SECONDS

    def __post_init__(self) -> None:
        # nats-py only evicts unreachable servers when max_reconnect_attempts > 0;
        # passing 0 would silently disable the initial connect bound.
        if self.initial_connect_max_reconnect_attempts < 1:
            raise ValueError("initial_connect_max_reconnect_attempts must be at least 1.")
        if self.reconnect_time_wait_seconds < 0:
            raise ValueError("reconnect_time_wait_seconds must be non-negative.")


class NatsTransportAdapter:
    """Small adapter around nats-py that preserves the project message protocol."""

    def __init__(
        self,
        *,
        config: NatsTransportConfig,
        mapper: NatsSubjectMapper,
        logger: Optional[logging.Logger] = None,
        on_unexpected_close: Optional[UnexpectedCloseHandler] = None,
    ) -> None:
        self.config = config
        self.mapper = mapper
        self._logger = logger or logging.getLogger(__name__)
        self._on_unexpected_close: Optional[UnexpectedCloseHandler] = on_unexpected_close
        self._nc: Any = None
        self._js: Any = None
        self._subscriptions: list[SubscriptionHandle] = []
        self._delivery_tasks: set[asyncio.Task[Any]] = set()
        self._closing = False
        self._lifecycle = _ConnectionLifecycle()
        # Receive loops that ended without being asked to (custom_transport.nats_pull).
        self._stopped_receivers: dict[str, StoppedReceiver] = {}
        # The team lead's binding to the dead-letter stream (fetch_dead_letters).
        self._dead_letter_subscriptions: dict[str, Any] = {}

    def set_unexpected_close_handler(
        self, handler: Optional[UnexpectedCloseHandler]
    ) -> None:
        """Install or replace the callback invoked if NATS closes unexpectedly."""

        self._on_unexpected_close = handler

    def _is_lifecycle_stopped(
        self, lifecycle: Optional[_ConnectionLifecycle] = None
    ) -> bool:
        """Whether the adapter or the given connection lifecycle is closing, closed, or aborting."""
        active = self._lifecycle
        if self._closing or active.aborting or active.deliberate_close:
            return True
        if lifecycle is not None and (lifecycle.aborting or lifecycle.deliberate_close):
            return True
        return False

    @property
    def connected(self) -> bool:
        return bool(
            self._nc
            and not self._is_lifecycle_stopped()
            and getattr(self._nc, "is_connected", False)
        )

    def _is_transport_disconnected(self) -> bool:
        """Whether an active client is currently disconnected, aborting, or closing."""
        return self._is_lifecycle_stopped() or (self._nc is not None and not self.connected)

    @property
    def nats_connection(self) -> Any:
        """The open NATS connection, for protocol 1's live messages and records (``custom_transport.protocol1``)."""

        if self._nc is None:
            raise RuntimeError("The NATS transport adapter is not connected.")
        return self._nc

    async def connect(self, *, reconcile_topology: bool = False) -> None:
        try:
            from nats.aio.client import Client as NatsClient
        except (
            ImportError
        ) as exc:  # pragma: no cover - exercised only without optional dependency
            raise RuntimeError(
                "NATS transport selected, but nats-py is not installed. Install requirements.txt first."
            ) from exc

        lifecycle = _ConnectionLifecycle()
        self._lifecycle = lifecycle

        async def _error_cb(exc: Exception) -> None:
            await self._handle_nats_error(lifecycle, exc)

        async def _disconnected_cb() -> None:
            await self._handle_nats_disconnected(lifecycle)

        async def _reconnected_cb() -> None:
            await self._handle_nats_reconnected(lifecycle)

        async def _closed_cb() -> None:
            await self._handle_nats_closed(lifecycle)

        kwargs: dict[str, Any] = {
            "servers": self.config.servers,
            # Keep the initial handshake bounded so unreachable servers or wrong
            # credentials at startup fail cleanly; once connected, switch to
            # config.max_reconnect_attempts (default -1, unlimited).
            "max_reconnect_attempts": self.config.initial_connect_max_reconnect_attempts,
            "reconnect_time_wait": self.config.reconnect_time_wait_seconds,
            "error_cb": _error_cb,
            "disconnected_cb": _disconnected_cb,
            "reconnected_cb": _reconnected_cb,
            "closed_cb": _closed_cb,
        }
        if self.config.name:
            kwargs["name"] = self.config.name
        if self.config.user:
            kwargs["user"] = self.config.user
        if self.config.password:
            kwargs["password"] = self.config.password
        if self.config.credentials_file:
            kwargs["user_credentials"] = self.config.credentials_file
        if self.config.reply_inbox_runtime:
            # Imported here: the contract's generated module costs about half a second to
            # load, which only protocol 1 hosts, which use it anyway, should pay.
            from custom_messages.wire.kinds import REPLY_INBOX_PREFIX

            kwargs["inbox_prefix"] = REPLY_INBOX_PREFIX.format(runtime=self.config.reply_inbox_runtime).encode("ascii")
        if self.config.connect_timeout is not None:
            kwargs["connect_timeout"] = self.config.connect_timeout
        self._closing = False
        nc = NatsClient()
        lifecycle.initial_connecting = True
        lifecycle.connecting_client = nc
        try:
            await nc.connect(**kwargs)
        except BaseException:
            lifecycle.deliberate_close = True
            with contextlib.suppress(Exception):
                await nc.close()
            raise
        finally:
            lifecycle.initial_connecting = False
            lifecycle.connecting_client = None
        self._nc = nc
        lifecycle.reconnect_attempts = 0
        lifecycle.auth_refusals_since_connected = 0
        lifecycle.last_reconnect_log_at = None
        lifecycle.last_reconnect_log_attempt = 0
        options = getattr(self._nc, "options", None)
        if isinstance(options, dict):
            options["max_reconnect_attempts"] = self.config.max_reconnect_attempts
        lifecycle.connected_event.set()
        try:
            if self.config.jetstream_enabled:
                self._js = self._nc.jetstream()
                if reconcile_topology:
                    await self.reconcile_streams()
                else:
                    await self.validate_streams()
        except BaseException:
            lifecycle.deliberate_close = True
            with contextlib.suppress(Exception):
                await self.close()
            raise

    async def _drop_dead_letter_subscription(self, durable: str) -> None:
        subscription = self._dead_letter_subscriptions.pop(durable, None)
        if subscription is None:
            return
        unsubscribe = getattr(subscription, "unsubscribe", None)
        if unsubscribe is None:
            return
        with contextlib.suppress(Exception):
            result = unsubscribe()
            if inspect.isawaitable(result):
                await result

    async def _clear_dead_letter_subscriptions(self) -> None:
        durables = list(self._dead_letter_subscriptions)
        for durable in durables:
            await self._drop_dead_letter_subscription(durable)

    async def close(self) -> None:
        lifecycle = self._lifecycle
        lifecycle.deliberate_close = True
        lifecycle.connected_event.set()
        current = asyncio.current_task()
        validate_task = lifecycle.validate_task
        if validate_task is not None and validate_task is not current:
            if not validate_task.done():
                validate_task.cancel()
            with contextlib.suppress(BaseException):
                await validate_task
        force_close_task = lifecycle.force_close_task
        if (
            force_close_task is not None
            and force_close_task is not current
            and not force_close_task.done()
        ):
            # Let an in-flight abort close finish nc._close() instead of
            # cancelling it mid-teardown and leaking sockets or subscriptions.
            try:
                await asyncio.wait_for(asyncio.shield(force_close_task), timeout=5.0)
            except (asyncio.TimeoutError, Exception):
                force_close_task.cancel()
                with contextlib.suppress(BaseException):
                    await force_close_task
        nc = self._nc
        if nc is None:
            self._subscriptions.clear()
            await self._clear_dead_letter_subscriptions()
            self._js = None
            return
        self._closing = True
        try:
            subscriptions = list(self._subscriptions)
            for subscription in subscriptions:
                try:
                    await subscription.unsubscribe()
                except Exception as exc:
                    self._logger.debug(
                        "Failed to unsubscribe NATS subscription %s: %s",
                        subscription.name,
                        exc,
                    )
            # Unsubscribe cancels the SDK subscription loop but does not join
            # its running callback. Retain resources until admitted writes and
            # callback cleanup have reached a disposition.
            callbacks = self._delivery_tasks - {asyncio.current_task()}
            for callback in callbacks:
                callback.cancel()
            await asyncio.gather(*callbacks, return_exceptions=True)
            await self._clear_dead_letter_subscriptions()
            await self._delete_process_consumers(subscriptions)
            self._subscriptions.clear()
            with contextlib.suppress(Exception):
                nc.options["allow_reconnect"] = False
            if bool(getattr(nc, "is_closed", False)):
                return
            try:
                if bool(getattr(nc, "is_reconnecting", False)) or bool(
                    getattr(nc, "is_connecting", False)
                ):
                    await nc.close()
                else:
                    await nc.drain()
            except Exception as exc:
                if self._is_expected_shutdown_error(exc):
                    self._logger.debug(
                        "NATS connection closed while transport was shutting down: %s",
                        exc,
                    )
                else:
                    self._logger.warning(
                        "NATS drain failed during shutdown; forcing close: %s", exc
                    )
                with contextlib.suppress(Exception):
                    await nc.close()
        finally:
            self._subscriptions.clear()
            self._dead_letter_subscriptions.clear()
            self._nc = None
            self._js = None
            self._closing = False

    async def unsubscribe_consumer_role(self, consumer_role: str) -> int:
        """Stop consuming every subscription with this role; keep the others.

        Shared route consumers (for example a named-type queue group) belong to
        every worker of that type, so this only removes this process's
        subscriptions and never deletes the durable consumer. In-flight
        delivery callbacks are left to finish and acknowledge normally.
        """
        stopped = 0
        for handle in [
            handle
            for handle in self._subscriptions
            if handle.consumer_role == consumer_role
        ]:
            try:
                await handle.unsubscribe()
            except Exception:
                self._logger.warning(
                    "NATS subscription could not be stopped; its messages may "
                    "still arrive. event=nats_unsubscribe_failed subscription=%s "
                    "consumer_role=%s",
                    handle.name,
                    consumer_role,
                    exc_info=True,
                )
                continue
            self._subscriptions.remove(handle)
            stopped += 1
        return stopped

    async def _delete_process_consumers(
        self,
        subscriptions: list[SubscriptionHandle],
    ) -> None:
        """Delete consumers whose identity ends with this process."""

        if self._js is None:
            return
        targets = {
            (
                subscription.consumer_stream_name,
                subscription.consumer_name,
            ): subscription
            for subscription in subscriptions
            if subscription.consumer_scope == ConsumerScope.PROCESS
            and subscription.consumer_stream_name
            and subscription.consumer_name
        }
        if not targets:
            return
        await asyncio.gather(
            *(
                self._delete_process_consumer(
                    stream_name=stream_name,
                    consumer_name=consumer_name,
                    subscription=subscription,
                )
                for (stream_name, consumer_name), subscription in targets.items()
            )
        )

    async def _delete_process_consumer(
        self,
        *,
        stream_name: str,
        consumer_name: str,
        subscription: SubscriptionHandle,
    ) -> None:
        pending = None
        ack_pending = None
        with contextlib.suppress(Exception):
            info = await asyncio.wait_for(
                self._js.consumer_info(stream_name, consumer_name),
                timeout=_CONSUMER_DELETE_TIMEOUT_SECONDS,
            )
            pending = getattr(info, "num_pending", None)
            ack_pending = getattr(info, "num_ack_pending", None)
        try:
            await asyncio.wait_for(
                self._js.delete_consumer(stream_name, consumer_name),
                timeout=_CONSUMER_DELETE_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            if self._is_consumer_not_found(exc):
                return
            self._logger.warning(
                "Failed to delete process-scoped NATS consumer. "
                "event=nats_process_consumer_delete_failed stream_name=%s "
                "consumer_name=%s consumer_role=%s owner_agent_id=%s "
                "num_pending=%s num_ack_pending=%s error=%s",
                stream_name,
                consumer_name,
                subscription.consumer_role,
                subscription.owner_agent_id,
                pending,
                ack_pending,
                exc,
            )
            return
        self._logger.info(
            "Deleted process-scoped NATS consumer. "
            "event=nats_process_consumer_deleted stream_name=%s "
            "consumer_name=%s consumer_role=%s owner_agent_id=%s "
            "num_pending=%s num_ack_pending=%s",
            stream_name,
            consumer_name,
            subscription.consumer_role,
            subscription.owner_agent_id,
            pending,
            ack_pending,
        )

    @staticmethod
    def _is_consumer_not_found(exc: Exception) -> bool:
        if exc.__class__.__name__ in {"NotFoundError", "ConsumerNotFoundError"}:
            return True
        return "consumer not found" in str(exc).lower()

    async def _on_nats_error(self, exc: Exception) -> None:
        await self._handle_nats_error(self._lifecycle, exc)

    async def _handle_nats_error(
        self, lifecycle: _ConnectionLifecycle, exc: Exception
    ) -> None:
        if lifecycle.deliberate_close or self._is_expected_shutdown_error(exc):
            self._logger.debug(
                "NATS client reported expected shutdown connection loss: %s", exc
            )
            return
        if lifecycle.aborting:
            return
        nc = self._nc or lifecycle.connecting_client
        # nats-py flips _status to CONNECTING during _process_connect_init()
        # inside _attempt_reconnect() and restores RECONNECTING only after
        # error_cb returns, so track lifecycle.reconnecting alongside nc.is_reconnecting.
        is_reconnecting = lifecycle.reconnecting or (
            nc is not None and bool(getattr(nc, "is_reconnecting", False))
        )
        if nc is not None and (lifecycle.initial_connecting or is_reconnecting):
            lifecycle.reconnect_attempts += 1
            if _is_credential_refusal(exc):
                lifecycle.auth_refusals_since_connected += 1
                if lifecycle.auth_refusals_since_connected >= _MAX_AUTH_REFUSALS_WITHOUT_CONNECTION:
                    if lifecycle.initial_connecting:
                        self._logger.error(
                            "NATS refused credentials repeatedly during initial connect; aborting connect. "
                            "event=nats_connect_aborted reason=credential_refused client_name=%s "
                            "server=%s attempt=%s refusals_since_connected=%s error=%s",
                            self.config.name or "",
                            _safe_server_label(nc, self.config.servers),
                            lifecycle.reconnect_attempts,
                            lifecycle.auth_refusals_since_connected,
                            format_error_summary(exc),
                        )
                        options = getattr(nc, "options", None)
                        if isinstance(options, dict):
                            options["allow_reconnect"] = False
                        lifecycle.aborting = True
                        return
                    self._logger.error(
                        "NATS refused credentials repeatedly during reconnect; closing client. "
                        "event=nats_reconnect_aborted reason=credential_refused client_name=%s "
                        "server=%s attempt=%s refusals_since_connected=%s error=%s",
                        self.config.name or "",
                        _safe_server_label(nc, self.config.servers),
                        lifecycle.reconnect_attempts,
                        lifecycle.auth_refusals_since_connected,
                        format_error_summary(exc),
                    )
                    self._close_unexpectedly(lifecycle, nc, exc)
                    return
            self._log_thinned_reconnect_error(
                lifecycle, nc, exc, initial_connect=lifecycle.initial_connecting
            )
            return
        self._logger.error("NATS client error: %s", exc, exc_info=exc)

    def _log_thinned_reconnect_error(
        self,
        lifecycle: _ConnectionLifecycle,
        nc: Any,
        exc: Exception,
        *,
        initial_connect: bool = False,
    ) -> None:
        attempt = lifecycle.reconnect_attempts
        now = time.monotonic()
        should_log = (
            attempt == 1
            or (attempt - lifecycle.last_reconnect_log_attempt) >= _RECONNECT_LOG_EVERY_ATTEMPTS
            or lifecycle.last_reconnect_log_at is None
            or (now - lifecycle.last_reconnect_log_at) >= _RECONNECT_LOG_EVERY_SECONDS
        )
        if not should_log:
            return
        lifecycle.last_reconnect_log_at = now
        lifecycle.last_reconnect_log_attempt = attempt
        event = "nats_connect_failed" if initial_connect else "nats_reconnect_failed"
        phase = "initial connect" if initial_connect else "reconnect"
        self._logger.warning(
            "NATS %s attempt failed; retrying. "
            "event=%s client_name=%s server=%s attempt=%s "
            "error_type=%s error=%s",
            phase,
            event,
            self.config.name or "",
            _safe_server_label(nc, self.config.servers),
            attempt,
            type(exc).__name__,
            format_error_summary(exc),
        )

    def _close_unexpectedly(
        self, lifecycle: _ConnectionLifecycle, nc: Any, error: BaseException
    ) -> None:
        if lifecycle.aborting or lifecycle.deliberate_close:
            return
        lifecycle.aborting = True
        lifecycle.fatal_error = error
        lifecycle.connected_event.set()
        options = getattr(nc, "options", None)
        if isinstance(options, dict):
            options["allow_reconnect"] = False
        # Schedule nc.close() outside nats-py's reconnect task so _close() can
        # cleanly cancel _reconnection_task and fire closed_cb once.
        lifecycle.force_close_task = asyncio.create_task(
            self._force_close_client(nc),
            name=f"nats-abort-close:{self.config.name or 'client'}",
        )

    async def _force_close_client(self, nc: Any) -> None:
        with contextlib.suppress(Exception):
            await nc.close()

    async def _handle_nats_disconnected(self, lifecycle: _ConnectionLifecycle) -> None:
        lifecycle.connected_event.clear()
        lifecycle.reconnecting = not lifecycle.deliberate_close and not self._closing
        nc = self._nc
        server = _safe_server_label(nc, self.config.servers)
        last_error = format_error_summary(
            lifecycle.fatal_error or (getattr(nc, "last_error", None) if nc is not None else None)
        )
        if lifecycle.deliberate_close or self._closing:
            self._logger.debug(
                "NATS disconnected during deliberate close. "
                "event=nats_disconnected_deliberate client_name=%s server=%s",
                self.config.name or "",
                server,
            )
            return
        if lifecycle.disconnected_logged:
            # nats-py invokes disconnected_cb again inside _close(); keep logs clean.
            self._logger.debug(
                "NATS reported disconnect again before reconnecting. "
                "event=nats_disconnected_repeat client_name=%s server=%s attempt=%s last_error=%s",
                self.config.name or "",
                server,
                lifecycle.reconnect_attempts,
                last_error,
            )
            return
        lifecycle.disconnected_logged = True
        self._logger.warning(
            "NATS connection lost; reconnecting. "
            "event=nats_disconnected client_name=%s server=%s attempt=%s last_error=%s",
            self.config.name or "",
            server,
            lifecycle.reconnect_attempts,
            last_error,
        )

    async def _handle_nats_reconnected(self, lifecycle: _ConnectionLifecycle) -> None:
        if (
            self._lifecycle is not lifecycle
            or lifecycle.aborting
            or lifecycle.deliberate_close
            or self._closing
        ):
            return
        nc = self._nc
        lifecycle.connected_event.set()
        lifecycle.reconnecting = False
        lifecycle.disconnected_logged = False
        lifecycle.auth_refusals_since_connected = 0
        attempts = lifecycle.reconnect_attempts
        lifecycle.reconnect_attempts = 0
        lifecycle.last_reconnect_log_at = None
        lifecycle.last_reconnect_log_attempt = 0
        stats = getattr(nc, "stats", None)
        reconnects = stats.get("reconnects", 0) if isinstance(stats, dict) else 0
        last_error = format_error_summary(
            getattr(nc, "last_error", None) if nc is not None else None
        )
        self._logger.info(
            "NATS connection restored. "
            "event=nats_reconnected client_name=%s server=%s attempt=%s reconnects=%s last_error=%s",
            self.config.name or "",
            _safe_server_label(nc, self.config.servers),
            attempts,
            reconnects,
            last_error,
        )
        if (
            self.config.jetstream_enabled
            and self._js is not None
            and nc is not None
            and not lifecycle.deliberate_close
            and not self._closing
        ):
            if lifecycle.validate_task is not None and not lifecycle.validate_task.done():
                lifecycle.validate_task.cancel()
            lifecycle.validate_task = asyncio.create_task(
                self._validate_streams_after_reconnect(lifecycle, nc),
                name=f"nats-reconnect-validate:{self.config.name or 'client'}",
            )

    async def _validate_streams_after_reconnect(
        self, lifecycle: _ConnectionLifecycle, nc: Any
    ) -> None:
        attempt = 0
        for delay in (*_RECONNECT_VALIDATE_RETRY_DELAYS_SECONDS, None):
            if (
                lifecycle.deliberate_close
                or lifecycle.aborting
                or self._closing
                or self._nc is not nc
                or not bool(getattr(nc, "is_connected", False))
            ):
                return
            attempt += 1
            try:
                await self.validate_streams()
                return
            except asyncio.CancelledError:
                return
            except NatsTopologyMismatch as exc:
                if lifecycle.deliberate_close or lifecycle.aborting or self._closing or self._nc is not nc:
                    return
                self._logger.error(
                    "JetStream streams are missing or changed after NATS reconnect; closing client "
                    "so the supervisor can restart and re-establish topology. "
                    "event=nats_reconnect_topology_mismatch client_name=%s server=%s attempt=%s error=%s",
                    self.config.name or "",
                    _safe_server_label(nc, self.config.servers),
                    attempt,
                    format_error_summary(exc),
                )
                self._close_unexpectedly(lifecycle, nc, exc)
                return
            except Exception as exc:
                if lifecycle.deliberate_close or lifecycle.aborting or self._closing or self._nc is not nc:
                    return
                if delay is not None:
                    if not bool(getattr(nc, "is_connected", False)):
                        return
                    await asyncio.sleep(delay)
                    continue
                self._logger.warning(
                    "Could not validate JetStream streams after NATS reconnect (%s attempts); "
                    "keeping connection open. event=nats_reconnect_topology_check_failed "
                    "client_name=%s server=%s attempts=%s error=%s",
                    attempt,
                    self.config.name or "",
                    _safe_server_label(nc, self.config.servers),
                    attempt,
                    format_error_summary(exc),
                )
                return

    async def _handle_nats_closed(self, lifecycle: _ConnectionLifecycle) -> None:
        # Unblock any publish waiting for reconnect so it fails immediately.
        lifecycle.connected_event.set()
        lifecycle.reconnecting = False
        nc = self._nc
        server = _safe_server_label(nc, self.config.servers)
        if lifecycle.deliberate_close:
            self._logger.debug(
                "NATS connection closed deliberately. "
                "event=nats_closed_deliberate client_name=%s server=%s",
                self.config.name or "",
                server,
            )
            return
        if lifecycle.unexpected_close_notified:
            return
        lifecycle.unexpected_close_notified = True
        last_error = lifecycle.fatal_error or (
            getattr(nc, "last_error", None) if nc is not None else None
        )
        self._logger.error(
            "NATS connection closed unexpectedly and will not reconnect. "
            "event=nats_closed_unexpected client_name=%s server=%s attempt=%s last_error=%s",
            self.config.name or "",
            server,
            lifecycle.reconnect_attempts,
            format_error_summary(last_error),
        )
        self._dead_letter_subscriptions.clear()
        handler = self._on_unexpected_close
        if handler is None:
            return
        try:
            result = handler(last_error)
            if inspect.isawaitable(result):
                await result
        except Exception:
            self._logger.exception(
                "Unexpected NATS close handler raised an error. "
                "event=nats_unexpected_close_handler_failed client_name=%s",
                self.config.name or "",
            )

    def _is_expected_shutdown_error(self, exc: Exception) -> bool:
        if not self._closing:
            return False
        exc_name = exc.__class__.__name__
        if exc_name in {
            "UnexpectedEOF",
            "ConnectionClosedError",
            "ConnectionReconnectingError",
        }:
            return True
        if isinstance(
            exc, (BrokenPipeError, ConnectionResetError, ConnectionRefusedError)
        ):
            return True
        if isinstance(exc, OSError) and getattr(exc, "errno", None) in {
            errno.ECONNRESET,
            errno.EPIPE,
            errno.ECONNREFUSED,
        }:
            return True
        return False

    def _topology(self) -> NatsStreamTopology:
        return NatsStreamTopology(self.config, self.mapper)

    def stream_names(self) -> tuple[str, ...]:
        """The JetStream streams this team's topology defines, for log lines."""

        return tuple(spec.name for spec in self._topology().specifications())

    async def reconcile_streams(self) -> None:
        if self._js is not None:
            await self._topology().reconcile(self._js, self._logger)

    async def validate_streams(self) -> None:
        if self._js is not None:
            await self._topology().validate(self._js)

    async def _wait_until_connected_for_publish(self) -> tuple[Any, Any]:
        """Wait briefly for a transient reconnect before publishing, or fail fast.

        Handing a message to nats-py while disconnected places it in nats-py's
        outbound buffer and sends it when NATS eventually returns, even hours
        after the caller timed out. Waiting up to PUBLISH_RECONNECT_WAIT_SECONDS
        lets short blips succeed once while longer outages fail cleanly with
        TransportReconnectingError and a pre-send close raises
        TransportClosedBeforeSendError, so callers know zero bytes were sent.
        Returns the live ``(nc, js)`` handles observed once connected.
        """
        lifecycle = self._lifecycle
        nc = self._nc
        if (
            self._is_lifecycle_stopped(lifecycle)
            or nc is None
            or bool(getattr(nc, "is_closed", False))
        ):
            raise TransportClosedBeforeSendError()
        if self.connected:
            return nc, self._js
        event = lifecycle.connected_event
        if not self.connected:
            event.clear()
        nc = self._nc
        if (
            self._is_lifecycle_stopped(lifecycle)
            or nc is None
            or bool(getattr(nc, "is_closed", False))
        ):
            raise TransportClosedBeforeSendError()
        if self.connected:
            return nc, self._js
        try:
            await asyncio.wait_for(event.wait(), timeout=PUBLISH_RECONNECT_WAIT_SECONDS)
        except asyncio.TimeoutError:
            raise TransportReconnectingError() from None
        nc = self._nc
        if (
            self._is_lifecycle_stopped(lifecycle)
            or nc is None
            or bool(getattr(nc, "is_closed", False))
        ):
            raise TransportClosedBeforeSendError()
        if not self.connected:
            raise TransportReconnectingError()
        return nc, self._js

    async def publish(
        self,
        *,
        envelope: MessageEnvelope,
        routing_key: str,
        options: Optional[TransportPublishOptions] = None,
    ) -> Any:
        opts = options or TransportPublishOptions()
        if self._nc is None:
            if self._is_lifecycle_stopped():
                raise TransportClosedBeforeSendError()
            await self.connect()
        if opts.operational:
            subject = self.mapper.operational_subject()
        else:
            subject = self.mapper.route_subject(routing_key, envelope=envelope)
        self._refuse_moved_legacy_publish(
            subject, envelope, operational=bool(opts.operational)
        )
        return await self.publish_subject(
            subject=subject, envelope=envelope, options=opts
        )

    @staticmethod
    def _refuse_moved_legacy_publish(
        subject: str,
        envelope: MessageEnvelope,
        *,
        operational: bool = False,
    ) -> None:
        msg_class = getattr(envelope.msg_content, "message_class", None)
        if not msg_class:
            return
        is_operational = operational or str(subject or "").endswith(".operational")
        if is_operational:
            if msg_class not in _OPERATIONAL_ALLOWED_MESSAGE_CLASSES:
                raise RuntimeError(
                    f"{type(envelope.msg_content).__name__} cannot be published to the "
                    f"legacy operational subject {subject!r}."
                )
            return
        if msg_class in _PROTOCOL1_MOVED_ALWAYS_MESSAGE_CLASSES:
            raise RuntimeError(
                f"{type(envelope.msg_content).__name__} moved to protocol 1 and cannot be "
                f"published to legacy NATS subject {subject!r}."
            )
        if msg_class == "TaskSteering":
            raw_type = getattr(envelope.msg_content, "steering_type", None)
            steering_val = str(getattr(raw_type, "value", raw_type) or "").strip().lower()
            # C48: Decide by message type — refuse moved steering commands (guidance, hold, release)
            # on non-operational legacy subjects, while allowing status / interrupt_request replies
            # to travel back to whichever reply route the caller provided (including custom gateway
            # response queue names in tests or operator config).
            if steering_val not in _GATEWAY_REPLY_STEERING_TYPES:
                raise RuntimeError(
                    f"Non-operational agent-to-agent TaskSteering ({steering_val or 'unknown'}) moved to "
                    f"protocol 1 and cannot be published to legacy NATS subject {subject!r}."
                )

    async def publish_subject(
        self,
        *,
        subject: str,
        envelope: MessageEnvelope,
        options: Optional[TransportPublishOptions] = None,
    ) -> Any:
        opts = options or TransportPublishOptions()
        self._refuse_moved_legacy_publish(
            subject, envelope, operational=bool(opts.operational)
        )
        body = encode_envelope(envelope)
        headers = self._headers_for(envelope, opts)
        # What the agent recorded before this message is on the disk first.
        # Flush before checking connection and capturing local nc/js so a
        # concurrent close() during fsync cannot clear self._nc before publish().
        await before_send()
        if self._nc is None:
            if self._is_lifecycle_stopped():
                raise TransportClosedBeforeSendError()
            await self.connect()
        nc, js = await self._wait_until_connected_for_publish()
        if (
            self.config.jetstream_enabled
            and js is not None
            and opts.durable
            and not opts.operational
        ):
            return await js.publish(subject, body, headers=headers)
        await nc.publish(subject, body, headers=headers)
        return None

    # -- agents' own consumers ----------------------------------------------

    def _consumer_reconciler(self) -> NatsConsumerReconciler:
        return NatsConsumerReconciler(
            jetstream=self._js,
            mapper=self.mapper,
            logger=self._logger,
            server_version=server_version_of(self._nc),
        )

    async def agent_consumers(self) -> tuple[AgentConsumer, ...]:
        """Every agent's mailbox and control consumer of this team on the work stream.

        Empty before the adapter connects. See
        ``NatsConsumerReconciler.agent_consumers``; the team lead removes the
        ones whose agent is gone (``custom_agents.worker_consumer_cleanup``).
        """

        if self._js is None:
            return ()
        return await self._consumer_reconciler().agent_consumers()

    async def stream_consumer_capacity(self) -> StreamConsumerCapacity | None:
        """The team work stream's consumer count and enforced limit (``NatsConsumerReconciler.stream_capacity``)."""

        if self._js is None:
            return None
        return await self._consumer_reconciler().stream_capacity()

    async def delete_agent_consumers(self, consumers: Iterable[AgentConsumer], *, reason: str) -> int:
        """Delete these agent consumers (``NatsConsumerReconciler.delete_agent_consumers``)."""

        if self._js is None:
            return 0
        return await self._consumer_reconciler().delete_agent_consumers(consumers, reason=reason)

    # -- worker queues ------------------------------------------------------

    def worker_queue_consumer_config(self, named_agent_type: str) -> Any:
        """The shared pull consumer of one worker type's queue."""

        return self._consumer_config(
            durable_name=self.worker_queue_durable_name(named_agent_type),
            filter_subject=self.mapper.named_type_work_subject(named_agent_type),
            consumer_scope=ConsumerScope.ROUTE,
            consumer_role=NAMED_WORKER_CONSUMER_ROLE,
            owner_agent_id=None,
            ack_wait_seconds=float(self.config.pool_ack_wait_seconds),
            max_deliver=POOL_MAX_DELIVER,
        )

    def worker_queue_durable_name(self, named_agent_type: str) -> str:
        return self.mapper.durable_name(f"workers_{named_agent_type}")

    async def ensure_worker_queue(self, named_agent_type: str) -> None:
        """Create a worker type's queue consumer before any worker of it runs.

        The pool controller counts waiting tasks from this consumer, so tasks
        for a type with no worker are counted too.
        """

        if self._nc is None:
            await self.connect()
        if self._js is None:
            raise RuntimeError("Worker queues require JetStream.")
        await ensure_pull_consumer(
            self._js,
            stream_name=self.mapper.work_stream_name(),
            config=self.worker_queue_consumer_config(named_agent_type),
            logger=self._logger,
        )

    async def jetstream_account_usage(self) -> Optional[JetStreamAccountUsage]:
        """This account's stored messages and its limits; None while JetStream is not in use here.

        For administrators' Status page (``assistant_gateway.storage_capacity``). One raw
        account information request (``custom_transport.jetstream_account``), because
        nats-py's ``account_info`` drops what the streams set aside. A server that does not
        answer, or answers with an error, raises, so the page can say so.
        """

        if self._js is None or self._nc is None:
            return None
        info = await request_account_info(self._nc)
        limits = info.get("limits") or {}
        return JetStreamAccountUsage(
            storage=int(info.get("storage") or 0),
            memory=int(info.get("memory") or 0),
            max_storage=_positive_limit(limits.get("max_storage")),
            max_memory=_positive_limit(limits.get("max_memory")),
            reserved_storage=reported_bytes(info, "reserved_storage"),
            reserved_memory=reported_bytes(info, "reserved_memory"),
        )

    async def jetstream_streams(self, *, subject: str) -> Optional[JetStreamStreamList]:
        """Each stream with a subject that overlaps ``subject``, its byte limit and what it stores.

        For the gateway's size warning (``assistant_gateway.queue_capacity``): one stream list
        request (``$JS.API.STREAM.LIST``, the size check's grant in the message contract) per
        256 streams, metadata only, never a message. None while JetStream is not in use here;
        a server that does not answer, or answers with an error, raises, so the Status page can
        say the message server is unavailable. Streams the server names as missing are returned
        by name only (``JetStreamStreamList``), so the caller can say they were not measured.
        """

        if self._js is None or self._nc is None:
            return None
        from nats.js.errors import APIError

        streams: dict[str, JetStreamStreamUsage] = {}
        missing: set[str] = set()
        offset = 0
        while True:
            request = json.dumps({"subject": subject, "offset": offset}).encode()
            reply = json.loads(
                (await self._nc.request(STREAM_LIST_SUBJECT, request, timeout=STREAM_LIST_TIMEOUT_SECONDS)).data
            )
            if "error" in reply:
                APIError.from_error(reply["error"])  # raises the error's kind
            page_missing = {str(name) for name in reply.get("missing") or ()}
            page_names: set[str] = set(page_missing)
            for item in reply.get("streams") or []:
                config, state = item.get("config") or {}, item.get("state") or {}
                name = str(config.get("name", ""))
                page_names.add(name)
                if name in page_missing:
                    # A cluster lists a stream whose servers are all offline with its configuration
                    # and no state, and names it as missing too: its size is unknown.
                    continue
                streams[name] = JetStreamStreamUsage(
                    name=name,
                    max_bytes=_positive_limit(config.get("max_bytes")),
                    stored_bytes=int(state.get("bytes") or 0),
                    messages=int(state.get("messages") or 0),
                )
            missing |= page_missing
            # Every stream of the page is listed, named as missing, or both, so the next page
            # starts after this page's distinct names.
            offset += len(page_names)
            if not page_names or offset >= int(reply.get("total") or 0):
                return JetStreamStreamList(streams=list(streams.values()), missing=tuple(sorted(missing)))

    async def protocol1_pool_queue_state(self, named_agent_type: str) -> Optional[ConsumerQueueState]:
        """Waiting tasks, idle workers asking, and handed-out tasks on ``UA1_POOL_WORK_<team>`` via ``CONSUMER.INFO``."""

        if self._nc is None:
            await self.connect()
        if self._js is None:
            return None
        return await protocol1_pool_queue_state(self._js, self.mapper.team_id, named_agent_type)

    async def worker_queue_state(self, named_agent_type: str) -> Optional[ConsumerQueueState]:
        """Waiting tasks, idle workers asking, and handed-out tasks; None if absent."""

        if self._nc is None:
            await self.connect()
        if self._js is None:
            return None
        from nats.js.errors import NotFoundError

        try:
            info = await self._js.consumer_info(
                self.mapper.work_stream_name(),
                self.worker_queue_durable_name(named_agent_type),
            )
        except NotFoundError:
            return None
        return ConsumerQueueState(
            waiting=int(getattr(info, "num_pending", 0) or 0),
            asking=int(getattr(info, "num_waiting", 0) or 0),
            unacknowledged=int(getattr(info, "num_ack_pending", 0) or 0),
        )

    async def oldest_worker_queue_message_at(
        self, named_agent_type: str
    ) -> Optional[datetime]:
        """When the oldest task still in a worker type's queue was published.

        A work-queue stream deletes a message once it is acknowledged, so the
        first message on the type's subject is the one that has waited longest
        (it may be handed out but not yet acknowledged).
        """

        if self._nc is None:
            await self.connect()
        if self._js is None:
            return None
        from nats.js.errors import NotFoundError

        try:
            message = await self._js.get_msg(
                self.mapper.work_stream_name(),
                seq=1,
                subject=self.mapper.named_type_work_subject(named_agent_type),
                next=True,
            )
        except NotFoundError:
            return None
        published = getattr(message, "time", None)
        if isinstance(published, datetime):
            return published if published.tzinfo else published.replace(tzinfo=timezone.utc)
        return None

    def _headers_for(
        self, envelope: MessageEnvelope, options: TransportPublishOptions
    ) -> dict[str, str]:
        headers = {
            "content-type": "application/json",
            "to_routing_path": str(envelope.msg_header.to_routing_path or ""),
            "from_agent_id": str(envelope.msg_header.from_agent_id or ""),
            "message_id": str(envelope.msg_header.message_id or ""),
        }
        idempotency_key = (
            options.idempotency_key
            or envelope.msg_header.idempotency_key
            or envelope.msg_header.outbox_action_id
            or envelope.msg_header.message_id
        )
        if idempotency_key:
            headers["Nats-Msg-Id"] = str(idempotency_key)
        if options.ttl_seconds is not None:
            headers["ttl_seconds"] = str(options.ttl_seconds)
        headers.update({str(k): str(v) for k, v in dict(options.headers or {}).items()})
        return headers

    async def subscribe_route(
        self,
        *,
        name: str,
        routing_key: str,
        handler: DeliveryHandler,
        durable_name: Optional[str] = None,
        delivery: SubscriptionDelivery = SubscriptionDelivery.JETSTREAM_DURABLE,
        consumer_scope: ConsumerScope = ConsumerScope.ROUTE,
        consumer_role: str = "route",
        owner_agent_id: Optional[str] = None,
        fetch_policy: FetchPolicy = FetchPolicy.CONTINUOUS,
        ready: Optional[Callable[[], bool]] = None,
    ) -> SubscriptionHandle:
        subject = self.mapper.route_subject(routing_key)
        return await self.subscribe_subject(
            name=name,
            subject=subject,
            handler=handler,
            durable_name=durable_name,
            logical_route=routing_key,
            delivery=delivery,
            consumer_scope=consumer_scope,
            consumer_role=consumer_role,
            owner_agent_id=owner_agent_id,
            fetch_policy=fetch_policy,
            ready=ready,
        )

    async def subscribe_subject(
        self,
        *,
        name: str,
        subject: str,
        handler: DeliveryHandler,
        durable_name: Optional[str] = None,
        logical_route: Optional[str] = None,
        delivery: SubscriptionDelivery = SubscriptionDelivery.JETSTREAM_DURABLE,
        consumer_scope: ConsumerScope = ConsumerScope.ROUTE,
        consumer_role: str = "subject",
        owner_agent_id: Optional[str] = None,
        fetch_policy: FetchPolicy = FetchPolicy.CONTINUOUS,
        ready: Optional[Callable[[], bool]] = None,
        core_queue_group: Optional[str] = None,
    ) -> SubscriptionHandle:
        """Subscribe one handler.

        Durable JetStream subscriptions are pull consumers (ADR-019, see
        ``custom_transport.nats_pull``). Core NATS subscriptions are delivered
        as they arrive; nothing on JetStream is pushed.
        ``core_queue_group`` lets one of several Core NATS listeners answer a
        live request (nothing is stored, so there is nothing to pull);
        JetStream subscriptions never use deliver groups.
        """

        if self._nc is None:
            await self.connect()
        is_pool = fetch_policy == FetchPolicy.WHEN_READY
        max_deliver = POOL_MAX_DELIVER if is_pool else int(self.config.max_deliver or 1)
        ack_wait = (
            float(self.config.pool_ack_wait_seconds)
            if is_pool
            else float(self.config.ack_wait_seconds)
        )

        async def _deliver(msg: Any) -> None:
            await self._deliver_received(
                msg,
                handler=handler,
                subscription_name=name,
                logical_route=logical_route
                or self.mapper.logical_route_for_subject(
                    getattr(msg, "subject", subject)
                ),
                max_deliver=max_deliver,
                ack_wait_seconds=ack_wait,
                jetstream=self._uses_jetstream(delivery),
            )

        async def _callback(msg: Any) -> None:
            owner = asyncio.current_task()
            assert owner is not None
            if self._closing or self._lifecycle.deliberate_close:
                raise asyncio.CancelledError
            self._delivery_tasks.add(owner)
            try:
                await _deliver(msg)
            finally:
                self._delivery_tasks.discard(owner)
                # A domain callback may consume a child-turn stop signal. It
                # cannot consume cancellation of the transport's own loop.
                if owner.cancelling():
                    raise asyncio.CancelledError

        uses_jetstream = self._uses_jetstream(delivery)
        self._validate_subscription_request(
            name=name,
            subject=subject,
            delivery=delivery,
            durable_name=durable_name,
            fetch_policy=fetch_policy,
            ready=ready,
        )
        if core_queue_group and delivery != SubscriptionDelivery.CORE:
            raise ValueError(
                "Only Core NATS request listeners may share a queue group; "
                "durable work is pulled (ADR-019)."
            )
        if delivery == SubscriptionDelivery.JETSTREAM_DURABLE:
            stream_name = self._stream_name_for_subject(subject)
            runner = PullRunner(
                name=name,
                jetstream=self._js,
                stream_name=stream_name,
                consumer_config=self._consumer_config(
                    durable_name=durable_name,
                    filter_subject=subject,
                    consumer_scope=consumer_scope,
                    consumer_role=consumer_role,
                    owner_agent_id=owner_agent_id,
                    ack_wait_seconds=ack_wait,
                    max_deliver=max_deliver,
                ),
                policy=fetch_policy,
                ready=ready,
                callback=_callback,
                is_closing=lambda: self._closing or self._lifecycle.deliberate_close,
                is_connected=lambda: self.connected,
                is_closed=lambda: self._nc is None or bool(getattr(self._nc, "is_closed", False)),
                logger=self._logger,
                set_aside=lambda message, reason, error: self._set_aside(
                    message, reason=reason, error=error, subscription_name=name
                ),
                on_stopped=self._record_stopped_receiver,
            )
            await runner.start()
            subscription: Any = runner
            consumer_stream_name: Optional[str] = stream_name
            consumer_name: Optional[str] = durable_name
        else:
            (
                subscription,
                consumer_stream_name,
                consumer_name,
            ) = await self._create_push_subscription(
                subject=subject,
                callback=_callback,
                core_queue_group=core_queue_group,
            )
        handle = SubscriptionHandle(
            name=name,
            subject=subject,
            raw_subscription=subscription,
            delivery=delivery,
            consumer_scope=consumer_scope if uses_jetstream else None,
            consumer_stream_name=consumer_stream_name,
            consumer_name=consumer_name,
            consumer_role=consumer_role if uses_jetstream else None,
            owner_agent_id=owner_agent_id if uses_jetstream else None,
        )
        self._subscriptions.append(handle)
        return handle

    @staticmethod
    def _uses_jetstream(delivery: SubscriptionDelivery) -> bool:
        return delivery == SubscriptionDelivery.JETSTREAM_DURABLE

    def _validate_subscription_request(
        self,
        *,
        name: str,
        subject: str,
        delivery: SubscriptionDelivery,
        durable_name: Optional[str],
        fetch_policy: FetchPolicy,
        ready: Optional[Callable[[], bool]],
    ) -> None:
        uses_jetstream = self._uses_jetstream(delivery)
        if uses_jetstream and not self.config.jetstream_enabled:
            raise RuntimeError(
                f"Subscription {name!r} requires JetStream, but JetStream is disabled."
            )
        if uses_jetstream and self._js is None:
            raise RuntimeError(
                f"Subscription {name!r} requires an initialized JetStream context."
            )
        if delivery == SubscriptionDelivery.JETSTREAM_DURABLE and not durable_name:
            raise ValueError("Durable JetStream subscriptions require a durable name.")
        if fetch_policy == FetchPolicy.WHEN_READY and (
            delivery != SubscriptionDelivery.JETSTREAM_DURABLE or ready is None
        ):
            raise ValueError(
                "A worker queue subscription must be durable and say when it is ready."
            )

    async def _create_push_subscription(
        self,
        *,
        subject: str,
        callback: Any,
        core_queue_group: Optional[str],
    ) -> tuple[Any, Optional[str], Optional[str]]:
        """A Core NATS listener: every listener sees every message, nothing is stored or pulled."""

        if core_queue_group:
            subscription = await self._nc.subscribe(subject, queue=core_queue_group, cb=callback)
        else:
            subscription = await self._nc.subscribe(subject, cb=callback)
        return subscription, None, None

    async def _consumer_identity(
        self,
        subscription: Any,
        *,
        subject: str,
        fallback_consumer_name: Optional[str],
    ) -> tuple[Optional[str], Optional[str]]:
        stream_name = self._stream_name_for_subject(subject)
        consumer_name = fallback_consumer_name
        consumer_info = getattr(subscription, "consumer_info", None)
        if consumer_info is None:
            return stream_name, consumer_name
        try:
            info = await consumer_info()
        except Exception as exc:
            self._logger.warning(
                "Could not resolve NATS consumer identity after subscription. "
                "event=nats_consumer_identity_unavailable subject=%s error=%s",
                subject,
                exc,
            )
            return stream_name, consumer_name
        return (
            getattr(info, "stream_name", None) or stream_name,
            getattr(info, "name", None) or consumer_name,
        )

    def _stream_name_for_subject(self, subject: str) -> str:
        return self.mapper.work_stream_name()

    def _ttl_seconds_from_msg(self, msg: Any) -> Optional[float]:
        headers = getattr(msg, "headers", None) or {}
        raw_value = None
        try:
            header_items = dict(headers).items()
        except Exception:
            header_items = []
        for key, value in header_items:
            if str(key).lower() == "ttl_seconds":
                raw_value = value
                break
        if raw_value is None:
            return None
        if isinstance(raw_value, (list, tuple)):
            raw_value = raw_value[0] if raw_value else None
        try:
            ttl_seconds = float(raw_value)
        except (TypeError, ValueError):
            self._logger.warning(
                "Ignoring invalid NATS ttl_seconds header: %r", raw_value
            )
            return None
        if ttl_seconds <= 0:
            return None
        return ttl_seconds

    def _delivery_ttl_expired(
        self, delivery: InboundDelivery, ttl_seconds: float
    ) -> bool:
        raw_timestamp = getattr(delivery.envelope.msg_header, "timestamp", None)
        if not raw_timestamp:
            return False
        try:
            created_at = datetime.fromisoformat(
                str(raw_timestamp).replace("Z", "+00:00")
            )
        except ValueError:
            self._logger.debug(
                "Could not parse message timestamp for TTL enforcement: %r",
                raw_timestamp,
            )
            return False
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) - created_at > timedelta(seconds=ttl_seconds)

    def _consumer_config(
        self,
        *,
        durable_name: Optional[str],
        filter_subject: Optional[str],
        consumer_scope: ConsumerScope,
        consumer_role: str,
        owner_agent_id: Optional[str],
        ack_wait_seconds: float,
        max_deliver: int,
    ) -> Any:
        try:
            from nats.js.api import AckPolicy, ConsumerConfig
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Installed nats-py does not expose JetStream consumer API classes."
            ) from exc
        kwargs: dict[str, Any] = {
            "ack_policy": AckPolicy.EXPLICIT,
            "ack_wait": float(ack_wait_seconds),
            "max_deliver": int(max_deliver or 1),
        }
        if durable_name:
            kwargs["durable_name"] = durable_name
            kwargs["name"] = durable_name
        if filter_subject:
            kwargs["filter_subject"] = filter_subject
        if consumer_scope == ConsumerScope.PROCESS:
            threshold = float(self.config.process_consumer_inactive_threshold_seconds)
            if threshold <= 0:
                raise ValueError(
                    "process_consumer_inactive_threshold_seconds must be positive."
                )
            kwargs["inactive_threshold"] = threshold
        kwargs["metadata"] = {
            "ua.managed": "true",
            "ua.schema": CONSUMER_METADATA_SCHEMA,
            "ua.team_id": self.mapper.team_id,
            "ua.consumer_scope": consumer_scope.value,
            "ua.consumer_role": str(consumer_role or "subject"),
            "ua.owner_agent_id": str(owner_agent_id or ""),
        }
        return ConsumerConfig(**kwargs)

    async def _deliver_received(
        self,
        msg: Any,
        *,
        handler: DeliveryHandler,
        subscription_name: str,
        logical_route: str,
        max_deliver: int,
        ack_wait_seconds: float,
        jetstream: bool,
    ) -> None:
        """Decode one received message, drop it if expired, and hand it to its handler."""

        delivery_record = await self._decode_or_settle(
            msg,
            subscription_name=subscription_name,
            logical_route=logical_route,
            max_deliver=max_deliver,
            ack_wait_seconds=ack_wait_seconds,
            jetstream=jetstream,
        )
        if delivery_record is None:
            return
        ttl_seconds = self._ttl_seconds_from_msg(msg)
        if ttl_seconds is not None and self._delivery_ttl_expired(
            delivery_record, ttl_seconds
        ):
            await delivery_record.term(f"expired ttl_seconds={ttl_seconds:g}")
            self._logger.info(
                "Terminated expired NATS message subject=%s route=%s ttl_seconds=%s",
                delivery_record.transport_subject,
                delivery_record.logical_route,
                ttl_seconds,
            )
            return
        await handler(delivery_record)

    async def _decode_or_settle(
        self,
        msg: Any,
        *,
        subscription_name: str,
        logical_route: str,
        max_deliver: int,
        ack_wait_seconds: float,
        jetstream: bool,
    ) -> Optional[InboundDelivery]:
        """Decode one received message, or settle one this release cannot read.

        A message that fails to decode (malformed JSON, or a message type or
        field value another release added or removed) is a property of that
        message, not of this receiver: it is logged without its content and
        given back with a delay so a receiver that can read it may take it,
        until its last allowed delivery ends it. Returns None for such a
        message. Core NATS messages cannot be given back; they are dropped.
        """

        try:
            return self._delivery_from_msg(
                msg,
                logical_route=logical_route,
                max_deliver=max_deliver if jetstream else None,
                ack_wait_seconds=ack_wait_seconds if jetstream else None,
            )
        except ValueError as exc:
            # ValueError covers JSON errors, Pydantic validation errors and the
            # codec's missing-identity check.
            summary = _decode_error_summary(exc)
            raw_data = getattr(msg, "data", b"")
            legacy_context = jetstream and _has_legacy_signed_context(raw_data)
            if legacy_context:
                # Pre-protocol-1 signed contexts can never decode on this release; set
                # aside once on first delivery instead of redelivering in a loop (C07).
                stored = await self._set_aside(
                    msg,
                    reason=REASON_UNDECODABLE,
                    error=f"legacy_signed_context: {summary}",
                    subscription_name=subscription_name,
                )
                if stored:
                    try:
                        await before_send()
                    except Exception:
                        with contextlib.suppress(Exception):
                            await msg.nak(delay=UNHANDLED_RETURN_DELAY_SECONDS)
                        outcome = RETURNED
                    else:
                        with contextlib.suppress(Exception):
                            await msg.term()
                        outcome = ENDED
                else:
                    if not self._is_transport_disconnected():
                        with contextlib.suppress(Exception):
                            await msg.nak(delay=UNHANDLED_RETURN_DELAY_SECONDS)
                    outcome = RETURNED
            else:
                outcome = (
                    await return_or_end(
                        msg,
                        max_deliver=max_deliver,
                        set_aside=lambda: self._set_aside(
                            msg, reason=REASON_UNDECODABLE, error=summary, subscription_name=subscription_name
                        ),
                        is_disconnected=self._is_transport_disconnected,
                    )
                    if jetstream
                    else _DROPPED
                )
            message_id, message_class = _undecodable_identity(raw_data)
            self._logger.error(
                "Received a message this release cannot read. "
                "event=%s subscription=%s subject=%s "
                "message_id=%s message_class=%s delivery=%s max_deliver=%s "
                "outcome=%s error=%s",
                "nats_message_legacy_context_set_aside" if legacy_context else "nats_message_undecodable",
                subscription_name,
                getattr(msg, "subject", ""),
                message_id,
                message_class,
                delivery_count(msg) if jetstream else None,
                max_deliver if jetstream else None,
                outcome,
                summary,
            )
            return None

    async def _set_aside(
        self, msg: Any, *, reason: str, error: str, subscription_name: str
    ) -> bool:
        """Copy a message about to be ended to the dead-letter stream; True when stored.

        The raw record keeps original bytes/non-reserved headers without added
        overhead. A separate diagnostic record points to it, so an original
        already at the broker size limit cannot close the receiver connection.
        Stable subjects retain one raw record per copy; diagnostic publications
        deduplicate by that copy's identity, including across stream restarts.
        """

        copy = _dead_letter_copy(
            msg, reason=reason, error=error, receiver=subscription_name
        )
        raw_subject = self.mapper.dead_letter_raw_subject(copy.copy_id)
        target = self.mapper.dead_letter_notice_subject(copy.copy_id)
        copy.headers[HEADER_RAW_SUBJECT] = raw_subject
        try:
            if self._js is None:
                raise RuntimeError("JetStream is not connected.")
            await self._publish_dead_letter(
                raw_subject,
                bytes(getattr(msg, "data", b"") or b""),
                headers=copy.original_headers or None,
            )
            # Only report a copy after its unchanged original is stored.
            await self._publish_dead_letter(target, b"", headers=copy.headers)
        except Exception as exc:
            self._logger.error(
                "Could not finish setting a message aside before ending it. "
                "event=nats_dead_letter_failed subscription=%s subject=%s stream_sequence=%s "
                "message_id=%s message_class=%s reason=%s error_type=%s raw_subject=%s",
                subscription_name,
                copy.original_subject,
                copy.stream_sequence or None,
                copy.message_id,
                copy.message_class,
                reason,
                type(exc).__name__,
                raw_subject,
            )
            return False
        self._logger.warning(
            "Set a message aside before ending it; administrators are told. "
            "event=nats_message_dead_lettered subscription=%s subject=%s stream_sequence=%s "
            "message_id=%s message_class=%s reason=%s dead_letter_subject=%s",
            subscription_name,
            copy.original_subject,
            copy.stream_sequence or None,
            copy.message_id,
            copy.message_class,
            reason,
            target,
        )
        return True

    async def _publish_dead_letter(
        self, subject: str, payload: bytes, *, headers: Optional[dict[str, str]]
    ) -> None:
        from nats.errors import MaxPayloadError

        await before_send()
        nc, js = await self._wait_until_connected_for_publish()
        if js is None:
            raise RuntimeError("JetStream is not connected.")
        if _nats_payload_size(payload, headers) > nc.max_payload:
            # Reject locally. An oversized HPUB closes the shared connection
            # before nats-py's body-only size check can protect the receivers.
            raise MaxPayloadError
        await js.publish(subject, payload, headers=headers)

    def _record_stopped_receiver(self, subscription: str, error: Optional[BaseException]) -> None:
        self._stopped_receivers[subscription] = StoppedReceiver(
            subscription=subscription,
            stopped_at=datetime.now(timezone.utc),
            error_type=type(error).__name__ if error is not None else None,
        )

    def stopped_receivers(self) -> tuple[StoppedReceiver, ...]:
        """Receive loops of this adapter that ended without being asked to."""

        return tuple(self._stopped_receivers.values())

    async def fetch_dead_letters(
        self, *, consumer_route: str, batch: int = 20, timeout_seconds: float = 0.5
    ) -> list[DeadLetterRecord]:
        """New set-aside messages for one durable reader (the team lead's watch).

        The reader acknowledges each record after it told people, so a record
        whose report failed comes back on the next call. Records carry
        identifiers only (``DeadLetterRecord``). It never connects: the agent's
        start does, and until then there is nothing to read.
        """

        if self._js is None:
            return []
        stream = self.mapper.dead_letter_stream_name()
        durable = self.mapper.durable_name(consumer_route)
        subscription = self._dead_letter_subscriptions.get(durable)
        if subscription is None:
            config = self._consumer_config(
                durable_name=durable,
                filter_subject=self.mapper.dead_letter_notice_subjects(),
                consumer_scope=ConsumerScope.ROUTE,
                consumer_role=consumer_route,
                owner_agent_id=None,
                ack_wait_seconds=float(self.config.pool_ack_wait_seconds),
                # A report that keeps failing must still be retried.
                max_deliver=-1,
            )
            await ensure_pull_consumer(self._js, stream_name=stream, config=config, logger=self._logger)
            subscription = await self._js.pull_subscribe_bind(durable=durable, stream=stream)
            self._dead_letter_subscriptions[durable] = subscription
        try:
            # The reader runs on every scheduler pass, and a fetch from an empty
            # stream waits its whole timeout; one quick question avoids that.
            info = await self._js.consumer_info(stream, durable)
        except Exception:
            # Bind again next time (the consumer may have been deleted).
            await self._drop_dead_letter_subscription(durable)
            raise
        if not (info.num_pending or info.num_ack_pending):
            return []
        try:
            messages = await subscription.fetch(batch, timeout=timeout_seconds)
        except TimeoutError:
            return []
        except Exception:
            await self._drop_dead_letter_subscription(durable)
            raise
        records = []
        for message in messages:
            try:
                sequence = int(message.metadata.sequence.stream)
                waiting_after = int(message.metadata.num_pending or 0)
            except Exception:
                sequence, waiting_after = 0, 0

            async def ack_after_barrier(message: Any = message) -> None:
                # The notice the reader stored about it is on the disk first.
                await before_send()
                await message.ack()

            records.append(
                DeadLetterRecord.from_headers(
                    dict(getattr(message, "headers", None) or {}),
                    stream_sequence=sequence,
                    ack=ack_after_barrier,
                    waiting_after=waiting_after,
                )
            )
        return records

    def _delivery_from_msg(
        self,
        msg: Any,
        *,
        logical_route: str,
        max_deliver: Optional[int] = None,
        ack_wait_seconds: Optional[float] = None,
    ) -> InboundDelivery:
        envelope = decode_envelope(msg.data)
        metadata = None
        try:
            metadata = msg.metadata
        except Exception:
            metadata = None
        redelivery_count = None
        if metadata is not None:
            redelivery_count = max(
                0, int(getattr(metadata, "num_delivered", 1) or 1) - 1
            )

        async def _ack() -> None:
            ack = getattr(msg, "ack", None)
            if ack is not None:
                # Whatever handling this message recorded is on the disk first.
                await before_send()
                try:
                    await ack()
                except Exception as exc:
                    if exc.__class__.__name__ != "NotJSMessageError":
                        raise

        async def _nak(delay_seconds: Optional[float] = None) -> None:
            nak = getattr(msg, "nak", None)
            if nak is None:
                return
            try:
                if delay_seconds is None:
                    await nak()
                else:
                    await nak(delay=delay_seconds)
            except Exception as exc:
                if exc.__class__.__name__ != "NotJSMessageError":
                    raise

        async def _term(reason: Optional[str] = None) -> None:
            term = getattr(msg, "term", None)
            if term is None:
                await _ack()
                return
            await before_send()
            try:
                await term(reason=reason)
            except TypeError:
                await term()
            except Exception as exc:
                if exc.__class__.__name__ != "NotJSMessageError":
                    raise

        async def _in_progress() -> None:
            progress = getattr(msg, "in_progress", None)
            if progress is not None:
                try:
                    await progress()
                except Exception as exc:
                    if exc.__class__.__name__ != "NotJSMessageError":
                        raise

        return InboundDelivery(
            envelope=envelope,
            logical_route=logical_route,
            transport_subject=getattr(msg, "subject", ""),
            transport_message_id=getattr(metadata, "sequence", None)
            if metadata is not None
            else None,
            redelivery_count=redelivery_count,
            source_queue_name=logical_route,
            max_deliver=max_deliver,
            ack_wait_seconds=ack_wait_seconds,
            stored_at=_metadata_stored_at(metadata),
            _ack=_ack,
            _nak=_nak,
            _term=_term,
            _in_progress=_in_progress,
        )

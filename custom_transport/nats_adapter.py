"""NATS connection lifecycle, protocol 1 JetStream helpers, and stopped-receiver registry."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import inspect
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Optional
from urllib.parse import urlsplit

from custom_transport.dead_letters import StoppedReceiver
from custom_transport.jetstream_account import reported_bytes, request_account_info
from custom_transport.unexpected_close import (
    UnexpectedCloseHandler,
    format_error_summary,
)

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
_CREDENTIAL_REFUSAL_MARKERS = (
    "authorization violation",
    "authentication expired",
    "authentication revoked",
)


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
    force_close_task: Optional[asyncio.Task[Any]] = None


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
    """Own a process's NATS connection, protocol 1 JetStream queries, and stopped-receiver registry."""

    def __init__(
        self,
        *,
        config: NatsTransportConfig,
        team_id: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
        on_unexpected_close: Optional[UnexpectedCloseHandler] = None,
    ) -> None:
        self.config = config
        self.team_id = str(team_id or "")
        self._logger = logger or logging.getLogger(__name__)
        self._on_unexpected_close: Optional[UnexpectedCloseHandler] = on_unexpected_close
        self._nc: Any = None
        self._js: Any = None
        self._closing = False
        self._lifecycle = _ConnectionLifecycle()
        # Protocol 1 durable receive loops that ended without being asked to; guarded
        # by a lock because AgentProcessHost's loop records stops while the agent's
        # thread reads status_findings (C02).
        self._stopped_receivers_lock = threading.Lock()
        self._stopped_receivers: dict[str, StoppedReceiver] = {}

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
    def is_closing(self) -> bool:
        """Whether this adapter is deliberately closing or has closed deliberately."""

        return bool(self._closing or self._lifecycle.deliberate_close)

    @property
    def connected(self) -> bool:
        return bool(
            self._nc
            and not self._is_lifecycle_stopped()
            and getattr(self._nc, "is_connected", False)
        )

    @property
    def nats_connection(self) -> Any:
        """The open NATS connection, for protocol 1's live messages and records (``custom_transport.protocol1``)."""

        if self._nc is None:
            raise RuntimeError("The NATS transport adapter is not connected.")
        return self._nc

    async def connect(self) -> None:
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
        with self._stopped_receivers_lock:
            self._stopped_receivers.clear()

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

            kwargs["inbox_prefix"] = REPLY_INBOX_PREFIX.format(
                runtime=self.config.reply_inbox_runtime
            ).encode("ascii")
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
        if self.config.jetstream_enabled:
            self._js = self._nc.jetstream()

    async def close(self) -> None:
        lifecycle = self._lifecycle
        lifecycle.deliberate_close = True
        current = asyncio.current_task()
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
            self._js = None
            return
        self._closing = True
        try:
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
            self._nc = None
            self._js = None
            self._closing = False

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

    async def _handle_nats_closed(self, lifecycle: _ConnectionLifecycle) -> None:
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

    async def protocol1_pool_queue_state(
        self, named_agent_type: str, *, team_id: Optional[str] = None
    ) -> Optional[ConsumerQueueState]:
        """Waiting tasks, idle workers asking, and handed-out tasks on ``UA1_POOL_WORK_<team>`` via ``CONSUMER.INFO``."""

        if self._nc is None:
            await self.connect()
        if self._js is None:
            return None
        resolved_team = str(team_id or self.team_id or "").strip()
        if not resolved_team:
            raise ValueError("team_id is required to inspect protocol 1 pool queue state.")
        return await protocol1_pool_queue_state(self._js, resolved_team, named_agent_type)

    def record_stopped_receiver(
        self, subscription: str, exc: Optional[BaseException]
    ) -> None:
        """Record a protocol 1 durable receive loop that ended unexpectedly (thread-safe)."""

        entry = StoppedReceiver(
            subscription=subscription,
            stopped_at=datetime.now(timezone.utc),
            error_type=type(exc).__name__ if exc is not None else None,
        )
        with self._stopped_receivers_lock:
            self._stopped_receivers[subscription] = entry

    def clear_stopped_receiver(self, subscription: str) -> None:
        """Clear a previously recorded stopped-receiver entry once its receiver starts cleanly."""

        with self._stopped_receivers_lock:
            self._stopped_receivers.pop(subscription, None)

    def stopped_receivers(self) -> tuple[StoppedReceiver, ...]:
        """Receive loops of this adapter's process that ended without being asked to."""

        with self._stopped_receivers_lock:
            return tuple(self._stopped_receivers.values())

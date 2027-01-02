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
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Iterable,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    TypeGuard,
)
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from custom_transport.protocol1.nats_jwt import NatsSigningKey
    from custom_transport.protocol1.nats_operator import HostBootstrapNatsCredential

from custom_transport.dead_letters import StoppedReceiver
from custom_transport.jetstream_account import reported_bytes, request_account_info
from custom_transport.tls_policy import prepare_nats_tls_options
from custom_transport.unexpected_close import (
    UnexpectedCloseHandler,
    format_error_summary,
)
from ua_kernel.nats_endpoints import (
    is_local_nats_endpoint,
    nats_endpoint_host,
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
    try:
        parsed = urlsplit(raw_url) if isinstance(raw_url, str) else raw_url
        scheme = getattr(parsed, "scheme", None) or "nats"
        hostname = getattr(parsed, "hostname", None)
        port = getattr(parsed, "port", None)
    except ValueError:
        return "unknown"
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


class NatsJwtCredentialSource:
    """Thread-safe mutable NATS operator-mode JWT + NKey source for ``nats-py`` callbacks (C06/ARCH-02).

    Push mode (``update()``) and pull mode (``refresh_fn``) are mutually exclusive so an explicit
    ``rotate_credentials(new_jwt, new_key)`` is never silently overwritten by a pull callback.

    ``nats-py``'s ``Client._connect_command()`` invokes ``signature_cb(nonce)`` first and
    ``user_jwt_cb()`` immediately afterwards. Snapshot the active JWT during ``signature_cb``
    under the lock and never overwrite an in-flight ``_handshake_jwt`` during ``update()``,
    preventing a ``sig``/``jwt`` mismatch if a rotation races mid-CONNECT.
    """

    def __init__(
        self,
        jwt: str = "",
        signing_key: Optional["NatsSigningKey"] = None,
        *,
        refresh_fn: Optional[Callable[[], tuple[str, "NatsSigningKey"]]] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        if refresh_fn is None and (not jwt or signing_key is None):
            raise ValueError("NatsJwtCredentialSource requires either (jwt, signing_key) or refresh_fn.")
        if refresh_fn is not None and (jwt or signing_key is not None):
            raise ValueError("NatsJwtCredentialSource cannot combine push (jwt, signing_key) with pull refresh_fn.")
        self._lock = threading.Lock()
        self._logger = logger or logging.getLogger(__name__)
        self._jwt: str = jwt
        self._signing_key: Optional["NatsSigningKey"] = signing_key
        self._refresh_fn = refresh_fn
        self._handshake_jwt: Optional[str] = None
        self._handshake_generation: int = 0
        self._generation: int = 1
        self._last_presented_generation: int = 0
        self._last_presented_jwt: str = ""

    @property
    def is_pull_backed(self) -> bool:
        return self._refresh_fn is not None

    @property
    def current_generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def last_presented_generation(self) -> int:
        with self._lock:
            return self._last_presented_generation

    @property
    def last_presented_jwt(self) -> str:
        with self._lock:
            return self._last_presented_jwt

    def update(self, jwt: str, signing_key: "NatsSigningKey") -> int:
        """Atomically replace the active JWT and user NKey on a push-backed source."""

        if self._refresh_fn is not None:
            raise RuntimeError(
                "Cannot call update() on a refresh_fn-backed NatsJwtCredentialSource; use refresh_credentials()."
            )
        if not jwt:
            raise ValueError("JWT must be non-empty.")
        with self._lock:
            self._jwt = jwt
            self._signing_key = signing_key
            self._generation += 1
            return self._generation

    def next_refresh_generation(self) -> int:
        """Return the generation that the next successful pull refresh will reach."""

        if self._refresh_fn is None:
            raise RuntimeError(
                "Cannot call refresh_credentials() on a push-backed NatsJwtCredentialSource; use rotate_credentials()."
            )
        with self._lock:
            return self._generation + 1

    def _pull_locked(self) -> None:
        assert self._refresh_fn is not None
        try:
            jwt, key = self._refresh_fn()
            if not jwt:
                raise ValueError("refresh_fn returned an empty JWT")
        except Exception as exc:
            if self._jwt and self._signing_key is not None:
                self._logger.warning(
                    "NATS credential refresh callback failed; reusing cached credential for reconnect. "
                    "event=nats_credential_refresh_fallback error_type=%s error=%s",
                    type(exc).__name__,
                    format_error_summary(exc),
                )
                return
            from nats import errors as nats_errors

            raise nats_errors.Error(
                f"nats: credential refresh failed: {type(exc).__name__}: {exc}"
            ) from exc
        self._jwt = jwt
        self._signing_key = key
        self._generation += 1

    def signature_cb(self, nonce: str | bytes) -> bytes:
        """Sign the server's CONNECT nonce and pin the paired JWT for the immediate ``user_jwt_cb`` call."""

        with self._lock:
            if self._refresh_fn is not None:
                self._pull_locked()
            if self._signing_key is None or not self._jwt:
                from nats import errors as nats_errors

                raise nats_errors.Error("nats: no NATS JWT/signing key available for CONNECT handshake")
            sig = self._signing_key.sign_nonce(nonce)
            self._handshake_jwt = self._jwt
            self._handshake_generation = self._generation
            return sig

    def user_jwt_cb(self) -> bytes:
        """Return the JWT paired with the most recent ``signature_cb`` call (or the current JWT)."""

        with self._lock:
            token = self._handshake_jwt
            presented_gen = self._handshake_generation
            self._handshake_jwt = None
            self._handshake_generation = 0
            if not token:
                if self._refresh_fn is not None and not self._jwt:
                    self._pull_locked()
                token = self._jwt
                presented_gen = self._generation
            if not token:
                from nats import errors as nats_errors

                raise nats_errors.Error("nats: no NATS JWT available for CONNECT handshake")
            if presented_gen >= self._last_presented_generation:
                self._last_presented_generation = presented_gen
                self._last_presented_jwt = token
            return token.encode("ascii")


@contextlib.asynccontextmanager
async def bootstrap_join_connection(
    servers: Iterable[str],
    runtime: str,
    bootstrap_cred: "HostBootstrapNatsCredential",
    *,
    name: Optional[str] = None,
    connect_timeout: Optional[float] = None,
    max_connect_attempts: int = 10,
    retry_delay_seconds: float = 0.25,
    tls_ca_cert_path: Optional[Path | str] = None,
    tls_client_cert_path: Optional[Path | str] = None,
    tls_client_key_path: Optional[Path | str] = None,
    tls_check_hostname: bool = True,
) -> AsyncIterator[Any]:
    """Open a short-lived ``joining_host`` NATS connection on ``_INBOX.<runtime>.join`` and always close it.

    Enforces contract README line 1687: a joined host never reuses ``_INBOX.<runtime>.join.>``
    after ``host.join`` completes. Enforces remote NATS TLS policy before opening any socket
    and fails immediately on plaintext non-loopback endpoints or missing CA certificates.
    Boundedly retries transient TCP/connect errors while NATS is starting (C16), while failing
    immediately on credential refusals.
    """

    validated_servers, tls_context = prepare_nats_tls_options(
        servers,
        ca_cert_path=tls_ca_cert_path,
        client_cert_path=tls_client_cert_path,
        client_key_path=tls_client_key_path,
        check_hostname=tls_check_hostname,
        allow_loopback_plaintext=True,
    )

    from nats.aio.client import Client as NatsClient

    source = NatsJwtCredentialSource(bootstrap_cred.jwt, bootstrap_cred.signing_key())
    attempts = max(1, int(max_connect_attempts))
    nc: Any = None
    last_error: Optional[BaseException] = None
    for attempt in range(attempts):
        auth_refused = False

        async def _on_error(exc: Exception) -> None:
            nonlocal auth_refused
            if _is_credential_refusal(exc):
                auth_refused = True

        kwargs: dict[str, Any] = {
            "servers": list(validated_servers),
            "allow_reconnect": False,
            "inbox_prefix": f"_INBOX.{runtime}.join".encode("ascii"),
            "user_jwt_cb": source.user_jwt_cb,
            "signature_cb": source.signature_cb,
            "error_cb": _on_error,
        }
        if name:
            kwargs["name"] = name
        if connect_timeout is not None:
            kwargs["connect_timeout"] = connect_timeout
        if tls_context is not None:
            kwargs["tls"] = tls_context
        candidate = NatsClient()
        try:
            await candidate.connect(**kwargs)
            nc = candidate
            break
        except BaseException as exc:
            with contextlib.suppress(Exception):
                await candidate.close()
            if isinstance(exc, asyncio.CancelledError) or auth_refused or _is_credential_refusal(exc):
                raise
            last_error = exc
            if attempt + 1 >= attempts:
                raise
            await asyncio.sleep(retry_delay_seconds)
    if nc is None:
        raise RuntimeError(f"bootstrap_join_connection failed: {last_error}")
    try:
        yield nc
    finally:
        with contextlib.suppress(Exception):
            await nc.close()


@dataclass
class _ConnectionLifecycle:
    """Per-connect() state so late callbacks from an old client cannot race a new one."""

    deliberate_close: bool = False
    unexpected_close_notified: bool = False
    initial_connecting: bool = False
    connecting_client: Any = None
    reconnecting: bool = False
    disconnected_logged: bool = False
    saw_unplanned_disconnect: bool = False
    aborting: bool = False
    credential_rotating: bool = False
    rotation_pending: bool = False
    rotation_pending_base_generation: int = 0
    rotation_ready_event: Optional[asyncio.Event] = None
    reconnect_event: Optional[asyncio.Event] = None
    reconnect_attempts: int = 0
    auth_refusals_since_connected: int = 0
    last_reconnect_log_at: Optional[float] = None
    last_reconnect_log_attempt: int = 0
    fatal_error: Optional[BaseException] = None
    force_close_task: Optional[asyncio.Task[Any]] = None
    tls_enabled: bool = False


def _make_operator_nats_client(
    base_cls: Any,
    *,
    lifecycle: _ConnectionLifecycle,
    credential_source: NatsJwtCredentialSource,
    logger: logging.Logger,
) -> Any:
    """Wrap ``nats.aio.client.Client`` so planned key-rotation revocations reconnect instead of closing (F1).

    Upstream ``nats-py`` treats ``-ERR 'User Authentication Revoked'`` and ``-ERR 'User Authentication
    Expired'`` as terminal errors in ``Client._process_err()``, scheduling ``_close(Client.CLOSED)``
    without reconnecting. During an armed planned rotation (or pull-backed JWT expiry), convert that
    server error into ``_process_op_err()`` reconnect so the client keeps its subscriptions alive and
    reconnects with the new JWT; unplanned revocations still close fatally via ``super()._process_err``.
    """

    if not isinstance(base_cls, type) or not hasattr(base_cls, "_process_err"):
        return base_cls()

    class _OperatorNatsClient(base_cls):  # type: ignore[misc]
        async def _process_err(self, err_msg: str) -> None:
            lower = str(err_msg or "").lower()
            is_revoked = "user authentication revoked" in lower
            is_expired = "user authentication expired" in lower
            if is_revoked:
                was_planned = lifecycle.rotation_pending
                base_gen = lifecycle.rotation_pending_base_generation
                ready_event = lifecycle.rotation_ready_event
                if was_planned and ready_event is not None:
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(ready_event.wait(), timeout=5.0)
                if lifecycle.credential_rotating or (
                    was_planned and credential_source.current_generation > base_gen
                ):
                    from nats import errors as nats_errors

                    prot_err = err_msg.strip("'")
                    logger.debug(
                        "NATS revoked superseded key during planned rotation; reconnecting with new credential. "
                        "event=nats_planned_rotation_revocation_reconnect error=%s",
                        prot_err,
                    )
                    await self._process_op_err(nats_errors.Error(f"nats: {prot_err}"))
                    return
            elif is_expired and (
                lifecycle.rotation_pending
                or lifecycle.credential_rotating
                or credential_source.is_pull_backed
            ):
                from nats import errors as nats_errors

                prot_err = err_msg.strip("'")
                logger.warning(
                    "NATS user JWT expired; reconnecting to present refreshed credential. "
                    "event=nats_expired_jwt_reconnect error=%s",
                    prot_err,
                )
                await self._process_op_err(nats_errors.Error(f"nats: {prot_err}"))
                return
            await super()._process_err(err_msg)

    return _OperatorNatsClient()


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
# Hard cap on stream-list pagination rounds (256 pages * 256 streams = 65,536 streams) so a
# malformed server reply cannot keep jetstream_streams() looping forever.
_MAX_STREAM_LIST_PAGES = 256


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
    # Dynamic operator-mode JWT + NKey source for user_jwt_cb/signature_cb auth and live rotation.
    credential_source: Optional[NatsJwtCredentialSource] = None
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
    # Optional TLS settings applied when servers use tls:// (ignored on loopback-only nats://).
    tls_ca_cert_path: Optional[Path] = None
    tls_client_cert_path: Optional[Path] = None
    tls_client_key_path: Optional[Path] = None
    tls_check_hostname: bool = True

    def __post_init__(self) -> None:
        # nats-py only evicts unreachable servers when max_reconnect_attempts > 0;
        # passing 0 would silently disable the initial connect bound.
        if self.initial_connect_max_reconnect_attempts < 1:
            raise ValueError("initial_connect_max_reconnect_attempts must be at least 1.")
        if self.reconnect_time_wait_seconds < 0:
            raise ValueError("reconnect_time_wait_seconds must be non-negative.")


def _optional_path(value: Optional[Path | str]) -> Optional[Path]:
    if value is None:
        return None
    text = str(value).strip()
    return Path(text) if text else None


_UNREADABLE_SERVER_ENDPOINT = "<unreadable>"


def _server_endpoint_text(raw: Any) -> str:
    """Normalize a NATS URL string, ParseResult, or URL-like object without leaking credentials."""

    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw.strip()
    if getattr(raw, "hostname", None):
        return _strip_url_credentials(raw)
    if hasattr(raw, "geturl"):
        return str(raw.geturl()).strip()
    return _UNREADABLE_SERVER_ENDPOINT


def _disallowed_plaintext_hosts(nc: Any, *, tls_enabled: bool) -> list[str]:
    """Return non-loopback hosts reported on a plaintext client's connected or discovered servers."""

    if tls_enabled or nc is None:
        return []
    candidates: list[str] = []
    connected = getattr(nc, "connected_url", None)
    if connected is not None:
        candidates.append(_server_endpoint_text(connected))
    discovered = getattr(nc, "discovered_servers", None)
    if discovered:
        for item in discovered:
            candidates.append(_server_endpoint_text(item))
    disallowed: list[str] = []
    for text in candidates:
        if not text:
            continue
        if text == _UNREADABLE_SERVER_ENDPOINT:
            if _UNREADABLE_SERVER_ENDPOINT not in disallowed:
                disallowed.append(_UNREADABLE_SERVER_ENDPOINT)
            continue
        if not is_local_nats_endpoint(text):
            host = nats_endpoint_host(text)
            if host not in disallowed:
                disallowed.append(host)
    return disallowed


def _plaintext_cluster_refusal_error(hosts: Sequence[str]) -> ValueError:
    joined = ", ".join(hosts)
    return ValueError(
        f"Plaintext loopback NATS connection received non-loopback server address(es) ({joined}); "
        "refusing to connect or reconnect across machines without TLS. "
        "Set no_advertise: true in the NATS server cluster block, or switch all NATS servers to tls://."
    )


class NatsTlsSettingsView(Protocol):
    """Structural contract for the ``tls`` sub-object of transport settings."""

    ca_cert_path: Any
    client_cert_path: Any
    client_key_path: Any
    check_hostname: Any


class NatsTransportSettingsView(Protocol):
    """Structural contract for transport settings accepted without importing ``runtime_settings``."""

    nats_servers: Optional[Sequence[str]]
    nats_url: Optional[str]
    nats_name: Optional[str]
    subject_prefix: str
    jetstream_enabled: bool
    storage: str
    replicas: int
    ack_wait_seconds: float
    max_deliver: int
    duplicate_window_seconds: float
    work_max_age_seconds: Optional[float]
    process_consumer_inactive_threshold_seconds: float
    tls: NatsTlsSettingsView


_TRANSPORT_SETTINGS_ATTRS: tuple[str, ...] = (
    "nats_servers",
    "nats_url",
    "nats_name",
    "subject_prefix",
    "jetstream_enabled",
    "storage",
    "replicas",
    "ack_wait_seconds",
    "max_deliver",
    "duplicate_window_seconds",
    "work_max_age_seconds",
    "process_consumer_inactive_threshold_seconds",
    "tls",
)
_TLS_SETTINGS_ATTRS: tuple[str, ...] = (
    "ca_cert_path",
    "client_cert_path",
    "client_key_path",
    "check_hostname",
)


def _is_transport_settings_view(obj: object) -> TypeGuard[NatsTransportSettingsView]:
    """Verify ``obj`` satisfies ``NatsTransportSettingsView`` including a well-shaped ``tls``."""

    if not all(hasattr(obj, attr) for attr in _TRANSPORT_SETTINGS_ATTRS):
        return False
    tls = getattr(obj, "tls", None)
    return tls is not None and all(hasattr(tls, attr) for attr in _TLS_SETTINGS_ATTRS)


@dataclass(frozen=True)
class NatsTlsOptions:
    """Typed NATS TLS client options passed into ``nats_transport_config_from_settings``."""

    ca_cert_path: Optional[Path] = None
    client_cert_path: Optional[Path] = None
    client_key_path: Optional[Path] = None
    check_hostname: bool = True

    @classmethod
    def from_transport_settings(cls, transport: NatsTransportSettingsView) -> "NatsTlsOptions":
        tls = transport.tls
        return cls(
            ca_cert_path=_optional_path(tls.ca_cert_path),
            client_cert_path=_optional_path(tls.client_cert_path),
            client_key_path=_optional_path(tls.client_key_path),
            check_hostname=bool(tls.check_hostname),
        )

    @classmethod
    def from_mapping(cls, raw: Optional[Mapping[str, Any]]) -> "NatsTlsOptions":
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"NatsTlsOptions.from_mapping expects a mapping, got {type(raw).__name__}."
            )
        unknown = set(raw) - {
            "ca_cert_path",
            "client_cert_path",
            "client_key_path",
            "check_hostname",
        }
        if unknown:
            raise ValueError(
                f"Unrecognized NATS TLS option key(s): {', '.join(sorted(unknown))}."
            )
        return cls(
            ca_cert_path=_optional_path(raw.get("ca_cert_path")),
            client_cert_path=_optional_path(raw.get("client_cert_path")),
            client_key_path=_optional_path(raw.get("client_key_path")),
            check_hostname=bool(raw.get("check_hostname", True)),
        )


def nats_transport_config_from_settings(
    transport: NatsTransportSettingsView | NatsTlsOptions,
    *,
    servers: Optional[Iterable[str]] = None,
    name: Optional[str] = None,
    subject_prefix: Optional[str] = None,
    jetstream_enabled: Optional[bool] = None,
    storage: Optional[str] = None,
    replicas: Optional[int] = None,
    ack_wait_seconds: Optional[float] = None,
    max_deliver: Optional[int] = None,
    duplicate_window_seconds: Optional[float] = None,
    work_max_age_seconds: Optional[float] = None,
    process_consumer_inactive_threshold_seconds: Optional[float] = None,
    credential_source: Optional[NatsJwtCredentialSource] = None,
    reply_inbox_runtime: Optional[str] = None,
    connect_timeout: Optional[float] = None,
    max_reconnect_attempts: int = -1,
    initial_connect_max_reconnect_attempts: int = DEFAULT_INITIAL_CONNECT_MAX_RECONNECT_ATTEMPTS,
    reconnect_time_wait_seconds: float = DEFAULT_RECONNECT_TIME_WAIT_SECONDS,
) -> NatsTransportConfig:
    """Shared factory building ``NatsTransportConfig`` from ``TransportSettings`` or ``NatsTlsOptions``."""

    kwargs: dict[str, Any] = {
        "credential_source": credential_source,
        "reply_inbox_runtime": reply_inbox_runtime,
        "connect_timeout": connect_timeout,
        "max_reconnect_attempts": max_reconnect_attempts,
        "initial_connect_max_reconnect_attempts": initial_connect_max_reconnect_attempts,
        "reconnect_time_wait_seconds": reconnect_time_wait_seconds,
    }
    if isinstance(transport, NatsTlsOptions):
        tls = transport
        if servers is None:
            raise ValueError(
                "servers must be passed explicitly when building NatsTransportConfig from NatsTlsOptions."
            )
        kwargs["servers"] = list(servers)
        optional_overrides = {
            "name": name,
            "subject_prefix": subject_prefix,
            "jetstream_enabled": jetstream_enabled,
            "storage": storage,
            "replicas": replicas,
            "ack_wait_seconds": ack_wait_seconds,
            "max_deliver": max_deliver,
            "duplicate_window_seconds": duplicate_window_seconds,
            "work_max_age_seconds": work_max_age_seconds,
            "process_consumer_inactive_threshold_seconds": (
                process_consumer_inactive_threshold_seconds
            ),
        }
        for key, value in optional_overrides.items():
            if value is not None:
                kwargs[key] = value
    elif _is_transport_settings_view(transport):
        tls = NatsTlsOptions.from_transport_settings(transport)
        kwargs["servers"] = (
            list(servers)
            if servers is not None
            else list(
                transport.nats_servers
                or ([transport.nats_url] if transport.nats_url else ["nats://127.0.0.1:4222"])
            )
        )
        kwargs["name"] = transport.nats_name if name is None else name
        kwargs["subject_prefix"] = str(
            transport.subject_prefix if subject_prefix is None else subject_prefix
        )
        kwargs["jetstream_enabled"] = bool(
            transport.jetstream_enabled if jetstream_enabled is None else jetstream_enabled
        )
        kwargs["storage"] = str(transport.storage if storage is None else storage)
        kwargs["replicas"] = int(transport.replicas if replicas is None else replicas)
        kwargs["ack_wait_seconds"] = float(
            transport.ack_wait_seconds if ack_wait_seconds is None else ack_wait_seconds
        )
        kwargs["max_deliver"] = int(
            transport.max_deliver if max_deliver is None else max_deliver
        )
        kwargs["duplicate_window_seconds"] = float(
            transport.duplicate_window_seconds
            if duplicate_window_seconds is None
            else duplicate_window_seconds
        )
        kwargs["work_max_age_seconds"] = (
            transport.work_max_age_seconds
            if work_max_age_seconds is None
            else work_max_age_seconds
        )
        kwargs["process_consumer_inactive_threshold_seconds"] = float(
            transport.process_consumer_inactive_threshold_seconds
            if process_consumer_inactive_threshold_seconds is None
            else process_consumer_inactive_threshold_seconds
        )
    else:
        raise TypeError(
            "nats_transport_config_from_settings expects TransportSettings or NatsTlsOptions, "
            f"got {type(transport).__name__}."
        )

    return NatsTransportConfig(
        **kwargs,
        tls_ca_cert_path=tls.ca_cert_path,
        tls_client_cert_path=tls.client_cert_path,
        tls_client_key_path=tls.client_key_path,
        tls_check_hostname=tls.check_hostname,
    )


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
        self._credential_source: Optional[NatsJwtCredentialSource] = config.credential_source
        self._rotation_lock: Optional[asyncio.Lock] = None
        self._rotation_lock_loop: Optional[asyncio.AbstractEventLoop] = None
        # Protocol 1 durable receive loops that ended without being asked to; guarded
        # by a lock because AgentProcessHost's loop records stops while the agent's
        # thread reads status_findings (C02).
        self._stopped_receivers_lock = threading.Lock()
        self._stopped_receivers: dict[str, StoppedReceiver] = {}
        self._reconnect_callbacks: list[Callable[[], Any]] = []

    def set_unexpected_close_handler(
        self, handler: Optional[UnexpectedCloseHandler]
    ) -> None:
        """Install or replace the callback invoked if NATS closes unexpectedly."""

        self._on_unexpected_close = handler

    @property
    def has_credential_source(self) -> bool:
        """Whether this adapter authenticates via a mutable operator-mode ``NatsJwtCredentialSource``."""

        return self._credential_source is not None

    def set_credential_source(self, source: Optional[NatsJwtCredentialSource]) -> None:
        """Attach an operator-mode ``NatsJwtCredentialSource`` before ``connect()``."""

        self._credential_source = source

    def _get_rotation_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._rotation_lock is None or self._rotation_lock_loop is not loop:
            self._rotation_lock = asyncio.Lock()
            self._rotation_lock_loop = loop
        return self._rotation_lock

    @property
    def planned_rotation_armed(self) -> bool:
        """Whether a planned key-rotating credential swap is currently in flight (C31)."""

        return self._lifecycle.rotation_pending

    @contextlib.asynccontextmanager
    async def planned_credential_rotation(self) -> AsyncIterator[None]:
        """Arm the connection for an in-flight key-rotating renewal/join whose old key may be revoked (F1).

        When the authority flushes a key-rotating reply and immediately revokes the old NATS user
        key over ``$SYS.REQ.CLAIMS.UPDATE``, ``nats-server`` sends ``-ERR 'User Authentication Revoked'``
        right behind the reply frame. While armed, ``_OperatorNatsClient._process_err`` waits briefly
        for ``rotate_credentials()`` to install the new key and reconnects cleanly instead of letting
        ``nats-py`` permanently close the client and fire ``on_unexpected_close``.
        """

        lifecycle = self._lifecycle
        source = self._credential_source
        base_gen = source.current_generation if source is not None else 0
        ready = asyncio.Event()
        prev_pending = lifecycle.rotation_pending
        prev_base = lifecycle.rotation_pending_base_generation
        prev_ready = lifecycle.rotation_ready_event
        lifecycle.rotation_pending = True
        lifecycle.rotation_pending_base_generation = base_gen
        lifecycle.rotation_ready_event = ready
        try:
            yield
        finally:
            lifecycle.rotation_pending = prev_pending
            lifecycle.rotation_pending_base_generation = prev_base
            lifecycle.rotation_ready_event = prev_ready
            ready.set()

    async def _reconnect_until_generation(
        self,
        target_gen: int,
        *,
        timeout: float,
    ) -> None:
        """Force/await an in-place reconnect until ``_credential_source`` presents ``target_gen``."""

        nc = self._nc
        lifecycle = self._lifecycle
        source = self._credential_source
        if nc is None or source is None:
            return
        if (
            bool(getattr(nc, "is_closed", False))
            or lifecycle.aborting
            or lifecycle.deliberate_close
            or self._closing
        ):
            raise RuntimeError("NATS connection is closed and cannot rotate credentials.")
        options = getattr(nc, "options", None)
        if isinstance(options, dict) and options.get("allow_reconnect") is False:
            raise RuntimeError("NATS connection has allow_reconnect=False and cannot rotate credentials.")
        lifecycle.auth_refusals_since_connected = 0
        lifecycle.credential_rotating = True
        deadline = time.monotonic() + timeout
        event = asyncio.Event()
        lifecycle.reconnect_event = event
        try:
            for _attempt in range(2):
                if (
                    source.last_presented_generation >= target_gen
                    and bool(getattr(nc, "is_connected", False))
                ):
                    break
                event.clear()
                if bool(getattr(nc, "is_connected", False)):
                    await nc.force_reconnect()
                remaining = max(0.05, deadline - time.monotonic())
                await asyncio.wait_for(event.wait(), timeout=remaining)
                if (
                    bool(getattr(nc, "is_closed", False))
                    or lifecycle.aborting
                    or lifecycle.deliberate_close
                ):
                    raise RuntimeError("NATS connection closed while rotating credentials.")
                if source.last_presented_generation >= target_gen:
                    break
            if source.last_presented_generation < target_gen:
                raise RuntimeError(
                    "NATS reconnect completed without presenting the updated credentials."
                )
        finally:
            lifecycle.credential_rotating = False
            if lifecycle.reconnect_event is event:
                lifecycle.reconnect_event = None

    async def rotate_credentials(
        self,
        new_jwt: str,
        new_signing_key: "NatsSigningKey",
        *,
        reconnect: bool = True,
        timeout: float = 15.0,
    ) -> None:
        """Atomically switch push-backed operator-mode NATS credentials and reconnect in place (C06).

        Keeps the exact ``nats.aio.client.Client`` instance so active protocol 1 receivers,
        outboxes, ``LiveHost`` subscriptions, ``SingleInstanceLock``, and KV watches stay
        intact and automatically re-subscribe on the new credential.
        """

        async with self._get_rotation_lock():
            if self._credential_source is None:
                if self._nc is not None:
                    raise RuntimeError(
                        "Cannot rotate credentials on a connected NatsTransportAdapter without a credential_source."
                    )
                self._credential_source = NatsJwtCredentialSource(new_jwt, new_signing_key)
                return
            target_gen = self._credential_source.update(new_jwt, new_signing_key)
            if self._lifecycle.rotation_ready_event is not None:
                self._lifecycle.rotation_ready_event.set()
            if not reconnect or self._nc is None:
                return
            await self._reconnect_until_generation(target_gen, timeout=timeout)

    async def refresh_credentials(
        self,
        *,
        reconnect: bool = True,
        timeout: float = 15.0,
    ) -> str:
        """Reconnect a pull-backed (``refresh_fn``) credential source and return the presented JWT (ARCH-02)."""

        async with self._get_rotation_lock():
            if self._credential_source is None:
                raise RuntimeError("Cannot refresh credentials on a NatsTransportAdapter without a credential_source.")
            target_gen = self._credential_source.next_refresh_generation()
            if self._lifecycle.rotation_ready_event is not None:
                self._lifecycle.rotation_ready_event.set()
            if not reconnect or self._nc is None:
                return self._credential_source.last_presented_jwt
            await self._reconnect_until_generation(target_gen, timeout=timeout)
            return self._credential_source.last_presented_jwt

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
    def last_connect_refused_credentials(self) -> bool:
        """Whether the most recent connect() failed because NATS refused credentials."""

        err = self._lifecycle.fatal_error
        return err is not None and _is_credential_refusal(err)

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
        validated_servers, tls_context = prepare_nats_tls_options(
            self.config.servers,
            ca_cert_path=self.config.tls_ca_cert_path,
            client_cert_path=self.config.tls_client_cert_path,
            client_key_path=self.config.tls_client_key_path,
            check_hostname=self.config.tls_check_hostname,
            allow_loopback_plaintext=True,
        )

        try:
            from nats.aio.client import Client as NatsClient
        except (
            ImportError
        ) as exc:  # pragma: no cover - exercised only without optional dependency
            raise RuntimeError(
                "NATS transport selected, but nats-py is not installed. Install requirements.txt first."
            ) from exc

        previous_nc = self._nc
        previous_lifecycle = self._lifecycle
        if previous_nc is not None:
            previous_lifecycle.deliberate_close = True
            self._nc = None
            self._js = None
            with contextlib.suppress(Exception):
                await previous_nc.close()

        uses_tls = tls_context is not None or any(
            (urlsplit(ep).scheme or "").lower() == "tls" for ep in validated_servers
        )
        lifecycle = _ConnectionLifecycle(tls_enabled=uses_tls)
        self._lifecycle = lifecycle
        with self._stopped_receivers_lock:
            self._stopped_receivers.clear()

        async def _error_cb(exc: Exception) -> None:
            await self._handle_nats_error(lifecycle, exc)

        async def _disconnected_cb() -> None:
            await self._handle_nats_disconnected(lifecycle)

        async def _reconnected_cb() -> None:
            await self._handle_nats_reconnected(lifecycle)

        async def _discovered_server_cb() -> None:
            await self._handle_nats_discovered_server(lifecycle)

        async def _closed_cb() -> None:
            await self._handle_nats_closed(lifecycle)

        kwargs: dict[str, Any] = {
            "servers": list(validated_servers),
            # Keep the initial handshake bounded so unreachable servers or wrong
            # credentials at startup fail cleanly; once connected, switch to
            # config.max_reconnect_attempts (default -1, unlimited).
            "max_reconnect_attempts": self.config.initial_connect_max_reconnect_attempts,
            "reconnect_time_wait": self.config.reconnect_time_wait_seconds,
            "error_cb": _error_cb,
            "disconnected_cb": _disconnected_cb,
            "reconnected_cb": _reconnected_cb,
            "discovered_server_cb": _discovered_server_cb,
            "closed_cb": _closed_cb,
        }
        if tls_context is not None:
            kwargs["tls"] = tls_context
        if self.config.name:
            kwargs["name"] = self.config.name
        if self._credential_source is not None:
            kwargs["user_jwt_cb"] = self._credential_source.user_jwt_cb
            kwargs["signature_cb"] = self._credential_source.signature_cb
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
        nc = (
            _make_operator_nats_client(
                NatsClient,
                lifecycle=lifecycle,
                credential_source=self._credential_source,
                logger=self._logger,
            )
            if self._credential_source is not None
            else NatsClient()
        )
        lifecycle.initial_connecting = True
        lifecycle.connecting_client = nc
        try:
            await nc.connect(**kwargs)
            disallowed = _disallowed_plaintext_hosts(nc, tls_enabled=uses_tls)
            if disallowed:
                raise _plaintext_cluster_refusal_error(disallowed)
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
        if self._lifecycle is not lifecycle:
            return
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
                superseded_in_flight = (
                    lifecycle.rotation_pending
                    and self._credential_source is not None
                    and self._credential_source.current_generation <= lifecycle.rotation_pending_base_generation
                )
                if not superseded_in_flight:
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
                        lifecycle.fatal_error = exc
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
        if self._lifecycle is not lifecycle:
            return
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
        if lifecycle.credential_rotating or lifecycle.rotation_pending:
            self._logger.debug(
                "NATS disconnected for scheduled credential rotation; reconnecting. "
                "event=nats_disconnected_credential_rotation client_name=%s server=%s",
                self.config.name or "",
                server,
            )
            return
        lifecycle.saw_unplanned_disconnect = True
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

    async def _handle_nats_discovered_server(
        self, lifecycle: _ConnectionLifecycle
    ) -> None:
        if (
            self._lifecycle is not lifecycle
            or lifecycle.tls_enabled
            or lifecycle.aborting
            or lifecycle.deliberate_close
            or self._closing
        ):
            return
        nc = self._nc or lifecycle.connecting_client
        disallowed = _disallowed_plaintext_hosts(nc, tls_enabled=False)
        if disallowed and nc is not None:
            err = _plaintext_cluster_refusal_error(disallowed)
            self._logger.error(
                "Plaintext loopback NATS connection discovered non-loopback cluster peer(s); closing. "
                "event=nats_plaintext_discovered_remote_refused client_name=%s hosts=%s error=%s",
                self.config.name or "",
                ",".join(disallowed),
                err,
            )
            self._close_unexpectedly(lifecycle, nc, err)

    async def _handle_nats_reconnected(self, lifecycle: _ConnectionLifecycle) -> None:
        if (
            self._lifecycle is not lifecycle
            or lifecycle.aborting
            or lifecycle.deliberate_close
            or self._closing
        ):
            return
        nc = self._nc
        if not lifecycle.tls_enabled and nc is not None:
            disallowed = _disallowed_plaintext_hosts(nc, tls_enabled=False)
            if disallowed:
                err = _plaintext_cluster_refusal_error(disallowed)
                self._logger.error(
                    "Plaintext loopback NATS connection reconnected to non-loopback server(s); closing. "
                    "event=nats_plaintext_reconnect_remote_refused client_name=%s hosts=%s error=%s",
                    self.config.name or "",
                    ",".join(disallowed),
                    err,
                )
                self._close_unexpectedly(lifecycle, nc, err)
                return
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
        if lifecycle.credential_rotating:
            self._logger.debug(
                "NATS credential rotation reconnect complete. "
                "event=nats_reconnected_credential_rotation client_name=%s server=%s reconnects=%s",
                self.config.name or "",
                _safe_server_label(nc, self.config.servers),
                reconnects,
            )
        else:
            self._logger.info(
                "NATS connection restored. "
                "event=nats_reconnected client_name=%s server=%s attempt=%s reconnects=%s last_error=%s",
                self.config.name or "",
                _safe_server_label(nc, self.config.servers),
                attempts,
                reconnects,
                last_error,
            )
        if lifecycle.reconnect_event is not None:
            lifecycle.reconnect_event.set()
        # C38: Fire reconnect callbacks on any unplanned reconnect, including when credential
        # renewal started while the link was already down (credential_rotating=True after disconnect).
        should_fire_reconnect = (not lifecycle.credential_rotating) or lifecycle.saw_unplanned_disconnect
        lifecycle.saw_unplanned_disconnect = False
        if should_fire_reconnect:
            for cb in tuple(self._reconnect_callbacks):
                try:
                    res = cb()
                    if asyncio.iscoroutine(res) or hasattr(res, "__await__"):
                        await res
                except Exception:  # noqa: BLE001
                    self._logger.warning(
                        "NATS reconnect callback failed. event=nats_reconnect_callback_failed client_name=%s",
                        self.config.name or "",
                        exc_info=True,
                    )

    def add_reconnect_callback(self, callback: Callable[[], Any]) -> None:
        """Register a listener invoked when the NATS client restores a non-rotation connection (C02)."""

        if callback not in self._reconnect_callbacks:
            self._reconnect_callbacks.append(callback)

    def remove_reconnect_callback(self, callback: Callable[[], Any]) -> None:
        """Unregister a reconnect listener."""

        with contextlib.suppress(ValueError):
            self._reconnect_callbacks.remove(callback)

    async def _handle_nats_closed(self, lifecycle: _ConnectionLifecycle) -> None:
        lifecycle.reconnecting = False
        if lifecycle.reconnect_event is not None:
            lifecycle.reconnect_event.set()
        if self._lifecycle is not lifecycle:
            return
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
        pages = 0
        while True:
            if pages >= _MAX_STREAM_LIST_PAGES:
                raise ValueError(
                    f"JetStream stream list pagination exceeded {_MAX_STREAM_LIST_PAGES} pages."
                )
            pages += 1
            request = json.dumps({"subject": subject, "offset": offset}).encode()
            reply = json.loads(
                (await self._nc.request(STREAM_LIST_SUBJECT, request, timeout=STREAM_LIST_TIMEOUT_SECONDS)).data
            )
            if not isinstance(reply, dict):
                raise ValueError(
                    f"JetStream stream list returned non-object JSON ({type(reply).__name__})."
                )
            if "error" in reply:
                error_payload = reply["error"]
                if not isinstance(error_payload, dict):
                    raise ValueError(
                        f"JetStream stream list returned malformed error payload ({type(error_payload).__name__})."
                    )
                APIError.from_error(error_payload)  # raises the error's kind
            page_missing = {str(name) for name in reply.get("missing") or ()}
            page_names: set[str] = set(page_missing)
            missing |= page_missing
            for name in page_missing:
                streams.pop(name, None)
            for item in reply.get("streams") or []:
                if not isinstance(item, dict):
                    continue
                config, state = item.get("config") or {}, item.get("state") or {}
                name = str(config.get("name", ""))
                page_names.add(name)
                if name in missing:
                    # A cluster lists a stream whose servers are all offline with its configuration
                    # and no state, and names it as missing too: its size is unknown.
                    continue
                streams[name] = JetStreamStreamUsage(
                    name=name,
                    max_bytes=_positive_limit(config.get("max_bytes")),
                    stored_bytes=int(state.get("bytes") or 0),
                    messages=int(state.get("messages") or 0),
                )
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

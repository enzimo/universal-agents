"""NATS implementation of the gateway manager runtime port."""

from __future__ import annotations

import asyncio
import logging
import secrets
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from runtime_settings.instance_config import GatewayInstanceConfig
from custom_transport.nats_adapter import (
    JetStreamAccountUsage,
    JetStreamStreamList,
    NatsTlsOptions,
    NatsTransportAdapter,
    nats_transport_config_from_settings,
)
from custom_transport.nats_pull import UNHANDLED_RETURN_DELAY_SECONDS
from custom_transport.unexpected_close import UnexpectedCloseHandler

if TYPE_CHECKING:
    from assistant_gateway.message_host import GatewayMessageHost

logger = logging.getLogger(__name__)

# How long the response receiver waits before it offers again a message whose
# handling failed. A message left on a closed reply wait is retried on the same
# schedule (assistant_gateway.application.reply_leftovers), so the gateway reads
# it here: the gateway itself does not import the transport.
HANDLING_RETRY_DELAY_SECONDS = UNHANDLED_RETURN_DELAY_SECONDS


@dataclass(frozen=True)
class NatsGatewayManagerRuntimeSettings:
    """NATS settings owned by the concrete manager runtime adapter."""

    instance_name: str
    response_route: str
    team_id: str
    servers: tuple[str, ...]
    name: str
    subject_prefix: str
    jetstream_enabled: bool
    storage: str
    replicas: int
    ack_wait_seconds: float
    max_deliver: int
    duplicate_window_seconds: float
    work_max_age_seconds: float | None
    process_consumer_inactive_threshold_seconds: float
    layout_root: Path | None = None
    tls_ca_cert_path: str | None = None
    tls_client_cert_path: str | None = None
    tls_client_key_path: str | None = None
    tls_check_hostname: bool = True

    @classmethod
    def from_gateway_config(
        cls,
        config: GatewayInstanceConfig,
    ) -> "NatsGatewayManagerRuntimeSettings":
        transport = config.transport
        servers = tuple(
            transport.nats_servers
            or ([transport.nats_url] if transport.nats_url else [])
        )
        return cls(
            instance_name=config.instance_name,
            response_route=config.manager.response_queue_name,
            team_id=config.manager.team_id,
            servers=servers,
            name=transport.nats_name or f"{config.instance_name}-gateway",
            subject_prefix=transport.subject_prefix,
            jetstream_enabled=transport.jetstream_enabled,
            storage=transport.storage,
            replicas=transport.replicas,
            ack_wait_seconds=transport.ack_wait_seconds,
            max_deliver=transport.max_deliver,
            duplicate_window_seconds=transport.duplicate_window_seconds,
            work_max_age_seconds=transport.work_max_age_seconds,
            process_consumer_inactive_threshold_seconds=(
                transport.process_consumer_inactive_threshold_seconds
            ),
            layout_root=config.instance_root_path,
            tls_ca_cert_path=transport.tls.ca_cert_path,
            tls_client_cert_path=transport.tls.client_cert_path,
            tls_client_key_path=transport.tls.client_key_path,
            tls_check_hostname=transport.tls.check_hostname,
        )


class NatsGatewayManagerRuntime:
    """Own gateway NATS connection, protocol 1 host lifecycle, and JetStream inspection."""

    def __init__(
        self,
        *,
        settings: NatsGatewayManagerRuntimeSettings,
        adapter: NatsTransportAdapter | None = None,
        message_host: "GatewayMessageHost | None" = None,
        on_unexpected_close: UnexpectedCloseHandler | None = None,
    ) -> None:
        self.settings = settings
        # The gateway service's protocol 1 host; None in every other process that opens a
        # gateway (assistant_gateway.message_host).
        self.message_host = message_host
        if adapter is not None:
            self._adapter = adapter
            if on_unexpected_close is not None:
                adapter.set_unexpected_close_handler(on_unexpected_close)
        else:
            self._adapter = NatsTransportAdapter(
                config=nats_transport_config_from_settings(
                    NatsTlsOptions(
                        ca_cert_path=(
                            Path(settings.tls_ca_cert_path)
                            if settings.tls_ca_cert_path
                            else None
                        ),
                        client_cert_path=(
                            Path(settings.tls_client_cert_path)
                            if settings.tls_client_cert_path
                            else None
                        ),
                        client_key_path=(
                            Path(settings.tls_client_key_path)
                            if settings.tls_client_key_path
                            else None
                        ),
                        check_hostname=settings.tls_check_hostname,
                    ),
                    servers=settings.servers,
                    name=settings.name,
                    subject_prefix=settings.subject_prefix,
                    jetstream_enabled=settings.jetstream_enabled,
                    storage=settings.storage,
                    replicas=settings.replicas,
                    ack_wait_seconds=settings.ack_wait_seconds,
                    max_deliver=settings.max_deliver,
                    duplicate_window_seconds=settings.duplicate_window_seconds,
                    work_max_age_seconds=settings.work_max_age_seconds,
                    process_consumer_inactive_threshold_seconds=(
                        settings.process_consumer_inactive_threshold_seconds
                    ),
                    # The host's requests take their replies on its own inbox, which its
                    # credential may be limited to (custom_transport.protocol1.live).
                    reply_inbox_runtime=(
                        message_host.runtime if message_host is not None else None
                    ),
                ),
                team_id=settings.team_id,
                on_unexpected_close=on_unexpected_close,
            )
        # One-shot CLI UserGateway runs (adapter is None and message_host is None) connect
        # lazily only when NATS inspection is actually used, authenticating with an ephemeral
        # operator-mode CLI JWT on _INBOX.cli-<id>.> so local storage commands never require
        # NATS and never collide with the running gateway service's _INBOX.gateway.> (C04).
        self._lazy_cli_connect = adapter is None and message_host is None
        self._cli_connect_lock: asyncio.Lock | None = None
        self._cli_connect_lock_loop: asyncio.AbstractEventLoop | None = None
        # Lifecycle-started flag: True between connect() and close(). Kept distinct
        # from live connectivity so a transient reconnect does not re-run connect()
        # or make jetstream_usage()/team_streams() return None ("JetStream disabled").
        self._connected = False

    @classmethod
    def from_gateway_config(
        cls,
        config: GatewayInstanceConfig,
        *,
        adapter: NatsTransportAdapter | None = None,
        message_host: "GatewayMessageHost | None" = None,
        on_unexpected_close: UnexpectedCloseHandler | None = None,
    ) -> "NatsGatewayManagerRuntime":
        """Build the runtime from the composition root's resolved config."""

        return cls(
            settings=NatsGatewayManagerRuntimeSettings.from_gateway_config(
                config
            ),
            adapter=adapter,
            message_host=message_host,
            on_unexpected_close=on_unexpected_close,
        )

    @classmethod
    def for_gateway_service(
        cls,
        config: GatewayInstanceConfig,
        *,
        on_unexpected_close: UnexpectedCloseHandler | None = None,
    ) -> "NatsGatewayManagerRuntime":
        """The gateway service's runtime, the one process that runs the gateway's protocol 1 host.

        Command-line runs build theirs with ``from_gateway_config`` and run no host
        (assistant_gateway.message_host); nor do they load its code, imported here.
        """

        from assistant_gateway.message_host import prepared_gateway_host

        return cls.from_gateway_config(
            config,
            message_host=prepared_gateway_host(config.layout, config.manager.team_id),
            on_unexpected_close=on_unexpected_close,
        )

    @property
    def is_closing(self) -> bool:
        return self._adapter.is_closing

    @property
    def connected(self) -> bool:
        return bool(self._connected and self._adapter.connected)

    def _get_cli_connect_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._cli_connect_lock is None or self._cli_connect_lock_loop is not loop:
            self._cli_connect_lock = asyncio.Lock()
            self._cli_connect_lock_loop = loop
        return self._cli_connect_lock

    async def _ensure_cli_adapter_connected(self) -> None:
        """Lazily authenticate and connect a one-shot CLI adapter under an ephemeral inbox (C04)."""

        if self._adapter.connected:
            return
        async with self._get_cli_connect_lock():
            if self._adapter.connected:
                return
            if (
                not self._adapter.has_credential_source
                and self.settings.layout_root is not None
            ):
                # Lazy imports keep command-line gateway imports free of protocol 1 host/model code.
                from custom_transport.nats_adapter import NatsJwtCredentialSource
                from custom_transport.protocol1.nats_jwt import NatsSigningKey
                from custom_transport.protocol1.nats_operator import (
                    account_signing_keys_path,
                    load_nats_account_signing_keys,
                    sign_cli_inspector_jwt,
                )
                from ua_kernel.instance_layout import InstanceLayout

                layout = InstanceLayout.at(self.settings.layout_root)
                if account_signing_keys_path(layout).exists():
                    cli_runtime = f"cli-{secrets.token_hex(4)}"
                    signing_keys = load_nats_account_signing_keys(layout)
                    user_key = NatsSigningKey.generate("user")
                    token, _exp = sign_cli_inspector_jwt(
                        signing_keys,
                        cli_runtime=cli_runtime,
                        user_public_key=user_key.public_key,
                        lifetime_seconds=300,
                    )
                    self._adapter.config = replace(
                        self._adapter.config,
                        reply_inbox_runtime=cli_runtime,
                    )
                    self._adapter.set_credential_source(
                        NatsJwtCredentialSource(token, user_key)
                    )
                elif layout.trust_bootstrap_path.exists():
                    raise RuntimeError(
                        "NATS operator-mode account signing keys are missing "
                        f"({account_signing_keys_path(layout)}); refusing unauthenticated CLI connection."
                    )
            await self._adapter.connect()

    async def connect(self) -> None:
        if self._connected:
            return
        if self._lazy_cli_connect:
            self._connected = True
            return
        if self.message_host is not None:
            if getattr(
                self.message_host, "has_operator_credentials", lambda: False
            )():
                # C03: connect the main adapter only after obtaining a scoped host JWT via bootstrap
                # join (or reusing a valid persisted nats-credential.json).
                self.message_host.start(None, adapter=self._adapter)
                if not await self.message_host.wait_until_connected(timeout=10.0):
                    await self.message_host.close()
                    raise RuntimeError(
                        "Gateway message host could not authenticate and connect to NATS in time."
                    )
                self._connected = True
                return
            host_layout = getattr(self.message_host, "layout", None)
            if host_layout is not None and host_layout.trust_bootstrap_path.exists():
                raise RuntimeError(
                    "Operator-mode NATS credentials (bootstrap-nats.json or nats-credential.json) "
                    f"are missing for gateway host {self.message_host.runtime!r}; refusing "
                    "unauthenticated NATS connection."
                )
        await self._adapter.connect()
        self._connected = True
        if self.message_host is not None:
            # Joins in the background: the gateway's other work never waits for it.
            self.message_host.start(self._adapter.nats_connection)

    async def close(self) -> None:
        try:
            if self.message_host is not None:
                # Before the connection it runs on; it writes its last host record.
                await self.message_host.close()
        finally:
            await self._adapter.close()
            self._connected = False

    def record_stopped_receiver(
        self,
        subscription: str,
        exc: BaseException | None,
    ) -> None:
        """Record a protocol 1 durable receiver loop that ended without being asked to."""

        self._adapter.record_stopped_receiver(subscription, exc)

    def clear_stopped_receiver(self, subscription: str) -> None:
        """Clear a previously recorded stopped-receiver alert once its receiver restarts cleanly."""

        self._adapter.clear_stopped_receiver(subscription)

    def stopped_receivers(self) -> tuple[Any, ...]:
        return self._adapter.stopped_receivers()

    async def jetstream_usage(self) -> JetStreamAccountUsage | None:
        """The account's stored messages and limits (Status page); None while not connected or without JetStream."""

        if not self._connected or not self.settings.jetstream_enabled:
            return None
        if self._lazy_cli_connect and not self._adapter.connected:
            await self._ensure_cli_adapter_connected()
        return await self._adapter.jetstream_account_usage()

    async def team_streams(self, team: str) -> JetStreamStreamList | None:
        """The streams of ``team``'s protocol 1 subjects and the installation's blob store with their limits and sizes.

        Streams the server could not measure are named in the list's ``missing``. None while not
        connected or without JetStream.
        """

        if not self._connected or not self.settings.jetstream_enabled:
            return None
        if self._lazy_cli_connect and not self._adapter.connected:
            await self._ensure_cli_adapter_connected()
        # Imported here: the protocol 1 subject root comes from the contract's generated code,
        # which command-line runs that import this module never need (about half a second).
        from custom_messages.wire.frame import SUBJECT_ROOT
        from custom_transport.protocol1.contract_files import transport as contract_transport

        filters = [f"{SUBJECT_ROOT}{team}.>"]
        filters.extend(f"$O.{bucket}.>" for bucket in contract_transport()["object_store"])
        streams_by_name: dict[str, Any] = {}
        missing_names: list[str] = []
        seen_missing: set[str] = set()
        for subject_filter in filters:
            listed = await self._adapter.jetstream_streams(subject=subject_filter)
            if listed is None:
                return None
            for item in listed.streams:
                streams_by_name.setdefault(item.name, item)
            for name in listed.missing:
                if name not in seen_missing:
                    seen_missing.add(name)
                    missing_names.append(name)
        return JetStreamStreamList(streams=list(streams_by_name.values()), missing=tuple(missing_names))

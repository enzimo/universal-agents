"""NATS implementation of the gateway manager runtime port."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from assistant_gateway.config import GatewayInstanceConfig
from custom_transport.nats_adapter import (
    JetStreamAccountUsage,
    JetStreamStreamList,
    NatsTransportAdapter,
    NatsTransportConfig,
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
    credentials_file: str | None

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
            credentials_file=transport.credentials_file,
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
                config=NatsTransportConfig(
                    servers=list(settings.servers),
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
                    credentials_file=settings.credentials_file,
                    # The host's requests take their replies on its own inbox, which its
                    # credential may be limited to (custom_transport.protocol1.live).
                    reply_inbox_runtime=(
                        message_host.runtime if message_host is not None else None
                    ),
                ),
                team_id=settings.team_id,
                on_unexpected_close=on_unexpected_close,
            )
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

    async def connect(self) -> None:
        if self._connected:
            return
        if self.message_host is not None and getattr(
            self.message_host, "has_operator_credentials", lambda: False
        )():
            # C03: connect the main adapter only after obtaining a scoped host JWT via bootstrap
            # join (or reusing a valid persisted nats-credential.json).
            self.message_host.start(None, adapter=self._adapter)
            await self.message_host.wait_until_connected(timeout=10.0)
            self._connected = True
            return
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
        return await self._adapter.jetstream_account_usage()

    async def team_streams(self, team: str) -> JetStreamStreamList | None:
        """The streams of ``team``'s protocol 1 subjects and the installation's blob store with their limits and sizes.

        Streams the server could not measure are named in the list's ``missing``. None while not
        connected or without JetStream.
        """

        if not self._connected or not self.settings.jetstream_enabled:
            return None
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

"""NATS implementation of the gateway manager runtime port."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from assistant_gateway.application.ports import GatewayManagerEnvelopeHandler, GatewayMessageServerReconnecting
from assistant_gateway.config import GatewayInstanceConfig
from custom_messages.contracts.credentials_v1 import (
    SecureCredentialCollectionRequest,
    SecureCredentialCollectionResult,
    SignupAutomationRequest,
    SignupAutomationResult,
    ToolSetupRequestV1,
    ToolSetupResultV1,
)
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.task_v1 import Task, TaskQuery
from custom_messages.enums import RoutingType
from custom_transport.base import (
    DeliveryHandler,
    InboundDelivery,
    SubscriptionDelivery,
    TransportMessageNotSentError,
    TransportPublishOptions,
)
from custom_transport.nats_adapter import (
    JetStreamAccountUsage,
    JetStreamStreamList,
    NatsTransportAdapter,
    NatsTransportConfig,
)
from custom_transport.nats_pull import UNHANDLED_RETURN_DELAY_SECONDS
from custom_transport.subjects import NatsSubjectMapper
from custom_transport.unexpected_close import UnexpectedCloseHandler

if TYPE_CHECKING:
    from assistant_gateway.message_host import GatewayMessageHost

logger = logging.getLogger(__name__)

# Gateway<->agent work kinds moved to protocol 1 in steps 6a and 6b. The legacy
# gateway_response consumer stays alive strictly for step 7/8 steering/control, and
# must never send or accept moved kinds on the old wrapper (AGENTS.md section 1, A5).
_PROTOCOL1_MOVED_GATEWAY_KINDS = (
    Task,
    TaskQuery,
    UserNotification,
    SecureCredentialCollectionRequest,
    SecureCredentialCollectionResult,
    SignupAutomationRequest,
    SignupAutomationResult,
    ToolSetupRequestV1,
    ToolSetupResultV1,
)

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
    user: str | None
    password: str | None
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
            user=transport.nats_user,
            password=transport.nats_password,
            credentials_file=transport.credentials_file,
        )


class NatsGatewayManagerRuntime:
    """Own gateway NATS connection, subscriptions, publishing, and objects."""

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
        self._mapper = NatsSubjectMapper(
            team_id=settings.team_id,
            subject_prefix=settings.subject_prefix,
            user_queue_name=settings.response_route,
        )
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
                    user=settings.user,
                    password=settings.password,
                    credentials_file=settings.credentials_file,
                    # The host's requests take their replies on its own inbox, which its
                    # credential may be limited to (custom_transport.protocol1.live).
                    reply_inbox_runtime=(
                        message_host.runtime if message_host is not None else None
                    ),
                ),
                mapper=self._mapper,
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
    def connected(self) -> bool:
        return bool(self._connected and self._adapter.connected)

    async def prepare_topology(self) -> tuple[str, ...]:
        """Create or update the team's streams with these settings, then disconnect.

        The headless launcher runs this before it starts any service
        (``docker.launch_headless.prepare_message_streams``): the manager and
        the agents only check that the streams exist, once, when they
        connect (``custom_transport.nats_topology``), so the streams must
        exist before they start. ``connect`` repeats the same setup, which
        then finds nothing to change. Returns the stream names, or an empty
        tuple without connecting when JetStream is off (there are no streams).
        """

        if self._connected:
            raise RuntimeError("The gateway's streams are set up before it connects.")
        if not self.settings.jetstream_enabled:
            return ()
        await self._adapter.connect(reconcile_topology=True)
        await self._adapter.close()
        return self._adapter.stream_names()

    async def connect(
        self,
        *,
        on_response: GatewayManagerEnvelopeHandler,
        on_operational: GatewayManagerEnvelopeHandler,
    ) -> None:
        if self._connected:
            return
        await self._adapter.connect(reconcile_topology=True)
        try:
            response_route = self.settings.response_route
            await self._adapter.subscribe_route(
                name=f"{self.settings.instance_name}:gateway_response",
                routing_key=response_route,
                handler=self._delivery_handler(
                    on_response,
                    reject_moved_kinds=True,
                    subscription_label="gateway_response",
                ),
                durable_name=self._mapper.durable_name(
                    f"gateway_{response_route}"
                ),
                consumer_role="gateway_response",
            )
            await self._adapter.subscribe_subject(
                name=f"{self.settings.instance_name}:operational",
                subject=self._mapper.operational_subject(),
                handler=self._delivery_handler(
                    on_operational,
                    reject_moved_kinds=True,
                    subscription_label="operational",
                ),
                logical_route=RoutingType.ALL_AGENTS_ROUTE.value,
                delivery=SubscriptionDelivery.CORE,
            )
        except BaseException:
            await self._adapter.close()
            raise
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

    @staticmethod
    def _delivery_handler(
        handler: GatewayManagerEnvelopeHandler,
        *,
        reject_moved_kinds: bool = False,
        subscription_label: str = "gateway_response",
    ) -> DeliveryHandler:
        async def _handle(delivery: InboundDelivery) -> None:
            if reject_moved_kinds and isinstance(
                delivery.envelope.msg_content, _PROTOCOL1_MOVED_GATEWAY_KINDS
            ):
                logger.warning(
                    "Refused an obsolete wrapper message on legacy %s; "
                    "this message kind moved to protocol 1. "
                    "event=gateway_legacy_response_moved_kind_refused subscription=%s message_class=%s "
                    "message_id=%s correlation_id=%s",
                    subscription_label,
                    subscription_label,
                    type(delivery.envelope.msg_content).__name__,
                    getattr(delivery.envelope.msg_header, "message_id", None),
                    getattr(delivery.envelope.msg_meta, "msg_correlation_id", None),
                )
                await delivery.ack()
                return
            await handler(delivery.envelope)
            await delivery.ack()

        return _handle

    async def publish_durable(
        self,
        envelope: MessageEnvelope,
        *,
        routing_key: str,
    ) -> None:
        """Publish to the legacy work stream; refuses message kinds that moved to protocol 1.

        The work stream drops a repeated message id within its duplicate
        window, and the publish still succeeds. That is how a retry after a
        lost acknowledgement stays single, but it also hides a message that
        reused an id by mistake, so every such answer is logged.
        """

        if isinstance(envelope.msg_content, _PROTOCOL1_MOVED_GATEWAY_KINDS):
            raise RuntimeError(
                f"{type(envelope.msg_content).__name__} moved to protocol 1 and cannot be "
                "published on the legacy work stream."
            )
        idempotency_key = envelope.msg_header.idempotency_key or envelope.msg_header.message_id
        try:
            ack = await self._adapter.publish(
                envelope=envelope,
                routing_key=routing_key,
                options=TransportPublishOptions(durable=True, idempotency_key=idempotency_key),
            )
        except TransportMessageNotSentError as exc:
            raise GatewayMessageServerReconnecting(str(exc)) from exc
        if getattr(ack, "duplicate", False):
            logger.warning(
                "NATS already held a message with this id, so it did not store this one again. "
                "event=gateway_durable_publish_duplicate routing_key=%s idempotency_key=%s message_class=%s",
                routing_key,
                idempotency_key,
                type(envelope.msg_content).__name__,
            )

    async def publish_operational(
        self,
        envelope: MessageEnvelope,
        *,
        routing_key: str,
    ) -> None:
        try:
            await self._adapter.publish(
                envelope=envelope,
                routing_key=routing_key,
                options=TransportPublishOptions(
                    durable=False,
                    operational=True,
                    idempotency_key=(
                        envelope.msg_header.idempotency_key
                        or envelope.msg_header.message_id
                    ),
                ),
            )
        except TransportMessageNotSentError as exc:
            raise GatewayMessageServerReconnecting(str(exc)) from exc

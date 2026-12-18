"""Live JetStream protocol 1 work harness for integration tests against real NATS 2.15.3.

Wires real ``GatewayProtocol1WorkBridge`` and ``AgentProtocol1WorkBridge`` instances over
actual JetStream streams (``UA1_TEAM_WORK_<team>``, ``UA1_EDGE_WORK_<team>``,
``UA1_PART_<team>~<p>``, ``UA1_DLQ_<team>``) with real Ed25519 signing/verification via the
shared protocol 1 test authority (``tests.broker_access_support``).
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional, Sequence

from nats.errors import TimeoutError as NatsTimeoutError
from nats.js.api import (
    AckPolicy,
    ConsumerConfig,
    DeliverPolicy,
    KeyValueConfig,
    StorageType,
    StreamConfig,
)

from assistant_gateway.attachments import (
    gateway_staged_attachment_reader,
    read_outgoing_attachment_bytes,
    stage_verified_blob_attachment,
)
from assistant_gateway.protocol1_work import (
    GatewayProtocol1WorkBridge,
    create_gateway_protocol1_work_bridge,
)
from custom_agents.protocol1_work import (
    AgentProtocol1WorkBridge,
    DecodedProtocol1CredentialFormResult,
    DecodedProtocol1TaskAnswer,
    DecodedProtocol1TaskRequest,
    DecodedProtocol1ToolSetupResult,
    build_agent_protocol1_work_bridge,
    create_agent_protocol1_work_bridge,
)
from custom_messages.contracts.delivery_v1 import UserNotificationAttachment
from custom_messages.contracts.routing_v1 import MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver, VerifiedFrame, verify_frame
from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT, PROTOCOL
from custom_messages.wire.partitions import agent_partition, signed_subject_of
from custom_messages.wire.queues import (
    agent_consumers,
    edge_consumer,
    edge_stream_name,
    pool_consumer,
    queue_stream_config,
    team_consumers,
    team_queue_streams,
)
from custom_messages.wire.trust import sign_state
from custom_transport.protocol1.contract_files import transport as contract_transport
from custom_transport.protocol1.delivery_refs import (
    DeliveryRefs,
    ensure_delivery_ref_key,
)
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.live import LiveHost, LiveReplayRecord, utc_now
from protocol1_durable.durable_receiver import (
    DeferDelivery,
    DeliveryRefused,
    DurableDelivery,
)
from runtime_settings.instance_config import GatewayInstanceConfig
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import (
    Protocol1ReplayLedger,
    ReplayAdmission,
    ReplayStatus,
)
from team_services.sessions import SESSION_LIFETIME, session_key
from tests.broker_access_support import (
    TEST_INSTALLATION,
    _protocol1_test_authority,
    bind_gateway_test_signer,
    broker_gateway_identity,
    broker_people_store,
    broker_scheduler_identity,
    broker_trust_store,
)
from tests.protocol1_work_support import InMemoryProtocol1BlobStore
from tests.queue_limits_support import TEST_QUEUE_LIMITS

LOGGER = logging.getLogger(__name__)
_LIVE_P1_VERIFIER: Any = None
_LIVE_P1_VERIFIER_HANDLES: set[int] = set()


def _acquire_live_authority_verifier(handle: Any) -> bool:
    """Install the shared test authority verifier when none is active, refcounted across live handles."""

    global _LIVE_P1_VERIFIER
    from access_control.authority_verifier import (
        get_process_verifier,
        set_process_verifier,
    )
    from tests.broker_access_support import broker_authority_verifier

    current = get_process_verifier()
    if current is None:
        verifier = broker_authority_verifier()
        set_process_verifier(verifier)
        _LIVE_P1_VERIFIER = verifier
        _LIVE_P1_VERIFIER_HANDLES.add(id(handle))
        return True
    if _LIVE_P1_VERIFIER is not None and current is _LIVE_P1_VERIFIER:
        _LIVE_P1_VERIFIER_HANDLES.add(id(handle))
        return True
    return False


def _release_live_authority_verifier(handle: Any) -> None:
    """Clear the process verifier installed by ``start_live_agent_protocol1_work`` when its last user stops."""

    global _LIVE_P1_VERIFIER
    from access_control.authority_verifier import (
        get_process_verifier,
        set_process_verifier,
    )

    _LIVE_P1_VERIFIER_HANDLES.discard(id(handle))
    if not _LIVE_P1_VERIFIER_HANDLES and _LIVE_P1_VERIFIER is not None:
        if get_process_verifier() is _LIVE_P1_VERIFIER:
            set_process_verifier(None)
        _LIVE_P1_VERIFIER = None


def live_agent_identity(
    team_id: str,
    agent_id: str,
    *,
    is_lead: bool = True,
    agent_type: str = "TeamArchitect",
) -> HostIdentity:
    """Mint a signed ``HostIdentity`` + registered ``agent_session`` in ``broker_trust_store()``."""

    auth = _protocol1_test_authority()
    store = auth["store"]
    role = "lead_host" if is_lead else "worker_host"
    extra = auth["extra_hosts"]
    cache_key = ("live_agent_host", role, team_id, agent_id)
    base: Optional[HostIdentity] = extra.get(cache_key)
    if base is None:
        safe_team = team_id.replace("_", "-")
        runtime = f"{role.replace('_', '-')}-{safe_team}-{len(extra) + 1}"
        base = auth["make_host"](
            runtime,
            [role],
            teams=[team_id],
            agent_types=[agent_type],
            session_limit=8,
        )
        extra[cache_key] = base

    session_id = f"sess-{agent_id}"
    session_cache_key = ("live_agent_session", team_id, agent_id)
    if session_cache_key not in extra:
        ts_identity = broker_scheduler_identity(team_id)
        now = datetime.now(timezone.utc)
        issued = now - timedelta(seconds=60)
        session_doc = sign_state(
            {
                "record": "agent_session",
                "protocol": PROTOCOL,
                "key": session_key(TEST_INSTALLATION, team_id, session_id),
                "writer": {
                    "type": "host",
                    "installation": TEST_INSTALLATION,
                    "runtime": ts_identity.runtime,
                    "membership_epoch": ts_identity.certificate.membership_epoch,
                    "key_id": ts_identity.keys.key_id,
                },
                "sequence": 1,
                "issued_at": format_timestamp(issued),
                "body": {
                    "session": session_id,
                    "installation": TEST_INSTALLATION,
                    "team": team_id,
                    "agent": agent_id,
                    "agent_type": agent_type,
                    "agent_role": "lead" if is_lead else "worker",
                    "runtime": base.runtime,
                    "placement_revision": 1,
                    "started_at": format_timestamp(issued),
                    "ends_at": format_timestamp(issued + SESSION_LIFETIME),
                },
            },
            ts_identity.keys.application_key,
        )
        store.add(json.dumps(session_doc, separators=(",", ":")).encode("utf-8"), now=now)
        extra[session_cache_key] = session_id

    return base.with_session(agent_id, session_id)


async def ensure_live_protocol1_streams(
    js: Any,
    team_id: str,
    *,
    agent_ids: Sequence[str] = (),
    pool_types: Sequence[str] = (),
    create_team_view: bool = False,
    partitions: int = DEFAULT_PARTITION_COUNT,
    storage: StorageType = StorageType.MEMORY,
) -> list[str]:
    """Create ``UA1_TEAM_WORK``, ``UA1_EDGE_WORK``, ``UA1_POOL_WORK``, ``UA1_DLQ``, needed ``UA1_PART`` streams, and optional pool consumers / team view."""

    tr = contract_transport()
    wanted_partitions = {
        agent_partition(team_id, str(agent_id), partitions) for agent_id in agent_ids if agent_id
    }
    created: list[str] = []
    for spec in team_queue_streams(tr, team_id, partitions):
        if spec.partition is not None and wanted_partitions and spec.partition not in wanted_partitions:
            continue
        cfg = queue_stream_config(tr, spec, TEST_QUEUE_LIMITS)
        try:
            await js.add_stream(
                config=StreamConfig(
                    name=spec.name,
                    subjects=list(cfg["subjects"]),
                    storage=storage,
                    metadata=dict(cfg.get("metadata") or {}),
                )
            )
            created.append(spec.name)
        except Exception:
            # Already exists on this broker.
            created.append(spec.name)
    for team_cons in team_consumers(tr, team_id):
        with contextlib.suppress(Exception):
            await js.add_consumer(team_cons.stream, config=ConsumerConfig(**team_cons.config))
    for pool_type in pool_types:
        if not pool_type:
            continue
        try:
            p_cons = pool_consumer(tr, team_id, str(pool_type))
        except ValueError:
            continue
        with contextlib.suppress(Exception):
            try:
                await js.consumer_info(p_cons.stream, p_cons.config["durable_name"])
            except Exception:
                await js.add_consumer(p_cons.stream, config=ConsumerConfig(**p_cons.config))
    if create_team_view:
        bucket = f"UA1_TEAM_VIEW_{team_id}"
        with contextlib.suppress(Exception):
            await js.create_key_value(config=KeyValueConfig(bucket=bucket, direct=True))
        created.append(f"KV_{bucket}")
    return created


async def delete_live_protocol1_streams(js: Any, stream_names: Sequence[str]) -> None:
    for name in stream_names:
        with contextlib.suppress(Exception):
            await js.delete_stream(name)


def _decode_and_verify_nats_msg(
    msg: Any,
    *,
    receiver: Receiver,
    trust_store: Any,
    replay: LiveReplayRecord,
) -> VerifiedFrame:
    headers = dict(msg.headers or {})
    meta = getattr(msg, "metadata", None)
    stored_at = getattr(meta, "timestamp", None)
    arrived_on = signed_subject_of(msg.subject, count=trust_store.partition_count)
    return verify_frame(
        bytes(msg.data),
        trust=trust_store,
        receiver=receiver,
        arrived_on=arrived_on,
        now=utc_now(),
        replay=replay.lookup,
        headers=headers,
        stored_at=stored_at,
    )


async def _run_pull_loop(
    sub: Any,
    *,
    receiver: Receiver,
    receiver_scope: str,
    trust_store: Any,
    handler: Callable[[DurableDelivery], Any],
    stop_event: asyncio.Event,
    should_exit: Optional[asyncio.Event] = None,
    ready: Optional[Callable[[], Any]] = None,
    batch: int = 8,
) -> None:
    replay = LiveReplayRecord()
    try:
        while not stop_event.is_set() and (should_exit is None or not should_exit.is_set()):
            if ready is not None:
                is_ready = ready()
                if inspect.isawaitable(is_ready):
                    is_ready = await is_ready
                if not is_ready:
                    await asyncio.sleep(0.05)
                    continue
            try:
                messages = await sub.fetch(batch=batch, timeout=0.25)
            except (asyncio.TimeoutError, NatsTimeoutError):
                continue
            except Exception:
                if stop_event.is_set() or (should_exit is not None and should_exit.is_set()):
                    break
                await asyncio.sleep(0.05)
                continue
            for msg in messages:
                try:
                    now = utc_now()
                    meta = getattr(msg, "metadata", None)
                    stored_at = getattr(meta, "timestamp", None) or now
                    verified = _decode_and_verify_nats_msg(
                        msg, receiver=receiver, trust_store=trust_store, replay=replay
                    )
                    admission = ReplayAdmission.from_verified(receiver_scope, verified, now=now)
                    delivery = DurableDelivery(
                        verified=verified,
                        admission=admission,
                        message=msg,
                        stored_at=stored_at,
                        arrived_on=msg.subject,
                    )
                    await handler(delivery)
                    await msg.ack()
                except DeferDelivery as deferred:
                    with contextlib.suppress(Exception):
                        await msg.nak(delay=max(0.05, float(getattr(deferred, "delay_seconds", 0.2) or 0.2)))
                except DeliveryRefused as refused:
                    LOGGER.info(
                        "Live protocol 1 test consumer refused delivery. subject=%s reason=%s",
                        getattr(msg, "subject", "?"),
                        refused.reason,
                    )
                    with contextlib.suppress(Exception):
                        await msg.ack()
                except Exception as exc:
                    LOGGER.warning(
                        "Live protocol 1 test consumer handler failed. subject=%s error=%s",
                        getattr(msg, "subject", "?"),
                        exc,
                        exc_info=True,
                    )
                    with contextlib.suppress(Exception):
                        await msg.nak(delay=0.2)
    finally:
        with contextlib.suppress(Exception):
            await sub.unsubscribe()


@dataclass
class LiveGatewayBridgeHandle:
    """Running live-JetStream ``GatewayProtocol1WorkBridge`` + ``UA1_EDGE_WORK`` consumer."""

    bridge: GatewayProtocol1WorkBridge
    identity: HostIdentity
    delivery_refs: DeliveryRefs
    blob_store: InMemoryProtocol1BlobStore
    edge_id: str
    _stop: asyncio.Event = field(default_factory=asyncio.Event)
    _task: Optional[asyncio.Task[Any]] = None
    _sub: Any = None
    _cmd_nc: Any = None

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None
        if self._sub is not None:
            with contextlib.suppress(Exception):
                await self._sub.unsubscribe()
            self._sub = None
        if self._cmd_nc is not None:
            with contextlib.suppress(Exception):
                await self._cmd_nc.close()
            self._cmd_nc = None


@dataclass
class LiveAgentBridgeHandle:
    """Running live-JetStream ``AgentProtocol1WorkBridge`` + inbox/control/pool consumers."""

    bridge: AgentProtocol1WorkBridge
    identity: HostIdentity
    blob_store: InMemoryProtocol1BlobStore
    _stop: asyncio.Event = field(default_factory=asyncio.Event)
    _task: Optional[asyncio.Task[Any]] = None
    _sub: Any = None
    _extra_tasks: list[asyncio.Task[Any]] = field(default_factory=list)
    _extra_subs: list[Any] = field(default_factory=list)
    _owns_verifier: bool = False

    async def stop(self) -> None:
        self._stop.set()
        coordinator = getattr(self.bridge, "_custody_coordinator", None)
        if coordinator is not None:
            close_fn = getattr(coordinator, "close", None)
            if callable(close_fn):
                with contextlib.suppress(Exception):
                    closed = close_fn()
                    if inspect.isawaitable(closed):
                        await closed
        for task in ([self._task] if self._task is not None else []) + list(self._extra_tasks):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._task = None
        self._extra_tasks.clear()
        for sub in ([self._sub] if self._sub is not None else []) + list(self._extra_subs):
            with contextlib.suppress(Exception):
                await sub.unsubscribe()
        self._sub = None
        self._extra_subs.clear()
        if self._owns_verifier:
            self._owns_verifier = False
            _release_live_authority_verifier(self)


@dataclass
class LiveTeamServicesCustodyHandle:
    """Running live-JetStream ``TeamWorkInbox`` + ``TeamCustodyService`` + ``svc.team`` ops for live tests."""

    team_id: str
    custody_service: Any
    work_inbox: Any
    outbox: Any
    custody_repository: Any = None
    _svc_sub: Any = None
    _stop: asyncio.Event = field(default_factory=asyncio.Event)
    _task: Optional[asyncio.Task[Any]] = None

    async def stop(self) -> None:
        self._stop.set()
        if self._svc_sub is not None:
            with contextlib.suppress(Exception):
                await self._svc_sub.unsubscribe()
            self._svc_sub = None
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None
        with contextlib.suppress(Exception):
            await self.outbox.stop()


async def start_live_team_services_custody(
    js: Any,
    *,
    team_id: str,
    storage_settings: StorageSettings,
    nc: Any = None,
    partitions: int = DEFAULT_PARTITION_COUNT,
    serve_task_ops: bool = True,
    extra_families: Sequence[Any] = (),
) -> LiveTeamServicesCustodyHandle:
    """Start a real ``TeamWorkInbox`` + ``TeamCustodyService`` + ``TaskOperations`` on ``svc.team``."""

    from access_control.people_directory import PeopleDirectory
    from custom_transport.protocol1.live import Unsupported
    from custom_transport.protocol1.state_records import StateRecords
    from protocol1_durable.durable_outbox import Protocol1DurableOutbox
    from storage.runtime_state_repository import create_runtime_state_repository
    from storage.team_custody_repository import TeamCustodyRepository
    from team_services.custody import TeamCustodyService
    from team_services.person_steering import PersonSteeringService
    from team_services.stream_withdrawal import StreamWithdrawalService
    from team_services.task_activity import TaskActivityReader
    from team_services.tasks import TaskOperations, TeamTaskStopper
    from team_services.team_view import TeamViewTaskWriter
    from team_services.work_inbox import TeamWorkInbox

    identity = broker_scheduler_identity(team_id)
    trust_store = broker_trust_store()
    resolved_nc = nc if nc is not None else getattr(js, "_nc", None)
    live_host = LiveHost(resolved_nc, identity, SimpleNamespace(store=trust_store), clock=utc_now)
    custody_repo = TeamCustodyRepository(storage_settings)
    outbox_repo = Protocol1DurableOutboxRepository(storage_settings)
    replay_ledger = Protocol1ReplayLedger(storage_settings, receiver_scope=f"team_services:{team_id}")
    outbox_scope = f"team_services:{team_id}:{identity.runtime}"
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        lambda: js,
        owner_scope=outbox_scope,
        identity_provider=lambda: identity,
        clock=utc_now,
        logger=LOGGER,
    )
    records = StateRecords(js, lambda: identity, utc_now) if js is not None else None
    team_view_writer = (
        TeamViewTaskWriter(
            team_id=team_id,
            records_fn=lambda: records,
            repository=custody_repo,
            clock=utc_now,
            logger=LOGGER,
        )
        if records is not None
        else None
    )
    people = PeopleDirectory(broker_people_store(), team_id=team_id)
    stream_withdrawal = (
        StreamWithdrawalService(
            team_id=team_id,
            nc_fn=lambda: resolved_nc,
            partition_count_fn=lambda: partitions,
            logger=LOGGER,
        )
        if resolved_nc is not None
        else None
    )
    custody_service = TeamCustodyService(
        team_id=team_id,
        repository=custody_repo,
        team_view=team_view_writer,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: identity.installation,
        people=people,
        stream_withdrawal=stream_withdrawal,
        clock=utc_now,
        logger=LOGGER,
    )
    person_steering = PersonSteeringService(
        team_id=team_id,
        repository=custody_repo,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: identity.installation,
        clock=utc_now,
        logger=LOGGER,
    )
    runtime_state_repo = create_runtime_state_repository(storage_settings=storage_settings)
    task_stopper = TeamTaskStopper(
        team_id=team_id,
        custody_repository=custody_repo,
        custody_service=custody_service,
        people=people,
        runtime_state_repository=runtime_state_repo,
        clock=utc_now,
        logger=LOGGER,
    )
    task_ops = TaskOperations(
        team_id=team_id,
        custody_repository=custody_repo,
        custody_service=custody_service,
        stopper=task_stopper,
        people=people,
        schedule_store=None,
        plan_repository=None,
        activity=TaskActivityReader(
            team_id=team_id,
            held_records=runtime_state_repo,
            access_requests=broker_people_store(),
            clock=utc_now,
            logger=LOGGER,
        ),
        steering=person_steering,
        mid_turn_steering_for=lambda _t: {"enabled": True},
        lead_agent_type="TeamArchitect",
        clock=utc_now,
        logger=LOGGER,
    )
    svc_sub = None
    if serve_task_ops and resolved_nc is not None:
        family = task_ops.family()
        handlers: dict[str, Any] = dict(family.handlers)
        side_by_side: set[str] = set(family.side_by_side)
        for extra in extra_families:
            for k, h in extra.handlers.items():
                handlers.setdefault(k, h)
            side_by_side.update(extra.side_by_side)

        async def _dispatch_svc(verified: Any) -> dict[str, Any]:
            handler = handlers.get(verified.frame.kind)
            if handler is None:
                raise Unsupported(verified.frame.kind)
            return await handler(verified)

        svc_receiver = Receiver(
            installation=TEST_INSTALLATION,
            team=team_id,
            target="team_services",
            id=team_id,
            runtime=identity.runtime,
        )
        svc_sub = await live_host.serve(
            "svc.team",
            svc_receiver,
            _dispatch_svc,
            side_by_side_kinds=frozenset(side_by_side),
        )
        await resolved_nc.flush()

    work_inbox = TeamWorkInbox(
        team_id=team_id,
        live_fn=lambda: live_host,
        conversations=None,
        outbox_repository=outbox_repo,
        replay_ledger=replay_ledger,
        blobs=None,
        custody=custody_service,
        person_steering=person_steering,
        outbox=outbox,
        owner_scope=outbox_scope,
        clock=utc_now,
        logger=LOGGER,
    )
    handle = LiveTeamServicesCustodyHandle(
        team_id=team_id,
        custody_service=custody_service,
        work_inbox=work_inbox,
        outbox=outbox,
        custody_repository=custody_repo,
        _svc_sub=svc_sub,
    )
    handle._task = asyncio.create_task(
        work_inbox.run(handle._stop),
        name=f"live_p1_team_custody_{team_id}",
    )
    await asyncio.sleep(0.05)
    return handle


async def start_live_gateway_protocol1_work(
    gateway: Any,
    *,
    js: Any,
    edge_id: str = "web",
    partitions: int = DEFAULT_PARTITION_COUNT,
    blob_store: Optional[InMemoryProtocol1BlobStore] = None,
    on_task_request_enqueued: Optional[Callable[[Any], None]] = None,
) -> LiveGatewayBridgeHandle:
    """Attach a real live-JetStream ``GatewayProtocol1WorkBridge`` to ``gateway`` and start pulling ``UA1_EDGE_WORK``."""

    config = gateway.config
    team_id = str(config.manager.team_id)
    ensure_delivery_ref_key(config.layout)
    delivery_refs = DeliveryRefs.load(config.layout, team_id)
    if getattr(gateway._request_context_service, "_delivery_refs", None) is None:
        gateway._request_context_service._delivery_refs = delivery_refs
    if getattr(gateway._delivery_projection, "_delivery_refs", None) is None:
        gateway._delivery_projection._delivery_refs = delivery_refs
    if getattr(gateway._request_context_service, "_token_signer", None) is None:
        bind_gateway_test_signer(gateway)

    identity = broker_gateway_identity(team_id)
    trust_store = broker_trust_store()
    resolved_blobs = blob_store or InMemoryProtocol1BlobStore(team_id)
    storage_settings = gateway._state_storage_settings
    outbox_repo = Protocol1DurableOutboxRepository(storage_settings)
    replay_ledger = Protocol1ReplayLedger(storage_settings, receiver_scope=f"gateway:{team_id}")
    staged_reader = gateway_staged_attachment_reader(config)

    def _load_attachment_bytes(att: Any) -> bytes:
        att_id = getattr(att, "attachment_id", None)
        if att_id and getattr(gateway, "state_store", None) is not None:
            record = gateway.state_store.get_attachment(str(att_id))
            if record is not None and record.local_path:
                path = Path(str(record.local_path))
                if path.is_file():
                    return path.read_bytes()
        try:
            return staged_reader(att)
        except Exception:
            local_path = getattr(att, "local_path", None)
            if local_path:
                path = Path(str(local_path))
                if path.is_file():
                    return path.read_bytes()
            return b"test-attachment-bytes"

    def _stage_outbound(
        data: bytes,
        *,
        filename: Optional[str],
        content_type: Optional[str],
        kind: str = "auto",
        caption: Optional[str] = None,
        person_id: Optional[str] = None,
    ) -> UserNotificationAttachment:
        return stage_verified_blob_attachment(
            data,
            filename=filename,
            content_type=content_type,
            kind=kind,
            caption=caption,
            config=config,
            person_id=person_id,
        )

    def _person_id_resolver(person_ref: str) -> Optional[str]:
        row = broker_people_store().team_person_by_ref(team_id, person_ref)
        return row.person_id if row is not None else None

    bridge = create_gateway_protocol1_work_bridge(
        team_id=team_id,
        edge_ids=(edge_id,),
        outbox_repository=outbox_repo,
        replay_ledger=replay_ledger,
        js=js,
        owner_scope=f"gateway:{team_id}:{identity.runtime}",
        projection=gateway._delivery_projection,
        requests=gateway._request_service,
        manager_client=gateway._manager_client,
        identity_provider=lambda: identity,
        admin_targets_resolver=lambda: (),
        person_id_resolver=_person_id_resolver,
        tool_setup_repository=gateway.state_store.tool_setup_repository,
        blob_store=resolved_blobs,
        attachment_bytes_loader=_load_attachment_bytes,
        outbound_attachment_stager=_stage_outbound,
        partitions=partitions,
    )
    if on_task_request_enqueued is not None:
        orig_send = bridge.send_task_request

        async def _wrapped_send(dispatch: Any, *args: Any, **kwargs: Any) -> Any:
            on_task_request_enqueued(dispatch)
            return await orig_send(dispatch, *args, **kwargs)

        bridge.send_task_request = _wrapped_send  # type: ignore[method-assign]

    gateway.protocol1_work_bridge = bridge
    gateway._interactive_submission_service._protocol1_work = bridge
    gateway.automated_submission._protocol1_work = bridge
    gateway._clarification_core._protocol1_work = bridge
    gateway._deferred_delivery_application._protocol1_work = bridge
    gateway._thread_guidance._protocol1_work = bridge

    # Wire real live-NATS GatewayTeamCommandService so Step 8 commands (tasks.steer/probe/cancel/progress/inventory)
    # talk directly to svc.team over the live broker using a dedicated connection with this gateway's reply inbox.
    resolved_gw_nc = getattr(js, "_nc", None)
    cmd_nc = None
    if resolved_gw_nc is not None:
        import nats as _nats

        from assistant_gateway.application.team_commands import (
            GatewayTeamCommandService,
            TeamCommandRefused,
            TeamServicesNoAnswer,
        )
        from ua_kernel.team_services_errors import TeamServicesUnavailable
        from custom_transport.protocol1.authority_tokens import (
            command_binding_id,
            command_token,
        )
        from custom_transport.protocol1.ids import new_message_id
        from custom_transport.protocol1.live import (
            NO_ANSWER_IN_TIME,
            RequestRefused,
            ServiceUnavailable,
        )

        connected_url = getattr(resolved_gw_nc, "connected_url", None)
        servers = [connected_url.geturl()] if connected_url is not None else list(config.transport.servers)
        cmd_nc = await _nats.connect(
            servers=servers,
            inbox_prefix=f"_INBOX.{identity.runtime}".encode(),
            allow_reconnect=False,
        )
        gw_live = LiveHost(cmd_nc, identity, SimpleNamespace(store=trust_store), clock=utc_now)

        class _LiveTeamServicesClient:
            async def command(
                self,
                kind: str,
                body: dict[str, Any],
                *,
                person_ref: str,
                request_id: str,
            ) -> dict[str, Any]:
                _ = request_id
                command_id = command_binding_id(kind, body)
                token = command_token(
                    identity,
                    team=team_id,
                    person_ref=person_ref,
                    command_id=command_id,
                    issued=utc_now(),
                )
                try:
                    verified = await gw_live.request(
                        kind,
                        body,
                        {"installation": TEST_INSTALLATION, "team": team_id, "target": "team_services", "id": team_id},
                        team=team_id,
                        authority=token,
                        timeout=10.0,
                    )
                except RequestRefused as exc:
                    raise TeamCommandRefused(kind, exc.code) from exc
                except ServiceUnavailable as exc:
                    if exc.reason == NO_ANSWER_IN_TIME:
                        raise TeamServicesNoAnswer("The team services did not answer in time.") from exc
                    raise TeamServicesUnavailable(str(exc)) from exc
                return dict(verified.raw["body"])

        class _LivePersonRefs:
            def person_ref(self, person_id: str) -> str | None:
                store = broker_people_store()
                row = store.team_person(team_id, person_id)
                if row is not None:
                    return row.person_ref
                return store.register(team_id, person_id, roles=("member",)).person_ref

        live_team_commands = GatewayTeamCommandService(
            team_services=_LiveTeamServicesClient(),
            references=_LivePersonRefs(),
            request_ids=new_message_id,
        )
        gateway._team_commands = live_team_commands
        gateway._operational_controls._team_commands = live_team_commands
        gateway._thread_guidance._team_commands = live_team_commands
        gateway._task_progress_service._team_commands = live_team_commands
        gateway._clarification_core._team_commands = live_team_commands
    credential_workflow = getattr(gateway, "_credential_workflow", None)
    if credential_workflow is not None:
        publisher = getattr(credential_workflow, "_publisher", None)
        if publisher is not None:
            publisher._protocol1_work = bridge
        tool_setups = getattr(credential_workflow, "tool_setups", None)
        if tool_setups is not None and getattr(tool_setups, "_publisher", None) is not None:
            tool_setups._publisher._protocol1_work = bridge

    tr = contract_transport()
    cons = edge_consumer(tr, team_id, edge_id)
    stream = edge_stream_name(tr, team_id)
    filter_subject = cons.config["filter_subject"]
    durable = cons.config["durable_name"]
    sub = await js.pull_subscribe(
        filter_subject,
        durable=durable,
        stream=stream,
        config=ConsumerConfig(
            durable_name=durable,
            filter_subject=filter_subject,
            ack_policy=AckPolicy.EXPLICIT,
            deliver_policy=DeliverPolicy.ALL,
        ),
    )
    handle = LiveGatewayBridgeHandle(
        bridge=bridge,
        identity=identity,
        delivery_refs=delivery_refs,
        blob_store=resolved_blobs,
        edge_id=edge_id,
        _sub=sub,
        _cmd_nc=cmd_nc,
    )
    receiver = Receiver(
        installation=TEST_INSTALLATION,
        team=team_id,
        target="edge",
        id=edge_id,
        runtime=identity.runtime,
    )

    async def _handle(delivery: DurableDelivery) -> None:
        await bridge.handle_edge_delivery(delivery)

    handle._task = asyncio.create_task(
        _run_pull_loop(
            sub,
            receiver=receiver,
            receiver_scope=replay_ledger.receiver_scope,
            trust_store=trust_store,
            handler=_handle,
            stop_event=handle._stop,
        ),
        name=f"live_p1_gw_{team_id}_{edge_id}",
    )
    return handle


async def start_live_agent_protocol1_work(
    agent: Any,
    *,
    js: Any,
    tmp_path: Optional[Path] = None,
    default_edge: str = "web",
    partitions: int = DEFAULT_PARTITION_COUNT,
    blob_store: Optional[InMemoryProtocol1BlobStore] = None,
    subscribe_inbox: bool = True,
    enable_custody: bool = False,
    subscribe_control: bool = False,
    subscribe_pool: bool = False,
    custody_ack_wait_seconds: Optional[float] = None,
) -> LiveAgentBridgeHandle:
    """Attach a real live-JetStream ``AgentProtocol1WorkBridge`` to ``agent`` and pull its consumers."""

    from types import SimpleNamespace

    team_id = str(getattr(agent, "team_id", "") or "test_team")
    agent_id = str(getattr(agent, "id", "") or "agent_1")
    is_lead = bool(getattr(agent, "is_team_lead", True))
    agent_type = str(getattr(agent, "named_agent_type", "") or "TeamArchitect")
    task_manager = getattr(agent, "task_manager", None)
    storage_settings = getattr(task_manager, "storage_settings", None)
    if storage_settings is None:
        base = tmp_path or Path(str(getattr(agent, "instance_root", "/tmp")))
        db_path = base / f"p1_live_agent_{agent_id}.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        storage_settings = StorageSettings(
            backend="sqlite",
            sqlite=SqliteStorageSettings(path=str(db_path)),
        )

    identity = live_agent_identity(team_id, agent_id, is_lead=is_lead, agent_type=agent_type)
    trust_store = broker_trust_store()
    resolved_blobs = blob_store or InMemoryProtocol1BlobStore(team_id)
    outbox_repo = Protocol1DurableOutboxRepository(storage_settings)
    replay_scope = f"lead:{team_id}" if is_lead else f"agent:{team_id}:{agent_id}"
    replay_ledger = Protocol1ReplayLedger(storage_settings, receiver_scope=replay_scope)
    access_repo = AccessRepository(storage_settings)

    def _person_resolver(person_ref: str) -> Optional[str]:
        row = access_repo.team_person_by_ref(team_id, person_ref)
        if row is not None:
            return row.person_id
        fallback = broker_people_store().team_person_by_ref(team_id, person_ref)
        return fallback.person_id if fallback is not None else None

    def _load_outgoing_attachment(
        item: UserNotificationAttachment,
        person_id: Optional[str],
    ) -> tuple[bytes, str, str, str]:
        config_path = getattr(agent, "instance_config_path", None)
        if config_path and Path(str(config_path)).is_file():
            cfg = GatewayInstanceConfig.load_for_process(str(config_path))
            return read_outgoing_attachment_bytes(item, config=cfg, person_id=person_id)
        file_path = Path(str(item.path))
        if file_path.is_file():
            return (
                file_path.read_bytes(),
                item.filename or file_path.name,
                item.content_type or "application/octet-stream",
                str(item.kind or "document"),
            )
        return (
            b"test-outgoing-attachment",
            item.filename or "attachment.bin",
            item.content_type or "application/octet-stream",
            str(item.kind or "document"),
        )

    def _wake_agent() -> None:
        from custom_agents.pending_work_runtime import schedule_pending_work

        wake = getattr(agent, "_wake_event", None)
        if wake is not None:
            wake.set()
        notify = getattr(agent, "_notify_pending_work", None)
        if callable(notify):
            notify()
        with contextlib.suppress(Exception):
            schedule_pending_work(agent)

    if subscribe_control or enable_custody:
        from custom_agents.access_request_runtime import (
            register_protocol1_access_decision_hook,
        )
        from custom_agents.control_runtime import register_protocol1_stop_executor_hook
        from custom_agents.task_steering_runtime import (
            register_protocol1_steering_hooks,
        )

        register_protocol1_access_decision_hook()
        register_protocol1_stop_executor_hook()
        register_protocol1_steering_hooks()

    if enable_custody:
        from custom_agents.delegated_work_runtime import (
            register_expired_delegation_hook,
        )
        from custom_agents.pool_intake import mailbox_has_room, register_pool_ready_hook
        from custom_agents.task_message_runtime import register_pool_root_finalizer_hook
        from custom_agents.worker_handback_runtime import (
            register_confirmation_timeout_handback_hook,
        )

        register_expired_delegation_hook()
        register_pool_ready_hook()
        register_pool_root_finalizer_hook()
        register_confirmation_timeout_handback_hook()
        resolved_nc = getattr(js, "_nc", None)
        host_stub = SimpleNamespace(
            team=team_id,
            profile=SimpleNamespace(runtime=identity.runtime),
            host=SimpleNamespace(identity=identity, nc=resolved_nc, js=js),
            loop=asyncio.get_running_loop(),
            blob_store=resolved_blobs,
        )

        def _inbox_ready() -> bool:
            if getattr(agent, "paused", False):
                return False
            should_exit = agent.should_exit
            if should_exit is not None and should_exit.is_set():
                return False
            with contextlib.suppress(Exception):
                return bool(mailbox_has_room(agent))
            return True

        bridge = build_agent_protocol1_work_bridge(
            agent,
            host_stub,
            inbox_ready=_inbox_ready,
            on_admitted=_wake_agent,
            emit_claim_on_admit=True,
        )
        bridge._person_resolver = _person_resolver
        bridge._outgoing_attachment_loader = _load_outgoing_attachment
        bridge._blob_store = resolved_blobs
        if custody_ack_wait_seconds is not None and bridge._custody_coordinator is not None:
            bridge._custody_coordinator._ack_wait_seconds = max(0.05, float(custody_ack_wait_seconds))
    else:
        async def _admit_request(
            decoded: DecodedProtocol1TaskRequest,
            replay_admission: ReplayAdmission,
        ) -> ReplayStatus:
            envelope = decoded.envelope
            task_request = envelope.msg_content
            assert isinstance(task_request, Task)
            msg_meta = envelope.msg_meta or MessageMeta()
            source_queue = f"protocol1:{decoded.reply_edge or default_edge}"
            status = await agent.handle_task_request(
                task_request=task_request,
                msg_header=envelope.msg_header,
                msg_meta=msg_meta,
                message_handled_at=utc_now().isoformat(),
                source_queue_name=source_queue,
                message_stored_at=decoded.stored_at,
                replay_admission=replay_admission,
                replay_ledger=replay_ledger,
            )
            refresh = getattr(agent, "refresh_self_agent_state", None)
            if callable(refresh):
                should_exit = agent.should_exit
                await refresh(is_exiting=bool(should_exit.is_set()) if should_exit is not None else False)
            if status is ReplayStatus.NEW:
                _wake_agent()
            return status

        async def _admit_deferred(
            decoded: (
                DecodedProtocol1TaskAnswer
                | DecodedProtocol1CredentialFormResult
                | DecodedProtocol1ToolSetupResult
            ),
            replay_admission: ReplayAdmission,
        ) -> ReplayStatus:
            status: ReplayStatus = await agent.deferred_inbox.admit_with_replay(
                decoded.envelope,
                replay_admission=replay_admission,
            )
            if status is ReplayStatus.NEW:
                _wake_agent()
            return status

        async def _admit_question(
            decoded: Any,
            _verified: Any,
            replay_admission: ReplayAdmission,
        ) -> ReplayStatus:
            envelope = getattr(decoded, "task_query_envelope", None)
            if envelope is None:
                raise DeliveryRefused("task_unknown", task_id=getattr(decoded, "task_id", None))
            status: ReplayStatus = await agent.deferred_inbox.admit_with_replay(
                envelope,
                replay_admission=replay_admission,
            )
            if status is ReplayStatus.NEW:
                _wake_agent()
            return status

        on_steer_cb = None
        if subscribe_control:
            from custom_agents.protocol1_control_work import Protocol1ControlCoordinator

            ctrl_coord = Protocol1ControlCoordinator(agent_id=agent_id)

            async def _admit_steer(
                decoded: Any,
                verified: Any,
                replay_admission: ReplayAdmission,
            ) -> ReplayStatus:
                await ctrl_coord.handle_task_steer(
                    decoded,
                    verified,
                    agent=agent,
                    team_custody_repo=None,
                    team_id=team_id,
                    blob_store=resolved_blobs,
                )
                return replay_ledger.record_standalone(replay_admission)

            on_steer_cb = _admit_steer

        def _resolve_live_team_lead_id() -> Optional[str]:
            from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE

            known = getattr(getattr(agent, "known_agents", None), "agent_map", None)
            if isinstance(known, dict):
                for candidate_id, entry in sorted(known.items()):
                    if (
                        getattr(entry, "is_team_lead", False)
                        or getattr(entry, "named_agent_type", None) == TEAM_ARCHITECT_AGENT_TYPE
                    ):
                        cleaned = str(candidate_id).strip()
                        if cleaned:
                            return cleaned
            return None

        bridge = create_agent_protocol1_work_bridge(
            team_id=team_id,
            agent_id=agent_id,
            outbox_repository=outbox_repo,
            replay_ledger=replay_ledger,
            js=js,
            owner_scope=f"host:{team_id}:{identity.runtime}",
            identity_provider=lambda: identity,
            on_task_request=_admit_request,
            agent_role="lead" if is_lead else "worker",
            on_task_answer=_admit_deferred,
            on_task_question=_admit_question,
            on_task_steer=on_steer_cb,
            on_credential_form_result=_admit_deferred,
            on_tool_setup_result=_admit_deferred,
            person_resolver=_person_resolver,
            blob_store=resolved_blobs,
            outgoing_attachment_loader=_load_outgoing_attachment,
            runtime_state_store=getattr(task_manager, "runtime_state_store", None),
            team_lead_id_provider=_resolve_live_team_lead_id,
            task_info_lookup=getattr(task_manager, "get_task_info", None),
            partitions=partitions,
        )
    agent.protocol1.work_bridge = bridge
    agent._protocol1_default_edge = default_edge

    handle = LiveAgentBridgeHandle(
        bridge=bridge,
        identity=identity,
        blob_store=resolved_blobs,
    )
    handle._owns_verifier = _acquire_live_authority_verifier(handle)
    if not (subscribe_inbox or subscribe_control or subscribe_pool):
        return handle

    tr = contract_transport()
    receiver = Receiver(
        installation=TEST_INSTALLATION,
        team=team_id,
        target="agent",
        id=agent_id,
        runtime=identity.runtime,
        agent_role="lead" if is_lead else "worker",
    )

    agent_should_exit = agent.should_exit
    if subscribe_inbox:
        inbox_cons = next(
            c for c in agent_consumers(tr, team_id, agent_id, partitions) if c.config["durable_name"].startswith("agent~")
        )
        filter_subject = inbox_cons.config["filter_subject"]
        durable = inbox_cons.config["durable_name"]
        sub = await js.pull_subscribe(
            filter_subject,
            durable=durable,
            stream=inbox_cons.stream,
            config=ConsumerConfig(
                durable_name=durable,
                filter_subject=filter_subject,
                ack_policy=AckPolicy.EXPLICIT,
                deliver_policy=DeliverPolicy.ALL,
            ),
        )
        handle._sub = sub

        async def _handle(delivery: DurableDelivery) -> None:
            await bridge.handle_inbox_delivery(delivery)

        handle._task = asyncio.create_task(
            _run_pull_loop(
                sub,
                receiver=receiver,
                receiver_scope=replay_ledger.receiver_scope,
                trust_store=trust_store,
                handler=_handle,
                stop_event=handle._stop,
                should_exit=agent_should_exit,
                ready=bridge._check_inbox_ready if enable_custody else None,
            ),
            name=f"live_p1_agent_{team_id}_{agent_id}",
        )

    if subscribe_control or enable_custody:
        ctrl_cons = next(
            c for c in agent_consumers(tr, team_id, agent_id, partitions) if c.config["durable_name"].startswith("control~")
        )
        ctrl_sub = await js.pull_subscribe(
            ctrl_cons.config["filter_subject"],
            durable=ctrl_cons.config["durable_name"],
            stream=ctrl_cons.stream,
            config=ConsumerConfig(
                durable_name=ctrl_cons.config["durable_name"],
                filter_subject=ctrl_cons.config["filter_subject"],
                ack_policy=AckPolicy.EXPLICIT,
                deliver_policy=DeliverPolicy.ALL,
            ),
        )
        handle._extra_subs.append(ctrl_sub)

        async def _handle_ctrl(delivery: DurableDelivery) -> None:
            await bridge.handle_control_delivery(delivery)

        handle._extra_tasks.append(
            asyncio.create_task(
                _run_pull_loop(
                    ctrl_sub,
                    receiver=receiver,
                    receiver_scope=f"{replay_ledger.receiver_scope}:control",
                    trust_store=trust_store,
                    handler=_handle_ctrl,
                    stop_event=handle._stop,
                    should_exit=agent_should_exit,
                ),
                name=f"live_p1_ctrl_{team_id}_{agent_id}",
            )
        )

    if subscribe_pool and not is_lead and agent_type:
        pool_cons = pool_consumer(tr, team_id, agent_type)
        with contextlib.suppress(Exception):
            try:
                await js.consumer_info(pool_cons.stream, pool_cons.config["durable_name"])
            except Exception:
                await js.add_consumer(pool_cons.stream, config=ConsumerConfig(**pool_cons.config))
        pool_sub = await js.pull_subscribe(
            pool_cons.config["filter_subject"],
            durable=pool_cons.config["durable_name"],
            stream=pool_cons.stream,
        )
        handle._extra_subs.append(pool_sub)
        pool_receiver = Receiver(
            installation=TEST_INSTALLATION,
            team=team_id,
            target="pool",
            id=agent_type,
            runtime=identity.runtime,
            agent_role="worker",
        )

        async def _handle_pool(delivery: DurableDelivery) -> None:
            await bridge.handle_pool_delivery(delivery)

        handle._extra_tasks.append(
            asyncio.create_task(
                _run_pull_loop(
                    pool_sub,
                    receiver=pool_receiver,
                    receiver_scope=f"pool:{team_id}:{agent_type}:{agent_id}",
                    trust_store=trust_store,
                    handler=_handle_pool,
                    stop_event=handle._stop,
                    should_exit=agent_should_exit,
                    ready=bridge._check_pool_ready,
                    batch=1,
                ),
                name=f"live_p1_pool_{team_id}_{agent_type}_{agent_id}",
            )
        )

    return handle


async def publish_live_protocol1_task_request(
    *,
    js: Any,
    team_id: str,
    manager_id: str,
    task_id: str,
    instructions: str,
    delivery_ref: str = "dr_" + "T" * 43,
    conversation_id: Optional[str] = None,
    person_id: str = "user-1",
    edge_id: str = "web",
    partitions: int = DEFAULT_PARTITION_COUNT,
    copy_to_team: bool = False,
    target_kind: str = "agent",
    parent_task_id: Optional[str] = None,
    root_task_id: Optional[str] = None,
    origin: str = "person_request",
    time_zone: str = "America/Chicago",
    parallel_thread: bool = False,
    reply_target: Optional[str] = None,
    reply_id: Optional[str] = None,
    sender_identity: Optional[HostIdentity] = None,
    sender_agent: Optional[str] = None,
    schedule_id: Optional[str] = None,
) -> None:
    """Publish a real signed protocol 1 ``task.request`` onto live JetStream (with optional ``work.team`` copy)."""

    from access_control.ownership import request_context_id
    from assistant_gateway.protocol1_work import build_task_request_body
    from custom_agents.protocol1_delegation import build_delegated_task_request_body
    from custom_messages.enums import MessageMetaType
    from custom_transport.protocol1.authority_tokens import root_task_token
    from protocol1_durable.durable_outbox import sign_durable_frame
    from tests.broker_access_support import broker_person_ref

    gw_identity = broker_gateway_identity(team_id)
    token_issuer = broker_scheduler_identity(team_id) if schedule_id else gw_identity
    signer = sender_identity or token_issuer
    broker_people_store().register(team_id, person_id, roles=("member",))
    person_ref = broker_person_ref(person_id)
    resolved_root = root_task_id or task_id
    if schedule_id is None and parent_task_id is None:
        resolved_request_id = request_context_id(
            Task(
                task_id=task_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement=instructions,
            ),
            conversation_id=conversation_id,
        )
    else:
        resolved_request_id = f"req_{resolved_root}"
    authority = root_task_token(
        token_issuer,
        team=team_id,
        root_task_id=resolved_root,
        request_id=resolved_request_id,
        person_ref=person_ref,
        schedule_id=schedule_id,
        issued=utc_now(),
    )
    effective_reply_target = reply_target or "edge"
    effective_origin = (
        "delegation"
        if (parent_task_id is not None or (effective_reply_target != "edge" and origin == "person_request"))
        else origin
    )
    if target_kind == "pool" or parent_task_id is not None or effective_origin == "delegation":
        body = build_delegated_task_request_body(
            task_id=task_id,
            root_task_id=resolved_root,
            parent_task_id=parent_task_id,
            instructions=instructions,
            reply_target=effective_reply_target,
            reply_id=reply_id or edge_id,
            target_kind=target_kind,
            target_id=manager_id,
            delivery_ref=delivery_ref if effective_reply_target == "edge" else None,
            conversation_id=conversation_id,
            origin=effective_origin,
            time_zone=time_zone,
        )
    else:
        body = build_task_request_body(
            task_id=task_id,
            instructions=instructions,
            reply_edge=edge_id,
            delivery_ref=delivery_ref,
            conversation_id=conversation_id,
            delivery_mode="interactive",
            origin=origin,
            time_zone=time_zone,
            parallel_thread=parallel_thread,
        )
        body["target"] = {"kind": "agent", "id": manager_id}
        if reply_target and reply_target != "edge":
            body["work"]["reply_to"] = {"target": reply_target, "id": reply_id or edge_id}
            body["work"].pop("delivery_ref", None)
            if body["work"].get("origin") == "person_request":
                body["work"]["origin"] = "delegation"
    now = utc_now()
    # Decision 43: pool task.request carries NO authority token; agent-targeted carries authority.
    primary_authority = None if target_kind == "pool" else authority
    primary_audience = {"installation": TEST_INSTALLATION, "team": team_id, "target": target_kind, "id": manager_id}
    signed = sign_durable_frame(
        identity=signer,
        kind="task.request",
        body=body,
        audience=primary_audience,
        team=team_id,
        agent=sender_agent,
        authority=primary_authority,
        issued_at=now,
    )
    if copy_to_team:
        copy_signed = sign_durable_frame(
            identity=signer,
            kind="task.request",
            body=body,
            audience={"installation": TEST_INSTALLATION, "team": team_id, "target": "team_services", "id": team_id},
            team=team_id,
            agent=sender_agent,
            authority=authority,
            causation_id=signed.message_id,
            issued_at=now,
        )
        await js.publish(copy_signed.subject, copy_signed.frame_bytes, headers=copy_signed.headers)
    await js.publish(signed.subject, signed.frame_bytes, headers=signed.headers)


async def publish_live_protocol1_task_answer(
    *,
    js: Any,
    team_id: str,
    manager_id: str,
    task_id: str,
    root_task_id: str,
    question_id: str,
    text: str,
    person_id: str = "user-1",
    selected_choice_ids: Sequence[str] = (),
) -> None:
    """Publish a real signed protocol 1 ``task.answer`` from the test gateway onto live JetStream."""

    from access_control.ownership import answer_context_id
    from assistant_gateway.protocol1_work import build_task_answer_body
    from custom_messages.contracts.task_v1 import TaskQuery
    from custom_messages.enums import MessageMetaType
    from custom_transport.protocol1.authority_tokens import root_task_token
    from protocol1_durable.durable_outbox import sign_durable_frame
    from tests.broker_access_support import broker_person_ref

    identity = broker_gateway_identity(team_id)
    broker_people_store().register(team_id, person_id, roles=("member",))
    person_ref = broker_person_ref(person_id)
    answer_req_id = answer_context_id(
        TaskQuery(
            task_query_id=question_id,
            parent_task_id=task_id,
            query_type=MessageMetaType.RESPONSE,
            message=text,
        )
    )
    authority = root_task_token(
        identity,
        team=team_id,
        root_task_id=root_task_id,
        request_id=answer_req_id,
        person_ref=person_ref,
        issued=utc_now(),
    )
    body = build_task_answer_body(
        question_id=question_id,
        task_id=task_id,
        text=text,
        selected_choice_ids=tuple(selected_choice_ids),
    )
    signed = sign_durable_frame(
        identity=identity,
        kind="task.answer",
        body=body,
        audience={"installation": TEST_INSTALLATION, "team": team_id, "target": "agent", "id": manager_id},
        team=team_id,
        authority=authority,
        issued_at=utc_now(),
    )
    await js.publish(signed.subject, signed.frame_bytes, headers=signed.headers)


async def publish_live_protocol1_tool_setup_result(
    *,
    js: Any,
    team_id: str,
    manager_id: str,
    result: Any,
) -> None:
    """Publish a real signed protocol 1 ``tool.setup.result`` from the test gateway onto live JetStream."""

    from assistant_gateway.protocol1_work import build_tool_setup_result_body
    from protocol1_durable.durable_outbox import sign_durable_frame

    identity = broker_gateway_identity(team_id)
    body = build_tool_setup_result_body(result)
    signed = sign_durable_frame(
        identity=identity,
        kind="tool.setup.result",
        body=body,
        audience={"installation": TEST_INSTALLATION, "team": team_id, "target": "agent", "id": manager_id},
        team=team_id,
        issued_at=utc_now(),
    )
    await js.publish(signed.subject, signed.frame_bytes, headers=signed.headers)


async def publish_live_protocol1_credential_form_result(
    *,
    js: Any,
    team_id: str,
    manager_id: str,
    result: Any,
) -> None:
    """Publish a real signed protocol 1 ``credential.form.result`` from the test gateway onto live JetStream."""

    from assistant_gateway.protocol1_work import build_credential_form_result_body
    from protocol1_durable.durable_outbox import sign_durable_frame

    identity = broker_gateway_identity(team_id)
    body = build_credential_form_result_body(result)
    signed = sign_durable_frame(
        identity=identity,
        kind="credential.form.result",
        body=body,
        audience={"installation": TEST_INSTALLATION, "team": team_id, "target": "agent", "id": manager_id},
        team=team_id,
        issued_at=utc_now(),
    )
    await js.publish(signed.subject, signed.frame_bytes, headers=signed.headers)


async def publish_live_protocol1_task_question(
    *,
    js: Any,
    team_id: str,
    target_agent_id: str,
    sender_agent_id: str,
    query: Any,
    task_id: Optional[str] = None,
    root_task_id: Optional[str] = None,
    person_id: str = "owner",
    can_answer: str = "lead",
) -> None:
    """Publish a real signed agent-to-agent protocol 1 ``task.question`` onto live JetStream."""

    from custom_agents.protocol1_work import build_task_question_body
    from protocol1_durable.durable_outbox import sign_durable_frame

    worker_identity = live_agent_identity(team_id, sender_agent_id, is_lead=False, agent_type="WebResearchAgent")
    broker_people_store().register(team_id, person_id, roles=("member",))
    resolved_task = task_id or getattr(query, "parent_task_id", None) or "task"
    body = build_task_question_body(
        query=query,
        task_id=resolved_task,
        can_answer=can_answer,
        require_delivery_ref=False,
    )
    signed = sign_durable_frame(
        identity=worker_identity,
        kind="task.question",
        body=body,
        audience={"installation": TEST_INSTALLATION, "team": team_id, "target": "agent", "id": target_agent_id},
        team=team_id,
        agent=sender_agent_id,
        authority=None,
        issued_at=utc_now(),
    )
    await js.publish(signed.subject, signed.frame_bytes, headers=signed.headers)


async def publish_live_protocol1_task_steer(
    *,
    js: Any,
    team_id: str,
    target_agent_id: str,
    task_id: str,
    steer_id: str,
    text: str,
) -> None:
    """Publish a real signed protocol 1 ``task.steer`` from ``team_services`` onto ``work.control.<agent>``."""

    from protocol1_durable.durable_outbox import sign_durable_frame

    ts_identity = broker_scheduler_identity(team_id)
    body: dict[str, Any] = {
        "steer_id": steer_id,
        "task_id": task_id,
        "action": {
            "type": "guidance",
            "source": "person_as_is",
            "text": text,
        },
    }
    signed = sign_durable_frame(
        identity=ts_identity,
        kind="task.steer",
        body=body,
        audience={"installation": TEST_INSTALLATION, "team": team_id, "target": "agent", "id": target_agent_id},
        team=team_id,
        agent=None,
        authority=None,
        issued_at=utc_now(),
    )
    await js.publish(signed.subject, signed.frame_bytes, headers=signed.headers)

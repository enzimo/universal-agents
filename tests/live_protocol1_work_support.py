"""Live JetStream protocol 1 work harness for integration tests against real NATS 2.15.3.

Wires real ``GatewayProtocol1WorkBridge`` and ``AgentProtocol1WorkBridge`` instances over
actual JetStream streams (``UA1_TEAM_WORK_<team>``, ``UA1_EDGE_WORK_<team>``,
``UA1_PART_<team>~<p>``, ``UA1_DLQ_<team>``) with real Ed25519 signing/verification via the
shared protocol 1 test authority (``tests.broker_access_support``).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from nats.errors import TimeoutError as NatsTimeoutError
from nats.js.api import AckPolicy, ConsumerConfig, DeliverPolicy, StorageType, StreamConfig

from assistant_gateway.attachments import (
    gateway_staged_attachment_reader,
    read_outgoing_attachment_bytes,
    stage_verified_blob_attachment,
)
from assistant_gateway.config import GatewayInstanceConfig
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
    queue_stream_config,
    team_queue_streams,
)
from custom_messages.wire.trust import sign_state
from custom_transport.protocol1.contract_files import transport as contract_transport
from custom_transport.protocol1.delivery_refs import DeliveryRefs, ensure_delivery_ref_key
from custom_transport.protocol1.durable_receiver import DurableDelivery
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.live import LiveReplayRecord, utc_now
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus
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
    partitions: int = DEFAULT_PARTITION_COUNT,
) -> list[str]:
    """Create ``UA1_TEAM_WORK``, ``UA1_EDGE_WORK``, ``UA1_DLQ``, and needed ``UA1_PART`` streams."""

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
                    storage=StorageType.MEMORY,
                    metadata=dict(cfg.get("metadata") or {}),
                )
            )
            created.append(spec.name)
        except Exception:
            # Already exists on this broker.
            created.append(spec.name)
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
) -> None:
    replay = LiveReplayRecord()
    while not stop_event.is_set():
        try:
            messages = await sub.fetch(batch=8, timeout=0.25)
        except (asyncio.TimeoutError, NatsTimeoutError):
            continue
        except Exception:
            if stop_event.is_set():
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
            except Exception as exc:
                LOGGER.warning(
                    "Live protocol 1 test consumer handler failed. subject=%s error=%s",
                    getattr(msg, "subject", "?"),
                    exc,
                    exc_info=True,
                )
                with contextlib.suppress(Exception):
                    await msg.nak(delay=0.2)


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


@dataclass
class LiveAgentBridgeHandle:
    """Running live-JetStream ``AgentProtocol1WorkBridge`` + ``UA1_PART`` inbox consumer."""

    bridge: AgentProtocol1WorkBridge
    identity: HostIdentity
    blob_store: InMemoryProtocol1BlobStore
    _stop: asyncio.Event = field(default_factory=asyncio.Event)
    _task: Optional[asyncio.Task[Any]] = None
    _sub: Any = None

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
) -> LiveAgentBridgeHandle:
    """Attach a real live-JetStream ``AgentProtocol1WorkBridge`` to ``agent`` and optionally pull its partition inbox."""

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

    async def _admit_request(
        decoded: DecodedProtocol1TaskRequest,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        envelope = decoded.envelope
        task_request = envelope.msg_content
        assert isinstance(task_request, Task)
        msg_meta = envelope.msg_meta or MessageMeta()
        source_queue = f"protocol1:{decoded.reply_edge or default_edge}"
        status = await agent._handle_task_request(
            task_request=task_request,
            msg_header=envelope.msg_header,
            msg_meta=msg_meta,
            message_handled_at=utc_now().isoformat(),
            source_queue_name=source_queue,
            message_stored_at=decoded.stored_at,
            replay_admission=replay_admission,
            replay_ledger=replay_ledger,
        )
        refresh = getattr(agent, "_refresh_self_agent_state", None)
        if callable(refresh):
            should_exit = getattr(agent, "_should_exit", None)
            await refresh(is_exiting=bool(should_exit.is_set()) if should_exit is not None else False)
        if status is ReplayStatus.NEW:
            wake = getattr(agent, "_wake_event", None)
            if wake is not None:
                wake.set()
            notify = getattr(agent, "_notify_pending_work", None)
            if callable(notify):
                notify()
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
            wake = getattr(agent, "_wake_event", None)
            if wake is not None:
                wake.set()
            notify = getattr(agent, "_notify_pending_work", None)
            if callable(notify):
                notify()
        return status

    bridge = create_agent_protocol1_work_bridge(
        team_id=team_id,
        agent_id=agent_id,
        outbox_repository=outbox_repo,
        replay_ledger=replay_ledger,
        js=js,
        owner_scope=f"host:{team_id}:{identity.runtime}",
        identity_provider=lambda: identity,
        on_task_request=_admit_request,
        on_task_answer=_admit_deferred,
        on_credential_form_result=_admit_deferred,
        on_tool_setup_result=_admit_deferred,
        person_resolver=_person_resolver,
        blob_store=resolved_blobs,
        outgoing_attachment_loader=_load_outgoing_attachment,
        partitions=partitions,
    )
    agent._protocol1_work_bridge = bridge
    agent._protocol1_default_edge = default_edge

    handle = LiveAgentBridgeHandle(
        bridge=bridge,
        identity=identity,
        blob_store=resolved_blobs,
    )
    if not subscribe_inbox:
        return handle

    tr = contract_transport()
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
    receiver = Receiver(
        installation=TEST_INSTALLATION,
        team=team_id,
        target="agent",
        id=agent_id,
        runtime=identity.runtime,
        agent_role="lead" if is_lead else "worker",
    )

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
        ),
        name=f"live_p1_agent_{team_id}_{agent_id}",
    )
    return handle


async def publish_live_protocol1_task_request(
    *,
    js: Any,
    team_id: str,
    manager_id: str,
    task_id: str,
    instructions: str,
    delivery_ref: str,
    conversation_id: Optional[str] = None,
    person_id: str = "user-1",
    edge_id: str = "web",
    partitions: int = DEFAULT_PARTITION_COUNT,
) -> None:
    """Publish a real signed protocol 1 ``task.request`` from the test gateway onto live JetStream."""

    from assistant_gateway.protocol1_work import build_task_request_body
    from custom_transport.protocol1.authority_tokens import root_task_token
    from custom_transport.protocol1.durable_outbox import sign_durable_frame
    from tests.broker_access_support import broker_person_ref

    identity = broker_gateway_identity(team_id)
    broker_people_store().register(team_id, person_id, roles=("member",))
    person_ref = broker_person_ref(person_id)
    request_id = f"req_{task_id}"
    authority = root_task_token(
        identity,
        team=team_id,
        root_task_id=task_id,
        request_id=request_id,
        person_ref=person_ref,
        issued=utc_now(),
    )
    body = build_task_request_body(
        task_id=task_id,
        instructions=instructions,
        reply_edge=edge_id,
        delivery_ref=delivery_ref,
        conversation_id=conversation_id,
        delivery_mode="interactive",
        origin="person_request",
        time_zone="America/Chicago",
    )
    signed = sign_durable_frame(
        identity=identity,
        kind="task.request",
        body=body,
        audience={"installation": TEST_INSTALLATION, "team": team_id, "target": "agent", "id": manager_id},
        team=team_id,
        authority=authority,
        issued_at=utc_now(),
    )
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

    from assistant_gateway.protocol1_work import build_task_answer_body
    from custom_transport.protocol1.authority_tokens import root_task_token
    from custom_transport.protocol1.durable_outbox import sign_durable_frame
    from tests.broker_access_support import broker_person_ref

    identity = broker_gateway_identity(team_id)
    broker_people_store().register(team_id, person_id, roles=("member",))
    person_ref = broker_person_ref(person_id)
    authority = root_task_token(
        identity,
        team=team_id,
        root_task_id=root_task_id,
        request_id=f"req_{root_task_id}",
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
    from custom_transport.protocol1.durable_outbox import sign_durable_frame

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
    from custom_transport.protocol1.durable_outbox import sign_durable_frame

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


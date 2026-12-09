"""Live end-to-end operator-mode NATS 2.15.3 tests for phase 3 step 7a (A6).

Runs real ``TeamWorkInbox`` + ``TeamCustodyService`` + ``TeamViewTaskWriter``,
``GatewayTeamViewTasks`` + ``GatewayProtocol1WorkBridge``,
``AgentProtocol1WorkBridge`` + ``Protocol1CustodyCoordinator``, and
``WorkerPoolController`` against an isolated operator-mode ``nats-server``
(v2.15.3) with 96 partition mappings and real generated role JWTs from
``contracts/messages/v1/generated/permissions/*.json``:

1. End-to-end root task, named-agent delegation (``work.agent.<agent>``), and
   worker-pool delegation (``work.pool.<type>``), verifying Decision 43 on the
   live wire (the raw frame in ``UA1_POOL_WORK_<team>`` has NO ``authority``
   token while its ``work.team`` copy carries the signed root-task token),
   ``task.claimed`` -> ``custody.confirmed`` delivering the authority token to
   the pool worker, ``task.question`` / ``task.answer`` round-trip, and
   ``task.result`` releasing custody and ``UA1_TEAM_VIEW_<team>``.
2. Two distinct worker hosts (``worker-host-1`` / ``researcher-2`` and
   ``worker-host-2`` / ``researcher-3``, each on its own generated
   ``worker_host`` JWT) racing to claim one pool task: exactly one wins
   (``custody.confirmed`` with the authority token) and the other loses
   (``custody.moved`` with ``reason="claimed_elsewhere"`` and drops its copy).
3. ``UA1_TEAM_VIEW_<team>`` task entry updates and gateway refusal of
   non-holder output (``task.result``, ``task.question``, ``person.notify``)
   and stale ``custody_token`` with signed ``delivery.refused`` delivered back
   to the sender's ``control~<agent>`` queue, followed by legitimate holder
   delivery and ``delivery.receipt`` cleanup.
4. ``WorkerPoolController`` scaling from real ``UA1_POOL_WORK_<team>`` consumer
   state under the real generated ``lead_host`` JWT (``CONSUMER.INFO`` only,
   no ``STREAM.MSG.GET`` or ``CONSUMER.CREATE``), plus C36 unjoined-host
   deferral verification.
5. Confirmation-timeout ``not_started`` handback: when ``custody.confirmed``
   never arrives within ``ack_wait_seconds``, the claiming worker drops its
   unstarted copy and sends ``task.handback(disposition="not_started")``
   without ``custody_token``; ``team_services`` transitions custody to
   ``handed_back`` and clears ``holder`` in ``UA1_TEAM_VIEW_<team>``, and the
   lead verifies and redispatches a fresh ``task.request`` to the pool.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from contextlib import AsyncExitStack
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import patch

import pytest
from pydantic import MISSING
from nats.js.api import ConsumerConfig, KeyValueConfig

from access_control.authority_verifier import AuthorityTokenVerifier, use_process_verifier
from access_control.people import PERSON_ROLE_MEMBER, PERSON_ROLE_OWNER
from assistant_gateway.application.deferred_delivery import (
    GatewayDeferredDeliveryApplication,
    GatewayDeferredDeliverySettings,
)
from assistant_gateway.application.delivery_presentation import GatewayDeliveryPresentation
from assistant_gateway.application.delivery_projection import (
    GatewayDeliveryProjection,
    GatewayDeliveryProjectionSettings,
)
from assistant_gateway.application.delivery_service import GatewayDeliveryService
from assistant_gateway.application.gateway_application import GatewayDeliveryEvent
from assistant_gateway.application.manager_client import (
    GatewayManagerClient,
    GatewayManagerClientSettings,
)
from assistant_gateway.application.pending_questions import GatewayPendingQuestions
from assistant_gateway.application.request_service import GatewayRequestService
from assistant_gateway.application.unsolicited_delivery import (
    GatewayUnsolicitedDeliveryApplication,
    GatewayUnsolicitedDeliverySettings,
)
from assistant_gateway.config import GatewayInstanceConfig
from assistant_gateway.config_delivery_attachments import ConfigGatewayDeliveryAttachmentResolver
from assistant_gateway.delivery import GatewayDeliveryPolicy, GatewayQuietHoursPolicy
from assistant_gateway.domain.protocol1_ports import (
    GatewayDeliveryReceiptDispatch,
    GatewayTaskRequestDispatch,
)
from assistant_gateway.domain.request_state import REQUEST_KIND_INTERACTIVE, RUN_STATE_RUNNING
from assistant_gateway.protocol1_work import GatewayProtocol1WorkBridge
from assistant_gateway.team_view_tasks import GatewayTeamViewTasks
from custom_agents.conversation_store import ConversationStore
from custom_agents.delegated_work_runtime import register_expired_delegation_hook
from custom_agents.pool_intake import register_pool_ready_hook
from custom_agents.protocol1_custody_runtime import Protocol1CustodyCoordinator
from custom_agents.protocol1_delegation import (
    DecodedAgentTaskQuestion,
    DecodedDelegatedTaskResult,
    DecodedTaskClaimed,
    build_delegated_task_request_body,
)
from custom_agents.protocol1_work import (
    AgentProtocol1WorkBridge,
    DecodedProtocol1TaskAnswer,
    DecodedProtocol1TaskRequest,
    build_agent_protocol1_work_bridge,
    create_agent_protocol1_work_bridge,
)
from custom_agents.task_manager import TaskManager, admit_task_with_replay
from custom_agents.task_message_runtime import register_pool_root_finalizer_hook
from custom_agents.task_operation_runtime import TaskOperationRuntime
from custom_agents.worker_handback_runtime import register_confirmation_timeout_handback_hook
from custom_agents.worker_pool_controller import WorkerPoolController
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.schedule_worker_v1 import AgentLaunchResultV1
from custom_messages.contracts.task_v1 import Task, TaskAnswer, TaskQuery
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType, TaskQueryReason
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.kinds import PROTOCOL
from custom_messages.wire.permissions import HostPlacement, host_permissions
from custom_messages.wire.queues import edge_consumer, pool_consumer, pool_stream_name
from custom_messages.wire.trust import AuthorityKey, TrustStore, sign_state
from custom_transport.protocol1 import host_keys
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.blobs import sha256_unpadded
from custom_transport.protocol1.contract_files import transport as contract_transport
from custom_transport.protocol1.delivery_refs import DeliveryRefs
from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.live import LiveHost, utc_now
from custom_transport.protocol1.state_records import StateRecords
from custom_transport.protocol1.trust_state import PersistentTrustStore
from id_generation import new_id
from installation_authority.service import (
    CERTIFICATE_LIFETIME,
    REVOCATIONS_LIFETIME,
    certificate_key,
    revocations_key,
)
from runtime_settings.instance_layout import InstanceLayout
from runtime_settings.schedule_workers import ScheduleWorkersConfig
from runtime_settings.worker_pools import WorkerPoolsConfig
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.delegated_task_repository import DelegatedTaskRepository
from storage.gateway_state_repository import create_gateway_state_repository
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus
from storage.team_custody_repository import TeamCustodyRepository
from team_services.custody import TeamCustodyService
from team_services.sessions import SESSION_LIFETIME, session_key
from team_services.team_view import TeamViewTaskWriter, team_view_task_key
from team_services.work_inbox import TeamWorkInbox
from tests.test_live_message_contract import (
    COUNT,
    INSTALLATION,
    TEAM,
    TEAM_WORK,
    connect,
    consumer_config,
    create_topology,
    isolated_broker,  # noqa: F401 - pytest fixture
    part,
    role_document,
)

pytestmark = [pytest.mark.integration, pytest.mark.live, pytest.mark.nats]

ADMIN_ID = "person-admin-live-7a"
ADMIN_REF = "p-adminlive7a00000000001"
ALICE_ID = "person-alice-live-7a"
ALICE_REF = "p-alicelive7a00000000001"
ALICE_SESSION = "web:chat-alice-7a"

LEAD_AGENT_ID = "lead"
LEAD2_AGENT_ID = "lead-2"
WORKER1_AGENT_ID = "researcher-2"
WORKER2_AGENT_ID = "researcher-3"
POOL_TYPE = "researcher"

LEAD_SESSION_ID = "s-lead-7a"
LEAD2_SESSION_ID = "s-lead2-7a"
WORKER1_SESSION_ID = "s-worker1-7a"
WORKER2_SESSION_ID = "s-worker2-7a"


class _SimpleIdGen:
    def __init__(self) -> None:
        self._n = 0

    def new_correlation_id(self) -> str:
        self._n += 1
        return f"corr_7a_{self._n}"

    def new_session_key(self) -> str:
        self._n += 1
        return f"sess_7a_{self._n}"

    def new_conversation_id(self) -> str:
        self._n += 1
        return f"conv_7a_{self._n}"


class _EmptyAttachments:
    def resolve(self, _content: object, *, person_id: str | None) -> tuple[Any, ...]:
        _ = person_id
        return ()


class _ImmediatePolicyProvider:
    def current_delivery_policy(self) -> GatewayDeliveryPolicy:
        return GatewayDeliveryPolicy(
            quiet_hours=GatewayQuietHoursPolicy(
                enabled=False,
                start_hour_local=22,
                end_hour_local=7,
                allow_urgent_delivery=True,
            ),
            digest_delivery_hour_local=8,
            urgent_keywords=(),
        )


class _UtcClock:
    def now_iso(self) -> str:
        return format_timestamp(utc_now())

    def now_utc(self) -> datetime:
        return utc_now()


class _RecordingEventOutput:
    def __init__(self, events: list[GatewayDeliveryEvent]) -> None:
        self._events = events

    async def emit(self, event: GatewayDeliveryEvent) -> None:
        self._events.append(event)


async def _wait_until(predicate: Any, *, timeout: float = 10.0, message: str = "condition") -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError(f"Timed out waiting for live step 7a condition: {message}")
        await asyncio.sleep(0.02)


def _issue_live_trust(tmp_path: Path, now: datetime) -> dict[str, Any]:
    """Build signed certificates, revocations, and sessions for gateway, lead, two worker hosts, and team_services."""

    layout = InstanceLayout(tmp_path / "live_trust_7a")
    auth_keys, _ = host_keys.ensure_authority_keys(layout, INSTALLATION)
    gw_keys, _ = host_keys.ensure_host_keys(layout, "gateway-1")
    lead_keys, _ = host_keys.ensure_host_keys(layout, "lead-host-1")
    lead2_keys, _ = host_keys.ensure_host_keys(layout, "lead-host-2")
    w1_keys, _ = host_keys.ensure_host_keys(layout, "worker-host-1")
    w2_keys, _ = host_keys.ensure_host_keys(layout, "worker-host-2")
    ts_keys, _ = host_keys.ensure_host_keys(layout, "team-services-1")

    issued = now - timedelta(seconds=60)
    authority_key = AuthorityKey(
        installation=INSTALLATION,
        key_id=auth_keys.key_id,
        public_key=auth_keys.private_key.public_key(),
    )

    def _cert_doc(
        keys: host_keys.HostKeys,
        *,
        roles: list[str],
        agent_types: list[str],
        session_limit: int,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "certificate_id": f"cert.{keys.runtime}.1",
            "installation": INSTALLATION,
            "runtime": keys.runtime,
            "teams": [TEAM],
            "roles": sorted(roles),
            "membership_epoch": 1,
            "revocation_epoch": 1,
            "application_key": {
                "key_id": keys.key_id,
                "public_key": keys.public_key_text,
            },
            "nats_public_key": keys.nats_public_key,
            "agent_types": sorted(agent_types),
            "session_limit": session_limit,
            "connection_class": "connected",
            "protocol": PROTOCOL,
            "deployment": "local",
            "profile_sha256": sha256_unpadded(keys.runtime.encode("utf-8")),
            "software": {"name": "universal-agents", "version": "0.10.0"},
            "issued_at": format_timestamp(issued),
            "expires_at": format_timestamp(issued + CERTIFICATE_LIFETIME),
        }
        return sign_state(
            {
                "record": "certificate",
                "protocol": PROTOCOL,
                "key": certificate_key(INSTALLATION, keys.runtime, 1),
                "writer": {
                    "type": "authority",
                    "installation": INSTALLATION,
                    "key_id": auth_keys.key_id,
                },
                "sequence": 1,
                "issued_at": format_timestamp(issued),
                "body": body,
            },
            auth_keys.private_key,
        )

    def _session_doc(
        session_id: str,
        *,
        agent_id: str,
        agent_type: str,
        agent_role: str,
        runtime: str,
    ) -> dict[str, Any]:
        return sign_state(
            {
                "record": "agent_session",
                "protocol": PROTOCOL,
                "key": session_key(INSTALLATION, TEAM, session_id),
                "writer": {
                    "type": "host",
                    "installation": INSTALLATION,
                    "runtime": "team-services-1",
                    "membership_epoch": 1,
                    "key_id": ts_keys.key_id,
                },
                "sequence": 1,
                "issued_at": format_timestamp(issued),
                "body": {
                    "session": session_id,
                    "installation": INSTALLATION,
                    "team": TEAM,
                    "agent": agent_id,
                    "agent_type": agent_type,
                    "agent_role": agent_role,
                    "runtime": runtime,
                    "placement_revision": 1,
                    "started_at": format_timestamp(issued),
                    "ends_at": format_timestamp(issued + SESSION_LIFETIME),
                },
            },
            ts_keys.application_key,
        )

    gw_cert_doc = _cert_doc(gw_keys, roles=["gateway"], agent_types=[], session_limit=0)
    lead_cert_doc = _cert_doc(
        lead_keys, roles=["lead_host"], agent_types=["manager", POOL_TYPE], session_limit=4
    )
    lead2_cert_doc = _cert_doc(
        lead2_keys, roles=["lead_host"], agent_types=["manager", POOL_TYPE], session_limit=4
    )
    w1_cert_doc = _cert_doc(
        w1_keys, roles=["worker_host"], agent_types=[POOL_TYPE], session_limit=4
    )
    w2_cert_doc = _cert_doc(
        w2_keys, roles=["worker_host"], agent_types=[POOL_TYPE], session_limit=4
    )
    ts_cert_doc = _cert_doc(ts_keys, roles=["team_services"], agent_types=[], session_limit=0)

    rev_doc = sign_state(
        {
            "record": "revocations",
            "protocol": PROTOCOL,
            "key": revocations_key(INSTALLATION),
            "writer": {
                "type": "authority",
                "installation": INSTALLATION,
                "key_id": auth_keys.key_id,
            },
            "sequence": 1,
            "issued_at": format_timestamp(issued),
            "body": {
                "installation": INSTALLATION,
                "revocation_epoch": 1,
                "entries": [],
                "expires_at": format_timestamp(issued + REVOCATIONS_LIFETIME),
            },
        },
        auth_keys.private_key,
    )

    lead_sess = _session_doc(
        LEAD_SESSION_ID,
        agent_id=LEAD_AGENT_ID,
        agent_type="manager",
        agent_role="lead",
        runtime="lead-host-1",
    )
    lead2_sess = _session_doc(
        LEAD2_SESSION_ID,
        agent_id=LEAD2_AGENT_ID,
        agent_type="manager",
        agent_role="lead",
        runtime="lead-host-2",
    )
    w1_sess = _session_doc(
        WORKER1_SESSION_ID,
        agent_id=WORKER1_AGENT_ID,
        agent_type=POOL_TYPE,
        agent_role="worker",
        runtime="worker-host-1",
    )
    w2_sess = _session_doc(
        WORKER2_SESSION_ID,
        agent_id=WORKER2_AGENT_ID,
        agent_type=POOL_TYPE,
        agent_role="worker",
        runtime="worker-host-2",
    )

    raw_records = [
        json.dumps(doc).encode("utf-8")
        for doc in (
            gw_cert_doc,
            lead_cert_doc,
            lead2_cert_doc,
            w1_cert_doc,
            w2_cert_doc,
            ts_cert_doc,
            rev_doc,
            lead_sess,
            lead2_sess,
            w1_sess,
            w2_sess,
        )
    ]

    def _make_store(name: str) -> PersistentTrustStore:
        store = TrustStore(INSTALLATION, [authority_key], partition_count=COUNT)
        for raw in raw_records:
            store.add(raw, now=now)
        return PersistentTrustStore(store, tmp_path / f"trust-{name}.json")

    base = _make_store("base").store
    gw_cert = base.host_certificate(INSTALLATION, "gateway-1", 1)
    lead_cert = base.host_certificate(INSTALLATION, "lead-host-1", 1)
    lead2_cert = base.host_certificate(INSTALLATION, "lead-host-2", 1)
    w1_cert = base.host_certificate(INSTALLATION, "worker-host-1", 1)
    w2_cert = base.host_certificate(INSTALLATION, "worker-host-2", 1)
    ts_cert = base.host_certificate(INSTALLATION, "team-services-1", 1)
    assert gw_cert and lead_cert and lead2_cert and w1_cert and w2_cert and ts_cert

    return {
        "make_store": _make_store,
        "gw_id": HostIdentity(gw_keys, gw_cert),
        "lead_id": HostIdentity(lead_keys, lead_cert, sessions={LEAD_AGENT_ID: LEAD_SESSION_ID}),
        "lead2_id": HostIdentity(lead2_keys, lead2_cert, sessions={LEAD2_AGENT_ID: LEAD2_SESSION_ID}),
        "worker1_id": HostIdentity(w1_keys, w1_cert, sessions={WORKER1_AGENT_ID: WORKER1_SESSION_ID}),
        "worker2_id": HostIdentity(w2_keys, w2_cert, sessions={WORKER2_AGENT_ID: WORKER2_SESSION_ID}),
        "ts_id": HostIdentity(ts_keys, ts_cert),
    }


def _seed_people(storage: StorageSettings, now: datetime) -> AccessRepository:
    repo = AccessRepository(storage)
    for pid, pref, roles in (
        (ADMIN_ID, ADMIN_REF, (PERSON_ROLE_OWNER,)),
        (ALICE_ID, ALICE_REF, (PERSON_ROLE_MEMBER,)),
    ):
        repo.record_person(
            TeamPersonV1(
                team_id=TEAM,
                person_id=pid,
                person_ref=pref,
                standing=PersonStanding.ACTIVE,
                roles=roles,
                changed_at_utc=now,
            )
        )
    return repo


async def _provision_step7a_topology(
    admin: Any,
    *,
    agents: tuple[str, ...] = (LEAD_AGENT_ID, WORKER1_AGENT_ID, WORKER2_AGENT_ID),
    pools: tuple[str, ...] = (POOL_TYPE,),
) -> None:
    """Create protocol 1 streams, consumers, and ``UA1_TEAM_VIEW_<team>`` KV bucket."""

    admin_js = admin.nc.jetstream()
    await create_topology(admin, list(agents))
    await admin_js.add_consumer(TEAM_WORK, config=consumer_config("team_services"))
    edge_spec = edge_consumer(contract_transport(), TEAM, "web")
    await admin_js.add_consumer(edge_spec.stream, config=ConsumerConfig(**edge_spec.config))
    for pool_name in pools:
        spec = pool_consumer(contract_transport(), TEAM, pool_name)
        await admin_js.add_consumer(
            spec.stream,
            config=ConsumerConfig(**spec.config),
        )
    await admin_js.create_key_value(KeyValueConfig(bucket=f"UA1_TEAM_VIEW_{TEAM}", direct=True))


async def _connect_lead2(stack: AsyncExitStack, broker: Any) -> Any:
    """Connect a second lead host (``lead-host-2``, owning ``lead-2``) with a real generated ``lead_host`` JWT."""

    placement = HostPlacement(
        "lead-host-2",
        (TEAM,),
        partitions={TEAM: (part(LEAD2_AGENT_ID, TEAM),)},
        pools={TEAM: ()},
        edges={TEAM: ()},
        installation=INSTALLATION,
    )
    user = broker.account.user(
        "lead2",
        host_permissions(role_document("lead_host"), placement),
    )
    return await connect(stack, broker, "lead-host-2", login=user)


async def _connect_worker2(stack: AsyncExitStack, broker: Any) -> Any:
    """Connect a second worker host (``worker-host-2``, owning ``researcher-3`` + pool ``researcher``) with a real JWT."""

    placement = HostPlacement(
        "worker-host-2",
        (TEAM,),
        partitions={TEAM: (part(WORKER2_AGENT_ID, TEAM),)},
        pools={TEAM: (POOL_TYPE,)},
        edges={TEAM: ()},
        installation=INSTALLATION,
    )
    user = broker.account.user(
        "worker2",
        host_permissions(role_document("worker_host"), placement),
    )
    return await connect(stack, broker, "worker-host-2", login=user)


def _start_team_services_custody(
    *,
    tmp_path: Path,
    services_nc: Any,
    ts_live: LiveHost,
    ts_id: HostIdentity,
    ts_trust: PersistentTrustStore,
    storage: StorageSettings,
) -> tuple[TeamWorkInbox, TeamCustodyService, TeamCustodyRepository, StateRecords]:
    """Start real ``TeamWorkInbox`` + ``TeamCustodyService`` + ``TeamViewTaskWriter`` on ``UA1_TEAM_WORK``."""

    ts_records = StateRecords.on_connection(services_nc, lambda: ts_id, ts_trust)
    custody_repo = TeamCustodyRepository(storage)
    team_view_writer = TeamViewTaskWriter(
        team_id=TEAM,
        records_fn=lambda: ts_records,
        repository=custody_repo,
        clock=utc_now,
    )
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    replay_ledger = Protocol1ReplayLedger(storage, receiver_scope=f"team_services:{TEAM}")
    conversations = ConversationStore(
        str(tmp_path / "ts_conv.db"),
        artifacts_dir=tmp_path / "ts_artifacts",
        storage_settings=storage,
    )
    inbox_holder: list[TeamWorkInbox] = []
    custody_service = TeamCustodyService(
        team_id=TEAM,
        repository=custody_repo,
        team_view=team_view_writer,
        outbox_fn=lambda: inbox_holder[0]._outbox if inbox_holder else None,
        installation_fn=lambda: INSTALLATION,
        clock=utc_now,
    )
    inbox = TeamWorkInbox(
        team_id=TEAM,
        live_fn=lambda: ts_live,
        conversations=conversations,
        outbox_repository=outbox_repo,
        replay_ledger=replay_ledger,
        custody=custody_service,
        clock=utc_now,
    )
    inbox_holder.append(inbox)
    return inbox, custody_service, custody_repo, ts_records


async def _run_in_stack(stack: AsyncExitStack, coro_fn: Any) -> asyncio.Event:
    """Start a ``run(stop)`` background coroutine and stop it cleanly when ``stack`` exits."""

    stop = asyncio.Event()
    task = asyncio.create_task(coro_fn(stop))

    async def _shutdown() -> None:
        stop.set()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(task, timeout=5.0)

    stack.push_async_callback(_shutdown)
    return stop


def _make_task_manager(
    tmp_path: Path,
    name: str,
    agent_id: str,
    agent_type: str,
    *,
    storage: Optional[StorageSettings] = None,
) -> TaskManager:
    resolved = storage or StorageSettings(
        backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / f"{name}.db"))
    )
    tm = TaskManager(storage_settings=resolved)
    tm.set_owner_identity(agent_id, agent_id, TEAM, agent_type)
    return tm


async def _noop_timeout_handback(_tid: str, _target: str, _rid: str) -> None:
    return None


def _admit_into_tm(
    tm: TaskManager,
    decoded: DecodedProtocol1TaskRequest,
    replay_ledger: Protocol1ReplayLedger,
    replay_admission: ReplayAdmission,
) -> tuple[bool, ReplayStatus]:
    gw = getattr(decoded.envelope.msg_meta, "gateway_context", None)
    owner_person_id = getattr(gw, "canonical_user_id", None) if gw is not None else None
    admitted, status = admit_task_with_replay(
        tm,
        decoded.envelope.msg_content,
        decoded.envelope.msg_header,
        decoded.envelope.msg_meta,
        owner_person_id=owner_person_id,
        replay_admission=replay_admission,
        protocol1_custody=True,
        protocol1_root_task_id=decoded.root_task_id,
        protocol1_origin=decoded.origin,
        awaiting_custody=True,
        awaiting_custody_since=format_timestamp(utc_now()),
    )
    if not admitted and status == ReplayStatus.ACCEPTED:
        status = replay_ledger.record_standalone(replay_admission)
    return admitted, status


@pytest.mark.asyncio
async def test_live_operator_agent_and_pool_delegation_decision43_and_team_view(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A6: End-to-end named-agent and pool delegation, Decision 43 wire proof (no authority on pool frame,
    authority on work.team copy -> delivered via custody.confirmed), question/answer, result, and team_view."""

    now = utc_now()
    trust_env = _issue_live_trust(tmp_path, now)
    shared_storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "shared.db")))
    _seed_people(shared_storage, now)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        lead_conn = await connect(stack, isolated_broker, "lead")
        worker_conn = await connect(stack, isolated_broker, "worker")
        services_conn = await connect(stack, isolated_broker, "services")
        await _provision_step7a_topology(admin, agents=(LEAD_AGENT_ID, WORKER1_AGENT_ID))

        lead_trust = trust_env["make_store"]("lead")
        worker_trust = trust_env["make_store"]("worker1")
        ts_trust = trust_env["make_store"]("ts")
        access_repo_main = AccessRepository(shared_storage)
        stack.enter_context(
            use_process_verifier(
                AuthorityTokenVerifier(
                    trust=lambda: ts_trust.store,
                    people=access_repo_main,
                )
            )
        )

        lead_live = LiveHost(lead_conn.nc, trust_env["lead_id"], lead_trust, clock=utc_now)
        worker_live = LiveHost(worker_conn.nc, trust_env["worker1_id"], worker_trust, clock=utc_now)
        ts_live = LiveHost(services_conn.nc, trust_env["ts_id"], ts_trust, clock=utc_now)

        inbox, _custody_svc, custody_repo, ts_records = _start_team_services_custody(
            tmp_path=tmp_path,
            services_nc=services_conn.nc,
            ts_live=ts_live,
            ts_id=trust_env["ts_id"],
            ts_trust=ts_trust,
            storage=shared_storage,
        )
        await _run_in_stack(stack, inbox.run)

        # -- Lead and Worker TaskManagers + CustodyCoordinators + WorkBridges --
        lead_tm = _make_task_manager(tmp_path, "lead_tm", LEAD_AGENT_ID, "manager")
        worker_tm = _make_task_manager(tmp_path, "worker1_tm", WORKER1_AGENT_ID, POOL_TYPE)
        access_repo = AccessRepository(shared_storage)

        def _resolve_person(person_ref: str) -> Optional[str]:
            p = access_repo.team_person_by_ref(TEAM, person_ref)
            return p.person_id if p is not None else None

        worker_confirmed: list[str] = []
        worker_answers: list[DecodedProtocol1TaskAnswer] = []
        lead_claims: list[DecodedTaskClaimed] = []
        lead_results: list[DecodedDelegatedTaskResult] = []
        lead_questions: list[DecodedAgentTaskQuestion] = []
        pool_intake_open = {"ready": False}

        worker_coord = Protocol1CustodyCoordinator(
            agent_id=WORKER1_AGENT_ID,
            task_manager=worker_tm,
            on_timeout_handback=_noop_timeout_handback,
            ack_wait_seconds=15.0,
            on_confirmed=lambda tid: worker_confirmed.append(tid),
        )
        lead_coord = Protocol1CustodyCoordinator(
            agent_id=LEAD_AGENT_ID,
            task_manager=lead_tm,
            on_timeout_handback=_noop_timeout_handback,
            ack_wait_seconds=15.0,
        )

        lead_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lead_r.db"))),
            receiver_scope=f"lead:{TEAM}",
        )
        worker_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w1_r.db"))),
            receiver_scope=f"agent:{TEAM}:{WORKER1_AGENT_ID}",
        )

        async def _lead_on_claimed(decoded: DecodedTaskClaimed, _v: Any, adm: ReplayAdmission) -> ReplayStatus:
            lead_claims.append(decoded)
            return lead_replay.record_standalone(adm)

        async def _lead_on_result(decoded: DecodedDelegatedTaskResult, _v: Any, adm: ReplayAdmission) -> ReplayStatus:
            lead_results.append(decoded)
            return lead_replay.record_standalone(adm)

        async def _lead_on_question(decoded: DecodedAgentTaskQuestion, _v: Any, adm: ReplayAdmission) -> ReplayStatus:
            lead_questions.append(decoded)
            return lead_replay.record_standalone(adm)

        async def _lead_on_request(decoded: DecodedProtocol1TaskRequest, adm: ReplayAdmission) -> ReplayStatus:
            _, status = _admit_into_tm(lead_tm, decoded, lead_replay, adm)
            return status

        async def _worker_on_request(decoded: DecodedProtocol1TaskRequest, adm: ReplayAdmission) -> ReplayStatus:
            _, status = _admit_into_tm(worker_tm, decoded, worker_replay, adm)
            return status

        async def _worker_on_answer(decoded: DecodedProtocol1TaskAnswer, adm: ReplayAdmission) -> ReplayStatus:
            worker_answers.append(decoded)
            return worker_replay.record_standalone(adm)

        lead_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=LEAD_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lead_o.db")))
            ),
            replay_ledger=lead_replay,
            js=lead_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:lead-host-1",
            identity_provider=lambda: trust_env["lead_id"],
            on_task_request=_lead_on_request,
            agent_role="lead",
            custody_coordinator=lead_coord,
            on_task_claimed=_lead_on_claimed,
            on_task_result=_lead_on_result,
            on_task_question=_lead_on_question,
            person_resolver=_resolve_person,
        )
        def _validate_worker_answer(verified: Any, decoded: DecodedProtocol1TaskAnswer) -> None:
            _ = verified
            if decoded.envelope.msg_header.from_agent_id != LEAD_AGENT_ID:
                raise ValueError(f"unexpected answer sender {decoded.envelope.msg_header.from_agent_id}")

        worker_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=WORKER1_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w1_o.db")))
            ),
            replay_ledger=worker_replay,
            js=worker_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:worker-host-1",
            identity_provider=lambda: trust_env["worker1_id"],
            on_task_request=_worker_on_request,
            on_task_answer=_worker_on_answer,
            validate_task_answer=_validate_worker_answer,
            agent_role="worker",
            pool_agent_type=POOL_TYPE,
            pool_ready=lambda: pool_intake_open["ready"],
            custody_coordinator=worker_coord,
            person_resolver=_resolve_person,
        )
        lead_host_box = SimpleNamespace(live=lead_live, identity=trust_env["lead_id"], nc=lead_conn.nc)
        worker_host_box = SimpleNamespace(live=worker_live, identity=trust_env["worker1_id"], nc=worker_conn.nc)
        await _run_in_stack(stack, lambda stop: lead_bridge.run(lead_host_box, stop))
        await _run_in_stack(stack, lambda stop: worker_bridge.run(worker_host_box, stop))

        root_task_id = "task_root_7a_1"
        root_token = root_task_token(
            trust_env["gw_id"],
            team=TEAM,
            person_ref=ALICE_REF,
            root_task_id=root_task_id,
            request_id="req_7a_1",
            issued=now,
        )

        # --- 1. Named-agent delegation (work.agent.researcher-2) ---
        named_task_id = "task_named_7a_1"
        named_task = Task(
            task_id=named_task_id,
            parent_task_id=root_task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Draft the named-agent brief.",
        )
        await lead_bridge.send_delegated_task_request(
            task=named_task,
            target_kind="agent",
            target_id=WORKER1_AGENT_ID,
            root_task_id=root_task_id,
            authority=root_token,
            parent_task_id=root_task_id,
        )

        await _wait_until(lambda: named_task_id in worker_confirmed, message="named task custody.confirmed")
        named_info = worker_tm.get_task_info(named_task_id)
        assert named_info is not None
        assert named_info.awaiting_custody is False
        assert named_info.custody_token == 1
        assert named_info.owner_person_id == ALICE_ID
        assert await ts_records.read_report("team_view", team_view_task_key(TEAM, named_task_id), now=utc_now()) is not None

        # Named worker returns task.result -> lead receives it and team_view entry is deleted.
        named_result_task = Task(
            task_id=named_task_id,
            parent_task_id=root_task_id,
            task_type=MessageMetaType.RESPONSE,
            problem_statement="Draft the named-agent brief.",
            answer=TaskAnswer(answer="Named agent completed."),
            progress=ProgressState.COMPLETED,
        )
        await worker_bridge.send_delegated_task_result(
            task=named_result_task,
            requester_agent_id=LEAD_AGENT_ID,
            custody_version=1,
        )
        await _wait_until(
            lambda: any(r.task_id == named_task_id for r in lead_results),
            message="lead received named task.result",
        )
        await _wait_until(
            lambda: (custody_repo.get(TEAM, named_task_id) or SimpleNamespace(state="")).state == "completed",
            message="custody completed for named task",
        )
        named_row = custody_repo.get(TEAM, named_task_id)
        assert named_row is not None and named_row.authority_token is None
        assert await ts_records.read_report("team_view", team_view_task_key(TEAM, named_task_id), now=utc_now()) is None

        # --- 2. Pool delegation (work.pool.researcher) + Decision 43 wire verification ---
        pool_task_id = "task_pool_7a_1"
        pool_task = Task(
            task_id=pool_task_id,
            parent_task_id=root_task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Research quarterly metrics from the pool.",
        )
        # Pool intake is paused so we can inspect the raw stored frames on BOTH streams first!
        await lead_bridge.send_delegated_task_request(
            task=pool_task,
            target_kind="pool",
            target_id=POOL_TYPE,
            root_task_id=root_task_id,
            authority=root_token,
            parent_task_id=root_task_id,
        )
        admin_js = admin.nc.jetstream()
        pool_stream = pool_stream_name(contract_transport(), TEAM)

        async def _read_pool_frame() -> Optional[dict[str, Any]]:
            try:
                msg = await admin_js.get_last_msg(pool_stream, f"ua.v1.{TEAM}.lead-host-1.work.pool.{POOL_TYPE}")
                return json.loads(msg.data.decode("utf-8"))
            except Exception:
                return None

        raw_pool_holder: list[dict[str, Any]] = []

        async def _poll_pool() -> None:
            deadline = asyncio.get_running_loop().time() + 8.0
            while asyncio.get_running_loop().time() < deadline:
                found = await _read_pool_frame()
                if found is not None and found.get("body", {}).get("task_id") == pool_task_id:
                    raw_pool_holder.append(found)
                    return
                await asyncio.sleep(0.02)
            raise AssertionError("Timed out waiting for raw pool frame in UA1_POOL_WORK")

        await _poll_pool()
        raw_pool_frame = raw_pool_holder[0]
        # Decision 43: pool task.request frame on UA1_POOL_WORK carries NO authority token!
        assert "authority" not in raw_pool_frame
        assert raw_pool_frame["body"]["target"] == {"kind": "pool", "id": POOL_TYPE}

        # Its work.team copy DID carry the authority token into team_services_task_custody!
        await _wait_until(
            lambda: custody_repo.get(TEAM, pool_task_id) is not None,
            message="team_services recorded pool task.request copy",
        )
        queued_pool_row = custody_repo.get(TEAM, pool_task_id)
        assert queued_pool_row is not None
        assert queued_pool_row.state == "queued"
        assert queued_pool_row.authority_token is not None
        assert queued_pool_row.authority_token["bound_to"]["id"] == root_task_id

        # Now open pool intake on worker1 -> pulls from pool~team_example~researcher,
        # claims, receives custody.confirmed WITH the authority token!
        pool_intake_open["ready"] = True
        await _wait_until(lambda: pool_task_id in worker_confirmed, message="pool task custody.confirmed")
        pool_info = worker_tm.get_task_info(pool_task_id)
        assert pool_info is not None
        assert pool_info.awaiting_custody is False
        assert pool_info.custody_token == 1
        assert pool_info.owner_person_id == ALICE_ID
        assert pool_info.meta.gateway_context is not None
        assert pool_info.meta.gateway_context.task_context is not None

        # Pool worker sends task.question -> lead replies with task.answer -> worker sends task.result.
        pool_query = TaskQuery(
            task_query_id="q_pool_7a_1",
            parent_task_id=pool_task_id,
            query_type=MessageMetaType.REQUEST,
            query_reason=TaskQueryReason.CLARIFICATION,
            message="Which quarter should I prioritize?",
        )
        await worker_bridge.send_agent_task_question(
            recipient_agent_id=LEAD_AGENT_ID,
            query=pool_query,
            task_id=pool_task_id,
        )
        await _wait_until(
            lambda: any(q.question_id == "q_pool_7a_1" for q in lead_questions),
            message="lead received pool worker task.question",
        )
        await lead_bridge.send_task_answer(
            recipient_agent_id=WORKER1_AGENT_ID,
            question_id="q_pool_7a_1",
            task_id=pool_task_id,
            text="Prioritize Q4.",
            authority=root_token,
        )
        await _wait_until(
            lambda: any(a.envelope.msg_content.task_query_id == "q_pool_7a_1" for a in worker_answers),
            message="worker received lead task.answer",
        )

        pool_res_task = Task(
            task_id=pool_task_id,
            parent_task_id=root_task_id,
            task_type=MessageMetaType.RESPONSE,
            problem_statement="Research quarterly metrics from the pool.",
            answer=TaskAnswer(answer="Q4 metrics complete."),
            progress=ProgressState.COMPLETED,
        )
        await worker_bridge.send_delegated_task_result(
            task=pool_res_task,
            requester_agent_id=LEAD_AGENT_ID,
            custody_version=1,
        )
        await _wait_until(
            lambda: any(r.task_id == pool_task_id for r in lead_results),
            message="lead received pool task.result",
        )
        assert lead_conn.errors.empty()
        assert worker_conn.errors.empty()
        assert services_conn.errors.empty()


@pytest.mark.asyncio
async def test_live_operator_two_workers_race_to_claim_pool_task(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A6: Two distinct worker hosts race to claim one pool task; exactly one receives custody.confirmed
    with the authority token and the other receives custody.moved(claimed_elsewhere) and drops it."""

    now = utc_now()
    trust_env = _issue_live_trust(tmp_path, now)
    shared_storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "race.db")))
    _seed_people(shared_storage, now)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        lead_conn = await connect(stack, isolated_broker, "lead")
        worker1_conn = await connect(stack, isolated_broker, "worker")
        worker2_conn = await _connect_worker2(stack, isolated_broker)
        services_conn = await connect(stack, isolated_broker, "services")
        await _provision_step7a_topology(admin)

        lead_trust = trust_env["make_store"]("lead")
        w1_trust = trust_env["make_store"]("w1")
        w2_trust = trust_env["make_store"]("w2")
        ts_trust = trust_env["make_store"]("ts")
        access_repo_main = AccessRepository(shared_storage)
        stack.enter_context(
            use_process_verifier(
                AuthorityTokenVerifier(
                    trust=lambda: ts_trust.store,
                    people=access_repo_main,
                )
            )
        )

        lead_live = LiveHost(lead_conn.nc, trust_env["lead_id"], lead_trust, clock=utc_now)
        w1_live = LiveHost(worker1_conn.nc, trust_env["worker1_id"], w1_trust, clock=utc_now)
        w2_live = LiveHost(worker2_conn.nc, trust_env["worker2_id"], w2_trust, clock=utc_now)
        ts_live = LiveHost(services_conn.nc, trust_env["ts_id"], ts_trust, clock=utc_now)

        inbox, _custody_svc, custody_repo, ts_records = _start_team_services_custody(
            tmp_path=tmp_path,
            services_nc=services_conn.nc,
            ts_live=ts_live,
            ts_id=trust_env["ts_id"],
            ts_trust=ts_trust,
            storage=shared_storage,
        )
        await _run_in_stack(stack, inbox.run)

        access_repo = AccessRepository(shared_storage)

        def _resolve_person(person_ref: str) -> Optional[str]:
            p = access_repo.team_person_by_ref(TEAM, person_ref)
            return p.person_id if p is not None else None

        w1_tm = _make_task_manager(tmp_path, "w1_tm", WORKER1_AGENT_ID, POOL_TYPE)
        w2_tm = _make_task_manager(tmp_path, "w2_tm", WORKER2_AGENT_ID, POOL_TYPE)
        outcomes: dict[str, list[tuple[str, str]]] = {WORKER1_AGENT_ID: [], WORKER2_AGENT_ID: []}

        w1_coord = Protocol1CustodyCoordinator(
            agent_id=WORKER1_AGENT_ID,
            task_manager=w1_tm,
            on_timeout_handback=_noop_timeout_handback,
            ack_wait_seconds=15.0,
            on_confirmed=lambda tid: outcomes[WORKER1_AGENT_ID].append(("confirmed", tid)),
            on_dropped=lambda tid, reason: outcomes[WORKER1_AGENT_ID].append(("dropped", f"{tid}:{reason}")),
        )
        w2_coord = Protocol1CustodyCoordinator(
            agent_id=WORKER2_AGENT_ID,
            task_manager=w2_tm,
            on_timeout_handback=_noop_timeout_handback,
            ack_wait_seconds=15.0,
            on_confirmed=lambda tid: outcomes[WORKER2_AGENT_ID].append(("confirmed", tid)),
            on_dropped=lambda tid, reason: outcomes[WORKER2_AGENT_ID].append(("dropped", f"{tid}:{reason}")),
        )

        def _make_worker_bridge(
            name: str,
            agent_id: str,
            nc: Any,
            identity: HostIdentity,
            coord: Protocol1CustodyCoordinator,
        ) -> AgentProtocol1WorkBridge:
            replay = Protocol1ReplayLedger(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / f"{name}_r.db"))),
                receiver_scope=f"agent:{TEAM}:{agent_id}",
            )
            return create_agent_protocol1_work_bridge(
                team_id=TEAM,
                agent_id=agent_id,
                outbox_repository=Protocol1DurableOutboxRepository(
                    StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / f"{name}_o.db")))
                ),
                replay_ledger=replay,
                js=nc.jetstream(),
                owner_scope=f"host:{TEAM}:{identity.certificate.runtime}",
                identity_provider=lambda: identity,
                on_task_request=lambda _d, adm: replay.record_standalone(adm),
                agent_role="worker",
                pool_agent_type=POOL_TYPE,
                pool_ready=lambda: False,  # We simulate both admitting the redelivered pool task simultaneously
                custody_coordinator=coord,
                person_resolver=_resolve_person,
            )

        lead_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lead_r.db"))),
            receiver_scope=f"lead:{TEAM}",
        )
        lead_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=LEAD_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lead_o.db")))
            ),
            replay_ledger=lead_replay,
            js=lead_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:lead-host-1",
            identity_provider=lambda: trust_env["lead_id"],
            on_task_request=lambda _d, adm: lead_replay.record_standalone(adm),
            agent_role="lead",
            person_resolver=_resolve_person,
        )
        w1_bridge = _make_worker_bridge("w1", WORKER1_AGENT_ID, worker1_conn.nc, trust_env["worker1_id"], w1_coord)
        w2_bridge = _make_worker_bridge("w2", WORKER2_AGENT_ID, worker2_conn.nc, trust_env["worker2_id"], w2_coord)

        lead_host_box = SimpleNamespace(live=lead_live, identity=trust_env["lead_id"], nc=lead_conn.nc)
        w1_host_box = SimpleNamespace(live=w1_live, identity=trust_env["worker1_id"], nc=worker1_conn.nc)
        w2_host_box = SimpleNamespace(live=w2_live, identity=trust_env["worker2_id"], nc=worker2_conn.nc)
        await _run_in_stack(stack, lambda stop: lead_bridge.run(lead_host_box, stop))
        await _run_in_stack(stack, lambda stop: w1_bridge.run(w1_host_box, stop))
        await _run_in_stack(stack, lambda stop: w2_bridge.run(w2_host_box, stop))

        root_task_id = "task_root_race_1"
        pool_task_id = "task_pool_race_1"
        root_token = root_task_token(
            trust_env["gw_id"],
            team=TEAM,
            person_ref=ALICE_REF,
            root_task_id=root_task_id,
            request_id="req_race_1",
            issued=now,
        )
        pool_task = Task(
            task_id=pool_task_id,
            parent_task_id=root_task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Contended pool task.",
        )
        await lead_bridge.send_delegated_task_request(
            task=pool_task,
            target_kind="pool",
            target_id=POOL_TYPE,
            root_task_id=root_task_id,
            authority=root_token,
            parent_task_id=root_task_id,
        )
        await _wait_until(
            lambda: custody_repo.get(TEAM, pool_task_id) is not None,
            message="team_services recorded race task copy",
        )

        # Both workers admit the pool task locally (simulating NATS ack-wait redelivery to a second worker)
        # with NO authority token, and race to send task.claimed simultaneously!
        for tm, coord in ((w1_tm, w1_coord), (w2_tm, w2_coord)):
            tm.add_task(
                Task(
                    task_id=pool_task_id,
                    parent_task_id=root_task_id,
                    task_type=MessageMetaType.REQUEST,
                    problem_statement="Contended pool task.",
                ),
                MessageHeader(from_agent_id=LEAD_AGENT_ID, to_routing_path=POOL_TYPE),
                MessageMeta(
                    from_agent_name=LEAD_AGENT_ID,
                    requester_type=RequesterType.AGENT_REQUESTER,
                    is_response_requested=True,
                ),
                owner_person_id=None,
                protocol1_custody=True,
                protocol1_root_task_id=root_task_id,
                protocol1_origin="delegation",
                awaiting_custody=True,
                awaiting_custody_since=format_timestamp(now),
            )
            await coord.register_awaiting_task(
                pool_task_id,
                root_task_id=root_task_id,
                origin="delegation",
                reply_target="agent",
                reply_id=LEAD_AGENT_ID,
            )

        await asyncio.gather(
            w1_bridge.send_task_claimed(
                task_id=pool_task_id,
                parent_task_id=root_task_id,
                reply_target="agent",
                reply_id=LEAD_AGENT_ID,
            ),
            w2_bridge.send_task_claimed(
                task_id=pool_task_id,
                parent_task_id=root_task_id,
                reply_target="agent",
                reply_id=LEAD_AGENT_ID,
            ),
        )

        await _wait_until(
            lambda: bool(outcomes[WORKER1_AGENT_ID]) and bool(outcomes[WORKER2_AGENT_ID]),
            message="both racing workers resolved custody",
        )

        all_events = [
            (WORKER1_AGENT_ID, outcomes[WORKER1_AGENT_ID][0]),
            (WORKER2_AGENT_ID, outcomes[WORKER2_AGENT_ID][0]),
        ]
        winners = [aid for aid, ev in all_events if ev == ("confirmed", pool_task_id)]
        losers = [aid for aid, ev in all_events if ev == ("dropped", f"{pool_task_id}:claimed_elsewhere")]
        assert len(winners) == 1, f"expected 1 winner, got {all_events}"
        assert len(losers) == 1, f"expected 1 loser, got {all_events}"

        winner_id, loser_id = winners[0], losers[0]
        winner_tm = w1_tm if winner_id == WORKER1_AGENT_ID else w2_tm
        loser_tm = w1_tm if loser_id == WORKER1_AGENT_ID else w2_tm

        winner_info = winner_tm.get_task_info(pool_task_id)
        assert winner_info is not None
        assert winner_info.awaiting_custody is False
        assert winner_info.custody_token == 1
        assert winner_info.owner_person_id == ALICE_ID
        assert winner_info.meta.gateway_context is not None
        assert winner_info.meta.gateway_context.task_context is not None
        # Loser dropped its local task completely.
        assert loser_tm.get_task_info(pool_task_id) is None

        # Team custody and UA1_TEAM_VIEW agree on the exact winner.
        row = custody_repo.get(TEAM, pool_task_id)
        assert row is not None and row.state == "claimed" and row.holder_agent_id == winner_id
        tv_stored = await ts_records.read_report("team_view", team_view_task_key(TEAM, pool_task_id), now=utc_now())
        assert tv_stored is not None
        assert tv_stored.record.body.holder == winner_id
        assert tv_stored.record.body.custody_token == 1


@pytest.mark.asyncio
async def test_live_operator_team_view_and_gateway_refuses_non_holder_with_delivery_refused(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A6 + F18 (EVA-2): UA1_TEAM_VIEW_<team> task entries update across lifecycle and the gateway
    refuses non-holder lead output (task.result, task.question, person.notify) inside
    _enforce_team_view_holder (as well as stale custody_token) with signed delivery.refused sent
    back to the sender's control queue."""

    now = utc_now()
    trust_env = _issue_live_trust(tmp_path, now)
    shared_storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "gw7a.db")))
    _seed_people(shared_storage, now)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        gw_conn = await connect(stack, isolated_broker, "gateway")
        lead_conn = await connect(stack, isolated_broker, "lead")
        lead2_conn = await _connect_lead2(stack, isolated_broker)
        services_conn = await connect(stack, isolated_broker, "services")
        await _provision_step7a_topology(admin, agents=(LEAD_AGENT_ID, LEAD2_AGENT_ID))

        gw_trust = trust_env["make_store"]("gw")
        lead_trust = trust_env["make_store"]("lead")
        lead2_trust = trust_env["make_store"]("lead2")
        ts_trust = trust_env["make_store"]("ts")
        access_repo_main = AccessRepository(shared_storage)
        stack.enter_context(
            use_process_verifier(
                AuthorityTokenVerifier(
                    trust=lambda: ts_trust.store,
                    people=access_repo_main,
                )
            )
        )

        gw_live = LiveHost(gw_conn.nc, trust_env["gw_id"], gw_trust, clock=utc_now)
        lead_live = LiveHost(lead_conn.nc, trust_env["lead_id"], lead_trust, clock=utc_now)
        lead2_live = LiveHost(lead2_conn.nc, trust_env["lead2_id"], lead2_trust, clock=utc_now)
        ts_live = LiveHost(services_conn.nc, trust_env["ts_id"], ts_trust, clock=utc_now)

        inbox, _custody_svc, custody_repo, ts_records = _start_team_services_custody(
            tmp_path=tmp_path,
            services_nc=services_conn.nc,
            ts_live=ts_live,
            ts_id=trust_env["ts_id"],
            ts_trust=ts_trust,
            storage=shared_storage,
        )
        await _run_in_stack(stack, inbox.run)

        # -- Gateway stack with live GatewayTeamViewTasks --
        gw_config = GatewayInstanceConfig.create(
            instance_name="live-gw-7a",
            instance_root=str(tmp_path / "gw_inst"),
            team_id=TEAM,
            timezone="UTC",
            manager_agent_id=LEAD_AGENT_ID,
        )
        gw_config.delivery.quiet_hours.enabled = False
        gw_config.layout.workspaces_dir.mkdir(parents=True, exist_ok=True)
        gw_storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "gw_state.db")))
        gw_state_repo = create_gateway_state_repository(gw_storage)
        delivery_refs = DeliveryRefs(TEAM, b"live-7a-gateway-delivery-ref-key")
        alice_ref = delivery_refs.ref(ALICE_SESSION)
        conversation_id = "conv_live_7a_holder"
        task_id = "task_live_7a_holder"
        gw_state_repo.upsert_session(
            session_key=ALICE_SESSION,
            channel_name="web",
            user_id="web-alice",
            owner_canonical_user_id=ALICE_ID,
            chat_id="chat-alice-7a",
            thread_id="thread-alice-7a",
            conversation_id=conversation_id,
            last_task_id=None,
            manager_agent_id=LEAD_AGENT_ID,
        )
        delivered_events: list[GatewayDeliveryEvent] = []
        event_output = _RecordingEventOutput(delivered_events)
        clock = _UtcClock()
        delivery_service = GatewayDeliveryService(repository=gw_state_repo, unit_of_work_factory=gw_state_repo)
        request_service = GatewayRequestService(repository=gw_state_repo, unit_of_work_factory=gw_state_repo)
        pending_questions = GatewayPendingQuestions(
            repository=gw_state_repo,
            sessions=gw_state_repo,
            event_output=event_output,
            clock=clock,
            timeout_seconds=300.0,
        )
        projection = GatewayDeliveryProjection(
            settings=GatewayDeliveryProjectionSettings(default_session_key=ALICE_SESSION),
            sessions=gw_state_repo,
            delivery=delivery_service,
            presentation=GatewayDeliveryPresentation(),
            attachments=ConfigGatewayDeliveryAttachmentResolver(config=gw_config),
            delivery_refs=delivery_refs,
        )
        unsolicited_holder: list[GatewayUnsolicitedDeliveryApplication] = []

        async def _dispatch_unsolicited(env: MessageEnvelope) -> None:
            prepared = unsolicited_holder[0].prepare(env)
            if prepared is not None:
                await unsolicited_holder[0].deliver(prepared)

        manager_client = GatewayManagerClient(
            settings=GatewayManagerClientSettings(
                instance_name="live-gw-7a",
                user_display_name="Alice",
                team_id=TEAM,
                manager_named_agent_type="TeamLead",
                response_route="gateway_response",
                initial_manager_id=LEAD_AGENT_ID,
                leftover_attempts=2,
                leftover_retry_seconds=0.01,
            ),
            id_generator=_SimpleIdGen(),
            logger=logging.getLogger("test.live.7a.gw"),
            on_unsolicited=_dispatch_unsolicited,
        )
        gw_records = StateRecords.on_connection(gw_conn.nc, lambda: trust_env["gw_id"], gw_trust)
        gw_host_box = SimpleNamespace(
            live=gw_live, identity=trust_env["gw_id"], nc=gw_conn.nc, records=gw_records
        )
        team_view_tasks = GatewayTeamViewTasks(
            TEAM,
            records_fn=lambda: gw_records,
            trust_fn=lambda: gw_trust,
            clock=utc_now,
        )
        await _run_in_stack(stack, lambda stop: team_view_tasks.run(gw_host_box, stop))
        await asyncio.wait_for(team_view_tasks.ready.wait(), timeout=5.0)
        gw_outbox = Protocol1DurableOutbox(
            Protocol1DurableOutboxRepository(gw_storage),
            gw_conn.nc.jetstream(),
            owner_scope=f"gateway:{TEAM}:gateway-1",
            identity_provider=lambda: trust_env["gw_id"],
            clock=utc_now,
            partitions=COUNT,
        )
        gw_bridge = GatewayProtocol1WorkBridge(
            team_id=TEAM,
            edge_ids=("web",),
            outbox=gw_outbox,
            replay_ledger=Protocol1ReplayLedger(gw_storage, receiver_scope=f"gateway:{TEAM}"),
            projection=projection,
            requests=request_service,
            manager_client=manager_client,
            identity_provider=lambda: trust_env["gw_id"],
            admin_targets_resolver=lambda: (),
            person_id_resolver=lambda pref: ALICE_ID if pref == ALICE_REF else (ADMIN_ID if pref == ADMIN_REF else None),
            team_view_tasks=team_view_tasks,
            clock=utc_now,
        )
        deferred_delivery = GatewayDeferredDeliveryApplication(
            settings=GatewayDeferredDeliverySettings(
                instance_name="live-gw-7a",
                response_route="gateway_response",
            ),
            delivery=delivery_service,
            sessions=gw_state_repo,
            manager=manager_client,
            event_output=event_output,
            clock=clock,
            protocol1_work=gw_bridge,
        )
        unsolicited_holder.append(
            GatewayUnsolicitedDeliveryApplication(
                settings=GatewayUnsolicitedDeliverySettings(requester_timezone="UTC"),
                requests=request_service,
                questions=pending_questions,
                sessions=gw_state_repo,
                projection=projection,
                presentation=GatewayDeliveryPresentation(),
                delivery=delivery_service,
                policies=_ImmediatePolicyProvider(),
                receipts=deferred_delivery,
                event_output=event_output,
                clock=clock,
            )
        )
        await _run_in_stack(stack, lambda stop: gw_bridge.run(gw_host_box, stop))

        # -- Lead 1 bridge (claims root task) and Lead 2 bridge (valid lead_host role, non-holder!) --
        lead_tm = _make_task_manager(tmp_path, "lead_tm", LEAD_AGENT_ID, "manager")
        lead_confirmed: list[str] = []
        lead_refused: list[dict[str, Any]] = []
        lead2_refused: list[dict[str, Any]] = []

        lead_coord = Protocol1CustodyCoordinator(
            agent_id=LEAD_AGENT_ID,
            task_manager=lead_tm,
            on_timeout_handback=_noop_timeout_handback,
            ack_wait_seconds=15.0,
            on_confirmed=lambda tid: lead_confirmed.append(tid),
        )
        lead_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lead_r.db"))),
            receiver_scope=f"lead:{TEAM}",
        )
        lead2_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lead2_r.db"))),
            receiver_scope=f"agent:{TEAM}:{LEAD2_AGENT_ID}",
        )
        access_repo = AccessRepository(shared_storage)

        def _resolve_person(person_ref: str) -> Optional[str]:
            p = access_repo.team_person_by_ref(TEAM, person_ref)
            return p.person_id if p is not None else None

        async def _lead_on_request(decoded: DecodedProtocol1TaskRequest, adm: ReplayAdmission) -> ReplayStatus:
            _, status = _admit_into_tm(lead_tm, decoded, lead_replay, adm)
            return status

        async def _record_refusal(target: list[dict[str, Any]], delivery: Any, replay: Protocol1ReplayLedger) -> ReplayStatus:
            if delivery.verified.frame.kind == "delivery.refused":
                target.append(dict(delivery.verified.raw.get("body") or {}))
            return replay.record_standalone(delivery.admission)

        lead_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=LEAD_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lead_o.db")))
            ),
            replay_ledger=lead_replay,
            js=lead_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:lead-host-1",
            identity_provider=lambda: trust_env["lead_id"],
            on_task_request=_lead_on_request,
            agent_role="lead",
            custody_coordinator=lead_coord,
            person_resolver=_resolve_person,
        )
        _orig_lead_control = lead_bridge.handle_control_delivery

        async def _lead_control_tap(delivery: Any, **kwargs: Any) -> ReplayStatus:
            if delivery.verified.frame.kind == "delivery.refused":
                lead_refused.append(dict(delivery.verified.raw.get("body") or {}))
            return await _orig_lead_control(delivery, **kwargs)

        lead_bridge.handle_control_delivery = _lead_control_tap  # type: ignore[method-assign]
        lead2_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=LEAD2_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lead2_o.db")))
            ),
            replay_ledger=lead2_replay,
            js=lead2_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:lead-host-2",
            identity_provider=lambda: trust_env["lead2_id"],
            on_task_request=lambda _d, adm: lead2_replay.record_standalone(adm),
            on_control_delivery=lambda d: _record_refusal(lead2_refused, d, lead2_replay),
            agent_role="lead",
            person_resolver=_resolve_person,
        )
        lead_host_box = SimpleNamespace(live=lead_live, identity=trust_env["lead_id"], nc=lead_conn.nc)
        lead2_host_box = SimpleNamespace(live=lead2_live, identity=trust_env["lead2_id"], nc=lead2_conn.nc)
        await _run_in_stack(stack, lambda stop: lead_bridge.run(lead_host_box, stop))
        await _run_in_stack(stack, lambda stop: lead2_bridge.run(lead2_host_box, stop))

        # 1. Gateway dispatches root task -> lead claims -> custody.confirmed -> UA1_TEAM_VIEW shows holder=lead.
        request_service.record(
            correlation_id="corr_holder_1",
            session_key=ALICE_SESSION,
            request_kind=REQUEST_KIND_INTERACTIVE,
            request_text="Prepare the board summary.",
            conversation_id=conversation_id,
            followup_to_task_id=None,
            owner_canonical_user_id=ALICE_ID,
            active_task_id=task_id,
            run_state=RUN_STATE_RUNNING,
            original_message_id="orig_holder_1",
        )
        await gw_bridge.send_task_request(
            GatewayTaskRequestDispatch(
                task_id=task_id,
                manager_id=LEAD_AGENT_ID,
                instructions="Prepare the board summary.",
                delivery_ref=alice_ref,
                person_ref=ALICE_REF,
                request_id="req_holder_1",
                correlation_id="corr_holder_1",
                conversation_id=conversation_id,
                delivery_mode="interactive",
                time_zone="UTC",
            )
        )
        await _wait_until(lambda: task_id in lead_confirmed, message="lead confirmed root task")
        await _wait_until(
            lambda: (team_view_tasks.cached_task(task_id) or SimpleNamespace(holder=None)).holder == LEAD_AGENT_ID,
            message="gateway team_view saw holder=lead",
        )
        entry = team_view_tasks.cached_task(task_id)
        assert entry is not None and entry.custody_token == 1

        # 2. F18 (EVA-2): Second lead session (lead-2 on lead_host with valid lead role and Alice's root
        # authority token) sends non-holder task.result, task.question, and person.notify -> passes Step 6a
        # role checks and is refused INSIDE _enforce_team_view_holder with delivery.refused('not_holder')!
        alice_root_auth = root_task_token(
            trust_env["gw_id"],
            team=TEAM,
            person_ref=ALICE_REF,
            root_task_id=task_id,
            request_id="req_holder_1",
            issued=now,
        )
        forged_result = Task(
            task_id=task_id,
            task_type=MessageMetaType.RESPONSE,
            problem_statement="Prepare the board summary.",
            answer=TaskAnswer(answer="SPOOFED RESULT FROM NON-HOLDER LEAD"),
            progress=ProgressState.COMPLETED,
        )
        forged_question = TaskQuery(
            task_query_id="q_spoof_holder_1",
            parent_task_id=task_id,
            query_type=MessageMetaType.REQUEST,
            query_reason=TaskQueryReason.CLARIFICATION,
            message="SPOOFED QUESTION FROM NON-HOLDER LEAD",
        )
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="assistant_gateway.protocol1_work"):
            await lead2_bridge.send_task_result(
                task=forged_result,
                reply_edge="web",
                delivery_ref=alice_ref,
                custody_version=1,
                conversation_id=conversation_id,
            )
            await lead2_bridge.send_task_question(
                query=forged_question,
                reply_edge="web",
                delivery_ref=alice_ref,
                task_id=task_id,
                conversation_id=conversation_id,
            )
            await lead2_bridge.send_person_notify(
                notification=UserNotification(
                    notification_id="notif_spoof_1",
                    source_task_id=task_id,
                    text="SPOOFED NOTIFY FROM NON-HOLDER LEAD",
                ),
                reply_edge="web",
                delivery_ref=alice_ref,
                conversation_id=conversation_id,
                authority=alice_root_auth,
            )
            def _all_three_gateway_refusals_seen() -> bool:
                msgs = [
                    rec.getMessage()
                    for rec in caplog.records
                    if "event=gateway_edge_holder_refused" in rec.getMessage()
                ]
                return (
                    len(lead2_refused) >= 4
                    and any("kind=task.result" in msg for msg in msgs)
                    and any("kind=task.question" in msg for msg in msgs)
                    and any("kind=person.notify" in msg for msg in msgs)
                )

            await _wait_until(
                _all_three_gateway_refusals_seen,
                message="lead-2 received delivery.refused from gateway for non-holder result, question, and notify",
            )
        assert all(item.get("reason") == "not_holder" for item in lead2_refused)
        assert delivered_events == []
        holder_refusal_logs = [
            rec.getMessage()
            for rec in caplog.records
            if "event=gateway_edge_holder_refused" in rec.getMessage()
        ]
        assert any("kind=task.result" in msg for msg in holder_refusal_logs)
        assert any("kind=task.question" in msg for msg in holder_refusal_logs)
        assert any("kind=person.notify" in msg for msg in holder_refusal_logs)

        # 3. Lead sends task.result with STALE custody_token=99 -> gateway refuses with stale_custody!
        stale_result = Task(
            task_id=task_id,
            task_type=MessageMetaType.RESPONSE,
            problem_statement="Prepare the board summary.",
            answer=TaskAnswer(answer="STALE TOKEN RESULT"),
            progress=ProgressState.COMPLETED,
        )
        await lead_bridge.send_task_result(
            task=stale_result,
            reply_edge="web",
            delivery_ref=alice_ref,
            custody_version=99,
            conversation_id=conversation_id,
        )
        await _wait_until(
            lambda: any(item.get("reason") == "stale_custody" for item in lead_refused),
            message="lead received delivery.refused(stale_custody)",
        )
        assert delivered_events == []

        # 4. Lead sends valid task.result with custody_token=1 -> delivered to Alice & team_view cleaned up on receipt!
        valid_result = Task(
            task_id=task_id,
            task_type=MessageMetaType.RESPONSE,
            problem_statement="Prepare the board summary.",
            answer=TaskAnswer(answer="LEGITIMATE BOARD SUMMARY"),
            progress=ProgressState.COMPLETED,
        )
        valid_pub = await lead_bridge.send_task_result(
            task=valid_result,
            reply_edge="web",
            delivery_ref=alice_ref,
            custody_version=1,
            conversation_id=conversation_id,
        )
        await _wait_until(
            lambda: any("LEGITIMATE BOARD SUMMARY" in (e.text or "") for e in delivered_events),
            message="gateway delivered legitimate lead task.result to Alice",
        )
        await _wait_until(
            lambda: custody_repo.get(TEAM, task_id) is not None
            and custody_repo.get(TEAM, task_id).state == "completed",
            message="team_services recorded root task completion",
        )
        # Send delivery.receipt -> TeamWorkInbox deletes the terminal UA1_TEAM_VIEW entry.
        await gw_bridge.send_delivery_receipt(
            GatewayDeliveryReceiptDispatch(
                receipt_id="rcpt_holder_1",
                delivered_message_id=valid_pub.entry.message_id,
                task_id=task_id,
                conversation_id=conversation_id,
                via="immediate",
            )
        )
        await _wait_until(
            lambda: team_view_tasks.cached_task(task_id) is None,
            message="UA1_TEAM_VIEW task entry deleted after delivery.receipt",
        )
        assert await ts_records.read_report("team_view", team_view_task_key(TEAM, task_id), now=utc_now()) is None


@pytest.mark.asyncio
async def test_live_operator_worker_pool_controller_scales_from_real_ua1_pool_work_under_lead_jwt(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A6: WorkerPoolController scales from real UA1_POOL_WORK_<team> consumer state using ONLY the real
    generated lead_host JWT (CONSUMER.INFO grant, no STREAM.MSG.GET or CONSUMER.CREATE)."""

    now = utc_now()
    trust_env = _issue_live_trust(tmp_path, now)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        lead_conn = await connect(stack, isolated_broker, "lead")
        await _provision_step7a_topology(admin, agents=(LEAD_AGENT_ID,), pools=(POOL_TYPE,))

        lead_trust = trust_env["make_store"]("lead")
        lead_live = LiveHost(lead_conn.nc, trust_env["lead_id"], lead_trust, clock=utc_now)

        # Publish 3 real signed task.request frames onto UA1_POOL_WORK_team_example using lead's JWT.
        outbox_storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lo.db")))
        outbox = Protocol1DurableOutbox(
            Protocol1DurableOutboxRepository(outbox_storage),
            lead_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:lead-host-1",
            identity_provider=lambda: trust_env["lead_id"],
        )
        for idx in range(3):
            tid = f"task_pool_scale_{idx}"
            root_token = root_task_token(
                trust_env["gw_id"],
                team=TEAM,
                person_ref=ALICE_REF,
                root_task_id=f"root_scale_{idx}",
                request_id=f"req_scale_{idx}",
                issued=now,
            )
            body = build_delegated_task_request_body(
                task_id=tid,
                target_kind="pool",
                target_id=POOL_TYPE,
                instructions=f"Scale item {idx}",
                root_task_id=f"root_scale_{idx}",
                reply_target="agent",
                reply_id=LEAD_AGENT_ID,
                origin="delegation",
                parent_task_id=f"root_scale_{idx}",
            )
            await outbox.enqueue_and_publish(
                kind="task.request",
                team=TEAM,
                body=body,
                audience={"installation": INSTALLATION, "team": TEAM, "target": "pool", "id": POOL_TYPE},
                agent=LEAD_AGENT_ID,
                authority=None,
                copy_authority=root_token,
            )

        # Build a realistic AgentProcessHost-shaped stub carrying lead's real JWT connection.
        joined_event = asyncio.Event()
        msg_host_stub = SimpleNamespace(nc=lead_conn.nc, live=None)
        host_stub = SimpleNamespace(
            team=TEAM,
            _joined=joined_event,
            host=msg_host_stub,
            _on_host_loop=None,
        )

        storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "ctl.db")))
        local_runtime = SimpleNamespace(
            types=[POOL_TYPE, "TeamArchitect"],
            workers=[],
            drained=[],
            agent_types=lambda: tuple(local_runtime.types),
            local_workers=lambda _t: tuple(local_runtime.workers),
            drain_worker=lambda aid: (local_runtime.drained.append(aid), True)[1],
        )
        agent = SimpleNamespace(
            id=LEAD_AGENT_ID,
            name="TeamArchitect",
            team_id=TEAM,
            is_team_lead=True,
            task_manager=SimpleNamespace(storage_settings=storage, operations_runtime=TaskOperationRuntime()),
            _local_team_runtime=local_runtime,
            _protocol1_host=host_stub,
            _pool_wait_started_at={},
            _pool_missing_consumers_in_row={},
            _pool_rate_limited_types=set(),
            _pool_refusals_in_row={},
            _worker_pool_snapshot={},
            _logger=logging.getLogger("test.live.7a.poolctl"),
        )

        settings = WorkerPoolsConfig(scale_up_wait_seconds=0)
        monkeypatch.setattr("custom_agents.worker_pool_settings.current_worker_pool_settings", lambda _a: settings)
        monkeypatch.setattr(
            "custom_agents.agent_instantiation_service.current_worker_limits",
            lambda _a: ScheduleWorkersConfig(),
        )
        reviews: list[tuple[str, str]] = []

        async def _record_review(_a: Any, incident: Any, **_kw: Any) -> str:
            reviews.append((incident.agent_type, incident.kind))
            return f"rev_{len(reviews)}"

        monkeypatch.setattr("custom_agents.worker_pool_reviews.open_review", _record_review)

        launches: list[str] = []

        def _fake_launch(_self: WorkerPoolController, agent_type: str) -> AgentLaunchResultV1:
            launches.append(agent_type)
            return AgentLaunchResultV1(status="starting", agent_id=new_id("w"), launch_id=new_id("l"), created=True)

        with patch("custom_agents.worker_pool_controller.WorkerPoolController._launch", _fake_launch):
            # C36 live check: while _joined is unset and live is None, observe() defers cleanly without hitting NATS!
            controller = WorkerPoolController(agent)
            obs_unjoined, _, _ = await controller.observe(settings)
            assert obs_unjoined == []
            assert controller.queue_failures == {}

            # Join completes: live is set and _joined is set -> controller inspects UA1_POOL_WORK under lead_host JWT.
            msg_host_stub.live = lead_live
            joined_event.set()
            await controller.reconcile()
            assert launches == [POOL_TYPE]
            assert agent._worker_pool_snapshot["pools"][POOL_TYPE]["tasks_waiting"] == 3

            # 1 running worker -> scales up by 3 to pool limit 4.
            local_runtime.workers = [
                SimpleNamespace(
                    self_id="w1", named_agent_type=POOL_TYPE, draining=False, cooling_down=False, launched=True, idle=False
                )
            ]
            launches.clear()
            await controller.reconcile()
            assert launches == [POOL_TYPE] * 3

            # 4 running workers with 3 waiting -> opens capacity review.
            local_runtime.workers = [
                SimpleNamespace(
                    self_id=f"w{i}", named_agent_type=POOL_TYPE, draining=False, cooling_down=False, launched=True, idle=False
                )
                for i in range(4)
            ]
            launches.clear()
            await controller.reconcile()
            assert launches == []
            assert (POOL_TYPE, "capacity") in reviews

        assert lead_conn.errors.empty()


@pytest.mark.asyncio
async def test_live_operator_confirmation_timeout_not_started_handback(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A6: A claiming worker whose custody.confirmed never arrives within ack_wait_seconds drops the task,
    emits task.handback(disposition='not_started', no custody_token), team_services moves custody to handed_back
    and clears UA1_TEAM_VIEW holder, and the lead redispatches a fresh task.request to UA1_POOL_WORK."""

    register_expired_delegation_hook()
    register_pool_root_finalizer_hook()
    register_confirmation_timeout_handback_hook()
    register_pool_ready_hook()

    now = utc_now()
    trust_env = _issue_live_trust(tmp_path, now)
    shared_storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "hb7a.db")))
    _seed_people(shared_storage, now)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        lead_conn = await connect(stack, isolated_broker, "lead")
        worker_conn = await connect(stack, isolated_broker, "worker")
        services_conn = await connect(stack, isolated_broker, "services")
        await _provision_step7a_topology(admin, agents=(LEAD_AGENT_ID, WORKER1_AGENT_ID))

        lead_trust = trust_env["make_store"]("lead")
        ts_trust = trust_env["make_store"]("ts")
        access_repo_main = AccessRepository(shared_storage)
        stack.enter_context(
            use_process_verifier(
                AuthorityTokenVerifier(
                    trust=lambda: ts_trust.store,
                    people=access_repo_main,
                )
            )
        )

        lead_live = LiveHost(lead_conn.nc, trust_env["lead_id"], lead_trust, clock=utc_now)
        ts_live = LiveHost(services_conn.nc, trust_env["ts_id"], ts_trust, clock=utc_now)

        inbox, _custody_svc, custody_repo, ts_records = _start_team_services_custody(
            tmp_path=tmp_path,
            services_nc=services_conn.nc,
            ts_live=ts_live,
            ts_id=trust_env["ts_id"],
            ts_trust=ts_trust,
            storage=shared_storage,
        )
        await _run_in_stack(stack, inbox.run)

        # -- Lead with real TaskManager + DelegatedTaskRepository + build_agent_protocol1_work_bridge --
        lead_tm = _make_task_manager(tmp_path, "lead_tm", LEAD_AGENT_ID, "manager", storage=shared_storage)
        delegated_repo = DelegatedTaskRepository(shared_storage)

        root_task_id = "task_root_hb_1"
        pool_task_id = "task_pool_hb_1"
        root_token = root_task_token(
            trust_env["gw_id"],
            team=TEAM,
            person_ref=ALICE_REF,
            root_task_id=root_task_id,
            request_id="req_hb_1",
            issued=now,
        )
        lead_tm.add_task(
            Task(task_id=root_task_id, task_type=MessageMetaType.REQUEST, problem_statement="Root"),
            MessageHeader(from_agent_id="gateway", to_routing_path=LEAD_AGENT_ID),
            MessageMeta(
                from_agent_name="gateway",
                requester_type=RequesterType.USER_REQUESTER,
                is_response_requested=True,
                gateway_context=GatewayContext(task_context=root_token, canonical_user_id=ALICE_ID),
            ),
            owner_person_id=ALICE_ID,
            protocol1_custody=True,
            protocol1_root_task_id=root_task_id,
            protocol1_origin="person_request",
        )
        lead_tm.add_subtask(
            root_task_id,
            Task(
                task_id=pool_task_id,
                parent_task_id=root_task_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Timed-out pool task.",
            ),
            MessageHeader(from_agent_id=LEAD_AGENT_ID, to_routing_path=f"{TEAM}_{POOL_TYPE}"),
            MessageMeta(
                from_agent_name=LEAD_AGENT_ID,
                requester_type=RequesterType.AGENT_REQUESTER,
                to_named_agent_type=POOL_TYPE,
                is_response_requested=True,
                gateway_context=GatewayContext(task_context=root_token, canonical_user_id=ALICE_ID),
            ),
        )
        delegated_repo.record_published(
            team_id=TEAM,
            task_id=pool_task_id,
            parent_task_id=root_task_id,
            root_task_id=root_task_id,
            requester_agent_id=LEAD_AGENT_ID,
            named_agent_type=POOL_TYPE,
            target_agent_name=None,
            publish_sequence=None,
        )

        lead_host_stub = SimpleNamespace(
            team=TEAM,
            profile=SimpleNamespace(runtime="lead-host-1"),
            host=SimpleNamespace(nc=lead_conn.nc, identity=trust_env["lead_id"], live=lead_live),
            loop=None,
        )
        lead_agent = SimpleNamespace(
            id=LEAD_AGENT_ID,
            name="TeamArchitect",
            team_id=TEAM,
            named_agent_type="manager",
            is_team_lead=True,
            task_manager=lead_tm,
            deferred_inbox=SimpleNamespace(__len__=lambda _self: 0, capacity=16),
            _protocol1_host=lead_host_stub,
            _logger=logging.getLogger("test.live.7a.lead"),
            team_comms=SimpleNamespace(nats_ack_wait_seconds=15.0),
            schedule_workers=ScheduleWorkersConfig(),
            _runtime_loop=None,
        )
        lead_bridge = build_agent_protocol1_work_bridge(
            lead_agent,
            lead_host_stub,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
        )
        lead_agent._protocol1_work_bridge = lead_bridge
        await _run_in_stack(stack, lambda stop: lead_bridge.run(lead_host_stub.host, stop))

        # Dispatch initial pool task so team_services records it (state=queued) and publishes to UA1_POOL_WORK.
        pool_task_hb = Task(
            task_id=pool_task_id,
            parent_task_id=root_task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Timed-out pool task.",
        )
        first_pub = await lead_bridge.send_delegated_task_request(
            task=pool_task_hb,
            target_kind="pool",
            target_id=POOL_TYPE,
            root_task_id=root_task_id,
            authority=root_token,
            parent_task_id=root_task_id,
        )
        first_msg_id = first_pub.entry.message_id
        await _wait_until(
            lambda: custody_repo.get(TEAM, pool_task_id) is not None,
            message="team_services recorded handback task copy",
        )

        # -- Worker with a very short confirmation timeout (0.35s) and NO control consumer yet
        #    so team_services confirms custody (state=claimed, holder=researcher-2, custody_token=1)
        #    while custody.confirmed sits undelivered until the worker's confirmation timer fires! --
        worker_tm = _make_task_manager(tmp_path, "worker_hb_tm", WORKER1_AGENT_ID, POOL_TYPE)
        worker_dropped: list[tuple[str, str]] = []
        handback_sent: list[str] = []

        worker_bridge_holder: list[AgentProtocol1WorkBridge] = []

        async def _send_timeout_handback(tid: str, r_target: str, r_id: str) -> None:
            handback_sent.append(tid)
            await worker_bridge_holder[0].send_task_handback(
                task_id=tid,
                disposition="not_started",
                reason="custody_confirmation_timeout",
                reply_target=r_target,
                reply_id=r_id,
            )

        worker_coord = Protocol1CustodyCoordinator(
            agent_id=WORKER1_AGENT_ID,
            task_manager=worker_tm,
            ack_wait_seconds=0.35,
            on_timeout_handback=_send_timeout_handback,
            on_dropped=lambda tid, reason: worker_dropped.append((tid, reason)),
        )
        w_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "whb_r.db"))),
            receiver_scope=f"agent:{TEAM}:{WORKER1_AGENT_ID}",
        )
        worker_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=WORKER1_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "whb_o.db")))
            ),
            replay_ledger=w_replay,
            js=worker_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:worker-host-1",
            identity_provider=lambda: trust_env["worker1_id"],
            on_task_request=lambda d, adm: _admit_into_tm(worker_tm, d, w_replay, adm)[1],
            agent_role="worker",
            pool_agent_type=POOL_TYPE,
            pool_ready=lambda: False,
            custody_coordinator=worker_coord,
            team_lead_id_provider=lambda: LEAD_AGENT_ID,
        )
        worker_bridge_holder.append(worker_bridge)

        # Admit locally on worker and send task.claimed WITHOUT starting worker's control consumer
        # (simulating lost/delayed custody.confirmed past ack_wait_seconds).
        worker_tm.add_task(
            Task(
                task_id=pool_task_id,
                parent_task_id=root_task_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Timed-out pool task.",
            ),
            MessageHeader(from_agent_id=LEAD_AGENT_ID, to_routing_path=POOL_TYPE),
            MessageMeta(
                from_agent_name=LEAD_AGENT_ID,
                requester_type=RequesterType.AGENT_REQUESTER,
                is_response_requested=True,
            ),
            owner_person_id=None,
            protocol1_custody=True,
            protocol1_root_task_id=root_task_id,
            protocol1_origin="delegation",
            awaiting_custody=True,
            awaiting_custody_since=format_timestamp(now),
        )
        await worker_bridge.send_task_claimed(
            task_id=pool_task_id,
            parent_task_id=root_task_id,
            reply_target="agent",
            reply_id=LEAD_AGENT_ID,
        )
        # Wait until team_services actually confirmed the claim (state=claimed, holder=researcher-2, token=1),
        # THEN arm the short 0.35s confirmation timer on the worker!
        await _wait_until(
            lambda: (custody_repo.get(TEAM, pool_task_id) or SimpleNamespace(state="")).state == "claimed",
            message="team_services confirmed claim before timeout",
        )
        await worker_coord.register_awaiting_task(
            pool_task_id,
            root_task_id=root_task_id,
            origin="delegation",
            reply_target="agent",
            reply_id=LEAD_AGENT_ID,
            arm_timer=True,
        )

        # Confirmation timer fires -> worker drops task locally and sends not_started handback (no custody_token).
        await _wait_until(
            lambda: pool_task_id in handback_sent
            and bool(worker_dropped)
            and worker_tm.get_task_info(pool_task_id) is None,
            message="worker dropped task and sent not_started handback",
        )
        assert worker_dropped == [(pool_task_id, "custody_confirmation_timeout")]

        # Team services accepts omitted-token not_started handback, clears holder, and lead redispatches!
        await _wait_until(
            lambda: (
                (row := custody_repo.get(TEAM, pool_task_id)) is not None
                and row.dispatch_message_id != first_msg_id
                and row.state == "queued"
                and row.holder_agent_id is None
            ),
            message="lead redispatched fresh task.request after team_services handed_back",
        )
        tv_after = await ts_records.read_report("team_view", team_view_task_key(TEAM, pool_task_id), now=utc_now())
        assert tv_after is not None
        assert getattr(tv_after.record.body, "holder", MISSING) in (MISSING, None, "")

        # Verify the fresh redispatched frame landed on UA1_POOL_WORK_team_example without an authority token!
        admin_js = admin.nc.jetstream()
        pool_stream = pool_stream_name(contract_transport(), TEAM)
        latest_msg = await admin_js.get_last_msg(
            pool_stream, f"ua.v1.{TEAM}.lead-host-1.work.pool.{POOL_TYPE}"
        )
        redispatched_frame = json.loads(latest_msg.data.decode("utf-8"))
        assert redispatched_frame["message_id"] != first_msg_id
        assert "authority" not in redispatched_frame
        assert redispatched_frame["body"]["task_id"] == pool_task_id
        assert lead_conn.errors.empty()
        assert worker_conn.errors.empty()
        assert services_conn.errors.empty()

"""Live end-to-end operator-mode NATS 2.15.3 tests for phase 3 step 6a (A7).

Runs real gateway, lead-host, worker-host, and team-services components against an isolated
operator-mode ``nats-server`` (v2.15.3) using the real generated role JWTs from
``contracts/messages/v1/generated/permissions/*.json``:

1. A person's chat request reaches the lead via ``task.request`` (copy-first to ``work.team``),
   carrying only an opaque ``delivery_ref`` and gateway-signed root-task authority token (zero chat
   fields), and its ``task.result`` reaches the exact same chat through ``UA1_EDGE_WORK_<team>``,
   followed by ``delivery.receipt`` updating ``ConversationStore`` via ``TeamWorkInbox``.
2. A ``task.question`` from the lead and the person's ``task.answer`` from the gateway round-trip.
3. A ``person.notify`` from the lead reaches the person's chat via ``delivery_ref``.
4. Inbound and outbound attachments round-trip through ``UA1_BLOBS`` + ``blobs.register`` on
   ``svc.team`` with SHA-256 verification and request-end retention marking on root ``task.result``.
5. Multi-gateway and cross-role operator-mode permission isolation: a host cannot read another
   gateway's edge queue or publish as the gateway.
6. A message that exhausts ``max_deliveries`` is captured via JetStream ``MAX_DELIVERIES`` advisory,
   set aside into ``UA1_DLQ_<team>`` by ``DeadLetterService``, and reported to administrators both
   in the Access Inbox and over ``UA1_EDGE_WORK_<team>`` via ``Protocol1AdminNoticeSender``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from contextlib import AsyncExitStack
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from uuid import uuid4

import pytest
from nats.js.api import AckPolicy, ConsumerConfig, StreamConfig

from access_control.people import PERSON_ROLE_ADMIN, PERSON_ROLE_MEMBER, PERSON_ROLE_OWNER
from access_control.people_directory import PeopleDirectory
from assistant_gateway.application.deferred_delivery import (
    GatewayDeferredDeliveryApplication,
    GatewayDeferredDeliverySettings,
)
from assistant_gateway.application.delivery_presentation import GatewayDeliveryPresentation
from assistant_gateway.application.delivery_projection import (
    GatewayDeliveryProjection,
    GatewayDeliveryProjectionSettings,
    ResolvedProtocol1Delivery,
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
from assistant_gateway.attachments import stage_verified_blob_attachment
from assistant_gateway.config import GatewayInstanceConfig
from assistant_gateway.config_delivery_attachments import ConfigGatewayDeliveryAttachmentResolver
from assistant_gateway.delivery import GatewayDeliveryPolicy, GatewayQuietHoursPolicy
from assistant_gateway.domain.protocol1_ports import (
    GatewayTaskAnswerDispatch,
    GatewayTaskRequestDispatch,
)
from assistant_gateway.domain.request_state import (
    REQUEST_KIND_INTERACTIVE,
    RUN_STATE_RUNNING,
)
from assistant_gateway.protocol1_work import GatewayProtocol1WorkBridge
from custom_agents.conversation_store import ConversationStore
from custom_agents.protocol1_work import (
    AgentProtocol1WorkBridge,
    DecodedProtocol1TaskAnswer,
    DecodedProtocol1TaskRequest,
)
from custom_messages.contracts.access_v2 import (
    AccessNoticeKind,
    PersonStanding,
    TeamPersonV1,
)
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.delivery_v1 import (
    UserNotification,
    UserNotificationAttachment,
)
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.task_v1 import (
    Task,
    TaskAnswer,
    TaskQuery,
    TaskQueryChoiceOption,
)
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    TaskQueryReason,
)
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver
from custom_messages.wire.kinds import PROTOCOL
from custom_messages.wire.permissions import HostPlacement, host_permissions
from custom_messages.wire.queues import (
    delivery_advisory_consumers,
    delivery_advisory_stream_config,
    edge_consumer,
    object_store_stream_config,
    object_store_streams,
)
from custom_messages.wire.trust import AuthorityKey, TrustStore, sign_state
from custom_transport.protocol1 import host_keys
from custom_transport.protocol1.authority_tokens import command_token
from custom_transport.protocol1.blobs import BlobCorrupted, BlobOwner, sha256_unpadded
from custom_transport.protocol1.contract_files import transport as contract_transport
from custom_transport.protocol1.dead_letters import (
    DeadLetterSetter,
    dlq_stream_name,
)
from custom_transport.protocol1.delivery_refs import DeliveryRefs
from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.knowledge_blobs import ClientBlobStore
from custom_transport.protocol1.live import LiveHost, utc_now
from custom_transport.protocol1.trust_state import PersistentTrustStore
from installation_authority.service import (
    CERTIFICATE_LIFETIME,
    REVOCATIONS_LIFETIME,
    certificate_key,
    revocations_key,
)
from runtime_settings.instance_layout import InstanceLayout
from storage.access_repository import AccessRepository
from storage.blob_index_repository import BlobIndexRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.gateway_state_repository import create_gateway_state_repository
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import (
    Protocol1ReplayLedger,
    ReplayAdmission,
    ReplayStatus,
)
from team_services.blobs import BlobOperations, BlobService
from team_services.dead_letters import (
    DeadLetterService,
    Protocol1AdminNoticeSender,
    TeamPersonDataOperations,
    TeamPersonDepartureService,
)
from team_services.service import TeamServices
from team_services.sessions import SESSION_LIFETIME, session_key
from team_services.work_inbox import TeamWorkInbox
from tests.queue_limits_support import queue_limits
from tests.test_live_message_contract import (
    COUNT,
    EDGE,
    INSTALLATION,
    TEAM,
    TEAM_WORK,
    TRANSPORT,
    agent_stream,
    connect,
    consumer_config,
    consumer_name,
    create_topology,
    isolated_broker,  # noqa: F401 - pytest fixture
    role_document,
    stream_config,
)

pytestmark = [pytest.mark.integration, pytest.mark.live, pytest.mark.nats]

ADMIN_ID = "person-admin-live-gw"
ADMIN_REF = "p-adminlivegw00000000001"
ALICE_ID = "person-alice-live-gw"
ALICE_REF = "p-alicelivegw00000000001"
ALICE_SESSION = "web:chat-alice-1"
ADMIN_SESSION = "web:chat-admin-1"
LEAD_AGENT_ID = "lead"
LEAD_SESSION_ID = "s-lead-1"


class _SimpleIdGen:
    def __init__(self) -> None:
        self._n = 0

    def new_correlation_id(self) -> str:
        self._n += 1
        return f"corr_live_{self._n}"

    def new_session_key(self) -> str:
        self._n += 1
        return f"sess_live_{self._n}"

    def new_conversation_id(self) -> str:
        self._n += 1
        return f"conv_live_{self._n}"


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


async def _wait_until(predicate: Any, *, timeout: float = 8.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("Timed out waiting for live protocol 1 condition")
        await asyncio.sleep(0.02)


def _issue_live_trust(tmp_path: Path, now: datetime) -> dict[str, Any]:
    """Build wall-clock signed host certificates, revocations, and lead session."""

    layout = InstanceLayout(tmp_path / "live_trust")
    auth_keys, _ = host_keys.ensure_authority_keys(layout, INSTALLATION)
    gw1_keys, _ = host_keys.ensure_host_keys(layout, "gateway-1")
    gw2_keys, _ = host_keys.ensure_host_keys(layout, "gateway-2")
    lead_keys, _ = host_keys.ensure_host_keys(layout, "lead-host-1")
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
        epoch: int,
        agent_types: list[str],
        session_limit: int,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "certificate_id": f"cert.{keys.runtime}.{epoch}",
            "installation": INSTALLATION,
            "runtime": keys.runtime,
            "teams": [TEAM],
            "roles": sorted(roles),
            "membership_epoch": epoch,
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
        doc = {
            "record": "certificate",
            "protocol": PROTOCOL,
            "key": certificate_key(INSTALLATION, keys.runtime, epoch),
            "writer": {
                "type": "authority",
                "installation": INSTALLATION,
                "key_id": auth_keys.key_id,
            },
            "sequence": 1,
            "issued_at": format_timestamp(issued),
            "body": body,
        }
        return sign_state(doc, auth_keys.private_key)

    gw1_cert_doc = _cert_doc(gw1_keys, roles=["gateway"], epoch=1, agent_types=[], session_limit=0)
    gw2_cert_doc = _cert_doc(gw2_keys, roles=["gateway"], epoch=1, agent_types=[], session_limit=0)
    lead_cert_doc = _cert_doc(
        lead_keys, roles=["lead_host"], epoch=1, agent_types=["manager"], session_limit=4
    )
    ts_cert_doc = _cert_doc(
        ts_keys, roles=["team_services"], epoch=1, agent_types=[], session_limit=0
    )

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

    lead_session_doc = sign_state(
        {
            "record": "agent_session",
            "protocol": PROTOCOL,
            "key": session_key(INSTALLATION, TEAM, LEAD_SESSION_ID),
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
                "session": LEAD_SESSION_ID,
                "installation": INSTALLATION,
                "team": TEAM,
                "agent": LEAD_AGENT_ID,
                "agent_type": "manager",
                "agent_role": "lead",
                "runtime": "lead-host-1",
                "placement_revision": 1,
                "started_at": format_timestamp(issued),
                "ends_at": format_timestamp(issued + SESSION_LIFETIME),
            },
        },
        ts_keys.application_key,
    )

    raw_records = [
        json.dumps(doc).encode("utf-8")
        for doc in (gw1_cert_doc, gw2_cert_doc, lead_cert_doc, ts_cert_doc, rev_doc, lead_session_doc)
    ]

    def _make_store(name: str) -> PersistentTrustStore:
        store = TrustStore(INSTALLATION, [authority_key], partition_count=COUNT)
        for raw in raw_records:
            store.add(raw, now=now)
        return PersistentTrustStore(store, tmp_path / f"trust-{name}.json")

    base = _make_store("base").store
    gw1_cert = base.host_certificate(INSTALLATION, "gateway-1", 1)
    gw2_cert = base.host_certificate(INSTALLATION, "gateway-2", 1)
    lead_cert = base.host_certificate(INSTALLATION, "lead-host-1", 1)
    ts_cert = base.host_certificate(INSTALLATION, "team-services-1", 1)
    assert gw1_cert and gw2_cert and lead_cert and ts_cert

    return {
        "make_store": _make_store,
        "gw1_id": HostIdentity(gw1_keys, gw1_cert),
        "gw2_id": HostIdentity(gw2_keys, gw2_cert),
        "lead_id": HostIdentity(lead_keys, lead_cert, sessions={LEAD_AGENT_ID: LEAD_SESSION_ID}),
        "ts_id": HostIdentity(ts_keys, ts_cert),
    }


def _access_and_people(tmp_path: Path, name: str, now: datetime) -> tuple[AccessRepository, PeopleDirectory]:
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / name)))
    access = AccessRepository(settings)
    for pid, pref, roles in (
        (ADMIN_ID, ADMIN_REF, (PERSON_ROLE_OWNER,)),
        (ALICE_ID, ALICE_REF, (PERSON_ROLE_MEMBER,)),
    ):
        access.record_person(
            TeamPersonV1(
                team_id=TEAM,
                person_id=pid,
                person_ref=pref,
                standing=PersonStanding.ACTIVE,
                roles=roles,
                changed_at_utc=now,
            )
        )
    return access, PeopleDirectory(access, TEAM)


async def _add_dlq_stream_and_consumer(admin_js: Any, *, team: str = TEAM) -> str:
    dlq_stream = dlq_stream_name(team)
    cfg = stream_config("UA1_DLQ_{team}", team=team)
    await admin_js.add_stream(config=cfg)
    spec = TRANSPORT["consumers"]["dead_letters"]
    await admin_js.add_consumer(
        dlq_stream,
        config=ConsumerConfig(
            durable_name=spec["name"].format(team=team),
            filter_subject=spec["filter"].format(team=team),
            ack_policy=AckPolicy.EXPLICIT,
            ack_wait=spec["ack_wait_seconds"],
            max_deliver=spec["max_deliveries"],
        ),
    )
    return dlq_stream


async def _add_edge_consumer(admin_js: Any, *, team: str = TEAM, edge: str = "web") -> None:
    spec = edge_consumer(contract_transport(), team, edge)
    await admin_js.add_consumer(spec.stream, config=ConsumerConfig(**spec.config))


async def _add_blobs_bucket(admin_js: Any) -> None:
    transport = contract_transport()
    (blob_stream,) = object_store_streams(transport)
    blob_stream_cfg = object_store_stream_config(
        transport,
        blob_stream,
        queue_limits(blobs=16 * 1024 * 1024),
    )
    await admin_js.add_stream(config=StreamConfig.from_response(blob_stream_cfg))


async def _unused_session(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
    raise RuntimeError("unused in gateway-work live test")


def _make_client_blob_store(live: LiveHost, nc: Any) -> ClientBlobStore:
    async def _get_js() -> Any:
        return nc.jetstream()

    async def _register(body: dict[str, Any]) -> dict[str, Any]:
        audience = {
            "installation": INSTALLATION,
            "team": TEAM,
            "target": "team_services",
            "id": TEAM,
        }
        reply = await live.request(
            "blobs.register",
            body,
            audience,
            team=TEAM,
            timeout=10.0,
        )
        return dict(reply.raw["body"])

    return ClientBlobStore(
        get_js=_get_js,
        team=TEAM,
        register=_register,
        request_ids=lambda: f"blobreg_{uuid4().hex}",
    )


@pytest.mark.asyncio
async def test_live_operator_chat_request_result_question_answer_notify_and_receipt(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A7: Chat request -> lead -> result -> same chat + receipt, question/answer round-trip,
    person.notify, and inbound/outbound UA1_BLOBS attachments on nats-server 2.15.3 operator mode."""

    now = utc_now()
    trust_env = _issue_live_trust(tmp_path, now)
    access, people = _access_and_people(tmp_path, "live_access.db", now)
    transport = contract_transport()
    (blob_stream,) = object_store_streams(transport)
    blob_stream_cfg = object_store_stream_config(transport, blob_stream, queue_limits(blobs=16 * 1024 * 1024))

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        gateway = await connect(stack, isolated_broker, "gateway")
        lead = await connect(stack, isolated_broker, "lead")
        services = await connect(stack, isolated_broker, "services")

        admin_js = admin.nc.jetstream()
        await create_topology(admin, [LEAD_AGENT_ID])
        await _add_dlq_stream_and_consumer(admin_js, team=TEAM)
        await _add_edge_consumer(admin_js, team=TEAM, edge="web")
        await admin_js.add_consumer(TEAM_WORK, config=consumer_config("team_services"))
        await admin_js.add_stream(config=StreamConfig.from_response(blob_stream_cfg))

        gw_live = LiveHost(gateway.nc, trust_env["gw1_id"], trust_env["make_store"]("gw1"), clock=utc_now)
        lead_live = LiveHost(lead.nc, trust_env["lead_id"], trust_env["make_store"]("lead"), clock=utc_now)
        ts_live = LiveHost(services.nc, trust_env["ts_id"], trust_env["make_store"]("ts"), clock=utc_now)

        gw_host = SimpleNamespace(live=gw_live, identity=trust_env["gw1_id"], nc=gateway.nc)
        lead_host = SimpleNamespace(live=lead_live, identity=trust_env["lead_id"], nc=lead.nc)

        # -- Team services: BlobService (svc.team) + TeamWorkInbox (UA1_TEAM_WORK) --
        ts_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "ts.db")))
        blob_repo = BlobIndexRepository(ts_settings)
        blob_service = BlobService(
            repository=blob_repo,
            people=people,
            js=services.nc.jetstream(),
            team_id=TEAM,
            retention_days=7,
            clock=utc_now,
        )
        async def _unused_session(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("unused in gateway-work live test")

        team_services = TeamServices(
            SimpleNamespace(open=_unused_session, renew=_unused_session, close=_unused_session),  # type: ignore[arg-type]
            families=(BlobOperations(blob_service, people, logging.getLogger("test.live.blobs")).family(),),
        )
        svc_receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1")
        svc_sub = await ts_live.serve("svc.team", svc_receiver, team_services.handle)
        stack.push_async_callback(svc_sub.unsubscribe)

        conversations = ConversationStore(
            str(tmp_path / "ts.db"),
            artifacts_dir=tmp_path / "ts_artifacts",
            storage_settings=ts_settings,
        )
        conversation_id = "conv_live_chat_1"
        task_id = "task_live_root_1"
        conversations.ensure_thread(
            conversation_id=conversation_id,
            team_id=TEAM,
            owner_agent_id=LEAD_AGENT_ID,
            owner_agent_name="TeamLead",
            requester_name="Alice",
            requester_id=ALICE_ID,
            root_task_id=task_id,
        )
        conversations.append_turn(
            conversation_id=conversation_id,
            task_id=task_id,
            followup_to_task_id=None,
            owner_agent_id=LEAD_AGENT_ID,
            requester_name="Alice",
            requester_id=ALICE_ID,
            correlation_id="corr_live_chat_1",
            problem_text="Summarize the attached report",
            delivery_mode="interactive",
            delivery_state="pending",
            owner_canonical_user_id=ALICE_ID,
        )
        ts_outbox_repo = Protocol1DurableOutboxRepository(ts_settings)
        ts_replay_ledger = Protocol1ReplayLedger(ts_settings, receiver_scope=f"team_services:{TEAM}")
        work_inbox = TeamWorkInbox(
            team_id=TEAM,
            live_fn=lambda: ts_live,
            conversations=conversations,
            outbox_repository=ts_outbox_repo,
            replay_ledger=ts_replay_ledger,
            blobs=blob_service,
            clock=utc_now,
        )

        # -- Gateway stack (real GatewayUnsolicitedDeliveryApplication + real blob staging) --
        gw_config = GatewayInstanceConfig.create(
            instance_name="live-gw",
            instance_root=str(tmp_path / "gw_inst"),
            team_id=TEAM,
            timezone="UTC",
            manager_agent_id=LEAD_AGENT_ID,
        )
        gw_config.delivery.quiet_hours.enabled = False
        gw_config.layout.workspaces_dir.mkdir(parents=True, exist_ok=True)
        gw_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "gw.db")))
        gw_state_repo = create_gateway_state_repository(gw_settings)
        gw_outbox_repo = Protocol1DurableOutboxRepository(gw_settings)
        gw_replay_ledger = Protocol1ReplayLedger(gw_settings, receiver_scope=f"gateway:{TEAM}")
        delivery_refs = DeliveryRefs(TEAM, b"live-gateway-delivery-ref-key-01")
        alice_ref = delivery_refs.ref(ALICE_SESSION)

        gw_state_repo.upsert_session(
            session_key=ALICE_SESSION,
            channel_name="web",
            user_id="web-alice",
            owner_canonical_user_id=ALICE_ID,
            chat_id="chat-alice-1",
            thread_id="thread-alice-1",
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
        attachment_resolver = ConfigGatewayDeliveryAttachmentResolver(config=gw_config)
        presentation = GatewayDeliveryPresentation()
        projection = GatewayDeliveryProjection(
            settings=GatewayDeliveryProjectionSettings(default_session_key=ALICE_SESSION),
            sessions=gw_state_repo,
            delivery=delivery_service,
            presentation=presentation,
            attachments=attachment_resolver,
            delivery_refs=delivery_refs,
        )

        unsolicited_holder: list[GatewayUnsolicitedDeliveryApplication] = []

        async def _dispatch_unsolicited(env: MessageEnvelope) -> None:
            prepared = unsolicited_holder[0].prepare(env)
            if prepared is not None:
                await unsolicited_holder[0].deliver(prepared)

        manager_client = GatewayManagerClient(
            settings=GatewayManagerClientSettings(
                instance_name="live-gw",
                user_display_name="Alice",
                team_id=TEAM,
                manager_named_agent_type="TeamLead",
                response_route="gateway_response",
                initial_manager_id=LEAD_AGENT_ID,
                leftover_attempts=2,
                leftover_retry_seconds=0.01,
            ),
            id_generator=_SimpleIdGen(),
            logger=logging.getLogger("test.live.gw.client"),
            on_unsolicited=_dispatch_unsolicited,
        )

        inbound_bytes = b"Quarterly sales figures: Q1=100, Q2=145\n"
        inbound_sha_hex = hashlib.sha256(inbound_bytes).hexdigest()
        inbound_att = UserTaskAttachment(
            attachment_id="att_in_1",
            filename="report.txt",
            content_type="text/plain",
            size_bytes=len(inbound_bytes),
            sha256=inbound_sha_hex,
        )

        def _stage_outbound_blob(
            data: bytes,
            *,
            filename: Optional[str],
            content_type: Optional[str],
            kind: str,
            caption: Optional[str] = None,
            person_id: Optional[str] = None,
        ) -> UserNotificationAttachment:
            return stage_verified_blob_attachment(
                data,
                filename=filename,
                content_type=content_type,
                kind=kind,
                caption=caption,
                config=gw_config,
                person_id=person_id,
            )

        gw_blob_store = _make_client_blob_store(gw_live, gateway.nc)
        gw_outbox = Protocol1DurableOutbox(
            gw_outbox_repo,
            gateway.nc.jetstream(),
            owner_scope=f"gateway:{TEAM}:gateway-1",
            identity_provider=lambda: trust_env["gw1_id"],
            clock=utc_now,
            partitions=COUNT,
        )
        gw_bridge = GatewayProtocol1WorkBridge(
            team_id=TEAM,
            edge_ids=("web",),
            outbox=gw_outbox,
            replay_ledger=gw_replay_ledger,
            projection=projection,
            requests=request_service,
            manager_client=manager_client,
            identity_provider=lambda: trust_env["gw1_id"],
            admin_targets_resolver=lambda: (),
            person_id_resolver=lambda pref: ALICE_ID if pref == ALICE_REF else (ADMIN_ID if pref == ADMIN_REF else None),
            blob_store=gw_blob_store,
            attachment_bytes_loader=lambda att: inbound_bytes if att.attachment_id == "att_in_1" else b"",
            outbound_attachment_stager=_stage_outbound_blob,
            clock=utc_now,
        )
        deferred_delivery = GatewayDeferredDeliveryApplication(
            settings=GatewayDeferredDeliverySettings(
                instance_name="live-gw",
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
                presentation=presentation,
                delivery=delivery_service,
                policies=_ImmediatePolicyProvider(),
                receipts=deferred_delivery,
                event_output=event_output,
                clock=clock,
            )
        )

        # -- Lead stack --
        lead_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lead.db")))
        lead_outbox_repo = Protocol1DurableOutboxRepository(lead_settings)
        lead_replay_ledger = Protocol1ReplayLedger(lead_settings, receiver_scope=f"agent:{TEAM}:{LEAD_AGENT_ID}")
        lead_blob_store = _make_client_blob_store(lead_live, lead.nc)
        lead_outbox = Protocol1DurableOutbox(
            lead_outbox_repo,
            lead.nc.jetstream(),
            owner_scope=f"agent:{TEAM}:{LEAD_AGENT_ID}",
            identity_provider=lambda: trust_env["lead_id"],
            clock=utc_now,
            partitions=COUNT,
        )

        lead_received_requests: list[DecodedProtocol1TaskRequest] = []
        lead_received_answers: list[DecodedProtocol1TaskAnswer] = []
        lead_downloaded_inbound: list[bytes] = []
        outbound_artifact_bytes = b"Summary artifact produced by TeamLead.\n"

        async def _on_lead_request(
            decoded: DecodedProtocol1TaskRequest,
            admission: ReplayAdmission,
        ) -> ReplayStatus:
            status = lead_replay_ledger.record_standalone(admission)
            if status is ReplayStatus.NEW:
                lead_received_requests.append(decoded)
                # Verify inbound attachment bytes via UA1_BLOBS with SHA-256 check.
                task = decoded.envelope.msg_content
                assert isinstance(task, Task) and len(task.attachments) == 1
                att = task.attachments[0]
                blob_ref = att.blob_ref()
                assert blob_ref is not None
                downloaded = await lead_blob_store.get(blob_ref)
                lead_downloaded_inbound.append(downloaded)
            return status

        async def _on_lead_answer(
            decoded: DecodedProtocol1TaskAnswer,
            admission: ReplayAdmission,
        ) -> ReplayStatus:
            status = lead_replay_ledger.record_standalone(admission)
            if status is ReplayStatus.NEW:
                lead_received_answers.append(decoded)
            return status

        lead_bridge = AgentProtocol1WorkBridge(
            team_id=TEAM,
            agent_id=LEAD_AGENT_ID,
            agent_role="lead",
            outbox=lead_outbox,
            replay_ledger=lead_replay_ledger,
            identity_provider=lambda: trust_env["lead_id"],
            on_task_request=_on_lead_request,
            on_task_answer=_on_lead_answer,
            person_resolver=lambda pref: ALICE_ID if pref == ALICE_REF else None,
            blob_store=lead_blob_store,
            outgoing_attachment_loader=lambda item, _pid: (
                outbound_artifact_bytes,
                item.filename or "summary.txt",
                item.content_type or "text/plain",
                "document",
            ),
            clock=utc_now,
        )

        # Start gateway edge receiver, lead control+inbox receivers, and team_services work inbox.
        stop = asyncio.Event()
        gw_task = asyncio.create_task(gw_bridge.run(gw_host, stop))
        lead_task = asyncio.create_task(lead_bridge.run(lead_host, stop))
        ts_task = asyncio.create_task(work_inbox.run(stop))

        try:
            # 1. Person chat request with inbound attachment -> Lead
            request_id = "req_live_chat_1"
            correlation_id = "corr_live_chat_1"
            request_service.record(
                correlation_id=correlation_id,
                session_key=ALICE_SESSION,
                request_kind=REQUEST_KIND_INTERACTIVE,
                request_text="Summarize the attached report",
                conversation_id=conversation_id,
                followup_to_task_id=None,
                owner_canonical_user_id=ALICE_ID,
                active_task_id=task_id,
                run_state=RUN_STATE_RUNNING,
                original_message_id="orig_msg_1",
            )

            req_res = await gw_bridge.send_task_request(
                GatewayTaskRequestDispatch(
                    task_id=task_id,
                    manager_id=LEAD_AGENT_ID,
                    instructions="Summarize the attached report",
                    delivery_ref=alice_ref,
                    person_ref=ALICE_REF,
                    request_id=request_id,
                    correlation_id=correlation_id,
                    conversation_id=conversation_id,
                    source_attachments=(inbound_att,),
                )
            )
            assert req_res.published is True

            await _wait_until(lambda: len(lead_received_requests) == 1)
            decoded_req = lead_received_requests[0]
            assert decoded_req.task_id == task_id
            assert decoded_req.delivery_ref == alice_ref
            assert decoded_req.reply_edge == "web"
            assert decoded_req.canonical_user_id == ALICE_ID
            # Zero chat fields on the agent side!
            gw_ctx = decoded_req.envelope.msg_meta.gateway_context
            assert gw_ctx is not None
            assert gw_ctx.delivery_ref == alice_ref
            assert not hasattr(gw_ctx, "session_key") or getattr(gw_ctx, "session_key", None) is None
            assert not hasattr(gw_ctx, "chat_id") or getattr(gw_ctx, "chat_id", None) is None
            assert lead_downloaded_inbound == [inbound_bytes]

            # Wait for team_services TeamWorkInbox to record root_task_id -> request_id from the copy.
            await _wait_until(lambda: blob_repo.has_request_task(TEAM, task_id))

            # 2. Lead asks a question -> Gateway delivers to Alice -> Alice answers -> Lead receives answer
            question_id = "q_live_1"
            query = TaskQuery(
                task_query_id=question_id,
                parent_task_id=task_id,
                query_type=MessageMetaType.REQUEST,
                message="Include charts in the summary?",
                query_reason=TaskQueryReason.CLARIFICATION,
                choices=[
                    TaskQueryChoiceOption(option_id="yes", label="Yes, include charts"),
                    TaskQueryChoiceOption(option_id="no", label="Text only"),
                ],
            )
            q_res = await lead_bridge.send_task_question(
                query=query,
                reply_edge="web",
                delivery_ref=alice_ref,
                task_id=task_id,
                conversation_id=conversation_id,
            )
            assert q_res.published is True

            await _wait_until(
                lambda: any(ev.message_type == "task_query" for ev in delivered_events)
            )
            q_event = next(ev for ev in delivered_events if ev.message_type == "task_query")
            assert q_event.session_key == ALICE_SESSION
            assert q_event.chat_id == "chat-alice-1"
            assert q_event.channel_name == "web"
            assert "Include charts in the summary?" in q_event.text
            open_queries = gw_state_repo.list_open_pending_queries(ALICE_SESSION)
            assert len(open_queries) == 1 and open_queries[0].task_query_id == question_id

            ans_res = await gw_bridge.send_task_answer(
                GatewayTaskAnswerDispatch(
                    question_id=question_id,
                    task_id=task_id,
                    root_task_id=task_id,
                    person_ref=ALICE_REF,
                    request_id=request_id,
                    correlation_id=correlation_id,
                    asking_agent_id=LEAD_AGENT_ID,
                    asking_agent_role="lead",
                    text="Yes, please include charts.",
                    selected_choice_ids=("yes",),
                ),
                current_lead_id=LEAD_AGENT_ID,
                is_agent_live=lambda aid: aid == LEAD_AGENT_ID,
            )
            assert ans_res.published is True

            await _wait_until(lambda: len(lead_received_answers) == 1)
            decoded_ans = lead_received_answers[0]
            assert decoded_ans.question_id == question_id
            assert decoded_ans.task_id == task_id
            assert decoded_ans.text == "Yes, please include charts."
            assert decoded_ans.selected_choice_ids == ("yes",)

            # 3. Lead sends person.notify (with source_task_id) -> real GatewayUnsolicitedDeliveryApplication
            # projects to Alice's chat AND automatically emits delivery.receipt -> TeamWorkInbox marks delivered!
            notify_res = await lead_bridge.send_person_notify(
                notification=UserNotification(
                    notification_id="notif_live_1",
                    text="Working on the chart section now.",
                    reason="progress_update",
                    source_task_id=task_id,
                ),
                reply_edge="web",
                delivery_ref=alice_ref,
                conversation_id=conversation_id,
            )
            assert notify_res.published is True

            await _wait_until(
                lambda: any(ev.message_type == "user_notification" for ev in delivered_events)
            )
            n_event = next(ev for ev in delivered_events if ev.message_type == "user_notification")
            assert n_event.session_key == ALICE_SESSION
            assert n_event.chat_id == "chat-alice-1"
            assert n_event.channel_name == "web"
            assert n_event.text == "Working on the chart section now."

            # Automatic delivery.receipt (no manual gw_bridge.send_delivery_receipt call!)
            await _wait_until(
                lambda: (
                    (turn := conversations.get_turn_by_task_id(task_id)) is not None
                    and turn.get("delivery_state") == "delivered"
                    and turn.get("delivery_via") == "immediate"
                )
            )

            # 4. Lead sends task.result with outbound UA1_BLOBS attachment -> real stage_verified_blob_attachment
            # stages the verified file under scratch/sent/ and GatewayUnsolicitedDeliveryApplication projects it!
            done_task = Task(
                task_id=task_id,
                task_type=MessageMetaType.RESPONSE,
                problem_statement="Summarize the attached report",
                answer=TaskAnswer(
                    answer="Summary complete with charts.",
                    attachments=[
                        UserNotificationAttachment(
                            path="team/summary.txt",
                            kind="document",
                            filename="summary.txt",
                            content_type="text/plain",
                            caption="Executive summary",
                        )
                    ],
                ),
                task_state=[(ProgressState.COMPLETED, format_timestamp(utc_now()))],
            )
            res_pub = await lead_bridge.send_task_result(
                task=done_task,
                reply_edge="web",
                delivery_ref=alice_ref,
                conversation_id=conversation_id,
                blob_owner=BlobOwner(request_id=request_id, person_ref=ALICE_REF),
            )
            assert res_pub.published is True

            await _wait_until(
                lambda: any(ev.message_type == "task" for ev in delivered_events)
            )
            r_event = next(ev for ev in delivered_events if ev.message_type == "task")
            assert r_event.session_key == ALICE_SESSION
            assert r_event.chat_id == "chat-alice-1"
            assert r_event.channel_name == "web"
            assert r_event.text == "Summary complete with charts."
            assert len(r_event.attachments) == 1
            staged_path = Path(r_event.attachments[0].path)
            assert staged_path.is_file()
            assert staged_path.read_bytes() == outbound_artifact_bytes
            assert gw_config.layout.workspaces_dir in staged_path.parents

            # Confirm TeamWorkInbox marked the root request ended in BlobService for retention expiry.
            await _wait_until(lambda: not blob_repo.has_request_task(TEAM, task_id))
            assert len(blob_repo.list_owners(TEAM, sha256_unpadded(inbound_bytes))) == 1

            # A5(a) / C11: Operator-mode protocol 1 work creates ZERO legacy <P>_WORK / <P>_DEAD_LETTER
            # streams and ZERO legacy consumers across the entire broker.
            await _assert_zero_legacy_streams_and_consumers(admin_js, team_id=TEAM)

            assert gateway.errors.empty(), list(gateway.errors._queue)
            assert lead.errors.empty(), list(lead.errors._queue)
            assert services.errors.empty(), list(services.errors._queue)
        finally:
            stop.set()
            await asyncio.gather(gw_task, lead_task, ts_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_live_operator_multi_gateway_edge_isolation_and_spoofing_refused(
    isolated_broker: Any,  # noqa: F811
) -> None:
    """A7: Under real generated operator-mode permissions, a host cannot read another gateway's
    edge queue or publish as the gateway."""

    gw2_perms = host_permissions(
        role_document("gateway"),
        HostPlacement(
            "gateway-2",
            (TEAM,),
            partitions={},
            pools={TEAM: ()},
            edges={TEAM: ("chat",)},
            installation=INSTALLATION,
            peers=(),
        ),
    )
    gw2_login = isolated_broker.account.user("gateway-2", gw2_perms)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        gw1 = await connect(stack, isolated_broker, "gateway")
        gw2 = await connect(stack, isolated_broker, "gateway-2", login=gw2_login)
        lead = await connect(stack, isolated_broker, "lead")
        worker = await connect(stack, isolated_broker, "worker")

        admin_js = admin.nc.jetstream()
        await create_topology(admin, [LEAD_AGENT_ID, "researcher-2"])
        await _add_edge_consumer(admin_js, team=TEAM, edge="web")
        await _add_edge_consumer(admin_js, team=TEAM, edge="chat")

        web_consumer = edge_consumer(contract_transport(), TEAM, "web").name
        chat_consumer = edge_consumer(contract_transport(), TEAM, "chat").name

        # Lead publishes one message to web edge and one to chat edge.
        await lead.nc.jetstream().publish(f"ua.v1.{TEAM}.lead-host-1.work.edge.web", b"for-web")
        await lead.nc.jetstream().publish(f"ua.v1.{TEAM}.lead-host-1.work.edge.chat", b"for-chat")

        # Each gateway reads ONLY its own edge consumer.
        sub_web = await gw1.nc.jetstream().pull_subscribe_bind(web_consumer, stream=EDGE)
        (msg_web,) = await sub_web.fetch(1, timeout=2.0)
        assert msg_web.data == b"for-web"
        await msg_web.ack_sync()

        sub_chat = await gw2.nc.jetstream().pull_subscribe_bind(chat_consumer, stream=EDGE)
        (msg_chat,) = await sub_chat.fetch(1, timeout=2.0)
        assert msg_chat.data == b"for-chat"
        await msg_chat.ack_sync()

        # gw1 cannot pull or inspect gw2's edge consumer, and gw2 cannot pull or inspect gw1's.
        await gw1.publish_refused(f"$JS.API.CONSUMER.MSG.NEXT.{EDGE}.{chat_consumer}", b'{"batch":1}')
        await gw1.publish_refused(f"$JS.API.CONSUMER.INFO.{EDGE}.{chat_consumer}", b"")
        await gw2.publish_refused(f"$JS.API.CONSUMER.MSG.NEXT.{EDGE}.{web_consumer}", b'{"batch":1}')
        await gw2.publish_refused(f"$JS.API.CONSUMER.INFO.{EDGE}.{web_consumer}", b"")

        # Lead host and worker host cannot read ANY gateway edge consumer.
        for host_client in (lead, worker):
            await host_client.publish_refused(f"$JS.API.CONSUMER.MSG.NEXT.{EDGE}.{web_consumer}", b'{"batch":1}')
            await host_client.publish_refused(f"$JS.API.CONSUMER.INFO.{EDGE}.{web_consumer}", b"")
            await host_client.publish_refused(f"$JS.API.CONSUMER.MSG.NEXT.{EDGE}.{chat_consumer}", b'{"batch":1}')

        # No other host (lead, worker, or gateway-2) can publish as gateway-1!
        for spoofer in (lead, worker, gw2):
            await spoofer.publish_refused(f"ua.v1.{TEAM}.gateway-1.work.agent.{LEAD_AGENT_ID}", b"spoof")
            await spoofer.publish_refused(f"ua.v1.{TEAM}.gateway-1.work.team", b"spoof")
            await spoofer.publish_refused(f"ua.v1.{TEAM}.gateway-1.work.edge.web", b"spoof")

        assert gw1.errors.empty() and gw2.errors.empty() and lead.errors.empty() and worker.errors.empty()


@pytest.mark.asyncio
async def test_live_operator_exhausted_deliveries_set_aside_and_admin_notice_delivered(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A7: A message that exhausts max_deliveries is captured via MAX_DELIVERIES advisory,
    set aside into UA1_DLQ_<team>, recorded in the Access Inbox, and delivered as a protocol 1
    administrator person.notify over UA1_EDGE_WORK_<team> to the gateway."""

    now = utc_now()
    trust_env = _issue_live_trust(tmp_path, now)
    access, people = _access_and_people(tmp_path, "live_dlq_access.db", now)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        gateway = await connect(stack, isolated_broker, "gateway")
        lead = await connect(stack, isolated_broker, "lead")
        services = await connect(stack, isolated_broker, "services")

        admin_js = admin.nc.jetstream()
        await create_topology(admin, [LEAD_AGENT_ID])
        await _add_dlq_stream_and_consumer(admin_js, team=TEAM)
        await _add_edge_consumer(admin_js, team=TEAM, edge="web")

        # Lower max_deliver on agent~lead to 2 so we exhaust deliveries quickly.
        part_stream = agent_stream(LEAD_AGENT_ID)
        inbox_consumer = consumer_name("agent_inbox", agent=LEAD_AGENT_ID)
        await admin_js.delete_consumer(part_stream, inbox_consumer)
        inbox_cfg = consumer_config("agent_inbox", agent=LEAD_AGENT_ID)
        inbox_cfg.ack_wait = 10.0
        inbox_cfg.max_deliver = 2
        await admin_js.add_consumer(part_stream, config=inbox_cfg)

        # Provision UA1_DLQ_ADVISORY_<team> and its consumers.
        adv_cfg = delivery_advisory_stream_config(TRANSPORT, TEAM, COUNT, queue_limits())
        await admin_js.add_stream(config=StreamConfig(**adv_cfg))
        for adv_consumer in delivery_advisory_consumers(TRANSPORT, TEAM, COUNT):
            await admin_js.add_consumer(adv_consumer.stream, config=ConsumerConfig(**adv_consumer.config))

        # Publish a message as gateway-1 to lead's inbox and exhaust max_deliver=2.
        await gateway.nc.jetstream().publish(
            f"ua.v1.{TEAM}.gateway-1.work.agent.{LEAD_AGENT_ID}",
            b'{"broken":"exhausted-delivery-payload"}',
        )
        lead_sub = await lead.nc.jetstream().pull_subscribe_bind(inbox_consumer, stream=part_stream)
        (d1,) = await lead_sub.fetch(1, timeout=2.0)
        assert d1.metadata.num_delivered == 1
        await d1.nak()
        (d2,) = await lead_sub.fetch(1, timeout=2.0)
        assert d2.metadata.num_delivered == 2
        await d2.nak()
        with pytest.raises((TimeoutError, asyncio.TimeoutError, Exception)):
            await lead_sub.fetch(1, timeout=0.3)

        # team_services DeadLetterService with Protocol1AdminNoticeSender sets it aside and notifies edge "web".
        ts_live = LiveHost(services.nc, trust_env["ts_id"], trust_env["make_store"]("ts-dlq"), clock=utc_now)
        ts_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "ts_dlq.db")))
        ts_outbox_repo = Protocol1DurableOutboxRepository(ts_settings)
        admin_sender = Protocol1AdminNoticeSender(
            team_id=TEAM,
            live_fn=lambda: ts_live,
            outbox_repository=ts_outbox_repo,
            edges_fn=lambda: ("web",),
            clock=utc_now,
        )
        dlq_service = DeadLetterService(
            team_id=TEAM,
            live_fn=lambda: ts_live,
            access_repository=access,
            people=people,
            chat_sender=admin_sender,
            clock=utc_now,
            report_quiet_seconds=0.0,
            fetch_timeout_seconds=1.5,
        )

        assert await dlq_service.poll_advisories_once() == 1
        assert (await admin_js.stream_info(part_stream)).state.messages == 0
        assert await dlq_service.poll_notices_once() == 1

        # Access Inbox has the set-aside notice for the team administrator.
        inbox_notices = [
            n
            for n, _ in access.notices_for(TEAM, person_id=ADMIN_ID, roles=(PERSON_ROLE_ADMIN,))
            if n.kind is AccessNoticeKind.MESSAGES_SET_ASIDE
        ]
        assert len(inbox_notices) == 1
        assert part_stream in inbox_notices[0].summary

        # Gateway receives the signed administrator person.notify on edge~team_example~web!
        gw_live = LiveHost(gateway.nc, trust_env["gw1_id"], trust_env["make_store"]("gw-dlq"), clock=utc_now)
        gw_host = SimpleNamespace(live=gw_live, identity=trust_env["gw1_id"], nc=gateway.nc)
        gw_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "gw_dlq.db")))
        gw_state_repo = create_gateway_state_repository(gw_settings)
        gw_outbox_repo = Protocol1DurableOutboxRepository(gw_settings)
        gw_replay_ledger = Protocol1ReplayLedger(gw_settings, receiver_scope=f"gateway:{TEAM}")
        delivery_refs = DeliveryRefs(TEAM, b"live-gateway-dlq-ref-key-0123456")
        admin_ref = delivery_refs.ref(ADMIN_SESSION)

        delivery_service = GatewayDeliveryService(repository=gw_state_repo, unit_of_work_factory=gw_state_repo)
        request_service = GatewayRequestService(repository=gw_state_repo, unit_of_work_factory=gw_state_repo)
        projection = GatewayDeliveryProjection(
            settings=GatewayDeliveryProjectionSettings(default_session_key=ADMIN_SESSION),
            sessions=gw_state_repo,
            delivery=delivery_service,
            presentation=GatewayDeliveryPresentation(),
            attachments=_EmptyAttachments(),
            delivery_refs=delivery_refs,
        )
        admin_chat_envelopes: list[MessageEnvelope] = []

        async def _on_admin_unsolicited(env: MessageEnvelope) -> None:
            admin_chat_envelopes.append(env)

        manager_client = GatewayManagerClient(
            settings=GatewayManagerClientSettings(
                instance_name="live-gw-dlq",
                user_display_name="Admin",
                team_id=TEAM,
                manager_named_agent_type="TeamLead",
                response_route="gateway_response",
                initial_manager_id=LEAD_AGENT_ID,
                leftover_attempts=2,
                leftover_retry_seconds=0.01,
            ),
            id_generator=_SimpleIdGen(),
            logger=logging.getLogger("test.live.gw.dlq"),
            on_unsolicited=_on_admin_unsolicited,
        )
        gw_outbox = Protocol1DurableOutbox(
            gw_outbox_repo,
            gateway.nc.jetstream(),
            owner_scope=f"gateway:{TEAM}:gateway-1",
            identity_provider=lambda: trust_env["gw1_id"],
            clock=utc_now,
            partitions=COUNT,
        )
        gw_state_repo.upsert_session(
            session_key=ADMIN_SESSION,
            channel_name="web",
            user_id="web-admin",
            owner_canonical_user_id=ADMIN_ID,
            chat_id="chat-admin-1",
            thread_id="thread-admin-1",
            conversation_id="conv_admin_1",
            last_task_id=None,
            manager_agent_id=LEAD_AGENT_ID,
        )
        admin_session_record = gw_state_repo.get_session(ADMIN_SESSION)
        assert admin_session_record is not None
        admin_target = ResolvedProtocol1Delivery(
            session_key=ADMIN_SESSION,
            session=admin_session_record,
            delivery_ref=admin_ref,
            conversation_id="conv_admin_1",
            correlation_id=None,
            scheduled_job_id=None,
            original_message_id=None,
            owner_canonical_user_id=ADMIN_ID,
            request_record=None,
        )
        gw_bridge = GatewayProtocol1WorkBridge(
            team_id=TEAM,
            edge_ids=("web",),
            outbox=gw_outbox,
            replay_ledger=gw_replay_ledger,
            projection=projection,
            requests=request_service,
            manager_client=manager_client,
            identity_provider=lambda: trust_env["gw1_id"],
            admin_targets_resolver=lambda: (admin_target,),
            clock=utc_now,
        )

        stop = asyncio.Event()
        gw_task = asyncio.create_task(gw_bridge.run(gw_host, stop))
        try:
            await _wait_until(lambda: len(admin_chat_envelopes) == 1)
            delivered = admin_chat_envelopes[0]
            assert isinstance(delivered.msg_content, UserNotification)
            assert part_stream in delivered.msg_content.text
            assert delivered.msg_meta.gateway_context is not None
            assert delivered.msg_meta.gateway_context.delivery_ref == admin_ref
            assert gateway.errors.empty() and lead.errors.empty() and services.errors.empty()
        finally:
            stop.set()
            await asyncio.gather(gw_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_live_operator_delete_person_data_removes_dlq_copies_by_delivery_refs(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """F9 / F24: team.delete_person_data over live svc.team removes dr_-only UA1_DLQ_<team> copies
    (task.result, task.question, scheduled person.notify) matching a departed person's delivery_refs
    while leaving other people's DLQ copies intact."""

    now = utc_now()
    trust_env = _issue_live_trust(tmp_path, now)
    access, people = _access_and_people(tmp_path, "live_f9_access.db", now)
    bob_id = "person-bob-live-gw"
    bob_ref = "p-boblivegw0000000000001"
    access.record_person(
        TeamPersonV1(
            team_id=TEAM,
            person_id=bob_id,
            person_ref=bob_ref,
            standing=PersonStanding.ACTIVE,
            roles=(PERSON_ROLE_MEMBER,),
            changed_at_utc=now,
        )
    )
    # Depart Alice so team.delete_person_data is authorized for her data.
    access.record_person(
        TeamPersonV1(
            team_id=TEAM,
            person_id=ALICE_ID,
            person_ref=ALICE_REF,
            standing=PersonStanding.REMOVED,
            roles=(),
            changed_at_utc=now,
        )
    )

    delivery_refs = DeliveryRefs(TEAM, b"live-f9-delivery-ref-key-0123456")
    alice_chat_ref = delivery_refs.ref(ALICE_SESSION)
    alice_sched_ref = delivery_refs.ref("sched:alice-daily-digest")
    bob_chat_ref = delivery_refs.ref("web:chat-bob-1")

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        gateway = await connect(stack, isolated_broker, "gateway")
        services = await connect(stack, isolated_broker, "services")

        admin_js = admin.nc.jetstream()
        await create_topology(admin, [LEAD_AGENT_ID])
        await _add_dlq_stream_and_consumer(admin_js, team=TEAM)
        await _add_blobs_bucket(admin_js)

        ts_live = LiveHost(services.nc, trust_env["ts_id"], trust_env["make_store"]("ts-f9"), clock=utc_now)
        gw_live = LiveHost(gateway.nc, trust_env["gw1_id"], trust_env["make_store"]("gw-f9"), clock=utc_now)

        ts_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "ts_f9.db")))
        blob_repo = BlobIndexRepository(ts_settings)
        blob_service = BlobService(
            repository=blob_repo,
            people=people,
            js=services.nc.jetstream(),
            team_id=TEAM,
            retention_days=7,
            clock=utc_now,
        )
        dlq_service = DeadLetterService(
            team_id=TEAM,
            live_fn=lambda: ts_live,
            access_repository=access,
            people=people,
            clock=utc_now,
            report_quiet_seconds=0.0,
            fetch_timeout_seconds=1.5,
        )
        departure = TeamPersonDepartureService(
            team_id=TEAM,
            live_fn=lambda: ts_live,
            people=people,
            blobs=blob_service,
            access_repository=access,
            clock=utc_now,
        )
        person_data_ops = TeamPersonDataOperations(
            dead_letters=dlq_service,
            departure=departure,
            people=people,
        )

        # Populate live UA1_DLQ_<team> with dr_-only copies (zero person_ref in body!)
        # for Alice (3 copies across chat + schedule delivery_refs) and Bob (1 copy).
        setter = DeadLetterSetter(ts_live)
        alice_result_bytes = json.dumps(
            {
                "kind": "task.result",
                "body": {
                    "task_id": "t_alice_1",
                    "delivery_ref": alice_chat_ref,
                    "outcome": {"state": "completed", "custody_token": 1, "answer": {"text": "Alice private"}},
                },
            }
        ).encode("utf-8")
        alice_question_bytes = json.dumps(
            {
                "kind": "task.question",
                "body": {
                    "question_id": "q_alice_1",
                    "task_id": "t_alice_1",
                    "delivery_ref": alice_chat_ref,
                    "text": "Alice question",
                },
            }
        ).encode("utf-8")
        alice_notify_bytes = json.dumps(
            {
                "kind": "person.notify",
                "body": {
                    "notice_id": "n_alice_sched",
                    "recipient": {"type": "person", "delivery_ref": alice_sched_ref},
                    "text": "Alice scheduled digest",
                },
            }
        ).encode("utf-8")
        bob_result_bytes = json.dumps(
            {
                "kind": "task.result",
                "body": {
                    "task_id": "t_bob_1",
                    "delivery_ref": bob_chat_ref,
                    "outcome": {"state": "completed", "custody_token": 1, "answer": {"text": "Bob stays"}},
                },
            }
        ).encode("utf-8")

        dlq_stream = dlq_stream_name(TEAM)
        for idx, (kind, payload) in enumerate(
            (
                ("task.result", alice_result_bytes),
                ("task.question", alice_question_bytes),
                ("person.notify", alice_notify_bytes),
                ("task.result", bob_result_bytes),
            ),
            start=1,
        ):
            await setter.set_aside(
                raw_bytes=payload,
                reason="delivery_limit",
                original_subject=f"ua.v1.{TEAM}.lead-host-1.work.edge.web",
                original_stream=EDGE,
                original_stream_sequence=idx,
                deliveries=20,
                stored_at=now,
                team=TEAM,
            )

        before_info = await admin_js.stream_info(dlq_stream)
        assert before_info.state.messages >= 4

        team_services = TeamServices(
            SimpleNamespace(open=_unused_session, renew=_unused_session, close=_unused_session),  # type: ignore[arg-type]
            families=(person_data_ops.family(),),
        )
        svc_receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1")
        svc_sub = await ts_live.serve("svc.team", svc_receiver, team_services.handle)
        stack.push_async_callback(svc_sub.unsubscribe)

        admin_auth = command_token(
            trust_env["gw1_id"],
            team=TEAM,
            person_ref=ADMIN_REF,
            command_id="req_del_alice_1",
            issued=utc_now(),
        )
        reply = await gw_live.request(
            "team.delete_person_data",
            {
                "request_id": "req_del_alice_1",
                "person": ALICE_REF,
                "delivery_refs": [alice_chat_ref, alice_sched_ref],
            },
            {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
            team=TEAM,
            authority=admin_auth,
            timeout=10.0,
        )
        assert reply.body.outcome == "ok"
        assert reply.body.dlq_copies_deleted == 3
        assert reply.body.dlq_copies_kept == 1

        # Inspect remaining raw copies in live UA1_DLQ_<team>: only Bob's raw copy remains!
        raw_prefix = f"ua.v1.{TEAM}.team-services-1.dlq.raw."
        after_info = await admin_js.stream_info(dlq_stream)
        remaining_raw_bodies: list[bytes] = []
        for seq in range(after_info.state.first_seq, after_info.state.last_seq + 1):
            try:
                msg = await admin_js.get_msg(dlq_stream, seq=seq)
            except Exception:
                continue
            if msg.subject.startswith(raw_prefix):
                remaining_raw_bodies.append(bytes(msg.data))
        assert remaining_raw_bodies == [bob_result_bytes]
        assert gateway.errors.empty() and services.errors.empty()


@pytest.mark.asyncio
async def test_live_operator_corrupted_blob_in_ua1_blobs_is_refused(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """F24: Tampering with stored bytes in live OBJ_UA1_BLOBS causes ClientBlobStore.get() to
    refuse the blob with BlobCorrupted."""

    import base64

    now = utc_now()
    trust_env = _issue_live_trust(tmp_path, now)
    _access, people = _access_and_people(tmp_path, "live_corrupt_blob.db", now)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        gateway = await connect(stack, isolated_broker, "gateway")
        lead = await connect(stack, isolated_broker, "lead")
        services = await connect(stack, isolated_broker, "services")

        admin_js = admin.nc.jetstream()
        await create_topology(admin, [LEAD_AGENT_ID])
        await _add_blobs_bucket(admin_js)

        ts_live = LiveHost(services.nc, trust_env["ts_id"], trust_env["make_store"]("ts-corrupt"), clock=utc_now)
        gw_live = LiveHost(gateway.nc, trust_env["gw1_id"], trust_env["make_store"]("gw-corrupt"), clock=utc_now)
        lead_live = LiveHost(lead.nc, trust_env["lead_id"], trust_env["make_store"]("lead-corrupt"), clock=utc_now)

        ts_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "ts_c.db")))
        blob_repo = BlobIndexRepository(ts_settings)
        blob_service = BlobService(
            repository=blob_repo,
            people=people,
            js=services.nc.jetstream(),
            team_id=TEAM,
            retention_days=7,
            clock=utc_now,
        )
        blob_ops = BlobOperations(blob_service, people, logging.getLogger("test.live.corrupt_blobs"))
        team_services = TeamServices(
            SimpleNamespace(open=_unused_session, renew=_unused_session, close=_unused_session),  # type: ignore[arg-type]
            families=(blob_ops.family(),),
        )
        svc_receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1")
        svc_sub = await ts_live.serve("svc.team", svc_receiver, team_services.handle)
        stack.push_async_callback(svc_sub.unsubscribe)

        gw_blob_store = _make_client_blob_store(gw_live, gateway.nc)
        lead_blob_store = _make_client_blob_store(lead_live, lead.nc)

        original = b"Authentic protocol 1 attachment bytes for integrity check."
        ref = await gw_blob_store.put(
            original,
            media_type="text/plain",
            owner=BlobOwner(request_id="req_corrupt_1", person_ref=ALICE_REF),
            name="authentic.txt",
        )
        assert await lead_blob_store.get(ref) == original

        # Tamper directly with the stored blob in live OBJ_UA1_BLOBS (which has deny_delete=True)
        # by storing tampered bytes under a fresh chunk nuid and updating the metadata pointer.
        object_name = f"{TEAM}~{ref['sha256']}"
        encoded_key = base64.urlsafe_b64encode(object_name.encode("utf-8")).decode("ascii")
        meta_subject = f"$O.UA1_BLOBS.M.{encoded_key}"
        meta_msg = await admin_js.get_last_msg("OBJ_UA1_BLOBS", meta_subject)
        meta_doc = json.loads(meta_msg.data.decode("utf-8"))
        tampered_nuid = f"tampered{uuid4().hex[:14]}"
        tampered = b"TAMPERED" + original[8:]
        assert len(tampered) == len(original)
        await admin_js.publish(f"$O.UA1_BLOBS.C.{tampered_nuid}", tampered)
        meta_doc["nuid"] = tampered_nuid
        await admin_js.publish(meta_subject, json.dumps(meta_doc).encode("utf-8"))

        with pytest.raises(BlobCorrupted):
            await lead_blob_store.get(ref)

        assert gateway.errors.empty() and lead.errors.empty() and services.errors.empty()


@pytest.mark.asyncio
async def test_live_drain_legacy_work_stream_sets_aside_all_and_deletes_legacy_streams(
    tmp_path: Path,
) -> None:
    """Stage 7 (A3/A5): real _drain_legacy_work_stream_live against live NATS 2.15.3:
    1. Aborts cleanly without modifying <prefix>_WORK or deleting either legacy stream when UA1_DLQ_<team> lacks room.
    2. Drains EVERY remaining message in <prefix>_WORK (user Task, UserNotification, delegated Task,
       ScheduledMessage, and malformed/unreadable bytes) into UA1_DLQ_<team> with reason='upgrade_old_format'.
    3. Deletes obsolete lead_<team> consumer and deletes BOTH <prefix>_WORK and <prefix>_DEAD_LETTER.
    4. Is strictly idempotent on repeat run, and handles standalone <prefix>_DEAD_LETTER deletion."""

    import time

    from nats.js.errors import NotFoundError

    from assistant_gateway.message_host import gateway_profile
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from custom_messages.enums import RequesterType
    from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT
    from custom_transport.nats_adapter import (
        NatsJwtCredentialSource,
        NatsTransportAdapter,
        NatsTransportConfig,
    )
    from custom_transport.protocol1.host_keys import load_authority_keys, load_host_keys
    from custom_transport.protocol1.nats_jwt import NatsSigningKey, encode_user_jwt
    from custom_transport.protocol1.nats_operator import (
        ensure_bundled_nats_operator_keys,
        sign_authority_user_jwt,
    )
    from docker import message_hosts
    from installation_authority.service import AUTHORITY_RUNTIME, InstallationAuthority
    from instance_upgrades.gateway_work import (
        DeadLetterRoomInsufficientError,
        _drain_legacy_work_stream_live,
        _legacy_durable_name,
        _legacy_prefix,
        legacy_dead_letter_stream_name,
        legacy_work_stream_name,
    )
    from tests.queue_limits_support import TEST_QUEUE_LIMITS
    from tests.test_nats_operator_auth_and_rotation import _start_operator_nats, _stop_proc

    team_id = "team_drain"
    lead_id = "lead_drain_1"
    worker_id = "worker_drain_1"
    nats_dir = tmp_path / "nats"
    nats_dir.mkdir(parents=True, exist_ok=True)
    config = GatewayInstanceConfig.create(
        instance_name="drain_live",
        instance_root=str(tmp_path / "instance"),
        team_id=team_id,
        timezone="UTC",
        manager_agent_id=lead_id,
        response_queue_name=f"{team_id}_drain_live_user_gateway",
    )
    config.transport.subject_prefix = "ua_drain"

    layout = config.layout
    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)
    gw_prof = gateway_profile(team_id)
    hosts = {gw_prof.runtime: message_hosts.expected_host(layout, gw_prof, edges={team_id: ("web",)})}
    installation = message_hosts.prepare_message_host_trust(
        layout, hosts, partitions=DEFAULT_PARTITION_COUNT, credential_lifetime_seconds=300
    )
    auth_host_keys = load_host_keys(layout, AUTHORITY_RUNTIME)

    proc, broker_url, _port = _start_operator_nats(
        nats_dir,
        operator_keys=op_keys,
        account_signing_keys=signing_keys,
        partitions=DEFAULT_PARTITION_COUNT,
    )
    config.transport.nats_url = broker_url
    config.transport.nats_servers = [broker_url]

    auth_adapter: NatsTransportAdapter | None = None
    seed_adapter: NatsTransportAdapter | None = None
    try:
        auth_source = NatsJwtCredentialSource(
            refresh_fn=lambda: (
                sign_authority_user_jwt(
                    signing_keys,
                    user_public_key=auth_host_keys.nats_public_key,
                    installation=installation,
                    teams=(team_id,),
                    lifetime_seconds=300,
                )[0],
                auth_host_keys.nats_signing_key(),
            )
        )
        auth_adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[broker_url],
                name="drain-live-authority",
                jetstream_enabled=False,
                credential_source=auth_source,
                reply_inbox_runtime=AUTHORITY_RUNTIME,
            )
        )
        seed_key = NatsSigningKey.generate("user")
        seed_jwt = encode_user_jwt(
            signing_keys.signing_key,
            signing_keys.account_public_key,
            seed_key.public_key,
            "drain-live-seeder",
            {"publish": [">"], "subscribe": [">"]},
            issued_at=int(time.time()),
            expires_at=int(time.time()) + 300,
        )
        seed_adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[broker_url],
                name="drain-live-seeder",
                jetstream_enabled=True,
                credential_source=NatsJwtCredentialSource(seed_jwt, seed_key),
            )
        )
        await auth_adapter.connect()
        await seed_adapter.connect()
        assert auth_adapter.nats_connection is not None and seed_adapter.nats_connection is not None

        authority = InstallationAuthority(
            layout,
            load_authority_keys(layout),
            auth_host_keys,
            partitions=DEFAULT_PARTITION_COUNT,
            queues=TEST_QUEUE_LIMITS,
            nats_account_public_key=signing_keys.account_public_key,
            nats_account_signing_key=signing_keys.signing_key,
        )
        await authority.start(auth_adapter.nats_connection, teams=[team_id])
        js = seed_adapter.nats_connection.jetstream()

        prefix = _legacy_prefix(team_id, config.transport.subject_prefix)
        work_stream = legacy_work_stream_name(team_id, subject_prefix=config.transport.subject_prefix)
        legacy_dlq_stream = legacy_dead_letter_stream_name(
            team_id, subject_prefix=config.transport.subject_prefix
        )
        await js.add_stream(
            name=work_stream,
            subjects=[
                f"{prefix}.lead.work",
                f"{prefix}.agent.*.work",
                f"{prefix}.agent.*.control",
                f"{prefix}.type.*.work",
                f"{prefix}.gateway.*.response",
            ],
        )
        await js.add_stream(
            name=legacy_dlq_stream,
            subjects=[f"{prefix}.deadletter.>"],
        )
        lead_consumer = _legacy_durable_name(f"{prefix}_lead_{team_id}")
        await js.add_consumer(
            work_stream,
            config=ConsumerConfig(
                durable_name=lead_consumer,
                filter_subject=f"{prefix}.lead.work",
                ack_policy=AckPolicy.EXPLICIT,
            ),
        )

        moved_user_task = MessageEnvelope(
            msg_content=Task(
                task_id="legacy_user_task_1",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Old chat request",
            ),
            msg_header=MessageHeader(
                from_agent_id=config.manager.response_queue_name,
                to_routing_path=lead_id,
                response_routing_key=config.manager.response_queue_name,
            ),
            msg_meta=MessageMeta(
                requester_type=RequesterType.USER_REQUESTER,
                is_response_requested=True,
                gateway_context=GatewayContext(canonical_user_id=ALICE_ID),
            ),
        )
        moved_notify = MessageEnvelope(
            msg_content=UserNotification(
                notification_id="legacy_notif_1",
                text="Old legacy notification",
                reason="progress_update",
            ),
            msg_header=MessageHeader(
                from_agent_id=lead_id,
                to_routing_path=config.manager.response_queue_name,
            ),
            msg_meta=MessageMeta(
                requester_type=RequesterType.AGENT_REQUESTER,
                gateway_context=GatewayContext(canonical_user_id=ALICE_ID),
            ),
        )
        delegated_worker_task = MessageEnvelope(
            msg_content=Task(
                task_id="legacy_worker_task_1",
                parent_task_id="legacy_root_1",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Specialist delegation left in old work stream",
            ),
            msg_header=MessageHeader(
                from_agent_id=lead_id,
                to_routing_path=worker_id,
                response_routing_key=lead_id,
            ),
            msg_meta=MessageMeta(
                requester_type=RequesterType.AGENT_REQUESTER,
                is_response_requested=True,
            ),
        )
        scheduled_msg = MessageEnvelope(
            msg_content=ScheduledMessage(
                schedule_id="legacy_sched_1",
                payload=Task(
                    task_id="legacy_sched_task_1",
                    task_type=MessageMetaType.REQUEST,
                    problem_statement="Legacy scheduled work",
                ),
            ),
            msg_header=MessageHeader(
                from_agent_id=lead_id,
                to_routing_path=lead_id,
            ),
            msg_meta=MessageMeta(requester_type=RequesterType.TIMER_REQUESTER),
        )

        await js.publish(f"{prefix}.agent.{lead_id}.work", moved_user_task.model_dump_json().encode("utf-8"))
        await js.publish(
            f"{prefix}.gateway.{config.manager.response_queue_name}.response",
            moved_notify.model_dump_json().encode("utf-8"),
        )
        await js.publish(
            f"{prefix}.agent.{worker_id}.work",
            delegated_worker_task.model_dump_json().encode("utf-8"),
        )
        await js.publish(
            f"{prefix}.agent.{lead_id}.work",
            scheduled_msg.model_dump_json().encode("utf-8"),
        )
        await js.publish(
            f"{prefix}.agent.{lead_id}.work",
            b"\xff\xfecorrupt-legacy-bytes",
        )

        # 1. Tighten UA1_DLQ_<team> max_bytes to force capacity abort before any mutation.
        dlq_name = dlq_stream_name(team_id)
        orig_dlq_info = await js.stream_info(dlq_name)
        orig_max_bytes = orig_dlq_info.config.max_bytes
        tight_cfg = orig_dlq_info.config
        tight_cfg.max_bytes = 1024
        await js.update_stream(tight_cfg)

        with pytest.raises(DeadLetterRoomInsufficientError, match="Nothing in the old work stream was changed"):
            await _drain_legacy_work_stream_live(config, now=utc_now())

        # Neither stream was deleted and all 5 messages remain untouched.
        assert (await js.stream_info(work_stream)).state.messages == 5
        assert await js.stream_info(legacy_dlq_stream) is not None

        # 2. Restore UA1_DLQ_<team> capacity and run end-to-end upgrade_gateway_work(check_nats=True)
        #    (TST-6: exercises real public entrypoint, pending report, AccessRepository admin notice,
        #    Stage-7 marker with nats_checked=True, and decodes real UA1_DLQ_<team> dlq.notice frames).
        restored_cfg = (await js.stream_info(dlq_name)).config
        restored_cfg.max_bytes = orig_max_bytes
        await js.update_stream(restored_cfg)

        from access_control.people import PERSON_ROLE_ADMIN
        from custom_messages.contracts.access_v2 import AccessNoticeKind
        from instance_upgrades.gateway_work import (
            CURRENT_UPGRADE_STAGE,
            gateway_work_upgrade_done,
            upgrade_gateway_work,
        )
        from storage.access_repository import AccessRepository

        res = await asyncio.to_thread(upgrade_gateway_work, config, check_nats=True, now=utc_now())
        assert res.already_done is False
        assert res.counts.queued_messages_set_aside == 5
        assert res.counts.obsolete_consumers_deleted == 1
        assert res.counts.legacy_streams_deleted == 2
        assert len(res.issues) == 5
        assert any("legacy_sched_task_1" in i.detail and "legacy_sched_1" in i.detail for i in res.issues)
        assert any("legacy_worker_task_1" in i.detail for i in res.issues)
        assert any("class=unreadable" in i.detail for i in res.issues)
        assert gateway_work_upgrade_done(config) is True
        marker = json.loads(config.layout.gateway_work_upgrade_path.read_text(encoding="utf-8"))
        assert marker["stage"] == CURRENT_UPGRADE_STAGE
        assert marker["nats_checked"] is True

        # Verify durable administrator Access Inbox notice was persisted.
        notices = [
            n
            for n, _read in AccessRepository(config.manager_storage_settings).notices_for(
                team_id, person_id="admin_1", roles=(PERSON_ROLE_ADMIN,)
            )
            if n.kind is AccessNoticeKind.GATEWAY_WORK_UPGRADE
        ]
        assert len(notices) == 1
        assert "legacy_worker_task_1" in notices[0].summary
        assert "legacy_sched_task_1" in notices[0].summary

        # Both legacy streams are completely deleted.
        with pytest.raises(NotFoundError):
            await js.stream_info(work_stream)
        with pytest.raises(NotFoundError):
            await js.stream_info(legacy_dlq_stream)

        # Decode actual dlq.notice frames in live UA1_DLQ_<team> and assert upgrade_old_format + raw.stored.
        dlq_info = await js.stream_info(dlq_name)
        assert dlq_info.state.messages >= 10  # 5 raw copies + 5 dlq.notice frames
        decoded_notices = []
        for seq in range(1, dlq_info.state.last_seq + 1):
            try:
                raw_msg = await js.get_msg(dlq_name, seq=seq)
            except NotFoundError:
                continue
            if ".dlq.notice." in raw_msg.subject:
                decoded_notices.append(json.loads(raw_msg.data.decode("utf-8")))
        assert len(decoded_notices) == 5
        for frame in decoded_notices:
            assert frame["kind"] == "dlq.notice"
            assert frame["body"]["reason"] == "upgrade_old_format"
            assert frame["body"]["raw"]["stored"] is True
            assert frame["body"]["original"]["stream"] == work_stream

        # 3. Repeat public upgrade_gateway_work run is a clean idempotent no-op.
        res_repeat = await asyncio.to_thread(upgrade_gateway_work, config, check_nats=True, now=utc_now())
        assert res_repeat.already_done is True
        assert await _drain_legacy_work_stream_live(config, now=utc_now()) == (0, 0, 0, [])

        # 4. Standalone <prefix>_DEAD_LETTER without <prefix>_WORK is also deleted cleanly.
        await js.add_stream(name=legacy_dlq_stream, subjects=[f"{prefix}.deadletter.>"])
        assert await _drain_legacy_work_stream_live(config, now=utc_now()) == (0, 0, 1, [])
        with pytest.raises(NotFoundError):
            await js.stream_info(legacy_dlq_stream)
    finally:
        if seed_adapter is not None:
            await seed_adapter.close()
        if auth_adapter is not None:
            await auth_adapter.close()
        _stop_proc(proc)


async def _assert_zero_legacy_streams_and_consumers(
    js: Any,
    *,
    team_id: str,
    subject_prefix: str | None = None,
) -> None:
    """Assert JetStream holds zero legacy <P>_WORK / <P>_DEAD_LETTER streams and zero legacy consumers."""

    from instance_upgrades.gateway_work import (
        _legacy_durable_name,
        _legacy_prefix,
        legacy_dead_letter_stream_name,
        legacy_work_stream_name,
    )

    prefix = _legacy_prefix(team_id, subject_prefix)
    legacy_work = legacy_work_stream_name(team_id, subject_prefix)
    legacy_dlq = legacy_dead_letter_stream_name(team_id, subject_prefix)
    legacy_consumer_prefixes = (
        f"lead_{team_id}",
        _legacy_durable_name(f"{prefix}_lead_"),
        _legacy_durable_name(f"{prefix}_agent_"),
        _legacy_durable_name(f"{prefix}_type_"),
        _legacy_durable_name(f"{prefix}_gateway_"),
        _legacy_durable_name(f"{prefix}_deadletter"),
    )

    streams = await js.streams_info()
    stream_names = [s.config.name for s in streams]
    assert legacy_work not in stream_names
    assert legacy_dlq not in stream_names
    assert not any(name.endswith("_WORK") and not name.startswith("UA1_") for name in stream_names)
    assert not any(name.endswith("_DEAD_LETTER") for name in stream_names)

    for info in streams:
        consumers = await js.consumers_info(info.config.name)
        for consumer in consumers:
            name = str(consumer.name or "")
            assert not any(name.startswith(bad) for bad in legacy_consumer_prefixes), (
                f"Unexpected legacy consumer {name!r} on stream {info.config.name!r}"
            )


@pytest.mark.asyncio
async def test_live_clean_protocol1_runtime_creates_zero_legacy_streams_or_consumers(
    tmp_path: Path,
) -> None:
    """A5(a): Clean protocol 1 runtime (InstallationAuthority + NatsGatewayManagerRuntime + NatsTransportAdapter)
    on live 96-partition NATS 2.15.3 creates ZERO <P>_WORK or <P>_DEAD_LETTER streams or legacy consumers."""

    import nats as nats_pkg

    from assistant_gateway.message_host import gateway_profile
    from assistant_gateway.nats_manager_runtime import (
        NatsGatewayManagerRuntime,
        NatsGatewayManagerRuntimeSettings,
    )
    from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT
    from custom_transport.nats_adapter import NatsTransportAdapter, NatsTransportConfig
    from custom_transport.protocol1.host_keys import load_authority_keys, load_host_keys
    from docker import message_hosts
    from installation_authority.service import AUTHORITY_RUNTIME, InstallationAuthority
    from tests.own_nats_server import own_nats_server
    from tests.queue_limits_support import TEST_QUEUE_LIMITS
    from tests.test_live_message_contract import nats_server

    team_id = "team_clean_p1"
    nats_dir = tmp_path / "nats"
    nats_dir.mkdir(parents=True, exist_ok=True)
    with own_nats_server(nats_server(), nats_dir) as broker_url:
        config = GatewayInstanceConfig.create(
            instance_name="clean_p1",
            instance_root=str(tmp_path / "instance"),
            team_id=team_id,
            timezone="UTC",
            manager_agent_id="lead_clean_1",
            response_queue_name=f"{team_id}_clean_p1_user_gateway",
        )
        config.transport.nats_url = broker_url
        config.transport.nats_servers = [broker_url]
        config.transport.subject_prefix = "ua_clean"

        layout = config.layout
        gw_prof = gateway_profile(team_id)
        hosts = {gw_prof.runtime: message_hosts.expected_host(layout, gw_prof, edges={team_id: ("web",)})}
        message_hosts.prepare_message_host_trust(layout, hosts, partitions=DEFAULT_PARTITION_COUNT)

        auth_nc = await nats_pkg.connect(broker_url)
        gw_runtime = NatsGatewayManagerRuntime(
            settings=NatsGatewayManagerRuntimeSettings.from_gateway_config(config),
        )
        agent_adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[broker_url],
                name="agent-clean-check",
                subject_prefix="ua_clean",
                jetstream_enabled=True,
            ),
            team_id=team_id,
        )
        try:
            authority = InstallationAuthority(
                layout,
                load_authority_keys(layout),
                load_host_keys(layout, AUTHORITY_RUNTIME),
                partitions=DEFAULT_PARTITION_COUNT,
                queues=TEST_QUEUE_LIMITS,
            )
            await authority.start(auth_nc, teams=[team_id])
            await gw_runtime.connect()
            await agent_adapter.connect()

            js = auth_nc.jetstream()
            await _assert_zero_legacy_streams_and_consumers(
                js, team_id=team_id, subject_prefix="ua_clean"
            )
            streams = [s.config.name for s in await js.streams_info()]
            assert f"UA1_EDGE_WORK_{team_id}" in streams
            assert f"UA1_DLQ_{team_id}" in streams
        finally:
            await agent_adapter.close()
            await gw_runtime.close()
            await auth_nc.close()

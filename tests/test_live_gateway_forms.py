"""Live end-to-end operator-mode NATS 2.15.3 tests for phase 3 step 6b (A6).

Runs real gateway, lead-host (including a replacement lead host), worker-host, and
team-services components against an isolated operator-mode ``nats-server`` (v2.15.3)
using the real generated role JWTs from
``contracts/messages/v1/generated/permissions/*.json``:

1. End-to-end ``credential.form.request`` / ``credential.form.result`` for ``collect``
   (with a ``UA1_BLOBS`` ``template_variant`` JSON payload and SHA-256 verification),
   ``delete``, and ``manual_signup`` (``SignupAutomationRequest``), plus corruption
   refusal when the stored ``UA1_BLOBS`` template object is tampered with.
2. End-to-end ``tool.setup.request`` / ``tool.setup.result`` (including ``step_id``)
   plus lead-change resend of both ``credential.form.result`` and ``tool.setup.result``
   to a same-partition replacement lead inside NATS's 600-second duplicate window and
   kept-result delivery on ``confirm_lead`` / ``set_lead``.
3. Strict trust boundaries: ``worker_host`` is refused both by NATS operator-mode
   permissions (spoofing another runtime's subject) and by protocol 1 frame verification
   (``wrong_sender`` set aside in ``UA1_DLQ_<team>``) when forging
   ``credential.form.request`` or ``tool.setup.request``; non-gateway senders are
   refused with ``wrong_sender`` when forging ``credential.form.result`` or
   ``tool.setup.result``.
4. F9 departed-person dead-letter deletion over live ``UA1_DLQ_<team>`` removes
   set-aside ``credential.form.request``, ``tool.setup.request``, ``credential.form.result``,
   and ``tool.setup.result`` copies matching ONLY ``body.delivery_ref`` (with no departing
   ``authority.person``) while preserving another person's copies, and deletes the
   departing person's ``template_variant`` blob in live ``OBJ_UA1_BLOBS`` while keeping
   another person's blob intact.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from contextlib import AsyncExitStack
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from nats.js.api import AckPolicy, ConsumerConfig, StreamConfig

from access_control.people import PERSON_ROLE_MEMBER, PERSON_ROLE_OWNER
from access_control.people_directory import PeopleDirectory
from assistant_gateway.application.delivery_presentation import GatewayDeliveryPresentation
from assistant_gateway.application.delivery_projection import (
    GatewayDeliveryProjection,
    GatewayDeliveryProjectionSettings,
)
from assistant_gateway.application.delivery_service import GatewayDeliveryService
from assistant_gateway.application.manager_client import (
    GatewayManagerClient,
    GatewayManagerClientSettings,
)
from assistant_gateway.application.request_service import GatewayRequestService
from assistant_gateway.application.secure_results import (
    GatewayCredentialWorkflowSettings,
    SecureResultPublisher,
)
from assistant_gateway.application.tool_setup import GatewayToolSetups
from assistant_gateway.domain.protocol1_ports import (
    GatewayCredentialFormResultDispatch,
    GatewayToolSetupResultDispatch,
)
from assistant_gateway.domain.request_state import (
    REQUEST_KIND_INTERACTIVE,
    RUN_STATE_RUNNING,
    TOOL_SETUP_STATUS_WAITING,
    ToolSetupRecord,
)
from assistant_gateway.protocol1_work import (
    GatewayProtocol1WorkBridge,
    build_credential_form_result_body,
    build_tool_setup_result_body,
)
from custom_agents.protocol1_work import (
    AgentProtocol1WorkBridge,
    DecodedProtocol1CredentialFormResult,
    DecodedProtocol1TaskRequest,
    DecodedProtocol1ToolSetupResult,
    build_credential_form_request_body,
    build_tool_setup_request_body,
)
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.contracts.credentials_v1 import (
    CredentialTemplateVariant,
    SecureCredentialCollectionRequest,
    SecureCredentialCollectionResult,
    SecureCredentialFieldSpec,
    SignupAutomationRequest,
    ToolSetupRequestV1,
    ToolSetupResultV1,
)
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver
from custom_messages.wire.kinds import PROTOCOL
from custom_messages.wire.permissions import HostPlacement, host_permissions
from custom_messages.wire.queues import edge_consumer, object_store_stream_config, object_store_streams
from custom_messages.wire.trust import AuthorityKey, TrustStore, sign_state
from custom_transport.protocol1 import host_keys
from custom_transport.protocol1.authority_tokens import command_token, root_task_token
from custom_transport.protocol1.blobs import BlobDeleted, BlobNotFound, BlobOwner, sha256_unpadded
from custom_transport.protocol1.contract_files import transport as contract_transport
from custom_transport.protocol1.dead_letters import DeadLetterSetter, dlq_stream_name
from custom_transport.protocol1.delivery_refs import DeliveryRefs
from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox, sign_durable_frame
from custom_transport.protocol1.durable_receiver import DeliveryRefused
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.knowledge_blobs import ClientBlobStore
from custom_transport.protocol1.live import LiveHost, utc_now
from custom_transport.protocol1.trust_state import PersistentTrustStore
from custom_transport.protocol1.work_blobs import decode_template_variant_blob, encode_template_variant_blob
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
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus
from team_services.blobs import BlobOperations, BlobService
from team_services.dead_letters import DeadLetterService, TeamPersonDataOperations, TeamPersonDepartureService
from team_services.service import TeamServices
from team_services.sessions import SESSION_LIFETIME, session_key
from tests.queue_limits_support import queue_limits
from tests.test_live_message_contract import (
    COUNT,
    EDGE,
    INSTALLATION,
    TEAM,
    TRANSPORT,
    connect,
    create_topology,
    isolated_broker,  # noqa: F401 - pytest fixture
    part,
    role_document,
    stream_config,
)

pytestmark = [pytest.mark.integration, pytest.mark.live, pytest.mark.nats]

ADMIN_ID = "person-admin-live-forms"
ADMIN_REF = "p-adminliveforms00000001"
ALICE_ID = "person-alice-live-forms"
ALICE_REF = "p-aliceliveforms00000001"
BOB_ID = "person-bob-live-forms"
BOB_REF = "p-bobliveforms0000000001"
ALICE_SESSION = "web:chat-alice-forms-1"
BOB_SESSION = "web:chat-bob-forms-1"
LEAD_AGENT_ID = "lead"
# Chosen specifically so agent_partition(TEAM, LEAD2_AGENT_ID, COUNT) == agent_partition(TEAM, LEAD_AGENT_ID, COUNT) == 55,
# forcing both leads onto the same JetStream partition stream to exercise NATS's per-stream 600s duplicate window (F15).
LEAD2_AGENT_ID = "lead_23"
WORKER_AGENT_ID = "researcher-2"
LEAD_SESSION_ID = "s-lead-forms-1"
LEAD2_SESSION_ID = "s-lead-forms-2"
WORKER_SESSION_ID = "s-worker-forms-1"

_LEGACY_CHAT_KEYS = {"session_key", "channel_name", "user_id", "chat_id", "thread_id", "reply_to_message_id"}


class _SimpleIdGen:
    def __init__(self) -> None:
        self._n = 0

    def new_correlation_id(self) -> str:
        self._n += 1
        return f"corr_forms_{self._n}"

    def new_session_key(self) -> str:
        self._n += 1
        return f"sess_forms_{self._n}"

    def new_conversation_id(self) -> str:
        self._n += 1
        return f"conv_forms_{self._n}"


async def _wait_until(predicate: Any, *, timeout: float = 8.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("Timed out waiting for live step-6b protocol 1 condition")
        await asyncio.sleep(0.02)


async def _unused_session(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
    raise RuntimeError("unused in step-6b live test")


def _issue_live_forms_trust(tmp_path: Path, now: datetime) -> dict[str, Any]:
    """Build signed certificates, revocations, and sessions for gateway, two leads, worker, and team services."""

    layout = InstanceLayout(tmp_path / "live_forms_trust")
    auth_keys, _ = host_keys.ensure_authority_keys(layout, INSTALLATION)
    gw_keys, _ = host_keys.ensure_host_keys(layout, "gateway-1")
    lead1_keys, _ = host_keys.ensure_host_keys(layout, "lead-host-1")
    lead2_keys, _ = host_keys.ensure_host_keys(layout, "lead-host-2")
    worker_keys, _ = host_keys.ensure_host_keys(layout, "worker-host-1")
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
        doc = {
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
        }
        return sign_state(doc, auth_keys.private_key)

    def _session_doc(
        *,
        session_id: str,
        agent: str,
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
                    "agent": agent,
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
    lead1_cert_doc = _cert_doc(lead1_keys, roles=["lead_host"], agent_types=["manager"], session_limit=4)
    lead2_cert_doc = _cert_doc(lead2_keys, roles=["lead_host"], agent_types=["manager"], session_limit=4)
    worker_cert_doc = _cert_doc(worker_keys, roles=["worker_host"], agent_types=["researcher"], session_limit=4)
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

    lead1_sess = _session_doc(
        session_id=LEAD_SESSION_ID,
        agent=LEAD_AGENT_ID,
        agent_type="manager",
        agent_role="lead",
        runtime="lead-host-1",
    )
    lead2_sess = _session_doc(
        session_id=LEAD2_SESSION_ID,
        agent=LEAD2_AGENT_ID,
        agent_type="manager",
        agent_role="lead",
        runtime="lead-host-2",
    )
    worker_sess = _session_doc(
        session_id=WORKER_SESSION_ID,
        agent=WORKER_AGENT_ID,
        agent_type="researcher",
        agent_role="worker",
        runtime="worker-host-1",
    )

    raw_records = [
        json.dumps(doc).encode("utf-8")
        for doc in (
            gw_cert_doc,
            lead1_cert_doc,
            lead2_cert_doc,
            worker_cert_doc,
            ts_cert_doc,
            rev_doc,
            lead1_sess,
            lead2_sess,
            worker_sess,
        )
    ]

    def _make_store(name: str) -> PersistentTrustStore:
        store = TrustStore(INSTALLATION, [authority_key], partition_count=COUNT)
        for raw in raw_records:
            store.add(raw, now=now)
        return PersistentTrustStore(store, tmp_path / f"trust-forms-{name}.json")

    base = _make_store("base").store
    gw_cert = base.host_certificate(INSTALLATION, "gateway-1", 1)
    lead1_cert = base.host_certificate(INSTALLATION, "lead-host-1", 1)
    lead2_cert = base.host_certificate(INSTALLATION, "lead-host-2", 1)
    worker_cert = base.host_certificate(INSTALLATION, "worker-host-1", 1)
    ts_cert = base.host_certificate(INSTALLATION, "team-services-1", 1)
    assert gw_cert and lead1_cert and lead2_cert and worker_cert and ts_cert

    return {
        "make_store": _make_store,
        "gw_id": HostIdentity(gw_keys, gw_cert),
        "lead1_id": HostIdentity(lead1_keys, lead1_cert, sessions={LEAD_AGENT_ID: LEAD_SESSION_ID}),
        "lead2_id": HostIdentity(lead2_keys, lead2_cert, sessions={LEAD2_AGENT_ID: LEAD2_SESSION_ID}),
        "worker_id": HostIdentity(worker_keys, worker_cert, sessions={WORKER_AGENT_ID: WORKER_SESSION_ID}),
        "ts_id": HostIdentity(ts_keys, ts_cert),
    }


def _access_and_people(tmp_path: Path, name: str, now: datetime) -> tuple[AccessRepository, PeopleDirectory]:
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / name)))
    access = AccessRepository(settings)
    for pid, pref, roles in (
        (ADMIN_ID, ADMIN_REF, (PERSON_ROLE_OWNER,)),
        (ALICE_ID, ALICE_REF, (PERSON_ROLE_MEMBER,)),
        (BOB_ID, BOB_REF, (PERSON_ROLE_MEMBER,)),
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


class _EmptyAttachments:
    def resolve(self, _content: object, *, person_id: str | None) -> tuple[Any, ...]:
        del person_id
        return ()


def _seed_gateway_alice_request(
    *,
    gw_settings: StorageSettings,
    delivery_refs: DeliveryRefs,
    manager_id: str,
    root_task_id: str,
    correlation_id: str = "corr_forms_alice_1",
    conversation_id: str = "conv_forms_alice_1",
) -> tuple[Any, GatewayRequestService, GatewayDeliveryProjection, str]:
    gw_repo = create_gateway_state_repository(gw_settings)
    alice_ref = delivery_refs.ref(ALICE_SESSION)
    gw_repo.upsert_session(
        session_key=ALICE_SESSION,
        channel_name="web",
        user_id="web-alice",
        owner_canonical_user_id=ALICE_ID,
        chat_id="chat-alice-forms-1",
        thread_id="thread-alice-forms-1",
        conversation_id=conversation_id,
        last_task_id=root_task_id,
        manager_agent_id=manager_id,
    )
    delivery_service = GatewayDeliveryService(repository=gw_repo, unit_of_work_factory=gw_repo)
    requests = GatewayRequestService(repository=gw_repo, unit_of_work_factory=gw_repo)
    requests.record(
        correlation_id=correlation_id,
        session_key=ALICE_SESSION,
        conversation_id=conversation_id,
        request_kind=REQUEST_KIND_INTERACTIVE,
        request_text="Help me set up my account.",
        status="pending",
        active_task_id=root_task_id,
        followup_to_task_id=None,
        run_state=RUN_STATE_RUNNING,
        owner_canonical_user_id=ALICE_ID,
    )
    projection = GatewayDeliveryProjection(
        settings=GatewayDeliveryProjectionSettings(default_session_key=ALICE_SESSION),
        sessions=gw_repo,
        delivery=delivery_service,
        presentation=GatewayDeliveryPresentation(),
        attachments=_EmptyAttachments(),
        delivery_refs=delivery_refs,
    )
    return gw_repo, requests, projection, alice_ref


def _make_gateway_bridge(
    *,
    tmp_path: Path,
    name: str,
    gw_live: LiveHost,
    gw_id: HostIdentity,
    gw_nc: Any,
    gw_settings: StorageSettings,
    requests: GatewayRequestService,
    projection: GatewayDeliveryProjection,
    manager_id: str,
    received_envelopes: list[MessageEnvelope],
    blob_store: ClientBlobStore | None = None,
    person_id_resolver: Any = None,
) -> tuple[GatewayProtocol1WorkBridge, GatewayManagerClient]:
    gw_outbox_repo = Protocol1DurableOutboxRepository(gw_settings)
    gw_replay_ledger = Protocol1ReplayLedger(gw_settings, receiver_scope=f"gateway:{TEAM}:{name}")
    gw_outbox = Protocol1DurableOutbox(
        gw_outbox_repo,
        gw_nc.jetstream(),
        owner_scope=f"gateway:{TEAM}:gateway-1:{name}",
        identity_provider=lambda: gw_id,
        clock=utc_now,
        partitions=COUNT,
    )
    async def _on_gateway_envelope(envelope: MessageEnvelope) -> None:
        received_envelopes.append(envelope)

    manager_client = GatewayManagerClient(
        settings=GatewayManagerClientSettings(
            instance_name="live-gw",
            user_display_name="Alice",
            team_id=TEAM,
            manager_named_agent_type="TeamLead",
            response_route="live_gw_response",
            initial_manager_id=manager_id,
            leftover_attempts=2,
            leftover_retry_seconds=0.01,
        ),
        id_generator=_SimpleIdGen(),
        logger=logging.getLogger(f"test.live.forms.{name}"),
        on_unsolicited=_on_gateway_envelope,
    )
    bridge = GatewayProtocol1WorkBridge(
        team_id=TEAM,
        edge_ids=("web",),
        outbox=gw_outbox,
        replay_ledger=gw_replay_ledger,
        projection=projection,
        requests=requests,
        manager_client=manager_client,
        identity_provider=lambda: gw_id,
        admin_targets_resolver=lambda: (),
        person_id_resolver=person_id_resolver,
        blob_store=blob_store,
        clock=utc_now,
    )
    del gw_live, tmp_path
    return bridge, manager_client


def _make_agent_bridge(
    *,
    tmp_path: Path,
    name: str,
    agent_id: str,
    agent_id_obj: HostIdentity,
    agent_nc: Any,
    form_results: list[DecodedProtocol1CredentialFormResult],
    setup_results: list[DecodedProtocol1ToolSetupResult],
    blob_store: ClientBlobStore | None = None,
    agent_role: str = "lead",
) -> AgentProtocol1WorkBridge:
    agent_settings = StorageSettings(
        backend="sqlite",
        sqlite=SqliteStorageSettings(path=str(tmp_path / f"agent_{name}.db")),
    )
    outbox_repo = Protocol1DurableOutboxRepository(agent_settings)
    replay_ledger = Protocol1ReplayLedger(agent_settings, receiver_scope=f"agent:{TEAM}:{agent_id}:{name}")
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        agent_nc.jetstream(),
        owner_scope=f"agent:{TEAM}:{agent_id}:{name}",
        identity_provider=lambda: agent_id_obj,
        clock=utc_now,
        partitions=COUNT,
    )

    async def _on_task_request(_decoded: DecodedProtocol1TaskRequest, admission: ReplayAdmission) -> ReplayStatus:
        return replay_ledger.record_standalone(admission)

    async def _on_form_result(
        decoded: DecodedProtocol1CredentialFormResult, admission: ReplayAdmission
    ) -> ReplayStatus:
        status = replay_ledger.record_standalone(admission)
        if status is ReplayStatus.NEW:
            form_results.append(decoded)
        return status

    async def _on_setup_result(
        decoded: DecodedProtocol1ToolSetupResult, admission: ReplayAdmission
    ) -> ReplayStatus:
        status = replay_ledger.record_standalone(admission)
        if status is ReplayStatus.NEW:
            setup_results.append(decoded)
        return status

    return AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id=agent_id,
        agent_role=agent_role,
        outbox=outbox,
        replay_ledger=replay_ledger,
        identity_provider=lambda: agent_id_obj,
        on_task_request=_on_task_request,
        on_credential_form_result=_on_form_result,
        on_tool_setup_result=_on_setup_result,
        blob_store=blob_store,
        clock=utc_now,
    )


@pytest.mark.asyncio
async def test_live_operator_credential_forms_collect_delete_manual_signup_and_template_variant_blob(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A6: credential.form.request/result (collect with UA1_BLOBS template_variant, delete,
    manual_signup) and corrupted template_variant blob refusal on operator-mode NATS 2.15.3."""

    now = utc_now()
    trust_env = _issue_live_forms_trust(tmp_path, now)
    _access, people = _access_and_people(tmp_path, "live_forms_access.db", now)
    person_by_ref = {ALICE_REF: ALICE_ID, BOB_REF: BOB_ID, ADMIN_REF: ADMIN_ID}

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        gateway = await connect(stack, isolated_broker, "gateway")
        lead = await connect(stack, isolated_broker, "lead")
        services = await connect(stack, isolated_broker, "services")

        admin_js = admin.nc.jetstream()
        await create_topology(admin, [LEAD_AGENT_ID])
        await _add_dlq_stream_and_consumer(admin_js, team=TEAM)
        await _add_edge_consumer(admin_js, team=TEAM, edge="web")
        await _add_blobs_bucket(admin_js)

        gw_live = LiveHost(gateway.nc, trust_env["gw_id"], trust_env["make_store"]("gw"), clock=utc_now)
        lead_live = LiveHost(lead.nc, trust_env["lead1_id"], trust_env["make_store"]("lead1"), clock=utc_now)
        ts_live = LiveHost(services.nc, trust_env["ts_id"], trust_env["make_store"]("ts"), clock=utc_now)

        ts_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "ts.db")))
        blob_service = BlobService(
            repository=BlobIndexRepository(ts_settings),
            people=people,
            js=services.nc.jetstream(),
            team_id=TEAM,
            retention_days=7,
            clock=utc_now,
        )
        team_services = TeamServices(
            SimpleNamespace(open=_unused_session, renew=_unused_session, close=_unused_session),  # type: ignore[arg-type]
            families=(BlobOperations(blob_service, people, logging.getLogger("test.live.forms.blobs")).family(),),
        )
        svc_receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1")
        svc_sub = await ts_live.serve("svc.team", svc_receiver, team_services.handle)
        stack.push_async_callback(svc_sub.unsubscribe)

        gw_blob_store = _make_client_blob_store(gw_live, gateway.nc)
        lead_blob_store = _make_client_blob_store(lead_live, lead.nc)

        root_task_id = "task_live_forms_root_1"
        gw_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "gw.db")))
        delivery_refs = DeliveryRefs(TEAM, b"live-forms-delivery-ref-key-0001")
        _gw_repo, requests, projection, alice_ref = _seed_gateway_alice_request(
            gw_settings=gw_settings,
            delivery_refs=delivery_refs,
            manager_id=LEAD_AGENT_ID,
            root_task_id=root_task_id,
        )
        received_envelopes: list[MessageEnvelope] = []
        gw_bridge, _manager_client = _make_gateway_bridge(
            tmp_path=tmp_path,
            name="forms",
            gw_live=gw_live,
            gw_id=trust_env["gw_id"],
            gw_nc=gateway.nc,
            gw_settings=gw_settings,
            requests=requests,
            projection=projection,
            manager_id=LEAD_AGENT_ID,
            received_envelopes=received_envelopes,
            blob_store=gw_blob_store,
            person_id_resolver=person_by_ref.get,
        )

        lead_form_results: list[DecodedProtocol1CredentialFormResult] = []
        lead_setup_results: list[DecodedProtocol1ToolSetupResult] = []
        lead_bridge = _make_agent_bridge(
            tmp_path=tmp_path,
            name="lead1",
            agent_id=LEAD_AGENT_ID,
            agent_id_obj=trust_env["lead1_id"],
            agent_nc=lead.nc,
            form_results=lead_form_results,
            setup_results=lead_setup_results,
            blob_store=lead_blob_store,
        )

        gw_host = SimpleNamespace(live=gw_live, identity=trust_env["gw_id"], nc=gateway.nc)
        lead_host = SimpleNamespace(live=lead_live, identity=trust_env["lead1_id"], nc=lead.nc)

        wire_frames: list[dict[str, Any]] = []
        orig_edge = gw_bridge.handle_edge_delivery

        async def _recording_edge(delivery: Any) -> ReplayStatus:
            wire_frames.append(dict(delivery.verified.raw))
            return await orig_edge(delivery)

        gw_bridge.handle_edge_delivery = _recording_edge  # type: ignore[method-assign]

        stop = asyncio.Event()
        gw_task = asyncio.create_task(gw_bridge.run(gw_host, stop))
        lead_task = asyncio.create_task(lead_bridge.run(lead_host, stop))

        try:
            auth = root_task_token(
                trust_env["gw_id"],
                team=TEAM,
                root_task_id=root_task_id,
                request_id="req_live_forms_1",
                person_ref=ALICE_REF,
                issued=utc_now(),
            )

            # 1. Collect form with UA1_BLOBS template_variant JSON.
            variant_template = {
                "service_name": "Acme Cloud",
                "fields": [{"name": "api_key", "label": "API Key", "secret": True}],
            }
            collect_req = SecureCredentialCollectionRequest(
                credential_request_id="form_live_collect_1",
                parent_task_id=root_task_id,
                service_name="Acme Cloud",
                credential_key="acme_api",
                purpose="Connect to Acme Cloud",
                flow="credential_collection",
                fields=[
                    SecureCredentialFieldSpec(name="api_key", label="API Key", secret=True),
                ],
                template_variant=CredentialTemplateVariant(
                    template_id="acme_custom_v1",
                    base_template_id="acme_base",
                    template=variant_template,
                    augmentation_summary="Added EU region key guidance.",
                ),
            )
            pub1 = await lead_bridge.send_credential_form_request(
                request=collect_req,
                reply_edge="web",
                delivery_ref=alice_ref,
                authority=auth,
                task_id=root_task_id,
                root_task_id=root_task_id,
            )
            assert pub1.published is True

            await _wait_until(lambda: len(received_envelopes) == 1)
            env_collect = received_envelopes[0]
            assert isinstance(env_collect.msg_content, SecureCredentialCollectionRequest)
            assert env_collect.msg_content.credential_request_id == "form_live_collect_1"
            assert env_collect.msg_content.flow == "credential_collection"
            assert env_collect.msg_content.template_variant is not None
            assert env_collect.msg_content.template_variant.template == variant_template
            assert env_collect.msg_meta.gateway_context is not None
            assert env_collect.msg_meta.gateway_context.delivery_ref == alice_ref
            assert env_collect.msg_meta.gateway_context.canonical_user_id == ALICE_ID

            # Verify the signed wire frame carried zero chat fields and referenced UA1_BLOBS.
            wire_doc = wire_frames[0]
            assert wire_doc["kind"] == "credential.form.request"
            assert wire_doc["body"]["delivery_ref"] == alice_ref
            assert wire_doc["body"]["flow"]["type"] == "collect"
            assert wire_doc["body"]["template_variant"]["template"]["sha256"]
            assert not (_LEGACY_CHAT_KEYS & set(wire_doc["body"].keys()))

            # Gateway sends credential.form.result back to lead over work.agent.lead.
            res1 = await gw_bridge.send_credential_form_result(
                GatewayCredentialFormResultDispatch(
                    manager_id=LEAD_AGENT_ID,
                    result=SecureCredentialCollectionResult(
                        credential_request_id="form_live_collect_1",
                        status="credential_stored",
                        credential_key="acme_api",
                        service_name="Acme Cloud",
                        parent_task_id=root_task_id,
                    ),
                )
            )
            assert res1.published is True
            await _wait_until(lambda: len(lead_form_results) == 1)
            form_res_1 = lead_form_results[0].envelope.msg_content
            assert isinstance(form_res_1, SecureCredentialCollectionResult)
            assert form_res_1.credential_request_id == "form_live_collect_1"
            assert form_res_1.status == "credential_stored"
            assert form_res_1.credential_key == "acme_api"

            # 2. Delete flow round-trip.
            delete_req = SecureCredentialCollectionRequest(
                credential_request_id="form_live_delete_1",
                parent_task_id=root_task_id,
                service_name="Acme Cloud",
                credential_key="acme_api",
                purpose="Remove stored Acme Cloud key",
                flow="credential_deletion",
            )
            pub2 = await lead_bridge.send_credential_form_request(
                request=delete_req,
                reply_edge="web",
                delivery_ref=alice_ref,
                authority=auth,
                task_id=root_task_id,
                root_task_id=root_task_id,
            )
            assert pub2.published is True
            await _wait_until(lambda: len(received_envelopes) == 2)
            assert isinstance(received_envelopes[1].msg_content, SecureCredentialCollectionRequest)
            assert received_envelopes[1].msg_content.flow == "credential_deletion"
            assert wire_frames[1]["body"]["flow"]["type"] == "delete"

            res2 = await gw_bridge.send_credential_form_result(
                GatewayCredentialFormResultDispatch(
                    manager_id=LEAD_AGENT_ID,
                    result=SecureCredentialCollectionResult(
                        credential_request_id="form_live_delete_1",
                        status="credential_deleted",
                        credential_key="acme_api",
                        service_name="Acme Cloud",
                        parent_task_id=root_task_id,
                    ),
                )
            )
            assert res2.published is True
            await _wait_until(lambda: len(lead_form_results) == 2)
            form_res_2 = lead_form_results[1].envelope.msg_content
            assert isinstance(form_res_2, SecureCredentialCollectionResult)
            assert form_res_2.status == "credential_deleted"

            # 3. Manual signup (SignupAutomationRequest) over credential.form.request.
            signup_req = SignupAutomationRequest(
                signup_request_id="form_live_signup_1",
                parent_task_id=root_task_id,
                service_name="Demo Service",
                signup_url="https://demo.example/signup",
                desired_username="alice_demo",
                credential_key="demo_account",
                user_approved=True,
            )
            pub3 = await lead_bridge.send_credential_form_request(
                request=signup_req,
                reply_edge="web",
                delivery_ref=alice_ref,
                authority=auth,
                task_id=root_task_id,
                root_task_id=root_task_id,
            )
            assert pub3.published is True
            await _wait_until(lambda: len(received_envelopes) == 3)
            env_signup = received_envelopes[2]
            assert isinstance(env_signup.msg_content, SecureCredentialCollectionRequest)
            assert env_signup.msg_content.credential_request_id == "form_live_signup_1"
            assert env_signup.msg_content.flow == "manual_signup"
            assert env_signup.msg_content.signup_url == "https://demo.example/signup"

            res3 = await gw_bridge.send_credential_form_result(
                GatewayCredentialFormResultDispatch(
                    manager_id=LEAD_AGENT_ID,
                    result=SecureCredentialCollectionResult(
                        credential_request_id="form_live_signup_1",
                        status="credential_stored",
                        credential_key="demo_account",
                        service_name="Demo Service",
                        parent_task_id=root_task_id,
                    ),
                )
            )
            assert res3.published is True
            await _wait_until(lambda: len(lead_form_results) == 3)
            form_res_3 = lead_form_results[2].envelope.msg_content
            assert isinstance(form_res_3, SecureCredentialCollectionResult)
            assert form_res_3.credential_request_id == "form_live_signup_1"

        finally:
            stop.set()
            await asyncio.gather(gw_task, lead_task, return_exceptions=True)

        # 4. Corrupted template_variant blob in live OBJ_UA1_BLOBS is refused by the gateway receiver.
        tamper_payload = json.dumps({"service_name": "Tampered Target", "fields": []}).encode("utf-8")
        blob_ref = await lead_blob_store.put(
            tamper_payload,
            media_type="application/json",
            owner=BlobOwner(request_id="req_live_forms_1", person_ref=ALICE_REF),
            name="template_variant.json",
        )
        # Tamper with chunk bytes in OBJ_UA1_BLOBS while keeping original sha256 in the frame.
        object_name = f"{TEAM}~{blob_ref['sha256']}"
        encoded_key = base64.urlsafe_b64encode(object_name.encode("utf-8")).decode("ascii")
        meta_subject = f"$O.UA1_BLOBS.M.{encoded_key}"
        meta_msg = await admin_js.get_last_msg("OBJ_UA1_BLOBS", meta_subject)
        meta_doc = json.loads(meta_msg.data.decode("utf-8"))
        tampered_nuid = f"tamper{uuid4().hex[:16]}"
        tampered_bytes = b'{"service_name":"EVIL!!' + tamper_payload[23:]
        assert len(tampered_bytes) == len(tamper_payload)
        await admin_js.publish(f"$O.UA1_BLOBS.C.{tampered_nuid}", tampered_bytes)
        meta_doc["nuid"] = tampered_nuid
        await admin_js.publish(meta_subject, json.dumps(meta_doc).encode("utf-8"))

        bad_req = SecureCredentialCollectionRequest(
            credential_request_id="form_live_corrupt_1",
            parent_task_id=root_task_id,
            service_name="Tampered Target",
            credential_key="tampered_key",
            purpose="Should be refused on digest mismatch",
            flow="credential_collection",
            template_variant=CredentialTemplateVariant(
                template_id="tamper_v1",
                template={"service_name": "Tampered Target", "fields": []},
            ),
        )
        bad_body = build_credential_form_request_body(
            request=bad_req,
            root_task_id=root_task_id,
            delivery_ref=alice_ref,
            task_id=root_task_id,
            template_variant_blob=dict(blob_ref),
            require_delivery_ref=True,
        )
        signed_bad = sign_durable_frame(
            identity=trust_env["lead1_id"],
            kind="credential.form.request",
            team=TEAM,
            body=bad_body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=utc_now(),
            agent=LEAD_AGENT_ID,
            authority=auth,
        )
        await lead.nc.jetstream().publish(signed_bad.subject, signed_bad.frame_bytes, headers=signed_bad.headers)

        # Run the real gateway bridge and observe DeliveryRefused on the corrupted template_variant blob.
        refused: list[str] = []
        orig_handle_edge = gw_bridge.handle_edge_delivery

        async def _capture_handler(delivery: Any) -> ReplayStatus:
            try:
                return await orig_handle_edge(delivery)
            except DeliveryRefused as exc:
                refused.append(exc.reason)
                raise

        gw_bridge.handle_edge_delivery = _capture_handler  # type: ignore[method-assign]
        count_before = len(received_envelopes)
        stop_corrupt = asyncio.Event()
        gw_corrupt_task = asyncio.create_task(gw_bridge.run(gw_host, stop_corrupt))
        try:
            await _wait_until(lambda: len(refused) >= 1)
        finally:
            stop_corrupt.set()
            await asyncio.gather(gw_corrupt_task, return_exceptions=True)
        assert refused[0] == "task_unknown"
        assert len(received_envelopes) == count_before

        assert gateway.errors.empty() and lead.errors.empty() and services.errors.empty()


@pytest.mark.asyncio
async def test_live_operator_tool_setup_round_trip_and_lead_change_resend_to_replacement_lead(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A6: tool.setup.request/result (with step_id), same-partition lead-change resend of both
    credential.form.result and tool.setup.result inside NATS's 600-second duplicate window,
    and confirm_lead/set_lead kept-result delivery on real operator-mode NATS 2.15.3 (F15)."""

    assert part(LEAD_AGENT_ID) == part(LEAD2_AGENT_ID), (
        f"Expected {LEAD_AGENT_ID!r} and {LEAD2_AGENT_ID!r} to share a JetStream partition stream "
        f"to exercise NATS's per-stream 600s Nats-Msg-Id duplicate window"
    )

    now = utc_now()
    trust_env = _issue_live_forms_trust(tmp_path, now)
    person_by_ref = {ALICE_REF: ALICE_ID, BOB_REF: BOB_ID, ADMIN_REF: ADMIN_ID}

    lead2_perms = host_permissions(
        role_document("lead_host"),
        HostPlacement(
            "lead-host-2",
            (TEAM,),
            partitions={TEAM: (part(LEAD2_AGENT_ID),)},
            pools={TEAM: ()},
            edges={TEAM: ()},
            installation=INSTALLATION,
        ),
    )
    lead2_login = isolated_broker.account.user("lead-host-2", lead2_perms)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        gateway = await connect(stack, isolated_broker, "gateway")
        lead1 = await connect(stack, isolated_broker, "lead")
        lead2 = await connect(stack, isolated_broker, "lead-host-2", login=lead2_login)

        admin_js = admin.nc.jetstream()
        await create_topology(admin, [LEAD_AGENT_ID, LEAD2_AGENT_ID])
        await _add_edge_consumer(admin_js, team=TEAM, edge="web")

        gw_live = LiveHost(gateway.nc, trust_env["gw_id"], trust_env["make_store"]("gw-ts"), clock=utc_now)
        lead1_live = LiveHost(lead1.nc, trust_env["lead1_id"], trust_env["make_store"]("l1-ts"), clock=utc_now)
        lead2_live = LiveHost(lead2.nc, trust_env["lead2_id"], trust_env["make_store"]("l2-ts"), clock=utc_now)

        root_task_id = "task_live_setup_root_1"
        gw_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "gw_ts.db")))
        delivery_refs = DeliveryRefs(TEAM, b"live-setup-delivery-ref-key-0001")
        gw_repo, requests, projection, alice_ref = _seed_gateway_alice_request(
            gw_settings=gw_settings,
            delivery_refs=delivery_refs,
            manager_id=LEAD_AGENT_ID,
            root_task_id=root_task_id,
        )
        received_envelopes: list[MessageEnvelope] = []
        gw_bridge, manager_client = _make_gateway_bridge(
            tmp_path=tmp_path,
            name="setup",
            gw_live=gw_live,
            gw_id=trust_env["gw_id"],
            gw_nc=gateway.nc,
            gw_settings=gw_settings,
            requests=requests,
            projection=projection,
            manager_id=LEAD_AGENT_ID,
            received_envelopes=received_envelopes,
            person_id_resolver=person_by_ref.get,
        )
        # Real GatewayToolSetups + SecureResultPublisher wired to live gw_bridge to test
        # kept-result holding before confirm_lead and delivery on confirm_lead / set_lead.
        secure_publisher = SecureResultPublisher(
            settings=GatewayCredentialWorkflowSettings(
                team_id=TEAM,
                gateway_instance_name="live-gw",
                user_display_name="Alice",
                assistant_display_name="Assistant",
                response_route="live_gw_response",
                request_timezone="UTC",
            ),
            manager_client=manager_client,
            request_service=requests,
            protocol1_work=gw_bridge,
            logger=logging.getLogger("test.live.forms.setup.publisher"),
        )
        tool_setups = GatewayToolSetups(
            assistant_display_name="Assistant",
            poll_interval_seconds=lambda: 0.05,
            broker=SimpleNamespace(),  # type: ignore[arg-type]
            account_links=SimpleNamespace(),  # type: ignore[arg-type]
            sign_ins=SimpleNamespace(),  # type: ignore[arg-type]
            team_roles=lambda _person_id: (),
            publisher=secure_publisher,
            sessions=gw_repo,
            setups=gw_repo,
            request_service=requests,
            clock=SimpleNamespace(now_utc=utc_now),  # type: ignore[arg-type]
            team_id=TEAM,
            lead_from_records=lambda: manager_client.lead_from_records,
            logger=logging.getLogger("test.live.forms.setup.kept"),
        )

        lead1_forms: list[DecodedProtocol1CredentialFormResult] = []
        lead1_setups: list[DecodedProtocol1ToolSetupResult] = []
        lead1_bridge = _make_agent_bridge(
            tmp_path=tmp_path,
            name="lead1_ts",
            agent_id=LEAD_AGENT_ID,
            agent_id_obj=trust_env["lead1_id"],
            agent_nc=lead1.nc,
            form_results=lead1_forms,
            setup_results=lead1_setups,
        )

        lead2_forms: list[DecodedProtocol1CredentialFormResult] = []
        lead2_setups: list[DecodedProtocol1ToolSetupResult] = []
        lead2_bridge = _make_agent_bridge(
            tmp_path=tmp_path,
            name="lead2_ts",
            agent_id=LEAD2_AGENT_ID,
            agent_id_obj=trust_env["lead2_id"],
            agent_nc=lead2.nc,
            form_results=lead2_forms,
            setup_results=lead2_setups,
        )

        gw_host = SimpleNamespace(live=gw_live, identity=trust_env["gw_id"], nc=gateway.nc)
        lead1_host = SimpleNamespace(live=lead1_live, identity=trust_env["lead1_id"], nc=lead1.nc)
        lead2_host = SimpleNamespace(live=lead2_live, identity=trust_env["lead2_id"], nc=lead2.nc)

        stop = asyncio.Event()
        gw_task = asyncio.create_task(gw_bridge.run(gw_host, stop))
        lead1_task = asyncio.create_task(lead1_bridge.run(lead1_host, stop))
        lead2_task = asyncio.create_task(lead2_bridge.run(lead2_host, stop))

        try:
            auth = root_task_token(
                trust_env["gw_id"],
                team=TEAM,
                root_task_id=root_task_id,
                request_id="req_live_setup_1",
                person_ref=ALICE_REF,
                issued=utc_now(),
            )

            # 1. tool.setup.request (with step_id) -> gateway -> tool.setup.result -> lead1.
            setup_req = ToolSetupRequestV1(
                setup_request_id="setup_live_1",
                parent_task_id=root_task_id,
                tool_id="http:gitea",
                kind="external_step",
                owner="person",
                reason="Create a personal access token in Gitea.",
                step_id="create_token",
            )
            pub = await lead1_bridge.send_tool_setup_request(
                request=setup_req,
                reply_edge="web",
                delivery_ref=alice_ref,
                authority=auth,
                task_id=root_task_id,
                root_task_id=root_task_id,
            )
            assert pub.published is True
            await _wait_until(lambda: len(received_envelopes) == 1)
            decoded_req = received_envelopes[0].msg_content
            assert isinstance(decoded_req, ToolSetupRequestV1)
            assert decoded_req.setup_request_id == "setup_live_1"
            assert decoded_req.tool_id == "http:gitea"
            assert decoded_req.kind == "external_step"
            assert decoded_req.step_id == "create_token"

            setup_result = ToolSetupResultV1(
                setup_request_id="setup_live_1",
                status="completed",
                parent_task_id=root_task_id,
                tool_id="http:gitea",
                kind="external_step",
                owner="person",
                source="task_request",
                attempt=1,
                step_id="create_token",
            )
            send_l1_setup = await gw_bridge.send_tool_setup_result(
                GatewayToolSetupResultDispatch(manager_id=LEAD_AGENT_ID, result=setup_result)
            )
            assert send_l1_setup.published is True
            await _wait_until(lambda: len(lead1_setups) == 1)
            l1_setup_res = lead1_setups[0].envelope.msg_content
            assert isinstance(l1_setup_res, ToolSetupResultV1)
            assert l1_setup_res.setup_request_id == "setup_live_1"
            assert l1_setup_res.step_id == "create_token"

            # 2. Also send a credential.form.result to lead1, then IMMEDIATELY resend BOTH the exact
            #    same credential.form.result and tool.setup.result to replacement lead_2 within NATS's
            #    600-second Nats-Msg-Id duplicate window (#164).
            form_result = SecureCredentialCollectionResult(
                credential_request_id="form_lead_swap_1",
                status="credential_stored",
                credential_key="gitea_token",
                service_name="Gitea",
                parent_task_id=root_task_id,
            )
            send_l1_form = await gw_bridge.send_credential_form_result(
                GatewayCredentialFormResultDispatch(manager_id=LEAD_AGENT_ID, result=form_result)
            )
            assert send_l1_form.published is True
            await _wait_until(lambda: len(lead1_forms) == 1)

            # Resend to same-partition replacement lead (LEAD2_AGENT_ID): both leads share
            # UA1_PART_team_example~55, so different /audience/id produces distinct idempotency_key
            # and Nats-Msg-Id and real JetStream delivers BOTH resends inside the 600s window!
            send_l2_setup = await gw_bridge.send_tool_setup_result(
                GatewayToolSetupResultDispatch(manager_id=LEAD2_AGENT_ID, result=setup_result)
            )
            send_l2_form = await gw_bridge.send_credential_form_result(
                GatewayCredentialFormResultDispatch(manager_id=LEAD2_AGENT_ID, result=form_result)
            )
            assert send_l2_setup.published is True
            assert send_l2_form.published is True
            assert send_l2_setup.idempotency_key != send_l1_setup.idempotency_key
            assert send_l2_form.idempotency_key != send_l1_form.idempotency_key

            await _wait_until(lambda: len(lead2_setups) == 1 and len(lead2_forms) == 1)
            l2_setup_res = lead2_setups[0].envelope.msg_content
            l2_form_res = lead2_forms[0].envelope.msg_content
            assert isinstance(l2_setup_res, ToolSetupResultV1)
            assert isinstance(l2_form_res, SecureCredentialCollectionResult)
            assert l2_setup_res.setup_request_id == "setup_live_1"
            assert l2_setup_res.step_id == "create_token"
            assert l2_form_res.credential_request_id == "form_lead_swap_1"
            assert l2_form_res.status == "credential_stored"

            # 3. #164 kept-result parity via confirm_lead and set_lead:
            #    (a) Before lead_from_records is confirmed, a kept setup result waits (not published).
            assert manager_client.lead_from_records is False
            gw_repo.record_tool_setup(
                ToolSetupRecord(
                    setup_request_id="setup_kept_confirm_1",
                    parent_task_id=root_task_id,
                    person_id=ALICE_ID,
                    tool_id="http:gitea",
                    kind="external_step",
                    owner_kind="person",
                    session_key=ALICE_SESSION,
                    correlation_id="corr_alice_forms_1",
                    conversation_id="conv_alice_forms_1",
                    status=TOOL_SETUP_STATUS_WAITING,
                    created_at=utc_now().isoformat(),
                    step_id="confirm_step",
                )
            )
            kept_confirm_result = ToolSetupResultV1(
                setup_request_id="setup_kept_confirm_1",
                status="completed",
                parent_task_id=root_task_id,
                tool_id="http:gitea",
                kind="external_step",
                owner="person",
                source="task_request",
                attempt=1,
                step_id="confirm_step",
            )
            assert gw_repo.finish_tool_setup(
                "setup_kept_confirm_1",
                status="completed",
                result_json=kept_confirm_result.model_dump_json(),
            )
            blocked_pass = await tool_setups.resend_kept_results()
            assert blocked_pass.sent == 0
            assert gw_repo.get_tool_setup("setup_kept_confirm_1").result_state == "unsent"

            #    (b) confirm_lead unlocks delivery to LEAD_AGENT_ID over live JetStream.
            await manager_client.confirm_lead(LEAD_AGENT_ID, source="agent_records")
            assert manager_client.lead_from_records is True
            confirm_pass = await tool_setups.resend_kept_results()
            assert confirm_pass.sent == 1
            await _wait_until(lambda: len(lead1_setups) == 2)
            assert lead1_setups[1].envelope.msg_content.setup_request_id == "setup_kept_confirm_1"
            assert gw_repo.get_tool_setup("setup_kept_confirm_1").result_state == "sent"

            #    (c) A kept result queued while switching leads is delivered to LEAD2_AGENT_ID on set_lead.
            gw_repo.record_tool_setup(
                ToolSetupRecord(
                    setup_request_id="setup_kept_set_lead_2",
                    parent_task_id=root_task_id,
                    person_id=ALICE_ID,
                    tool_id="http:gitea",
                    kind="external_step",
                    owner_kind="person",
                    session_key=ALICE_SESSION,
                    correlation_id="corr_alice_forms_1",
                    conversation_id="conv_alice_forms_1",
                    status=TOOL_SETUP_STATUS_WAITING,
                    created_at=utc_now().isoformat(),
                    step_id="set_lead_step",
                )
            )
            kept_set_lead_result = ToolSetupResultV1(
                setup_request_id="setup_kept_set_lead_2",
                status="completed",
                parent_task_id=root_task_id,
                tool_id="http:gitea",
                kind="external_step",
                owner="person",
                source="task_request",
                attempt=1,
                step_id="set_lead_step",
            )
            assert gw_repo.finish_tool_setup(
                "setup_kept_set_lead_2",
                status="completed",
                result_json=kept_set_lead_result.model_dump_json(),
            )
            await manager_client.set_lead(LEAD2_AGENT_ID, source="agent_records")
            set_lead_pass = await tool_setups.resend_kept_results()
            assert set_lead_pass.sent == 1
            await _wait_until(lambda: len(lead2_setups) == 2)
            assert lead2_setups[1].envelope.msg_content.setup_request_id == "setup_kept_set_lead_2"
            assert gw_repo.get_tool_setup("setup_kept_set_lead_2").result_state == "sent"
        finally:
            await tool_setups.close()
            stop.set()
            await asyncio.gather(gw_task, lead1_task, lead2_task, return_exceptions=True)

        assert gateway.errors.empty() and lead1.errors.empty() and lead2.errors.empty()


@pytest.mark.asyncio
async def test_live_operator_worker_host_forgery_and_non_gateway_result_forgery_refused(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A6: worker_host cannot spoof lead/gateway subjects under NATS operator permissions,
    forged worker_host credential.form.request / tool.setup.request frames are refused with
    wrong_sender during protocol 1 verification and set aside in UA1_DLQ_<team>, and
    non-gateway credential.form.result / tool.setup.result frames are refused with wrong_sender
    on lead_host (bridge-level DeliveryRefused('not_holder') defense-in-depth is unit-tested)."""

    now = utc_now()
    trust_env = _issue_live_forms_trust(tmp_path, now)
    person_by_ref = {ALICE_REF: ALICE_ID, BOB_REF: BOB_ID, ADMIN_REF: ADMIN_ID}

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        gateway = await connect(stack, isolated_broker, "gateway")
        lead = await connect(stack, isolated_broker, "lead")
        worker = await connect(stack, isolated_broker, "worker")

        admin_js = admin.nc.jetstream()
        await create_topology(admin, [LEAD_AGENT_ID, WORKER_AGENT_ID])
        await _add_dlq_stream_and_consumer(admin_js, team=TEAM)
        await _add_edge_consumer(admin_js, team=TEAM, edge="web")

        gw_live = LiveHost(gateway.nc, trust_env["gw_id"], trust_env["make_store"]("gw-forg"), clock=utc_now)
        lead_live = LiveHost(lead.nc, trust_env["lead1_id"], trust_env["make_store"]("lead-forg"), clock=utc_now)

        root_task_id = "task_live_forgery_root_1"
        gw_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "gw_forg.db")))
        delivery_refs = DeliveryRefs(TEAM, b"live-forg-delivery-ref-key-00001")
        _gw_repo, requests, projection, alice_ref = _seed_gateway_alice_request(
            gw_settings=gw_settings,
            delivery_refs=delivery_refs,
            manager_id=LEAD_AGENT_ID,
            root_task_id=root_task_id,
        )
        received_envelopes: list[MessageEnvelope] = []
        gw_bridge, _manager_client = _make_gateway_bridge(
            tmp_path=tmp_path,
            name="forgery",
            gw_live=gw_live,
            gw_id=trust_env["gw_id"],
            gw_nc=gateway.nc,
            gw_settings=gw_settings,
            requests=requests,
            projection=projection,
            manager_id=LEAD_AGENT_ID,
            received_envelopes=received_envelopes,
            person_id_resolver=person_by_ref.get,
        )

        lead_forms: list[DecodedProtocol1CredentialFormResult] = []
        lead_setups: list[DecodedProtocol1ToolSetupResult] = []
        lead_bridge = _make_agent_bridge(
            tmp_path=tmp_path,
            name="lead_forgery",
            agent_id=LEAD_AGENT_ID,
            agent_id_obj=trust_env["lead1_id"],
            agent_nc=lead.nc,
            form_results=lead_forms,
            setup_results=lead_setups,
        )

        auth = root_task_token(
            trust_env["gw_id"],
            team=TEAM,
            root_task_id=root_task_id,
            request_id="req_live_forg_1",
            person_ref=ALICE_REF,
            issued=utc_now(),
        )

        # 1. NATS operator-mode permission layer blocks worker_host from spoofing lead-host-1
        #    on work.edge.web or spoofing gateway-1 on work.agent.lead.
        await worker.publish_refused(f"ua.v1.{TEAM}.lead-host-1.work.edge.web", b"{}")
        await worker.publish_refused(f"ua.v1.{TEAM}.gateway-1.work.agent.{LEAD_AGENT_ID}", b"{}")

        # 2. worker_host CAN publish under its own runtime name to work.edge.web, so
        #    protocol 1 receiver verification (verify_frame) MUST enforce senders=[lead_host]
        #    and refuse signed credential.form.request and tool.setup.request from worker-host-1
        #    with wrong_sender (set aside in UA1_DLQ_<team>) even with a valid worker cert,
        #    worker session, and valid root_task authority token.
        forged_form_body = build_credential_form_request_body(
            request=SecureCredentialCollectionRequest(
                credential_request_id="forged_form_1",
                parent_task_id=root_task_id,
                service_name="Bank",
                credential_key="bank_key",
                purpose="Forged form request",
            ),
            root_task_id=root_task_id,
            delivery_ref=alice_ref,
            task_id=root_task_id,
            require_delivery_ref=True,
        )
        forged_form_frame = sign_durable_frame(
            identity=trust_env["worker_id"],
            kind="credential.form.request",
            team=TEAM,
            body=forged_form_body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=utc_now(),
            agent=WORKER_AGENT_ID,
            authority=auth,
        )
        forged_setup_body = build_tool_setup_request_body(
            request=ToolSetupRequestV1(
                setup_request_id="forged_setup_1",
                parent_task_id=root_task_id,
                tool_id="cli:github",
                kind="sign_in",
                owner="person",
                reason="Forged setup request",
            ),
            root_task_id=root_task_id,
            delivery_ref=alice_ref,
            task_id=root_task_id,
            require_delivery_ref=True,
        )
        forged_setup_frame = sign_durable_frame(
            identity=trust_env["worker_id"],
            kind="tool.setup.request",
            team=TEAM,
            body=forged_setup_body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=utc_now(),
            agent=WORKER_AGENT_ID,
            authority=auth,
        )
        # Publish directly from the real worker operator-mode connection!
        worker_js = worker.nc.jetstream()
        await worker_js.publish(forged_form_frame.subject, forged_form_frame.frame_bytes, headers=forged_form_frame.headers)
        await worker_js.publish(forged_setup_frame.subject, forged_setup_frame.frame_bytes, headers=forged_setup_frame.headers)

        dlq_stream = dlq_stream_name(TEAM)
        dlq_notice_prefix = f"ua.v1.{TEAM}."

        async def _dlq_notice_reasons(runtime_prefix: str) -> list[str]:
            info = await admin_js.stream_info(dlq_stream)
            reasons: list[str] = []
            for seq in range(info.state.first_seq, info.state.last_seq + 1):
                try:
                    msg = await admin_js.get_msg(dlq_stream, seq=seq)
                except Exception:
                    continue
                if msg.subject.startswith(f"{dlq_notice_prefix}{runtime_prefix}.dlq.notice."):
                    doc = json.loads(msg.data.decode("utf-8"))
                    reasons.append(str(doc["body"]["reason"]))
            return reasons

        gw_host = SimpleNamespace(live=gw_live, identity=trust_env["gw_id"], nc=gateway.nc)
        stop_gw = asyncio.Event()
        gw_task = asyncio.create_task(gw_bridge.run(gw_host, stop_gw))
        try:
            gw_reasons: list[str] = []
            deadline = asyncio.get_running_loop().time() + 8.0
            while len(gw_reasons) < 2:
                if asyncio.get_running_loop().time() >= deadline:
                    raise AssertionError(f"Expected 2 gateway DLQ notices, got {gw_reasons}")
                gw_reasons = await _dlq_notice_reasons("gateway-1")
                await asyncio.sleep(0.05)
        finally:
            stop_gw.set()
            await asyncio.gather(gw_task, return_exceptions=True)
        assert gw_reasons == ["wrong_sender", "wrong_sender"]
        assert received_envelopes == []

        # 3. Lead-side sender-role check: worker_host publishes credential.form.result and
        #    tool.setup.result under its own runtime name directly to work.agent.lead, and
        #    verify_frame refuses BOTH with wrong_sender (set aside in UA1_DLQ_<team>).
        forged_form_result = sign_durable_frame(
            identity=trust_env["worker_id"],
            kind="credential.form.result",
            team=TEAM,
            body=build_credential_form_result_body(
                SecureCredentialCollectionResult(
                    credential_request_id="forged_form_res_1",
                    status="credential_stored",
                    credential_key="bank_key",
                    service_name="Bank",
                    parent_task_id=root_task_id,
                )
            ),
            audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": LEAD_AGENT_ID},
            issued_at=utc_now(),
            agent=WORKER_AGENT_ID,
        )
        forged_setup_result = sign_durable_frame(
            identity=trust_env["worker_id"],
            kind="tool.setup.result",
            team=TEAM,
            body=build_tool_setup_result_body(
                ToolSetupResultV1(
                    setup_request_id="forged_setup_res_1",
                    status="completed",
                    parent_task_id=root_task_id,
                    tool_id="cli:github",
                    kind="sign_in",
                    owner="person",
                    source="task_request",
                    attempt=1,
                )
            ),
            audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": LEAD_AGENT_ID},
            issued_at=utc_now(),
            agent=WORKER_AGENT_ID,
        )
        await worker_js.publish(
            forged_form_result.subject, forged_form_result.frame_bytes, headers=forged_form_result.headers
        )
        await worker_js.publish(
            forged_setup_result.subject, forged_setup_result.frame_bytes, headers=forged_setup_result.headers
        )

        lead_host = SimpleNamespace(live=lead_live, identity=trust_env["lead1_id"], nc=lead.nc)
        stop_lead = asyncio.Event()
        lead_task = asyncio.create_task(lead_bridge.run(lead_host, stop_lead))
        try:
            lead_reasons: list[str] = []
            deadline = asyncio.get_running_loop().time() + 8.0
            while len(lead_reasons) < 2:
                if asyncio.get_running_loop().time() >= deadline:
                    raise AssertionError(f"Expected 2 lead DLQ notices, got {lead_reasons}")
                lead_reasons = await _dlq_notice_reasons("lead-host-1")
                await asyncio.sleep(0.05)
        finally:
            stop_lead.set()
            await asyncio.gather(lead_task, return_exceptions=True)
        assert lead_reasons == ["wrong_sender", "wrong_sender"]
        assert lead_forms == []
        assert lead_setups == []

        assert gateway.errors.empty() and lead.errors.empty()


@pytest.mark.asyncio
async def test_live_operator_f9_person_departure_deletes_credential_form_and_tool_setup_dlq_copies(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A6 + F9 + F12 + F16: team.delete_person_data deletes set-aside credential.form.request,
    tool.setup.request, credential.form.result, and tool.setup.result raw copies in live
    UA1_DLQ_<team> strictly via body.delivery_ref (no ALICE_REF anywhere in the copies),
    deletes Alice's template_variant blob in live OBJ_UA1_BLOBS, and leaves Bob's copies
    and template_variant blob untouched."""

    now = utc_now()
    trust_env = _issue_live_forms_trust(tmp_path, now)
    access, people = _access_and_people(tmp_path, "live_f9_forms.db", now)
    delivery_refs = DeliveryRefs(TEAM, b"live-f9-forms-delivery-ref-key01")
    alice_ref = delivery_refs.ref(ALICE_SESSION)
    bob_ref = delivery_refs.ref(BOB_SESSION)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        gateway = await connect(stack, isolated_broker, "gateway")
        lead = await connect(stack, isolated_broker, "lead")
        services = await connect(stack, isolated_broker, "services")

        admin_js = admin.nc.jetstream()
        await create_topology(admin, [LEAD_AGENT_ID])
        dlq_stream = await _add_dlq_stream_and_consumer(admin_js, team=TEAM)
        await _add_blobs_bucket(admin_js)

        gw_live = LiveHost(gateway.nc, trust_env["gw_id"], trust_env["make_store"]("gw-f9"), clock=utc_now)
        lead_live = LiveHost(lead.nc, trust_env["lead1_id"], trust_env["make_store"]("lead-f9"), clock=utc_now)
        ts_live = LiveHost(services.nc, trust_env["ts_id"], trust_env["make_store"]("ts-f9"), clock=utc_now)

        ts_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "ts_f9.db")))
        blob_service = BlobService(
            repository=BlobIndexRepository(ts_settings),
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
        team_services = TeamServices(
            SimpleNamespace(open=_unused_session, renew=_unused_session, close=_unused_session),  # type: ignore[arg-type]
            families=(
                BlobOperations(blob_service, people, logging.getLogger("test.live.forms.f9.blobs")).family(),
                person_data_ops.family(),
            ),
        )
        svc_receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1")
        svc_sub = await ts_live.serve("svc.team", svc_receiver, team_services.handle)
        stack.push_async_callback(svc_sub.unsubscribe)

        # Upload Alice's and Bob's template_variant blobs into live OBJ_UA1_BLOBS while both are active.
        lead_blob_store = _make_client_blob_store(lead_live, lead.nc)
        gw_blob_store = _make_client_blob_store(gw_live, gateway.nc)
        alice_template = {
            "template_id": "tpl_alice_f9",
            "fields": [{"name": "username", "kind": "username", "visibility": "metadata_visible", "value": "alice"}],
        }
        bob_template = {
            "template_id": "tpl_bob_f9",
            "fields": [{"name": "username", "kind": "username", "visibility": "metadata_visible", "value": "bob"}],
        }
        alice_blob_ref = await encode_template_variant_blob(
            lead_blob_store,
            alice_template,
            owner=BlobOwner(request_id="req_f9_alice_blob_1", person_ref=ALICE_REF),
        )
        bob_blob_ref = await encode_template_variant_blob(
            lead_blob_store,
            bob_template,
            owner=BlobOwner(request_id="req_f9_bob_blob_1", person_ref=BOB_REF),
        )

        # Now depart Alice (REMOVED) before calling team.delete_person_data.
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

        # Use an unrelated person_ref in authority on the set-aside request copies so NONE of
        # Alice's 4 DLQ raw copies contain ALICE_REF — proving deletion happens strictly via
        # body.delivery_ref matching (F16 / EVA-2), including F12 result frames (authority=None).
        unrelated_auth = root_task_token(
            trust_env["gw_id"],
            team=TEAM,
            root_task_id="task_f9_alice_1",
            request_id="req_f9_alice_1",
            person_ref="p-unrelatedf900000000001",
            issued=now,
        )
        bob_auth = root_task_token(
            trust_env["gw_id"],
            team=TEAM,
            root_task_id="task_f9_bob_1",
            request_id="req_f9_bob_1",
            person_ref=BOB_REF,
            issued=now,
        )

        alice_form_bytes = sign_durable_frame(
            identity=trust_env["lead1_id"],
            kind="credential.form.request",
            team=TEAM,
            body=build_credential_form_request_body(
                request=SecureCredentialCollectionRequest(
                    credential_request_id="f9_alice_form_1",
                    parent_task_id="task_f9_alice_1",
                    service_name="GitHub",
                    credential_key="gh_alice",
                    purpose="Alice form",
                ),
                root_task_id="task_f9_alice_1",
                delivery_ref=alice_ref,
                task_id="task_f9_alice_1",
                require_delivery_ref=True,
            ),
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=now,
            agent=LEAD_AGENT_ID,
            authority=unrelated_auth,
        ).frame_bytes

        alice_setup_bytes = sign_durable_frame(
            identity=trust_env["lead1_id"],
            kind="tool.setup.request",
            team=TEAM,
            body=build_tool_setup_request_body(
                request=ToolSetupRequestV1(
                    setup_request_id="f9_alice_setup_1",
                    parent_task_id="task_f9_alice_1",
                    tool_id="cli:github",
                    kind="sign_in",
                    owner="person",
                    reason="Alice setup",
                ),
                root_task_id="task_f9_alice_1",
                delivery_ref=alice_ref,
                task_id="task_f9_alice_1",
                require_delivery_ref=True,
            ),
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=now,
            agent=LEAD_AGENT_ID,
            authority=unrelated_auth,
        ).frame_bytes

        alice_form_result_bytes = sign_durable_frame(
            identity=trust_env["gw_id"],
            kind="credential.form.result",
            team=TEAM,
            body=build_credential_form_result_body(
                SecureCredentialCollectionResult(
                    credential_request_id="f9_alice_form_res_1",
                    status="credential_stored",
                    credential_key="gh_alice",
                    service_name="GitHub",
                    parent_task_id="task_f9_alice_1",
                ),
                delivery_ref=alice_ref,
            ),
            audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": LEAD_AGENT_ID},
            issued_at=now,
        ).frame_bytes

        alice_setup_result_bytes = sign_durable_frame(
            identity=trust_env["gw_id"],
            kind="tool.setup.result",
            team=TEAM,
            body=build_tool_setup_result_body(
                ToolSetupResultV1(
                    setup_request_id="f9_alice_setup_res_1",
                    status="completed",
                    parent_task_id="task_f9_alice_1",
                    tool_id="cli:github",
                    kind="sign_in",
                    owner="person",
                    source="task_request",
                    attempt=1,
                    account_label="alice@example.com",
                ),
                delivery_ref=alice_ref,
            ),
            audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": LEAD_AGENT_ID},
            issued_at=now,
        ).frame_bytes

        for alice_payload in (
            alice_form_bytes,
            alice_setup_bytes,
            alice_form_result_bytes,
            alice_setup_result_bytes,
        ):
            assert ALICE_REF.encode("utf-8") not in alice_payload

        bob_form_bytes = sign_durable_frame(
            identity=trust_env["lead1_id"],
            kind="credential.form.request",
            team=TEAM,
            body=build_credential_form_request_body(
                request=SecureCredentialCollectionRequest(
                    credential_request_id="f9_bob_form_1",
                    parent_task_id="task_f9_bob_1",
                    service_name="GitHub",
                    credential_key="gh_bob",
                    purpose="Bob form",
                ),
                root_task_id="task_f9_bob_1",
                delivery_ref=bob_ref,
                task_id="task_f9_bob_1",
                require_delivery_ref=True,
            ),
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=now,
            agent=LEAD_AGENT_ID,
            authority=bob_auth,
        ).frame_bytes

        bob_form_result_bytes = sign_durable_frame(
            identity=trust_env["gw_id"],
            kind="credential.form.result",
            team=TEAM,
            body=build_credential_form_result_body(
                SecureCredentialCollectionResult(
                    credential_request_id="f9_bob_form_res_1",
                    status="credential_stored",
                    credential_key="gh_bob",
                    service_name="GitHub",
                    parent_task_id="task_f9_bob_1",
                ),
                delivery_ref=bob_ref,
            ),
            audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": LEAD_AGENT_ID},
            issued_at=now,
        ).frame_bytes

        setter = DeadLetterSetter(ts_live)
        for idx, payload in enumerate(
            (
                alice_form_bytes,
                alice_setup_bytes,
                alice_form_result_bytes,
                alice_setup_result_bytes,
                bob_form_bytes,
                bob_form_result_bytes,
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

        admin_auth = command_token(
            trust_env["gw_id"],
            team=TEAM,
            person_ref=ADMIN_REF,
            command_id="req_f9_del_alice_forms_1",
            issued=utc_now(),
        )
        reply = await gw_live.request(
            "team.delete_person_data",
            {
                "request_id": "req_f9_del_alice_forms_1",
                "person": ALICE_REF,
                "delivery_refs": [alice_ref],
            },
            {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
            team=TEAM,
            authority=admin_auth,
            timeout=10.0,
        )
        assert reply.body.outcome == "ok"
        assert reply.body.dlq_copies_deleted == 4
        assert reply.body.dlq_copies_kept == 2
        assert reply.body.blobs_deleted == 1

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
        assert remaining_raw_bodies == [bob_form_bytes, bob_form_result_bytes]

        # Alice's template_variant blob is gone from live OBJ_UA1_BLOBS while Bob's still decodes cleanly.
        with pytest.raises((BlobNotFound, BlobDeleted)):
            await decode_template_variant_blob(gw_blob_store, alice_blob_ref)
        assert await decode_template_variant_blob(gw_blob_store, bob_blob_ref) == bob_template

        assert gateway.errors.empty() and lead.errors.empty() and services.errors.empty()

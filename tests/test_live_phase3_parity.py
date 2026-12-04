"""Live operator-mode NATS 2.15.3 parity and wire-tap verification suite (Phase 3 Step 12).

Covers architecture plan 13C.10 Verification and Appendix A end-to-end against real isolated
``nats-server`` v2.15.3 processes running strictly in operator mode with per-process scoped user
JWTs:

1. **Wire-tap privacy & legacy-absence audit** across realistic end-to-end protocol 1 flows:
   - chat request with ``UA1_BLOBS`` attachment -> ``task.question`` -> ``task.answer`` ->
     ``person.notify`` -> ``task.result`` -> ``delivery.receipt``;
   - credential form (``credential.form.request`` with ``UA1_BLOBS`` ``template_variant`` ->
     ``credential.form.result``) and tool setup (``tool.setup.request`` -> ``tool.setup.result``);
   - worker-pool delegation (Decision 43 no-authority pool primary + ``work.team`` copy) ->
     ``task.claimed`` -> ``custody.confirmed`` -> voluntary ``task.handback`` + lead
     ``body.reassignment`` redispatch;
   - separate delegated task exercising gateway ``tasks.steer`` (``task.steer``), gone-holder
     ``custody.decide`` takeover (``custody.moved`` + ``custody.confirmed(reassigned)``), and
     gateway ``tasks.cancel`` (``task.stop``);
   - gateway ``access.resolved`` (``access_request`` authority token) -> ``team_services`` ->
     ``access.decision`` on the waiting holder's control queue.
   Installs a real read-only NATS JWT v2 observer (``pub: {"deny": [">"]}``, ``sub: {"allow": [">"]}``),
   verifies NATS rejects a probe publish from it, logs message counts and byte totals, scans raw
   bytes of all non-``$JS`` traffic (including ``$O.UA1_BLOBS.*`` chunks) plus real rendered
   agent-side prompt context for zero leaks of planted raw chat ID, phone number, handle,
   ``session_key``, or ``thread_id``, asserts zero legacy ``MessageEnvelope`` / ``<P>_WORK`` /
   ``<P>_DEAD_LETTER`` / ``.operational`` frames, and asserts every non-JetStream subject carries
   a signed protocol 1 frame under ``PROTOCOL``.

2. **0.9 upgrade fixture end-to-end & idempotent second start** under live operator-mode
   NATS 2.15.3: starts from ``tests/fixtures/upgrade/0.9-sqlite.sql`` seeded with a waiting task
   snapshot, deferred messages with attachment context, handback, vouched schedules with saved
   contexts and permits, and gateway deliveries plus pre-0.10 bundled ``jetstream/$G`` streams
   (``AGENTS_WORK`` with queued 0.9 messages and ``AGENTS_DEAD_LETTER``) and retired
   ``auth/credentials.json``; verifies ``check_ids_before_upgrade``, operator-mode switch,
   ``upgrade_authority_tokens``, ``upgrade_gateway_work`` (draining ``$G`` into
   ``UA1_DLQ_<team>`` with administrator Access Inbox notices and deleting ``$G``), and proves a
   second start changes nothing.

3. **500,000-character Knowledge page round-trip through ``UA1_BLOBS``** under live
   operator-mode NATS 2.15.3 with real per-process scoped user JWTs for ``InstallationAuthority``,
   ``team_services``, and ``UserGateway``.

4. **Measured real production operator-mode user JWT byte size** at max session limit + 96
   partitions + 10 worker pools (``lead_host``, ``worker_host``, ``team_services``, and
   ``gateway`` at max teams with 3 edges each) verified against both ``max_credential_bytes``
   (64 KB = 65,536 bytes) and the wrapped NATS ``CONNECT`` line against
   ``contract_server_settings().max_control_line`` (69,632 bytes) on live operator-mode
   NATS 2.15.3.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
import socket
import sqlite3
import subprocess
import time
from collections import Counter
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional

import nats
import pytest

from access_catalog.catalog import load_catalog
from access_control.authority_verifier import AuthorityTokenVerifier, set_process_verifier, use_process_verifier
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService
from access_control.entities import (
    AGENT_ROLE_TEAM_LEAD,
    AGENT_ROLE_WORKER,
    AgentPrincipal,
    PersonPrincipal,
    agent_role_resolver,
)
from access_control.folders import clear_spelling_cache
from access_control.inbox import StoredAccessInbox
from access_control.ownership import request_context_id
from access_control.people_directory import PeopleDirectory
from access_control.requests import AccessRequests
from access_control.task_identity import resolve_task_identity
from assistant_gateway.access_inbox import GatewayAccessInbox, GatewayAccessInboxSettings
from assistant_gateway.access_setup import MembershipRoles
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
from assistant_gateway.application.route_context import GatewayRouteContextV1
from assistant_gateway.attachments import stage_verified_blob_attachment
from assistant_gateway.config import GatewayInstanceConfig
from assistant_gateway.domain.protocol1_ports import (
    GatewayCredentialFormResultDispatch,
    GatewayDeliveryReceiptDispatch,
    GatewayTaskAnswerDispatch,
    GatewayTaskRequestDispatch,
    GatewayToolSetupResultDispatch,
)
from assistant_gateway.domain.request_state import (
    REQUEST_KIND_INTERACTIVE,
    RUN_STATE_RUNNING,
)
from assistant_gateway.gateway import UserGateway
from assistant_gateway.message_host import GATEWAY_RUNTIME, gateway_profile
from assistant_gateway.nats_manager_runtime import NatsGatewayManagerRuntime
from assistant_gateway.protocol1_work import GatewayProtocol1WorkBridge
from assistant_gateway.store import GatewayStateStore
from custom_agents.conversation_store import ConversationStore
from custom_agents.prompt_context_sanitization import render_current_request_context
from custom_agents.protocol1_control_work import (
    DecodedAccessDecision,
    DecodedTaskSteer,
    DecodedTaskStop,
)
from custom_agents.protocol1_custody_runtime import Protocol1CustodyCoordinator
from custom_agents.protocol1_work import (
    DecodedProtocol1TaskAnswer,
    DecodedProtocol1TaskRequest,
    create_agent_protocol1_work_bridge,
)
from custom_agents.request_prompt_context import (
    build_request_conversation_context,
    build_request_time_context,
)
from tests.broker_access_support import forget_task_context_keys
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessReviewChoice,
    PersonStanding,
    TargetKind,
    TargetRefV1,
    TeamPersonV1,
)
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.control_v1 import KnowledgeCommandAction, KnowledgeCommandPayload
from custom_messages.contracts.credentials_v1 import (
    CredentialTemplateVariant,
    SecureCredentialCollectionRequest,
    SecureCredentialCollectionResult,
    SecureCredentialFieldSpec,
    ToolSetupRequestV1,
    ToolSetupResultV1,
)
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.redispatch_v1 import TaskRedispatchNoticeV1
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import RuntimeSnapshotV3
from custom_messages.contracts.task_v1 import Task, TaskQuery
from custom_messages.enums import MessageMetaType, RequesterType, TaskQueryReason
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.kinds import PROTOCOL
from custom_messages.wire.partitions import account_mappings, agent_partition, every_partition
from custom_messages.wire.permissions import HostPlacement, host_permissions
from custom_messages.wire.queues import (
    QueueLimits,
)
from custom_messages.wire.frame import Receiver, verify_authority_token
from custom_messages.wire.models import AuthorityToken, AuthorityTokenBoundToRootTask
from custom_transport.nats_adapter import NatsJwtCredentialSource, NatsTransportAdapter, NatsTransportConfig
from custom_transport.protocol1.authority_tokens import command_binding_id, command_token
from custom_transport.protocol1.blobs import BlobOwner
from custom_transport.protocol1.delivery_refs import DeliveryRefs, ensure_delivery_ref_key
from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox
from custom_transport.protocol1.host_keys import ensure_authority_keys, load_host_keys
from custom_transport.protocol1.host_runtime import TEAM_SERVICES_RUNTIME, MessageHost
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.ids import new_message_id
from custom_transport.protocol1.joining import AUTHORITY_RUNTIME
from custom_transport.protocol1.knowledge_blobs import ClientBlobStore
from custom_transport.protocol1.live import LiveHost, utc_now
from custom_transport.protocol1.nats_jwt import NatsSigningKey, encode_user_jwt
from custom_transport.protocol1.nats_operator import (
    AUTHORITY_SYS_RUNTIME,
    ensure_bundled_nats_operator_keys,
    sign_authority_user_jwt,
    sign_system_user_jwt,
)
from custom_transport.protocol1.state_records import StateRecords
from docker import message_hosts
from docker.nats_service import (
    BUNDLED_NATS_STORE_DIR_ENV,
    contract_server_settings,
    write_local_nats_server_config,
)
from installation_authority.revocation import AccountBaseClaims, OperatorModeRevoker
from installation_authority.service import InstallationAuthority
from instance_upgrades.authority_tokens import (
    authority_tokens_upgrade_done,
    upgrade_authority_tokens,
)
from instance_upgrades.gateway_work import (
    legacy_dead_letter_stream_name,
    legacy_work_stream_name,
    upgrade_gateway_work,
)
from instance_upgrades.protocol1_ids import check_ids_before_upgrade
from runtime_settings.instance_layout import InstanceLayout
from runtime_settings.transport import QueueSettings
from storage.access_repository import AccessRepository
from storage.blob_index_repository import BlobIndexRepository
from storage.change_ledger import RequestState
from storage.config import SqliteStorageSettings, StorageSettings
from storage.gateway_state_repository import create_gateway_state_repository
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus
from storage.runtime_snapshot_layout import canonical_json, payload_digest
from storage.runtime_state_repository import create_runtime_state_repository
from storage.team_custody_repository import TeamCustodyRepository
from team_services.access_decisions import TeamAccessDecisionService
from team_services.blobs import BlobOperations, BlobService
from team_services.custody import CLOCK_SKEW_SECONDS, CONNECTED_CUSTODY_WINDOW_SECONDS, TeamCustodyService
from team_services.custody_operations import CustodyOperations
from team_services.person_steering import PersonSteeringService
from team_services.process import serve_team, team_operations, team_services_profile
from team_services.stream_withdrawal import StreamWithdrawalService
from team_services.tasks import TaskOperations, TeamTaskStopper
from team_services.team_view import TeamViewTaskWriter
from team_services.work_inbox import TeamWorkInbox
from tests.access_workflow_support import BINARY, needs_cedar
from tests.test_authority_token_upgrade import (
    _Legacy09Signer,
    _init_09_sqlite,
    _legacy_person_row,
    _schedule_dict,
    _task_record_dict,
)
from tests.test_live_delegation_custody import (
    ADMIN_ID,
    ADMIN_REF,
    ALICE_ID,
    ALICE_REF,
    LEAD_AGENT_ID,
    POOL_TYPE,
    WORKER1_AGENT_ID,
    WORKER2_AGENT_ID,
    _admit_into_tm,
    _connect_worker2,
    _issue_live_trust,
    _make_task_manager,
    _run_in_stack,
    _seed_people,
    _wait_until,
)
from tests import message_contract_support as fixtures
from tests.test_live_message_contract import (
    COUNT,
    INSTALLATION,
    TEAM,
    TRANSPORT,
    connect,
    consumer_config,
    consumer_name,
    consumer_stream,
    isolated_broker,  # noqa: F401 - pytest fixture
    role_document,
    stream_config,
    POOL_STREAM,
    PARTITION_STREAM,
)
from tests.test_live_step7b_stops_handbacks import (
    _MutableClock,
    _provision_step7b_topology,
    _write_live_host_record,
)
from tests.test_live_step9_access_decisions import _IdentityStore
from tests.test_nats_operator_auth_and_rotation import _stop_proc, needs_nats_server

logger = logging.getLogger(__name__)
pytestmark = [pytest.mark.integration, pytest.mark.live, pytest.mark.nats, needs_nats_server]

# Synthetic sensitive channel identifiers planted ONLY on the gateway side.
# Zero occurrences may ever cross into agent-side frames, $O.UA1_BLOBS chunks, or agent prompts.
PLANTED_RAW_CHAT_ID = "tg_chat_900100200"
PLANTED_RAW_PHONE = "+15550199887"
PLANTED_RAW_HANDLE = "@synthetic_handle_01"
PLANTED_RAW_SESSION_KEY = f"telegram:{PLANTED_RAW_CHAT_ID}"
PLANTED_RAW_THREAD_ID = "thr_synthetic_778899"
PLANTED_IDENTIFIERS: tuple[str, ...] = (
    PLANTED_RAW_CHAT_ID,
    PLANTED_RAW_PHONE,
    PLANTED_RAW_HANDLE,
    PLANTED_RAW_SESSION_KEY,
    PLANTED_RAW_THREAD_ID,
)

LEGACY_RAW_TOKENS: tuple[bytes, ...] = (
    b"MessageEnvelope",
    b'"msg_header"',
    b'"msg_meta"',
    b'"msg_content"',
    b"AccessRequestResolvedV1",
    b"WorkerTaskHandbackV1",
)

JETSTREAM_SYSTEM_PREFIXES: tuple[str, ...] = (
    "$JS.API.",
    "$JS.ACK.",
    "$JS.EVENT.",
    "$KV.",
    "$O.",
    "_INBOX.",
)

# Cleanup guard: some live tests touch state/retention_run_manager.json under repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _cleanup_retention_state() -> Any:
    yield
    retention = _REPO_ROOT / "state" / "retention_run_manager.json"
    if retention.exists():
        retention.unlink()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def _wait_tcp(port: int, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            _reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.close()
            await writer.wait_closed()
            return
        except OSError:
            await asyncio.sleep(0.05)
    raise TimeoutError(f"nats-server did not open port {port}")


def _queue_limits_for(partitions: int) -> QueueLimits:
    queues = QueueSettings(partitions=partitions)
    return QueueLimits(
        max_bytes=queues.max_bytes.model_dump(),
        max_messages_per_subject=queues.max_messages_per_subject,
        replicas=1,
    )


class _SimpleIdGen:
    def __init__(self) -> None:
        self._n = 0

    def new_correlation_id(self) -> str:
        self._n += 1
        return f"corr_parity_{self._n}"

    def new_local_correlation_id(self) -> str:
        self._n += 1
        return f"local_corr_parity_{self._n}"

    def new_scheduled_job_id(self) -> str:
        self._n += 1
        return f"sched_parity_{self._n}"

    def new_session_key(self) -> str:
        self._n += 1
        return f"sess_parity_{self._n}"

    def new_conversation_id(self) -> str:
        self._n += 1
        return f"conv_parity_{self._n}"

    def new_transcript_message_id(self) -> str:
        self._n += 1
        return f"msg_parity_{self._n}"

    def new_transcript_attachment_id(self) -> str:
        self._n += 1
        return f"att_parity_{self._n}"


@dataclass
class _CapturedFrame:
    subject: str
    size_bytes: int
    raw: bytes


@dataclass
class _WireTap:
    """Wildcard wire-tap observer recording counts, bytes, PII leaks, and legacy violations."""

    captured: list[_CapturedFrame] = field(default_factory=list)
    kind_counts: Counter[str] = field(default_factory=Counter)
    kind_bytes: Counter[str] = field(default_factory=Counter)
    pool_authority_leaks: list[str] = field(default_factory=list)
    unsigned_or_bad_protocol: list[str] = field(default_factory=list)
    non_system_unexpected_subjects: list[str] = field(default_factory=list)
    pii_leaks: list[tuple[str, str]] = field(default_factory=list)
    legacy_hits: list[tuple[str, str]] = field(default_factory=list)

    def record(self, subject: str, raw: bytes) -> None:
        self.captured.append(_CapturedFrame(subject=subject, size_bytes=len(raw), raw=raw))

        # Check legacy subject patterns on EVERY subject observed on the broker.
        if (
            ".operational" in subject
            or "_WORK" in subject
            and not subject.startswith(("$JS.API.", "$JS.ACK.", "$JS.EVENT."))
            and not subject.startswith("ua.v1.")
            or "_DEAD_LETTER" in subject
            or subject.startswith("agents.work.")
        ):
            self.legacy_hits.append((subject, "legacy_subject"))

        # Check legacy payload markers on every non-$JS.API/ACK/EVENT message.
        if not subject.startswith(("$JS.API.", "$JS.ACK.", "$JS.EVENT.")):
            for token in LEGACY_RAW_TOKENS:
                if token in raw:
                    self.legacy_hits.append((subject, token.decode("utf-8", errors="replace")))

        # Scan raw bytes AND subject string of all non-$JS traffic plus $O.UA1_BLOBS.* chunks for planted PII.
        if not subject.startswith(("$JS.API.", "$JS.ACK.", "$JS.EVENT.")):
            subject_bytes = subject.encode("utf-8")
            for planted in PLANTED_IDENTIFIERS:
                planted_bytes = planted.encode("utf-8")
                if planted_bytes in raw or planted_bytes in subject_bytes:
                    self.pii_leaks.append((subject, planted))

        # Enforce explicit JetStream system subject allowlist vs protocol 1 signed frames.
        if subject.startswith("ua.v1."):
            self._inspect_protocol1_frame(subject, raw)
        elif subject.startswith("_INBOX."):
            # Reply inboxes carry either JetStream API replies or protocol 1 replies.
            self._inspect_inbox_reply(subject, raw)
        elif not subject.startswith(JETSTREAM_SYSTEM_PREFIXES):
            self.non_system_unexpected_subjects.append(subject)

    def _inspect_protocol1_frame(self, subject: str, raw: bytes) -> None:
        try:
            doc = json.loads(raw.decode("utf-8"))
        except Exception:
            self.unsigned_or_bad_protocol.append(f"{subject}: non-JSON")
            return
        if not isinstance(doc, dict):
            self.unsigned_or_bad_protocol.append(f"{subject}: non-dict")
            return
        if doc.get("protocol") != PROTOCOL or not doc.get("signature"):
            self.unsigned_or_bad_protocol.append(
                f"{subject}: protocol={doc.get('protocol')!r} sig={bool(doc.get('signature'))}"
            )
            return
        kind = str(doc.get("kind") or "unknown")
        self.kind_counts[kind] += 1
        self.kind_bytes[kind] += len(raw)
        if ".work.pool." in subject and "authority" in doc:
            self.pool_authority_leaks.append(subject)

    def _inspect_inbox_reply(self, subject: str, raw: bytes) -> None:
        if not raw:
            return
        try:
            doc = json.loads(raw.decode("utf-8"))
        except Exception:
            return
        if not isinstance(doc, dict):
            return
        # JetStream API replies carry "type": "io.nats.jetstream.api..." or consumer/stream info fields.
        if str(doc.get("type") or "").startswith("io.nats.jetstream."):
            return
        if any(k in doc for k in ("stream_name", "config", "state", "delivered", "ack_floor", "message", "error")):
            return
        if "protocol" in doc or "kind" in doc:
            if doc.get("protocol") != PROTOCOL or not doc.get("signature"):
                self.unsigned_or_bad_protocol.append(
                    f"{subject}: reply protocol={doc.get('protocol')!r} sig={bool(doc.get('signature'))}"
                )
            else:
                kind = str(doc.get("kind") or "reply")
                self.kind_counts[kind] += 1
                self.kind_bytes[kind] += len(raw)

    @property
    def total_bytes(self) -> int:
        return sum(frame.size_bytes for frame in self.captured)


async def _connect_readonly_wiretap(
    stack: AsyncExitStack,
    nats_url: str,
    *,
    signing_key: NatsSigningKey,
    account_public_key: str,
) -> tuple[Any, _WireTap]:
    """Connect a read-only wire-tap observer using real NATS JWT v2 pub.deny=['>'] (C03)."""

    obs_key = NatsSigningKey.generate("user")
    obs_jwt = encode_user_jwt(
        signing_key,
        account_public_key,
        obs_key.public_key,
        "wiretap-observer",
        {"publish": [], "subscribe": [">"]},
    )
    errors: asyncio.Queue[Exception] = asyncio.Queue()
    source = NatsJwtCredentialSource(obs_jwt, obs_key)
    nc = await nats.connect(
        nats_url,
        name="parity-wiretap-observer",
        user_jwt_cb=source.user_jwt_cb,
        signature_cb=source.signature_cb,
        error_cb=errors.put,
        allow_reconnect=False,
        connect_timeout=5,
    )
    stack.push_async_callback(nc.close)

    # C03 proof: NATS JWT v2 rejects any publish from the read-only observer.
    await nc.publish(f"ua.v1.{TEAM}.wiretap.probe", b"{}")
    await nc.flush(timeout=5)
    err = await asyncio.wait_for(errors.get(), timeout=3.0)
    assert "permissions violation" in str(err).lower(), f"Expected read-only observer publish denial, got {err!r}"

    tap = _WireTap()

    async def _on_msg(msg: Any) -> None:
        tap.record(str(msg.subject), bytes(msg.data or b""))

    sub = await nc.subscribe(">", cb=_on_msg)
    await nc.flush(timeout=5)
    stack.push_async_callback(sub.unsubscribe)
    return nc, tap


# ---------------------------------------------------------------------------
# Test 1: Wire-tap privacy & legacy-absence audit across protocol 1 flows
# ---------------------------------------------------------------------------


@needs_cedar
@pytest.mark.asyncio
async def test_live_operator_wiretap_privacy_and_legacy_absence_across_protocol1_flows(
    tmp_path: Path,
    isolated_broker: Any,  # noqa: F811 - pytest fixture
) -> None:
    """A2(a) + C03 + C05: live wire-tap privacy, blob-chunk scan, rendered prompt scan, and legacy absence."""

    clear_spelling_cache()
    clock = _MutableClock(utc_now())
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "manager.db")))
    gw_storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "gateway.db")))
    _seed_people(storage, clock())

    # Mint a production NatsSigningKey wrapping the isolated_broker account signing key for C03 observer JWT.
    account = isolated_broker.account
    signing_nkey = NatsSigningKey.from_private_key("account", account.signing.private)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        await _provision_step7b_topology(
            admin,
            agents=(LEAD_AGENT_ID, WORKER1_AGENT_ID, WORKER2_AGENT_ID),
            pools=(POOL_TYPE,),
            with_blobs=True,
            with_state_buckets=True,
        )

        # Install the read-only wire-tap observer BEFORE issuing any protocol 1 flow traffic.
        _obs_nc, tap = await _connect_readonly_wiretap(
            stack,
            isolated_broker.url,
            signing_key=signing_nkey,
            account_public_key=account.account.public,
        )

        # Issue real operator-mode scoped JWTs + trust records for gateway, team_services, lead, and 2 workers.
        trust_env = _issue_live_trust(tmp_path / "trust", clock())
        gw_conn = await connect(stack, isolated_broker, "gateway")
        lead_conn = await connect(stack, isolated_broker, "lead")
        worker1_conn = await connect(stack, isolated_broker, "worker")
        worker2_conn = await _connect_worker2(stack, isolated_broker)
        services_conn = await connect(stack, isolated_broker, "services")

        gw_nc = gw_conn.nc
        lead_nc = lead_conn.nc
        worker1_nc = worker1_conn.nc
        worker2_nc = worker2_conn.nc
        services_nc = services_conn.nc

        gw_id: HostIdentity = trust_env["gw_id"]
        lead_id: HostIdentity = trust_env["lead_id"]
        worker1_id: HostIdentity = trust_env["worker1_id"]
        worker2_id: HostIdentity = trust_env["worker2_id"]
        ts_id: HostIdentity = trust_env["ts_id"]
        gw_trust = trust_env["make_store"]("gw")
        lead_trust = trust_env["make_store"]("lead")
        worker1_trust = trust_env["make_store"]("w1")
        worker2_trust = trust_env["make_store"]("w2")
        ts_trust = trust_env["make_store"]("ts")

        gw_live = LiveHost(gw_nc, gw_id, gw_trust, clock=clock)
        lead_live = LiveHost(lead_nc, lead_id, lead_trust, clock=clock)
        ts_live = LiveHost(services_nc, ts_id, ts_trust, clock=clock)
        worker1_live = LiveHost(worker1_nc, worker1_id, worker1_trust, clock=clock)
        worker2_live = LiveHost(worker2_nc, worker2_id, worker2_trust, clock=clock)

        # -- Team Services stack (blobs, custody, custody.decide, tasks.steer/cancel, access.decisions, work inbox) --
        access_repo = AccessRepository(storage)
        people = PeopleDirectory(access_repo, team_id=TEAM)
        ts_records = StateRecords.on_connection(services_nc, lambda: ts_id, ts_trust)
        custody_repo = TeamCustodyRepository(storage)
        team_view_writer = TeamViewTaskWriter(
            team_id=TEAM,
            records_fn=lambda: ts_records,
            repository=custody_repo,
            clock=clock,
        )
        ts_outbox_repo = Protocol1DurableOutboxRepository(storage)
        ts_outbox = Protocol1DurableOutbox(
            repository=ts_outbox_repo,
            js=services_nc.jetstream(),
            owner_scope=f"team_services:{TEAM}",
            identity_provider=lambda: ts_id,
            clock=clock,
            partitions=COUNT,
        )
        ts_replay_ledger = Protocol1ReplayLedger(storage, receiver_scope=f"team_services:{TEAM}")
        conversations = ConversationStore(
            str(tmp_path / "ts_conv.db"),
            artifacts_dir=tmp_path / "ts_artifacts",
            storage_settings=storage,
        )
        blob_service = BlobService(
            repository=BlobIndexRepository(storage),
            people=people,
            js=services_nc.jetstream(),
            team_id=TEAM,
            clock=clock,
        )
        blob_ops = BlobOperations(blob_service, people)
        stream_withdrawal = StreamWithdrawalService(
            team_id=TEAM,
            nc_fn=lambda: services_nc,
            partition_count_fn=lambda: COUNT,
        )
        custody_service = TeamCustodyService(
            team_id=TEAM,
            repository=custody_repo,
            team_view=team_view_writer,
            outbox_fn=lambda: ts_outbox,
            installation_fn=lambda: INSTALLATION,
            blobs=blob_service,
            people=people,
            stream_withdrawal=stream_withdrawal,
            clock=clock,
        )
        custody_ops = CustodyOperations(
            team_id=TEAM,
            custody_service=custody_service,
            people=people,
            records_fn=lambda: ts_records,
            trust_fn=lambda: ts_trust,
            clock=clock,
        )
        steering_service = PersonSteeringService(
            team_id=TEAM,
            repository=custody_repo,
            outbox_fn=lambda: ts_outbox,
            installation_fn=lambda: INSTALLATION,
            clock=clock,
        )
        task_stopper = TeamTaskStopper(
            team_id=TEAM,
            custody_repository=custody_repo,
            custody_service=custody_service,
            people=people,
            clock=clock,
        )
        task_ops = TaskOperations(
            team_id=TEAM,
            custody_repository=custody_repo,
            custody_service=custody_service,
            stopper=task_stopper,
            people=people,
            steering=steering_service,
            mid_turn_steering_for=lambda _agent_id: {
                "enabled": True,
                "max_pending_messages": 8,
                "max_message_chars": 4000,
                "require_same_requester": True,
            },
            clock=clock,
        )
        access_decisions_service = TeamAccessDecisionService(
            team_id=TEAM,
            access_repository=access_repo,
            people=people,
            custody_repository=custody_repo,
            outbox_fn=lambda: ts_outbox,
            installation_fn=lambda: INSTALLATION,
            replay_ledger=ts_replay_ledger,
        )
        team_inbox = TeamWorkInbox(
            team_id=TEAM,
            live_fn=lambda: ts_live,
            conversations=conversations,
            outbox_repository=ts_outbox_repo,
            replay_ledger=ts_replay_ledger,
            blobs=blob_service,
            custody=custody_service,
            person_steering=steering_service,
            access_decisions=access_decisions_service,
            outbox=ts_outbox,
            clock=clock,
        )
        ts_ops: dict[str, Any] = {
            **blob_ops.handlers(),
            **custody_ops.family().handlers,
            **task_ops.family().handlers,
        }
        async def _dispatch_ts(verified: Any) -> Any:
            handler = ts_ops.get(verified.frame.kind)
            if handler is None:
                raise KeyError(f"Unsupported svc.team kind {verified.frame.kind!r}")
            res = handler(verified)
            if asyncio.iscoroutine(res):
                return await res
            return res

        ts_receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1")
        await custody_ops.prepare()
        from team_services.sessions import PLACEMENT, placement_key

        w2_sessions = ts_trust.store.agent_sessions_of_agent(INSTALLATION, TEAM, WORKER2_AGENT_ID)
        assert w2_sessions
        w2_p_key = placement_key(TEAM, WORKER2_AGENT_ID)
        w2_p_doc = ts_records.signed(
            PLACEMENT,
            w2_p_key,
            {
                "team": TEAM,
                "agent": WORKER2_AGENT_ID,
                "agent_type": POOL_TYPE,
                "host": "worker-host-2",
                "host_epoch": 1,
                "definition_sha256": "a" * 43,
                "placed_at": format_timestamp(w2_sessions[-1].started_at),
                "reason": "initial",
            },
            sequence=1,
            issued_at=clock(),
        )
        await ts_records.put(PLACEMENT, w2_p_key, w2_p_doc)
        svc_sub = await ts_live.serve(
            "svc.team",
            ts_receiver,
            _dispatch_ts,
            side_by_side_kinds=frozenset({"custody.decide"}),
        )
        stack.push_async_callback(svc_sub.unsubscribe)
        await services_nc.flush()
        await _run_in_stack(stack, team_inbox.run)

        # -- Gateway bridge with local-only DeliveryRefs holding the planted raw identifiers --
        gw_layout = InstanceLayout.at(tmp_path / "gw_instance")
        ensure_delivery_ref_key(gw_layout)
        delivery_refs = DeliveryRefs.load(gw_layout, TEAM)
        alice_delivery_ref = delivery_refs.ref(PLANTED_RAW_SESSION_KEY)
        assert alice_delivery_ref.startswith("dr_")
        # C08: also plant PLANTED_RAW_PHONE in a second WhatsApp gateway session and hash through DeliveryRefs.
        whatsapp_session_key = f"whatsapp:{PLANTED_RAW_PHONE}"
        phone_delivery_ref = delivery_refs.ref(whatsapp_session_key)
        assert phone_delivery_ref.startswith("dr_")
        assert phone_delivery_ref != alice_delivery_ref

        gw_state_repo = create_gateway_state_repository(gw_storage)
        root_task_id = "task_parity_root_1"
        conv_id = "conv_parity_1"
        corr_id = "corr_parity_root_1"
        phone_task_id = "task_parity_phone_1"
        phone_conv_id = "conv_parity_phone_1"
        phone_corr_id = "corr_parity_phone_1"
        gw_state_repo.upsert_session(
            session_key=PLANTED_RAW_SESSION_KEY,
            channel_name="telegram",
            user_id=PLANTED_RAW_HANDLE,
            owner_canonical_user_id=ALICE_ID,
            chat_id=PLANTED_RAW_CHAT_ID,
            thread_id=PLANTED_RAW_THREAD_ID,
            conversation_id=conv_id,
            last_task_id=None,
            manager_agent_id=LEAD_AGENT_ID,
        )
        gw_state_repo.upsert_session(
            session_key=whatsapp_session_key,
            channel_name="whatsapp",
            user_id=PLANTED_RAW_PHONE,
            owner_canonical_user_id=ALICE_ID,
            chat_id=PLANTED_RAW_PHONE,
            thread_id=None,
            conversation_id=phone_conv_id,
            last_task_id=None,
            manager_agent_id=LEAD_AGENT_ID,
        )
        # C09: seed the conversation turn so team_services applies delivery.receipt cleanly without warning.
        conversations.ensure_thread(
            conversation_id=conv_id,
            team_id=TEAM,
            owner_agent_id=LEAD_AGENT_ID,
            owner_agent_name="TeamArchitect",
            requester_name="Alice",
            requester_id=ALICE_ID,
            root_task_id=root_task_id,
            owner_canonical_user_id=ALICE_ID,
        )
        conversations.append_turn(
            conversation_id=conv_id,
            task_id=root_task_id,
            followup_to_task_id=None,
            owner_agent_id=LEAD_AGENT_ID,
            requester_name="Alice",
            requester_id=ALICE_ID,
            correlation_id=corr_id,
            problem_text="Summarize the attached quarterly report.",
            owner_canonical_user_id=ALICE_ID,
        )

        def _make_client_blob_store(nc: Any, live: LiveHost) -> ClientBlobStore:
            async def _get_js() -> Any:
                return nc.jetstream()

            async def _register(body: Mapping[str, Any]) -> dict[str, Any]:
                reply = await live.request(
                    "blobs.register",
                    dict(body),
                    {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
                    team=TEAM,
                    timeout=15.0,
                )
                return dict(reply.raw["body"])

            return ClientBlobStore(get_js=_get_js, register=_register, team=TEAM, request_ids=new_message_id)

        gw_blob_store = _make_client_blob_store(gw_nc, gw_live)
        lead_blob_store = _make_client_blob_store(lead_nc, lead_live)

        gw_outbox = Protocol1DurableOutbox(
            Protocol1DurableOutboxRepository(gw_storage),
            gw_nc.jetstream(),
            owner_scope=f"gateway:{TEAM}:gateway-1",
            identity_provider=lambda: gw_id,
            clock=clock,
            partitions=COUNT,
        )
        gw_replay_ledger = Protocol1ReplayLedger(gw_storage, receiver_scope=f"gateway:{TEAM}")
        gw_delivery_service = GatewayDeliveryService(repository=gw_state_repo, unit_of_work_factory=gw_state_repo)
        gw_requests = GatewayRequestService(repository=gw_state_repo, unit_of_work_factory=gw_state_repo)
        gw_projection = GatewayDeliveryProjection(
            settings=GatewayDeliveryProjectionSettings(default_session_key=PLANTED_RAW_SESSION_KEY),
            sessions=gw_state_repo,
            delivery=gw_delivery_service,
            presentation=GatewayDeliveryPresentation(),
            attachments=SimpleNamespace(resolve=lambda _c, *, person_id=None: ()),
            delivery_refs=delivery_refs,
        )
        received_gw_envelopes: list[MessageEnvelope] = []
        gw_manager_client = GatewayManagerClient(
            settings=GatewayManagerClientSettings(
                instance_name="parity-gw",
                user_display_name="Alice",
                team_id=TEAM,
                manager_named_agent_type="TeamArchitect",
                response_route="parity_response",
                initial_manager_id=LEAD_AGENT_ID,
                leftover_attempts=2,
                leftover_retry_seconds=0.01,
            ),
            id_generator=_SimpleIdGen(),
            logger=logging.getLogger("test.parity.gw"),
            on_unsolicited=lambda env: _append_async(received_gw_envelopes, env),
        )
        inbound_att_bytes = b"Quarterly operational report body (synthetic, no personal details)."

        def _stage_outbound_blob(
            data: bytes,
            *,
            filename: Optional[str],
            content_type: Optional[str],
            kind: str,
            caption: Optional[str] = None,
            person_id: Optional[str] = None,
        ) -> Any:
            return stage_verified_blob_attachment(
                data,
                filename=filename or "result.txt",
                content_type=content_type or "text/plain",
                kind=kind,
                caption=caption,
                config=SimpleNamespace(layout=gw_layout),
                person_id=person_id,
            )

        gw_bridge = GatewayProtocol1WorkBridge(
            team_id=TEAM,
            edge_ids=("web",),
            outbox=gw_outbox,
            replay_ledger=gw_replay_ledger,
            projection=gw_projection,
            requests=gw_requests,
            manager_client=gw_manager_client,
            identity_provider=lambda: gw_id,
            admin_targets_resolver=lambda: (),
            person_id_resolver=lambda pref: ALICE_ID if pref == ALICE_REF else (ADMIN_ID if pref == ADMIN_REF else None),
            blob_store=gw_blob_store,
            attachment_bytes_loader=lambda att: inbound_att_bytes if att.attachment_id == "att_parity_1" else b"",
            outbound_attachment_stager=_stage_outbound_blob,
            clock=clock,
        )
        await _run_in_stack(
            stack,
            lambda stop: gw_bridge.run(SimpleNamespace(live=gw_live, identity=gw_id, nc=gw_nc), stop),
        )

        # -- Lead + Worker 1 + Worker 2 Protocol 1 bridges & coordinators --
        lead_requests: list[DecodedProtocol1TaskRequest] = []
        lead_answers: list[DecodedProtocol1TaskAnswer] = []
        lead_form_results: list[Any] = []
        lead_setup_results: list[Any] = []
        lead_steers: list[DecodedTaskSteer] = []
        worker2_stops: list[DecodedTaskStop] = []
        worker2_access_decisions: list[DecodedAccessDecision] = []

        lead_db = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lead_p1.db")))
        w1_db = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w1_p1.db")))
        w2_db = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w2_p1.db")))
        lead_replay = Protocol1ReplayLedger(lead_db, receiver_scope=f"agent:{LEAD_AGENT_ID}")
        w1_replay = Protocol1ReplayLedger(w1_db, receiver_scope=f"agent:{WORKER1_AGENT_ID}")
        w2_replay = Protocol1ReplayLedger(w2_db, receiver_scope=f"agent:{WORKER2_AGENT_ID}")

        lead_tm = _make_task_manager(tmp_path, "lead_tm", LEAD_AGENT_ID, "TeamArchitect")
        w1_tm = _make_task_manager(tmp_path, "w1_tm", WORKER1_AGENT_ID, POOL_TYPE)
        w2_tm = _make_task_manager(tmp_path, "w2_tm", WORKER2_AGENT_ID, POOL_TYPE)

        def _resolve_person(pref: str) -> Optional[str]:
            p = access_repo.team_person_by_ref(TEAM, pref)
            return p.person_id if p is not None else None

        w1_pool_ready = False
        w2_pool_ready = False
        lead_confirmed: dict[str, int] = {}
        w1_confirmed: dict[str, int] = {}
        w2_confirmed: dict[str, int] = {}
        w1_moved: list[Any] = []

        async def _noop_handback(_task_id: str, _reason: str, _detail: str) -> None:
            return None

        lead_custody = Protocol1CustodyCoordinator(
            agent_id=LEAD_AGENT_ID,
            task_manager=lead_tm,
            on_timeout_handback=_noop_handback,
            clock=clock,
        )
        w1_custody = Protocol1CustodyCoordinator(
            agent_id=WORKER1_AGENT_ID,
            task_manager=w1_tm,
            on_timeout_handback=_noop_handback,
            clock=clock,
        )
        w2_custody = Protocol1CustodyCoordinator(
            agent_id=WORKER2_AGENT_ID,
            task_manager=w2_tm,
            on_timeout_handback=_noop_handback,
            clock=clock,
        )

        async def _on_lead_req(decoded: DecodedProtocol1TaskRequest, adm: ReplayAdmission) -> ReplayStatus:
            lead_requests.append(decoded)
            return _admit_into_tm(lead_tm, decoded, lead_replay, adm)[1]

        async def _on_lead_confirmed(decoded: Any, verified: Any, adm: ReplayAdmission) -> ReplayStatus:
            await lead_custody.handle_custody_confirmed(
                decoded,
                verified,
                host_connection_class="connected",
                person_resolver=_resolve_person,
            )
            lead_confirmed[decoded.task_id] = int(decoded.custody_token)
            return lead_replay.record_standalone(adm)

        async def _on_lead_ans(decoded: DecodedProtocol1TaskAnswer, adm: ReplayAdmission) -> ReplayStatus:
            lead_answers.append(decoded)
            return lead_replay.record_standalone(adm)

        async def _on_lead_form(decoded: Any, adm: ReplayAdmission) -> ReplayStatus:
            lead_form_results.append(decoded)
            return lead_replay.record_standalone(adm)

        async def _on_lead_setup(decoded: Any, adm: ReplayAdmission) -> ReplayStatus:
            lead_setup_results.append(decoded)
            return lead_replay.record_standalone(adm)

        async def _on_lead_steer(decoded: DecodedTaskSteer, _verified: Any, adm: ReplayAdmission) -> ReplayStatus:
            lead_steers.append(decoded)
            return lead_replay.record_standalone(adm)

        async def _on_w1_req(decoded: DecodedProtocol1TaskRequest, adm: ReplayAdmission) -> ReplayStatus:
            nonlocal w1_pool_ready
            w1_pool_ready = False
            return _admit_into_tm(w1_tm, decoded, w1_replay, adm)[1]

        async def _on_w1_confirmed(decoded: Any, verified: Any, adm: ReplayAdmission) -> ReplayStatus:
            await w1_custody.handle_custody_confirmed(
                decoded,
                verified,
                host_connection_class="connected",
                person_resolver=_resolve_person,
            )
            w1_confirmed[decoded.task_id] = int(decoded.custody_token)
            return w1_replay.record_standalone(adm)

        async def _on_w1_moved(decoded: Any, _verified: Any, adm: ReplayAdmission) -> ReplayStatus:
            await w1_custody.handle_custody_moved(decoded)
            w1_moved.append(decoded)
            return w1_replay.record_standalone(adm)

        async def _on_w2_req(decoded: DecodedProtocol1TaskRequest, adm: ReplayAdmission) -> ReplayStatus:
            nonlocal w2_pool_ready
            w2_pool_ready = False
            return _admit_into_tm(w2_tm, decoded, w2_replay, adm)[1]

        async def _on_w2_confirmed(decoded: Any, verified: Any, adm: ReplayAdmission) -> ReplayStatus:
            await w2_custody.handle_custody_confirmed(
                decoded,
                verified,
                host_connection_class="connected",
                person_resolver=_resolve_person,
            )
            w2_confirmed[decoded.task_id] = int(decoded.custody_token)
            return w2_replay.record_standalone(adm)

        async def _on_w2_stop(decoded: DecodedTaskStop, _verified: Any, adm: ReplayAdmission) -> ReplayStatus:
            worker2_stops.append(decoded)
            return w2_replay.record_standalone(adm)

        async def _on_w2_access(
            decoded: DecodedAccessDecision,
            _verified: Any,
            adm: ReplayAdmission,
            _notice: Any,
        ) -> ReplayStatus:
            worker2_access_decisions.append(decoded)
            return w2_replay.record_standalone(adm)

        lead_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=LEAD_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(lead_db),
            replay_ledger=lead_replay,
            js=lead_nc.jetstream(),
            owner_scope=f"host:{TEAM}:{lead_id.runtime}",
            identity_provider=lambda: lead_id,
            agent_role=AGENT_ROLE_TEAM_LEAD,
            custody_coordinator=lead_custody,
            blob_store=lead_blob_store,
            on_task_request=_on_lead_req,
            on_custody_confirmed=_on_lead_confirmed,
            on_task_answer=_on_lead_ans,
            on_credential_form_result=_on_lead_form,
            on_tool_setup_result=_on_lead_setup,
            on_task_steer=_on_lead_steer,
            person_resolver=_resolve_person,
            clock=clock,
            partitions=COUNT,
        )
        w1_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=WORKER1_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(w1_db),
            replay_ledger=w1_replay,
            js=worker1_nc.jetstream(),
            owner_scope=f"host:{TEAM}:{worker1_id.runtime}",
            identity_provider=lambda: worker1_id,
            agent_role=AGENT_ROLE_WORKER,
            pool_agent_type=POOL_TYPE,
            pool_ready=lambda: w1_pool_ready,
            custody_coordinator=w1_custody,
            on_task_request=_on_w1_req,
            on_custody_confirmed=_on_w1_confirmed,
            on_custody_moved=_on_w1_moved,
            person_resolver=_resolve_person,
            clock=clock,
            partitions=COUNT,
        )
        ts_audience = {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM}

        async def _w2_custody_decide(body: dict[str, Any], timeout: float) -> dict[str, Any]:
            reply = await worker2_live.request(
                "custody.decide",
                body,
                ts_audience,
                team=TEAM,
                agent=WORKER2_AGENT_ID,
                timeout=timeout,
            )
            return dict(reply.raw["body"])

        w2_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=WORKER2_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(w2_db),
            replay_ledger=w2_replay,
            js=worker2_nc.jetstream(),
            owner_scope=f"host:{TEAM}:{worker2_id.runtime}",
            identity_provider=lambda: worker2_id,
            agent_role=AGENT_ROLE_WORKER,
            pool_agent_type=POOL_TYPE,
            pool_ready=lambda: w2_pool_ready,
            custody_coordinator=w2_custody,
            custody_decide_sender=_w2_custody_decide,
            on_task_request=_on_w2_req,
            on_custody_confirmed=_on_w2_confirmed,
            on_task_stop=_on_w2_stop,
            on_access_decision=_on_w2_access,
            person_resolver=_resolve_person,
            clock=clock,
            partitions=COUNT,
        )
        await _run_in_stack(
            stack,
            lambda stop: lead_bridge.run(SimpleNamespace(live=lead_live, identity=lead_id, nc=lead_nc), stop),
        )
        await _run_in_stack(
            stack,
            lambda stop: w1_bridge.run(SimpleNamespace(live=worker1_live, identity=worker1_id, nc=worker1_nc), stop),
        )
        await _run_in_stack(
            stack,
            lambda stop: w2_bridge.run(SimpleNamespace(live=worker2_live, identity=worker2_id, nc=worker2_nc), stop),
        )

        # Bind AuthorityTokenVerifier for gateway & agent verification paths.
        verifier = AuthorityTokenVerifier(trust=lambda: lead_trust.store, people=access_repo)
        with use_process_verifier(verifier):
            # ------------------------------------------------------------------
            # Flow 1: Chat request (with UA1_BLOBS attachment) -> question ->
            # answer -> notify -> result -> delivery.receipt
            # ------------------------------------------------------------------
            gw_requests.record(
                correlation_id=corr_id,
                session_key=PLANTED_RAW_SESSION_KEY,
                request_kind=REQUEST_KIND_INTERACTIVE,
                request_text="Summarize the attached quarterly report.",
                conversation_id=conv_id,
                followup_to_task_id=None,
                owner_canonical_user_id=ALICE_ID,
                active_task_id=root_task_id,
                run_state=RUN_STATE_RUNNING,
                original_message_id="orig_parity_1",
            )
            inbound_att = UserTaskAttachment(
                attachment_id="att_parity_1",
                sha256=hashlib.sha256(inbound_att_bytes).hexdigest(),
                filename="report.txt",
                content_type="text/plain",
                size_bytes=len(inbound_att_bytes),
            )
            inbound_task = Task(
                task_id=root_task_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Summarize the attached quarterly report.",
                attachments=[inbound_att],
            )
            root_req_id = request_context_id(inbound_task)
            req_pub = await gw_bridge.send_task_request(
                GatewayTaskRequestDispatch(
                    task_id=root_task_id,
                    manager_id=LEAD_AGENT_ID,
                    instructions=inbound_task.problem_statement or "",
                    delivery_ref=alice_delivery_ref,
                    person_ref=ALICE_REF,
                    request_id=root_req_id,
                    correlation_id=corr_id,
                    delivery_mode="interactive",
                    conversation_id=conv_id,
                    source_attachments=(inbound_att,),
                )
            )
            assert req_pub.published is True
            await _wait_until(lambda: len(lead_requests) == 1 and lead_confirmed.get(root_task_id) == 1)
            decoded_root = lead_requests[0]
            assert decoded_root.delivery_ref == alice_delivery_ref
            assert decoded_root.task_id == root_task_id
            decoded_task = decoded_root.envelope.msg_content
            decoded_meta = decoded_root.envelope.msg_meta
            assert isinstance(decoded_task, Task)
            assert decoded_meta is not None
            assert decoded_meta.gateway_context is not None
            assert decoded_meta.gateway_context.task_context is not None
            root_auth_raw = decoded_meta.gateway_context.task_context.model_dump(mode="json", exclude_none=True)

            # C05: Render REAL agent-side prompt context from the decoded protocol 1 request and scan for PII!
            rendered_prompt = "\n\n".join(
                part
                for part in (
                    build_request_time_context(decoded_meta),
                    build_request_conversation_context(
                        decoded_meta,
                        request_text=decoded_task.problem_statement,
                    ),
                    render_current_request_context(decoded_task, decoded_meta),
                )
                if part
            )
            assert "Summarize the attached quarterly report." in rendered_prompt
            for planted in PLANTED_IDENTIFIERS:
                assert planted not in rendered_prompt, f"PII leak {planted!r} in rendered agent prompt"
                assert planted not in decoded_task.model_dump_json()
                assert planted not in decoded_meta.model_dump_json()

            # Lead asks a clarifying question; gateway resolves delivery_ref locally and answers.
            question = TaskQuery(
                task_query_id="q_parity_1",
                parent_task_id=root_task_id,
                query_type=MessageMetaType.REQUEST,
                message="Include Q4 projections as well?",
                query_reason=TaskQueryReason.CLARIFICATION,
            )
            await lead_bridge.send_task_question(
                query=question,
                reply_edge="web",
                delivery_ref=alice_delivery_ref,
                task_id=root_task_id,
                conversation_id=conv_id,
            )
            await _wait_until(lambda: any(isinstance(e.msg_content, TaskQuery) for e in received_gw_envelopes))
            q_env = next(e for e in received_gw_envelopes if isinstance(e.msg_content, TaskQuery))
            assert q_env.msg_header.to_routing_path == PLANTED_RAW_SESSION_KEY

            await gw_bridge.send_task_answer(
                GatewayTaskAnswerDispatch(
                    question_id="q_parity_1",
                    task_id=root_task_id,
                    root_task_id=root_task_id,
                    person_ref=ALICE_REF,
                    request_id=root_req_id,
                    correlation_id=corr_id,
                    asking_agent_id=LEAD_AGENT_ID,
                    asking_agent_role="lead",
                    text="Yes, include Q4 projections.",
                ),
                current_lead_id=LEAD_AGENT_ID,
                is_agent_live=lambda aid: aid in {LEAD_AGENT_ID, WORKER1_AGENT_ID, WORKER2_AGENT_ID},
            )
            await _wait_until(lambda: len(lead_answers) == 1)
            ans_content = lead_answers[0].envelope.msg_content
            assert (
                isinstance(ans_content, TaskQuery)
                and ans_content.query_type == MessageMetaType.RESPONSE
                and ans_content.message == "Yes, include Q4 projections."
            )

            # Lead sends person.notify while root task is still active.
            await lead_bridge.send_person_notify(
                notification=UserNotification(
                    notification_id="notif_parity_1",
                    text="Working on the Q4 projections now.",
                ),
                reply_edge="web",
                delivery_ref=alice_delivery_ref,
                conversation_id=conv_id,
                authority=root_auth_raw,
            )
            await _wait_until(
                lambda: any(
                    isinstance(e.msg_content, UserNotification) and e.msg_content.notification_id == "notif_parity_1"
                    for e in received_gw_envelopes
                )
            )
            notif_env = next(
                e
                for e in received_gw_envelopes
                if isinstance(e.msg_content, UserNotification) and e.msg_content.notification_id == "notif_parity_1"
            )
            assert notif_env.msg_header.to_routing_path == PLANTED_RAW_SESSION_KEY

            # Flow 1B (C08): WhatsApp phone-number session gateway -> broker -> lead -> broker -> gateway round-trip.
            gw_requests.record(
                correlation_id=phone_corr_id,
                session_key=whatsapp_session_key,
                request_kind=REQUEST_KIND_INTERACTIVE,
                request_text="Send a quick status update on the phone channel.",
                conversation_id=phone_conv_id,
                followup_to_task_id=None,
                owner_canonical_user_id=ALICE_ID,
                active_task_id=phone_task_id,
                run_state=RUN_STATE_RUNNING,
                original_message_id="orig_parity_phone_1",
            )
            phone_task = Task(
                task_id=phone_task_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Send a quick status update on the phone channel.",
            )
            phone_req_id = request_context_id(phone_task)
            phone_pub = await gw_bridge.send_task_request(
                GatewayTaskRequestDispatch(
                    task_id=phone_task_id,
                    manager_id=LEAD_AGENT_ID,
                    instructions=phone_task.problem_statement or "",
                    delivery_ref=phone_delivery_ref,
                    person_ref=ALICE_REF,
                    request_id=phone_req_id,
                    correlation_id=phone_corr_id,
                    delivery_mode="interactive",
                    conversation_id=phone_conv_id,
                )
            )
            assert phone_pub.published is True
            await _wait_until(
                lambda: any(r.task_id == phone_task_id for r in lead_requests)
                and lead_confirmed.get(phone_task_id) == 1
            )
            decoded_phone = next(r for r in lead_requests if r.task_id == phone_task_id)
            assert decoded_phone.delivery_ref == phone_delivery_ref
            phone_decoded_task = decoded_phone.envelope.msg_content
            phone_decoded_meta = decoded_phone.envelope.msg_meta
            assert isinstance(phone_decoded_task, Task) and phone_decoded_meta is not None
            assert phone_decoded_meta.gateway_context is not None
            assert phone_decoded_meta.gateway_context.task_context is not None
            phone_auth_raw = phone_decoded_meta.gateway_context.task_context.model_dump(mode="json", exclude_none=True)
            phone_rendered_prompt = "\n\n".join(
                part
                for part in (
                    build_request_time_context(phone_decoded_meta),
                    build_request_conversation_context(
                        phone_decoded_meta,
                        request_text=phone_decoded_task.problem_statement,
                    ),
                    render_current_request_context(phone_decoded_task, phone_decoded_meta),
                )
                if part
            )
            for planted in PLANTED_IDENTIFIERS:
                assert planted not in phone_rendered_prompt, f"PII leak {planted!r} in phone rendered agent prompt"
                assert planted not in phone_decoded_task.model_dump_json()
                assert planted not in phone_decoded_meta.model_dump_json()

            await lead_bridge.send_person_notify(
                notification=UserNotification(
                    notification_id="notif_parity_phone_1",
                    text="Status update ready on phone channel.",
                ),
                reply_edge="web",
                delivery_ref=phone_delivery_ref,
                conversation_id=phone_conv_id,
                authority=phone_auth_raw,
            )
            await _wait_until(
                lambda: any(
                    isinstance(e.msg_content, UserNotification)
                    and e.msg_content.notification_id == "notif_parity_phone_1"
                    for e in received_gw_envelopes
                )
            )
            phone_notif_env = next(
                e
                for e in received_gw_envelopes
                if isinstance(e.msg_content, UserNotification)
                and e.msg_content.notification_id == "notif_parity_phone_1"
            )
            assert phone_notif_env.msg_header.to_routing_path == whatsapp_session_key

            # ------------------------------------------------------------------
            # Flow 2: Credential form (with UA1_BLOBS template_variant) & tool setup
            # ------------------------------------------------------------------
            collect_req = SecureCredentialCollectionRequest(
                credential_request_id="cform_parity_1",
                parent_task_id=root_task_id,
                service_name="Acme Cloud",
                credential_key="acme_api",
                purpose="Connect to Acme Cloud",
                flow="credential_collection",
                fields=[SecureCredentialFieldSpec(name="api_key", label="API Key", secret=True)],
                template_variant=CredentialTemplateVariant(
                    template_id="acme_custom_v1",
                    base_template_id="acme_base",
                    template={"template_id": "acme_custom_v1", "fields": [{"name": "api_key"}]},
                    augmentation_summary="Parity template variant.",
                ),
            )
            await lead_bridge.send_credential_form_request(
                request=collect_req,
                reply_edge="web",
                delivery_ref=alice_delivery_ref,
                authority=root_auth_raw,
                task_id=root_task_id,
                root_task_id=root_task_id,
                blob_owner=BlobOwner(person_ref=ALICE_REF, request_id=root_req_id),
            )
            await _wait_until(
                lambda: any(isinstance(e.msg_content, SecureCredentialCollectionRequest) for e in received_gw_envelopes)
            )
            cform_env = next(
                e for e in received_gw_envelopes if isinstance(e.msg_content, SecureCredentialCollectionRequest)
            )
            assert cform_env.msg_header.to_routing_path == PLANTED_RAW_SESSION_KEY
            # C08: pass delivery_ref=None so _delivery_ref_for_result exercises session_key -> opaque ref mapping.
            await gw_bridge.send_credential_form_result(
                GatewayCredentialFormResultDispatch(
                    manager_id=LEAD_AGENT_ID,
                    correlation_id=corr_id,
                    session_key=PLANTED_RAW_SESSION_KEY,
                    delivery_ref=None,
                    result=SecureCredentialCollectionResult(
                        credential_request_id="cform_parity_1",
                        status="credential_stored",
                        credential_key="acme_api",
                        service_name="Acme Cloud",
                        parent_task_id=root_task_id,
                    ),
                )
            )
            await _wait_until(lambda: len(lead_form_results) == 1)

            setup_req = ToolSetupRequestV1(
                setup_request_id="tsetup_parity_1",
                parent_task_id=root_task_id,
                tool_id="http:gitea",
                kind="external_step",
                owner="person",
                reason="Create a personal access token.",
                step_id="create_token",
            )
            await lead_bridge.send_tool_setup_request(
                request=setup_req,
                reply_edge="web",
                delivery_ref=alice_delivery_ref,
                authority=root_auth_raw,
                task_id=root_task_id,
                root_task_id=root_task_id,
            )
            await _wait_until(
                lambda: any(isinstance(e.msg_content, ToolSetupRequestV1) for e in received_gw_envelopes)
            )
            tsetup_env = next(e for e in received_gw_envelopes if isinstance(e.msg_content, ToolSetupRequestV1))
            assert tsetup_env.msg_header.to_routing_path == PLANTED_RAW_SESSION_KEY
            await gw_bridge.send_tool_setup_result(
                GatewayToolSetupResultDispatch(
                    manager_id=LEAD_AGENT_ID,
                    correlation_id=corr_id,
                    session_key=PLANTED_RAW_SESSION_KEY,
                    delivery_ref=alice_delivery_ref,
                    result=ToolSetupResultV1(
                        setup_request_id="tsetup_parity_1",
                        parent_task_id=root_task_id,
                        tool_id="http:gitea",
                        kind="external_step",
                        owner="person",
                        status="completed",
                        step_id="create_token",
                    ),
                )
            )
            await _wait_until(lambda: len(lead_setup_results) == 1)

            # ------------------------------------------------------------------
            # Flow 3A (C05): Pool delegation -> claim -> voluntary task.handback
            # -> lead body.reassignment redispatch -> worker 2 claim & confirm
            # ------------------------------------------------------------------
            task_a_id = "task_parity_pool_handback"
            task_a = Task(
                task_id=task_a_id,
                parent_task_id=root_task_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Pool task A.",
            )
            w1_pool_ready = True
            await lead_bridge.send_delegated_task_request(
                task=task_a,
                target_kind="pool",
                target_id=POOL_TYPE,
                root_task_id=root_task_id,
                reply_target="agent",
                reply_id=LEAD_AGENT_ID,
                parent_task_id=root_task_id,
                conversation_id=conv_id,
                delivery_ref=alice_delivery_ref,
                delivery_mode="interactive",
                authority=root_auth_raw,
            )
            await _wait_until(lambda: w1_confirmed.get(task_a_id) == 1)
            w1_pool_ready = False

            # Voluntary handback transitions custody to handed_back; lead redispatches with body.reassignment.
            w1_pool_ready = False
            await w1_bridge.stop_pool_receiver()
            await w1_bridge.send_task_handback(
                task_id=task_a_id,
                disposition="not_started",
                reason="lease_lost",
                reply_target="agent",
                reply_id=LEAD_AGENT_ID,
                custody_token=1,
                handback_id="hb_parity_1",
            )
            await _wait_until(
                lambda: (custody_repo.get(TEAM, task_a_id) or SimpleNamespace(state="")).state == "handed_back"
            )

            w2_pool_ready = True
            pub_redispatch = await lead_bridge.send_delegated_task_request(
                task=task_a,
                target_kind="pool",
                target_id=POOL_TYPE,
                root_task_id=root_task_id,
                reply_target="agent",
                reply_id=LEAD_AGENT_ID,
                parent_task_id=root_task_id,
                conversation_id=conv_id,
                delivery_ref=alice_delivery_ref,
                delivery_mode="interactive",
                authority=root_auth_raw,
                reassignment_notice=TaskRedispatchNoticeV1(
                    handback_id="hb_parity_1",
                    prior_disposition="not_started",
                    prior_worker_agent_id=WORKER1_AGENT_ID,
                    interruption_count=1,
                    interrupted_at_utc=clock(),
                ),
            )
            assert pub_redispatch.published is True, pub_redispatch
            await _wait_until(lambda: w2_confirmed.get(task_a_id) == 2)
            w2_pool_ready = False

            # ------------------------------------------------------------------
            # Flow 4: Access decision (access.resolved -> team_services -> access.decision)
            # Run while clock is still aligned with wall time used by GatewayAccessInbox.
            # ------------------------------------------------------------------
            catalog = load_catalog(gw_layout.root)
            access_service = AccessService(
                store=access_repo,
                catalog=catalog,
                cedar=CedarAccessClient(binary=str(BINARY)),
                team_id=TEAM,
                agent_role_of=agent_role_resolver("TeamArchitect"),
            )
            access_requests = AccessRequests(
                service=access_service,
                inbox=StoredAccessInbox(access_repo),
                lead_agent_type="TeamArchitect",
            )
            req_result = access_requests.submit(
                requester=AgentPrincipal(
                    WORKER2_AGENT_ID,
                    POOL_TYPE,
                    AGENT_ROLE_WORKER,
                    TEAM,
                    work_id=root_req_id,
                ),
                person=PersonPrincipal(ADMIN_ID, TEAM, ("owner",)),
                target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
                level=AccessLevel.WRITE,
                reason="Update schedule status for parity test.",
                task_id=task_a_id,
                conversation_id=conv_id,
            )
            assert req_result.request is not None

            async def _noop_emit(_event: Any) -> None:
                return None

            gw_inbox = GatewayAccessInbox(
                settings=GatewayAccessInboxSettings(
                    team_id=TEAM,
                    instance_name="parity-live",
                    lead_agent_type="TeamArchitect",
                    inbox_url="https://ua.example/webchat",
                    instance_root=gw_layout.root,
                    storage_settings=storage,
                    cedar_binary=str(BINARY),
                    authorization_enabled=True,
                ),
                memberships=MembershipRoles(_IdentityStore({ADMIN_ID: "owner", ALICE_ID: "member"})),
                session_repository=SimpleNamespace(get_session_by_conversation_id=lambda _c: None),
                proactive_session=lambda: None,
                emit_delivery_event=_noop_emit,
                protocol1_work=gw_bridge,
                person_ref_resolver={ADMIN_ID: ADMIN_REF, ALICE_ID: ALICE_REF}.get,
            )
            decision_res = await gw_inbox.decide(
                ADMIN_ID,
                req_result.request.request_id,
                AccessReviewChoice.APPROVE,
                note="Approved for parity verification.",
            )
            assert decision_res["status"] == "granted", decision_res
            await _wait_until(
                lambda: any(d.request_id == req_result.request.request_id for d in worker2_access_decisions)
            )
            decided = next(d for d in worker2_access_decisions if d.request_id == req_result.request.request_id)
            assert decided.state == "granted"

            # ------------------------------------------------------------------
            # Flow 3B (C05): Separate task B -> claim -> tasks.steer -> gone-holder
            # custody.decide takeover -> tasks.cancel (task.stop)
            # ------------------------------------------------------------------
            await _write_live_host_record(
                nc=worker1_nc,
                identity=worker1_id,
                trust=worker1_trust,
                issued_at=clock(),
                started_at=clock() - timedelta(minutes=5),
            )
            await _write_live_host_record(
                nc=worker2_nc,
                identity=worker2_id,
                trust=worker2_trust,
                issued_at=clock(),
                started_at=clock() - timedelta(minutes=5),
            )
            task_b_id = "task_parity_pool_takeover"
            task_b = Task(
                task_id=task_b_id,
                parent_task_id=root_task_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Delegated task B for gone-holder takeover and stop.",
            )
            await lead_bridge.send_delegated_task_request(
                task=task_b,
                target_kind="agent",
                target_id=WORKER1_AGENT_ID,
                root_task_id=root_task_id,
                reply_target="agent",
                reply_id=LEAD_AGENT_ID,
                parent_task_id=root_task_id,
                conversation_id=conv_id,
                delivery_ref=alice_delivery_ref,
                delivery_mode="interactive",
                authority=root_auth_raw,
            )
            await _wait_until(lambda: w1_confirmed.get(task_b_id) == 1)

            # Gateway sends tasks.steer on svc.team -> team_services forwards task.steer to lead.
            steer_id = "steer_parity_1"
            steer_body = {
                "steer_id": steer_id,
                "task_id": root_task_id,
                "text": "Focus on operating margin.",
            }
            steer_token = command_token(
                gw_id,
                team=TEAM,
                person_ref=ALICE_REF,
                command_id=command_binding_id("tasks.steer", steer_body),
                issued=clock(),
            )
            steer_reply = await gw_live.request(
                "tasks.steer",
                steer_body,
                ts_audience,
                team=TEAM,
                authority=steer_token,
            )
            assert steer_reply.raw["body"]["outcome"] == "ok", steer_reply.raw["body"]
            await _wait_until(lambda: len(lead_steers) == 1)

            # Expire Worker 1's custody window (refresh Worker 2 ONLY) and invoke custody.decide takeover.
            clock.advance(CONNECTED_CUSTODY_WINDOW_SECONDS + CLOCK_SKEW_SECONDS + 30)
            await _write_live_host_record(
                nc=worker2_nc,
                identity=worker2_id,
                trust=worker2_trust,
                issued_at=clock(),
                started_at=clock() - timedelta(minutes=10),
            )
            w2_tm.add_task(
                task_b,
                MessageHeader(from_agent_id=LEAD_AGENT_ID, to_routing_path=WORKER2_AGENT_ID),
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
                awaiting_custody_since=format_timestamp(clock()),
            )
            await w2_custody.register_awaiting_task(
                task_b_id,
                root_task_id=root_task_id,
                origin="delegation",
                reply_target="agent",
                reply_id=LEAD_AGENT_ID,
            )
            decide_reply = await w2_bridge.request_custody_decide(task_id=task_b_id, seen_custody_token=1)
            assert decide_reply["outcome"] == "ok", decide_reply
            assert decide_reply["custody_token"] == 2
            await _wait_until(lambda: w2_confirmed.get(task_b_id) == 2)
            await _wait_until(lambda: any(m.task_id == task_b_id for m in w1_moved))

            # Gateway sends tasks.cancel on svc.team -> team_services sends signed task.stop to Worker 2.
            cancel_req_id = "cancel_parity_1"
            cancel_body = {
                "request_id": cancel_req_id,
                "selector": {"by": "task", "task_id": task_b_id},
                "reason": "user_cancelled",
            }
            cancel_token = command_token(
                gw_id,
                team=TEAM,
                person_ref=ALICE_REF,
                command_id=command_binding_id("tasks.cancel", cancel_body),
                issued=clock(),
            )
            cancel_reply = await gw_live.request(
                "tasks.cancel",
                cancel_body,
                ts_audience,
                team=TEAM,
                authority=cancel_token,
            )
            assert cancel_reply.raw["body"]["outcome"] == "ok", cancel_reply.raw["body"]
            await _wait_until(lambda: any(s.task_id == task_b_id for s in worker2_stops))

            # Finish the root task and record gateway delivery.receipt on work.team.
            result_task = Task(
                task_id=root_task_id,
                task_type=MessageMetaType.RESPONSE,
                problem_statement="Summary complete with Q4 projections.",
            )
            await lead_bridge.send_task_result(
                task=result_task,
                reply_edge="web",
                delivery_ref=alice_delivery_ref,
                conversation_id=conv_id,
            )
            await _wait_until(
                lambda: any(
                    isinstance(e.msg_content, Task) and e.msg_content.task_type == MessageMetaType.RESPONSE
                    for e in received_gw_envelopes
                )
            )
            result_env = next(
                e
                for e in received_gw_envelopes
                if isinstance(e.msg_content, Task) and e.msg_content.task_type == MessageMetaType.RESPONSE
            )
            assert result_env.msg_header.to_routing_path == PLANTED_RAW_SESSION_KEY
            await gw_bridge.send_delivery_receipt(
                GatewayDeliveryReceiptDispatch(
                    receipt_id="receipt_parity_1",
                    delivered_message_id=new_message_id(),
                    task_id=root_task_id,
                    conversation_id=conv_id,
                    via="immediate",
                )
            )
            # C09: wait deterministically until team_services applies delivery.receipt to the seeded turn.
            await _wait_until(
                lambda: (conversations.get_turn_by_task_id(root_task_id) or {}).get("delivery_state") == "delivered"
            )

        # Drain wire-tap observer so all in-flight messages arrive.
        await _obs_nc.flush(timeout=5)

        # ------------------------------------------------------------------
        # Wire-tap audit assertions & recorded metrics
        # ------------------------------------------------------------------
        logger.info(
            "Phase 3 wire-tap audit: total_messages=%d total_bytes=%d kinds=%s",
            len(tap.captured),
            tap.total_bytes,
            dict(sorted(tap.kind_counts.items())),
        )
        assert len(tap.captured) > 0 and tap.total_bytes > 0
        blob_chunk_frames = [f for f in tap.captured if f.subject.startswith("$O.UA1_BLOBS.")]
        assert len(blob_chunk_frames) >= 2, (
            f"Expected $O.UA1_BLOBS.* chunks in wire-tap capture for raw-byte scan, saw {len(blob_chunk_frames)}"
        )
        assert tap.pii_leaks == [], f"Planted raw identifiers leaked on wire: {tap.pii_leaks}"
        assert tap.legacy_hits == [], f"Legacy protocol/stream traffic detected on wire: {tap.legacy_hits}"
        assert tap.pool_authority_leaks == [], f"Decision 43 violation (authority in pool): {tap.pool_authority_leaks}"
        assert tap.unsigned_or_bad_protocol == [], (
            f"Unsigned or wrong-protocol frames detected: {tap.unsigned_or_bad_protocol}"
        )
        assert tap.non_system_unexpected_subjects == [], (
            f"Non-JetStream subjects outside ua.v1.* detected: {tap.non_system_unexpected_subjects}"
        )

        expected_kinds = {
            "task.request",
            "task.question",
            "task.answer",
            "person.notify",
            "task.result",
            "delivery.receipt",
            "credential.form.request",
            "credential.form.result",
            "tool.setup.request",
            "tool.setup.result",
            "task.claimed",
            "custody.confirmed",
            "task.handback",
            "custody.decide",
            "custody.moved",
            "tasks.steer",
            "task.steer",
            "tasks.cancel",
            "task.stop",
            "access.resolved",
            "access.decision",
            "blobs.register",
        }
        missing = expected_kinds - set(tap.kind_counts)
        assert not missing, f"Expected protocol 1 kinds missing from wire-tap: {sorted(missing)}"

        # Confirm zero legacy streams exist on the broker.
        streams = [info.config.name for info in await admin.nc.jetstream().streams_info()]
        assert not any(name.endswith(("_WORK", "_DEAD_LETTER")) and not name.startswith("UA1_") for name in streams)


async def _append_async(bucket: list[Any], item: Any) -> None:
    bucket.append(item)


# ---------------------------------------------------------------------------
# Test 2: 0.9 upgrade fixture E2E + idempotent second start (A3 + C04)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_operator_09_upgrade_fixture_end_to_end_and_idempotent_second_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A3 + C04: 0.9-sqlite.sql seeded rows + pre-0.10 bundled $G streams upgrade once, second start is a no-op."""

    forget_task_context_keys()
    nats_bin = shutil.which("nats-server")
    assert nats_bin is not None
    upgrade_team = "team_upg_09"
    partitions = 8

    config = GatewayInstanceConfig.create(
        instance_name="parity-upgrade-09",
        instance_root=str(tmp_path / "instance"),
        team_id=upgrade_team,
        timezone="UTC",
        manager_agent_id="lead_1",
        manager_storage_sqlite_path=str(tmp_path / "instance" / "state" / "manager.db"),
        state_storage_sqlite_path=str(tmp_path / "instance" / "state" / "gateway.db"),
        named_agent_type="TeamArchitect",
    )
    config.transport.subject_prefix = "agents"
    config.transport.queues.partitions = partitions
    config.transport.nats.credential_lifetime_seconds = 300
    config.layout.control_dir.mkdir(parents=True, exist_ok=True)
    config.save()

    manager_db = Path(config.manager_storage_settings.sqlite_path or "")
    gateway_db = Path(config.state_storage_settings.sqlite_path or "")
    _init_09_sqlite(manager_db)
    _init_09_sqlite(gateway_db)

    gw_signer = _Legacy09Signer("gateway", "gateway-old01")
    sched_signer = _Legacy09Signer("scheduler", "scheduler-old01")
    old_env = {
        "ACCESS_CONTEXT_VERIFY_KEYS": json.dumps([gw_signer.verify_entry, sched_signer.verify_entry]),
        "ACCESS_GATEWAY_SIGNING_KEY": gw_signer.env_private_value,
    }

    now = datetime.now(timezone.utc).replace(microsecond=0)
    past_issue = now - timedelta(hours=2)
    end_3d = now + timedelta(days=3)
    end_30d = now + timedelta(days=30)

    wait_ctx = gw_signer.sign_context(
        context_id="task_context_wait_ada",
        team_id=upgrade_team,
        person_id="ada",
        person_roles=("owner",),
        root_task_id="task_wait_ada",
        conversation_id="conv_ada",
        issued_at=past_issue,
        expires_at=end_3d,
    )
    deferred_task = Task(
        task_id="task_deferred_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Inspect attached summary.",
        attachments=[
            UserTaskAttachment(attachment_id="att_09", sha256="a" * 64, filename="summary.pdf", size_bytes=256)
        ],
    )
    deferred_ctx = gw_signer.sign_context(
        context_id=request_context_id(deferred_task),
        team_id=upgrade_team,
        person_id="ada",
        root_task_id="task_deferred_1",
        conversation_id="conv_files",
        issued_at=past_issue,
        expires_at=end_3d,
    )
    deferred_envelope = {
        "msg_header": {"message_id": "msg_def_1", "from_agent_id": "gateway", "agent_signature": ""},
        "msg_meta": {
            "conversation_id": "conv_files",
            "gateway_context": {
                "canonical_user_id": "ada",
                "channel": "web",
                "chat_id": "chat_ada_09",
                "session_key": "website:ada:chat",
                "task_context": deferred_ctx,
            },
        },
        "msg_content": deferred_task.model_dump(mode="json"),
    }
    handback_ctx = gw_signer.sign_context(
        context_id="task_context_hb_1",
        team_id=upgrade_team,
        person_id="bo",
        root_task_id="task_hb_1",
        issued_at=past_issue,
        expires_at=end_3d,
    )
    handback_payload = {
        "schema_version": 1,
        "message_class": "WorkerTaskHandbackV1",
        "handback_id": "hb_1",
        "team_id": upgrade_team,
        "worker_agent_id": "worker_1",
        "worker_named_agent_type": "CodeWritingAgent",
        "evidence": {"lease_lost_at_utc": past_issue.isoformat(), "reason": "lease lost"},
        "handed_back": {
            "task_id": "task_hb_1",
            "disposition": "not_started",
            "prior_state": "ACCEPTED",
            "task": {"task_id": "task_hb_1", "task_type": "request", "problem_statement": "Continue work."},
            "header": {"from_agent_id": "lead_1", "agent_signature": ""},
            "meta": {"gateway_context": {"canonical_user_id": "bo", "task_context": handback_ctx}},
        },
    }
    sched_ada_ctx = gw_signer.sign_context(
        context_id="task_context_sched_ada",
        team_id=upgrade_team,
        person_id="ada",
        schedule_id="sched_ada_active",
        issued_at=past_issue,
        expires_at=end_3d,
    )
    sched_ada_permit = sched_signer.sign_permit(
        permit_id="schedule_permit_ada",
        team_id=upgrade_team,
        schedule_id="sched_ada_active",
        person_id="ada",
        issued_at=past_issue,
        expires_at=end_30d,
    )
    delivery_ctx = gw_signer.sign_context(
        context_id="task_context_delivery_1",
        team_id=upgrade_team,
        person_id="ada",
        root_task_id="task_wait_ada",
        issued_at=past_issue,
        expires_at=end_3d,
    )
    delivery_envelope = {
        "msg_header": {"message_id": "msg_deliv_1", "from_agent_id": "lead_1", "agent_signature": ""},
        "msg_meta": {"gateway_context": {"canonical_user_id": "ada", "task_context": delivery_ctx}},
        "msg_content": {"message_class": "Task", "task_id": "task_wait_ada", "task_type": "response", "problem_statement": "Done."},
    }

    with sqlite3.connect(str(manager_db)) as conn:
        now_iso = past_issue.isoformat()
        conn.execute(
            "INSERT INTO access_people (team_id, person_id, payload_json, changed_at) VALUES (?, ?, ?, ?)",
            (upgrade_team, "ada", _legacy_person_row(upgrade_team, "ada", ["owner"], "active", now_iso), now_iso),
        )
        conn.execute(
            "INSERT INTO access_people (team_id, person_id, payload_json, changed_at) VALUES (?, ?, ?, ?)",
            (upgrade_team, "bo", _legacy_person_row(upgrade_team, "bo", ["member"], "active", now_iso), now_iso),
        )
        header = canonical_json(
            {
                "layout_version": 1,
                "task_order": ["task_wait_ada"],
                "header": {"schema_version": 3, "task_queue": [], "waiting_top_level_task_ids": ["task_wait_ada"]},
            }
        )
        conn.execute(
            "INSERT INTO active_task_runtime (owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, runtime_state_json, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("lead_1", "Lead", upgrade_team, "TeamArchitect", header, now_iso),
        )
        wait_rec_json = canonical_json(
            _task_record_dict(
                task_id="task_wait_ada",
                owner_person_id="ada",
                task_context=wait_ctx,
                conversation_id="conv_ada",
            )
        )
        conn.execute(
            "INSERT INTO active_task_runtime_records (owner_agent_id, section, record_id, payload_json, payload_digest) VALUES (?, ?, ?, ?, ?)",
            ("lead_1", "tasks", "task_wait_ada", wait_rec_json, payload_digest(wait_rec_json)),
        )
        conn.execute(
            "INSERT INTO runtime_task_custody (team_id, task_id, holder_agent_id, holder_named_agent_type, claimed_at) VALUES (?, ?, ?, ?, ?)",
            (upgrade_team, "task_wait_ada", "lead_1", "TeamArchitect", now_iso),
        )
        conn.execute(
            "INSERT INTO change_requests (team_id, request_id, person_id, start_position, state, opened_at_utc, closed_at_utc) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (upgrade_team, "task_context_wait_ada", "ada", 1, RequestState.OPEN.value, now_iso, ""),
        )
        conn.execute(
            "INSERT INTO agent_deferred_messages (owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, messages_json, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            ("lead_1", "Lead", upgrade_team, "TeamArchitect", json.dumps([deferred_envelope]), now_iso),
        )
        conn.execute(
            "INSERT INTO worker_task_handbacks (handback_id, team_id, task_id, worker_agent_id, disposition, status, received_at, updated_at, payload_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("hb_1", upgrade_team, "task_hb_1", "worker_1", "not_started", "received", now_iso, now_iso, json.dumps(handback_payload)),
        )
        conn.execute(
            "INSERT INTO conversation_task_links (conversation_id, task_id, turn_index, owner_canonical_user_id, gateway_context_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("conv_ada", "task_wait_ada", 1, "ada", json.dumps({"canonical_user_id": "ada", "task_context": wait_ctx}), now_iso, now_iso),
        )
        sdoc = _schedule_dict(
            schedule_id="sched_ada_active",
            name="Daily digest",
            owner_id="ada",
            task_context=sched_ada_ctx,
        )
        conn.execute(
            "INSERT INTO scheduled_messages (schedule_id, payload_json, schedule_json, schedule_name, next_fire_at, created_at, enabled, claim_team_id, owner_canonical_user_id, run_permit_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "sched_ada_active",
                json.dumps({"task_type": "request", "problem_statement": "Run Daily digest"}),
                json.dumps(sdoc),
                "Daily digest",
                end_3d.isoformat(),
                now_iso,
                1,
                upgrade_team,
                "ada",
                json.dumps(sched_ada_permit),
            ),
        )
        conn.commit()

    with sqlite3.connect(str(gateway_db)) as conn:
        conn.execute(
            "INSERT INTO gateway_deliveries (delivery_id, correlation_id, session_key, origin_kind, payload_json, rendered_text, available_after, owner_canonical_user_id, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "deliv_1",
                "corr_1",
                "website:ada:chat",
                "response",
                json.dumps(delivery_envelope),
                "Done.",
                now.isoformat(),
                "ada",
                "pending",
                past_issue.isoformat(),
            ),
        )
        conn.commit()

    # 1. Start a real pre-0.10 non-operator NATS 2.15.3 server and seed AGENTS_WORK + AGENTS_DEAD_LETTER in $G.
    service_root = tmp_path / "nats_service"
    store_dir = service_root / "data"
    store_dir.mkdir(parents=True)
    retired_creds = service_root / "auth" / "credentials.json"
    retired_creds.parent.mkdir(parents=True, mode=0o700)
    retired_creds.write_text('{"user": "old", "password": "secret"}\n', encoding="utf-8")
    os.chmod(retired_creds, 0o600)

    port_09 = _free_port()
    conf_09 = tmp_path / "nats_09.conf"
    conf_09.write_text(
        f'host: "127.0.0.1"\nport: {port_09}\njetstream: {{ store_dir: "{store_dir}" }}\n',
        encoding="utf-8",
    )
    proc_09 = subprocess.Popen(
        [nats_bin, "-c", str(conf_09)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        await _wait_tcp(port_09)
        nc_09 = await nats.connect(f"nats://127.0.0.1:{port_09}", allow_reconnect=False, connect_timeout=5)
        try:
            js_09 = nc_09.jetstream()
            work_stream = legacy_work_stream_name(upgrade_team, "agents")
            dl_stream = legacy_dead_letter_stream_name(upgrade_team, "agents")
            await js_09.add_stream(name=work_stream, subjects=["agents.work.>"], storage="file")
            await js_09.add_stream(name=dl_stream, subjects=["agents.dlq.>"], storage="file")
            await js_09.publish(
                f"agents.work.{upgrade_team}.lead_1",
                json.dumps(
                    {
                        "msg_header": {"message_id": "msg_old_queued_1", "from_agent_id": "gateway"},
                        "msg_meta": {"gateway_context": {"canonical_user_id": "ada"}},
                        "msg_content": {"task_id": "task_old_queued_1", "problem_statement": "Old 0.9 message."},
                    }
                ).encode("utf-8"),
            )
            await nc_09.flush(timeout=5)
        finally:
            await nc_09.close()
    finally:
        _stop_proc(proc_09)

    legacy_global_dir = store_dir / "jetstream" / "$G"
    assert legacy_global_dir.is_dir()

    # 2. Check protocol 1 IDs before upgrade, switch bundled NATS to operator mode, and boot 0.10 NATS.
    id_refusal = check_ids_before_upgrade(config, lambda: config.manager_storage_settings)
    assert id_refusal is None
    assert config.layout.protocol1_ids_check_path.is_file()

    layout = config.layout
    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)
    op_conf = write_local_nats_server_config(
        service_root,
        operator_keys=op_keys,
        account_signing_keys=signing_keys,
        partitions=partitions,
    )
    assert not retired_creds.exists(), "write_local_nats_server_config must remove retired 0.9 auth/credentials.json"

    port_10 = _free_port()
    nats_url_10 = f"nats://127.0.0.1:{port_10}"
    config.transport.nats_url = nats_url_10
    config.transport.nats_servers = [nats_url_10]
    config.save()

    # C04: set BUNDLED_NATS_STORE_DIR_ENV so upgrade_gateway_work exercises the real $G drain path.
    monkeypatch.setenv(BUNDLED_NATS_STORE_DIR_ENV, str(store_dir))

    proc_10 = subprocess.Popen(
        [nats_bin, "-c", str(op_conf), "-a", "127.0.0.1", "-p", str(port_10), "-js", "-sd", str(store_dir)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    auth_adapter: Optional[NatsTransportAdapter] = None
    sys_adapter: Optional[NatsTransportAdapter] = None
    try:
        await _wait_tcp(port_10)
        hosts = {
            GATEWAY_RUNTIME: message_hosts.expected_host(
                layout, gateway_profile(upgrade_team), edges={upgrade_team: (GATEWAY_RUNTIME,)}
            ),
            TEAM_SERVICES_RUNTIME: message_hosts.expected_host(layout, team_services_profile(upgrade_team)),
        }
        installation = message_hosts.prepare_message_host_trust(
            layout, hosts, partitions=partitions, credential_lifetime_seconds=300
        )
        authority_keys, _ = ensure_authority_keys(layout, installation)
        auth_host_keys = load_host_keys(layout, AUTHORITY_RUNTIME)
        auth_jwt, _ = sign_authority_user_jwt(
            signing_keys,
            user_public_key=auth_host_keys.nats_public_key,
            installation=installation,
            teams=(upgrade_team,),
            lifetime_seconds=300,
        )
        sys_jwt, _ = sign_system_user_jwt(op_keys, lifetime_seconds=300)
        auth_adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[nats_url_10],
                name="parity-upg-authority",
                jetstream_enabled=False,
                credential_source=NatsJwtCredentialSource(auth_jwt, auth_host_keys.nats_signing_key()),
                reply_inbox_runtime=AUTHORITY_RUNTIME,
            )
        )
        sys_adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[nats_url_10],
                name="parity-upg-sys",
                jetstream_enabled=False,
                credential_source=NatsJwtCredentialSource(sys_jwt, op_keys.system_user_key),
                reply_inbox_runtime=AUTHORITY_SYS_RUNTIME,
            )
        )
        await auth_adapter.connect()
        try:
            await sys_adapter.connect()
            revoker = OperatorModeRevoker(
                op_keys.operator_signing_key,
                AccountBaseClaims(
                    account_public_key=signing_keys.account_public_key,
                    signing_keys=(signing_keys.signing_key.public_key,),
                    mappings=account_mappings(partitions),
                ),
                sys_adapter.nats_connection,
            )
            authority = InstallationAuthority(
                layout,
                authority_keys,
                auth_host_keys,
                partitions=partitions,
                queues=_queue_limits_for(partitions),
                nats_account_public_key=signing_keys.account_public_key,
                nats_account_signing_key=signing_keys.signing_key,
                credential_lifetime_seconds=300,
                revoker=revoker,
            )
            await authority.start(auth_adapter.nats_connection, teams=[upgrade_team])
            # C04: run synchronous upgrade entry points via asyncio.to_thread while authority serves on loop.
            tok_res = await asyncio.to_thread(
                upgrade_authority_tokens,
                config,
                env=old_env,
                now=now,
            )
            assert tok_res.already_done is False
            assert tok_res.counts.converted_contexts >= 5
            assert tok_res.counts.vouched_schedules >= 1
            assert authority_tokens_upgrade_done(config) is True

            gw_res = await asyncio.to_thread(
                upgrade_gateway_work,
                config,
                check_nats=True,
                now=now,
            )
            assert gw_res.already_done is False
            assert gw_res.counts.chat_contexts_converted >= 1
            assert gw_res.counts.queued_messages_set_aside >= 1
            assert gw_res.counts.legacy_streams_deleted >= 1
            assert not legacy_global_dir.exists(), "Legacy bundled jetstream/$G directory must be removed"

            # Verify waiting task kept its request_id and verifies against the live authority trust store.
            access_repo = AccessRepository(config.manager_storage_settings)
            ada = access_repo.team_person(upgrade_team, "ada")
            assert ada is not None and ada.person_ref
            set_process_verifier(None)
            runtime_repo = create_runtime_state_repository(storage_settings=config.manager_storage_settings)
            rows = runtime_repo.load_task_runtime_by_owner("lead_1")
            snapshot = RuntimeSnapshotV3.model_validate_json(rows[0].runtime_state_json)
            waiting = next(t for t in snapshot.tasks if t.task_id == "task_wait_ada")
            assert waiting.meta.gateway_context is not None
            wait_token = waiting.meta.gateway_context.task_context
            assert wait_token is not None
            assert authority._trust is not None
            live_trust_store = authority._trust.store
            verifier = AuthorityTokenVerifier(trust=lambda: live_trust_store, people=access_repo)
            fields = wait_token.model_dump(mode="json", exclude_none=True)
            verified_wait = verify_authority_token(
                AuthorityToken.model_validate(fields), fields, live_trust_store, valid_at=now, now=now
            )
            assert isinstance(verified_wait.token.bound_to, AuthorityTokenBoundToRootTask)
            assert verified_wait.token.bound_to.request_id == "task_context_wait_ada"
            resolved = resolve_task_identity(
                verifier=verifier,
                team_id=upgrade_team,
                task_context=wait_token,
                schedule_run=None,
                schedule_runs=None,
                now=now,
            )
            assert resolved.person_id == "ada" and "owner" in resolved.person_roles

            # Verify schedules retained vouched owner and converted permit, runtime_task_custody is dropped,
            # and agent_deferred_messages no longer holds raw chat_ada_09 (C09).
            with sqlite3.connect(str(manager_db)) as conn:
                sched_row = conn.execute(
                    "SELECT owner_canonical_user_id, run_permit_json FROM scheduled_messages WHERE schedule_id = ?",
                    ("sched_ada_active",),
                ).fetchone()
                tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                deferred_payloads = [
                    str(r[0]) for r in conn.execute("SELECT messages_json FROM agent_deferred_messages").fetchall()
                ]
            assert sched_row is not None and sched_row[0] == "ada" and sched_row[1]
            permit_doc = json.loads(sched_row[1])
            verified_permit = verify_authority_token(
                AuthorityToken.model_validate(permit_doc), permit_doc, live_trust_store, valid_at=now, now=now
            )
            assert verified_permit.token.person == ada.person_ref
            assert "runtime_task_custody" not in tables
            assert len(deferred_payloads) >= 1
            assert not any("chat_ada_09" in payload for payload in deferred_payloads), (
                f"Raw chat_ada_09 must be stripped from agent_deferred_messages: {deferred_payloads}"
            )

            # Verify queued 0.9 message landed in UA1_DLQ_<team> with administrator Access Inbox notice.
            dlq_stream = f"UA1_DLQ_{upgrade_team}"
            dlq_info_before = await auth_adapter.nats_connection.jetstream().stream_info(dlq_stream)
            assert dlq_info_before.state.messages >= 2  # raw copy + dlq.notice
            notices_before = access_repo.notices_for(upgrade_team, person_id="ada", roles=("owner", "admin"))
            assert len(notices_before) >= 1

            # 3. Second start: idempotent no-op across id check, authority ensure, token & gateway-work upgrades.
            assert check_ids_before_upgrade(config, lambda: config.manager_storage_settings) is None
            await authority.ensure_topology(teams=[upgrade_team])
            tok_res_2 = await asyncio.to_thread(upgrade_authority_tokens, config, env={}, now=now + timedelta(minutes=1))
            gw_res_2 = await asyncio.to_thread(upgrade_gateway_work, config, check_nats=True, now=now + timedelta(minutes=1))
            assert tok_res_2.already_done is True
            assert gw_res_2.already_done is True

            dlq_info_after = await auth_adapter.nats_connection.jetstream().stream_info(dlq_stream)
            notices_after = access_repo.notices_for(upgrade_team, person_id="ada", roles=("owner", "admin"))
            assert dlq_info_after.state.messages == dlq_info_before.state.messages
            assert len(notices_after) == len(notices_before)
        finally:
            await auth_adapter.close()
            await sys_adapter.close()
    finally:
        _stop_proc(proc_10)


# ---------------------------------------------------------------------------
# Test 3: 500,000-char Knowledge page round-trip via UA1_BLOBS (A2(b))
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_operator_500k_knowledge_page_round_trip_via_ua1_blobs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A2(b): 500,000-char Knowledge page and 50,000-char note round-trip via UA1_BLOBS under operator-mode JWTs."""

    from assistant_gateway import team_view

    monkeypatch.setattr(team_view, "LEAD_START_SECONDS", 1.0)
    nats_bin = shutil.which("nats-server")
    assert nats_bin is not None
    kb_team = "team_kb_500k"
    partitions = 8

    manager_db, gateway_db = tmp_path / "manager.db", tmp_path / "gateway.db"
    config = GatewayInstanceConfig.create(
        instance_name="parity-kb-500k",
        instance_root=str(tmp_path / "instance"),
        team_id=kb_team,
        timezone="UTC",
        display_name="Parity Reviewer",
        manager_agent_id="lead_kb",
        manager_storage_sqlite_path=str(manager_db),
        state_storage_sqlite_path=str(gateway_db),
        named_agent_type="TeamArchitect",
    )
    config.transport.queues.partitions = partitions
    config.transport.nats.credential_lifetime_seconds = 300
    config.agent.knowledge.limits.max_body_chars = 500_000
    config.agent.knowledge.limits.max_note_chars = 50_000

    layout = config.layout
    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)
    service_root = tmp_path / "nats_kb"
    store_dir = service_root / "data"
    store_dir.mkdir(parents=True)
    op_conf = write_local_nats_server_config(
        service_root,
        operator_keys=op_keys,
        account_signing_keys=signing_keys,
        partitions=partitions,
    )
    port = _free_port()
    nats_url = f"nats://127.0.0.1:{port}"
    config.transport.nats_url = nats_url
    config.transport.nats_servers = [nats_url]

    person = config.user.canonical_user_id
    AccessRepository(config.manager_storage_settings).record_person(
        TeamPersonV1(
            team_id=kb_team,
            person_id=person,
            person_ref="p-KbParityOwner000000001",
            standing=PersonStanding.ACTIVE,
            roles=("owner",),
            changed_at_utc=datetime.now(timezone.utc),
        )
    )

    proc = subprocess.Popen(
        [nats_bin, "-c", str(op_conf), "-a", "127.0.0.1", "-p", str(port), "-js", "-sd", str(store_dir)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        await _wait_tcp(port)
        hosts = {
            GATEWAY_RUNTIME: message_hosts.expected_host(
                layout, gateway_profile(kb_team), edges={kb_team: (GATEWAY_RUNTIME,)}
            ),
            TEAM_SERVICES_RUNTIME: message_hosts.expected_host(layout, team_services_profile(kb_team)),
        }
        installation = message_hosts.prepare_message_host_trust(
            layout, hosts, partitions=partitions, credential_lifetime_seconds=300
        )
        authority_keys, _ = ensure_authority_keys(layout, installation)
        auth_host_keys = load_host_keys(layout, AUTHORITY_RUNTIME)
        auth_jwt, _ = sign_authority_user_jwt(
            signing_keys,
            user_public_key=auth_host_keys.nats_public_key,
            installation=installation,
            teams=(kb_team,),
            lifetime_seconds=300,
        )
        sys_jwt, _ = sign_system_user_jwt(op_keys, lifetime_seconds=300)

        auth_adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[nats_url],
                name="kb-authority",
                jetstream_enabled=False,
                credential_source=NatsJwtCredentialSource(auth_jwt, auth_host_keys.nats_signing_key()),
                reply_inbox_runtime=AUTHORITY_RUNTIME,
            )
        )
        sys_adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[nats_url],
                name="kb-sys",
                jetstream_enabled=False,
                credential_source=NatsJwtCredentialSource(sys_jwt, op_keys.system_user_key),
                reply_inbox_runtime=AUTHORITY_SYS_RUNTIME,
            )
        )
        ts_adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[nats_url],
                name="kb-team-services",
                jetstream_enabled=True,
                reply_inbox_runtime=TEAM_SERVICES_RUNTIME,
            ),
            team_id=kb_team,
        )
        await auth_adapter.connect()
        await sys_adapter.connect()
        try:
            revoker = OperatorModeRevoker(
                op_keys.operator_signing_key,
                AccountBaseClaims(
                    account_public_key=signing_keys.account_public_key,
                    signing_keys=(signing_keys.signing_key.public_key,),
                    mappings=account_mappings(partitions),
                ),
                sys_adapter.nats_connection,
            )
            authority = InstallationAuthority(
                layout,
                authority_keys,
                auth_host_keys,
                partitions=partitions,
                queues=_queue_limits_for(partitions),
                nats_account_public_key=signing_keys.account_public_key,
                nats_account_signing_key=signing_keys.signing_key,
                credential_lifetime_seconds=300,
                revoker=revoker,
            )
            await authority.start(auth_adapter.nats_connection, teams=[kb_team])
            stop = asyncio.Event()
            ts_host = MessageHost(layout, team_services_profile(kb_team), adapter=ts_adapter)
            await ts_host.start(report=False)
            serving = asyncio.create_task(
                serve_team(
                    ts_host,
                    kb_team,
                    stop,
                    team_operations(config, ts_host.clock, js=ts_host.nc.jetstream()),
                    credentials_enforced=True,
                )
            )
            gateway = UserGateway(
                config,
                output_sink=None,
                state_store=GatewayStateStore(str(gateway_db)),
                manager_runtime=NatsGatewayManagerRuntime.for_gateway_service(config),
            )
            session = gateway.application.resolve_session(session_key=config.user.default_session_key)
            context = GatewayRouteContextV1(session_key=session.session_key, canonical_user_id=person)

            async def _kb_req(action: KnowledgeCommandAction, **fields: Any) -> Any:
                return await gateway.application.knowledge.run(context, KnowledgeCommandPayload(action=action, **fields))

            try:
                await gateway.connect(start_services=False)
                body_500k = ("Operator-mode handbook — ✓ section.\n" * 20_000)[:499_999] + "."
                assert len(body_500k) == 500_000
                saved = await _kb_req(KnowledgeCommandAction.WRITE, title="Operator Handbook", body=body_500k)
                assert saved.page.revision == 1 and saved.page.body == body_500k

                fetched = await _kb_req(KnowledgeCommandAction.READ, page="operator-handbook")
                assert fetched.page.body == body_500k

                note_50k = ("Detailed parity note — ✓.\n" * 2_500)[:49_999] + "."
                assert len(note_50k) == 50_000
                noted = await _kb_req(KnowledgeCommandAction.ADD_NOTE, page="operator-handbook", note=note_50k)
                assert [n.body for n in noted.page.open_notes] == [note_50k]
                assert noted.page.body == body_500k

                shortened = await _kb_req(
                    KnowledgeCommandAction.WRITE, page="operator-handbook", base_revision=1, body="Short."
                )
                assert shortened.page.revision == 2 and shortened.page.body == "Short."
                rev1 = await _kb_req(KnowledgeCommandAction.READ, page="operator-handbook", revision=1)
                assert rev1.page.body == body_500k
                reverted = await _kb_req(
                    KnowledgeCommandAction.REVERT, page="operator-handbook", revision=1, base_revision=2
                )
                assert reverted.page.revision == 3 and reverted.page.body == body_500k

                blob_stream_info = await auth_adapter.nats_connection.jetstream().stream_info("OBJ_UA1_BLOBS")
                assert blob_stream_info.state.messages > 0
            finally:
                await gateway.close()
                stop.set()
                await serving
                await ts_adapter.close()
        finally:
            await auth_adapter.close()
            await sys_adapter.close()
    finally:
        _stop_proc(proc)

    with sqlite3.connect(gateway_db) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "knowledge_pages" not in tables


# ---------------------------------------------------------------------------
# Test 4: Measured real operator-mode JWT size at 96 partitions + 10 pools (A2(c) + C06)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_operator_jwt_byte_size_at_max_session_limit_96_partitions_10_pools(
    tmp_path: Path,
) -> None:
    """A2(c) + C06: measure real production operator-mode user JWTs against 64 KB credential cap & max_control_line."""

    from tests.test_message_contract import fits, gateway_credential_json

    nats_bin = shutil.which("nats-server")
    assert nats_bin is not None
    partitions = 96
    max_credential_bytes = int(TRANSPORT["limits"]["max_credential_bytes"])
    assert max_credential_bytes == 65_536
    _jetstream_cfg, max_control_line, _min_version = contract_server_settings()
    assert max_control_line > max_credential_bytes

    layout = InstanceLayout.at(tmp_path / "instance")
    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)

    longest = {
        name: fixtures.longest_id(name)
        for name in ("team_id", "agent_type", "runtime_id", "installation_id", "token_id")
    }
    gateway_teams = max(count for count in range(1, 65) if fits(gateway_credential_json(count, 3)))
    teams = tuple(f"t{index}".ljust(longest["team_id"], "x") for index in range(gateway_teams))
    pools = tuple(f"p{index}".ljust(longest["agent_type"], "y") for index in range(10))
    routes = tuple(f"e{index}".ljust(longest["token_id"], "z") for index in range(3))
    runtime = "r" * longest["runtime_id"]
    installation = "i" * longest["installation_id"]

    placements = {
        "lead_host": HostPlacement(
            runtime, teams[:1], partitions=every_partition(teams[:1], partitions), pools={teams[0]: pools}, installation=installation
        ),
        "worker_host": HostPlacement(
            runtime, teams[:1], partitions=every_partition(teams[:1], partitions), pools={teams[0]: pools}, installation=installation
        ),
        "team_services": HostPlacement(
            runtime, teams[:1], partitions=every_partition(teams[:1], partitions), installation=installation
        ),
        "gateway": HostPlacement(
            runtime, teams, edges={team: routes for team in teams}, installation=installation
        ),
    }

    now_ts = int(time.time())
    issued_creds: dict[str, tuple[str, NatsSigningKey]] = {}
    measured_sizes: dict[str, tuple[int, int]] = {}
    for role_name, placement in placements.items():
        user_key = NatsSigningKey.generate("user")
        perms = host_permissions(role_document(role_name), placement)
        jwt_str = encode_user_jwt(
            signing_keys.signing_key,
            signing_keys.account_public_key,
            user_key.public_key,
            f"max-{role_name}",
            perms,
            issued_at=now_ts,
            expires_at=now_ts + 900,
        )
        jwt_bytes = len(jwt_str.encode("utf-8"))
        # Realistic NATS CONNECT line wrapping the JWT, sig, nkey, and client metadata (C06).
        connect_payload = json.dumps(
            {
                "verbose": False,
                "pedantic": False,
                "tls_required": False,
                "name": f"max-{role_name}",
                "lang": "python3",
                "version": "2.10.0",
                "protocol": 1,
                "jwt": jwt_str,
                "sig": "A" * 86,
                "nkey": user_key.public_key,
            },
            separators=(",", ":"),
        )
        connect_line_bytes = len(f"CONNECT {connect_payload}\r\n".encode("utf-8"))
        assert jwt_bytes <= max_credential_bytes, (
            f"{role_name} JWT ({jwt_bytes} B) exceeds max_credential_bytes ({max_credential_bytes} B)"
        )
        assert connect_line_bytes <= max_control_line, (
            f"{role_name} CONNECT line ({connect_line_bytes} B) exceeds max_control_line ({max_control_line} B)"
        )
        issued_creds[role_name] = (jwt_str, user_key)
        measured_sizes[role_name] = (jwt_bytes, connect_line_bytes)

    logger.info(
        "Measured real operator-mode JWT & CONNECT line byte sizes (max_credential_bytes=%d, max_control_line=%d): %s",
        max_credential_bytes,
        max_control_line,
        {role: {"jwt_bytes": jb, "connect_line_bytes": cb} for role, (jb, cb) in measured_sizes.items()},
    )

    # Boot real operator-mode NATS 2.15.3 with write_local_nats_server_config(partitions=96) and verify all 4 connect.
    service_root = tmp_path / "nats_scale"
    store_dir = service_root / "data"
    store_dir.mkdir(parents=True)
    op_conf = write_local_nats_server_config(
        service_root,
        operator_keys=op_keys,
        account_signing_keys=signing_keys,
        partitions=partitions,
    )
    port = _free_port()
    nats_url = f"nats://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [nats_bin, "-c", str(op_conf), "-a", "127.0.0.1", "-p", str(port), "-js", "-sd", str(store_dir)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        await _wait_tcp(port)
        admin_key = NatsSigningKey.generate("user")
        admin_jwt = encode_user_jwt(
            signing_keys.signing_key,
            signing_keys.account_public_key,
            admin_key.public_key,
            "scale-admin",
            None,
            issued_at=now_ts,
            expires_at=now_ts + 900,
        )
        async with AsyncExitStack() as stack:
            admin_src = NatsJwtCredentialSource(admin_jwt, admin_key)
            admin_nc = await nats.connect(
                nats_url,
                user_jwt_cb=admin_src.user_jwt_cb,
                signature_cb=admin_src.signature_cb,
                allow_reconnect=False,
                connect_timeout=5,
            )
            stack.push_async_callback(admin_nc.close)
            js = admin_nc.jetstream()
            team = teams[0]
            last_part = partitions - 1
            await js.add_stream(config=stream_config(POOL_STREAM, team))
            await js.add_consumer(consumer_stream("pool", team), config=consumer_config("pool", team, pool=pools[-1]))
            await js.add_stream(config=stream_config(PARTITION_STREAM, team, last_part))
            agent = next(f"a{i}" for i in range(10_000) if agent_partition(team, f"a{i}", partitions) == last_part)
            await js.add_consumer(
                consumer_stream("agent_inbox", team, last_part),
                config=consumer_config("agent_inbox", team, agent=agent),
            )

            for role_name, (jwt_str, user_key) in issued_creds.items():
                src = NatsJwtCredentialSource(jwt_str, user_key)
                nc = await nats.connect(
                    nats_url,
                    name=f"live-{role_name}",
                    inbox_prefix=f"_INBOX.{runtime}".encode("utf-8"),
                    user_jwt_cb=src.user_jwt_cb,
                    signature_cb=src.signature_cb,
                    allow_reconnect=False,
                    connect_timeout=5,
                )
                stack.push_async_callback(nc.close)
                if role_name in {"lead_host", "worker_host"}:
                    rjs = nc.jetstream()
                    pool_info = await rjs.consumer_info(
                        consumer_stream("pool", team), consumer_name("pool", team, pool=pools[-1])
                    )
                    part_info = await rjs.consumer_info(
                        consumer_stream("agent_inbox", team, last_part),
                        consumer_name("agent_inbox", team, agent=agent),
                    )
                    assert pool_info.num_pending == 0 and part_info.num_pending == 0
                elif role_name == "team_services":
                    last_stream = consumer_stream("agent_inbox", team, last_part)
                    resp = json.loads((await nc.request(f"$JS.API.STREAM.INFO.{last_stream}", b"", timeout=3)).data)
                    assert "error" not in resp and resp["config"]["name"] == last_stream
    finally:
        _stop_proc(proc)

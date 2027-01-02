"""Live operator-mode NATS 2.15.3 end-to-end verification for Phase 4 Step 7 (A5).

Runs real operator-mode ``nats-server`` v2.15.3 with per-role user JWTs generated from
``contracts/messages/v1/generated/permissions/*.json``, real ``OBJ_UA1_BLOBS`` object
store, real ``BlobService``, real ``TeamWorkInbox`` (``TeamChangeReviewService``,
``TeamAccessRequestService``, ``TeamAccessDecisionService``, ``TeamCustodyService``),
real ``GatewayProtocol1WorkBridge`` + ``GatewayAccessInbox`` (with
``authorization_enabled=False`` proving change reviews work without Cedar), and real
``AgentProtocol1WorkBridge``:

1. End-to-end ``use_change`` round-trip over real NATS + ``OBJ_UA1_BLOBS``:
   - Conflict case seeded in ``change_cases`` -> lead sends signed
     ``access.request(what.type='change_review')`` over ``work.team`` ->
     ``TeamChangeReviewService`` writes redacted brief JSON to real ``OBJ_UA1_BLOBS``,
     emits ``access.decision(waiting, decider='person')`` to ``work.control.<lead>``
     and ``access.review(open, decider.type='person', brief=blob_ref)`` to
     ``work.edge.web``.
   - Gateway receives ``access.review(open)``, claims announcement once (strict
     person-only visibility: visible to Alice, hidden from Admin), and verifies
     the brief blob is readable from ``OBJ_UA1_BLOBS`` with matching SHA-256.
   - Admin trying to decide via ``GatewayAccessInbox`` is refused; even a raw
     admin-signed ``access.resolved`` sent over NATS is refused with
     ``access.review(refused, code='not_the_decider')`` while the case stays ``asked``.
   - Alice decides ``use_change`` with note -> signed ``access.resolved`` over NATS ->
     ``TeamChangeReviewService`` records ``used`` and sends
     ``access.decision(change_decided, choice='use_change', seen_version=..., note=...)``
     to lead and ``access.review(decided, choice='use_change')`` to gateway.
   - Single-use ``use_change`` consumption verified against ``storage.change_ledger.check_change``.

2. End-to-end ``stop_request``, ``withdrawn_by_message``, and R3 schedule-aware expiry
   over real operator-mode NATS 2.15.3:
   - ``stop_request`` emits ``access.decision(change_decided, stop_request)`` +
     ``access.review(decided, stop_request)`` and invokes ``TeamTaskStopper.stop_root_tree``.
   - Person message in thread sends ``access.resolved(withdrawn_by_message)`` over NATS ->
     ``access.decision(withdrawn, by='person_message')`` + ``access.review(closed, withdrawn)``.
   - R3 short-interval schedule caps expiry at ``schedule.next_fire_at`` (< 2d); advancing
     clock past expiry triggers ``sweep_expired_reviews()`` ->
     ``access.decision(change_not_decided)`` + ``access.review(closed, expired)`` over NATS.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Mapping, Optional

import pytest
from nats.js.api import StreamConfig
from strands.interrupt import InterruptException

from access_control.authority_verifier import (
    AuthorityTokenVerifier,
    use_process_verifier,
)
from custom_transport.protocol1.ids import new_message_id
from access_control.decisions import HandDownRefused
from access_control.people_directory import PeopleDirectory
from assistant_gateway.access_inbox import (
    GatewayAccessInbox,
    GatewayAccessInboxSettings,
)
from assistant_gateway.access_setup import MembershipRoles
from assistant_gateway.application.access_reviews import CHANGE_REVIEW_CHOICES
from assistant_gateway.application.delivery_projection import ResolvedProtocol1Delivery
from assistant_gateway.protocol1_work import GatewayProtocol1WorkBridge
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentTurnExecutionState,
)
from custom_agents.change_review_runtime import resume_decided_change_reviews
from custom_agents.conversation_store import ConversationStore
from custom_agents.protocol1_control_work import (
    DecodedAccessDecision,
    Protocol1ControlCoordinator,
)
from custom_agents.protocol1_work import (
    AgentProtocol1WorkBridge,
    create_agent_protocol1_work_bridge,
)
from custom_agents.schedule_store import ScheduleStore
from custom_agents.task_human_interaction_blockers import (
    get_human_interaction_blocker,
    record_human_interaction_blocker,
)
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import (
    CHANGE_REVIEW_CASE_ID_KEY,
    CHANGE_REVIEW_INTERRUPT_KIND,
    CHANGE_REVIEW_REQUEST_ID_KEY,
    Task,
)
from custom_messages.enums import (
    ChangeRecordKind,
    ChangeRefusal,
    MessageMetaType,
    ProgressState,
    RequesterType,
    ScheduleManagementClass,
)
from custom_messages.wire.queues import object_store_stream_config, object_store_streams
from custom_tools.providers.change_review import ask_about_change
from custom_tools.runtime_context import set_agent_ref, task_work
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.blobs import get_blob, sha256_unpadded
from custom_transport.protocol1.contract_files import transport as contract_transport
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.live import LiveHost, utc_now
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from storage.access_repository import AccessRepository
from storage.blob_index_repository import BlobIndexRepository
from storage.change_cases import ChangeCaseRecord, ChangeCaseStore
from storage.change_ledger import (
    CaseState,
    ChangeRefused,
    ChangeRequestStore,
    ChangeType,
    ChangeWriter,
    ChangeWriterKind,
    PlannedChange,
    RecordRef,
    check_change,
    open_request,
    record_change,
    save_review,
    work_writer,
)
from storage.change_ledger_schema import ensure_ledger_tables
from storage.config import SqliteStorageSettings, StorageSettings
from storage.pinned_memory_changes import MemoryWriter
from storage.pinned_memory_repository import (
    create_pinned_memory_repository,
    pinned_memory_record_digest,
)
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import (
    Protocol1ReplayLedger,
    ReplayAdmission,
    ReplayStatus,
)
from storage.schedule_changes import ScheduleWriter
from storage.sql_dialect import SQLITE
from storage.sqlite_connection import connect_sqlite
from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository
from team_services.access_decisions import TeamAccessDecisionService
from team_services.access_requests import TeamAccessRequestService
from team_services.blobs import BlobService
from team_services.change_reviews import TeamChangeReviewService, schedule_aware_expiry
from team_services.custody import TeamCustodyService
from team_services.team_view import TeamViewTaskWriter
from team_services.work_inbox import TeamWorkInbox
from tests.queue_limits_support import queue_limits
from tests.test_live_delegation_custody import (
    ADMIN_ID,
    ADMIN_REF,
    ALICE_ID,
    ALICE_REF,
    LEAD_AGENT_ID,
    _admit_into_tm,
    _issue_live_trust,
    _run_in_stack,
    _seed_people,
    _wait_until,
)
from tests.test_live_message_contract import (
    INSTALLATION,
    TEAM,
    connect,
    isolated_broker,  # noqa: F401 - pytest fixture
)
from tests.test_live_step7b_stops_handbacks import _provision_step7b_topology
from ua_kernel.gateway_domain.message_types import ACCESS_REVIEW_MESSAGE_TYPE
from ua_kernel.gateway_domain.protocol1_ports import GatewayAccessResolvedDispatch
from ua_kernel.gateway_domain.sessions import SessionRecord
from ua_kernel.instance_layout import InstanceLayout

pytestmark = [pytest.mark.integration, pytest.mark.live, pytest.mark.nats]

LEAD_TYPE = "TeamArchitect"
ALICE_DELIVERY_REF = "dr_Phase4Step7LiveAliceRef00000000001"
LOGGER = logging.getLogger("test.live_phase4_step7")
_MIN_NATS_VERSION = (2, 15, 3)


@pytest.fixture(scope="module", autouse=True)
def _require_nats_server_2_15_3() -> None:
    """Fail loudly (never silently skip) if nats-server is absent or older than 2.15.3 (A5)."""

    binary = os.environ.get("LIVE_TEST_NATS_SERVER") or shutil.which("nats-server")
    if not binary:
        pytest.fail("A5 requires nats-server >= 2.15.3 on PATH or LIVE_TEST_NATS_SERVER; none found.")
    proc = subprocess.run([binary, "--version"], capture_output=True, text=True, check=False)
    output = f"{proc.stdout} {proc.stderr}".strip()
    match = re.search(r"v?(\d+)\.(\d+)\.(\d+)", output)
    if proc.returncode != 0 or match is None:
        pytest.fail(f"Could not determine nats-server version from {binary!r}: {output!r}")
    version = tuple(int(part) for part in match.groups())
    if version < _MIN_NATS_VERSION:
        pytest.fail(f"A5 requires nats-server >= 2.15.3, found {version} from {binary!r}.")


class _IdentityStore:
    def __init__(self, roles: dict[str, str]) -> None:
        self._roles = roles

    def get_gateway_user(self, person_id: str) -> Any:
        return SimpleNamespace(status="active", display_name=person_id) if person_id in self._roles else None

    def list_team_memberships(self, person_id: str, status: str = "active") -> list[Any]:
        role = self._roles.get(person_id)
        return [SimpleNamespace(team_id=TEAM, role=role)] if role else []


class _LiveStopper:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def stop_root_tree(self, **kwargs: Any) -> None:
        self.calls.append(kwargs)


@dataclass
class _Phase4Step7LiveEnv:
    tmp_path: Path
    storage: StorageSettings
    clock_offset: list[timedelta]
    gw_id: HostIdentity
    lead_id: HostIdentity
    access_repo: AccessRepository
    custody_repo: TeamCustodyRepository
    case_store: ChangeCaseStore
    schedule_store: ScheduleStore
    change_reviews: TeamChangeReviewService
    gw_bridge: GatewayProtocol1WorkBridge
    gw_inbox: GatewayAccessInbox
    lead_bridge: AgentProtocol1WorkBridge
    gw_js: Any
    stopper: _LiveStopper
    lead_decisions: list[DecodedAccessDecision] = field(default_factory=list)
    gateway_reviews: list[dict[str, Any]] = field(default_factory=list)
    gateway_deliveries: list[Any] = field(default_factory=list)

    def now(self) -> datetime:
        return utc_now() + self.clock_offset[0]


@asynccontextmanager
async def _phase4_step7_live_env(
    broker: Any,
    tmp_path: Path,
    *,
    tag: str,
) -> AsyncIterator[_Phase4Step7LiveEnv]:
    clock_offset = [timedelta(0)]

    def _clock() -> datetime:
        return utc_now() + clock_offset[0]

    now = _clock()
    trust_env = _issue_live_trust(tmp_path / f"trust_{tag}", now)
    layout = InstanceLayout.at(tmp_path / f"inst_{tag}")
    layout.root.mkdir(parents=True, exist_ok=True)
    layout.workspaces_dir.mkdir(parents=True, exist_ok=True)

    db_path = tmp_path / f"p4s7_{tag}.db"
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    access_repo = _seed_people(storage, now)
    custody_repo = TeamCustodyRepository(storage)
    case_store = ChangeCaseStore(storage)
    schedule_store = ScheduleStore(storage_settings=storage)
    people = PeopleDirectory(access_repo, team_id=TEAM)
    person_refs = {ADMIN_ID: ADMIN_REF, ALICE_ID: ALICE_REF}

    async with AsyncExitStack() as stack:
        admin = await connect(stack, broker, "admin")
        gw_conn = await connect(stack, broker, "gateway")
        lead_conn = await connect(stack, broker, "lead")
        services_conn = await connect(stack, broker, "services")

        await _provision_step7b_topology(admin, agents=(LEAD_AGENT_ID,))
        transport = contract_transport()
        (blob_stream,) = object_store_streams(transport)
        stream_cfg = object_store_stream_config(transport, blob_stream, queue_limits(blobs=16 * 1024 * 1024))
        await admin.nc.jetstream().add_stream(config=StreamConfig.from_response(stream_cfg))

        gw_trust = trust_env["make_store"]("gw")
        lead_trust = trust_env["make_store"]("lead")
        ts_trust = trust_env["make_store"]("ts")

        stack.enter_context(
            use_process_verifier(AuthorityTokenVerifier(trust=lambda: ts_trust.store, people=access_repo))
        )

        gw_live = LiveHost(gw_conn.nc, trust_env["gw_id"], gw_trust, clock=utc_now)
        lead_live = LiveHost(lead_conn.nc, trust_env["lead_id"], lead_trust, clock=utc_now)
        ts_live = LiveHost(services_conn.nc, trust_env["ts_id"], ts_trust, clock=utc_now)

        # 1. Gateway bridge + Inbox (authorization_enabled=False proves R2/R3 work without Cedar)
        gw_db = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / f"gw_{tag}.db")))
        gw_outbox = Protocol1DurableOutbox(
            repository=Protocol1DurableOutboxRepository(gw_db),
            js=gw_conn.nc.jetstream(),
            owner_scope=f"gateway:{TEAM}:web",
            identity_provider=lambda: trust_env["gw_id"],
            clock=utc_now,
        )
        alice_session = SessionRecord(
            session_key="webchat:alice",
            session_alias="alice",
            conversation_id="conv-alice-live",
            last_task_id=None,
            manager_agent_id=LEAD_AGENT_ID,
            channel_name="webchat",
            user_id="alice",
            chat_id="chat-alice-live",
            thread_id=None,
            status="active",
            created_at=now.isoformat(),
            updated_at=now.isoformat(),
            owner_canonical_user_id=ALICE_ID,
        )
        resolved_target = ResolvedProtocol1Delivery(
            session_key="webchat:alice",
            session=alice_session,
            delivery_ref=ALICE_DELIVERY_REF,
            conversation_id="conv-alice-live",
            correlation_id="corr-alice-live",
            scheduled_job_id=None,
            original_message_id=None,
            owner_canonical_user_id=ALICE_ID,
            request_record=None,
        )
        gw_reviews: list[dict[str, Any]] = []
        gw_deliveries: list[Any] = []
        gw_inbox_holder: list[GatewayAccessInbox] = []

        async def _on_access_review(body: Mapping[str, Any]) -> None:
            gw_reviews.append(dict(body))
            if gw_inbox_holder:
                await gw_inbox_holder[0].handle_wire_access_review(body)

        async def _emit(ev: Any) -> None:
            gw_deliveries.append(ev)

        gw_bridge = GatewayProtocol1WorkBridge(
            team_id=TEAM,
            edge_ids=("web",),
            outbox=gw_outbox,
            replay_ledger=Protocol1ReplayLedger(gw_db, receiver_scope=f"gateway:{TEAM}:web"),
            projection=SimpleNamespace(resolve_protocol1_delivery=lambda **_k: resolved_target),  # type: ignore[arg-type]
            requests=SimpleNamespace(get_by_task_id=lambda _tid: None),  # type: ignore[arg-type]
            manager_client=SimpleNamespace(handle_response=lambda _env: None),  # type: ignore[arg-type]
            identity_provider=lambda: trust_env["gw_id"],
            admin_targets_resolver=lambda: (),
            on_access_review=_on_access_review,
            clock=utc_now,
        )
        gw_inbox = GatewayAccessInbox(
            settings=GatewayAccessInboxSettings(
                team_id=TEAM,
                instance_name="p4s7-live",
                lead_agent_type=LEAD_TYPE,
                inbox_url="https://ua.example/webchat",
                instance_root=layout.root,
                storage_settings=storage,
                cedar_binary=None,
                authorization_enabled=False,
            ),
            memberships=MembershipRoles(_IdentityStore({ADMIN_ID: "owner", ALICE_ID: "member"})),
            session_repository=SimpleNamespace(
                get_session_by_conversation_id=lambda cid: alice_session if cid == "conv-alice-live" else None
            ),
            proactive_session=lambda: None,
            emit_delivery_event=_emit,
            protocol1_work=gw_bridge,
            person_ref_resolver=person_refs.get,
            session_by_delivery_ref=lambda ref: alice_session if ref == ALICE_DELIVERY_REF else None,
        )
        gw_inbox_holder.append(gw_inbox)
        await _run_in_stack(
            stack,
            lambda stop: gw_bridge.run(SimpleNamespace(live=gw_live, identity=trust_env["gw_id"], nc=gw_conn.nc), stop),
        )

        # 2. team_services with real BlobService + TeamChangeReviewService + schedule_aware_expiry
        ts_outbox = Protocol1DurableOutbox(
            repository=Protocol1DurableOutboxRepository(storage),
            js=services_conn.nc.jetstream(),
            owner_scope=f"team_services:{TEAM}",
            identity_provider=lambda: trust_env["ts_id"],
            clock=utc_now,
        )
        ts_replay = Protocol1ReplayLedger(storage, receiver_scope=f"team_services:{TEAM}")
        blob_service = BlobService(
            repository=BlobIndexRepository(storage),
            people=people,
            js=services_conn.nc.jetstream(),
            team_id=TEAM,
            retention_days=7,
            clock=utc_now,
            logger=LOGGER,
        )
        stopper = _LiveStopper()
        change_reviews = TeamChangeReviewService(
            team_id=TEAM,
            cases=case_store,
            people=people,
            custody_repository=custody_repo,
            outbox_fn=lambda: ts_outbox,
            installation_fn=lambda: INSTALLATION,
            replay_ledger=ts_replay,
            blobs=blob_service,
            stopper=stopper,
            edges_fn=lambda: ("web",),
            expiry_for_case=schedule_aware_expiry(schedule_store, logger=LOGGER),
            clock=_clock,
            logger=LOGGER,
        )
        ts_access_requests = TeamAccessRequestService(
            team_id=TEAM,
            requests_fn=lambda: (_ for _ in ()).throw(AssertionError("Cedar not used for change reviews")),
            people=people,
            custody_repository=custody_repo,
            outbox_fn=lambda: ts_outbox,
            installation_fn=lambda: INSTALLATION,
            replay_ledger=ts_replay,
            authorization_enabled_fn=lambda: False,
            change_reviews=change_reviews,
            clock=_clock,
        )
        ts_access_decisions = TeamAccessDecisionService(
            team_id=TEAM,
            access_repository=access_repo,
            people=people,
            custody_repository=custody_repo,
            outbox_fn=lambda: ts_outbox,
            installation_fn=lambda: INSTALLATION,
            replay_ledger=ts_replay,
            change_reviews=change_reviews,
            clock=_clock,
        )
        ts_conversations = ConversationStore(
            str(tmp_path / f"ts_conv_{tag}.db"),
            artifacts_dir=tmp_path / f"ts_art_{tag}",
            storage_settings=storage,
        )
        ts_team_view = TeamViewTaskWriter(
            team_id=TEAM,
            records_fn=lambda: None,
            repository=custody_repo,
            clock=utc_now,
        )
        ts_custody = TeamCustodyService(
            team_id=TEAM,
            repository=custody_repo,
            team_view=ts_team_view,
            outbox_fn=lambda: ts_outbox,
            installation_fn=lambda: INSTALLATION,
            people=people,
            edges_fn=lambda: ("web",),
            clock=utc_now,
        )
        ts_inbox = TeamWorkInbox(
            team_id=TEAM,
            live_fn=lambda: ts_live,
            conversations=ts_conversations,
            outbox_repository=Protocol1DurableOutboxRepository(storage),
            replay_ledger=ts_replay,
            custody=ts_custody,
            access_decisions=ts_access_decisions,
            access_requests=ts_access_requests,
            outbox=ts_outbox,
            clock=utc_now,
        )
        await _run_in_stack(stack, lambda stop: ts_inbox.run(stop))

        # 3. Lead AgentProtocol1WorkBridge capturing delivered access.decision frames
        lead_tm = TaskManager(db_path=str(tmp_path / f"lead_tm_{tag}.db"))
        lead_db = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / f"lead_b_{tag}.db")))
        lead_replay = Protocol1ReplayLedger(lead_db, receiver_scope=f"agent:{LEAD_AGENT_ID}:{tag}")
        lead_decisions: list[DecodedAccessDecision] = []

        async def _lead_on_access_decision(
            decoded: DecodedAccessDecision,
            _verified: Any,
            adm: ReplayAdmission,
            _taken_over: Optional[str] = None,
        ) -> ReplayStatus:
            lead_decisions.append(decoded)
            return lead_replay.record_standalone(adm)

        lead_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=LEAD_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(lead_db),
            replay_ledger=lead_replay,
            js=lead_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:{trust_env['lead_id'].runtime}",
            identity_provider=lambda: trust_env["lead_id"],
            on_task_request=lambda d, adm: _admit_into_tm(lead_tm, d, lead_replay, adm)[1],  # type: ignore[arg-type,return-value]
            on_access_decision=_lead_on_access_decision,
            control_coordinator=Protocol1ControlCoordinator(agent_id=LEAD_AGENT_ID),
            team_custody_repo=custody_repo,
            agent_role="lead",
            inbox_ready=lambda: True,
            clock=utc_now,
        )
        await _run_in_stack(
            stack,
            lambda stop: lead_bridge.run(
                SimpleNamespace(live=lead_live, identity=trust_env["lead_id"], nc=lead_conn.nc), stop
            ),
        )

        yield _Phase4Step7LiveEnv(
            tmp_path=tmp_path,
            storage=storage,
            clock_offset=clock_offset,
            gw_id=trust_env["gw_id"],
            lead_id=trust_env["lead_id"],
            access_repo=access_repo,
            custody_repo=custody_repo,
            case_store=case_store,
            schedule_store=schedule_store,
            change_reviews=change_reviews,
            gw_bridge=gw_bridge,
            gw_inbox=gw_inbox,
            lead_bridge=lead_bridge,
            gw_js=gw_conn.nc.jetstream(),
            stopper=stopper,
            lead_decisions=lead_decisions,
            gateway_reviews=gw_reviews,
            gateway_deliveries=gw_deliveries,
        )


def _register_custody_and_auth(
    env: _Phase4Step7LiveEnv,
    *,
    task_id: str,
    request_id: str,
    schedule_id: Optional[str] = None,
    conversation_id: Optional[str] = "conv-alice-live",
    delivery_ref: Optional[str] = ALICE_DELIVERY_REF,
) -> tuple[dict[str, Any], datetime]:
    now = env.now()
    env.custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id=task_id,
            root_task_id=task_id,
            parent_task_id=None,
            request_id=request_id,
            task_number=1,
            origin="scheduled" if schedule_id else "person_request",
            requester_id="web",
            requester_target="edge",
            target_kind="agent",
            target_id=LEAD_AGENT_ID,
            dispatch_message_id=new_message_id(),
            authority_token=None,
            person_ref=ALICE_REF,
            schedule_id=schedule_id,
            objective_id=None,
            delivery_ref=delivery_ref,
            conversation_id=conversation_id,
            copy_expires_at=now + timedelta(days=7),
            now=now,
        )
    )
    env.custody_repo.process_claim(
        team_id=TEAM,
        task_id=task_id,
        claimant_agent_id=LEAD_AGENT_ID,
        claimant_runtime_id=env.lead_id.runtime,
        claimant_agent_type=LEAD_TYPE,
        claimant_roles=frozenset({"lead_host"}),
        claimant_agent_types=frozenset({LEAD_TYPE}),
        claimant_session_role="lead",
        claimant_session_id="sess_lead",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now,
    )
    auth = root_task_token(
        env.gw_id,
        team=TEAM,
        root_task_id=task_id,
        request_id=request_id,
        person_ref=ALICE_REF,
        issued=utc_now(),
    )
    return auth, now


def _seed_live_case_and_custody(
    env: _Phase4Step7LiveEnv,
    *,
    task_id: str,
    request_id: str,
    record_key: str,
    schedule_id: Optional[str] = None,
    conversation_id: Optional[str] = "conv-alice-live",
    delivery_ref: Optional[str] = ALICE_DELIVERY_REF,
) -> tuple[ChangeCaseRecord, dict[str, Any]]:
    auth, now = _register_custody_and_auth(
        env,
        task_id=task_id,
        request_id=request_id,
        schedule_id=schedule_id,
        conversation_id=conversation_id,
        delivery_ref=delivery_ref,
    )
    ref = RecordRef(kind=ChangeRecordKind.FILE, key=record_key)
    with connect_sqlite(env.storage.sqlite_path) as conn:
        conn.begin_write()
        ensure_ledger_tables(conn, SQLITE)
        open_request(conn, SQLITE, team_id=TEAM, request_id=request_id, person_id=ALICE_ID, root_task_id=task_id, now=now)
        record_change(
            conn,
            SQLITE,
            team_id=TEAM,
            writer=ChangeWriter(ChangeWriterKind.PERSON, person_id=ALICE_ID),
            change=PlannedChange(
                record=ref,
                change_type=ChangeType.CHANGE,
                label=record_key.rsplit("/", 1)[-1],
                fields=frozenset({"content"}),
                current={"content": "v1"},
                planned={"content": "person-v2"},
                current_version="v1",
            ),
            version="v2",
            now=now + timedelta(seconds=1),
        )
        review = None
        try:
            check_change(
                conn,
                SQLITE,
                team_id=TEAM,
                writer=work_writer(
                    person_id=ALICE_ID, request_id=request_id, checked=True, scheduled=bool(schedule_id)
                ),
                change=PlannedChange(
                    record=ref,
                    change_type=ChangeType.CHANGE,
                    label=record_key.rsplit("/", 1)[-1],
                    fields=frozenset({"content"}),
                    current={"content": "person-v2"},
                    planned={"content": "agent-v3"},
                    current_version="v2",
                ),
                now=now + timedelta(seconds=2),
            )
        except ChangeRefused as exc:
            review = exc.review
        assert review is not None
        save_review(conn, SQLITE, review)
        conn.commit()
    case = env.case_store.get_case(TEAM, review.case_id)
    assert case is not None
    return case, auth


async def _invoke_ask_about_change_tool(
    env: _Phase4Step7LiveEnv,
    *,
    task_id: str,
    case_id: str,
    question: str,
    authority: dict[str, Any],
    tool_use_id: str,
) -> str:
    """Call the real ``ask_about_change`` Strands tool over real operator-mode NATS and return its review request_id."""

    loop = asyncio.get_running_loop()
    task_info = SimpleNamespace(
        task=Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="Live change review"),
        meta=MessageMeta(
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(
                canonical_user_id=ALICE_ID,
                delivery_ref=ALICE_DELIVERY_REF,
                task_context=authority,
            ),
            protocol1_authority_token=authority,
        ),
    )
    fake_agent = SimpleNamespace(
        id=LEAD_AGENT_ID,
        team_id=TEAM,
        named_agent_type=LEAD_TYPE,
        storage_settings=env.storage,
        protocol1=AgentProtocol1Collaborators(work_bridge=env.lead_bridge),
        turn_execution=AgentTurnExecutionState(runtime_loop=loop),
        should_exit=asyncio.Event(),
        pending_work=AgentPendingWorkState(owned_tasks=set()),
        task_manager=SimpleNamespace(
            storage_settings=env.storage,
            get_task_info=lambda tid: task_info if tid == task_id else None,
        ),
    )

    class _InterruptContext:
        tool_use = {"toolUseId": tool_use_id}

        def interrupt(self, name: str, *, reason: Any) -> Any:
            raise InterruptException(SimpleNamespace(id=f"int_{tool_use_id}", name=name, reason=reason))

    def _run_tool() -> str:
        set_agent_ref(fake_agent)
        try:
            with task_work(task_id):
                try:
                    out = ask_about_change(case_id=case_id, question=question, tool_context=_InterruptContext())
                except InterruptException as exc:
                    reason = exc.interrupt.reason
                    assert reason["kind"] == CHANGE_REVIEW_INTERRUPT_KIND
                    assert reason[CHANGE_REVIEW_CASE_ID_KEY] == case_id
                    return str(reason[CHANGE_REVIEW_REQUEST_ID_KEY])
            raise AssertionError(
                f"ask_about_change should raise InterruptException while waiting for person decision; got {out!r}"
            )
        finally:
            set_agent_ref(None)

    return await asyncio.to_thread(_run_tool)


@pytest.mark.asyncio
async def test_live_phase4_step7_memory_and_schedule_conflicts_ask_and_decisions(
    isolated_broker: Any,  # noqa: F811 - pytest fixture
    tmp_path: Path,
) -> None:
    """Real operator-mode NATS 2.15.3 E2E: memory + schedule collisions, disjoint vs ask_about_change, use_change + keep_current."""

    async with _phase4_step7_live_env(isolated_broker, tmp_path, tag="use_change") as env:
        now = env.now()
        # --- Part A: Concurrent requests collide on a real memory fact ---
        mem_store = create_pinned_memory_repository(env.storage)
        reqs = ChangeRequestStore(env.storage)
        person_mem_writer = MemoryWriter(
            team_id=TEAM, writer=ChangeWriter(ChangeWriterKind.PERSON, person_id=ALICE_ID)
        )
        created = mem_store.create_usermem(
            canonical_user_id=ALICE_ID,
            fact_text="Flight departs Tuesday 09:00.",
            tags=["travel"],
            capacity=10,
            writer=person_mem_writer,
        )
        mem_id = created.fact.memory_id

        auth_mem_a, _ = _register_custody_and_auth(env, task_id="task_live_mem_a", request_id="work_live_mem_a")
        reqs.open(team_id=TEAM, request_id="work_live_mem_a", person_id=ALICE_ID, root_task_id="task_live_mem_a", now=now)
        reqs.open(team_id=TEAM, request_id="work_live_mem_b", person_id=ALICE_ID, root_task_id="task_live_mem_b", now=now)
        writer_mem_a = MemoryWriter(
            team_id=TEAM, writer=work_writer(person_id=ALICE_ID, request_id="work_live_mem_a", checked=True)
        )
        writer_mem_b = MemoryWriter(
            team_id=TEAM, writer=work_writer(person_id=ALICE_ID, request_id="work_live_mem_b", checked=True)
        )

        def _mem_fact() -> Any:
            return next(r for r in mem_store.list_usermem(canonical_user_id=ALICE_ID) if r.memory_id == mem_id)

        # Request B updates fact_text
        mem_store.replace_usermem(
            canonical_user_id=ALICE_ID,
            memory_id=mem_id,
            fact_text="Flight departs Wednesday 11:00.",
            writer=writer_mem_b,
            expected_record_digest=pinned_memory_record_digest(_mem_fact()),
        )

        # Request A attempts overlapping edit -> CHANGE_CONFLICT with brief
        with pytest.raises(ChangeRefused) as first_err:
            mem_store.replace_usermem(
                canonical_user_id=ALICE_ID,
                memory_id=mem_id,
                fact_text="Flight departs Thursday 14:00.",
                writer=writer_mem_a,
                expected_record_digest=pinned_memory_record_digest(_mem_fact()),
            )
        assert first_err.value.reason is ChangeRefusal.CHANGE_CONFLICT
        assert first_err.value.details["brief"]["now"] == {"fact_text": "Flight departs Wednesday 11:00."}

        # Disjoint edit (tags only, untouched by Request B) succeeds!
        mem_store.replace_usermem(
            canonical_user_id=ALICE_ID,
            memory_id=mem_id,
            tags=["travel", "confirmed"],
            writer=writer_mem_a,
            expected_record_digest=pinned_memory_record_digest(_mem_fact()),
        )
        assert _mem_fact().tags == ["travel", "confirmed"]

        # Overlapping edit on fact_text -> NEEDS_PERSON_DECISION with case_id
        current_mem_digest = pinned_memory_record_digest(_mem_fact())
        with pytest.raises(ChangeRefused) as overlap_err:
            mem_store.replace_usermem(
                canonical_user_id=ALICE_ID,
                memory_id=mem_id,
                fact_text="Flight departs Thursday 14:00.",
                writer=writer_mem_a,
                expected_record_digest=current_mem_digest,
            )
        assert overlap_err.value.reason is ChangeRefusal.NEEDS_PERSON_DECISION
        mem_case_id = str(overlap_err.value.details["case_id"])
        mem_case = env.case_store.get_case(TEAM, mem_case_id)
        assert mem_case is not None

        # Real ask_about_change Strands tool sends signed access.request(change_review) over real NATS!
        review_req_id = await _invoke_ask_about_change_tool(
            env,
            task_id="task_live_mem_a",
            case_id=mem_case_id,
            question="Flight memory changed outside this request. Keep Wednesday or use Thursday?",
            authority=auth_mem_a,
            tool_use_id="toolu_live_mem_1",
        )

        # Gateway receives access.review(open) over NATS, announces once, and blob is readable from OBJ_UA1_BLOBS!
        await _wait_until(
            lambda: any(
                r.get("request_id") == review_req_id and r.get("state", {}).get("type") == "open"
                for r in env.gateway_reviews
            ),
            timeout=10.0,
            message="gateway access.review(open)",
        )
        open_rev = next(
            r for r in env.gateway_reviews if r.get("request_id") == review_req_id and r["state"]["type"] == "open"
        )
        assert open_rev["state"]["decider"] == {"type": "person", "delivery_ref": ALICE_DELIVERY_REF}
        assert open_rev["state"]["choices"] == list(CHANGE_REVIEW_CHOICES)
        assert "reason" not in open_rev["state"]
        brief_ref = open_rev["state"]["brief"]
        blob_bytes = await get_blob(env.gw_js, TEAM, brief_ref["sha256"])
        assert sha256_unpadded(blob_bytes) == brief_ref["sha256"]
        assert json.loads(blob_bytes.decode("utf-8"))["case_id"] == mem_case_id

        # Strict person-only visibility + C08 single announcement + F4 code-written brief rendered on card!
        await _wait_until(lambda: len(env.gateway_deliveries) == 1, timeout=5.0, message="gateway delivery")
        assert env.gateway_deliveries[0].message_type == ACCESS_REVIEW_MESSAGE_TYPE
        assert env.gateway_deliveries[0].access_request_id == review_req_id
        alice_reviews = (await env.gw_inbox.inbox(ALICE_ID))["reviews"]
        assert len(alice_reviews) == 1
        live_effects = "\n".join(alice_reviews[0]["effect"])
        assert "What changed:" in live_effects and "fact_text" in live_effects
        assert "Current values:" in live_effects and "Flight departs Wednesday 11:00." in live_effects
        assert "Planned change:" in live_effects and "Flight departs Thursday 14:00." in live_effects
        assert (await env.gw_inbox.inbox(ADMIN_ID))["reviews"] == []

        # Admin refused locally AND refused over NATS with not_the_decider!
        with pytest.raises(HandDownRefused):
            await env.gw_inbox.decide(ADMIN_ID, review_req_id, "use_change")
        await env.gw_bridge.send_access_resolved(
            GatewayAccessResolvedDispatch(
                request_id=review_req_id,
                decision_id="dec_admin_forged_1",
                choice="use_change",
                person_ref_resolver=lambda: ADMIN_REF,
                task_id="task_live_mem_a",
            )
        )
        await _wait_until(
            lambda: any(
                r.get("request_id") == review_req_id
                and r.get("state", {}).get("type") == "refused"
                and r.get("state", {}).get("code") == "not_the_decider"
                for r in env.gateway_reviews
            ),
            timeout=10.0,
            message="admin not_the_decider refusal",
        )
        assert env.case_store.get_case(TEAM, mem_case_id).state is CaseState.ASKED

        # Alice decides use_change -> real NATS access.resolved -> agent receives change_decided + gateway receives decided
        view = await env.gw_inbox.decide(ALICE_ID, review_req_id, "use_change", "Approved live!")
        assert view["status"] == "used"
        await _wait_until(
            lambda: any(
                d.request_id == review_req_id and d.state == "change_decided" for d in env.lead_decisions
            ),
            timeout=10.0,
            message="lead access.decision(change_decided)",
        )
        dec = next(d for d in env.lead_decisions if d.request_id == review_req_id and d.state == "change_decided")
        assert dec.choice == "use_change"
        assert dec.seen_version == mem_case.version_shown
        assert dec.note == "Approved live!"
        await _wait_until(
            lambda: any(
                r.get("request_id") == review_req_id and r.get("state", {}).get("type") == "decided"
                for r in env.gateway_reviews
            ),
            timeout=10.0,
            message="gateway access.review(decided)",
        )

        # Stale/mismatched planned digest rejected WITHOUT consuming the approval!
        with pytest.raises(ChangeRefused) as wrong_digest_err:
            mem_store.replace_usermem(
                canonical_user_id=ALICE_ID,
                memory_id=mem_id,
                fact_text="Different unapproved flight time Friday 18:00.",
                writer=writer_mem_a,
                expected_record_digest=current_mem_digest,
            )
        assert wrong_digest_err.value.reason is ChangeRefusal.NEEDS_PERSON_DECISION
        assert env.case_store.get_case(TEAM, mem_case_id).used_at_utc == ""

        # Exact matching planned change consumes single-use approval ONCE!
        mem_store.replace_usermem(
            canonical_user_id=ALICE_ID,
            memory_id=mem_id,
            fact_text="Flight departs Thursday 14:00.",
            writer=writer_mem_a,
            expected_record_digest=current_mem_digest,
        )
        assert _mem_fact().fact_text == "Flight departs Thursday 14:00."
        consumed = env.case_store.get_case(TEAM, mem_case_id)
        assert consumed is not None and consumed.used_at_utc != ""

        # Second write after single-use consumption is refused (even with fresh digest)!
        with pytest.raises(ChangeRefused) as second_mem_err:
            mem_store.replace_usermem(
                canonical_user_id=ALICE_ID,
                memory_id=mem_id,
                fact_text="Flight departs Friday 09:00.",
                writer=writer_mem_a,
                expected_record_digest=pinned_memory_record_digest(_mem_fact()),
            )
        assert second_mem_err.value.reason is ChangeRefusal.NEEDS_PERSON_DECISION

        # Also prove stale version rejection when record advances between approval and write!
        c_stale, auth_stale = _seed_live_case_and_custody(
            env, task_id="task_live_stale", request_id="work_live_stale", record_key="users/alice/stale.md"
        )
        stale_req_id = await _invoke_ask_about_change_tool(
            env,
            task_id="task_live_stale",
            case_id=c_stale.case_id,
            question="Use stale change?",
            authority=auth_stale,
            tool_use_id="toolu_live_stale_1",
        )
        await _wait_until(
            lambda: any(r.get("request_id") == stale_req_id and r["state"]["type"] == "open" for r in env.gateway_reviews),
            timeout=10.0,
            message="stale review open",
        )
        await env.gw_inbox.decide(ALICE_ID, stale_req_id, "use_change")
        await _wait_until(
            lambda: any(d.request_id == stale_req_id and d.state == "change_decided" for d in env.lead_decisions),
            timeout=10.0,
            message="stale review decided",
        )
        with connect_sqlite(env.storage.sqlite_path) as conn:
            conn.begin_write()
            with pytest.raises(ChangeRefused) as stale_ver_err:
                check_change(
                    conn,
                    SQLITE,
                    team_id=TEAM,
                    writer=work_writer(person_id=ALICE_ID, request_id="work_live_stale", checked=True),
                    change=PlannedChange(
                        record=RecordRef(kind=ChangeRecordKind.FILE, key="users/alice/stale.md"),
                        change_type=ChangeType.CHANGE,
                        label="stale.md",
                        fields=frozenset({"content"}),
                        current={"content": "newer-v3"},
                        planned={"content": "agent-v3"},
                        current_version="v3-advanced",
                    ),
                    now=env.now(),
                )
            assert stale_ver_err.value.reason is ChangeRefusal.NEEDS_PERSON_DECISION
            conn.rollback()
        assert env.case_store.get_case(TEAM, c_stale.case_id).used_at_utc == ""

        # --- Part B: Concurrent requests collide on a real schedule -> disjoint edit -> keep_current ---
        sched = ScheduledMessage(
            schedule_id="sched_live_conflict",
            schedule_name="Daily Brief",
            management_class=ScheduleManagementClass.USER,
            payload=Task(task_id="t_seed_s", task_type=MessageMetaType.REQUEST, problem_statement="Send daily brief"),
            payload_meta=MessageMeta(
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(canonical_user_id=ALICE_ID),
            ),
            interval_ms=3_600_000,
            next_fire_at=(now + timedelta(hours=1)).isoformat(),
            created_at=now.isoformat(),
            claim_team_id=TEAM,
        )
        env.schedule_store.add(sched, change_writer=ScheduleWriter.person(TEAM, ALICE_ID))
        auth_sc_a, _ = _register_custody_and_auth(env, task_id="task_live_sc_a", request_id="work_live_sc_a")
        reqs.open(team_id=TEAM, request_id="work_live_sc_a", person_id=ALICE_ID, root_task_id="task_live_sc_a", now=now)
        reqs.open(team_id=TEAM, request_id="work_live_sc_b", person_id=ALICE_ID, root_task_id="task_live_sc_b", now=now)
        sw_a = ScheduleWriter(team_id=TEAM, writer=work_writer(person_id=ALICE_ID, request_id="work_live_sc_a", checked=True))
        sw_b = ScheduleWriter(team_id=TEAM, writer=work_writer(person_id=ALICE_ID, request_id="work_live_sc_b", checked=True))

        base_s = env.schedule_store.get_scheduled_message("sched_live_conflict")
        assert base_s is not None
        cand_sb = base_s.model_copy(deep=True)
        cand_sb.payload.problem_statement = "Send daily brief with revenue"
        saved_sb = env.schedule_store.update(cand_sb, base=base_s, change_writer=sw_b)

        cand_sa = saved_sb.model_copy(deep=True)
        cand_sa.payload.problem_statement = "Send daily brief with alerts"
        with pytest.raises(ChangeRefused) as sc_conflict:
            env.schedule_store.update(cand_sa, base=saved_sb, change_writer=sw_a)
        assert sc_conflict.value.reason is ChangeRefusal.CHANGE_CONFLICT

        # Disjoint schedule field (repeat_count) succeeds!
        cand_disjoint = saved_sb.model_copy(deep=True)
        cand_disjoint.repeat_count = 7
        saved_disjoint = env.schedule_store.update(cand_disjoint, base=saved_sb, change_writer=sw_a)
        assert saved_disjoint.repeat_count == 7

        # Overlapping problem_statement -> NEEDS_PERSON_DECISION -> ask_about_change -> Alice decides keep_current!
        cand_overlap = saved_disjoint.model_copy(deep=True)
        cand_overlap.payload.problem_statement = "Send daily brief with alerts"
        with pytest.raises(ChangeRefused) as sc_overlap:
            env.schedule_store.update(cand_overlap, base=saved_disjoint, change_writer=sw_a)
        assert sc_overlap.value.reason is ChangeRefusal.NEEDS_PERSON_DECISION
        sc_case_id = str(sc_overlap.value.details["case_id"])

        sc_req_id = await _invoke_ask_about_change_tool(
            env,
            task_id="task_live_sc_a",
            case_id=sc_case_id,
            question="Schedule instructions changed. Keep revenue version or use alerts version?",
            authority=auth_sc_a,
            tool_use_id="toolu_live_sc_1",
        )
        await _wait_until(
            lambda: any(r.get("request_id") == sc_req_id and r["state"]["type"] == "open" for r in env.gateway_reviews),
            timeout=10.0,
            message="schedule review open",
        )
        keep_view = await env.gw_inbox.decide(ALICE_ID, sc_req_id, "keep_current", "Keep revenue brief")
        assert keep_view["status"] == "kept"
        await _wait_until(
            lambda: any(
                d.request_id == sc_req_id and d.state == "change_decided" and d.choice == "keep_current"
                for d in env.lead_decisions
            ),
            timeout=10.0,
            message="lead keep_current decision",
        )
        assert env.case_store.get_case(TEAM, sc_case_id).state is CaseState.KEPT
        # After keep_current, re-attempting the overlapping schedule update is STILL refused!
        with pytest.raises(ChangeRefused) as after_keep_err:
            env.schedule_store.update(cand_overlap, base=saved_disjoint, change_writer=sw_a)
        assert after_keep_err.value.reason is ChangeRefusal.NEEDS_PERSON_DECISION


@pytest.mark.asyncio
async def test_live_phase4_step7_stop_withdraw_restart_recovery_and_r3_schedule(
    isolated_broker: Any,  # noqa: F811 - pytest fixture
    tmp_path: Path,
) -> None:
    """Real operator-mode NATS 2.15.3: stop_request, thread withdrawal, restart recovery, and R3 scheduled flows."""

    async with _phase4_step7_live_env(isolated_broker, tmp_path, tag="lifecycle") as env:
        # 1. stop_request triggers stop_root_tree and notifies both lead and gateway
        c_stop, auth_stop = _seed_live_case_and_custody(
            env,
            task_id="task_live_stop",
            request_id="work_live_stop",
            record_key="users/alice/stop.md",
        )
        assert (
            await env.lead_bridge.send_change_review_request(
                request_id="cr_live_stop",
                task_id="task_live_stop",
                case_id=c_stop.case_id,
                question="Stop this request?",
                authority=auth_stop,
                wait_timeout_seconds=10.0,
            )
        )["state"] == "waiting"
        await env.gw_inbox.decide(ALICE_ID, "cr_live_stop", "stop_request", "Abort")
        await _wait_until(
            lambda: any(
                d.request_id == "cr_live_stop" and d.state == "change_decided" and d.choice == "stop_request"
                for d in env.lead_decisions
            ),
            timeout=10.0,
            message="lead stop_request decision",
        )
        await _wait_until(lambda: len(env.stopper.calls) == 1, timeout=5.0, message="stopper.stop_root_tree")
        assert env.stopper.calls[0]["root_task_id"] == "task_live_stop"

        # 2. Person thread message sends withdrawn_by_message over NATS
        c_msg, auth_msg = _seed_live_case_and_custody(
            env,
            task_id="task_live_msg",
            request_id="work_live_msg",
            record_key="users/alice/msg.md",
        )
        assert (
            await env.lead_bridge.send_change_review_request(
                request_id="cr_live_msg",
                task_id="task_live_msg",
                case_id=c_msg.case_id,
                question="Reply in thread?",
                authority=auth_msg,
                wait_timeout_seconds=10.0,
            )
        )["state"] == "waiting"
        withdrawn_n = await env.gw_inbox.withdraw_open_change_reviews_for_conversation(
            "conv-alice-live", person_id=ALICE_ID
        )
        assert withdrawn_n == 1
        await _wait_until(
            lambda: any(
                d.request_id == "cr_live_msg" and d.state == "withdrawn" and d.withdrawn_by == "person_message"
                for d in env.lead_decisions
            ),
            timeout=10.0,
            message="lead withdrawn(person_message) decision",
        )
        await _wait_until(
            lambda: any(
                r.get("request_id") == "cr_live_msg"
                and r.get("state", {}).get("type") == "closed"
                and r.get("state", {}).get("reason") == "withdrawn"
                for r in env.gateway_reviews
            ),
            timeout=10.0,
            message="gateway closed(withdrawn)",
        )

        # 3. Restart recovery resumes a decided wait when live interrupt session is gone
        c_rec, auth_rec = _seed_live_case_and_custody(
            env,
            task_id="task_live_restart",
            request_id="work_live_restart",
            record_key="users/alice/restart.md",
        )
        assert (
            await env.lead_bridge.send_change_review_request(
                request_id="cr_live_restart",
                task_id="task_live_restart",
                case_id=c_rec.case_id,
                question="Wait across restart?",
                authority=auth_rec,
                wait_timeout_seconds=10.0,
            )
        )["state"] == "waiting"
        tm = TaskManager(db_path=str(env.storage.sqlite_path))
        tm.set_owner_identity(LEAD_AGENT_ID, LEAD_TYPE, TEAM, LEAD_TYPE)
        tm.add_task(
            Task(task_id="task_live_restart", task_type=MessageMetaType.REQUEST, problem_statement="Recover after restart"),
            MessageHeader(from_agent_id="gateway"),
            MessageMeta(
                conversation_id="conv-alice-live",
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(
                    canonical_user_id=ALICE_ID,
                    delivery_ref=ALICE_DELIVERY_REF,
                    task_context=auth_rec,
                ),
                protocol1_authority_token=auth_rec,
            ),
            owner_person_id=ALICE_ID,
        )
        tm.update_main_task_state("task_live_restart", ProgressState.WAITING, env.now().isoformat())
        record_human_interaction_blocker(
            tm,
            "task_live_restart",
            {
                "kind": CHANGE_REVIEW_INTERRUPT_KIND,
                CHANGE_REVIEW_REQUEST_ID_KEY: "cr_live_restart",
                CHANGE_REVIEW_CASE_ID_KEY: c_rec.case_id,
                "summary": "Waiting across restart.",
            },
        )
        # Alice decides over real NATS while the restarted agent has no live interrupt session
        await env.gw_inbox.decide(ALICE_ID, "cr_live_restart", "use_change", "Proceed after restart")
        await _wait_until(
            lambda: env.case_store.get_case(TEAM, c_rec.case_id).state is CaseState.USED,
            timeout=10.0,
            message="restart case persisted USED",
        )
        restarted_agent = SimpleNamespace(
            id=LEAD_AGENT_ID,
            team_id=TEAM,
            named_agent_type=LEAD_TYPE,
            storage_settings=env.storage,
            task_manager=tm,
            turn_execution=AgentTurnExecutionState(interrupted_turn_sessions={}),
            _has_pending_work=False,
            paused=True,
            should_exit=asyncio.Event(),
        )
        resumed = await resume_decided_change_reviews(restarted_agent, now=100.0)
        assert resumed == 1
        assert get_human_interaction_blocker(tm, "task_live_restart") is None
        assert tm.get_task_info("task_live_restart").state == ProgressState.ACCEPTED

        # 4. R3 scheduled-run rule (b) conflict, Inbox-only non-delivery routing, and short-schedule expiry
        now = env.now()
        env.schedule_store.add(
            ScheduledMessage(
                schedule_id="sched_live_6h",
                schedule_name="Live 6h check",
                management_class=ScheduleManagementClass.USER,
                payload=Task(task_id="t_sched", task_type=MessageMetaType.REQUEST, problem_statement="Run 6h"),
                payload_meta=MessageMeta(
                    requester_type=RequesterType.USER_REQUESTER,
                    gateway_context=GatewayContext(canonical_user_id=ALICE_ID),
                ),
                interval_ms=6 * 3_600_000,
                next_fire_at=(now + timedelta(hours=6)).isoformat(),
                created_at=now.isoformat(),
                claim_team_id=TEAM,
            )
        )
        c_inbox, auth_inbox = _seed_live_case_and_custody(
            env,
            task_id="task_live_r3_inbox",
            request_id="work_live_r3_inbox",
            record_key="users/alice/r3_inbox_only.md",
            schedule_id="sched_live_6h",
            conversation_id=None,
            delivery_ref=None,
        )
        deliveries_before = len(env.gateway_deliveries)
        assert (
            await env.lead_bridge.send_change_review_request(
                request_id="cr_live_r3_inbox",
                task_id="task_live_r3_inbox",
                case_id=c_inbox.case_id,
                question="Inbox-only scheduled review?",
                authority=auth_inbox,
                wait_timeout_seconds=10.0,
            )
        )["state"] == "waiting"
        # No delivery_ref -> no chat edge access.review(open) and zero chat announcements,
        # yet visible in Alice's Web Chat Inbox and decidable over real NATS!
        await env.gw_inbox.run_once()
        assert len(env.gateway_deliveries) == deliveries_before
        alice_inbox_ids = {r["request_id"] for r in (await env.gw_inbox.inbox(ALICE_ID))["reviews"]}
        assert "cr_live_r3_inbox" in alice_inbox_ids
        assert all(r["request_id"] != "cr_live_r3_inbox" for r in (await env.gw_inbox.inbox(ADMIN_ID))["reviews"])
        await env.gw_inbox.decide(ALICE_ID, "cr_live_r3_inbox", "keep_current", "Keep from Inbox")
        await _wait_until(
            lambda: any(
                d.request_id == "cr_live_r3_inbox"
                and d.state == "change_decided"
                and d.choice == "keep_current"
                for d in env.lead_decisions
            ),
            timeout=10.0,
            message="lead R3 Inbox-only keep_current decision",
        )

        # Delivery-chat short-interval schedule (6h < 2d) expires via schedule_aware_expiry + sweep over NATS
        c_exp, auth_exp = _seed_live_case_and_custody(
            env,
            task_id="task_live_sched",
            request_id="work_live_sched",
            record_key="users/alice/sched.md",
            schedule_id="sched_live_6h",
            conversation_id=None,
            delivery_ref=ALICE_DELIVERY_REF,
        )
        assert (
            await env.lead_bridge.send_change_review_request(
                request_id="cr_live_exp",
                task_id="task_live_sched",
                case_id=c_exp.case_id,
                question="Short schedule conflict?",
                authority=auth_exp,
                wait_timeout_seconds=10.0,
            )
        )["state"] == "waiting"
        asked_exp = env.case_store.get_case(TEAM, c_exp.case_id)
        assert asked_exp is not None
        assert datetime.fromisoformat(asked_exp.expires_at_utc) <= now + timedelta(hours=6, minutes=1)

        env.clock_offset[0] = timedelta(hours=7)
        assert await env.change_reviews.sweep_expired_reviews() >= 1
        await _wait_until(
            lambda: any(
                d.request_id == "cr_live_exp" and d.state == "change_not_decided"
                for d in env.lead_decisions
            ),
            timeout=10.0,
            message="lead change_not_decided",
        )
        await _wait_until(
            lambda: any(
                r.get("request_id") == "cr_live_exp"
                and r.get("state", {}).get("type") == "closed"
                and r.get("state", {}).get("reason") == "expired"
                for r in env.gateway_reviews
            ),
            timeout=10.0,
            message="gateway closed(expired)",
        )

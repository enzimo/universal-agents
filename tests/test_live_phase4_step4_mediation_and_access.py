"""Live operator-mode NATS 2.15.3 end-to-end verification for Phase 4 Step 4 (A6).

Runs real operator-mode ``nats-server`` v2.15.3 with per-role user JWTs generated from
``contracts/messages/v1/generated/permissions/*.json``, real ``OBJ_UA1_BLOBS`` object
store, real ``TeamWorkInbox`` (``TeamCustodyService``, ``TeamAccessRequestService``,
``TeamAccessDecisionService``), real ``SchedulerOperations`` + ``FixedMessageScheduleRunner``,
real ``GatewayProtocol1WorkBridge`` + ``GatewayAccessInbox``, real lead/worker
``AgentProtocol1WorkBridge`` instances, and real Cedar authorization:

1. Delegated worker ``task.question`` -> lead 1-turn relay by reference (``relays_question_id``)
   to gateway (never back to worker, A1) -> person ``task.answer`` -> pre-turn direct return
   to worker (``passed_on``, 0 extra lead turns) -> worker uploads real ``UA1_BLOBS`` artifact
   and sends ``task.result(artifacts)`` -> lead pass-by-reference forward (0 rewrite turns) ->
   gateway fetches blob bytes from ``OBJ_UA1_BLOBS`` and delivers the answer + staged file.
2. ``decisions_ahead`` (``forward_result_to_person``): worker ``task.result`` copy on ``work.team``
   causes ``TeamCustodyService`` to close root custody, forward signed root ``task.result``
   directly to ``work.edge.web`` with 0 lead model turns, and emit ``ledger.fact(decision_ahead_used)``
   to ``work.control.<lead>``.
3. Worker ``access.request`` (with trusted ``action_digest`` + ``one_time`` lifetime) ->
   ``TeamAccessRequestService`` -> ``access.review(open)`` on ``work.edge.web`` +
   ``ledger.fact(access_requested)`` on ``work.control.<lead>`` + ``access.decision(waiting)``
   on ``work.control.<worker>`` -> ``GatewayAccessInbox.decide`` -> ``access.resolved`` ->
   ``TeamAccessDecisionService`` -> ``access.decision(granted)`` + C02 one-time binding verified;
   plus lead ``access.withdraw`` closing a second waiting request and notifying both worker and gateway.
4. ``action_type="fixed_message"`` schedule fired by ``SchedulerOperations.family().run``
   (dedicated ``FixedMessageScheduleRunner`` loop, C34) -> signed ``person.notify(fixed_reminder)``
   on ``work.edge.web`` -> gateway delivers reminder with 0 model turns and 0 ``task.request`` frames.
"""

from __future__ import annotations

import logging
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Mapping, Optional

import pytest
from nats.js.api import StreamConfig

from access_catalog.catalog import load_catalog
from access_control.action_binding import compute_action_digest
from access_control.authority_verifier import (
    AuthorityTokenVerifier,
    use_process_verifier,
)
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService
from access_control.entities import PersonPrincipal, agent_role_resolver
from access_control.folders import clear_spelling_cache
from access_control.inbox import StoredAccessInbox
from access_control.people_directory import PeopleDirectory
from access_control.requests import AccessRequests
from assistant_gateway.access_inbox import (
    GatewayAccessInbox,
    GatewayAccessInboxSettings,
)
from assistant_gateway.access_setup import MembershipRoles
from assistant_gateway.application.delivery_projection import ResolvedProtocol1Delivery
from assistant_gateway.protocol1_work import (
    GatewayProtocol1WorkBridge,
    GatewayTaskAnswerDispatch,
)
from custom_agents import access_request_runtime, access_runtime
from custom_agents.agent_runtime_state import AgentProtocol1Collaborators
from custom_agents.conversation_store import ConversationStore
from custom_agents.protocol1_control_work import (
    DecodedAccessDecision,
    DecodedLedgerFact,
    Protocol1ControlCoordinator,
)
from custom_agents.protocol1_delegation import (
    DecodedAgentTaskQuestion,
    DecodedDelegatedTaskResult,
)
from custom_agents.protocol1_work import (
    AgentProtocol1WorkBridge,
    DecodedProtocol1TaskAnswer,
    create_agent_protocol1_work_bridge,
)
from custom_agents.schedule_store import ScheduleStore
from custom_agents.task_manager import TaskManager
from custom_agents.work_ledger import (
    LABEL_KIND_QUESTION,
    WorkLedger,
    WorkLedgerChanges,
    WorkLedgerLabelAllocation,
)
from custom_agents.worker_mediation import (
    build_worker_need_question_body,
    relay_worker_question_to_person,
)
from custom_messages.contracts.access_v2 import (
    AccessRequestStatus,
    AccessReviewChoice,
    GrantLifetime,
)
from custom_messages.contracts.delivery_v1 import UserNotificationAttachment
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ScheduleManagementClass
from custom_messages.wire.queues import object_store_stream_config, object_store_streams
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.blobs import BlobOwner, put_blob
from custom_transport.protocol1.contract_files import transport as contract_transport
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.knowledge_blobs import ClientBlobStore
from custom_transport.protocol1.live import LiveHost, utc_now
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import (
    Protocol1ReplayLedger,
    ReplayAdmission,
    ReplayStatus,
)
from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository
from team_services.access_decisions import TeamAccessDecisionService
from team_services.access_requests import TeamAccessRequestService
from team_services.custody import TeamCustodyService
from team_services.decisions_ahead import serialize_decisions_ahead
from custom_messages.decisions_ahead import validate_decisions_ahead
from team_services.scheduler import FixedMessageScheduleRunner, SchedulerOperations
from team_services.team_view import TeamViewTaskWriter
from team_services.work_inbox import TeamWorkInbox
from tests.access_workflow_support import BINARY, needs_cedar
from tests.queue_limits_support import queue_limits
from tests.test_live_delegation_custody import (
    ADMIN_ID,
    ADMIN_REF,
    ALICE_ID,
    ALICE_REF,
    LEAD_AGENT_ID,
    POOL_TYPE,
    WORKER1_AGENT_ID,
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
from ua_kernel.gateway_domain.sessions import SessionRecord
from ua_kernel.instance_layout import InstanceLayout

pytestmark = [pytest.mark.integration, pytest.mark.live, pytest.mark.nats, needs_cedar]

LEAD_TYPE = "TeamArchitect"
DELIVERY_REF = "dr_Phase4Step4LiveDeliveryRef00000000001"
ADMIN_PRINCIPAL = PersonPrincipal(ADMIN_ID, TEAM, ("owner",))
LOGGER = logging.getLogger("test.live_phase4_step4")


class _IdentityStore:
    def __init__(self, roles: dict[str, str]) -> None:
        self._roles = roles

    def get_gateway_user(self, person_id: str) -> Any:
        return SimpleNamespace(status="active") if person_id in self._roles else None

    def list_team_memberships(self, person_id: str, status: str = "active") -> list[Any]:
        role = self._roles.get(person_id)
        return [SimpleNamespace(team_id=TEAM, role=role)] if role else []


@dataclass
class _Phase4Step4LiveEnv:
    tmp_path: Path
    storage: StorageSettings
    gw_id: HostIdentity
    lead_id: HostIdentity
    worker_id: HostIdentity
    access_repo: AccessRepository
    custody_repo: TeamCustodyRepository
    schedule_store: ScheduleStore
    scheduler_ops: SchedulerOperations
    fixed_runner: FixedMessageScheduleRunner
    ts_requests_svc: AccessRequests
    ts_access_decisions: TeamAccessDecisionService
    gw_bridge: GatewayProtocol1WorkBridge
    gw_inbox: GatewayAccessInbox
    lead_bridge: AgentProtocol1WorkBridge
    worker_bridge: AgentProtocol1WorkBridge
    lead_agent: Any
    lead_ledger: WorkLedger
    worker_js: Any
    lead_questions: list[DecodedAgentTaskQuestion] = field(default_factory=list)
    lead_results: list[DecodedDelegatedTaskResult] = field(default_factory=list)
    lead_answers: list[DecodedProtocol1TaskAnswer] = field(default_factory=list)
    lead_facts: list[DecodedLedgerFact] = field(default_factory=list)
    worker_answers: list[DecodedProtocol1TaskAnswer] = field(default_factory=list)
    worker_decisions: list[DecodedAccessDecision] = field(default_factory=list)
    gateway_envelopes: list[Any] = field(default_factory=list)
    gateway_reviews: list[dict[str, Any]] = field(default_factory=list)
    lead_model_turns: list[str] = field(default_factory=list)


@asynccontextmanager
async def _phase4_step4_live_env(
    broker: Any,
    tmp_path: Path,
    *,
    tag: str,
) -> AsyncIterator[_Phase4Step4LiveEnv]:
    clear_spelling_cache()
    access_runtime._runtime_access.cache_clear()
    access_request_runtime.register_protocol1_access_decision_hook()

    now = utc_now()
    trust_env = _issue_live_trust(tmp_path / f"trust_{tag}", now)
    layout = InstanceLayout.at(tmp_path / f"inst_{tag}")
    layout.root.mkdir(parents=True, exist_ok=True)
    layout.workspaces_dir.mkdir(parents=True, exist_ok=True)

    db_path = tmp_path / f"p4s4_{tag}.db"
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    access_repo = _seed_people(storage, now)
    custody_repo = TeamCustodyRepository(storage)
    schedule_store = ScheduleStore(storage_settings=storage)
    people = PeopleDirectory(access_repo, team_id=TEAM)
    person_refs = {ADMIN_ID: ADMIN_REF, ALICE_ID: ALICE_REF}

    ts_cedar: Optional[CedarAccessClient] = None
    gw_inbox: Optional[GatewayAccessInbox] = None

    async with AsyncExitStack() as stack:
        admin = await connect(stack, broker, "admin")
        gw_conn = await connect(stack, broker, "gateway")
        lead_conn = await connect(stack, broker, "lead")
        worker_conn = await connect(stack, broker, "worker")
        services_conn = await connect(stack, broker, "services")

        await _provision_step7b_topology(
            admin,
            agents=(LEAD_AGENT_ID, WORKER1_AGENT_ID),
        )
        # Provision OBJ_UA1_BLOBS for real pass-by-reference blob artifact delivery.
        transport = contract_transport()
        (blob_stream,) = object_store_streams(transport)
        stream_cfg = object_store_stream_config(transport, blob_stream, queue_limits(blobs=16 * 1024 * 1024))
        await admin.nc.jetstream().add_stream(config=StreamConfig.from_response(stream_cfg))

        gw_trust = trust_env["make_store"]("gw")
        lead_trust = trust_env["make_store"]("lead")
        worker_trust = trust_env["make_store"]("w1")
        ts_trust = trust_env["make_store"]("ts")

        stack.enter_context(
            use_process_verifier(
                AuthorityTokenVerifier(trust=lambda: ts_trust.store, people=access_repo)
            )
        )

        gw_live = LiveHost(gw_conn.nc, trust_env["gw_id"], gw_trust, clock=utc_now)
        lead_live = LiveHost(lead_conn.nc, trust_env["lead_id"], lead_trust, clock=utc_now)
        worker_live = LiveHost(worker_conn.nc, trust_env["worker1_id"], worker_trust, clock=utc_now)
        ts_live = LiveHost(services_conn.nc, trust_env["ts_id"], ts_trust, clock=utc_now)

        # 1. Gateway bridge + Inbox + real ClientBlobStore staging
        gw_db = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / f"gw_{tag}.db")))
        gw_outbox = Protocol1DurableOutbox(
            repository=Protocol1DurableOutboxRepository(gw_db),
            js=gw_conn.nc.jetstream(),
            owner_scope=f"gateway:{TEAM}:web",
            identity_provider=lambda: trust_env["gw_id"],
            clock=utc_now,
        )
        gw_envelopes: list[Any] = []
        gw_reviews: list[dict[str, Any]] = []

        class _CapturingManagerClient:
            async def handle_response(self, envelope: Any) -> None:
                gw_envelopes.append(envelope)

        session_rec = SessionRecord(
            session_key="webchat:admin",
            session_alias="admin",
            conversation_id="conv-p4s4-live",
            last_task_id=None,
            manager_agent_id=LEAD_AGENT_ID,
            channel_name="webchat",
            user_id="admin",
            chat_id="chat-live",
            thread_id=None,
            status="active",
            created_at=now.isoformat(),
            updated_at=now.isoformat(),
            owner_canonical_user_id=ADMIN_ID,
        )
        resolved_target = ResolvedProtocol1Delivery(
            session_key="webchat:admin",
            session=session_rec,
            delivery_ref=DELIVERY_REF,
            conversation_id="conv-p4s4-live",
            correlation_id="corr-p4s4-live",
            scheduled_job_id=None,
            original_message_id=None,
            owner_canonical_user_id=ADMIN_ID,
            request_record=None,
        )

        gw_inbox_holder: list[GatewayAccessInbox] = []

        async def _on_access_review(body: Mapping[str, Any]) -> None:
            gw_reviews.append(dict(body))
            if gw_inbox_holder:
                await gw_inbox_holder[0].handle_wire_access_review(body)

        staging_dir = tmp_path / f"gw_stage_{tag}"
        staging_dir.mkdir(parents=True, exist_ok=True)

        def _stage_outbound(
            data: bytes,
            *,
            filename: Optional[str] = None,
            content_type: Optional[str] = None,
            **_kwargs: Any,
        ) -> UserNotificationAttachment:
            resolved_name = Path(filename or "artifact.bin").name
            target = staging_dir / resolved_name
            target.write_bytes(data)
            return UserNotificationAttachment(
                path=str(target),
                filename=resolved_name,
                content_type=content_type or "application/octet-stream",
                size_bytes=len(data),
            )

        async def _gw_js() -> Any:
            return gw_conn.nc.jetstream()

        async def _noop_register(_req: dict[str, Any]) -> dict[str, Any]:
            return {"outcome": "ok"}

        gw_blob_store = ClientBlobStore(
            get_js=_gw_js,
            team=TEAM,
            register=_noop_register,
            request_ids=lambda: f"blob_{utc_now().timestamp()}",
        )
        gw_bridge = GatewayProtocol1WorkBridge(
            team_id=TEAM,
            edge_ids=("web",),
            outbox=gw_outbox,
            replay_ledger=Protocol1ReplayLedger(gw_db, receiver_scope=f"gateway:{TEAM}:web"),
            projection=SimpleNamespace(resolve_protocol1_delivery=lambda **_k: resolved_target),  # type: ignore[arg-type]
            requests=SimpleNamespace(get_by_task_id=lambda _tid: None),  # type: ignore[arg-type]
            manager_client=_CapturingManagerClient(),  # type: ignore[arg-type]
            identity_provider=lambda: trust_env["gw_id"],
            admin_targets_resolver=lambda: (),
            blob_store=gw_blob_store,
            outbound_attachment_stager=_stage_outbound,
            on_access_review=_on_access_review,
            clock=utc_now,
        )
        emitted_events: list[Any] = []

        async def _emit(ev: Any) -> None:
            emitted_events.append(ev)

        gw_inbox = GatewayAccessInbox(
            settings=GatewayAccessInboxSettings(
                team_id=TEAM,
                instance_name="p4s4-live",
                lead_agent_type=LEAD_TYPE,
                inbox_url="https://ua.example/webchat",
                instance_root=layout.root,
                storage_settings=storage,
                cedar_binary=str(BINARY),
                authorization_enabled=True,
            ),
            memberships=MembershipRoles(_IdentityStore({ADMIN_ID: "owner", ALICE_ID: "member"})),
            session_repository=SimpleNamespace(get_session_by_conversation_id=lambda _c: None),
            proactive_session=lambda: None,
            emit_delivery_event=_emit,
            protocol1_work=gw_bridge,
            person_ref_resolver=person_refs.get,
        )
        gw_inbox_holder.append(gw_inbox)
        await _run_in_stack(
            stack,
            lambda stop: gw_bridge.run(SimpleNamespace(live=gw_live, identity=trust_env["gw_id"], nc=gw_conn.nc), stop),
        )

        # 2. team_services: TeamWorkInbox + TeamCustodyService + TeamAccessRequestService + TeamAccessDecisionService + FixedMessageScheduleRunner
        ts_outbox = Protocol1DurableOutbox(
            repository=Protocol1DurableOutboxRepository(storage),
            js=services_conn.nc.jetstream(),
            owner_scope=f"team_services:{TEAM}",
            identity_provider=lambda: trust_env["ts_id"],
            clock=utc_now,
        )
        ts_replay = Protocol1ReplayLedger(storage, receiver_scope=f"team_services:{TEAM}")
        ts_cedar = CedarAccessClient(binary=str(BINARY))
        ts_access_service = AccessService(
            store=AccessRepository(storage),
            catalog=load_catalog(layout.root),
            cedar=ts_cedar,
            team_id=TEAM,
            agent_role_of=agent_role_resolver(LEAD_TYPE),
        )
        ts_requests_svc = AccessRequests(
            service=ts_access_service,
            inbox=StoredAccessInbox(ts_access_service.store),
            lead_agent_type=LEAD_TYPE,
        )
        ts_access_requests = TeamAccessRequestService(
            team_id=TEAM,
            requests_fn=lambda: ts_requests_svc,
            people=people,
            custody_repository=custody_repo,
            outbox_fn=lambda: ts_outbox,
            installation_fn=lambda: INSTALLATION,
            replay_ledger=ts_replay,
            authorization_enabled_fn=lambda: True,
        )
        ts_access_decisions = TeamAccessDecisionService(
            team_id=TEAM,
            access_repository=access_repo,
            people=people,
            custody_repository=custody_repo,
            outbox_fn=lambda: ts_outbox,
            installation_fn=lambda: INSTALLATION,
            replay_ledger=ts_replay,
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

        scheduler_ops = SchedulerOperations(
            schedule_store,
            people,
            TEAM,
            identity_fn=lambda: trust_env["ts_id"],
            verifier_fn=lambda: None,
            heartbeat_store_fn=lambda: SimpleNamespace(),  # type: ignore[arg-type]
            clock=utc_now,
            logger=LOGGER,
        )
        fixed_runner = FixedMessageScheduleRunner(
            store=schedule_store,
            team_id=TEAM,
            outbox_fn=lambda: ts_outbox,
            installation_fn=lambda: INSTALLATION,
            edges_fn=lambda: ("web",),
            people=people,
            clock=utc_now,
            poll_interval_seconds=0.1,
            logger=LOGGER,
        )
        scheduler_ops.set_fixed_message_runner(fixed_runner)
        sched_family = scheduler_ops.family()
        assert sched_family.run is not None
        await _run_in_stack(stack, sched_family.run)

        # 3. Lead & Worker AgentProtocol1WorkBridge instances
        lead_tm = TaskManager(db_path=str(tmp_path / f"lead_tm_{tag}.db"))
        worker_tm = TaskManager(db_path=str(tmp_path / f"worker_tm_{tag}.db"))
        assert lead_tm.runtime_state_store is not None
        lead_ledger = WorkLedger(
            repository=lead_tm.runtime_state_store,
            team_id=TEAM,
            owner_agent_id=LEAD_AGENT_ID,
        )
        lead_agent = SimpleNamespace(
            id=LEAD_AGENT_ID,
            team_id=TEAM,
            named_agent_type=LEAD_TYPE,
            is_team_lead=True,
            task_manager=lead_tm,
            logger=LOGGER,
            protocol1=AgentProtocol1Collaborators(work_bridge=None),
        )

        lead_questions: list[DecodedAgentTaskQuestion] = []
        lead_results: list[DecodedDelegatedTaskResult] = []
        lead_answers: list[DecodedProtocol1TaskAnswer] = []
        lead_facts: list[DecodedLedgerFact] = []
        worker_answers: list[DecodedProtocol1TaskAnswer] = []
        worker_decisions: list[DecodedAccessDecision] = []
        lead_model_turns: list[str] = []

        lead_db = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / f"lead_b_{tag}.db")))
        lead_replay = Protocol1ReplayLedger(lead_db, receiver_scope=f"agent:{LEAD_AGENT_ID}:{tag}")
        lead_bridge_box: list[AgentProtocol1WorkBridge] = []

        async def _lead_on_question(
            decoded: DecodedAgentTaskQuestion,
            _verified: Any,
            adm: ReplayAdmission,
        ) -> ReplayStatus:
            lead_questions.append(decoded)
            return lead_replay.record_standalone(adm)

        async def _lead_on_answer(
            decoded: DecodedProtocol1TaskAnswer,
            adm: ReplayAdmission,
        ) -> ReplayStatus:
            # Any answer reaching on_task_answer was NOT intercepted pre-turn by relay forwarding.
            lead_model_turns.append(f"answer:{decoded.question_id}")
            lead_answers.append(decoded)
            return lead_replay.record_standalone(adm)

        async def _lead_on_result(
            decoded: DecodedDelegatedTaskResult,
            _verified: Any,
            adm: ReplayAdmission,
        ) -> ReplayStatus:
            lead_results.append(decoded)
            return lead_replay.record_standalone(adm)

        async def _lead_on_fact(
            decoded: DecodedLedgerFact,
            _verified: Any,
            adm: ReplayAdmission,
            _taken_over: Optional[str] = None,
        ) -> ReplayStatus:
            lead_facts.append(decoded)
            return lead_replay.record_standalone(adm)

        def _resolve_person(person_ref: str) -> Optional[str]:
            p = access_repo.team_person_by_ref(TEAM, person_ref)
            return p.person_id if p is not None else None

        lead_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=LEAD_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(lead_db),
            replay_ledger=lead_replay,
            js=lead_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:{trust_env['lead_id'].runtime}",
            identity_provider=lambda: trust_env["lead_id"],
            on_task_request=lambda d, adm: _admit_into_tm(lead_tm, d, lead_replay, adm)[1],  # type: ignore[arg-type,return-value]
            on_task_question=_lead_on_question,
            on_task_answer=_lead_on_answer,
            on_task_result=_lead_on_result,
            on_ledger_fact=_lead_on_fact,
            control_coordinator=Protocol1ControlCoordinator(agent_id=LEAD_AGENT_ID),
            team_custody_repo=custody_repo,
            runtime_state_store=lead_tm.runtime_state_store,
            agent_role="lead",
            inbox_ready=lambda: True,
            person_resolver=_resolve_person,
        )
        lead_bridge._agent_ref = lead_agent  # type: ignore[attr-defined]
        lead_agent.protocol1.work_bridge = lead_bridge
        lead_bridge_box.append(lead_bridge)
        await _run_in_stack(
            stack,
            lambda stop: lead_bridge.run(
                SimpleNamespace(live=lead_live, identity=trust_env["lead_id"], nc=lead_conn.nc), stop
            ),
        )

        worker_db = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / f"worker_b_{tag}.db")))
        worker_replay = Protocol1ReplayLedger(worker_db, receiver_scope=f"agent:{WORKER1_AGENT_ID}:{tag}")

        async def _worker_on_answer(
            decoded: DecodedProtocol1TaskAnswer,
            adm: ReplayAdmission,
        ) -> ReplayStatus:
            worker_answers.append(decoded)
            return worker_replay.record_standalone(adm)

        async def _worker_on_access_decision(
            decoded: DecodedAccessDecision,
            _verified: Any,
            adm: ReplayAdmission,
            _taken_over: Optional[str] = None,
        ) -> ReplayStatus:
            worker_decisions.append(decoded)
            return worker_replay.record_standalone(adm)

        worker_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=WORKER1_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(worker_db),
            replay_ledger=worker_replay,
            js=worker_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:{trust_env['worker1_id'].runtime}",
            identity_provider=lambda: trust_env["worker1_id"],
            on_task_request=lambda d, adm: _admit_into_tm(worker_tm, d, worker_replay, adm)[1],  # type: ignore[arg-type,return-value]
            on_task_answer=_worker_on_answer,
            validate_task_answer=lambda verified, _decoded: (
                getattr(getattr(verified.frame, "issuer", None), "agent", None) == LEAD_AGENT_ID
            ),
            on_access_decision=_worker_on_access_decision,
            control_coordinator=Protocol1ControlCoordinator(agent_id=WORKER1_AGENT_ID),
            team_custody_repo=custody_repo,
            agent_role="worker",
            inbox_ready=lambda: True,
            person_resolver=_resolve_person,
        )
        await _run_in_stack(
            stack,
            lambda stop: worker_bridge.run(
                SimpleNamespace(live=worker_live, identity=trust_env["worker1_id"], nc=worker_conn.nc), stop
            ),
        )

        env = _Phase4Step4LiveEnv(
            tmp_path=tmp_path,
            storage=storage,
            gw_id=trust_env["gw_id"],
            lead_id=trust_env["lead_id"],
            worker_id=trust_env["worker1_id"],
            access_repo=access_repo,
            custody_repo=custody_repo,
            schedule_store=schedule_store,
            scheduler_ops=scheduler_ops,
            fixed_runner=fixed_runner,
            ts_requests_svc=ts_requests_svc,
            ts_access_decisions=ts_access_decisions,
            gw_bridge=gw_bridge,
            gw_inbox=gw_inbox,
            lead_bridge=lead_bridge,
            worker_bridge=worker_bridge,
            lead_agent=lead_agent,
            lead_ledger=lead_ledger,
            worker_js=worker_conn.nc.jetstream(),
            lead_questions=lead_questions,
            lead_results=lead_results,
            lead_answers=lead_answers,
            lead_facts=lead_facts,
            worker_answers=worker_answers,
            worker_decisions=worker_decisions,
            gateway_envelopes=gw_envelopes,
            gateway_reviews=gw_reviews,
            lead_model_turns=lead_model_turns,
        )
        try:
            yield env
        finally:
            if gw_inbox is not None:
                gw_inbox.close()
            if ts_cedar is not None:
                ts_cedar.close()


def _seed_root_and_subtask_custody(
    env: _Phase4Step4LiveEnv,
    *,
    root_task_id: str,
    subtask_id: str,
    request_id: str,
    decisions_ahead_json: Optional[str] = None,
) -> dict[str, Any]:
    now = utc_now()
    authority = root_task_token(
        env.gw_id,
        team=TEAM,
        person_ref=ADMIN_REF,
        root_task_id=root_task_id,
        request_id=request_id,
        issued=now,
    )
    env.custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id=root_task_id,
            root_task_id=root_task_id,
            parent_task_id=None,
            request_id=request_id,
            task_number=1,
            origin="person_request",
            requester_id="web",
            requester_target="edge",
            target_kind="agent",
            target_id=LEAD_AGENT_ID,
            dispatch_message_id=f"msg_{root_task_id}",
            authority_token=authority,
            person_ref=ADMIN_REF,
            schedule_id=None,
            objective_id=None,
            delivery_ref=DELIVERY_REF,
            conversation_id="conv-p4s4-live",
            copy_expires_at=now + timedelta(hours=1),
            now=now,
        )
    )
    env.custody_repo.process_claim(
        team_id=TEAM,
        task_id=root_task_id,
        claimant_agent_id=LEAD_AGENT_ID,
        claimant_runtime_id=env.lead_id.runtime,
        claimant_agent_type=LEAD_TYPE,
        claimant_roles=frozenset({"lead_host"}),
        claimant_agent_types=frozenset({LEAD_TYPE}),
        claimant_session_role="lead",
        claimant_session_id=env.lead_id.sessions[LEAD_AGENT_ID],
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now,
    )
    env.custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id=subtask_id,
            root_task_id=root_task_id,
            parent_task_id=root_task_id,
            request_id=request_id,
            task_number=2,
            origin="delegation",
            requester_id=LEAD_AGENT_ID,
            requester_target="agent",
            target_kind="agent",
            target_id=WORKER1_AGENT_ID,
            dispatch_message_id=f"msg_{subtask_id}",
            authority_token=authority,
            person_ref=ADMIN_REF,
            schedule_id=None,
            objective_id=None,
            delivery_ref=DELIVERY_REF,
            conversation_id="conv-p4s4-live",
            copy_expires_at=now + timedelta(hours=1),
            now=now,
            decisions_ahead_json=decisions_ahead_json,
        )
    )
    env.custody_repo.process_claim(
        team_id=TEAM,
        task_id=subtask_id,
        claimant_agent_id=WORKER1_AGENT_ID,
        claimant_runtime_id=env.worker_id.runtime,
        claimant_agent_type=POOL_TYPE,
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({POOL_TYPE}),
        claimant_session_role="worker",
        claimant_session_id=env.worker_id.sessions[WORKER1_AGENT_ID],
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now,
    )
    return authority


@pytest.mark.asyncio
async def test_live_worker_question_relay_direct_answer_and_pass_by_ref_blob_artifact(
    isolated_broker, tmp_path: Path  # noqa: F811
) -> None:
    """A6(1): Worker question -> lead 1-turn relay -> gateway -> person answer -> worker -> blob artifact -> pass-by-ref delivery."""

    async with _phase4_step4_live_env(isolated_broker, tmp_path, tag="relay_blob") as env:
        root_id = "root_live_relay_1"
        sub_id = "sub_live_relay_1"
        req_id = "req_live_relay_1"
        authority = _seed_root_and_subtask_custody(
            env, root_task_id=root_id, subtask_id=sub_id, request_id=req_id
        )
        # Register subtask label under root_id in lead's WorkLedger (matching real delegation),
        # and register root task on lead's TaskManager so relay_worker_question_to_person finds reply_edge + delivery_ref.
        env.lead_ledger.apply_changes(
            WorkLedgerChanges(
                label_allocations=(
                    WorkLedgerLabelAllocation(
                        task_id=root_id,
                        label_kind="subtask",
                        record_id=sub_id,
                        summary="Generate Q4 report subtask",
                        metadata={"worker_agent_id": WORKER1_AGENT_ID},
                        now=utc_now().isoformat(),
                    ),
                )
            )
        )
        root_meta = MessageMeta(
            conversation_id="conv-p4s4-live",
            msg_correlation_id="corr-p4s4-live",
            gateway_context=GatewayContext(
                delivery_ref=DELIVERY_REF,
                canonical_user_id=ADMIN_ID,
                task_context=authority,
            ),
        )
        env.lead_agent.task_manager.add_task(
            Task(task_id=root_id, task_type=MessageMetaType.REQUEST, problem_statement="Generate Q4 report"),
            MessageHeader(from_agent_id="gateway", to_routing_path=LEAD_TYPE, response_routing_key="edge:web"),
            root_meta,
            owner_person_id=ADMIN_ID,
            protocol1_custody=True,
            protocol1_root_task_id=root_id,
            protocol1_origin="person_request",
            awaiting_custody=False,
        )

        # 1) Worker sends typed task.question to lead over live JetStream using production builder.
        q_body = build_worker_need_question_body(
            question_id="q_worker_live_1",
            task_id=sub_id,
            sequence=1,
            text="Which export format should I generate?",
            can_answer="person",
            purpose={
                "type": "input",
                "choice_mode": "single",
                "choices": [
                    {"choice_id": "csv", "label": "CSV", "recommended": True},
                    {"choice_id": "json", "label": "JSON", "recommended": False},
                ],
                "allow_free_text": False,
            },
        )
        await env.worker_bridge._outbox.enqueue_and_publish(
            kind="task.question",
            team=TEAM,
            body=q_body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": LEAD_AGENT_ID},
            agent=WORKER1_AGENT_ID,
            authority=None,
        )
        await _wait_until(lambda: len(env.lead_questions) == 1, timeout=10.0)
        q_in = env.lead_questions[0]
        assert q_in.question_id == "q_worker_live_1"
        assert q_in.purpose.get("choice_mode") == "single"

        # Lead's bridge automatically recorded Q1 in WorkLedger via _apply_registry_ledger_effect!
        q_row = env.lead_ledger.get_label_by_record_id(
            label_kind=LABEL_KIND_QUESTION,
            record_id=q_in.question_id,
            task_id=root_id,
        )
        assert q_row is not None
        assert q_row.task_id == root_id
        q_label = q_row.label

        # 2) Lead 1-turn relay by reference (relays_question_id) -> gateway edge (NEVER back to worker, A1!).
        lead_qid = "q_lead_relay_1"
        relay_out = await relay_worker_question_to_person(
            env.lead_agent,
            relay_question_label=q_label,
            current_task_id=root_id,
            lead_question_id=lead_qid,
            bridge=env.lead_bridge,
        )
        assert relay_out["lead_question_id"] == lead_qid
        assert relay_out["reply_edge"] == "web"
        await _wait_until(lambda: len(env.gateway_envelopes) == 1, timeout=10.0)
        assert env.gateway_envelopes[0].msg_content.message == "Which export format should I generate?"

        # 3) Person answers at gateway -> lead intercepts pre-turn (0 extra lead model turns!) and returns to worker!
        await env.gw_bridge.send_task_answer(
            GatewayTaskAnswerDispatch(
                question_id=lead_qid,
                task_id=root_id,
                root_task_id=root_id,
                person_ref=ADMIN_REF,
                request_id=req_id,
                correlation_id="corr-p4s4-live",
                asking_agent_id=LEAD_AGENT_ID,
                asking_agent_role="lead",
                text="Use CSV please.",
                selected_choice_ids=("csv",),
            ),
            current_lead_id=LEAD_AGENT_ID,
            is_agent_live=lambda _a: True,
        )
        await _wait_until(lambda: len(env.worker_answers) == 1, timeout=10.0)
        w_ans = env.worker_answers[0]
        assert w_ans.question_id == "q_worker_live_1"
        assert w_ans.text == "Use CSV please."
        assert tuple(w_ans.selected_choice_ids) == ("csv",)
        assert env.lead_model_turns == [], "Pre-turn relay answer return must take 0 extra lead model turns"

        # 4) Worker uploads a real binary artifact to OBJ_UA1_BLOBS and sends task.result(artifacts) to lead!
        csv_bytes = b"metric,value\nrevenue,42000\n"
        blob_put = await put_blob(
            env.worker_js,
            TEAM,
            csv_bytes,
            BlobOwner(request_id=req_id, person_ref=ADMIN_REF),
        )
        artifact_ref = {
            "attachment_id": "att_q4_csv_1",
            "blob": blob_put.to_blob_ref(media_type="text/csv", name="q4_report.csv"),
            "kind": "document",
            "caption": "Q4 report CSV",
        }
        await env.worker_bridge._outbox.enqueue_and_publish(
            kind="task.result",
            team=TEAM,
            body={
                "task_id": sub_id,
                "sequence": 1,
                "outcome": {
                    "state": "completed",
                    "custody_token": 1,
                    "answer": {"form": "text", "text": "Generated Q4 CSV report (revenue: 42000)."},
                    "artifacts": [artifact_ref],
                },
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": LEAD_AGENT_ID},
            agent=WORKER1_AGENT_ID,
            authority=None,
        )
        await _wait_until(lambda: len(env.lead_results) == 1, timeout=10.0)
        sub_res = env.lead_results[0]
        assert len(sub_res.artifact_refs) == 1

        # 5) Lead pass-by-reference forward (0 rewrite turns) -> gateway downloads real blob bytes & delivers file!
        await env.lead_bridge._outbox.enqueue_and_publish(
            kind="task.result",
            team=TEAM,
            body={
                "task_id": root_id,
                "sequence": 1,
                "outcome": {
                    "state": "completed",
                    "custody_token": 1,
                    "answer": {
                        "form": "text",
                        "text": str(sub_res.envelope.msg_content.answer or ""),
                        "forwarded_from_task_id": sub_id,
                    },
                    "artifacts": [dict(a) for a in sub_res.artifact_refs],
                },
                "delivery_ref": DELIVERY_REF,
                "conversation_id": "conv-p4s4-live",
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            agent=LEAD_AGENT_ID,
            authority=None,
        )
        await _wait_until(lambda: len(env.gateway_envelopes) == 2, timeout=10.0)
        delivered = env.gateway_envelopes[1]
        assert delivered.msg_content.answer is not None
        assert "Generated Q4 CSV report" in str(delivered.msg_content.answer.answer)
        attachments = list(getattr(delivered.msg_content.answer, "attachments", None) or ())
        assert len(attachments) == 1
        staged_path = Path(attachments[0].path)
        assert staged_path.exists()
        assert staged_path.read_bytes() == csv_bytes


@pytest.mark.asyncio
async def test_live_decisions_ahead_forwards_worker_result_directly_to_gateway(
    isolated_broker, tmp_path: Path  # noqa: F811
) -> None:
    """A6(2): decisions_ahead forward_result_to_person delivers worker result straight to gateway + ledger.fact to lead."""

    async with _phase4_step4_live_env(isolated_broker, tmp_path, tag="dec_ahead") as env:
        root_id = "root_live_da_1"
        sub_id = "sub_live_da_1"
        req_id = "req_live_da_1"
        decisions_json = serialize_decisions_ahead(
            validate_decisions_ahead([{"decision_id": "da_live_res_1", "kind": "forward_result_to_person"}])
        )
        _seed_root_and_subtask_custody(
            env,
            root_task_id=root_id,
            subtask_id=sub_id,
            request_id=req_id,
            decisions_ahead_json=decisions_json,
        )

        # Worker publishes task.result copy to work.team -> TeamCustodyService forwards directly to edge + fact to lead!
        await env.worker_bridge._outbox.enqueue_and_publish(
            kind="task.result",
            team=TEAM,
            body={
                "task_id": sub_id,
                "sequence": 1,
                "outcome": {
                    "state": "completed",
                    "custody_token": 1,
                    "answer": {"form": "text", "text": "Direct forwarded answer via decisions_ahead!"},
                },
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
            agent=WORKER1_AGENT_ID,
            authority=None,
        )

        await _wait_until(
            lambda: len(env.gateway_envelopes) == 1 and len(env.lead_facts) == 1,
            timeout=10.0,
        )
        assert "Direct forwarded answer via decisions_ahead!" in str(env.gateway_envelopes[0].msg_content.answer)
        assert env.lead_facts[0].fact_type == "decision_ahead_used"
        assert env.lead_facts[0].fact["decision_id"] == "da_live_res_1"
        root_after = env.custody_repo.get(TEAM, root_id)
        assert root_after is not None and root_after.is_terminal
        assert env.lead_model_turns == []


@pytest.mark.asyncio
async def test_live_wire_access_request_review_resolved_decision_and_lead_withdraw(
    isolated_broker, tmp_path: Path  # noqa: F811
) -> None:
    """A6(3): Worker access.request -> team_services -> access.review -> gateway -> access.resolved -> access.decision + lead withdraw."""

    async with _phase4_step4_live_env(isolated_broker, tmp_path, tag="wire_access") as env:
        root_id = "root_live_acc_1"
        sub_id = "sub_live_acc_1"
        req_id = "req_live_acc_1"
        authority = _seed_root_and_subtask_custody(
            env, root_task_id=root_id, subtask_id=sub_id, request_id=req_id
        )

        digest = compute_action_digest(
            tool_id="fn:publishing",
            operation="publish_single_page_site",
            level="write",
            arguments={"site_name": "live-q4"},
        )

        # 1) Worker sends signed access.request (one_time + trusted action_digest) -> work.team!
        initial_status = await env.worker_bridge.send_access_request(
            request_id="ar_live_one_time_1",
            task_id=sub_id,
            target_kind="tool",
            target_id="fn:publishing",
            level="write",
            lifetime="one_time",
            reason="Publish approved Q4 site [Action: publish_single_page_site(site_name='live-q4')]",
            action_digest=digest,
            authority=authority,
            wait_timeout_seconds=10.0,
        )
        assert initial_status is not None and initial_status["state"] == "waiting"

        # Gateway receives access.review(open) AND lead receives ledger.fact(access_requested)!
        await _wait_until(
            lambda: any(
                r.get("request_id") == "ar_live_one_time_1"
                and isinstance(r.get("state"), dict)
                and r["state"].get("type") == "open"
                for r in env.gateway_reviews
            )
            and any(f.fact_type == "access_requested" for f in env.lead_facts),
            timeout=10.0,
        )

        # 2) Owner approves at GatewayAccessInbox -> sends signed access.resolved -> team_services -> access.decision(granted)!
        decided = await env.gw_inbox.decide(
            ADMIN_ID,
            "ar_live_one_time_1",
            AccessReviewChoice.APPROVE.value,
        )
        assert decided["status"] == AccessRequestStatus.GRANTED.value
        stored_req = env.access_repo.get_request("ar_live_one_time_1")
        assert stored_req is not None and stored_req.status is AccessRequestStatus.GRANTED
        assert len(stored_req.grant_ids) >= 1
        grant = env.access_repo.get(stored_req.grant_ids[0])
        assert grant is not None
        assert grant.lifetime is GrantLifetime.ONE_TIME
        assert grant.action_digest == digest
        assert grant.custody_token == 1

        await _wait_until(
            lambda: any(
                d.request_id == "ar_live_one_time_1" and d.state == "granted"
                for d in env.worker_decisions
            )
            and any(
                f.fact_type == "access_decided" and f.fact.get("request_id") == "ar_live_one_time_1"
                for f in env.lead_facts
            ),
            timeout=10.0,
        )

        # 3) Second waiting request -> lead withdraws -> notifies worker + gateway + lead!
        status2 = await env.worker_bridge.send_access_request(
            request_id="ar_live_withdraw_2",
            task_id=sub_id,
            target_kind="tool",
            target_id="fn:schedules",
            level="write",
            lifetime="task",
            reason="Create temporary follow-up schedule",
            authority=authority,
            wait_timeout_seconds=10.0,
        )
        assert status2 is not None and status2["state"] == "waiting"
        await _wait_until(
            lambda: any(
                r.get("request_id") == "ar_live_withdraw_2"
                and isinstance(r.get("state"), dict)
                and r["state"].get("type") == "open"
                for r in env.gateway_reviews
            ),
            timeout=10.0,
        )

        # Withdraw waiting request as team lead -> worker gets access.decision(withdrawn, by='lead') & gateway gets access.review(closed)!
        withdrawn_req = env.ts_requests_svc.withdraw("ar_live_withdraw_2", why="Lead changed approach.")
        assert withdrawn_req.status is AccessRequestStatus.WITHDRAWN
        await env.ts_access_decisions.deliver_lead_withdrawal(
            withdrawn_req,
            lead_agent_id=LEAD_AGENT_ID,
        )
        await _wait_until(
            lambda: any(
                d.request_id == "ar_live_withdraw_2" and d.state == "withdrawn" and d.withdrawn_by == "lead"
                for d in env.worker_decisions
            )
            and any(
                r.get("request_id") == "ar_live_withdraw_2"
                and isinstance(r.get("state"), dict)
                and r["state"].get("type") == "closed"
                for r in env.gateway_reviews
            ),
            timeout=10.0,
        )


@pytest.mark.asyncio
async def test_live_fixed_message_schedule_fires_zero_turn_person_notify(
    isolated_broker, tmp_path: Path  # noqa: F811
) -> None:
    """A6(4): fixed_message schedule fires promptly via dedicated runner loop -> person.notify(fixed_reminder) at gateway with 0 model turns."""

    async with _phase4_step4_live_env(isolated_broker, tmp_path, tag="fixed_rem") as env:
        now = datetime.now(timezone.utc)
        due_sched = ScheduledMessage(
            schedule_id="sched_live_fixed_1",
            schedule_name="Live water reminder",
            management_class=ScheduleManagementClass.USER,
            action_type="fixed_message",
            fixed_message_text="Live 0-turn reminder: call the bank at 9:00 AM.",
            payload=Task(
                task_type=MessageMetaType.REQUEST,
                problem_statement="Live 0-turn reminder: call the bank at 9:00 AM.",
            ),
            payload_meta=MessageMeta(
                conversation_id="conv-p4s4-live",
                gateway_context=GatewayContext(delivery_ref=DELIVERY_REF, canonical_user_id=ADMIN_ID),
            ),
            repeat_count=1,
            next_fire_at=(now - timedelta(seconds=5)).isoformat(),
            claim_team_id=TEAM,
        )
        env.schedule_store.add(due_sched)
        env.fixed_runner.wake()

        await _wait_until(lambda: len(env.gateway_envelopes) == 1, timeout=10.0)
        envelope = env.gateway_envelopes[0]
        assert "Live 0-turn reminder: call the bank at 9:00 AM." in str(envelope.msg_content.text)
        assert envelope.msg_content.reason == "fixed_reminder"
        assert env.lead_model_turns == []
        assert env.lead_questions == []
        assert env.lead_results == []

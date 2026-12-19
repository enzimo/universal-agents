"""Live end-to-end operator-mode NATS 2.15.3 tests for phase 3 step 9 (A5).

Runs the full real access-decision path across an isolated operator-mode ``nats-server``
(v2.15.3) with 96 partition mappings, real generated role JWTs from
``contracts/messages/v1/generated/permissions/*.json``, and real Cedar authorization:

    GatewayAccessInbox.decide(...)
      -> GatewayProtocol1WorkBridge.send_access_resolved(...)
      -> JetStream UA1_TEAM_WORK_<team> (work.team, access.resolved + access_request authority token)
      -> TeamWorkInbox -> TeamAccessDecisionService
      -> JetStream UA1_WORK_<team>_<part> (work.control.<holder>, signed access.decision)
      -> AgentProtocol1WorkBridge -> Protocol1ControlCoordinator
      -> access_request_runtime.handle_access_decision / tool_setup_run_runtime.on_access_decided

Scenarios verified end-to-end:
1. ``granted`` with ``lifetime == "until"`` and exact ``expires_at`` (via ``keep=True, keep_hours=4``):
   live interrupted worker turn persists its deterministic recovery directive durably before
   JetStream ACK and stages its interrupt response.
2. ``denied`` with a stored reviewer ``note``: ``access.decision`` carries the note and the paused
   worker turn stages ``status="denied"`` with the note and persists its recovery directive.
3. ``refused`` when applied (folder target is an existing file on disk): apply-time refusal stores
   zero grants, closes as ``REFUSED`` with ``apply_error``, sends ``access.resolved`` ->
   ``access.decision(state="refused", code="invalid_target", message=...)``, and resumes the
   waiting worker with the refusal reason.
4. Multi-request batch pause: task stays paused while the first of two requests is decided
   (``batch_waiting``), and resumes only once the last request is decided.
5. Custody-reassigned holder: request opened by ``researcher-2`` is decided after custody moves to
   ``researcher-3`` in ``team_services_task_custody``; ``access.decision`` lands on
   ``work.control.researcher-3`` (never ``researcher-2``) and resumes ``researcher-3`` from
   directive.
6. ``set_up_tools`` run (``on_access_decided``): approval of a lead ``ToolSetupRunV1`` access piece
   travels gateway -> ``work.team`` -> ``work.control.lead``, settles the setup run, and resumes
   the waiting lead task.

Every scenario installs an admin wildcard spy on ``>`` to prove zero legacy
``AccessRequestResolvedV1`` wire traffic ever traverses the broker.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Optional
from unittest.mock import AsyncMock

import pytest

from access_catalog.catalog import load_catalog
from access_control.authority_verifier import (
    AuthorityTokenVerifier,
    use_process_verifier,
)
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService
from access_control.entities import AgentPrincipal, PersonPrincipal, agent_role_resolver
from ua_kernel.agent_constants import AGENT_ROLE_TEAM_LEAD, AGENT_ROLE_WORKER
from access_control.folders import clear_spelling_cache
from access_control.grant_entries import lasting_order
from access_control.inbox import StoredAccessInbox
from access_control.people_directory import PeopleDirectory
from access_control.requests import AccessRequests, refused_when_applied_text
from assistant_gateway.access_inbox import (
    GatewayAccessInbox,
    GatewayAccessInboxSettings,
)
from assistant_gateway.access_setup import MembershipRoles
from assistant_gateway.protocol1_work import GatewayProtocol1WorkBridge
from custom_agents import access_runtime
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentStoreRegistry,
    AgentRuntimeHousekeepingState,
    AgentTurnExecutionState,
)
from custom_agents.conversation_store import ConversationStore
from custom_agents.protocol1_control_work import (
    DecodedAccessDecision,
    Protocol1ControlCoordinator,
)
from custom_agents.protocol1_work import (
    DecodedProtocol1TaskRequest,
    create_agent_protocol1_work_bridge,
)
from runtime_settings.requester_waits import INTERRUPT_RESPONSE_RECOVERY_EVENT
from custom_agents.task_human_interaction_blockers import (
    get_human_interaction_blocker,
    record_human_interaction_blocker,
)
from runtime_settings.task_blocker_rules import ACCESS_REQUEST_BLOCKER, SETUP_RUN_BLOCKER
from custom_agents.task_manager import TaskManager
from custom_agents.tool_setup_run_runtime import run_repository
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessRequestStatus,
    AccessReviewChoice,
    GrantKind,
    GrantLifetime,
    SubjectKind,
    TargetKind,
    TargetRefV1,
)
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import ACCESS_REQUEST_IDS_KEY, Task
from custom_messages.enums import MessageMetaType, ProgressState
from custom_messages.records.tool_setup_runs import (
    PIECE_ACCESS,
    RUN_WAITING,
    SETTLED,
    WAITING,
    RunPieceV1,
    ToolSetupRunV1,
)
from custom_messages.wire.encoding import format_timestamp
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.identity import HostIdentity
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
from team_services.custody import TeamCustodyService
from team_services.team_view import TeamViewTaskWriter
from team_services.work_inbox import TeamWorkInbox
from tests.access_workflow_support import BINARY, needs_cedar
from tests.data_folder_support import store_data_folder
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
from ua_kernel.instance_layout import InstanceLayout

pytestmark = [pytest.mark.integration, pytest.mark.live, pytest.mark.nats, needs_cedar]

LEAD_TYPE = "manager"
ADMIN_PRINCIPAL = PersonPrincipal(ADMIN_ID, TEAM, ("owner",))
ALICE_PRINCIPAL = PersonPrincipal(ALICE_ID, TEAM, ("member",))
SCHEDULES_TARGET = TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules")
X_TOOL_TARGET = TargetRefV1(kind=TargetKind.TOOL, id="cli:x")


class _IdentityStore:
    """Minimal active-membership store for GatewayAccessInbox."""

    def __init__(self, roles: dict[str, str]) -> None:
        self._roles = roles

    def get_gateway_user(self, person_id: str) -> Any:
        return SimpleNamespace(status="active") if person_id in self._roles else None

    def list_team_memberships(self, person_id: str, status: str = "active") -> list[Any]:
        role = self._roles.get(person_id)
        return [SimpleNamespace(team_id=TEAM, role=role)] if role else []


@dataclass
class _WireSpy:
    """Admin wildcard spy proving zero legacy AccessRequestResolvedV1 wire traffic."""

    legacy_hits: list[tuple[str, bytes]] = field(default_factory=list)
    protocol1_frames: list[dict[str, Any]] = field(default_factory=list)
    _seen_ids: set[str] = field(default_factory=set)

    def assert_zero_legacy_access_resolution_traffic(self) -> None:
        assert self.legacy_hits == [], f"Unexpected legacy AccessRequestResolvedV1 traffic: {self.legacy_hits}"

    def frames_of_kind(self, kind: str) -> list[dict[str, Any]]:
        return [f for f in self.protocol1_frames if f.get("kind") == kind]


async def _install_wire_spy(stack: AsyncExitStack, admin_nc: Any) -> _WireSpy:
    spy = _WireSpy()

    async def _on_msg(msg: Any) -> None:
        subject = str(msg.subject)
        data = bytes(msg.data or b"")
        if b"AccessRequestResolvedV1" in data or "AccessRequestResolvedV1" in subject:
            spy.legacy_hits.append((subject, data[:256]))
        if subject.startswith("ua.v1."):
            try:
                decoded = json.loads(data.decode("utf-8"))
            except Exception:
                return
            if isinstance(decoded, dict) and decoded.get("kind") in {"access.resolved", "access.decision"}:
                msg_id = str(decoded.get("message_id") or "")
                if msg_id and msg_id in spy._seen_ids:
                    return
                if msg_id:
                    spy._seen_ids.add(msg_id)
                spy.protocol1_frames.append(
                    {
                        "subject": subject,
                        "kind": decoded.get("kind"),
                        "body": decoded.get("body"),
                        "audience": decoded.get("audience"),
                        "authority": decoded.get("authority"),
                    }
                )

    sub = await admin_nc.subscribe(">", cb=_on_msg)
    stack.push_async_callback(sub.unsubscribe)
    await admin_nc.flush()
    return spy


def _make_live_agent(
    *,
    db_path: Path,
    layout: InstanceLayout,
    agent_id: str,
    agent_type: str,
    is_team_lead: bool,
    control: Protocol1ControlCoordinator,
    custody_repo: TeamCustodyRepository,
) -> SimpleNamespace:
    manager = TaskManager(db_path=str(db_path))
    manager.set_owner_identity(agent_id, agent_type, TEAM, agent_type)
    return SimpleNamespace(
        id=agent_id,
        name=agent_type,
        named_agent_type=agent_type,
        team_id=TEAM,
        is_team_lead=is_team_lead,
        access_role=AGENT_ROLE_TEAM_LEAD if is_team_lead else AGENT_ROLE_WORKER,
        authorization_config={"enabled": True, "cedar_binary_path": str(BINARY)},
        task_manager=manager,
        instance_root=layout.root,
        instance_config_path=None,
        protocol1=AgentProtocol1Collaborators(
            control_coordinator=control,
            work_bridge=None,
        ),
        stores=AgentStoreRegistry(team_custody_repository=custody_repo),
        turn_execution=AgentTurnExecutionState(
            interrupted_turn_sessions={},
            pending_interrupt_responses={},
            processed_task_steering_ids=set(),
        ),
        paused=False,
        is_executing=False,
        main_lane_busy=False,
        should_exit=asyncio.Event(),
        pending_work=AgentPendingWorkState(
            task=None,
            requested=False,
        ),
        continue_pending_work=AsyncMock(),
        mid_turn_steering={},
        runtime_housekeeping=AgentRuntimeHousekeepingState(agent_id_by_name={}),
        named_agent_type_queue_map={},
        logger=logging.getLogger(f"test.live.step9.{agent_id}"),
        team_comms=SimpleNamespace(send_message=AsyncMock()),
    )


def _add_agent_task(
    agent: SimpleNamespace,
    *,
    gw_id: HostIdentity,
    task_id: str,
    person: PersonPrincipal = ADMIN_PRINCIPAL,
    person_ref: str = ADMIN_REF,
    conversation_id: str = "conv-step9",
    state: ProgressState = ProgressState.WAITING,
) -> None:
    signed = root_task_token(
        gw_id,
        team=TEAM,
        person_ref=person_ref,
        root_task_id=task_id,
        request_id=f"req_{task_id}",
        issued=utc_now(),
    )
    meta = MessageMeta(conversation_id=conversation_id, msg_correlation_id=f"corr-{task_id}")
    meta.gateway_context = GatewayContext(
        task_context=signed,
        delivery_ref="dr_" + "A" * 43,
        canonical_user_id=person.person_id,
    )
    agent.task_manager.add_task(
        Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement=f"Step 9 {task_id}"),
        MessageHeader(from_agent_id="gateway", to_routing_path=agent.named_agent_type),
        meta,
        owner_person_id=person.person_id,
        protocol1_custody=True,
        protocol1_root_task_id=task_id,
        protocol1_origin="person_request",
        awaiting_custody=False,
    )
    agent.task_manager.update_main_task_state(task_id, state, format_timestamp(utc_now()))


def _seed_claimed_custody(
    custody_repo: TeamCustodyRepository,
    *,
    task_id: str,
    holder_agent_id: str,
    holder_agent_type: str,
    holder_runtime_id: str,
    holder_role: str,
    person_ref: str = ADMIN_REF,
    now: Optional[datetime] = None,
) -> None:
    ts = now or utc_now()
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id=task_id,
            root_task_id=task_id,
            parent_task_id=None,
            request_id=f"req_{task_id}",
            task_number=1,
            origin="person_request" if holder_role == "lead" else "delegation",
            requester_id="web" if holder_role == "lead" else LEAD_AGENT_ID,
            requester_target="edge" if holder_role == "lead" else "agent",
            target_kind="agent",
            target_id=holder_agent_id,
            dispatch_message_id=f"msg_{task_id}",
            authority_token={"token_id": f"tok_{task_id}"},
            person_ref=person_ref,
            schedule_id=None,
            objective_id=None,
            copy_expires_at=ts + timedelta(hours=1),
            now=ts,
        )
    )
    claim = custody_repo.process_claim(
        team_id=TEAM,
        task_id=task_id,
        claimant_agent_id=holder_agent_id,
        claimant_runtime_id=holder_runtime_id,
        claimant_agent_type=holder_agent_type,
        claimant_roles=frozenset({"lead_host" if holder_role == "lead" else "worker_host"}),
        claimant_agent_types=frozenset({holder_agent_type}),
        claimant_session_role=holder_role,
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=ts,
    )
    assert claim.decision == "confirmed"


def _pause_agent_with_live_interrupt(
    agent: SimpleNamespace,
    *,
    task_id: str,
    request_ids: list[str],
    interrupt_id: str,
) -> Any:
    """Attach a live interrupted turn session + ACCESS_REQUEST_BLOCKER to ``agent``."""

    reason: dict[str, Any] = {
        "kind": "access_request",
        "access_request_id": request_ids[0],
        ACCESS_REQUEST_IDS_KEY: list(request_ids),
    }
    interrupt = SimpleNamespace(id=interrupt_id, interrupt_id=interrupt_id, name="request_access", reason=reason)
    result = SimpleNamespace(stop_reason="interrupt", interrupts=[interrupt])
    record_human_interaction_blocker(
        agent.task_manager,
        task_id,
        {
            "kind": ACCESS_REQUEST_BLOCKER,
            "interrupt_id": interrupt_id,
            **reason,
        },
    )
    # Minimal live session object matching what access_request_runtime inspects.
    session = SimpleNamespace(
        task_id=task_id,
        interrupts=[interrupt],
        pending_recovery_directive=None,
        resuming=False,
    )
    agent.turn_execution.interrupted_turn_sessions[task_id] = session
    # Sanity-check our interrupt structure matches Strands interrupt format.
    assert result.interrupts[0].id == interrupt_id
    return session


async def _admit_async(
    tm: TaskManager,
    decoded: DecodedProtocol1TaskRequest,
    replay_ledger: Protocol1ReplayLedger,
    replay_admission: ReplayAdmission,
) -> ReplayStatus:
    _, status = _admit_into_tm(tm, decoded, replay_ledger, replay_admission)
    return status


@dataclass
class _Step9LiveEnv:
    tmp_path: Path
    layout: InstanceLayout
    storage: StorageSettings
    gw_id: HostIdentity
    access_repo: AccessRepository
    custody_repo: TeamCustodyRepository
    gateway_inbox: GatewayAccessInbox
    agent_requests: AccessRequests
    lead: SimpleNamespace
    worker1: SimpleNamespace
    worker2: SimpleNamespace
    decisions_by_agent: dict[str, list[tuple[DecodedAccessDecision, str]]]
    wire_spy: _WireSpy


@asynccontextmanager
async def _step9_live_env(
    broker: Any,
    tmp_path: Path,
    *,
    tag: str,
) -> AsyncIterator[_Step9LiveEnv]:
    """Spin up gateway, team_services, lead, worker1, and worker2 on live operator-mode NATS 2.15.3."""

    clear_spelling_cache()
    access_runtime._runtime_access.cache_clear()

    now = utc_now()
    trust_env = _issue_live_trust(tmp_path / f"trust_{tag}", now)
    layout = InstanceLayout.at(tmp_path / f"inst_{tag}")
    layout.root.mkdir(parents=True, exist_ok=True)
    layout.workspaces_dir.mkdir(parents=True, exist_ok=True)
    (layout.workspaces_dir / "team" / "finance").mkdir(parents=True, exist_ok=True)
    reports_dir = tmp_path / f"external_reports_{tag}"
    reports_dir.mkdir(parents=True, exist_ok=True)
    # Existing file inside a registered data folder triggers real FolderTargetRefused on apply.
    (reports_dir / "q1.csv").write_text("rev,10\n", encoding="utf-8")

    db_path = tmp_path / f"step9_{tag}.db"
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    store_data_folder(storage, "reports", reports_dir, writable=True, team_id=TEAM)
    access_repo = _seed_people(storage, now)
    custody_repo = TeamCustodyRepository(storage)
    people = PeopleDirectory(access_repo, team_id=TEAM)
    person_refs = {ADMIN_ID: ADMIN_REF, ALICE_ID: ALICE_REF}

    gw_inbox: Optional[GatewayAccessInbox] = None
    agent_cedar: Optional[CedarAccessClient] = None

    async with AsyncExitStack() as stack:
        admin = await connect(stack, broker, "admin")
        gw_conn = await connect(stack, broker, "gateway")
        lead_conn = await connect(stack, broker, "lead")
        worker1_conn = await connect(stack, broker, "worker")
        worker2_conn = await _connect_worker2(stack, broker)
        services_conn = await connect(stack, broker, "services")

        await _provision_step7b_topology(
            admin,
            agents=(LEAD_AGENT_ID, WORKER1_AGENT_ID, WORKER2_AGENT_ID),
        )
        wire_spy = await _install_wire_spy(stack, admin.nc)

        lead_trust = trust_env["make_store"]("lead")
        w1_trust = trust_env["make_store"]("w1")
        w2_trust = trust_env["make_store"]("w2")
        ts_trust = trust_env["make_store"]("ts")

        stack.enter_context(
            use_process_verifier(
                AuthorityTokenVerifier(trust=lambda: ts_trust.store, people=access_repo)
            )
        )

        lead_live = LiveHost(lead_conn.nc, trust_env["lead_id"], lead_trust, clock=utc_now)
        w1_live = LiveHost(worker1_conn.nc, trust_env["worker1_id"], w1_trust, clock=utc_now)
        w2_live = LiveHost(worker2_conn.nc, trust_env["worker2_id"], w2_trust, clock=utc_now)
        ts_live = LiveHost(services_conn.nc, trust_env["ts_id"], ts_trust, clock=utc_now)

        # 1. Real GatewayProtocol1WorkBridge + real GatewayAccessInbox
        gw_outbox_db = StorageSettings(
            backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / f"gw_{tag}.db"))
        )
        gw_outbox = Protocol1DurableOutbox(
            repository=Protocol1DurableOutboxRepository(gw_outbox_db),
            js=gw_conn.nc.jetstream(),
            owner_scope=f"gateway:{TEAM}:web",
            identity_provider=lambda: trust_env["gw_id"],
            clock=utc_now,
        )
        gw_bridge = GatewayProtocol1WorkBridge(
            team_id=TEAM,
            edge_ids=("web",),
            outbox=gw_outbox,
            replay_ledger=Protocol1ReplayLedger(gw_outbox_db, receiver_scope=f"gateway:{TEAM}:web"),
            projection=SimpleNamespace(),  # type: ignore[arg-type]
            requests=SimpleNamespace(),  # type: ignore[arg-type]
            manager_client=SimpleNamespace(),  # type: ignore[arg-type]
            identity_provider=lambda: trust_env["gw_id"],
            admin_targets_resolver=lambda: (),
            clock=utc_now,
        )
        emitted: list[Any] = []

        async def _emit(event: Any) -> None:
            emitted.append(event)

        gw_inbox = GatewayAccessInbox(
            settings=GatewayAccessInboxSettings(
                team_id=TEAM,
                instance_name="step9-live",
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

        # Agent-side AccessRequests on the same shared AccessRepository + real Cedar.
        agent_cedar = CedarAccessClient(binary=str(BINARY))
        agent_service = AccessService(
            store=AccessRepository(storage),
            catalog=load_catalog(layout.root),
            cedar=agent_cedar,
            team_id=TEAM,
            agent_role_of=agent_role_resolver(LEAD_TYPE),
        )
        agent_requests = AccessRequests(
            service=agent_service,
            inbox=StoredAccessInbox(agent_service.store),
            lead_agent_type=LEAD_TYPE,
        )

        # 2. Real team_services TeamWorkInbox + TeamAccessDecisionService (sharing storage for atomic replay+outbox)
        ts_outbox = Protocol1DurableOutbox(
            repository=Protocol1DurableOutboxRepository(storage),
            js=services_conn.nc.jetstream(),
            owner_scope=f"team_services:{TEAM}",
            identity_provider=lambda: trust_env["ts_id"],
            clock=utc_now,
        )
        ts_replay = Protocol1ReplayLedger(storage, receiver_scope=f"team_services:{TEAM}")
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
            outbox=ts_outbox,
            clock=utc_now,
        )
        await _run_in_stack(stack, lambda stop: ts_inbox.run(stop))

        # 3. Real AgentProtocol1WorkBridge + Protocol1ControlCoordinator on lead, worker1, worker2
        decisions_by_agent: dict[str, list[tuple[DecodedAccessDecision, str]]] = {
            LEAD_AGENT_ID: [],
            WORKER1_AGENT_ID: [],
            WORKER2_AGENT_ID: [],
        }

        async def _start_agent(
            *,
            agent_id: str,
            agent_type: str,
            agent_role: str,
            is_team_lead: bool,
            nc: Any,
            live: LiveHost,
            identity: HostIdentity,
            bridge_tag: str,
        ) -> SimpleNamespace:
            control = Protocol1ControlCoordinator(agent_id=agent_id)
            agent = _make_live_agent(
                db_path=db_path,
                layout=layout,
                agent_id=agent_id,
                agent_type=agent_type,
                is_team_lead=is_team_lead,
                control=control,
                custody_repo=custody_repo,
            )
            bridge_db = StorageSettings(
                backend="sqlite",
                sqlite=SqliteStorageSettings(path=str(tmp_path / f"bridge_{tag}_{bridge_tag}.db")),
            )
            replay = Protocol1ReplayLedger(bridge_db, receiver_scope=f"agent:{agent_id}:{tag}")

            def _resolve_person(person_ref: str) -> Optional[str]:
                p = access_repo.team_person_by_ref(TEAM, person_ref)
                return p.person_id if p is not None else None

            async def _on_access_decision(
                decoded: DecodedAccessDecision,
                verified: Any,
                adm: ReplayAdmission,
                taken_over_from_agent_id: Optional[str] = None,
            ) -> ReplayStatus:
                outcome = await control.handle_access_decision(
                    decoded,
                    verified,
                    agent=agent,
                    team_custody_repo=custody_repo,
                    team_id=TEAM,
                    taken_over_from_agent_id=taken_over_from_agent_id,
                )
                decisions_by_agent[agent_id].append((decoded, outcome))
                return replay.record_standalone(adm)

            bridge = create_agent_protocol1_work_bridge(
                team_id=TEAM,
                agent_id=agent_id,
                outbox_repository=Protocol1DurableOutboxRepository(bridge_db),
                replay_ledger=replay,
                js=nc.jetstream(),
                owner_scope=f"host:{TEAM}:{identity.runtime}",
                identity_provider=lambda: identity,
                on_task_request=lambda d, adm: _admit_async(agent.task_manager, d, replay, adm),
                on_access_decision=_on_access_decision,
                control_coordinator=control,
                team_custody_repo=custody_repo,
                agent_role=agent_role,
                inbox_ready=lambda: True,
                person_resolver=_resolve_person,
            )
            agent.protocol1.work_bridge = bridge
            await _run_in_stack(
                stack,
                lambda stop: bridge.run(SimpleNamespace(live=live, identity=identity, nc=nc), stop),
            )
            return agent

        lead = await _start_agent(
            agent_id=LEAD_AGENT_ID,
            agent_type=LEAD_TYPE,
            agent_role="lead",
            is_team_lead=True,
            nc=lead_conn.nc,
            live=lead_live,
            identity=trust_env["lead_id"],
            bridge_tag="lead",
        )
        worker1 = await _start_agent(
            agent_id=WORKER1_AGENT_ID,
            agent_type=POOL_TYPE,
            agent_role="worker",
            is_team_lead=False,
            nc=worker1_conn.nc,
            live=w1_live,
            identity=trust_env["worker1_id"],
            bridge_tag="w1",
        )
        worker2 = await _start_agent(
            agent_id=WORKER2_AGENT_ID,
            agent_type=POOL_TYPE,
            agent_role="worker",
            is_team_lead=False,
            nc=worker2_conn.nc,
            live=w2_live,
            identity=trust_env["worker2_id"],
            bridge_tag="w2",
        )

        try:
            yield _Step9LiveEnv(
                tmp_path=tmp_path,
                layout=layout,
                storage=storage,
                gw_id=trust_env["gw_id"],
                access_repo=access_repo,
                custody_repo=custody_repo,
                gateway_inbox=gw_inbox,
                agent_requests=agent_requests,
                lead=lead,
                worker1=worker1,
                worker2=worker2,
                decisions_by_agent=decisions_by_agent,
                wire_spy=wire_spy,
            )
        finally:
            if gw_inbox is not None:
                gw_inbox.close()
            if agent_cedar is not None:
                agent_cedar.close()
            access_runtime._runtime_access.cache_clear()
            clear_spelling_cache()


# ---------------------------------------------------------------------------
# Scenario 1: granted (including lifetime == "until" with exact expires_at)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_step9_granted_with_until_expiry_resumes_worker_and_zero_legacy_traffic(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A5(1): Gateway decide(APPROVE, keep=True, keep_hours=4) -> access.resolved ->
    team_services -> access.decision(granted, lifetime='until', expires_at=...) -> worker."""

    async with _step9_live_env(isolated_broker, tmp_path, tag="granted") as env:
        task_id = "task-live9-granted"
        _add_agent_task(env.worker1, gw_id=env.gw_id, task_id=task_id, person=ADMIN_PRINCIPAL)
        _seed_claimed_custody(
            env.custody_repo,
            task_id=task_id,
            holder_agent_id=WORKER1_AGENT_ID,
            holder_agent_type=POOL_TYPE,
            holder_runtime_id="worker-host-1",
            holder_role="worker",
        )
        worker_principal = AgentPrincipal(
            WORKER1_AGENT_ID, POOL_TYPE, AGENT_ROLE_WORKER, TEAM, work_id=task_id
        )
        submitted = env.agent_requests.submit(
            requester=worker_principal,
            person=ADMIN_PRINCIPAL,
            target=SCHEDULES_TARGET,
            level=AccessLevel.WRITE,
            reason="Update weekly schedules",
            task_id=task_id,
            conversation_id="conv-step9",
        )
        req = submitted.request
        assert req is not None and req.status is AccessRequestStatus.WAITING

        session = _pause_agent_with_live_interrupt(
            env.worker1,
            task_id=task_id,
            request_ids=[req.request_id],
            interrupt_id="int-live9-granted",
        )

        # Decide via real GatewayAccessInbox with keep=True, keep_hours=4 -> lifetime="until".
        decided = await env.gateway_inbox.decide(
            ADMIN_ID,
            req.request_id,
            AccessReviewChoice.APPROVE,
            keep=True,
            keep_hours=4,
        )
        assert decided["status"] == AccessRequestStatus.GRANTED.value
        stored = env.access_repo.get_request(req.request_id)
        assert stored is not None and stored.status is AccessRequestStatus.GRANTED
        assert req.request_id not in {r.request_id for r in env.access_repo.unsent_resolutions(TEAM)}

        await _wait_until(
            lambda: len(env.decisions_by_agent[WORKER1_AGENT_ID]) == 1
            and len(env.wire_spy.frames_of_kind("access.decision")) == 1,
            timeout=15.0,
        )

        decoded, outcome = env.decisions_by_agent[WORKER1_AGENT_ID][0]
        assert outcome == "resumed_live"
        assert decoded.request_id == req.request_id
        assert decoded.task_id == task_id
        assert decoded.state == "granted"
        assert decoded.level == "write"
        assert decoded.lifetime == GrantLifetime.UNTIL.value
        assert decoded.expires_at is not None

        # F12 (TST-3): Assert expires_at against the actual stored GrantV1.expires_at_utc,
        # not just back against the wire frame it was decoded from.
        stored_agent_grants = [
            grant
            for grant_id in stored.grant_ids
            if (grant := env.access_repo.get(grant_id)) is not None
            and grant.kind is GrantKind.ACCESS
            and grant.subject.kind is not SubjectKind.USER
        ]
        assert stored_agent_grants, "Expected at least one stored non-USER ACCESS grant"
        expected_grant = max(stored_agent_grants, key=lasting_order)
        assert expected_grant.lifetime is GrantLifetime.UNTIL
        assert expected_grant.expires_at_utc is not None
        assert decoded.expires_at == format_timestamp(expected_grant.expires_at_utc)
        assert stored.decided_at_utc is not None
        expected_target = stored.decided_at_utc + timedelta(hours=4)
        assert abs((expected_grant.expires_at_utc - expected_target).total_seconds()) <= 5.0

        # Verify wire access.resolved carried access_request authority token and access.decision
        # carried matching expires_at from the stored grant.
        resolved_frames = env.wire_spy.frames_of_kind("access.resolved")
        decision_frames = env.wire_spy.frames_of_kind("access.decision")
        assert len(resolved_frames) == 1
        assert resolved_frames[0]["body"]["request_id"] == req.request_id
        assert resolved_frames[0]["body"]["keep_hours"] == 4
        assert resolved_frames[0]["authority"]["bound_to"] == {
            "type": "access_request",
            "id": req.request_id,
        }
        assert len(decision_frames) == 1
        assert decision_frames[0]["audience"]["id"] == WORKER1_AGENT_ID
        assert decision_frames[0]["body"]["status"]["state"] == "granted"
        assert decision_frames[0]["body"]["status"]["lifetime"] == "until"
        assert decision_frames[0]["body"]["status"]["expires_at"] == format_timestamp(
            expected_grant.expires_at_utc
        )

        # Verify durable recovery directive persisted before ACK and live interrupt staged.
        assert task_id in env.worker1.turn_execution.pending_interrupt_responses
        steering = env.worker1.turn_execution.pending_interrupt_responses[task_id]
        assert steering.interrupt_responses[0]["response"]["status"] == "granted"
        assert steering.interrupt_responses[0]["response"]["access_request_id"] == req.request_id
        assert session.pending_recovery_directive is not None
        persisted_directive = env.worker1.task_manager.read_runtime_resume_directive(task_id)
        assert persisted_directive == session.pending_recovery_directive
        task_info = env.worker1.task_manager.get_task_info(task_id)
        assert task_info is not None
        assert any(
            (h.details or {}).get("event") == INTERRUPT_RESPONSE_RECOVERY_EVENT
            for h in task_info.task.execution_history
        )
        assert env.decisions_by_agent[WORKER2_AGENT_ID] == []
        env.wire_spy.assert_zero_legacy_access_resolution_traffic()


# ---------------------------------------------------------------------------
# Scenario 2: denied (with note)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_step9_denied_with_note_carries_note_end_to_end(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A5(2): Gateway decide(DENY, note=...) propagates note over access.resolved ->
    access.decision into the worker's staged interrupt response and durable directive."""

    async with _step9_live_env(isolated_broker, tmp_path, tag="denied") as env:
        task_id = "task-live9-denied"
        _add_agent_task(env.worker1, gw_id=env.gw_id, task_id=task_id, person=ADMIN_PRINCIPAL)
        _seed_claimed_custody(
            env.custody_repo,
            task_id=task_id,
            holder_agent_id=WORKER1_AGENT_ID,
            holder_agent_type=POOL_TYPE,
            holder_runtime_id="worker-host-1",
            holder_role="worker",
        )
        worker_principal = AgentPrincipal(
            WORKER1_AGENT_ID, POOL_TYPE, AGENT_ROLE_WORKER, TEAM, work_id=task_id
        )
        req = env.agent_requests.submit(
            requester=worker_principal,
            person=ADMIN_PRINCIPAL,
            target=SCHEDULES_TARGET,
            level=AccessLevel.WRITE,
            reason="Change schedule",
            task_id=task_id,
            conversation_id="conv-step9",
        ).request
        assert req is not None

        session = _pause_agent_with_live_interrupt(
            env.worker1,
            task_id=task_id,
            request_ids=[req.request_id],
            interrupt_id="int-live9-denied",
        )

        deny_note = "Keep schedules read-only until after Friday's release."
        decided = await env.gateway_inbox.decide(
            ADMIN_ID,
            req.request_id,
            AccessReviewChoice.DENY,
            note=deny_note,
        )
        assert decided["status"] == AccessRequestStatus.DENIED.value

        await _wait_until(
            lambda: len(env.decisions_by_agent[WORKER1_AGENT_ID]) == 1
            and len(env.wire_spy.frames_of_kind("access.decision")) == 1,
            timeout=15.0,
        )

        decoded, outcome = env.decisions_by_agent[WORKER1_AGENT_ID][0]
        assert outcome == "resumed_live"
        assert decoded.state == "denied"
        assert decoded.note == deny_note

        decision_frames = env.wire_spy.frames_of_kind("access.decision")
        assert len(decision_frames) == 1
        assert decision_frames[0]["body"]["status"] == {"state": "denied", "note": deny_note}

        steering = env.worker1.turn_execution.pending_interrupt_responses[task_id]
        resp = steering.interrupt_responses[0]["response"]
        assert resp["status"] == "denied"
        assert resp["note"] == deny_note
        assert session.pending_recovery_directive is not None
        assert deny_note in session.pending_recovery_directive
        env.wire_spy.assert_zero_legacy_access_resolution_traffic()


# ---------------------------------------------------------------------------
# Scenario 3: refused when applied (with reason)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_step9_refused_when_applied_delivers_reason_end_to_end(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A5(3): Approving a folder target that is an existing file on disk closes as REFUSED,
    stores zero grants, emits access.decision(state='refused', code='invalid_target', message=...),
    and resumes the waiting worker with the refusal reason."""

    async with _step9_live_env(isolated_broker, tmp_path, tag="refused") as env:
        task_id = "task-live9-refused"
        _add_agent_task(env.worker1, gw_id=env.gw_id, task_id=task_id, person=ADMIN_PRINCIPAL)
        _seed_claimed_custody(
            env.custody_repo,
            task_id=task_id,
            holder_agent_id=WORKER1_AGENT_ID,
            holder_agent_type=POOL_TYPE,
            holder_runtime_id="worker-host-1",
            holder_role="worker",
        )
        worker_principal = AgentPrincipal(
            WORKER1_AGENT_ID, POOL_TYPE, AGENT_ROLE_WORKER, TEAM, work_id=task_id
        )
        # q1.csv is an existing file inside data/reports -> FolderTargetRefused on apply.
        file_as_folder = TargetRefV1(kind=TargetKind.FOLDER, id="data/reports/q1.csv")
        req = env.agent_requests.submit(
            requester=worker_principal,
            person=ADMIN_PRINCIPAL,
            target=file_as_folder,
            level=AccessLevel.READ,
            reason="Read payroll folder",
            task_id=task_id,
            conversation_id="conv-step9",
        ).request
        assert req is not None

        session = _pause_agent_with_live_interrupt(
            env.worker1,
            task_id=task_id,
            request_ids=[req.request_id],
            interrupt_id="int-live9-refused",
        )

        decided = await env.gateway_inbox.decide(
            ADMIN_ID,
            req.request_id,
            AccessReviewChoice.APPROVE,
            keep=False,
        )
        assert decided["status"] == AccessRequestStatus.REFUSED.value
        stored_refused = env.access_repo.get_request(req.request_id)
        assert stored_refused is not None
        assert stored_refused.status is AccessRequestStatus.REFUSED
        assert stored_refused.grant_ids == ()
        expected_reason = refused_when_applied_text(stored_refused)
        assert expected_reason

        await _wait_until(
            lambda: len(env.decisions_by_agent[WORKER1_AGENT_ID]) == 1
            and len(env.wire_spy.frames_of_kind("access.decision")) == 1,
            timeout=15.0,
        )

        decoded, outcome = env.decisions_by_agent[WORKER1_AGENT_ID][0]
        assert outcome == "resumed_live"
        assert decoded.state == "refused"
        assert decoded.refused_code == "invalid_target"
        assert decoded.refused_message == expected_reason

        decision_frames = env.wire_spy.frames_of_kind("access.decision")
        assert len(decision_frames) == 1
        assert decision_frames[0]["body"]["status"] == {
            "state": "refused",
            "code": "invalid_target",
            "message": expected_reason,
        }

        steering = env.worker1.turn_execution.pending_interrupt_responses[task_id]
        resp = steering.interrupt_responses[0]["response"]
        assert resp["status"] == "refused"
        assert resp["reason"] == expected_reason
        assert session.pending_recovery_directive is not None
        assert expected_reason in session.pending_recovery_directive
        env.wire_spy.assert_zero_legacy_access_resolution_traffic()


# ---------------------------------------------------------------------------
# Scenario 4: multi-request batch pause (stays paused until last decided)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_step9_multi_request_batch_stays_paused_until_last_decided(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A5(4): A task waiting on two access requests stays paused after the first decision
    and resumes only when the second (last) decision arrives."""

    async with _step9_live_env(isolated_broker, tmp_path, tag="batch") as env:
        task_id = "task-live9-batch"
        _add_agent_task(env.worker1, gw_id=env.gw_id, task_id=task_id, person=ADMIN_PRINCIPAL)
        _seed_claimed_custody(
            env.custody_repo,
            task_id=task_id,
            holder_agent_id=WORKER1_AGENT_ID,
            holder_agent_type=POOL_TYPE,
            holder_runtime_id="worker-host-1",
            holder_role="worker",
        )
        worker_principal = AgentPrincipal(
            WORKER1_AGENT_ID, POOL_TYPE, AGENT_ROLE_WORKER, TEAM, work_id=task_id
        )
        req1 = env.agent_requests.submit(
            requester=worker_principal,
            person=ADMIN_PRINCIPAL,
            target=SCHEDULES_TARGET,
            level=AccessLevel.WRITE,
            reason="Batch item 1",
            task_id=task_id,
            conversation_id="conv-step9",
        ).request
        req2 = env.agent_requests.submit(
            requester=worker_principal,
            person=ADMIN_PRINCIPAL,
            target=X_TOOL_TARGET,
            level=AccessLevel.READ,
            reason="Batch item 2",
            task_id=task_id,
            conversation_id="conv-step9",
        ).request
        assert req1 is not None and req2 is not None

        session = _pause_agent_with_live_interrupt(
            env.worker1,
            task_id=task_id,
            request_ids=[req1.request_id, req2.request_id],
            interrupt_id="int-live9-batch",
        )

        # Decide only the first request -> task must stay paused!
        await env.gateway_inbox.decide(ADMIN_ID, req1.request_id, AccessReviewChoice.APPROVE, keep=False)
        await _wait_until(lambda: len(env.decisions_by_agent[WORKER1_AGENT_ID]) == 1, timeout=15.0)

        decoded1, outcome1 = env.decisions_by_agent[WORKER1_AGENT_ID][0]
        assert decoded1.request_id == req1.request_id
        assert outcome1 == "batch_waiting"
        assert task_id not in env.worker1.turn_execution.pending_interrupt_responses
        assert session.pending_recovery_directive is None
        assert get_human_interaction_blocker(env.worker1.task_manager, task_id) is not None

        # Decide the second (last) request -> task resumes now!
        await env.gateway_inbox.decide(
            ADMIN_ID,
            req2.request_id,
            AccessReviewChoice.DENY,
            note="No web search needed",
        )
        await _wait_until(lambda: len(env.decisions_by_agent[WORKER1_AGENT_ID]) == 2, timeout=15.0)

        decoded2, outcome2 = env.decisions_by_agent[WORKER1_AGENT_ID][1]
        assert decoded2.request_id == req2.request_id
        assert outcome2 == "resumed_live"
        assert task_id in env.worker1.turn_execution.pending_interrupt_responses
        assert session.pending_recovery_directive is not None
        assert req1.request_id in session.pending_recovery_directive
        assert req2.request_id in session.pending_recovery_directive
        assert "No web search needed" in session.pending_recovery_directive
        env.wire_spy.assert_zero_legacy_access_resolution_traffic()


# ---------------------------------------------------------------------------
# Scenario 5: custody-reassigned holder (lands on work.control.<new_holder>)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_step9_custody_reassigned_holder_receives_access_decision(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A5(5): When task custody moves from researcher-2 to researcher-3 before the person
    decides, team_services routes access.decision to work.control.researcher-3 (never
    researcher-2) and researcher-3 resumes the task from its directive."""

    async with _step9_live_env(isolated_broker, tmp_path, tag="custody") as env:
        task_id = "task-live9-custody"
        now = utc_now()

        # Request was originally submitted by worker1 (researcher-2).
        w1_principal = AgentPrincipal(
            WORKER1_AGENT_ID, POOL_TYPE, AGENT_ROLE_WORKER, TEAM, work_id=task_id
        )
        req = env.agent_requests.submit(
            requester=w1_principal,
            person=ADMIN_PRINCIPAL,
            target=SCHEDULES_TARGET,
            level=AccessLevel.WRITE,
            reason="Continue after worker handoff",
            task_id=task_id,
            conversation_id="conv-step9",
        ).request
        assert req is not None
        assert req.requester_agent_id == WORKER1_AGENT_ID

        # Custody now belongs to worker2 (researcher-3), which holds the waiting task + blocker.
        _seed_claimed_custody(
            env.custody_repo,
            task_id=task_id,
            holder_agent_id=WORKER2_AGENT_ID,
            holder_agent_type=POOL_TYPE,
            holder_runtime_id="worker-host-2",
            holder_role="worker",
            now=now,
        )
        _add_agent_task(env.worker2, gw_id=env.gw_id, task_id=task_id, person=ADMIN_PRINCIPAL, state=ProgressState.WAITING)
        record_human_interaction_blocker(
            env.worker2.task_manager,
            task_id,
            {
                "kind": ACCESS_REQUEST_BLOCKER,
                "interrupt_id": "int-live9-custody",
                "access_request_id": req.request_id,
                ACCESS_REQUEST_IDS_KEY: [req.request_id],
            },
        )

        # Person decides in GatewayAccessInbox -> team_services must route to WORKER2_AGENT_ID!
        decided = await env.gateway_inbox.decide(
            ADMIN_ID,
            req.request_id,
            AccessReviewChoice.APPROVE,
            keep=False,
        )
        assert decided["status"] == AccessRequestStatus.GRANTED.value

        await _wait_until(
            lambda: len(env.decisions_by_agent[WORKER2_AGENT_ID]) == 1
            and len(env.wire_spy.frames_of_kind("access.decision")) == 1,
            timeout=15.0,
        )

        decoded, outcome = env.decisions_by_agent[WORKER2_AGENT_ID][0]
        assert outcome == "resumed_from_directive"
        assert decoded.request_id == req.request_id
        assert decoded.state == "granted"

        # Verify wire frame targeted WORKER2_AGENT_ID and WORKER1_AGENT_ID received nothing.
        decision_frames = env.wire_spy.frames_of_kind("access.decision")
        assert len(decision_frames) == 1
        assert decision_frames[0]["audience"]["id"] == WORKER2_AGENT_ID
        assert env.decisions_by_agent[WORKER1_AGENT_ID] == []

        # Verify worker2 cleared the blocker, persisted the directive, and moved task to ACCEPTED.
        assert get_human_interaction_blocker(env.worker2.task_manager, task_id) is None
        info = env.worker2.task_manager.get_task_info(task_id)
        assert info is not None
        assert info.state is ProgressState.ACCEPTED
        env.wire_spy.assert_zero_legacy_access_resolution_traffic()


# ---------------------------------------------------------------------------
# Scenario 6: set_up_tools run (on_access_decided)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_step9_set_up_tools_run_settles_on_access_decision(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A5(6): Deciding an access request belonging to a lead's ToolSetupRunV1 routes
    gateway -> work.team -> work.control.lead -> handle_access_decision -> on_access_decided
    and settles the setup run cleanly."""

    async with _step9_live_env(isolated_broker, tmp_path, tag="setup") as env:
        task_id = "task-live9-setup"
        now = utc_now()
        _add_agent_task(env.lead, gw_id=env.gw_id, task_id=task_id, person=ADMIN_PRINCIPAL, state=ProgressState.WAITING)
        _seed_claimed_custody(
            env.custody_repo,
            task_id=task_id,
            holder_agent_id=LEAD_AGENT_ID,
            holder_agent_type=LEAD_TYPE,
            holder_runtime_id="lead-host-1",
            holder_role="lead",
            now=now,
        )
        lead_principal = AgentPrincipal(
            LEAD_AGENT_ID, LEAD_TYPE, AGENT_ROLE_TEAM_LEAD, TEAM, work_id=task_id
        )
        req = env.agent_requests.submit(
            requester=lead_principal,
            person=ADMIN_PRINCIPAL,
            target=SCHEDULES_TARGET,
            level=AccessLevel.WRITE,
            reason="Set up schedules tool",
            task_id=task_id,
            conversation_id="conv-step9",
        ).request
        assert req is not None

        run_id = "setup-live9-1"
        run = ToolSetupRunV1(
            run_id=run_id,
            team_id=TEAM,
            task_id=task_id,
            person_id=ADMIN_ID,
            agent_id=LEAD_AGENT_ID,
            agent_type=LEAD_TYPE,
            tool_ids=("fn:schedules",),
            purpose="Set up schedules tool",
            status=RUN_WAITING,
            pieces=(
                RunPieceV1(
                    piece_id="piece-access-1",
                    tool_id="fn:schedules",
                    kind=PIECE_ACCESS,
                    status=WAITING,
                    request_id=req.request_id,
                ),
            ),
        )
        run_repository(env.lead).create(run)
        record_human_interaction_blocker(
            env.lead.task_manager,
            task_id,
            {
                "kind": SETUP_RUN_BLOCKER,
                "run_id": run_id,
                "interrupt_id": "int-live9-setup",
            },
        )

        # Decide via real GatewayAccessInbox -> work.team -> work.control.lead -> on_access_decided!
        decided = await env.gateway_inbox.decide(
            ADMIN_ID,
            req.request_id,
            AccessReviewChoice.APPROVE,
            keep=False,
        )
        assert decided["status"] == AccessRequestStatus.GRANTED.value

        await _wait_until(
            lambda: len(env.decisions_by_agent[LEAD_AGENT_ID]) == 1
            and len(env.wire_spy.frames_of_kind("access.decision")) == 1,
            timeout=15.0,
        )

        decoded, outcome = env.decisions_by_agent[LEAD_AGENT_ID][0]
        assert outcome == "tool_setup_run_handled"
        assert decoded.request_id == req.request_id
        assert decoded.state == "granted"

        # Verify the ToolSetupRunV1 settled and the lead task resumed from note!
        updated_run = run_repository(env.lead).get(run_id)
        assert updated_run is not None
        assert updated_run.status != RUN_WAITING
        assert updated_run.pieces[0].status in SETTLED
        assert updated_run.pieces[0].status == "done"
        assert get_human_interaction_blocker(env.lead.task_manager, task_id) is None
        info = env.lead.task_manager.get_task_info(task_id)
        assert info is not None
        assert info.state is ProgressState.ACCEPTED

        decision_frames = env.wire_spy.frames_of_kind("access.decision")
        assert len(decision_frames) == 1
        assert decision_frames[0]["audience"]["id"] == LEAD_AGENT_ID
        env.wire_spy.assert_zero_legacy_access_resolution_traffic()

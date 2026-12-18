"""Live operator-mode NATS 2.15.3 end-to-end verification for Phase 4 Step 5 (A5, A6, B4).

Runs real operator-mode ``nats-server`` v2.15.3 with per-role JWTs generated from
``contracts/messages/v1/generated/permissions/*.json``, real ``TeamWorkInbox``,
real ``TeamCustodyService`` / ``PersonSteeringService`` / ``SteeringDecisionService`` /
``TaskOperations`` on ``svc.team``, real ``Protocol1DurableOutbox``, and real lead + worker
``AgentProtocol1WorkBridge`` + ``Protocol1ControlCoordinator`` + ``WorkerHoldRegistry``:

1. Sibling isolation & offline counts (A5, A6): two active workers of the SAME type plus
   one offline worker -> ``tasks.steer`` holds only the two active workers, collects real
   ``task.account`` frames over JetStream, marks the offline worker unreachable, wakes the
   lead with fenced context -> lead calls ``intent.set`` + ``steering.decide`` (steers S1,
   releases S2; S2 NEVER receives S1's guidance) -> ``ledger.fact(intent_changed)`` updates
   active workers -> ``tasks.progress.reply.steering`` reports exact counts.
2. Mid-hold restart resilience (B4): restarting BOTH ``team_services`` AND the lead mid-hold
   preserves steering sessions and accounts in persistent storage; restarted lead runs
   ``_transition_recovered_tasks`` to promote the root to priority front and resolves the
   held worker cleanly through restarted ``team_services``.
3. Shortened hold expiry (A5): expiring ``hold_until`` causes ``team_services`` to deliver
   ``task.steer(guidance, source="person_after_timeout")`` to the held worker, emit
   ``ledger.fact(hold_timed_out)`` to the lead, and surface ``timed_out=1`` with the gateway
   timeout warning in ``tasks.progress``.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import AsyncExitStack
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

import pytest

from access_control.authority_verifier import (
    AuthorityTokenVerifier,
    use_process_verifier,
)
from access_control.people_directory import PeopleDirectory
from assistant_gateway.application.task_progress import GatewayTaskProgressService
from custom_agents.conversation_store import ConversationStore
from custom_agents.lead_steering_runtime import (
    build_turn_steering_instruction,
)
from custom_agents.protocol1_control_work import (
    DecodedLedgerFact,
    DecodedTaskSteer,
    Protocol1ControlCoordinator,
)
from custom_agents.protocol1_custody_runtime import Protocol1CustodyCoordinator
from custom_agents.protocol1_work import create_agent_protocol1_work_bridge
from custom_agents.runtime_recovery import _transition_recovered_tasks
from custom_agents.task_queue_safety import next_ready_task
from custom_agents.task_steering_runtime import register_protocol1_steering_hooks
from custom_agents.work_ledger import (
    LABEL_KIND_SUBTASK,
    WorkLedger,
    WorkLedgerChanges,
    WorkLedgerLabelAllocation,
    WorkLedgerTaskUpsert,
)
from custom_agents.worker_steering_hold import (
    attach_hold_registry_to_task_manager,
    get_worker_hold_registry,
)
from custom_messages.contracts.routing_v1 import (
    LEAD_GUIDANCE_SOURCE,
    TIMEOUT_GUIDANCE_SOURCE,
)
from custom_messages.enums import ProgressState
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.ids import new_message_id
from custom_transport.protocol1.live import LiveHost, Receiver, utc_now
from custom_transport.protocol1.state_records import StateRecords
from custom_transport.protocol1.trust_state import PersistentTrustStore
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import (
    Protocol1ReplayLedger,
    ReplayAdmission,
    ReplayStatus,
)
from storage.runtime_state_repository import create_runtime_state_repository
from storage.team_custody_repository import TeamCustodyRepository
from storage.team_steering_sql import STEERING_STATE_WITH_LEAD
from team_services.custody import TeamCustodyService
from team_services.custody_operations import CustodyOperations
from team_services.person_steering import PersonSteeringService
from team_services.service import OperationFamily
from team_services.steering_decisions import SteeringDecisionService
from team_services.stream_withdrawal import StreamWithdrawalService
from team_services.task_activity import TaskActivityReader
from team_services.tasks import TaskOperations, TeamTaskStopper
from team_services.team_view import TeamViewTaskWriter
from team_services.work_inbox import TeamWorkInbox
from tests.test_live_delegation_custody import (
    ALICE_ID,
    ALICE_REF,
    LEAD_AGENT_ID,
    POOL_TYPE,
    WORKER1_AGENT_ID,
    WORKER2_AGENT_ID,
    _connect_worker2,
    _issue_live_trust,
    _make_task_manager,
    _noop_timeout_handback,
    _run_in_stack,
    _wait_until,
)
from tests.test_live_message_contract import (
    COUNT,
    INSTALLATION,
    TEAM,
    connect,
    isolated_broker,  # noqa: F401 - pytest fixture
)
from tests.test_live_step7b_stops_handbacks import _provision_step7b_topology
from tests.test_live_step8_gateway_ops import (
    ALICE_DELIVERY_REF,
    LEAD_TYPE,
    _add_tm_task,
    _admit_async,
    _gw_command,
    _install_operational_spy,
    _make_svc_router,
    _make_worker_stub,
    _seed_live_task,
    _seed_step8_people,
)

pytestmark = [pytest.mark.integration, pytest.mark.live, pytest.mark.nats]

WORKER3_OFFLINE_ID = "researcher-offline-3"


class _LiveClock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> datetime:
        self.now = self.now + timedelta(seconds=seconds)
        return self.now


def _start_step5_team_services(
    *,
    tmp_path: Path,
    services_nc: Any,
    ts_live: LiveHost,
    ts_id: HostIdentity,
    ts_trust: PersistentTrustStore,
    storage: StorageSettings,
    clock: Callable[[], datetime],
    reachable_agents: set[str],
    steering_account_wait_seconds: int = 15,
    steering_hold_seconds: int = 300,
) -> dict[str, Any]:
    """Start real Phase 4 Step 5 team_services stack wired to live NATS JetStream."""

    ts_records = StateRecords.on_connection(services_nc, lambda: ts_id, ts_trust)
    custody_repo = TeamCustodyRepository(storage)
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    replay_ledger = Protocol1ReplayLedger(storage, receiver_scope=f"team_services:{TEAM}")
    access_repo = AccessRepository(storage)
    people = PeopleDirectory(access_repo, team_id=TEAM)
    runtime_state_repo = create_runtime_state_repository(storage_settings=storage)
    conversations = ConversationStore(
        str(tmp_path / "ts_conv.db"),
        artifacts_dir=tmp_path / "ts_artifacts",
        storage_settings=storage,
    )
    js = services_nc.jetstream()
    outbox = Protocol1DurableOutbox(
        repository=outbox_repo,
        js=js,
        owner_scope=f"team_services:{TEAM}",
        identity_provider=lambda: ts_id,
        clock=clock,
    )
    team_view_writer = TeamViewTaskWriter(
        team_id=TEAM,
        records_fn=lambda: ts_records,
        repository=custody_repo,
        clock=clock,
    )
    stream_withdrawal = StreamWithdrawalService(
        team_id=TEAM,
        nc_fn=lambda: services_nc,
        partition_count_fn=lambda: COUNT,
    )
    custody_service = TeamCustodyService(
        team_id=TEAM,
        repository=custody_repo,
        team_view=team_view_writer,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALLATION,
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
    task_stopper = TeamTaskStopper(
        team_id=TEAM,
        custody_repository=custody_repo,
        custody_service=custody_service,
        people=people,
        runtime_state_repository=runtime_state_repo,
        clock=clock,
    )
    person_steering = PersonSteeringService(
        team_id=TEAM,
        repository=custody_repo,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALLATION,
        is_agent_reachable=lambda agent_id: agent_id in reachable_agents,
        steering_account_wait_seconds=steering_account_wait_seconds,
        steering_hold_seconds=steering_hold_seconds,
        clock=clock,
    )
    custody_service.set_person_steering(person_steering)
    steering_decisions = SteeringDecisionService(
        team_id=TEAM,
        repository=custody_repo,
        custody_service=custody_service,
        person_steering=person_steering,
        team_view=team_view_writer,
        clock=clock,
    )
    task_ops = TaskOperations(
        team_id=TEAM,
        custody_repository=custody_repo,
        custody_service=custody_service,
        stopper=task_stopper,
        people=people,
        activity=TaskActivityReader(
            team_id=TEAM,
            held_records=runtime_state_repo,
            access_requests=access_repo,
            clock=clock,
        ),
        steering=person_steering,
        steering_decisions=steering_decisions,
        team_view=team_view_writer,
        mid_turn_steering_for=lambda _t: {"enabled": True},
        lead_agent_type=LEAD_TYPE,
        clock=clock,
    )
    inbox = TeamWorkInbox(
        team_id=TEAM,
        live_fn=lambda: ts_live,
        conversations=conversations,
        outbox_repository=outbox_repo,
        replay_ledger=replay_ledger,
        custody=custody_service,
        person_steering=person_steering,
        outbox=outbox,
        clock=clock,
    )
    families: list[OperationFamily] = [custody_ops.family(), task_ops.family()]
    return {
        "inbox": inbox,
        "outbox": outbox,
        "custody_repo": custody_repo,
        "custody_service": custody_service,
        "person_steering": person_steering,
        "steering_decisions": steering_decisions,
        "task_ops": task_ops,
        "runtime_state_repo": runtime_state_repo,
        "families": families,
    }


async def _start_step5_agent_bridge(
    stack: AsyncExitStack,
    *,
    tmp_path: Path,
    tag: str,
    nc: Any,
    live: LiveHost,
    identity: HostIdentity,
    agent_id: str,
    agent_role: str,
    tm: Any,
    access_repo: AccessRepository,
    custody_repo: TeamCustodyRepository,
    agent_stub: SimpleNamespace,
    coord: Protocol1CustodyCoordinator,
    control: Protocol1ControlCoordinator,
    clock: Callable[[], datetime],
    steers_log: list[DecodedTaskSteer],
    facts_log: list[DecodedLedgerFact],
) -> Any:
    """Create and start a real AgentProtocol1WorkBridge wired to live NATS JetStream."""

    db = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / f"{tag}.db")))
    replay = Protocol1ReplayLedger(db, receiver_scope=f"agent:{agent_id}:{tag}")

    def _resolve_person(person_ref: str) -> Optional[str]:
        p = access_repo.team_person_by_ref(TEAM, person_ref)
        return p.person_id if p is not None else None

    async def _on_steer(decoded: DecodedTaskSteer, verified: Any, adm: ReplayAdmission) -> ReplayStatus:
        await control.handle_task_steer(
            decoded,
            verified,
            agent=agent_stub,
            team_custody_repo=custody_repo,
            team_id=TEAM,
            blob_store=None,
        )
        steers_log.append(decoded)
        return replay.record_standalone(adm)

    async def _on_ledger_fact(
        decoded: DecodedLedgerFact,
        verified: Any,
        adm: ReplayAdmission,
        taken_over_from_agent_id: Optional[str] = None,
    ) -> ReplayStatus:
        status = await control.handle_ledger_fact(
            agent_stub,
            decoded=decoded,
            verified=verified,
            replay_admission=adm,
            taken_over_from_agent_id=taken_over_from_agent_id,
        )
        facts_log.append(decoded)
        return status

    bridge = create_agent_protocol1_work_bridge(
        team_id=TEAM,
        agent_id=agent_id,
        agent_role=agent_role,
        outbox_repository=Protocol1DurableOutboxRepository(db),
        replay_ledger=replay,
        js=nc.jetstream(),
        owner_scope=f"host:{TEAM}:{identity.runtime}:{agent_id}",
        identity_provider=lambda: identity,
        on_task_request=lambda decoded, adm: _admit_async(tm, decoded, replay, adm),
        person_resolver=_resolve_person,
        custody_coordinator=coord,
        control_coordinator=control,
        on_task_steer=_on_steer,
        on_ledger_fact=_on_ledger_fact,
        team_custody_repo=custody_repo,
        team_lead_id_provider=lambda: LEAD_AGENT_ID,
        partitions=COUNT,
        clock=clock,
        inbox_ready=lambda: True,
        emit_claim_on_admit=True,
    )
    agent_stub.protocol1.work_bridge = bridge
    agent_stub.team_comms = bridge
    await _run_in_stack(
        stack,
        lambda stop: bridge.run(SimpleNamespace(live=live, identity=identity, nc=nc), stop),
    )
    return bridge


async def _lead_svc_command(
    lead_live: LiveHost,
    gw_identity: HostIdentity,
    kind: str,
    body: dict[str, Any],
    *,
    root_task_id: str,
    person_ref: str,
    now: datetime,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Send a real signed lead command (steering.decide / intent.set) over svc.team with gateway-signed root_task authority."""

    token = root_task_token(
        gw_identity,
        team=TEAM,
        root_task_id=root_task_id,
        request_id=f"req_{root_task_id}",
        person_ref=person_ref,
        issued=now,
    )
    payload = {"request_id": new_message_id(), **body}
    reply = await lead_live.request(
        kind,
        payload,
        {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
        team=TEAM,
        agent=LEAD_AGENT_ID,
        authority=token,
        timeout=timeout,
    )
    return dict(reply.raw["body"])


# ---------------------------------------------------------------------------
# A5 Scenario 1: Sibling isolation (A6) + offline worker counts + intent + progress
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_a5_sibling_isolation_offline_counts_accounts_intent_and_progress(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A5 + A6: Two active sibling workers of the same type + one offline worker.
    tasks.steer holds active workers, collects real task.account over JetStream, marks offline
    worker unreachable, lead sets intent + steers S1 + releases S2 (S2 never gets S1's guidance),
    and tasks.progress.reply.steering returns exact counts."""

    register_protocol1_steering_hooks()
    clock = _LiveClock(utc_now())
    trust_env = _issue_live_trust(tmp_path / "s1_trust", clock.now)
    storage = StorageSettings(
        backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "p4s5_s1.db"))
    )
    access_repo = _seed_step8_people(storage, clock.now)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        gw_conn = await connect(stack, isolated_broker, "gateway")
        services_conn = await connect(stack, isolated_broker, "services")
        lead_conn = await connect(stack, isolated_broker, "lead")
        w1_conn = await connect(stack, isolated_broker, "worker")
        w2_conn = await _connect_worker2(stack, isolated_broker)
        await _provision_step7b_topology(
            admin, agents=(LEAD_AGENT_ID, WORKER1_AGENT_ID, WORKER2_AGENT_ID)
        )
        op_spy = await _install_operational_spy(stack, admin.nc)

        gw_trust = trust_env["make_store"]("gw")
        ts_trust = trust_env["make_store"]("ts")
        lead_trust = trust_env["make_store"]("lead")
        w1_trust = trust_env["make_store"]("w1")
        w2_trust = trust_env["make_store"]("w2")
        stack.enter_context(
            use_process_verifier(
                AuthorityTokenVerifier(trust=lambda: ts_trust.store, people=access_repo)
            )
        )

        gw_live = LiveHost(gw_conn.nc, trust_env["gw_id"], gw_trust, clock=clock)
        ts_live = LiveHost(services_conn.nc, trust_env["ts_id"], ts_trust, clock=clock)
        lead_live = LiveHost(lead_conn.nc, trust_env["lead_id"], lead_trust, clock=clock)
        w1_live = LiveHost(w1_conn.nc, trust_env["worker1_id"], w1_trust, clock=clock)
        w2_live = LiveHost(w2_conn.nc, trust_env["worker2_id"], w2_trust, clock=clock)

        reachable = {LEAD_AGENT_ID, WORKER1_AGENT_ID, WORKER2_AGENT_ID}
        ts = _start_step5_team_services(
            tmp_path=tmp_path / "ts_s1",
            services_nc=services_conn.nc,
            ts_live=ts_live,
            ts_id=trust_env["ts_id"],
            ts_trust=ts_trust,
            storage=storage,
            clock=clock,
            reachable_agents=reachable,
        )
        router, side_by_side = _make_svc_router(ts["families"])
        receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1")
        svc_sub = await ts_live.serve("svc.team", receiver, router, side_by_side_kinds=side_by_side)
        stack.push_async_callback(svc_sub.unsubscribe)
        await services_conn.nc.flush()
        await _run_in_stack(stack, ts["inbox"].run)

        # Lead + two active sibling workers of the SAME type (POOL_TYPE).
        lead_tm = _make_task_manager(tmp_path, "s1_lead_tm", LEAD_AGENT_ID, LEAD_TYPE)
        w1_tm = _make_task_manager(tmp_path, "s1_w1_tm", WORKER1_AGENT_ID, POOL_TYPE)
        w2_tm = _make_task_manager(tmp_path, "s1_w2_tm", WORKER2_AGENT_ID, POOL_TYPE)

        lead_coord = Protocol1CustodyCoordinator(
            agent_id=LEAD_AGENT_ID, task_manager=lead_tm, on_timeout_handback=_noop_timeout_handback
        )
        w1_coord = Protocol1CustodyCoordinator(
            agent_id=WORKER1_AGENT_ID, task_manager=w1_tm, on_timeout_handback=_noop_timeout_handback
        )
        w2_coord = Protocol1CustodyCoordinator(
            agent_id=WORKER2_AGENT_ID, task_manager=w2_tm, on_timeout_handback=_noop_timeout_handback
        )
        lead_control = Protocol1ControlCoordinator(
            agent_id=LEAD_AGENT_ID, task_lock_registry=lead_coord.task_lock_registry
        )
        w1_control = Protocol1ControlCoordinator(
            agent_id=WORKER1_AGENT_ID, task_lock_registry=w1_coord.task_lock_registry
        )
        w2_control = Protocol1ControlCoordinator(
            agent_id=WORKER2_AGENT_ID, task_lock_registry=w2_coord.task_lock_registry
        )

        lead_stub = _make_worker_stub(
            agent_id=LEAD_AGENT_ID,
            agent_type=LEAD_TYPE,
            is_team_lead=True,
            tm=lead_tm,
            coord=lead_coord,
            control=lead_control,
            custody_repo=ts["custody_repo"],
            logger_name="test.live.p4s5.lead",
        )
        w1_stub = _make_worker_stub(
            agent_id=WORKER1_AGENT_ID,
            agent_type=POOL_TYPE,
            is_team_lead=False,
            tm=w1_tm,
            coord=w1_coord,
            control=w1_control,
            custody_repo=ts["custody_repo"],
            logger_name="test.live.p4s5.w1",
        )
        w2_stub = _make_worker_stub(
            agent_id=WORKER2_AGENT_ID,
            agent_type=POOL_TYPE,
            is_team_lead=False,
            tm=w2_tm,
            coord=w2_coord,
            control=w2_control,
            custody_repo=ts["custody_repo"],
            logger_name="test.live.p4s5.w2",
        )
        attach_hold_registry_to_task_manager(w1_stub)
        attach_hold_registry_to_task_manager(w2_stub)

        lead_steers: list[DecodedTaskSteer] = []
        w1_steers: list[DecodedTaskSteer] = []
        w2_steers: list[DecodedTaskSteer] = []
        lead_facts: list[DecodedLedgerFact] = []
        w1_facts: list[DecodedLedgerFact] = []
        w2_facts: list[DecodedLedgerFact] = []

        await _start_step5_agent_bridge(
            stack,
            tmp_path=tmp_path,
            tag="s1_lead",
            nc=lead_conn.nc,
            live=lead_live,
            identity=trust_env["lead_id"],
            agent_id=LEAD_AGENT_ID,
            agent_role="lead",
            tm=lead_tm,
            access_repo=access_repo,
            custody_repo=ts["custody_repo"],
            agent_stub=lead_stub,
            coord=lead_coord,
            control=lead_control,
            clock=clock,
            steers_log=lead_steers,
            facts_log=lead_facts,
        )
        await _start_step5_agent_bridge(
            stack,
            tmp_path=tmp_path,
            tag="s1_w1",
            nc=w1_conn.nc,
            live=w1_live,
            identity=trust_env["worker1_id"],
            agent_id=WORKER1_AGENT_ID,
            agent_role="worker",
            tm=w1_tm,
            access_repo=access_repo,
            custody_repo=ts["custody_repo"],
            agent_stub=w1_stub,
            coord=w1_coord,
            control=w1_control,
            clock=clock,
            steers_log=w1_steers,
            facts_log=w1_facts,
        )
        await _start_step5_agent_bridge(
            stack,
            tmp_path=tmp_path,
            tag="s1_w2",
            nc=w2_conn.nc,
            live=w2_live,
            identity=trust_env["worker2_id"],
            agent_id=WORKER2_AGENT_ID,
            agent_role="worker",
            tm=w2_tm,
            access_repo=access_repo,
            custody_repo=ts["custody_repo"],
            agent_stub=w2_stub,
            coord=w2_coord,
            control=w2_control,
            clock=clock,
            steers_log=w2_steers,
            facts_log=w2_facts,
        )

        # Seed root + 3 subtasks of the SAME type (w1 online, w2 online, w3 offline).
        root_id = "task_p4s5_root_1"
        sub_1, sub_2, sub_3 = "task_p4s5_sub_1", "task_p4s5_sub_2", "task_p4s5_sub_3"
        conv_id = "conv_p4s5_1"
        _seed_live_task(
            ts["custody_repo"],
            task_id=root_id,
            person_ref=ALICE_REF,
            now=clock.now,
            target_kind="agent",
            target_id=LEAD_AGENT_ID,
            conversation_id=conv_id,
            delivery_ref=ALICE_DELIVERY_REF,
            claim_by=(LEAD_AGENT_ID, LEAD_TYPE, "lead"),
        )
        for sub_id, holder_id in (
            (sub_1, WORKER1_AGENT_ID),
            (sub_2, WORKER2_AGENT_ID),
            (sub_3, WORKER3_OFFLINE_ID),
        ):
            _seed_live_task(
                ts["custody_repo"],
                task_id=sub_id,
                root_task_id=root_id,
                parent_task_id=root_id,
                person_ref=ALICE_REF,
                now=clock.now,
                target_kind="pool",
                target_id=POOL_TYPE,
                conversation_id=conv_id,
                delivery_ref=ALICE_DELIVERY_REF,
                claim_by=(holder_id, POOL_TYPE, "worker"),
            )

        _add_tm_task(lead_tm, root_id, to_routing_path=LEAD_TYPE, state=ProgressState.WAITING)
        _add_tm_task(w1_tm, sub_1, parent_task_id=root_id, root_task_id=root_id, to_routing_path=POOL_TYPE)
        _add_tm_task(w2_tm, sub_2, parent_task_id=root_id, root_task_id=root_id, to_routing_path=POOL_TYPE)

        # Seed WorkLedger rows on lead + workers so S1/S2/S3 labels and intent_changed updates work cleanly.
        lead_ledger = WorkLedger(
            repository=lead_tm.runtime_state_store,
            team_id=TEAM,
            owner_agent_id=LEAD_AGENT_ID,
            logger=logging.getLogger("test.live.p4s5.lead_ledger"),
        )
        lead_ledger.apply_changes(
            WorkLedgerChanges(
                task_upserts=(
                    WorkLedgerTaskUpsert(
                        task_id=root_id, root_task_id=root_id, person_ref=ALICE_ID, state="open"
                    ),
                ),
                label_allocations=(
                    WorkLedgerLabelAllocation(
                        task_id=root_id,
                        label_kind=LABEL_KIND_SUBTASK,
                        record_id=sub_1,
                        idempotency_key=f"subtask:{sub_1}",
                        summary="Analyze US Q4 revenue",
                        metadata={"holder": WORKER1_AGENT_ID, "agent_type": POOL_TYPE},
                    ),
                    WorkLedgerLabelAllocation(
                        task_id=root_id,
                        label_kind=LABEL_KIND_SUBTASK,
                        record_id=sub_2,
                        idempotency_key=f"subtask:{sub_2}",
                        summary="Draft executive formatting",
                        metadata={"holder": WORKER2_AGENT_ID, "agent_type": POOL_TYPE},
                    ),
                    WorkLedgerLabelAllocation(
                        task_id=root_id,
                        label_kind=LABEL_KIND_SUBTASK,
                        record_id=sub_3,
                        idempotency_key=f"subtask:{sub_3}",
                        summary="Legacy EMEA appendix (offline worker)",
                        metadata={"holder": WORKER3_OFFLINE_ID, "agent_type": POOL_TYPE},
                    ),
                ),
            )
        )
        for tm_w, w_id, s_id in (
            (w1_tm, WORKER1_AGENT_ID, sub_1),
            (w2_tm, WORKER2_AGENT_ID, sub_2),
        ):
            w_ledger = WorkLedger(
                repository=tm_w.runtime_state_store,
                team_id=TEAM,
                owner_agent_id=w_id,
                logger=logging.getLogger(f"test.live.p4s5.ledger.{w_id}"),
            )
            w_ledger.apply_changes(
                WorkLedgerChanges(
                    task_upserts=(
                        WorkLedgerTaskUpsert(
                            task_id=s_id,
                            root_task_id=root_id,
                            parent_task_id=root_id,
                            person_ref=ALICE_ID,
                            state="open",
                        ),
                    )
                )
            )

        # 1) Person sends tasks.steer over real svc.team.
        ps_id = new_message_id()
        steer_reply = await _gw_command(
            gw_live,
            "tasks.steer",
            {"steer_id": ps_id, "task_id": root_id, "text": "Switch Q4 revenue analysis to US only."},
            person_ref=ALICE_REF,
            now=clock.now,
        )
        assert steer_reply["outcome"] == "ok"
        assert steer_reply["state"] == "accepted"
        assert steer_reply["holds_sent"] == 2

        # 2) Both active workers receive signed hold frames, emit task.account -> team_services wakes lead!
        await _wait_until(
            lambda: (
                len(w1_steers) >= 1
                and len(w2_steers) >= 1
                and len(lead_steers) >= 1
            ),
            message="both active workers held, accounts collected over JetStream, and lead woken",
        )
        assert w1_steers[0].action_type == "hold"
        assert w2_steers[0].action_type == "hold"
        assert get_worker_hold_registry(w1_stub).is_actively_held(sub_1) is True
        assert get_worker_hold_registry(w2_stub).is_actively_held(sub_2) is True
        # Lead was promoted to priority front of queue!
        assert next_ready_task(lead_tm) == root_id

        # Fenced steering context shows both worker accounts and marks offline S3 UNREACHABLE.
        lead_ctx = await build_turn_steering_instruction(
            lead_stub, root_id, custody_repo=ts["custody_repo"]
        )
        assert lead_ctx is not None
        assert "Switch Q4 revenue analysis to US only." in lead_ctx
        assert "S1 (task_p4s5_sub_1)" in lead_ctx
        assert "S2 (task_p4s5_sub_2)" in lead_ctx
        assert "UNREACHABLE / CUT-OFF" in lead_ctx

        # 3) Lead updates shared intent (v0 -> v1) and decides per subtask over real svc.team!
        intent_reply = await _lead_svc_command(
            lead_live,
            trust_env["gw_id"],
            "intent.set",
            {
                "root_task_id": root_id,
                "seen_version": 0,
                "text": "Produce Q4 US-only revenue brief.",
            },
            root_task_id=root_id,
            person_ref=ALICE_REF,
            now=clock.now,
        )
        assert intent_reply["outcome"] == "ok" and intent_reply["version"] == 1

        decide_reply = await _lead_svc_command(
            lead_live,
            trust_env["gw_id"],
            "steering.decide",
            {
                "person_steering_id": ps_id,
                "root_task_id": root_id,
                "decision": {
                    "type": "decided",
                    "actions": [
                        {
                            "task_id": sub_1,
                            "action": {
                                "type": "guidance",
                                "source": LEAD_GUIDANCE_SOURCE,
                                "text": "Drop EMEA rows; compute Q4 US SaaS revenue only.",
                            },
                        },
                        {
                            "task_id": sub_2,
                            "action": {"type": "release"},
                        },
                    ],
                },
            },
            root_task_id=root_id,
            person_ref=ALICE_REF,
            now=clock.now,
        )
        assert decide_reply["outcome"] == "ok"

        # 4) Wait for w1 guidance + steering_seen receipt, w2 release, and intent_changed facts!
        await _wait_until(
            lambda: (
                any(s.action_type == "guidance" for s in w1_steers)
                and any(s.action_type == "release" for s in w2_steers)
                and any(f.fact_type == "intent_changed" for f in w1_facts)
                and any(f.fact_type == "intent_changed" for f in w2_facts)
                and any(f.fact_type == "steering_seen" for f in lead_facts)
            ),
            message="w1 received tailored guidance + steering_seen, w2 received release, intent_changed reached workers",
        )

        # A6 sibling isolation: w2 NEVER received ANY guidance frame (only hold + release)!
        assert [s.action_type for s in w2_steers] == ["hold", "release"]
        assert all(s.guidance_text is None for s in w2_steers)
        assert get_worker_hold_registry(w1_stub).is_actively_held(sub_1) is False
        assert get_worker_hold_registry(w2_stub).is_actively_held(sub_2) is False

        # C06 + C41: Both active workers updated WorkLedger intent_version=1 & intent_text!
        for tm_w, w_id, s_id in (
            (w1_tm, WORKER1_AGENT_ID, sub_1),
            (w2_tm, WORKER2_AGENT_ID, sub_2),
        ):
            w_ledger = WorkLedger(
                repository=tm_w.runtime_state_store,
                team_id=TEAM,
                owner_agent_id=w_id,
                logger=logging.getLogger("test.live.p4s5.check"),
            )
            row = w_ledger.get_task(s_id)
            assert row is not None and row.intent_version == 1
            assert row.intent_text == "Produce Q4 US-only revenue brief."

        # 5) Person queries tasks.progress -> exact steering counts & gateway plain-language wording!
        prog = await _gw_command(
            gw_live,
            "tasks.progress",
            {
                "request_id": new_message_id(),
                "conversation_id": conv_id,
                "delivery_ref": ALICE_DELIVERY_REF,
            },
            person_ref=ALICE_REF,
            now=clock.now,
        )
        assert prog["outcome"] == "ok" and prog["state"] == "active"
        steering_summary = prog["steering"]
        assert steering_summary["state"] == "passed_on"
        assert steering_summary["held"] == 0
        # 2 active targets (sub_1 steered & confirmed + sub_2 released); sub_3 was unreachable offline (total=3).
        assert steering_summary["reached"] == 2
        assert steering_summary["total"] == 3
        # Verify exact stored target statuses: sub_1 guided+seen, sub_2 released, sub_3 unreachable!
        targets = {
            t.task_id: t for t in ts["custody_repo"].list_steering_targets(TEAM, ps_id)
        }
        assert targets[sub_1].decision_action == "guidance" and targets[sub_1].steering_seen_at is not None
        assert targets[sub_2].decision_action == "release"
        assert targets[sub_3].reachable is False
        rendered_prog = GatewayTaskProgressService.render(prog)
        assert "passed on to workers (2 of 3 workers confirmed)" in rendered_prog

        await admin.nc.flush()
        assert op_spy == []


# ---------------------------------------------------------------------------
# A5 Scenario 2: B4 mid-hold restart of BOTH lead and team_services
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_a5_b4_mid_hold_restart_of_lead_and_team_services(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A5 + B4: Restarting both team_services and the lead mid-hold preserves the open steering
    session + accounts, promotes the root on lead restart recovery, and completes cleanly."""

    register_protocol1_steering_hooks()
    monkeypatch.setattr("custom_agents.pending_work_runtime.schedule_pending_work", lambda _a: None)
    monkeypatch.setattr(
        "custom_agents.runtime_recovery.tell_task_about_its_restarts",
        lambda *_a, **_kw: asyncio.sleep(0),
    )

    clock = _LiveClock(utc_now())
    trust_env = _issue_live_trust(tmp_path / "s2_trust", clock.now)
    storage = StorageSettings(
        backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "p4s5_s2.db"))
    )
    lead_tm_storage = StorageSettings(
        backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "p4s5_s2_lead_tm.db"))
    )
    access_repo = _seed_step8_people(storage, clock.now)
    reachable = {LEAD_AGENT_ID, WORKER1_AGENT_ID}

    async with AsyncExitStack() as outer_stack:
        admin = await connect(outer_stack, isolated_broker, "admin")
        gw_conn = await connect(outer_stack, isolated_broker, "gateway")
        w1_conn = await connect(outer_stack, isolated_broker, "worker")
        await _provision_step7b_topology(admin, agents=(LEAD_AGENT_ID, WORKER1_AGENT_ID))
        op_spy = await _install_operational_spy(outer_stack, admin.nc)

        gw_trust = trust_env["make_store"]("gw")
        ts_trust = trust_env["make_store"]("ts")
        lead_trust = trust_env["make_store"]("lead")
        w1_trust = trust_env["make_store"]("w1")
        outer_stack.enter_context(
            use_process_verifier(
                AuthorityTokenVerifier(trust=lambda: ts_trust.store, people=access_repo)
            )
        )
        gw_live = LiveHost(gw_conn.nc, trust_env["gw_id"], gw_trust, clock=clock)
        w1_live = LiveHost(w1_conn.nc, trust_env["worker1_id"], w1_trust, clock=clock)

        # Persistent worker stays online across lead + team_services restart!
        w1_tm = _make_task_manager(tmp_path, "s2_w1_tm", WORKER1_AGENT_ID, POOL_TYPE)
        w1_coord = Protocol1CustodyCoordinator(
            agent_id=WORKER1_AGENT_ID, task_manager=w1_tm, on_timeout_handback=_noop_timeout_handback
        )
        w1_control = Protocol1ControlCoordinator(
            agent_id=WORKER1_AGENT_ID, task_lock_registry=w1_coord.task_lock_registry
        )
        custody_repo = TeamCustodyRepository(storage)
        w1_stub = _make_worker_stub(
            agent_id=WORKER1_AGENT_ID,
            agent_type=POOL_TYPE,
            is_team_lead=False,
            tm=w1_tm,
            coord=w1_coord,
            control=w1_control,
            custody_repo=custody_repo,
            logger_name="test.live.b4.w1",
        )
        attach_hold_registry_to_task_manager(w1_stub)
        w1_steers: list[DecodedTaskSteer] = []
        w1_facts: list[DecodedLedgerFact] = []
        await _start_step5_agent_bridge(
            outer_stack,
            tmp_path=tmp_path,
            tag="s2_w1",
            nc=w1_conn.nc,
            live=w1_live,
            identity=trust_env["worker1_id"],
            agent_id=WORKER1_AGENT_ID,
            agent_role="worker",
            tm=w1_tm,
            access_repo=access_repo,
            custody_repo=custody_repo,
            agent_stub=w1_stub,
            coord=w1_coord,
            control=w1_control,
            clock=clock,
            steers_log=w1_steers,
            facts_log=w1_facts,
        )

        root_id = "task_b4_root_1"
        sub_id = "task_b4_sub_1"
        conv_id = "conv_b4_1"
        _seed_live_task(
            custody_repo,
            task_id=root_id,
            person_ref=ALICE_REF,
            now=clock.now,
            target_kind="agent",
            target_id=LEAD_AGENT_ID,
            conversation_id=conv_id,
            delivery_ref=ALICE_DELIVERY_REF,
            claim_by=(LEAD_AGENT_ID, LEAD_TYPE, "lead"),
        )
        _seed_live_task(
            custody_repo,
            task_id=sub_id,
            root_task_id=root_id,
            parent_task_id=root_id,
            person_ref=ALICE_REF,
            now=clock.now,
            target_kind="pool",
            target_id=POOL_TYPE,
            conversation_id=conv_id,
            delivery_ref=ALICE_DELIVERY_REF,
            claim_by=(WORKER1_AGENT_ID, POOL_TYPE, "worker"),
        )
        _add_tm_task(w1_tm, sub_id, parent_task_id=root_id, root_task_id=root_id, to_routing_path=POOL_TYPE)

        # --- Process generation 1: Start team_services #1 + lead #1, enter hold, then crash both ---
        ps_id = new_message_id()
        async with AsyncExitStack() as gen1_stack:
            ts_conn_1 = await connect(gen1_stack, isolated_broker, "services")
            ts_live_1 = LiveHost(ts_conn_1.nc, trust_env["ts_id"], ts_trust, clock=clock)
            ts_1 = _start_step5_team_services(
                tmp_path=tmp_path / "ts_gen1",
                services_nc=ts_conn_1.nc,
                ts_live=ts_live_1,
                ts_id=trust_env["ts_id"],
                ts_trust=ts_trust,
                storage=storage,
                clock=clock,
                reachable_agents=reachable,
            )
            router_1, sbs_1 = _make_svc_router(ts_1["families"])
            receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1")
            sub_1 = await ts_live_1.serve("svc.team", receiver, router_1, side_by_side_kinds=sbs_1)
            gen1_stack.push_async_callback(sub_1.unsubscribe)
            await ts_conn_1.nc.flush()
            await _run_in_stack(gen1_stack, ts_1["inbox"].run)

            from custom_agents.task_manager import TaskManager

            lead_tm_1 = TaskManager(storage_settings=lead_tm_storage)
            lead_tm_1.set_owner_identity(LEAD_AGENT_ID, LEAD_AGENT_ID, TEAM, LEAD_TYPE)
            _add_tm_task(lead_tm_1, root_id, to_routing_path=LEAD_TYPE, state=ProgressState.WAITING)

            steer_reply = await _gw_command(
                gw_live,
                "tasks.steer",
                {"steer_id": ps_id, "task_id": root_id, "text": "Keep only US rows after restart."},
                person_ref=ALICE_REF,
                now=clock.now,
            )
            assert steer_reply["outcome"] == "ok" and steer_reply["holds_sent"] == 1

            # Wait until worker_1 receives hold, sends accounts, and team_services transitions session to with_lead.
            await _wait_until(
                lambda: (
                    (sess := custody_repo.get_steering_session(TEAM, ps_id)) is not None
                    and sess.state == STEERING_STATE_WITH_LEAD
                ),
                message="team_services gen1 collected worker account and transitioned session to with_lead",
            )
        # gen1_stack exited -> BOTH team_services #1 and lead #1 are completely shut down!
        assert get_worker_hold_registry(w1_stub).is_actively_held(sub_id) is True

        # --- Process generation 2: Restart BOTH team_services #2 AND lead #2 from persisted storage ---
        async with AsyncExitStack() as gen2_stack:
            ts_conn_2 = await connect(gen2_stack, isolated_broker, "services")
            lead_conn_2 = await connect(gen2_stack, isolated_broker, "lead")
            ts_live_2 = LiveHost(ts_conn_2.nc, trust_env["ts_id"], ts_trust, clock=clock)
            lead_live_2 = LiveHost(lead_conn_2.nc, trust_env["lead_id"], lead_trust, clock=clock)
            ts_2 = _start_step5_team_services(
                tmp_path=tmp_path / "ts_gen2",
                services_nc=ts_conn_2.nc,
                ts_live=ts_live_2,
                ts_id=trust_env["ts_id"],
                ts_trust=ts_trust,
                storage=storage,
                clock=clock,
                reachable_agents=reachable,
            )
            router_2, sbs_2 = _make_svc_router(ts_2["families"])
            receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1")
            sub_2 = await ts_live_2.serve("svc.team", receiver, router_2, side_by_side_kinds=sbs_2)
            gen2_stack.push_async_callback(sub_2.unsubscribe)
            await ts_conn_2.nc.flush()
            await _run_in_stack(gen2_stack, ts_2["inbox"].run)

            from custom_agents.task_manager import TaskManager

            lead_tm_2 = TaskManager(storage_settings=lead_tm_storage)
            lead_tm_2.set_owner_identity(LEAD_AGENT_ID, LEAD_AGENT_ID, TEAM, LEAD_TYPE)
            lead_tm_2.runtime_snapshot_coordinator.restore_runtime_state()
            assert lead_tm_2.get_task_info(root_id) is not None
            assert lead_tm_2.get_task_info(root_id).state == ProgressState.WAITING

            lead_coord_2 = Protocol1CustodyCoordinator(
                agent_id=LEAD_AGENT_ID, task_manager=lead_tm_2, on_timeout_handback=_noop_timeout_handback
            )
            lead_control_2 = Protocol1ControlCoordinator(
                agent_id=LEAD_AGENT_ID, task_lock_registry=lead_coord_2.task_lock_registry
            )
            lead_stub_2 = _make_worker_stub(
                agent_id=LEAD_AGENT_ID,
                agent_type=LEAD_TYPE,
                is_team_lead=True,
                tm=lead_tm_2,
                coord=lead_coord_2,
                control=lead_control_2,
                custody_repo=ts_2["custody_repo"],
                logger_name="test.live.b4.lead2",
            )
            lead_steers_2: list[DecodedTaskSteer] = []
            lead_facts_2: list[DecodedLedgerFact] = []
            await _start_step5_agent_bridge(
                gen2_stack,
                tmp_path=tmp_path,
                tag="s2_lead2",
                nc=lead_conn_2.nc,
                live=lead_live_2,
                identity=trust_env["lead_id"],
                agent_id=LEAD_AGENT_ID,
                agent_role="lead",
                tm=lead_tm_2,
                access_repo=access_repo,
                custody_repo=ts_2["custody_repo"],
                agent_stub=lead_stub_2,
                coord=lead_coord_2,
                control=lead_control_2,
                clock=clock,
                steers_log=lead_steers_2,
                facts_log=lead_facts_2,
            )

            # B4 restart recovery promotes WAITING root_id to priority front automatically!
            await _transition_recovered_tasks(lead_stub_2)
            assert lead_tm_2.get_task_info(root_id).state == ProgressState.ACCEPTED
            assert next_ready_task(lead_tm_2) == root_id

            # Restarted lead resolves held worker through restarted team_services!
            decide_reply = await _lead_svc_command(
                lead_live_2,
                trust_env["gw_id"],
                "steering.decide",
                {
                    "person_steering_id": ps_id,
                    "root_task_id": root_id,
                    "decision": {
                        "type": "decided",
                        "actions": [
                            {
                                "task_id": sub_id,
                                "action": {
                                    "type": "guidance",
                                    "source": LEAD_GUIDANCE_SOURCE,
                                    "text": "Continue with US rows only (post-restart decision).",
                                },
                            }
                        ],
                    },
                },
                root_task_id=root_id,
                person_ref=ALICE_REF,
                now=clock.now,
            )
            assert decide_reply["outcome"] == "ok"

            await _wait_until(
                lambda: (
                    any(s.action_type == "guidance" for s in w1_steers)
                    and not get_worker_hold_registry(w1_stub).is_actively_held(sub_id)
                ),
                message="restarted team_services delivered guidance to held worker and cleared hold",
            )
            await _wait_until(
                lambda: any(f.fact_type == "steering_seen" for f in lead_facts_2),
                message="restarted team_services recorded steering_seen and emitted ledger.fact to restarted lead",
            )
            prog = await _gw_command(
                gw_live,
                "tasks.progress",
                {
                    "request_id": new_message_id(),
                    "conversation_id": conv_id,
                    "delivery_ref": ALICE_DELIVERY_REF,
                },
                person_ref=ALICE_REF,
                now=clock.now,
            )
            assert prog["steering"]["state"] == "passed_on"
            assert prog["steering"]["reached"] == 1
            assert prog["steering"]["held"] == 0
            assert prog["steering"]["total"] == 1

        await admin.nc.flush()
        assert op_spy == []


# ---------------------------------------------------------------------------
# A5 Scenario 3: Shortened hold expiry -> person_after_timeout + hold_timed_out + warning
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_a5_shortened_hold_timeout_delivers_person_after_timeout_and_warning(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A5: Shortened steering_hold_seconds expires -> team_services delivers person_after_timeout
    guidance to the held worker, emits ledger.fact(hold_timed_out) to the lead, and tasks.progress
    surfaces timed_out=1 with the gateway warning wording."""

    register_protocol1_steering_hooks()
    clock = _LiveClock(utc_now())
    trust_env = _issue_live_trust(tmp_path / "s3_trust", clock.now)
    storage = StorageSettings(
        backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "p4s5_s3.db"))
    )
    access_repo = _seed_step8_people(storage, clock.now)
    reachable = {LEAD_AGENT_ID, WORKER1_AGENT_ID}

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        gw_conn = await connect(stack, isolated_broker, "gateway")
        services_conn = await connect(stack, isolated_broker, "services")
        lead_conn = await connect(stack, isolated_broker, "lead")
        w1_conn = await connect(stack, isolated_broker, "worker")
        await _provision_step7b_topology(admin, agents=(LEAD_AGENT_ID, WORKER1_AGENT_ID))
        op_spy = await _install_operational_spy(stack, admin.nc)

        gw_trust = trust_env["make_store"]("gw")
        ts_trust = trust_env["make_store"]("ts")
        lead_trust = trust_env["make_store"]("lead")
        w1_trust = trust_env["make_store"]("w1")
        stack.enter_context(
            use_process_verifier(
                AuthorityTokenVerifier(trust=lambda: ts_trust.store, people=access_repo)
            )
        )

        gw_live = LiveHost(gw_conn.nc, trust_env["gw_id"], gw_trust, clock=clock)
        ts_live = LiveHost(services_conn.nc, trust_env["ts_id"], ts_trust, clock=clock)
        lead_live = LiveHost(lead_conn.nc, trust_env["lead_id"], lead_trust, clock=clock)
        w1_live = LiveHost(w1_conn.nc, trust_env["worker1_id"], w1_trust, clock=clock)

        ts = _start_step5_team_services(
            tmp_path=tmp_path / "ts_s3",
            services_nc=services_conn.nc,
            ts_live=ts_live,
            ts_id=trust_env["ts_id"],
            ts_trust=ts_trust,
            storage=storage,
            clock=clock,
            reachable_agents=reachable,
            steering_account_wait_seconds=1,
            steering_hold_seconds=3,
        )
        router, side_by_side = _make_svc_router(ts["families"])
        receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1")
        svc_sub = await ts_live.serve("svc.team", receiver, router, side_by_side_kinds=side_by_side)
        stack.push_async_callback(svc_sub.unsubscribe)
        await services_conn.nc.flush()
        await _run_in_stack(stack, ts["inbox"].run)

        lead_tm = _make_task_manager(tmp_path, "s3_lead_tm", LEAD_AGENT_ID, LEAD_TYPE)
        w1_tm = _make_task_manager(tmp_path, "s3_w1_tm", WORKER1_AGENT_ID, POOL_TYPE)
        lead_coord = Protocol1CustodyCoordinator(
            agent_id=LEAD_AGENT_ID, task_manager=lead_tm, on_timeout_handback=_noop_timeout_handback
        )
        w1_coord = Protocol1CustodyCoordinator(
            agent_id=WORKER1_AGENT_ID, task_manager=w1_tm, on_timeout_handback=_noop_timeout_handback
        )
        lead_control = Protocol1ControlCoordinator(
            agent_id=LEAD_AGENT_ID, task_lock_registry=lead_coord.task_lock_registry
        )
        w1_control = Protocol1ControlCoordinator(
            agent_id=WORKER1_AGENT_ID, task_lock_registry=w1_coord.task_lock_registry
        )
        lead_stub = _make_worker_stub(
            agent_id=LEAD_AGENT_ID,
            agent_type=LEAD_TYPE,
            is_team_lead=True,
            tm=lead_tm,
            coord=lead_coord,
            control=lead_control,
            custody_repo=ts["custody_repo"],
            logger_name="test.live.timeout.lead",
        )
        w1_stub = _make_worker_stub(
            agent_id=WORKER1_AGENT_ID,
            agent_type=POOL_TYPE,
            is_team_lead=False,
            tm=w1_tm,
            coord=w1_coord,
            control=w1_control,
            custody_repo=ts["custody_repo"],
            logger_name="test.live.timeout.w1",
        )
        attach_hold_registry_to_task_manager(w1_stub)
        lead_steers: list[DecodedTaskSteer] = []
        w1_steers: list[DecodedTaskSteer] = []
        lead_facts: list[DecodedLedgerFact] = []
        w1_facts: list[DecodedLedgerFact] = []
        await _start_step5_agent_bridge(
            stack,
            tmp_path=tmp_path,
            tag="s3_lead",
            nc=lead_conn.nc,
            live=lead_live,
            identity=trust_env["lead_id"],
            agent_id=LEAD_AGENT_ID,
            agent_role="lead",
            tm=lead_tm,
            access_repo=access_repo,
            custody_repo=ts["custody_repo"],
            agent_stub=lead_stub,
            coord=lead_coord,
            control=lead_control,
            clock=clock,
            steers_log=lead_steers,
            facts_log=lead_facts,
        )
        await _start_step5_agent_bridge(
            stack,
            tmp_path=tmp_path,
            tag="s3_w1",
            nc=w1_conn.nc,
            live=w1_live,
            identity=trust_env["worker1_id"],
            agent_id=WORKER1_AGENT_ID,
            agent_role="worker",
            tm=w1_tm,
            access_repo=access_repo,
            custody_repo=ts["custody_repo"],
            agent_stub=w1_stub,
            coord=w1_coord,
            control=w1_control,
            clock=clock,
            steers_log=w1_steers,
            facts_log=w1_facts,
        )

        root_id = "task_timeout_root_1"
        sub_id = "task_timeout_sub_1"
        conv_id = "conv_timeout_1"
        _seed_live_task(
            ts["custody_repo"],
            task_id=root_id,
            person_ref=ALICE_REF,
            now=clock.now,
            target_kind="agent",
            target_id=LEAD_AGENT_ID,
            conversation_id=conv_id,
            delivery_ref=ALICE_DELIVERY_REF,
            claim_by=(LEAD_AGENT_ID, LEAD_TYPE, "lead"),
        )
        _seed_live_task(
            ts["custody_repo"],
            task_id=sub_id,
            root_task_id=root_id,
            parent_task_id=root_id,
            person_ref=ALICE_REF,
            now=clock.now,
            target_kind="pool",
            target_id=POOL_TYPE,
            conversation_id=conv_id,
            delivery_ref=ALICE_DELIVERY_REF,
            claim_by=(WORKER1_AGENT_ID, POOL_TYPE, "worker"),
        )
        _add_tm_task(lead_tm, root_id, to_routing_path=LEAD_TYPE, state=ProgressState.WAITING)
        _add_tm_task(w1_tm, sub_id, parent_task_id=root_id, root_task_id=root_id, to_routing_path=POOL_TYPE)

        ps_id = new_message_id()
        steer_reply = await _gw_command(
            gw_live,
            "tasks.steer",
            {"steer_id": ps_id, "task_id": root_id, "text": "Switch to metric units immediately."},
            person_ref=ALICE_REF,
            now=clock.now,
        )
        assert steer_reply["outcome"] == "ok" and steer_reply["holds_sent"] == 1
        await _wait_until(
            lambda: len(w1_steers) >= 1 and get_worker_hold_registry(w1_stub).is_actively_held(sub_id),
            message="worker entered hold on shortened steering_hold_seconds",
        )

        # Advance clock past steering_hold_seconds (3s) without any lead decision -> run sweep!
        clock.advance(5.0)
        await ts["person_steering"].scan_due_sessions()

        await _wait_until(
            lambda: (
                any(
                    s.action_type == "guidance" and s.guidance_source == TIMEOUT_GUIDANCE_SOURCE
                    for s in w1_steers
                )
                and any(f.fact_type == "hold_timed_out" for f in lead_facts)
            ),
            message="worker received person_after_timeout guidance and lead received ledger.fact(hold_timed_out)",
        )
        timeout_guidance = [
            s for s in w1_steers if s.action_type == "guidance" and s.guidance_source == TIMEOUT_GUIDANCE_SOURCE
        ]
        assert len(timeout_guidance) == 1
        assert timeout_guidance[0].guidance_text == "Switch to metric units immediately."
        assert get_worker_hold_registry(w1_stub).is_actively_held(sub_id) is False

        # Person queries tasks.progress -> state='timed_out' and gateway wording warns about timeout!
        prog = await _gw_command(
            gw_live,
            "tasks.progress",
            {
                "request_id": new_message_id(),
                "conversation_id": conv_id,
                "delivery_ref": ALICE_DELIVERY_REF,
            },
            person_ref=ALICE_REF,
            now=clock.now,
        )
        assert prog["outcome"] == "ok" and prog["state"] == "active"
        assert prog["steering"]["state"] == "timed_out"
        assert prog["steering"]["held"] == 0
        assert prog["steering"]["total"] == 1
        rendered_prog = GatewayTaskProgressService.render(prog)
        assert "hold timed out" in rendered_prog.lower()
        assert "sent directly to workers as written" in rendered_prog.lower()

        await admin.nc.flush()
        assert op_spy == []

"""Live end-to-end operator-mode NATS 2.15.3 tests for phase 3 step 7b (A6).

Runs real ``TeamWorkInbox`` + ``TeamCustodyService`` + ``StreamWithdrawalService`` +
``CustodyOperations`` (on ``svc.team``) + ``TeamViewTaskWriter``, ``ClientBlobStore`` on
``OBJ_UA1_BLOBS``, and ``AgentProtocol1WorkBridge`` + ``Protocol1CustodyCoordinator`` +
``Protocol1ControlCoordinator`` against an isolated operator-mode ``nats-server`` (v2.15.3)
with 96 partition mappings and real generated role JWTs from
``contracts/messages/v1/generated/permissions/*.json``:

1. ``task.stop`` reaches a worker holder immediately on ``work.control.<holder>`` even while
   the worker's inbox (``agent~<holder>``) holds many unread queued tasks, interrupting the
   active turn cleanly and recording ``stop_requested=True`` in ``team_services``.
2. ``team_services`` withdraws an unclaimed pool task from ``UA1_POOL_WORK_<team>`` under the
   real generated ``team_services`` JWT (while ``lead_host`` cannot delete stream messages
   directly) so a late claimant receives ``custody.moved(reason="withdrawn")`` and never starts it.
3. ``task.steer`` (``hold``, ``guidance`` with verified ``UA1_BLOBS`` attachment and
   ``replied_message``, and ``release``) delivered to a worker holder, verified, deduplicated,
   and recorded per Lead Ruling #14 Option A.
4. Lease-loss/drain ``task.handback`` + lead redispatch with ``body.reassignment`` onto a
   replacement worker on its own generated ``worker_host`` JWT (including ``team_services``
   prior-holder check and second worker ``custody.confirmed(custody_token=2)``).
5. Gone-holder custody takeover via ``custody.decide`` over ``svc.team`` enforcing the custody
   window, then emitting ``custody.moved(reason="adopted_elsewhere")`` to the former holder,
   ``custody.confirmed(reason="reassigned", custody_token=2)`` to the new holder, and updating
   ``UA1_TEAM_VIEW_<team>``.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import AsyncExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest
from nats.js.api import KeyValueConfig, StreamConfig
from pydantic import MISSING

from access_control.authority_verifier import (
    AuthorityTokenVerifier,
    use_process_verifier,
)
from access_control.people_directory import PeopleDirectory
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentTurnExecutionState,
)
from custom_agents.conversation_store import ConversationStore
from custom_agents.protocol1_control_work import (
    STEERING_HOLD_APPLIED_EVENT,
    STEERING_RELEASE_APPLIED_EVENT,
    DecodedTaskSteer,
    DecodedTaskStop,
    Protocol1ControlCoordinator,
)
from custom_agents.protocol1_custody_runtime import Protocol1CustodyCoordinator
from custom_agents.protocol1_work import (
    DecodedProtocol1TaskRequest,
    build_agent_protocol1_work_bridge,
    create_agent_protocol1_work_bridge,
)
from custom_messages.contracts.replied_message_v1 import RepliedMessage
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.contracts.worker_handback_v1 import WIND_DOWN_OTHER_CONTRACT
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.kinds import PROTOCOL
from custom_messages.wire.queues import (
    object_store_stream_config,
    object_store_streams,
    pool_stream_name,
)
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.blobs import BlobOwner, put_blob
from custom_transport.protocol1.contract_files import transport as contract_transport
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.knowledge_blobs import ClientBlobStore
from custom_transport.protocol1.live import LiveHost, Receiver, utc_now
from custom_transport.protocol1.state_records import StateRecords
from custom_transport.protocol1.trust_state import PersistentTrustStore
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from runtime_settings.schedule_workers import ScheduleWorkersConfig
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.delegated_task_repository import DelegatedTaskRepository
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import (
    Protocol1ReplayLedger,
    ReplayAdmission,
    ReplayStatus,
)
from storage.team_custody_repository import TeamCustodyRepository
from team_services.custody import (
    CLOCK_SKEW_SECONDS,
    CONNECTED_CUSTODY_WINDOW_SECONDS,
    TeamCustodyService,
)
from team_services.custody_operations import CustodyOperations
from team_services.stream_withdrawal import StreamWithdrawalService
from team_services.team_view import TeamViewTaskWriter
from custom_messages.team_view_keys import team_view_task_key
from team_services.work_inbox import TeamWorkInbox
from tests.queue_limits_support import queue_limits
from tests.test_live_delegation_custody import (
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
    _noop_timeout_handback,
    _provision_step7a_topology,
    _run_in_stack,
    _seed_people,
    _wait_until,
)
from tests.test_live_message_contract import (
    COUNT,
    INSTALLATION,
    TEAM,
    connect,
    isolated_broker,  # noqa: F401 - pytest fixture
)

pytestmark = [pytest.mark.integration, pytest.mark.live, pytest.mark.nats]


class _MutableClock:
    def __init__(self, initial: datetime) -> None:
        self.now = initial.astimezone(timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> datetime:
        self.now = self.now + timedelta(seconds=seconds)
        return self.now


async def _provision_step7b_topology(
    admin: Any,
    *,
    agents: tuple[str, ...] = (LEAD_AGENT_ID, WORKER1_AGENT_ID, WORKER2_AGENT_ID),
    pools: tuple[str, ...] = (POOL_TYPE,),
    with_blobs: bool = False,
    with_state_buckets: bool = False,
) -> None:
    """Provision protocol 1 streams, consumers, team view, and optional blobs/state KV buckets."""

    await _provision_step7a_topology(admin, agents=agents, pools=pools)
    admin_js = admin.nc.jetstream()
    if with_blobs:
        transport = contract_transport()
        (blob_stream,) = object_store_streams(transport)
        stream_cfg = object_store_stream_config(
            transport, blob_stream, queue_limits(blobs=16 * 1024 * 1024)
        )
        await admin_js.add_stream(config=StreamConfig.from_response(stream_cfg))
    if with_state_buckets:
        for bucket in (
            "UA1_HOSTS",
            "UA1_CERTS",
            "UA1_PLACEMENT",
            "UA1_AGENTS",
            f"UA1_BLOCK_LIST_{TEAM}",
        ):
            await admin_js.create_key_value(KeyValueConfig(bucket=bucket, direct=True))


def _start_step7b_team_services(
    *,
    tmp_path: Path,
    services_nc: Any,
    ts_live: LiveHost,
    ts_id: HostIdentity,
    ts_trust: PersistentTrustStore,
    storage: StorageSettings,
    clock: Any = utc_now,
) -> tuple[
    TeamWorkInbox,
    TeamCustodyService,
    CustodyOperations,
    TeamCustodyRepository,
    StateRecords,
]:
    """Start real TeamWorkInbox + TeamCustodyService + StreamWithdrawalService + CustodyOperations."""

    ts_records = StateRecords.on_connection(services_nc, lambda: ts_id, ts_trust)
    custody_repo = TeamCustodyRepository(storage)
    team_view_writer = TeamViewTaskWriter(
        team_id=TEAM,
        records_fn=lambda: ts_records,
        repository=custody_repo,
        clock=clock,
    )
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    replay_ledger = Protocol1ReplayLedger(storage, receiver_scope=f"team_services:{TEAM}")
    conversations = ConversationStore(
        str(tmp_path / "ts_conv.db"),
        artifacts_dir=tmp_path / "ts_artifacts",
        storage_settings=storage,
    )
    outbox = Protocol1DurableOutbox(
        repository=outbox_repo,
        js=services_nc.jetstream(),
        owner_scope=f"team_services:{TEAM}",
        identity_provider=lambda: ts_id,
        clock=clock,
    )
    stream_withdrawal = StreamWithdrawalService(
        team_id=TEAM,
        nc_fn=lambda: services_nc,
        partition_count_fn=lambda: COUNT,
    )
    access_repo = AccessRepository(storage)
    people = PeopleDirectory(access_repo, team_id=TEAM)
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
    inbox = TeamWorkInbox(
        team_id=TEAM,
        live_fn=lambda: ts_live,
        conversations=conversations,
        outbox_repository=outbox_repo,
        replay_ledger=replay_ledger,
        custody=custody_service,
        outbox=outbox,
        clock=clock,
    )
    return inbox, custody_service, custody_ops, custody_repo, ts_records


async def _write_live_host_record(
    *,
    nc: Any,
    identity: HostIdentity,
    trust: PersistentTrustStore,
    issued_at: datetime,
    started_at: datetime,
) -> None:
    """Publish a signed ``host`` record into live ``UA1_HOSTS`` under the host's own JWT."""

    records = StateRecords.on_connection(nc, lambda: identity, trust)
    cert = identity.certificate
    held = trust.store.held_record(
        "certificate",
        f"host.{INSTALLATION}.{identity.runtime}.{cert.membership_epoch}",
    )
    assert held is not None
    body = {
        "runtime": identity.runtime,
        "certificate": {
            "certificate_id": cert.certificate_id,
            "membership_epoch": cert.membership_epoch,
            "sha256": held[1],
        },
        "session_limit": cert.session_limit,
        "sessions_active": 1,
        "protocol": PROTOCOL,
        "contract_sha256": trust.store.contract_sha256,
        "state": "accepting",
        "health": "healthy",
        "components": [],
        "placement_labels": [],
        "outbox_depth": 0,
        "revocation_epoch_seen": cert.revocation_epoch,
        "started_at": format_timestamp(started_at),
        "heartbeat_at": format_timestamp(issued_at),
    }
    doc = records.signed(
        "host",
        identity.runtime,
        body,
        sequence=int(issued_at.timestamp() * 1000),
        issued_at=issued_at,
        expires_at=issued_at + timedelta(seconds=30),
    )
    await records.put("host", identity.runtime, doc)


async def _admit_async(
    tm: Any,
    decoded: DecodedProtocol1TaskRequest,
    replay_ledger: Protocol1ReplayLedger,
    replay_admission: ReplayAdmission,
) -> ReplayStatus:
    _, st = _admit_into_tm(tm, decoded, replay_ledger, replay_admission)
    return st


async def _record_standalone_async(
    replay_ledger: Protocol1ReplayLedger,
    replay_admission: ReplayAdmission,
) -> ReplayStatus:
    return replay_ledger.record_standalone(replay_admission)


# ---------------------------------------------------------------------------
# A6 Scenario 1: task.stop reaches worker holder immediately behind queued inbox work
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_step7b_task_stop_reaches_holder_immediately_behind_queued_inbox_work(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A6(1): Signed task.stop on work.control.<holder> reaches the worker immediately even
    while 20 unread task.request frames sit queued in the worker's agent~<holder> inbox,
    interrupting the active turn cleanly and marking stop_requested in team_services."""

    now = utc_now()
    trust_env = _issue_live_trust(tmp_path, now)
    shared_storage = StorageSettings(
        backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "stop_inbox.db"))
    )
    _seed_people(shared_storage, now)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        lead_conn = await connect(stack, isolated_broker, "lead")
        worker_conn = await connect(stack, isolated_broker, "worker")
        services_conn = await connect(stack, isolated_broker, "services")
        await _provision_step7b_topology(admin, agents=(LEAD_AGENT_ID, WORKER1_AGENT_ID))

        lead_trust = trust_env["make_store"]("lead")
        worker_trust = trust_env["make_store"]("worker1")
        ts_trust = trust_env["make_store"]("ts")
        access_repo = AccessRepository(shared_storage)
        stack.enter_context(
            use_process_verifier(
                AuthorityTokenVerifier(trust=lambda: ts_trust.store, people=access_repo)
            )
        )

        lead_live = LiveHost(lead_conn.nc, trust_env["lead_id"], lead_trust, clock=utc_now)
        worker_live = LiveHost(worker_conn.nc, trust_env["worker1_id"], worker_trust, clock=utc_now)
        ts_live = LiveHost(services_conn.nc, trust_env["ts_id"], ts_trust, clock=utc_now)

        inbox, _custody_svc, _custody_ops, custody_repo, _ts_records = _start_step7b_team_services(
            tmp_path=tmp_path,
            services_nc=services_conn.nc,
            ts_live=ts_live,
            ts_id=trust_env["ts_id"],
            ts_trust=ts_trust,
            storage=shared_storage,
        )
        await _run_in_stack(stack, inbox.run)

        def _resolve_person(person_ref: str) -> Optional[str]:
            p = access_repo.team_person_by_ref(TEAM, person_ref)
            return p.person_id if p is not None else None

        worker_tm = _make_task_manager(tmp_path, "worker_tm", WORKER1_AGENT_ID, POOL_TYPE)
        worker_confirmed: list[str] = []
        worker_stops: list[DecodedTaskStop] = []
        inbox_open = {"ready": True}
        active_turn_cancelled = asyncio.Event()

        worker_coord = Protocol1CustodyCoordinator(
            agent_id=WORKER1_AGENT_ID,
            task_manager=worker_tm,
            on_timeout_handback=_noop_timeout_handback,
            ack_wait_seconds=15.0,
            on_confirmed=lambda tid: worker_confirmed.append(tid),
        )
        from custom_agents.control_runtime import register_protocol1_stop_executor_hook

        register_protocol1_stop_executor_hook()
        worker_control = Protocol1ControlCoordinator(
            agent_id=WORKER1_AGENT_ID,
            task_lock_registry=worker_coord.task_lock_registry,
        )
        from unittest.mock import AsyncMock

        worker_agent_stub = SimpleNamespace(
            id=WORKER1_AGENT_ID,
            name="Researcher-2",
            team_id=TEAM,
            named_agent_type=POOL_TYPE,
            is_team_lead=False,
            task_manager=worker_tm,
            logger=logging.getLogger("test.live.7b.worker.stop"),
            _protocol1_control_coordinator=worker_control,
            protocol1=AgentProtocol1Collaborators(
                custody_coordinator=worker_coord,
                work_bridge=None,
            ),
            _team_custody_repository=custody_repo,
            team_comms=None,
            deferred_inbox=None,
            _active_turn_registry=None,
            refresh_self_agent_state=AsyncMock(),
            notify_context_after_turn=AsyncMock(),
            finalize_conversation_turn=AsyncMock(),
            named_agent_type_queue_map={},
            runtime_housekeeping=AgentRuntimeHousekeepingState(
                agent_id_by_name={},
                stop_reasons_by_task_id={},
                stop_reply_owner_counts={},
            ),
            turn_execution=AgentTurnExecutionState(
                pending_proactive_task_steering={},
                running_turns={},
            ),
            _active_tasks=set(),
            pending_work=AgentPendingWorkState(owned_tasks=set()),
            stores=AgentStoreRegistry(
                conversation_store=None,
                conversation_compactor=None,
                conversation_summary_generator=None,
                conversation_artifact_offloader=None,
            ),
        )
        lead_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lr.db"))),
            receiver_scope=f"lead:{TEAM}",
        )
        worker_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "wr.db"))),
            receiver_scope=f"agent:{TEAM}:{WORKER1_AGENT_ID}",
        )

        async def _worker_on_request(decoded: DecodedProtocol1TaskRequest, adm: ReplayAdmission) -> ReplayStatus:
            _, st = _admit_into_tm(worker_tm, decoded, worker_replay, adm)
            if decoded.task_id == "task_active_stop_1":
                # Immediately close inbox intake before PullRunner issues its next fetch,
                # so all 20 subsequent tasks queue up unread in agent~researcher-2!
                inbox_open["ready"] = False
            return st

        async def _worker_on_stop(decoded: DecodedTaskStop, verified: Any, adm: ReplayAdmission) -> ReplayStatus:
            # EV-4: Route through the real Protocol1ControlCoordinator.handle_task_stop path!
            outcome = await worker_control.handle_task_stop(
                decoded,
                verified,
                agent=worker_agent_stub,
                team_custody_repo=custody_repo,
                team_id=TEAM,
            )
            assert outcome in {"stopped", "already_stopped"}
            worker_stops.append(decoded)
            active_turn_cancelled.set()
            return worker_replay.record_standalone(adm)

        lead_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=LEAD_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lo.db")))
            ),
            replay_ledger=lead_replay,
            js=lead_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:lead-host-1",
            identity_provider=lambda: trust_env["lead_id"],
            on_task_request=lambda _d, adm: _record_standalone_async(lead_replay, adm),
            agent_role="lead",
            person_resolver=_resolve_person,
        )
        worker_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=WORKER1_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "wo.db")))
            ),
            replay_ledger=worker_replay,
            js=worker_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:worker-host-1",
            identity_provider=lambda: trust_env["worker1_id"],
            on_task_request=_worker_on_request,
            on_task_stop=_worker_on_stop,
            agent_role="worker",
            inbox_ready=lambda: inbox_open["ready"],
            custody_coordinator=worker_coord,
            person_resolver=_resolve_person,
        )
        worker_agent_stub.protocol1.work_bridge = worker_bridge
        await _run_in_stack(
            stack,
            lambda stop: lead_bridge.run(
                SimpleNamespace(live=lead_live, identity=trust_env["lead_id"], nc=lead_conn.nc), stop
            ),
        )
        await _run_in_stack(
            stack,
            lambda stop: worker_bridge.run(
                SimpleNamespace(live=worker_live, identity=trust_env["worker1_id"], nc=worker_conn.nc), stop
            ),
        )

        root_task_id = "task_root_stop_1"
        active_task_id = "task_active_stop_1"
        root_token = root_task_token(
            trust_env["gw_id"],
            team=TEAM,
            person_ref=ALICE_REF,
            root_task_id=root_task_id,
            request_id="req_stop_1",
            issued=now,
        )
        await lead_bridge.send_delegated_task_request(
            task=Task(
                task_id=active_task_id,
                parent_task_id=root_task_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Long-running task to interrupt.",
            ),
            target_kind="agent",
            target_id=WORKER1_AGENT_ID,
            root_task_id=root_task_id,
            authority=root_token,
            parent_task_id=root_task_id,
        )
        await _wait_until(lambda: active_task_id in worker_confirmed, message="active task confirmed")
        worker_tm.update_main_task_state(active_task_id, ProgressState.IN_PROGRESS, format_timestamp(utc_now()))

        # Pause worker inbox pulls (simulating a busy worker) and enqueue 20 tasks behind it!
        inbox_open["ready"] = False
        for idx in range(20):
            queued_tid = f"task_queued_backlog_{idx:02d}"
            await lead_bridge.send_delegated_task_request(
                task=Task(
                    task_id=queued_tid,
                    parent_task_id=root_task_id,
                    task_type=MessageMetaType.REQUEST,
                    problem_statement=f"Queued task {idx}",
                ),
                target_kind="agent",
                target_id=WORKER1_AGENT_ID,
                root_task_id=root_task_id,
                authority=root_token,
                parent_task_id=root_task_id,
            )

        # Send signed task.stop -> must arrive IMMEDIATELY on work.control.<holder> despite 20 queued inbox tasks!
        await lead_bridge.send_task_stop(
            task_id=active_task_id,
            stop_id="stop_live_7b_1",
            reason="Cancelled by lead while inbox is backed up.",
            cascade_to_subtasks=True,
            holder_agent_id=WORKER1_AGENT_ID,
        )
        await asyncio.wait_for(active_turn_cancelled.wait(), timeout=5.0)
        assert len(worker_stops) == 1
        assert worker_stops[0].task_id == active_task_id
        assert worker_stops[0].stop_id == "stop_live_7b_1"
        assert worker_stops[0].sender_agent_id == LEAD_AGENT_ID
        # Verify the 20 queued tasks were NEVER pulled before task.stop acted!
        assert worker_tm.get_task_info("task_queued_backlog_00") is None
        info_after_stop = worker_tm.get_task_info(active_task_id)
        assert info_after_stop is None or info_after_stop.state == ProgressState.CANCELLED
        assert worker_tm.is_execution_cancelled(active_task_id)

        await _wait_until(
            lambda: bool(getattr(custody_repo.get(TEAM, active_task_id), "stop_requested", False)),
            message="team_services recorded stop_requested on work.team copy",
        )
        assert lead_conn.errors.empty()
        assert worker_conn.errors.empty()
        assert services_conn.errors.empty()


# ---------------------------------------------------------------------------
# A6 Scenario 2: team_services withdraws unclaimed pool task & late claimant gets withdrawn
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_step7b_team_services_withdraws_unclaimed_pool_task_and_late_claimant_gets_withdrawn(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A6(2): team_services withdraws an unclaimed task from UA1_POOL_WORK_<team> under its real
    operator-mode JWT (while lead_host cannot delete directly from the pool stream), and a late
    claimant receives custody.moved(reason='withdrawn') and drops the task without starting it."""

    now = utc_now()
    trust_env = _issue_live_trust(tmp_path, now)
    shared_storage = StorageSettings(
        backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "withdraw.db"))
    )
    _seed_people(shared_storage, now)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        lead_conn = await connect(stack, isolated_broker, "lead")
        worker_conn = await connect(stack, isolated_broker, "worker")
        services_conn = await connect(stack, isolated_broker, "services")
        await _provision_step7b_topology(admin, agents=(LEAD_AGENT_ID, WORKER1_AGENT_ID))

        lead_trust = trust_env["make_store"]("lead")
        worker_trust = trust_env["make_store"]("worker1")
        ts_trust = trust_env["make_store"]("ts")
        access_repo = AccessRepository(shared_storage)
        stack.enter_context(
            use_process_verifier(
                AuthorityTokenVerifier(trust=lambda: ts_trust.store, people=access_repo)
            )
        )

        lead_live = LiveHost(lead_conn.nc, trust_env["lead_id"], lead_trust, clock=utc_now)
        worker_live = LiveHost(worker_conn.nc, trust_env["worker1_id"], worker_trust, clock=utc_now)
        ts_live = LiveHost(services_conn.nc, trust_env["ts_id"], ts_trust, clock=utc_now)

        inbox, _custody_svc, _custody_ops, custody_repo, _ts_records = _start_step7b_team_services(
            tmp_path=tmp_path,
            services_nc=services_conn.nc,
            ts_live=ts_live,
            ts_id=trust_env["ts_id"],
            ts_trust=ts_trust,
            storage=shared_storage,
        )
        await _run_in_stack(stack, inbox.run)

        def _resolve_person(person_ref: str) -> Optional[str]:
            p = access_repo.team_person_by_ref(TEAM, person_ref)
            return p.person_id if p is not None else None

        worker_tm = _make_task_manager(tmp_path, "worker_w_tm", WORKER1_AGENT_ID, POOL_TYPE)
        worker_dropped: list[tuple[str, str]] = []
        worker_confirmed: list[str] = []

        worker_coord = Protocol1CustodyCoordinator(
            agent_id=WORKER1_AGENT_ID,
            task_manager=worker_tm,
            on_timeout_handback=_noop_timeout_handback,
            ack_wait_seconds=15.0,
            on_confirmed=lambda tid: worker_confirmed.append(tid),
            on_dropped=lambda tid, reason: worker_dropped.append((tid, reason)),
        )
        lead_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lr.db"))),
            receiver_scope=f"lead:{TEAM}",
        )
        worker_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "wr.db"))),
            receiver_scope=f"agent:{TEAM}:{WORKER1_AGENT_ID}",
        )
        lead_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=LEAD_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lo.db")))
            ),
            replay_ledger=lead_replay,
            js=lead_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:lead-host-1",
            identity_provider=lambda: trust_env["lead_id"],
            on_task_request=lambda _d, adm: _record_standalone_async(lead_replay, adm),
            agent_role="lead",
            person_resolver=_resolve_person,
        )
        worker_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=WORKER1_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "wo.db")))
            ),
            replay_ledger=worker_replay,
            js=worker_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:worker-host-1",
            identity_provider=lambda: trust_env["worker1_id"],
            on_task_request=lambda _d, adm: _record_standalone_async(worker_replay, adm),
            agent_role="worker",
            pool_agent_type=POOL_TYPE,
            pool_ready=lambda: False,
            custody_coordinator=worker_coord,
            person_resolver=_resolve_person,
        )
        await _run_in_stack(
            stack,
            lambda stop: lead_bridge.run(
                SimpleNamespace(live=lead_live, identity=trust_env["lead_id"], nc=lead_conn.nc), stop
            ),
        )
        await _run_in_stack(
            stack,
            lambda stop: worker_bridge.run(
                SimpleNamespace(live=worker_live, identity=trust_env["worker1_id"], nc=worker_conn.nc), stop
            ),
        )

        root_task_id = "task_root_withdraw_1"
        pool_task_id = "task_pool_withdraw_1"
        root_token = root_task_token(
            trust_env["gw_id"],
            team=TEAM,
            person_ref=ALICE_REF,
            root_task_id=root_task_id,
            request_id="req_withdraw_1",
            issued=now,
        )
        await lead_bridge.send_delegated_task_request(
            task=Task(
                task_id=pool_task_id,
                parent_task_id=root_task_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Unclaimed pool task to withdraw.",
            ),
            target_kind="pool",
            target_id=POOL_TYPE,
            root_task_id=root_task_id,
            authority=root_token,
            parent_task_id=root_task_id,
        )
        await _wait_until(
            lambda: (custody_repo.get(TEAM, pool_task_id) or SimpleNamespace(state="")).state == "queued",
            message="team_services queued pool task",
        )
        admin_js = admin.nc.jetstream()
        pool_stream = pool_stream_name(contract_transport(), TEAM)
        info_before = await admin_js.stream_info(pool_stream)
        assert info_before.state.messages == 1

        # Under real generated lead_host JWT, requester cannot delete directly from UA1_POOL_WORK!
        await lead_conn.publish_refused(f"$JS.API.STREAM.MSG.DELETE.{pool_stream}")

        # Lead sends task.stop to work.team (unclaimed pool task) -> team_services withdraws it from UA1_POOL_WORK!
        await lead_bridge.send_task_stop(
            task_id=pool_task_id,
            stop_id="stop_withdraw_1",
            reason="User cancelled before pool worker claimed it.",
            cascade_to_subtasks=True,
            holder_agent_id=None,
        )
        await _wait_until(
            lambda: (custody_repo.get(TEAM, pool_task_id) or SimpleNamespace(state="")).state == "withdrawn",
            message="team_services transitioned task to withdrawn",
        )

        async def _pool_empty() -> bool:
            st = (await admin_js.stream_info(pool_stream)).state
            return st.messages == 0

        deadline = asyncio.get_running_loop().time() + 8.0
        while not await _pool_empty():
            if asyncio.get_running_loop().time() >= deadline:
                raise AssertionError("team_services did not delete unclaimed message from UA1_POOL_WORK")
            await asyncio.sleep(0.02)

        # Late claimant that already pulled the task before withdrawal sends task.claimed ->
        # team_services replies with custody.moved(reason="withdrawn") and worker drops it!
        worker_tm.add_task(
            Task(
                task_id=pool_task_id,
                parent_task_id=root_task_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Unclaimed pool task to withdraw.",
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
        await worker_coord.register_awaiting_task(
            pool_task_id,
            root_task_id=root_task_id,
            origin="delegation",
            reply_target="agent",
            reply_id=LEAD_AGENT_ID,
        )
        await worker_bridge.send_task_claimed(
            task_id=pool_task_id,
            parent_task_id=root_task_id,
            reply_target="agent",
            reply_id=LEAD_AGENT_ID,
        )
        await _wait_until(
            lambda: (pool_task_id, "withdrawn") in worker_dropped,
            message="late claimant received custody.moved(withdrawn) and dropped task",
        )
        assert worker_confirmed == []
        assert worker_tm.get_task_info(pool_task_id) is None
        assert worker_conn.errors.empty()
        assert services_conn.errors.empty()


# ---------------------------------------------------------------------------
# A6 Scenario 3: task.steer (hold, guidance with UA1_BLOBS + replied_message, release)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_step7b_task_steer_guidance_blob_replied_message_hold_and_release(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A6(3): Lead sends signed task.steer frames (hold, guidance with live UA1_BLOBS attachment
    and replied_message, and release) on work.control.<holder>; worker verifies, fetches and
    SHA-256-verifies the blob, deduplicates replays, and updates steering state cleanly."""

    now = utc_now()
    trust_env = _issue_live_trust(tmp_path, now)
    shared_storage = StorageSettings(
        backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "steer.db"))
    )
    _seed_people(shared_storage, now)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        lead_conn = await connect(stack, isolated_broker, "lead")
        worker_conn = await connect(stack, isolated_broker, "worker")
        services_conn = await connect(stack, isolated_broker, "services")
        await _provision_step7b_topology(
            admin, agents=(LEAD_AGENT_ID, WORKER1_AGENT_ID), with_blobs=True
        )

        lead_trust = trust_env["make_store"]("lead")
        worker_trust = trust_env["make_store"]("worker1")
        ts_trust = trust_env["make_store"]("ts")
        access_repo = AccessRepository(shared_storage)
        stack.enter_context(
            use_process_verifier(
                AuthorityTokenVerifier(trust=lambda: ts_trust.store, people=access_repo)
            )
        )

        lead_live = LiveHost(lead_conn.nc, trust_env["lead_id"], lead_trust, clock=utc_now)
        worker_live = LiveHost(worker_conn.nc, trust_env["worker1_id"], worker_trust, clock=utc_now)
        ts_live = LiveHost(services_conn.nc, trust_env["ts_id"], ts_trust, clock=utc_now)

        inbox, _custody_svc, _custody_ops, custody_repo, _ts_records = _start_step7b_team_services(
            tmp_path=tmp_path,
            services_nc=services_conn.nc,
            ts_live=ts_live,
            ts_id=trust_env["ts_id"],
            ts_trust=ts_trust,
            storage=shared_storage,
        )
        await _run_in_stack(stack, inbox.run)

        def _resolve_person(person_ref: str) -> Optional[str]:
            p = access_repo.team_person_by_ref(TEAM, person_ref)
            return p.person_id if p is not None else None

        worker_tm = _make_task_manager(tmp_path, "worker_steer_tm", WORKER1_AGENT_ID, POOL_TYPE)
        worker_confirmed: list[str] = []
        applied_steers: list[DecodedTaskSteer] = []

        worker_coord = Protocol1CustodyCoordinator(
            agent_id=WORKER1_AGENT_ID,
            task_manager=worker_tm,
            on_timeout_handback=_noop_timeout_handback,
            ack_wait_seconds=15.0,
            on_confirmed=lambda tid: worker_confirmed.append(tid),
        )
        from custom_agents.task_steering_runtime import (
            register_protocol1_steering_hooks,
        )

        register_protocol1_steering_hooks()
        worker_control = Protocol1ControlCoordinator(agent_id=WORKER1_AGENT_ID)
        worker_agent_stub = SimpleNamespace(
            id=WORKER1_AGENT_ID,
            name="Researcher",
            team_id=TEAM,
            is_team_lead=False,
            paused=False,
            main_lane_busy=True,
            should_exit=asyncio.Event(),
            pending_work=AgentPendingWorkState(
                task=None,
                owned_tasks=set(),
            ),
            _process_pending_work=lambda: asyncio.sleep(0),
            task_manager=worker_tm,
            logger=logging.getLogger("test.live.7b.worker.steer"),
            _protocol1_control_coordinator=worker_control,
            _team_custody_repository=custody_repo,
            task_steering_config=SimpleNamespace(enabled=True, allow_mid_turn_steering=True),
            _steer_outcomes=[],
        )
        async def _get_worker_js() -> Any:
            return worker_conn.nc.jetstream()

        async def _noop_register(_body: dict[str, Any]) -> dict[str, Any]:
            return {"outcome": "ok"}

        worker_blob_store = ClientBlobStore(
            get_js=_get_worker_js,
            team=TEAM,
            register=_noop_register,
            request_ids=lambda: "req_live_7b_blob",
        )

        lead_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lr.db"))),
            receiver_scope=f"lead:{TEAM}",
        )
        worker_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "wr.db"))),
            receiver_scope=f"agent:{TEAM}:{WORKER1_AGENT_ID}",
        )

        async def _worker_on_request(decoded: DecodedProtocol1TaskRequest, adm: ReplayAdmission) -> ReplayStatus:
            _, st = _admit_into_tm(worker_tm, decoded, worker_replay, adm)
            return st

        async def _worker_on_steer(decoded: DecodedTaskSteer, verified: Any, adm: ReplayAdmission) -> ReplayStatus:
            # EV-4: Route through the real Protocol1ControlCoordinator.handle_task_steer path
            # (which verifies sender + holder, fetches blobs via ClientBlobStore, and applies steering)!
            outcome = await worker_control.handle_task_steer(
                decoded,
                verified,
                agent=worker_agent_stub,
                team_custody_repo=custody_repo,
                team_id=TEAM,
                blob_store=worker_blob_store,
            )
            worker_agent_stub._steer_outcomes.append(outcome)
            applied_steers.append(decoded)
            return worker_replay.record_standalone(adm)

        lead_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=LEAD_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lo.db")))
            ),
            replay_ledger=lead_replay,
            js=lead_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:lead-host-1",
            identity_provider=lambda: trust_env["lead_id"],
            on_task_request=lambda _d, adm: _record_standalone_async(lead_replay, adm),
            agent_role="lead",
            person_resolver=_resolve_person,
        )
        worker_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=WORKER1_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "wo.db")))
            ),
            replay_ledger=worker_replay,
            js=worker_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:worker-host-1",
            identity_provider=lambda: trust_env["worker1_id"],
            on_task_request=_worker_on_request,
            on_task_steer=_worker_on_steer,
            agent_role="worker",
            custody_coordinator=worker_coord,
            person_resolver=_resolve_person,
        )
        await _run_in_stack(
            stack,
            lambda stop: lead_bridge.run(
                SimpleNamespace(live=lead_live, identity=trust_env["lead_id"], nc=lead_conn.nc), stop
            ),
        )
        await _run_in_stack(
            stack,
            lambda stop: worker_bridge.run(
                SimpleNamespace(live=worker_live, identity=trust_env["worker1_id"], nc=worker_conn.nc), stop
            ),
        )

        root_task_id = "task_root_steer_1"
        sub_task_id = "task_sub_steer_1"
        root_token = root_task_token(
            trust_env["gw_id"],
            team=TEAM,
            person_ref=ALICE_REF,
            root_task_id=root_task_id,
            request_id="req_steer_1",
            issued=now,
        )
        await lead_bridge.send_delegated_task_request(
            task=Task(
                task_id=sub_task_id,
                parent_task_id=root_task_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Analyze quarterly earnings.",
            ),
            target_kind="agent",
            target_id=WORKER1_AGENT_ID,
            root_task_id=root_task_id,
            authority=root_token,
            parent_task_id=root_task_id,
        )
        await _wait_until(lambda: sub_task_id in worker_confirmed, message="steer subtask confirmed")

        # Upload real attachment bytes into live OBJ_UA1_BLOBS under lead_host JWT!
        payload_bytes = b"Q4 revenue notes: focus on recurring cloud subscriptions."
        blob_put = await put_blob(
            lead_conn.nc.jetstream(),
            TEAM,
            payload_bytes,
            BlobOwner(request_id="req_steer_1", person_ref=ALICE_REF),
        )
        replied = RepliedMessage(
            message_id="msg_orig_1",
            author="requester",
            text="Please double-check Q4.",
        )

        # 1. Hold frame -> worker records hold event in task history (Lead Ruling #14 Option A)!
        await lead_bridge.send_task_steer(
            holder_agent_id=WORKER1_AGENT_ID,
            task_id=sub_task_id,
            steer_id="steer_hold_1",
            action_type="hold",
        )
        await _wait_until(lambda: len(applied_steers) >= 1, message="hold steer delivered")
        assert applied_steers[0].action_type == "hold"
        assert worker_agent_stub._steer_outcomes[0] == "hold_recorded"
        info_after_hold = worker_tm.get_task_info(sub_task_id)
        assert info_after_hold is not None
        assert any(
            (e.details or {}).get("event") == STEERING_HOLD_APPLIED_EVENT
            and (e.details or {}).get("steer_id") == "steer_hold_1"
            for e in (info_after_hold.task.execution_history or [])
        )

        # 2. Guidance frame with verified UA1_BLOBS attachment + replied_message!
        await lead_bridge.send_task_steer(
            holder_agent_id=WORKER1_AGENT_ID,
            task_id=sub_task_id,
            steer_id="steer_guidance_1",
            action_type="guidance",
            guidance_source="person_as_is",
            guidance_text="Focus specifically on Q4 cloud margins.",
            attachments=[
                {
                    "attachment_id": "att_q4_1",
                    "kind": "document",
                    "caption": "Q4 notes",
                    "blob": {
                        "sha256": blob_put.sha256,
                        "size": len(payload_bytes),
                        "media_type": "text/plain",
                    },
                }
            ],
            replied_message=replied,
            person_steering_id="psteer_1",
        )
        await _wait_until(lambda: len(applied_steers) >= 2, message="guidance steer delivered")
        assert applied_steers[1].action_type == "guidance"
        assert applied_steers[1].guidance_text == "Focus specifically on Q4 cloud margins."
        assert applied_steers[1].replied_message is not None
        assert applied_steers[1].replied_message.author == "requester"
        assert applied_steers[1].replied_message.text == "Please double-check Q4."
        info_after_guidance = worker_tm.get_task_info(sub_task_id)
        assert info_after_guidance is not None
        assert any(
            "Q4 cloud margins" in (e.summary or "") or "Q4 cloud margins" in str(e.details or "")
            for e in (info_after_guidance.task.execution_history or [])
        )
        # EV-4: Prove ClientBlobStore fetched and verified the blob through apply_protocol1_task_steer!
        assert any(
            (e.details or {}).get("event") == "task_files_accepted"
            for e in (info_after_guidance.task.execution_history or [])
        )
        history_len_before_dup = len(info_after_guidance.task.execution_history or [])

        # EV-4: Sending a duplicate task.steer with the same steer_id (deduped at outbox/NATS
        # or worker duplicate_guidance) followed by release must NOT create a duplicate history entry!
        await lead_bridge.send_task_steer(
            holder_agent_id=WORKER1_AGENT_ID,
            task_id=sub_task_id,
            steer_id="steer_guidance_1",
            action_type="guidance",
            guidance_source="person_as_is",
            guidance_text="Focus specifically on Q4 cloud margins.",
            person_steering_id="psteer_1",
        )

        # 3. Release frame -> records release event in task history!
        await lead_bridge.send_task_steer(
            holder_agent_id=WORKER1_AGENT_ID,
            task_id=sub_task_id,
            steer_id="steer_release_1",
            action_type="release",
        )
        await _wait_until(
            lambda: any(s.action_type == "release" for s in applied_steers),
            message="release steer delivered",
        )
        assert applied_steers[-1].action_type == "release"
        assert worker_agent_stub._steer_outcomes[-1] == "release_recorded"
        info_after_release = worker_tm.get_task_info(sub_task_id)
        assert info_after_release is not None
        guidance_entries = [
            e
            for e in (info_after_release.task.execution_history or [])
            if "Q4 cloud margins" in (e.summary or "") or "Q4 cloud margins" in str(e.details or "")
        ]
        assert len(guidance_entries) == 1
        assert len(info_after_release.task.execution_history or []) == history_len_before_dup + 1
        assert any(
            (e.details or {}).get("event") == STEERING_RELEASE_APPLIED_EVENT
            and (e.details or {}).get("steer_id") == "steer_release_1"
            for e in (info_after_release.task.execution_history or [])
        )

        assert lead_conn.errors.empty()
        assert worker_conn.errors.empty()
        assert services_conn.errors.empty()


# ---------------------------------------------------------------------------
# A6 Scenario 4: Lease-loss/drain task.handback + lead redispatch with body.reassignment
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_step7b_lease_loss_handback_and_lead_redispatch_with_reassignment(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A6(4): Worker 1 claims a pool task (custody_token=1), hands it back via signed protocol 1
    task.handback (copy-first to work.team + primary to work.control.lead); team_services enforces
    prior-holder custody_token and clears holder, lead redispatches with body.reassignment onto
    UA1_POOL_WORK_<team>, and Worker 2 on its own worker_host JWT claims it with custody_token=2."""

    now = utc_now()
    trust_env = _issue_live_trust(tmp_path, now)
    shared_storage = StorageSettings(
        backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "handback_redispatch.db"))
    )
    _seed_people(shared_storage, now)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        lead_conn = await connect(stack, isolated_broker, "lead")
        worker1_conn = await connect(stack, isolated_broker, "worker")
        worker2_conn = await _connect_worker2(stack, isolated_broker)
        services_conn = await connect(stack, isolated_broker, "services")
        await _provision_step7b_topology(admin)

        lead_trust = trust_env["make_store"]("lead")
        w1_trust = trust_env["make_store"]("w1")
        w2_trust = trust_env["make_store"]("w2")
        ts_trust = trust_env["make_store"]("ts")
        access_repo = AccessRepository(shared_storage)
        stack.enter_context(
            use_process_verifier(
                AuthorityTokenVerifier(trust=lambda: ts_trust.store, people=access_repo)
            )
        )

        lead_live = LiveHost(lead_conn.nc, trust_env["lead_id"], lead_trust, clock=utc_now)
        w1_live = LiveHost(worker1_conn.nc, trust_env["worker1_id"], w1_trust, clock=utc_now)
        w2_live = LiveHost(worker2_conn.nc, trust_env["worker2_id"], w2_trust, clock=utc_now)
        ts_live = LiveHost(services_conn.nc, trust_env["ts_id"], ts_trust, clock=utc_now)

        inbox, _custody_svc, _custody_ops, custody_repo, ts_records = _start_step7b_team_services(
            tmp_path=tmp_path,
            services_nc=services_conn.nc,
            ts_live=ts_live,
            ts_id=trust_env["ts_id"],
            ts_trust=ts_trust,
            storage=shared_storage,
        )
        await _run_in_stack(stack, inbox.run)

        def _resolve_person(person_ref: str) -> Optional[str]:
            p = access_repo.team_person_by_ref(TEAM, person_ref)
            return p.person_id if p is not None else None

        # Real TeamLead wiring with build_agent_protocol1_work_bridge (runs real handle_protocol1_task_handback!)
        lead_tm = _make_task_manager(tmp_path, "lead_tm", LEAD_AGENT_ID, "manager", storage=shared_storage)
        delegated_repo = DelegatedTaskRepository(shared_storage)
        root_task_id = "task_root_hb_7b"
        pool_task_id = "task_pool_hb_7b"
        root_token = root_task_token(
            trust_env["gw_id"],
            team=TEAM,
            person_ref=ALICE_REF,
            root_task_id=root_task_id,
            request_id="req_hb_7b",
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
                problem_statement="Task handed back by worker 1 and redispatched to worker 2.",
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
            logger=logging.getLogger("test.live.7b.lead"),
            team_comms=SimpleNamespace(nats_ack_wait_seconds=15.0),
            schedule_workers=ScheduleWorkersConfig(),
            turn_execution=AgentTurnExecutionState(runtime_loop=None),
            _team_custody_repository=custody_repo,
        )
        from custom_agents.worker_handback_runtime import (
            register_confirmation_timeout_handback_hook,
        )

        register_confirmation_timeout_handback_hook()
        lead_bridge = build_agent_protocol1_work_bridge(
            lead_agent,
            lead_host_stub,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
        )
        lead_agent.protocol1.work_bridge = lead_bridge
        await _run_in_stack(stack, lambda stop: lead_bridge.run(lead_host_stub.host, stop))

        # Worker 1 & Worker 2 bridges
        w1_tm = _make_task_manager(tmp_path, "w1_hb_tm", WORKER1_AGENT_ID, POOL_TYPE)
        w2_tm = _make_task_manager(tmp_path, "w2_hb_tm", WORKER2_AGENT_ID, POOL_TYPE)
        w1_confirmed: list[str] = []
        w2_confirmed: list[str] = []
        w1_pool_open = {"ready": True}
        w2_pool_open = {"ready": False}

        w1_coord = Protocol1CustodyCoordinator(
            agent_id=WORKER1_AGENT_ID,
            task_manager=w1_tm,
            on_timeout_handback=_noop_timeout_handback,
            ack_wait_seconds=15.0,
            on_confirmed=lambda tid: w1_confirmed.append(tid),
        )
        w2_coord = Protocol1CustodyCoordinator(
            agent_id=WORKER2_AGENT_ID,
            task_manager=w2_tm,
            on_timeout_handback=_noop_timeout_handback,
            ack_wait_seconds=15.0,
            on_confirmed=lambda tid: w2_confirmed.append(tid),
        )
        w1_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w1r.db"))),
            receiver_scope=f"agent:{TEAM}:{WORKER1_AGENT_ID}",
        )
        w2_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w2r.db"))),
            receiver_scope=f"agent:{TEAM}:{WORKER2_AGENT_ID}",
        )
        w1_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=WORKER1_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w1o.db")))
            ),
            replay_ledger=w1_replay,
            js=worker1_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:worker-host-1",
            identity_provider=lambda: trust_env["worker1_id"],
            on_task_request=lambda d, adm: _admit_async(w1_tm, d, w1_replay, adm),
            agent_role="worker",
            pool_agent_type=POOL_TYPE,
            pool_ready=lambda: w1_pool_open["ready"],
            custody_coordinator=w1_coord,
            person_resolver=_resolve_person,
        )
        w2_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=WORKER2_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w2o.db")))
            ),
            replay_ledger=w2_replay,
            js=worker2_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:worker-host-2",
            identity_provider=lambda: trust_env["worker2_id"],
            on_task_request=lambda d, adm: _admit_async(w2_tm, d, w2_replay, adm),
            agent_role="worker",
            pool_agent_type=POOL_TYPE,
            pool_ready=lambda: w2_pool_open["ready"],
            custody_coordinator=w2_coord,
            person_resolver=_resolve_person,
        )
        await _run_in_stack(
            stack,
            lambda stop: w1_bridge.run(
                SimpleNamespace(live=w1_live, identity=trust_env["worker1_id"], nc=worker1_conn.nc), stop
            ),
        )
        await _run_in_stack(
            stack,
            lambda stop: w2_bridge.run(
                SimpleNamespace(live=w2_live, identity=trust_env["worker2_id"], nc=worker2_conn.nc), stop
            ),
        )

        # 1. Lead dispatches pool task -> Worker 1 pulls and gets custody.confirmed(token=1).
        first_pub = await lead_bridge.send_delegated_task_request(
            task=Task(
                task_id=pool_task_id,
                parent_task_id=root_task_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Task handed back by worker 1 and redispatched to worker 2.",
            ),
            target_kind="pool",
            target_id=POOL_TYPE,
            root_task_id=root_task_id,
            authority=root_token,
            parent_task_id=root_task_id,
        )
        first_msg_id = first_pub.entry.message_id
        await _wait_until(lambda: pool_task_id in w1_confirmed, message="worker 1 custody.confirmed(1)")
        assert w1_tm.get_task_info(pool_task_id).custody_token == 1

        # 2. Worker 1 drains: stops pool intake and sends signed task.handback(interrupted, token=1)!
        w1_pool_open["ready"] = False
        await w1_bridge.stop_pool_receiver()
        await w1_bridge.send_task_handback(
            task_id=pool_task_id,
            disposition="interrupted",
            reason=f"{WIND_DOWN_OTHER_CONTRACT}: worker-host-1 draining for another contract",
            reply_target="agent",
            reply_id=LEAD_AGENT_ID,
            custody_token=1,
            handback_id="hb_live_7b_drain_1",
            interrupted_at=utc_now(),
        )
        w1_tm.remove_task(pool_task_id)

        # 3. Lead processes task.handback and redispatches with body.reassignment onto UA1_POOL_WORK!
        await _wait_until(
            lambda: (
                (row := custody_repo.get(TEAM, pool_task_id)) is not None
                and row.dispatch_message_id != first_msg_id
                and row.state == "queued"
                and row.holder_agent_id is None
            ),
            message="lead redispatched pool task after handback",
        )
        # Verify the live frame on UA1_POOL_WORK carries body.reassignment naming worker 1 & token 1!
        import json

        admin_js = admin.nc.jetstream()
        pool_stream = pool_stream_name(contract_transport(), TEAM)
        latest_msg = await admin_js.get_last_msg(
            pool_stream, f"ua.v1.{TEAM}.lead-host-1.work.pool.{POOL_TYPE}"
        )
        redispatched_frame = json.loads(latest_msg.data.decode("utf-8"))
        assert redispatched_frame["message_id"] != first_msg_id
        assert "authority" not in redispatched_frame
        reassignment = redispatched_frame["body"].get("reassignment")
        assert isinstance(reassignment, dict)
        assert reassignment["prior_holder"] == WORKER1_AGENT_ID
        assert reassignment["prior_disposition"] == "interrupted"
        assert reassignment["handback_id"] == "hb_live_7b_drain_1"

        # 4. Replacement Worker 2 opens pool intake -> claims redispatched task -> custody.confirmed(token=2)!
        w2_pool_open["ready"] = True
        await _wait_until(lambda: pool_task_id in w2_confirmed, message="worker 2 custody.confirmed(2)")
        w2_info = w2_tm.get_task_info(pool_task_id)
        assert w2_info is not None
        assert w2_info.custody_token == 2
        assert w2_info.owner_person_id == ALICE_ID
        final_row = custody_repo.get(TEAM, pool_task_id)
        assert final_row is not None
        assert final_row.state == "claimed"
        assert final_row.holder_agent_id == WORKER2_AGENT_ID
        assert final_row.custody_token == 2
        tv_final = await ts_records.read_report("team_view", team_view_task_key(TEAM, pool_task_id), now=utc_now())
        assert tv_final is not None
        assert getattr(tv_final.record.body, "holder", MISSING) == WORKER2_AGENT_ID
        assert lead_conn.errors.empty()
        assert worker1_conn.errors.empty()
        assert worker2_conn.errors.empty()
        assert services_conn.errors.empty()


# ---------------------------------------------------------------------------
# A6 Scenario 5: Gone-holder custody takeover via custody.decide on svc.team
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_step7b_gone_holder_custody_takeover_via_custody_decide(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A6(5): Worker 2 requests gone-holder takeover via signed custody.decide on svc.team under
    real generated worker_host JWT: refused with custody_window_open while Worker 1's window is
    open, then approved after window + clock tolerance elapses, emitting custody.moved
    (reason='adopted_elsewhere') to Worker 1, custody.confirmed(reason='reassigned', token=2) to
    Worker 2, and updating UA1_TEAM_VIEW_<team>."""

    clock = _MutableClock(utc_now())
    trust_env = _issue_live_trust(tmp_path, clock.now)
    shared_storage = StorageSettings(
        backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "takeover.db"))
    )
    _seed_people(shared_storage, clock.now)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        lead_conn = await connect(stack, isolated_broker, "lead")
        worker1_conn = await connect(stack, isolated_broker, "worker")
        worker2_conn = await _connect_worker2(stack, isolated_broker)
        services_conn = await connect(stack, isolated_broker, "services")
        await _provision_step7b_topology(admin, with_state_buckets=True)

        lead_trust = trust_env["make_store"]("lead")
        w1_trust = trust_env["make_store"]("w1")
        w2_trust = trust_env["make_store"]("w2")
        ts_trust = trust_env["make_store"]("ts")
        access_repo = AccessRepository(shared_storage)
        stack.enter_context(
            use_process_verifier(
                AuthorityTokenVerifier(trust=lambda: ts_trust.store, people=access_repo)
            )
        )

        # Seed UA1_HOSTS for worker-host-1 and worker-host-2 under their real host JWTs!
        await _write_live_host_record(
            nc=worker1_conn.nc,
            identity=trust_env["worker1_id"],
            trust=w1_trust,
            issued_at=clock.now,
            started_at=clock.now,
        )
        await _write_live_host_record(
            nc=worker2_conn.nc,
            identity=trust_env["worker2_id"],
            trust=w2_trust,
            issued_at=clock.now,
            started_at=clock.now,
        )

        lead_live = LiveHost(lead_conn.nc, trust_env["lead_id"], lead_trust, clock=clock)
        w1_live = LiveHost(worker1_conn.nc, trust_env["worker1_id"], w1_trust, clock=clock)
        w2_live = LiveHost(worker2_conn.nc, trust_env["worker2_id"], w2_trust, clock=clock)
        ts_live = LiveHost(services_conn.nc, trust_env["ts_id"], ts_trust, clock=clock)

        inbox, _custody_svc, custody_ops, custody_repo, ts_records = _start_step7b_team_services(
            tmp_path=tmp_path,
            services_nc=services_conn.nc,
            ts_live=ts_live,
            ts_id=trust_env["ts_id"],
            ts_trust=ts_trust,
            storage=shared_storage,
            clock=clock,
        )
        await custody_ops.prepare()
        from team_services.sessions import PLACEMENT, placement_key

        # Publish signed placement record for Worker 2 into live UA1_PLACEMENT matching its session's started_at!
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
            issued_at=clock.now,
        )
        await ts_records.put(PLACEMENT, w2_p_key, w2_p_doc)

        receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1")
        svc_sub = await ts_live.serve(
            "svc.team",
            receiver,
            custody_ops.handle,
            side_by_side_kinds=frozenset({"custody.decide"}),
        )
        stack.push_async_callback(svc_sub.unsubscribe)
        await _run_in_stack(stack, inbox.run)

        def _resolve_person(person_ref: str) -> Optional[str]:
            p = access_repo.team_person_by_ref(TEAM, person_ref)
            return p.person_id if p is not None else None

        w1_tm = _make_task_manager(tmp_path, "w1_tk_tm", WORKER1_AGENT_ID, POOL_TYPE)
        w2_tm = _make_task_manager(tmp_path, "w2_tk_tm", WORKER2_AGENT_ID, POOL_TYPE)
        w1_confirmed: list[str] = []
        w1_dropped: list[tuple[str, str]] = []
        w2_confirmed: list[str] = []

        w1_coord = Protocol1CustodyCoordinator(
            agent_id=WORKER1_AGENT_ID,
            task_manager=w1_tm,
            on_timeout_handback=_noop_timeout_handback,
            ack_wait_seconds=15.0,
            on_confirmed=lambda tid: w1_confirmed.append(tid),
            on_dropped=lambda tid, reason: w1_dropped.append((tid, reason)),
        )
        w2_coord = Protocol1CustodyCoordinator(
            agent_id=WORKER2_AGENT_ID,
            task_manager=w2_tm,
            on_timeout_handback=_noop_timeout_handback,
            ack_wait_seconds=15.0,
            on_confirmed=lambda tid: w2_confirmed.append(tid),
        )
        lead_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lr.db"))),
            receiver_scope=f"lead:{TEAM}",
        )
        w1_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w1r.db"))),
            receiver_scope=f"agent:{TEAM}:{WORKER1_AGENT_ID}",
        )
        w2_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w2r.db"))),
            receiver_scope=f"agent:{TEAM}:{WORKER2_AGENT_ID}",
        )

        lead_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=LEAD_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lo.db")))
            ),
            replay_ledger=lead_replay,
            js=lead_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:lead-host-1",
            identity_provider=lambda: trust_env["lead_id"],
            on_task_request=lambda _d, adm: _record_standalone_async(lead_replay, adm),
            agent_role="lead",
            person_resolver=_resolve_person,
        )
        w1_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=WORKER1_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w1o.db")))
            ),
            replay_ledger=w1_replay,
            js=worker1_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:worker-host-1",
            identity_provider=lambda: trust_env["worker1_id"],
            on_task_request=lambda d, adm: _admit_async(w1_tm, d, w1_replay, adm),
            agent_role="worker",
            custody_coordinator=w1_coord,
            person_resolver=_resolve_person,
        )

        async def _w2_send_custody_decide(body: dict[str, Any], timeout: float) -> dict[str, Any]:
            verified_reply = await w2_live.request(
                "custody.decide",
                body,
                {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
                team=TEAM,
                agent=WORKER2_AGENT_ID,
                timeout=timeout,
            )
            return dict(verified_reply.raw["body"])

        w2_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=WORKER2_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w2o.db")))
            ),
            replay_ledger=w2_replay,
            js=worker2_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:worker-host-2",
            identity_provider=lambda: trust_env["worker2_id"],
            on_task_request=lambda d, adm: _admit_async(w2_tm, d, w2_replay, adm),
            agent_role="worker",
            custody_coordinator=w2_coord,
            custody_decide_sender=_w2_send_custody_decide,
            person_resolver=_resolve_person,
        )
        await _run_in_stack(
            stack,
            lambda stop: lead_bridge.run(
                SimpleNamespace(live=lead_live, identity=trust_env["lead_id"], nc=lead_conn.nc), stop
            ),
        )
        await _run_in_stack(
            stack,
            lambda stop: w1_bridge.run(
                SimpleNamespace(live=w1_live, identity=trust_env["worker1_id"], nc=worker1_conn.nc), stop
            ),
        )
        await _run_in_stack(
            stack,
            lambda stop: w2_bridge.run(
                SimpleNamespace(live=w2_live, identity=trust_env["worker2_id"], nc=worker2_conn.nc), stop
            ),
        )

        # 1. Lead delegates task to Worker 1 -> Worker 1 claims & gets custody.confirmed(token=1).
        root_task_id = "task_root_tk_7b"
        sub_task_id = "task_sub_tk_7b"
        root_token = root_task_token(
            trust_env["gw_id"],
            team=TEAM,
            person_ref=ALICE_REF,
            root_task_id=root_task_id,
            request_id="req_tk_7b",
            issued=clock.now,
        )
        await lead_bridge.send_delegated_task_request(
            task=Task(
                task_id=sub_task_id,
                parent_task_id=root_task_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Task taken over after worker 1 goes silent.",
            ),
            target_kind="agent",
            target_id=WORKER1_AGENT_ID,
            root_task_id=root_task_id,
            authority=root_token,
            parent_task_id=root_task_id,
        )
        await _wait_until(lambda: sub_task_id in w1_confirmed, message="worker 1 confirmed token 1")
        tv_before = await ts_records.read_report("team_view", team_view_task_key(TEAM, sub_task_id), now=clock.now)
        assert tv_before is not None
        assert getattr(tv_before.record.body, "holder", MISSING) == WORKER1_AGENT_ID

        # 2. While Worker 1's custody window is still open -> custody.decide answers custody_window_open!
        early_reply = await w2_bridge.request_custody_decide(task_id=sub_task_id, seen_custody_token=1)
        assert early_reply["outcome"] == "custody_window_open"

        # 3. Advance clock past custody window + clock skew, refresh Worker 2's host record ONLY!
        clock.advance(CONNECTED_CUSTODY_WINDOW_SECONDS + CLOCK_SKEW_SECONDS + 15)
        await _write_live_host_record(
            nc=worker2_conn.nc,
            identity=trust_env["worker2_id"],
            trust=w2_trust,
            issued_at=clock.now,
            started_at=clock.now - timedelta(minutes=10),
        )

        # Register the task as awaiting takeover on Worker 2 so custody.confirmed(reassigned) confirms it!
        w2_tm.add_task(
            Task(
                task_id=sub_task_id,
                parent_task_id=root_task_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Task taken over after worker 1 goes silent.",
            ),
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
            awaiting_custody_since=format_timestamp(clock.now),
        )
        await w2_coord.register_awaiting_task(
            sub_task_id,
            root_task_id=root_task_id,
            origin="delegation",
            reply_target="agent",
            reply_id=LEAD_AGENT_ID,
        )

        # 4. Worker 2 sends signed custody.decide over live svc.team -> approved with custody_token=2!
        approved = await w2_bridge.request_custody_decide(task_id=sub_task_id, seen_custody_token=1)
        assert approved["outcome"] == "ok"
        assert approved["custody_token"] == 2

        # 5. Live JetStream delivers custody.moved(adopted_elsewhere) to Worker 1,
        #    custody.confirmed(reassigned, token=2) to Worker 2, and updates UA1_TEAM_VIEW_<team>!
        await _wait_until(
            lambda: sub_task_id in w2_confirmed,
            message="worker 2 received custody.confirmed(reassigned, token=2)",
        )
        await _wait_until(
            lambda: (sub_task_id, "adopted_elsewhere") in w1_dropped,
            message="worker 1 received custody.moved(adopted_elsewhere)",
        )
        w2_info = w2_tm.get_task_info(sub_task_id)
        assert w2_info is not None
        assert w2_info.awaiting_custody is False
        assert w2_info.custody_token == 2
        assert w2_info.owner_person_id == ALICE_ID
        assert w1_tm.get_task_info(sub_task_id) is None

        row_after = custody_repo.get(TEAM, sub_task_id)
        assert row_after is not None
        assert row_after.state == "claimed"
        assert row_after.holder_agent_id == WORKER2_AGENT_ID
        assert row_after.custody_token == 2

        tv_after = await ts_records.read_report("team_view", team_view_task_key(TEAM, sub_task_id), now=clock.now)
        assert tv_after is not None
        assert getattr(tv_after.record.body, "holder", MISSING) == WORKER2_AGENT_ID

        assert lead_conn.errors.empty()
        assert worker1_conn.errors.empty()
        assert worker2_conn.errors.empty()
        assert services_conn.errors.empty()

"""Live end-to-end operator-mode NATS 2.15.3 tests for phase 3 step 8 (A7).

Runs real ``team_services`` handlers (``TaskOperations``, ``ObjectiveOperations``,
``PersonStandingOperations``, ``BlobOperations``, ``TeamWorkInbox``, ``TeamCustodyService``,
``StreamWithdrawalService``, ``PersonSteeringService``, ``TeamTaskStopper``) on ``svc.team``,
real ``ClientBlobStore`` on ``OBJ_UA1_BLOBS``, and real ``AgentProtocol1WorkBridge`` +
``Protocol1CustodyCoordinator`` + ``Protocol1ControlCoordinator`` on ``lead`` and ``worker``
against an isolated operator-mode ``nats-server`` (v2.15.3) with 96 partition mappings and real
generated role JWTs from ``contracts/messages/v1/generated/permissions/*.json``:

1. ``tasks.inventory`` & ``tasks.cancel``: lists active root tasks + schedule rows (with Decision 78
   action types), withdraws an unclaimed pool task from ``UA1_POOL_WORK_<team>`` under the real
   ``team_services`` JWT, and delivers signed ``task.stop`` to a live worker holder interrupting
   its running work.
2. ``tasks.progress`` & ``tasks.probe``: authorized per-person over ``svc.team``, rejecting
   cross-person access (Bob cannot read Alice's progress or probe Alice's task), and tracking
   active -> finished transitions.
3. ``tasks.steer``: gateway -> ``team_services`` -> ``lead`` control queue -> ``worker`` holder
   end-to-end with verified ``UA1_BLOBS`` attachment, clarifying-question answer routing (C02),
   cross-person/feature_off rejection, and ``request_finished`` stale handling.
4. ``objectives.list`` + ``pause`` / ``resume`` / ``stop`` / ``abandon`` / ``delete``: hydrates
   ``UA1_BLOBS`` ``details_file``, enforces ``seen_version`` digests and ownership, and stops an
   active objective worker task via signed ``task.stop``.
5. ``people.set_standing``: refuses non-admin callers, idempotently settles a departed person by
   stopping their running worker task via signed ``task.stop``, transferring team schedules to an
   administrator, and moving held data without copying.

Every scenario subscribes an admin wildcard spy on ``*.operational`` and ``*.operational.>`` to
prove zero legacy ``.operational`` traffic ever traverses the broker.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import AsyncExitStack
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional
from unittest.mock import AsyncMock

import pytest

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
from custom_agents.control_runtime import register_protocol1_stop_executor_hook
from custom_agents.conversation_store import ConversationStore
from custom_agents.heartbeat_store import HeartbeatStore
from custom_agents.protocol1_control_work import (
    DecodedTaskSteer,
    DecodedTaskStop,
    Protocol1ControlCoordinator,
)
from custom_agents.protocol1_custody_runtime import Protocol1CustodyCoordinator
from custom_agents.protocol1_work import (
    DecodedProtocol1TaskRequest,
    create_agent_protocol1_work_bridge,
)
from custom_agents.requester_waits import (
    INTERRUPT_REQUEST_EVENT,
    INTERRUPT_WAITS_ON_REQUESTER_KEY,
)
from custom_agents.schedule_store import ScheduleStore
from custom_agents.task_steering_runtime import register_protocol1_steering_hooks
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import (
    Task,
    TaskHistoryEntry,
    TaskSteeringInterruptRecord,
)
from custom_messages.enums import (
    MessageMetaType,
    ObjectiveStatus,
    ProgressState,
    RequesterType,
    ScheduleManagementClass,
    SystemScheduleKind,
)
from custom_messages.records.objectives import ObjectiveSuccessCriterion
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.queues import pool_stream_name
from custom_transport.protocol1.authority_tokens import (
    command_binding_id,
    command_token,
    root_task_token,
)
from custom_transport.protocol1.blobs import BlobOwner
from custom_transport.protocol1.contract_files import transport as contract_transport
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.ids import new_message_id
from custom_transport.protocol1.knowledge_blobs import ClientBlobStore
from custom_transport.protocol1.live import LiveHost, Receiver, Unsupported, utc_now
from custom_transport.protocol1.state_records import StateRecords
from custom_transport.protocol1.trust_state import PersistentTrustStore
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from storage.access_repository import AccessRepository
from storage.blob_index_repository import BlobIndexRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.durable_owner_scope_repository import create_durable_owner_scope_repository
from storage.objective_repository import create_objective_repository
from storage.objective_work_repository import create_objective_work_repository
from storage.person_departure_repository import PersonDepartureRepository
from storage.plan_repository import create_plan_repository
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import (
    Protocol1ReplayLedger,
    ReplayAdmission,
    ReplayStatus,
)
from storage.runtime_state_repository import create_runtime_state_repository
from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository
from team_services.blobs import BlobOperations, BlobService
from team_services.custody import TeamCustodyService
from team_services.custody_operations import CustodyOperations
from team_services.dead_letters import (
    DeadLetterService,
    TeamPersonDataOperations,
    TeamPersonDepartureService,
)
from team_services.objectives import ObjectiveOperations
from team_services.person_standing import PersonStandingOperations
from team_services.person_steering import PersonSteeringService
from team_services.service import OperationFamily
from team_services.stream_withdrawal import StreamWithdrawalService
from team_services.task_activity import TaskActivityReader
from team_services.tasks import TaskOperations, TeamTaskStopper
from team_services.team_view import TeamViewTaskWriter
from team_services.work_inbox import TeamWorkInbox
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
    _make_task_manager,
    _noop_timeout_handback,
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
from tests.test_live_step7b_stops_handbacks import (
    _provision_step7b_topology,
)
from tests.test_step8_objectives_operations import _seed_objective
from tests.test_step8_people_set_standing import _seed_schedule
from ua_kernel.instance_layout import InstanceLayout

pytestmark = [pytest.mark.integration, pytest.mark.live, pytest.mark.nats]

BOB_ID = "person-bob-live-8"
BOB_REF = "p-boblive800000000000001"
LEAD_TYPE = "TeamLead"
ALICE_DELIVERY_REF = "dr_step8livealice0000001"
BOB_DELIVERY_REF = "dr_step8livebob000000001"


async def _admit_async(
    tm: Any,
    decoded: DecodedProtocol1TaskRequest,
    replay_ledger: Protocol1ReplayLedger,
    replay_admission: ReplayAdmission,
) -> ReplayStatus:
    _, status = _admit_into_tm(tm, decoded, replay_ledger, replay_admission)
    return status


def _seed_step8_people(storage: StorageSettings, now: datetime) -> AccessRepository:
    """Seed active admin, Alice, and Bob in the shared team people copy."""

    _seed_people(storage, now)
    repo = AccessRepository(storage)
    repo.record_person(
        TeamPersonV1(
            team_id=TEAM,
            person_id=BOB_ID,
            person_ref=BOB_REF,
            roles=("member",),
            standing=PersonStanding.ACTIVE,
            changed_at_utc=now,
        )
    )
    return repo


async def _install_operational_spy(stack: AsyncExitStack, admin_nc: Any) -> list[str]:
    """Subscribe an admin wildcard spy to prove zero legacy ``.operational`` traffic."""

    seen: list[str] = []

    async def _on_msg(msg: Any) -> None:
        seen.append(str(msg.subject))

    for subject in ("*.operational", "*.operational.>", "*.*.operational", "*.*.operational.>"):
        sub = await admin_nc.subscribe(subject, cb=_on_msg)
        stack.push_async_callback(sub.unsubscribe)
    await admin_nc.flush()
    return seen


def _make_svc_router(families: list[OperationFamily]) -> tuple[Any, frozenset[str]]:
    handlers: dict[str, Any] = {}
    side_by_side: set[str] = set()
    for family in families:
        handlers.update(family.handlers)
        side_by_side.update(family.side_by_side & family.handlers.keys())

    async def _dispatch(verified: Any) -> dict[str, Any]:
        handler = handlers.get(verified.frame.kind)
        if handler is None:
            raise Unsupported(verified.frame.kind)
        return await handler(verified)

    return _dispatch, frozenset(side_by_side)


async def _gw_command(
    gw_live: LiveHost,
    kind: str,
    body: dict[str, Any],
    *,
    person_ref: str,
    now: Optional[datetime] = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Send a real signed gateway command over ``svc.team.<team>`` with a command authority token."""

    command_id = command_binding_id(kind, body)
    token = command_token(
        gw_live.identity,
        team=TEAM,
        person_ref=person_ref,
        command_id=command_id,
        issued=now or utc_now(),
    )
    reply = await gw_live.request(
        kind,
        body,
        {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
        team=TEAM,
        authority=token,
        timeout=timeout,
    )
    return dict(reply.raw["body"])


def _add_tm_task(
    tm: Any,
    task_id: str,
    *,
    parent_task_id: Optional[str] = None,
    root_task_id: Optional[str] = None,
    to_routing_path: str = LEAD_TYPE,
    owner_person_id: Optional[str] = ALICE_ID,
    state: ProgressState = ProgressState.IN_PROGRESS,
) -> Any:
    tm.add_task(
        Task(
            task_id=task_id,
            parent_task_id=parent_task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement=f"Task {task_id}",
        ),
        MessageHeader(from_agent_id="gateway" if parent_task_id is None else LEAD_AGENT_ID, to_routing_path=to_routing_path),
        MessageMeta(
            from_agent_name="gateway" if parent_task_id is None else LEAD_AGENT_ID,
            requester_type=RequesterType.USER_REQUESTER if parent_task_id is None else RequesterType.AGENT_REQUESTER,
            is_response_requested=True,
        ),
        owner_person_id=owner_person_id,
        protocol1_custody=True,
        protocol1_root_task_id=root_task_id or task_id,
        protocol1_origin="person_request" if parent_task_id is None else "delegation",
        awaiting_custody=False,
    )
    tm.update_main_task_state(task_id, state, format_timestamp(utc_now()))
    info = tm.get_task_info(task_id)
    assert info is not None
    return info


def _seed_live_task(
    repo: TeamCustodyRepository,
    *,
    task_id: str,
    root_task_id: Optional[str] = None,
    parent_task_id: Optional[str] = None,
    person_ref: Optional[str],
    now: datetime,
    target_kind: str = "agent",
    target_id: str = LEAD_AGENT_ID,
    conversation_id: Optional[str] = None,
    delivery_ref: Optional[str] = None,
    objective_id: Optional[str] = None,
    claim_by: Optional[tuple[str, str, str]] = None,
) -> None:
    root_id = root_task_id or task_id
    repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id=task_id,
            root_task_id=root_id,
            parent_task_id=parent_task_id,
            request_id=f"req_{task_id}",
            task_number=1 if parent_task_id is None else 2,
            origin="person_request" if parent_task_id is None else "delegation",
            requester_id="web" if parent_task_id is None else LEAD_AGENT_ID,
            requester_target="edge" if parent_task_id is None else "agent",
            target_kind=target_kind,
            target_id=target_id,
            dispatch_message_id=f"msg_{task_id}",
            authority_token={"token_id": f"tok_{task_id}"},
            person_ref=person_ref,
            schedule_id=None,
            objective_id=objective_id,
            delivery_ref=delivery_ref,
            conversation_id=conversation_id,
            copy_expires_at=now + timedelta(hours=1),
            now=now,
        )
    )
    if claim_by is not None:
        agent_id, agent_type, role = claim_by
        res = repo.process_claim(
            team_id=TEAM,
            task_id=task_id,
            claimant_agent_id=agent_id,
            claimant_runtime_id="lead-host-1" if role == "lead" else "worker-host-1",
            claimant_agent_type=agent_type,
            claimant_roles=frozenset({"lead_host" if role == "lead" else "worker_host"}),
            claimant_agent_types=frozenset({agent_type}),
            claimant_session_role=role,
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=now,
        )
        assert res.decision == "confirmed"


def _start_step8_team_services(
    *,
    tmp_path: Path,
    services_nc: Any,
    ts_live: LiveHost,
    ts_id: HostIdentity,
    ts_trust: PersistentTrustStore,
    storage: StorageSettings,
    mid_turn_steering_for: Optional[Callable[[Optional[str]], dict[str, Any]]] = None,
    with_blobs: bool = False,
) -> dict[str, Any]:
    """Build real Step 8 team_services stack wired to live NATS JetStream and UA1_BLOBS."""

    layout = InstanceLayout(tmp_path / "instance")
    ts_records = StateRecords.on_connection(services_nc, lambda: ts_id, ts_trust)
    custody_repo = TeamCustodyRepository(storage)
    outbox_repo = Protocol1DurableOutboxRepository(storage)
    replay_ledger = Protocol1ReplayLedger(storage, receiver_scope=f"team_services:{TEAM}")
    access_repo = AccessRepository(storage)
    people = PeopleDirectory(access_repo, team_id=TEAM)
    runtime_state_repo = create_runtime_state_repository(storage_settings=storage)
    plan_repo = create_plan_repository(storage_settings=storage)
    schedule_store = ScheduleStore(
        db_path=storage.sqlite_path or "",
        storage_settings=storage,
    )
    objective_repo = create_objective_repository(storage_settings=storage)
    objective_work_repo = create_objective_work_repository(storage)
    owner_scope_repo = create_durable_owner_scope_repository(storage_settings=storage)
    heartbeat_store = HeartbeatStore(
        db_path=storage.sqlite_path or "",
        storage_settings=storage,
    )
    departure_repo = PersonDepartureRepository(storage)
    conversations = ConversationStore(
        str(tmp_path / "ts_conv.db"),
        artifacts_dir=tmp_path / "ts_artifacts",
        storage_settings=storage,
    )
    js = services_nc.jetstream()
    blob_service = (
        BlobService(
            repository=BlobIndexRepository(storage),
            people=people,
            js=js,
            team_id=TEAM,
            clock=utc_now,
        )
        if with_blobs
        else None
    )
    outbox = Protocol1DurableOutbox(
        repository=outbox_repo,
        js=js,
        owner_scope=f"team_services:{TEAM}",
        identity_provider=lambda: ts_id,
        clock=utc_now,
    )
    team_view_writer = TeamViewTaskWriter(
        team_id=TEAM,
        records_fn=lambda: ts_records,
        repository=custody_repo,
        clock=utc_now,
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
        blobs=blob_service,
        people=people,
        stream_withdrawal=stream_withdrawal,
        schedule_store=schedule_store,
        clock=utc_now,
    )
    custody_ops = CustodyOperations(
        team_id=TEAM,
        custody_service=custody_service,
        people=people,
        records_fn=lambda: ts_records,
        trust_fn=lambda: ts_trust,
        clock=utc_now,
    )
    task_stopper = TeamTaskStopper(
        team_id=TEAM,
        custody_repository=custody_repo,
        custody_service=custody_service,
        people=people,
        runtime_state_repository=runtime_state_repo,
        clock=utc_now,
    )
    person_steering = PersonSteeringService(
        team_id=TEAM,
        repository=custody_repo,
        outbox_fn=lambda: outbox,
        installation_fn=lambda: INSTALLATION,
        clock=utc_now,
    )
    custody_service.set_person_steering(person_steering)
    task_ops = TaskOperations(
        team_id=TEAM,
        custody_repository=custody_repo,
        custody_service=custody_service,
        stopper=task_stopper,
        people=people,
        schedule_store=schedule_store,
        plan_repository=plan_repo,
        activity=TaskActivityReader(
            team_id=TEAM,
            held_records=runtime_state_repo,
            access_requests=access_repo,
            clock=utc_now,
        ),
        steering=person_steering,
        mid_turn_steering_for=mid_turn_steering_for or (lambda _t: {"enabled": True}),
        attachment_owned_by=blob_service.attachment_owned_by if blob_service is not None else None,
        lead_agent_type=LEAD_TYPE,
        clock=utc_now,
    )
    objective_ops = ObjectiveOperations(
        team_id=TEAM,
        lead_agent_type=LEAD_TYPE,
        objective_repository=objective_repo,
        durable_owner_scope_repository=owner_scope_repo,
        plan_repository=plan_repo,
        objective_work_repository=objective_work_repo,
        custody_repository=custody_repo,
        stopper=task_stopper,
        people=people,
        schedule_store=schedule_store,
        heartbeat_store=heartbeat_store,
        blobs=blob_service,
        clock=utc_now,
    )
    departure_service = TeamPersonDepartureService(
        team_id=TEAM,
        live_fn=lambda: ts_live,
        people=people,
        blobs=blob_service,
        custody=custody_service,
        access_repository=access_repo,
        clock=utc_now,
    )
    person_standing_ops = PersonStandingOperations(
        team_id=TEAM,
        people=people,
        custody_repository=custody_repo,
        stopper=task_stopper,
        objectives=objective_ops,
        objective_repository=objective_repo,
        departure_repository=departure_repo,
        schedule_store=schedule_store,
        heartbeat_store=heartbeat_store,
        departure_service=departure_service,
        access_repository=access_repo,
        layout=layout,
        security_layer_mode="disabled",
        clock=utc_now,
    )
    inbox = TeamWorkInbox(
        team_id=TEAM,
        live_fn=lambda: ts_live,
        conversations=conversations,
        outbox_repository=outbox_repo,
        replay_ledger=replay_ledger,
        blobs=blob_service,
        custody=custody_service,
        person_steering=person_steering,
        outbox=outbox,
        clock=utc_now,
    )
    families: list[OperationFamily] = [
        custody_ops.family(),
        task_ops.family(),
        objective_ops.family(),
        person_standing_ops.family(),
    ]
    if blob_service is not None:
        families.append(BlobOperations(blob_service, people, logging.getLogger("test.live.step8.blobs")).family())
        dlq_service = DeadLetterService(
            team_id=TEAM,
            live_fn=lambda: ts_live,
            access_repository=access_repo,
            people=people,
            chat_sender=None,
            clock=utc_now,
        )
        families.append(
            TeamPersonDataOperations(
                dead_letters=dlq_service,
                departure=departure_service,
                people=people,
                logger=logging.getLogger("test.live.step8.person_data"),
            ).family()
        )

    return {
        "layout": layout,
        "inbox": inbox,
        "outbox": outbox,
        "custody_repo": custody_repo,
        "custody_service": custody_service,
        "access_repo": access_repo,
        "runtime_state_repo": runtime_state_repo,
        "schedule_store": schedule_store,
        "objective_repo": objective_repo,
        "objective_work_repo": objective_work_repo,
        "departure_repo": departure_repo,
        "conversations": conversations,
        "blob_service": blob_service,
        "families": families,
    }


def _make_worker_stub(
    *,
    agent_id: str,
    agent_type: str,
    is_team_lead: bool,
    tm: Any,
    coord: Protocol1CustodyCoordinator,
    control: Protocol1ControlCoordinator,
    custody_repo: TeamCustodyRepository,
    logger_name: str,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=agent_id,
        name=agent_id,
        team_id=TEAM,
        named_agent_type=agent_type,
        is_team_lead=is_team_lead,
        task_manager=tm,
        logger=logging.getLogger(logger_name),
        _protocol1_control_coordinator=control,
        protocol1=AgentProtocol1Collaborators(
            custody_coordinator=coord,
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
            pending_interrupt_responses={},
            interrupted_turn_sessions={},
            running_turns={},
        ),
        _active_tasks=set(),
        pending_work=AgentPendingWorkState(
            owned_tasks=set(),
            task=None,
            requested=False,
        ),
        mid_turn_steering_enabled=True,
        mid_turn_steering_config={"enabled": True},
        _steering_retry_counts={},
        paused=True,
        should_exit=asyncio.Event(),
        stores=AgentStoreRegistry(
            conversation_store=None,
            conversation_compactor=None,
            conversation_summary_generator=None,
            conversation_artifact_offloader=None,
            schedule_store=None,
        ),
    )


def _gateway_blob_store_for(gw_live: LiveHost, gw_nc: Any) -> ClientBlobStore:
    """Create a ClientBlobStore that registers blobs through ``gw_live`` on ``svc.team``."""

    async def _register(body: dict[str, Any]) -> dict[str, Any]:
        reply = await gw_live.request(
            "blobs.register",
            body,
            {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
            team=TEAM,
            timeout=15.0,
        )
        return dict(reply.raw["body"])

    async def _get_js() -> Any:
        return gw_nc.jetstream()

    return ClientBlobStore(
        get_js=_get_js,
        register=_register,
        team=TEAM,
        request_ids=new_message_id,
    )


def _readonly_blob_store(nc: Any) -> ClientBlobStore:
    async def _get_js() -> Any:
        return nc.jetstream()

    return ClientBlobStore(
        get_js=_get_js,
        register=AsyncMock(),
        team=TEAM,
        request_ids=new_message_id,
    )


async def _start_agent_bridge(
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
    agent_stub: Optional[SimpleNamespace] = None,
    coord: Optional[Protocol1CustodyCoordinator] = None,
    control: Optional[Protocol1ControlCoordinator] = None,
    blob_store: Optional[ClientBlobStore] = None,
    stops_log: Optional[list[DecodedTaskStop]] = None,
    steers_log: Optional[list[DecodedTaskSteer]] = None,
    inbox_ready: Callable[[], bool] = lambda: True,
) -> Any:
    """Create and start a real AgentProtocol1WorkBridge backed by its own SQLite outbox/replay."""

    db = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / f"{tag}.db")))
    replay = Protocol1ReplayLedger(db, receiver_scope=f"agent:{agent_id}:{tag}")

    def _resolve_person(person_ref: str) -> Optional[str]:
        p = access_repo.team_person_by_ref(TEAM, person_ref)
        return p.person_id if p is not None else None

    on_stop = None
    if control is not None and agent_stub is not None and stops_log is not None:
        async def _on_stop(decoded: DecodedTaskStop, verified: Any, adm: ReplayAdmission) -> ReplayStatus:
            outcome = await control.handle_task_stop(
                decoded,
                verified,
                agent=agent_stub,
                team_custody_repo=custody_repo,
                team_id=TEAM,
            )
            assert outcome in {"stopped", "already_stopped", "buffered_early"}
            stops_log.append(decoded)
            return replay.record_standalone(adm)

        on_stop = _on_stop

    on_steer = None
    if control is not None and agent_stub is not None and steers_log is not None:
        async def _on_steer(decoded: DecodedTaskSteer, verified: Any, adm: ReplayAdmission) -> ReplayStatus:
            await control.handle_task_steer(
                decoded,
                verified,
                agent=agent_stub,
                team_custody_repo=custody_repo,
                team_id=TEAM,
                blob_store=blob_store,
            )
            steers_log.append(decoded)
            return replay.record_standalone(adm)

        on_steer = _on_steer

    bridge = create_agent_protocol1_work_bridge(
        team_id=TEAM,
        agent_id=agent_id,
        outbox_repository=Protocol1DurableOutboxRepository(db),
        replay_ledger=replay,
        js=nc.jetstream(),
        owner_scope=f"host:{TEAM}:{identity.runtime}",
        identity_provider=lambda: identity,
        on_task_request=lambda d, adm: _admit_async(tm, d, replay, adm),
        on_task_stop=on_stop,
        on_task_steer=on_steer,
        agent_role=agent_role,
        inbox_ready=inbox_ready,
        custody_coordinator=coord,
        person_resolver=_resolve_person,
        team_lead_id_provider=lambda: LEAD_AGENT_ID,
    )
    if agent_stub is not None:
        agent_stub.protocol1.work_bridge = bridge
    await _run_in_stack(
        stack,
        lambda stop: bridge.run(SimpleNamespace(live=live, identity=identity, nc=nc), stop),
    )
    return bridge


# ---------------------------------------------------------------------------
# A7 Scenario 1: tasks.inventory & tasks.cancel (unclaimed pool withdrawal + live worker stop)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_step8_tasks_inventory_and_cancel_with_pool_withdrawal_and_worker_stop(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A7(1): Gateway tasks.inventory + tasks.cancel withdraw unclaimed pool work and stop held worker work."""

    now = utc_now()
    trust_env = _issue_live_trust(tmp_path, now)
    storage = StorageSettings(
        backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "step8_s1.db"))
    )
    access_repo = _seed_step8_people(storage, now)
    register_protocol1_stop_executor_hook()

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        gw_conn = await connect(stack, isolated_broker, "gateway")
        lead_conn = await connect(stack, isolated_broker, "lead")
        worker_conn = await connect(stack, isolated_broker, "worker")
        services_conn = await connect(stack, isolated_broker, "services")
        await _provision_step7b_topology(admin, agents=(LEAD_AGENT_ID, WORKER1_AGENT_ID))
        op_spy = await _install_operational_spy(stack, admin.nc)

        gw_trust = trust_env["make_store"]("gw")
        lead_trust = trust_env["make_store"]("lead")
        worker_trust = trust_env["make_store"]("worker1")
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

        ts = _start_step8_team_services(
            tmp_path=tmp_path,
            services_nc=services_conn.nc,
            ts_live=ts_live,
            ts_id=trust_env["ts_id"],
            ts_trust=ts_trust,
            storage=storage,
        )
        router, side_by_side = _make_svc_router(ts["families"])
        receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1")
        svc_sub = await ts_live.serve("svc.team", receiver, router, side_by_side_kinds=side_by_side)
        stack.push_async_callback(svc_sub.unsubscribe)
        await services_conn.nc.flush()
        await _run_in_stack(stack, ts["inbox"].run)

        # Seed a schedule row so inventory returns it with Decision 78 action.
        ts["schedule_store"].add(
            ScheduledMessage(
                schedule_id="sched_s8_daily",
                schedule_name="Daily Brief",
                owner_canonical_user_id=ALICE_ID,
                claim_team_id=TEAM,
                target_routing_key=LEAD_TYPE,
                payload=Task(
                    task_id="task_sched_s8_daily",
                    task_type=MessageMetaType.REQUEST,
                    problem_statement="Summarize daily updates",
                ),
                payload_header=MessageHeader(from_agent_id="gateway", to_routing_path=LEAD_TYPE),
                payload_meta=MessageMeta(
                    conversation_id="conv_sched_s8_daily",
                    gateway_context=GatewayContext(
                        channel="web",
                        canonical_user_id=ALICE_ID,
                        session_key=f"web:{ALICE_ID}",
                        team_id=TEAM,
                    ),
                ),
                schedule_type="interval",
                interval_seconds=3600,
                next_fire_at=format_timestamp(now + timedelta(hours=1)),
                enabled=True,
                management_class=ScheduleManagementClass.USER,
            )
        )

        # Connect worker holder for WORKER1_AGENT_ID.
        worker_tm = _make_task_manager(tmp_path, "s1_worker_tm", WORKER1_AGENT_ID, POOL_TYPE)
        worker_confirmed: list[str] = []
        worker_stops: list[DecodedTaskStop] = []
        worker_cancelled = asyncio.Event()
        worker_coord = Protocol1CustodyCoordinator(
            agent_id=WORKER1_AGENT_ID,
            task_manager=worker_tm,
            on_timeout_handback=_noop_timeout_handback,
            ack_wait_seconds=15.0,
            on_confirmed=lambda tid: worker_confirmed.append(tid),
        )
        worker_control = Protocol1ControlCoordinator(
            agent_id=WORKER1_AGENT_ID,
            task_lock_registry=worker_coord.task_lock_registry,
        )
        worker_stub = _make_worker_stub(
            agent_id=WORKER1_AGENT_ID,
            agent_type=POOL_TYPE,
            is_team_lead=False,
            tm=worker_tm,
            coord=worker_coord,
            control=worker_control,
            custody_repo=ts["custody_repo"],
            logger_name="test.live.step8.s1.worker",
        )

        await _start_agent_bridge(
            stack,
            tmp_path=tmp_path,
            tag="s1_worker",
            nc=worker_conn.nc,
            live=worker_live,
            identity=trust_env["worker1_id"],
            agent_id=WORKER1_AGENT_ID,
            agent_role="worker",
            tm=worker_tm,
            access_repo=access_repo,
            custody_repo=ts["custody_repo"],
            agent_stub=worker_stub,
            coord=worker_coord,
            control=worker_control,
            stops_log=worker_stops,
            inbox_ready=lambda: True,
        )

        lead_tm = _make_task_manager(tmp_path, "s1_lead_tm", LEAD_AGENT_ID, LEAD_TYPE)
        lead_bridge = await _start_agent_bridge(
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
            inbox_ready=lambda: False,
        )

        # 1) Seed two independent root tasks held by lead:
        #    - root_1 delegates an unclaimed task into UA1_POOL_WORK_<team>
        #    - root_2 delegates a claimed task directly to WORKER1_AGENT_ID
        root1_id = "task_s8_root_unclaimed"
        root2_id = "task_s8_root_claimed"
        for rid in (root1_id, root2_id):
            _seed_live_task(
                ts["custody_repo"],
                task_id=rid,
                person_ref=ALICE_REF,
                now=now,
                target_kind="agent",
                target_id=LEAD_AGENT_ID,
                conversation_id="conv_s8_1",
                delivery_ref=ALICE_DELIVERY_REF,
                claim_by=(LEAD_AGENT_ID, LEAD_TYPE, "lead"),
            )
        root1_token = root_task_token(
            trust_env["gw_id"],
            team=TEAM,
            root_task_id=root1_id,
            request_id=f"task_context_{root1_id}",
            person_ref=ALICE_REF,
            issued=now,
        )
        root2_token = root_task_token(
            trust_env["gw_id"],
            team=TEAM,
            root_task_id=root2_id,
            request_id=f"task_context_{root2_id}",
            person_ref=ALICE_REF,
            issued=now,
        )
        unclaimed_id = "task_s8_unclaimed_1"
        await lead_bridge.send_delegated_task_request(
            task=Task(
                task_id=unclaimed_id,
                parent_task_id=root1_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Unclaimed pool work",
            ),
            target_kind="pool",
            target_id=POOL_TYPE,
            root_task_id=root1_id,
            authority=root1_token,
            parent_task_id=root1_id,
        )

        # 2) Dispatch a second task directly to WORKER1_AGENT_ID so worker claims & holds it.
        claimed_id = "task_s8_claimed_1"
        await lead_bridge.send_delegated_task_request(
            task=Task(
                task_id=claimed_id,
                parent_task_id=root2_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Active worker task",
            ),
            target_kind="agent",
            target_id=WORKER1_AGENT_ID,
            root_task_id=root2_id,
            authority=root2_token,
            parent_task_id=root2_id,
        )
        await _wait_until(
            lambda: (
                claimed_id in worker_confirmed
                and ts["custody_repo"].get(TEAM, unclaimed_id) is not None
                and ts["custody_repo"].get(TEAM, claimed_id) is not None
                and ts["custody_repo"].get(TEAM, claimed_id).holder_agent_id == WORKER1_AGENT_ID
            ),
            message="unclaimed queued + claimed worker custody confirmed",
        )

        async def _active_worker_turn() -> None:
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                worker_cancelled.set()
                raise

        turn_task = asyncio.create_task(_active_worker_turn())
        worker_stub.turn_execution.running_turns[claimed_id] = SimpleNamespace(
            task_id=claimed_id,
            turn_owner=turn_task,
            tool_stop=None,
        )
        worker_stub._active_tasks.add(claimed_id)
        worker_stub.pending_work.owned_tasks.add(claimed_id)

        # 3) Gateway queries tasks.inventory under real gateway JWT.
        inv = await _gw_command(
            gw_live,
            "tasks.inventory",
            {
                "request_id": new_message_id(),
                "offset": 0,
                "limit": 20,
                "child_offset": 0,
                "child_limit": 50,
            },
            person_ref=ALICE_REF,
        )
        assert inv["outcome"] == "ok"
        root_ids = {item["root_task_id"] for item in inv["roots"]}
        assert {root1_id, root2_id}.issubset(root_ids)
        assert any(
            sched["schedule_id"] == "sched_s8_daily" and sched.get("action")
            for sched in inv["schedules"]
        )

        # 4) Gateway cancels the unclaimed pool task's root: team_services withdraws it from UA1_POOL_WORK_<team>
        #    without touching root2 / claimed_id!
        pool_stream = pool_stream_name(contract_transport(), TEAM)
        admin_js = admin.nc.jetstream()
        info_before = await admin_js.stream_info(pool_stream)
        assert info_before.state.messages >= 1

        cancel_unclaimed = await _gw_command(
            gw_live,
            "tasks.cancel",
            {
                "request_id": new_message_id(),
                "selector": {"by": "task", "task_id": root1_id},
                "reason": "Cancel queued work",
            },
            person_ref=ALICE_REF,
        )
        assert cancel_unclaimed["outcome"] == "ok"
        assert cancel_unclaimed["receipts"][0]["cancelled_task_count"] >= 1
        assert ts["custody_repo"].get(TEAM, unclaimed_id).state == "withdrawn"
        assert ts["custody_repo"].get(TEAM, claimed_id).stop_requested is False
        info_after = await admin_js.stream_info(pool_stream)
        assert info_after.state.messages == 0

        # 5) Gateway cancels the claimed worker task's root: signed task.stop reaches worker and interrupts turn.
        cancel_claimed = await _gw_command(
            gw_live,
            "tasks.cancel",
            {
                "request_id": new_message_id(),
                "selector": {"by": "task", "task_id": root2_id},
                "reason": "Stop active worker",
            },
            person_ref=ALICE_REF,
        )
        assert cancel_claimed["outcome"] == "ok"
        assert cancel_claimed["receipts"][0]["stop_signals_sent"] >= 1
        await _wait_until(
            lambda: worker_cancelled.is_set() and len(worker_stops) >= 1,
            message="worker received signed task.stop and cancelled active turn",
        )
        assert worker_stops[0].task_id == claimed_id
        assert ts["custody_repo"].get(TEAM, claimed_id).stop_requested is True
        with pytest.raises(asyncio.CancelledError):
            await turn_task

        await admin.nc.flush()
        assert op_spy == []


# ---------------------------------------------------------------------------
# A7 Scenario 2: tasks.progress & tasks.probe (per-person auth + cross-person rejection)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_step8_tasks_progress_and_probe_enforce_person_authorization(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A7(2): tasks.progress and tasks.probe answer Alice accurately and refuse/hide across people."""

    now = utc_now()
    trust_env = _issue_live_trust(tmp_path, now)
    storage = StorageSettings(
        backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "step8_s2.db"))
    )
    access_repo = _seed_step8_people(storage, now)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        gw_conn = await connect(stack, isolated_broker, "gateway")
        services_conn = await connect(stack, isolated_broker, "services")
        await _provision_step7b_topology(admin, agents=(LEAD_AGENT_ID,))
        op_spy = await _install_operational_spy(stack, admin.nc)

        gw_trust = trust_env["make_store"]("gw")
        ts_trust = trust_env["make_store"]("ts")
        stack.enter_context(
            use_process_verifier(
                AuthorityTokenVerifier(trust=lambda: ts_trust.store, people=access_repo)
            )
        )

        gw_live = LiveHost(gw_conn.nc, trust_env["gw_id"], gw_trust, clock=utc_now)
        ts_live = LiveHost(services_conn.nc, trust_env["ts_id"], ts_trust, clock=utc_now)
        ts = _start_step8_team_services(
            tmp_path=tmp_path,
            services_nc=services_conn.nc,
            ts_live=ts_live,
            ts_id=trust_env["ts_id"],
            ts_trust=ts_trust,
            storage=storage,
        )
        router, side_by_side = _make_svc_router(ts["families"])
        receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1")
        svc_sub = await ts_live.serve("svc.team", receiver, router, side_by_side_kinds=side_by_side)
        stack.push_async_callback(svc_sub.unsubscribe)
        await services_conn.nc.flush()

        # Seed Alice's active task in team custody.
        task_id = "task_s8_prog_1"
        conv_id = "conv_s8_prog_1"
        _seed_live_task(
            ts["custody_repo"],
            task_id=task_id,
            person_ref=ALICE_REF,
            now=now,
            target_kind="agent",
            target_id=LEAD_AGENT_ID,
            conversation_id=conv_id,
            delivery_ref=ALICE_DELIVERY_REF,
            claim_by=(LEAD_AGENT_ID, LEAD_TYPE, "lead"),
        )

        # 1) Alice reads tasks.progress -> active with her task details.
        alice_prog = await _gw_command(
            gw_live,
            "tasks.progress",
            {
                "request_id": new_message_id(),
                "conversation_id": conv_id,
                "delivery_ref": ALICE_DELIVERY_REF,
            },
            person_ref=ALICE_REF,
        )
        assert alice_prog["outcome"] == "ok"
        assert alice_prog["state"] == "active"
        assert alice_prog["root_task_id"] == task_id

        # 2) Bob attempts tasks.progress on Alice's conversation -> exact contract: ok with idle and no root_task_id.
        bob_prog = await _gw_command(
            gw_live,
            "tasks.progress",
            {
                "request_id": new_message_id(),
                "conversation_id": conv_id,
                "delivery_ref": BOB_DELIVERY_REF,
            },
            person_ref=BOB_REF,
        )
        assert bob_prog["outcome"] == "ok"
        assert bob_prog["state"] == "idle"
        assert bob_prog.get("root_task_id") is None

        # 3) Alice probes her active task -> known=True, state=in_progress.
        alice_probe = await _gw_command(
            gw_live,
            "tasks.probe",
            {"request_id": new_message_id(), "task_id": task_id},
            person_ref=ALICE_REF,
        )
        assert alice_probe["outcome"] == "ok"
        assert alice_probe["known"] is True
        assert alice_probe["state"] in {"accepted", "in_progress"}

        # 4) Bob probes Alice's task -> known=False (cross-person isolation).
        bob_probe = await _gw_command(
            gw_live,
            "tasks.probe",
            {"request_id": new_message_id(), "task_id": task_id},
            person_ref=BOB_REF,
        )
        assert bob_probe["outcome"] == "ok"
        assert bob_probe["known"] is False

        # 5) Task finishes -> Alice's probe reports known=False (no longer active/open).
        ts["custody_repo"].record_task_result_copy(
            team_id=TEAM,
            task_id=task_id,
            sender_agent_id=LEAD_AGENT_ID,
            sender_is_team_services=False,
            outcome_state="completed",
            outcome_custody_token=1,
            now=now + timedelta(seconds=5),
        )
        alice_probe_done = await _gw_command(
            gw_live,
            "tasks.probe",
            {"request_id": new_message_id(), "task_id": task_id},
            person_ref=ALICE_REF,
        )
        assert alice_probe_done["outcome"] == "ok"
        assert alice_probe_done["known"] is False

        await admin.nc.flush()
        assert op_spy == []


# ---------------------------------------------------------------------------
# A7 Scenario 3: tasks.steer (accepted/stale/rejected + blob attachment + C02 clarification + lead->worker)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_step8_tasks_steer_end_to_end_blob_forwarding_and_clarification(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A7(3) + C02: Gateway tasks.steer flows through team_services -> lead -> worker with UA1_BLOBS attachment."""

    now = utc_now()
    trust_env = _issue_live_trust(tmp_path, now)
    storage = StorageSettings(
        backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "step8_s3.db"))
    )
    access_repo = _seed_step8_people(storage, now)
    register_protocol1_steering_hooks()

    steering_enabled = {"on": True}

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        gw_conn = await connect(stack, isolated_broker, "gateway")
        lead_conn = await connect(stack, isolated_broker, "lead")
        worker_conn = await connect(stack, isolated_broker, "worker")
        services_conn = await connect(stack, isolated_broker, "services")
        await _provision_step7b_topology(
            admin, agents=(LEAD_AGENT_ID, WORKER1_AGENT_ID), with_blobs=True
        )
        op_spy = await _install_operational_spy(stack, admin.nc)

        gw_trust = trust_env["make_store"]("gw")
        lead_trust = trust_env["make_store"]("lead")
        worker_trust = trust_env["make_store"]("worker1")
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

        ts = _start_step8_team_services(
            tmp_path=tmp_path,
            services_nc=services_conn.nc,
            ts_live=ts_live,
            ts_id=trust_env["ts_id"],
            ts_trust=ts_trust,
            storage=storage,
            mid_turn_steering_for=lambda _t: {"enabled": steering_enabled["on"]},
            with_blobs=True,
        )
        router, side_by_side = _make_svc_router(ts["families"])
        receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1")
        svc_sub = await ts_live.serve("svc.team", receiver, router, side_by_side_kinds=side_by_side)
        stack.push_async_callback(svc_sub.unsubscribe)
        await services_conn.nc.flush()
        await _run_in_stack(stack, ts["inbox"].run)

        # Lead + worker hosts connected on real operator-mode JWTs.
        # Share team custody store with lead_tm so current_holders() resolves subtask holders.
        lead_tm = _make_task_manager(tmp_path, "s3_lead_tm", LEAD_AGENT_ID, LEAD_TYPE)
        lead_tm.runtime_state_store = ts["runtime_state_repo"]
        worker_tm = _make_task_manager(tmp_path, "s3_worker_tm", WORKER1_AGENT_ID, POOL_TYPE)
        lead_blob_store = _readonly_blob_store(lead_conn.nc)
        worker_blob_store = _readonly_blob_store(worker_conn.nc)

        lead_coord = Protocol1CustodyCoordinator(
            agent_id=LEAD_AGENT_ID,
            task_manager=lead_tm,
            on_timeout_handback=_noop_timeout_handback,
            ack_wait_seconds=15.0,
        )
        lead_control = Protocol1ControlCoordinator(
            agent_id=LEAD_AGENT_ID,
            task_lock_registry=lead_coord.task_lock_registry,
        )
        lead_stub = _make_worker_stub(
            agent_id=LEAD_AGENT_ID,
            agent_type=LEAD_TYPE,
            is_team_lead=True,
            tm=lead_tm,
            coord=lead_coord,
            control=lead_control,
            custody_repo=ts["custody_repo"],
            logger_name="test.live.step8.s3.lead",
        )

        worker_coord = Protocol1CustodyCoordinator(
            agent_id=WORKER1_AGENT_ID,
            task_manager=worker_tm,
            on_timeout_handback=_noop_timeout_handback,
            ack_wait_seconds=15.0,
        )
        worker_control = Protocol1ControlCoordinator(
            agent_id=WORKER1_AGENT_ID,
            task_lock_registry=worker_coord.task_lock_registry,
        )
        worker_stub = _make_worker_stub(
            agent_id=WORKER1_AGENT_ID,
            agent_type=POOL_TYPE,
            is_team_lead=False,
            tm=worker_tm,
            coord=worker_coord,
            control=worker_control,
            custody_repo=ts["custody_repo"],
            logger_name="test.live.step8.s3.worker",
        )

        lead_steers: list[DecodedTaskSteer] = []
        worker_steers: list[DecodedTaskSteer] = []

        await _start_agent_bridge(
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
            blob_store=lead_blob_store,
            steers_log=lead_steers,
            inbox_ready=lambda: True,
        )

        await _start_agent_bridge(
            stack,
            tmp_path=tmp_path,
            tag="s3_worker",
            nc=worker_conn.nc,
            live=worker_live,
            identity=trust_env["worker1_id"],
            agent_id=WORKER1_AGENT_ID,
            agent_role="worker",
            tm=worker_tm,
            access_repo=access_repo,
            custody_repo=ts["custody_repo"],
            agent_stub=worker_stub,
            coord=worker_coord,
            control=worker_control,
            blob_store=worker_blob_store,
            steers_log=worker_steers,
            inbox_ready=lambda: True,
        )

        # Seed root task held by lead and delegated subtask held by researcher-2.
        root_id = "task_s8_steer_root"
        sub_id = "task_s8_steer_sub"
        _seed_live_task(
            ts["custody_repo"],
            task_id=root_id,
            person_ref=ALICE_REF,
            now=now,
            target_kind="agent",
            target_id=LEAD_AGENT_ID,
            conversation_id="conv_s8_steer",
            delivery_ref=ALICE_DELIVERY_REF,
            claim_by=(LEAD_AGENT_ID, LEAD_TYPE, "lead"),
        )
        _seed_live_task(
            ts["custody_repo"],
            task_id=sub_id,
            root_task_id=root_id,
            parent_task_id=root_id,
            person_ref=ALICE_REF,
            now=now,
            target_kind="pool",
            target_id=POOL_TYPE,
            conversation_id="conv_s8_steer",
            delivery_ref=ALICE_DELIVERY_REF,
            claim_by=(WORKER1_AGENT_ID, POOL_TYPE, "worker"),
        )
        lead_root_info = _add_tm_task(lead_tm, root_id, to_routing_path=LEAD_TYPE)
        lead_tm.add_subtask(
            root_id,
            Task(
                task_id=sub_id,
                parent_task_id=root_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Gather metrics",
            ),
            MessageHeader(from_agent_id=LEAD_AGENT_ID, to_routing_path=POOL_TYPE),
            MessageMeta(
                from_agent_name=LEAD_AGENT_ID,
                requester_type=RequesterType.AGENT_REQUESTER,
                to_named_agent_type=POOL_TYPE,
                is_response_requested=True,
            ),
        )
        _add_tm_task(worker_tm, sub_id, parent_task_id=root_id, root_task_id=root_id, to_routing_path=POOL_TYPE)

        # 1) Gateway uploads attachment to UA1_BLOBS & registers it via blobs.register, then sends tasks.steer.
        steer_id_1 = new_message_id()
        gw_blobs = _gateway_blob_store_for(gw_live, gw_conn.nc)
        uploaded_ref = await gw_blobs.put(
            b"Region=EU\nCurrency=EUR\n",
            media_type="text/plain",
            owner=BlobOwner(request_id=steer_id_1, person_ref=ALICE_REF),
            name="regions.txt",
        )
        steer_reply = await _gw_command(
            gw_live,
            "tasks.steer",
            {
                "steer_id": steer_id_1,
                "task_id": root_id,
                "text": "Use the attached region list.",
                "attachments": [
                    {
                        "attachment_id": "att_s8_1",
                        "kind": "document",
                        "blob": uploaded_ref,
                    }
                ],
            },
            person_ref=ALICE_REF,
        )
        assert steer_reply["outcome"] == "ok"
        assert steer_reply["state"] == "accepted"
        assert steer_reply["holds_sent"] == 1

        # Phase 4 Step 5 (A6): team_services holds the active worker (no blind auto-forward from lead),
        # collects task.account over JetStream, and delivers signed task.steer with blob attachment to lead!
        await _wait_until(
            lambda: len(lead_steers) >= 1 and len(worker_steers) >= 1,
            message="worker held, account collected, and lead received task.steer with attachment over NATS",
        )
        assert lead_steers[0].task_id == root_id
        assert len(lead_steers[0].attachments) == 1
        assert worker_steers[0].task_id == sub_id
        assert worker_steers[0].action_type == "hold"
        assert worker_steers[0].guidance_text is None

        # 2) C02: Clarifying-question answer sent over tasks.steer reaches lead's turn_execution.pending_interrupt_responses!
        started_at = now
        asked_at = now + timedelta(seconds=2)
        lead_root_info.task.task_state = [
            (ProgressState.IN_PROGRESS, started_at.isoformat()),
            (ProgressState.WAITING, asked_at.isoformat()),
        ]
        lead_root_info.state = ProgressState.WAITING
        lead_root_info.task.execution_history.append(
            TaskHistoryEntry(
                summary="Asked the person.",
                timestamp=asked_at.isoformat(),
                details={
                    "event": INTERRUPT_REQUEST_EVENT,
                    INTERRUPT_WAITS_ON_REQUESTER_KEY: True,
                    "interrupt_id": "int_s8_clarify",
                },
            )
        )
        lead_stub.turn_execution.interrupted_turn_sessions[root_id] = SimpleNamespace(
            interrupts=[
                TaskSteeringInterruptRecord(
                    interrupt_id="int_s8_clarify",
                    reason={"kind": "clarify", "question": "Which quarter?"},
                )
            ],
            resuming=False,
        )
        clarify_steer_id = new_message_id()
        clarify_reply = await _gw_command(
            gw_live,
            "tasks.steer",
            {
                "steer_id": clarify_steer_id,
                "task_id": root_id,
                "text": "Q4 2026 only.",
            },
            person_ref=ALICE_REF,
        )
        assert clarify_reply["outcome"] == "ok"
        assert clarify_reply["state"] == "accepted"
        await _wait_until(
            lambda: root_id in lead_stub.turn_execution.pending_interrupt_responses,
            message="lead routed tasks.steer clarifying answer to turn_execution.pending_interrupt_responses",
        )
        answer_payload = lead_stub.turn_execution.pending_interrupt_responses[root_id]
        assert answer_payload.guidance_text == "Q4 2026 only."

        # 3) Rejected: cross-person steer from Bob is refused with not_allowed.
        bob_steer = await _gw_command(
            gw_live,
            "tasks.steer",
            {
                "steer_id": new_message_id(),
                "task_id": root_id,
                "text": "Bob trying to steer Alice's task",
            },
            person_ref=BOB_REF,
        )
        assert bob_steer["outcome"] == "not_allowed"

        # 4) Rejected: feature_off when mid_turn_steering is disabled.
        steering_enabled["on"] = False
        off_steer = await _gw_command(
            gw_live,
            "tasks.steer",
            {
                "steer_id": new_message_id(),
                "task_id": root_id,
                "text": "Steer while disabled",
            },
            person_ref=ALICE_REF,
        )
        assert off_steer["outcome"] == "feature_off"
        steering_enabled["on"] = True

        # 5) Stale / request_finished after task completes.
        ts["custody_repo"].record_task_result_copy(
            team_id=TEAM,
            task_id=root_id,
            sender_agent_id=LEAD_AGENT_ID,
            sender_is_team_services=False,
            outcome_state="completed",
            outcome_custody_token=1,
            now=now + timedelta(seconds=10),
        )
        stale_steer = await _gw_command(
            gw_live,
            "tasks.steer",
            {
                "steer_id": new_message_id(),
                "task_id": root_id,
                "text": "Too late",
            },
            person_ref=ALICE_REF,
        )
        assert stale_steer["outcome"] == "request_finished"

        await admin.nc.flush()
        assert op_spy == []


# ---------------------------------------------------------------------------
# A7 Scenario 4: objectives.list + pause/resume/stop/abandon/delete with digest & stop propagation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_step8_objectives_lifecycle_digest_blob_and_task_stop(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A7(4): objectives.list hydrates details_file blob; pause/resume/stop/abandon/delete enforce digests & stop work."""

    now = utc_now()
    trust_env = _issue_live_trust(tmp_path, now)
    storage = StorageSettings(
        backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "step8_s4.db"))
    )
    access_repo = _seed_step8_people(storage, now)
    register_protocol1_stop_executor_hook()

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        gw_conn = await connect(stack, isolated_broker, "gateway")
        worker_conn = await connect(stack, isolated_broker, "worker")
        services_conn = await connect(stack, isolated_broker, "services")
        await _provision_step7b_topology(
            admin, agents=(LEAD_AGENT_ID, WORKER1_AGENT_ID), with_blobs=True
        )
        op_spy = await _install_operational_spy(stack, admin.nc)

        gw_trust = trust_env["make_store"]("gw")
        worker_trust = trust_env["make_store"]("worker1")
        ts_trust = trust_env["make_store"]("ts")
        stack.enter_context(
            use_process_verifier(
                AuthorityTokenVerifier(trust=lambda: ts_trust.store, people=access_repo)
            )
        )

        gw_live = LiveHost(gw_conn.nc, trust_env["gw_id"], gw_trust, clock=utc_now)
        worker_live = LiveHost(worker_conn.nc, trust_env["worker1_id"], worker_trust, clock=utc_now)
        ts_live = LiveHost(services_conn.nc, trust_env["ts_id"], ts_trust, clock=utc_now)

        ts = _start_step8_team_services(
            tmp_path=tmp_path,
            services_nc=services_conn.nc,
            ts_live=ts_live,
            ts_id=trust_env["ts_id"],
            ts_trust=ts_trust,
            storage=storage,
            with_blobs=True,
        )
        router, side_by_side = _make_svc_router(ts["families"])
        receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1")
        svc_sub = await ts_live.serve("svc.team", receiver, router, side_by_side_kinds=side_by_side)
        stack.push_async_callback(svc_sub.unsubscribe)
        await services_conn.nc.flush()
        await _run_in_stack(stack, ts["inbox"].run)

        # Worker listening for signed task.stop on an active objective task.
        worker_tm = _make_task_manager(tmp_path, "s4_worker_tm", WORKER1_AGENT_ID, POOL_TYPE)
        worker_stops: list[DecodedTaskStop] = []
        worker_coord = Protocol1CustodyCoordinator(
            agent_id=WORKER1_AGENT_ID,
            task_manager=worker_tm,
            on_timeout_handback=_noop_timeout_handback,
            ack_wait_seconds=15.0,
        )
        worker_control = Protocol1ControlCoordinator(
            agent_id=WORKER1_AGENT_ID,
            task_lock_registry=worker_coord.task_lock_registry,
        )
        worker_stub = _make_worker_stub(
            agent_id=WORKER1_AGENT_ID,
            agent_type=POOL_TYPE,
            is_team_lead=False,
            tm=worker_tm,
            coord=worker_coord,
            control=worker_control,
            custody_repo=ts["custody_repo"],
            logger_name="test.live.step8.s4.worker",
        )

        await _start_agent_bridge(
            stack,
            tmp_path=tmp_path,
            tag="stop_worker",
            nc=worker_conn.nc,
            live=worker_live,
            identity=trust_env["worker1_id"],
            agent_id=WORKER1_AGENT_ID,
            agent_role="worker",
            tm=worker_tm,
            access_repo=access_repo,
            custody_repo=ts["custody_repo"],
            agent_stub=worker_stub,
            coord=worker_coord,
            control=worker_control,
            stops_log=worker_stops,
            inbox_ready=lambda: True,
        )

        # Seed two objectives owned by Alice: obj_1 (with >32KB outcome + active worker task) and obj_2.
        large_outcome = "Complete live Step 8 verification " + ("z" * 40_000)
        obj1_id = "obj_s8_live_1"
        obj2_id = "obj_s8_live_2"
        _seed_objective(
            ts["objective_repo"],
            objective_id=obj1_id,
            owner_canonical_user_id=ALICE_ID,
            title="Live Objective 1",
            desired_outcome=large_outcome,
            status=ObjectiveStatus.ACTIVE,
            success_criteria=[
                ObjectiveSuccessCriterion(
                    criterion_id="sc_1",
                    description="Passes all checks",
                )
            ],
            owner_agent_id=f"manager_scope:{TEAM}:{LEAD_TYPE}",
        )
        _seed_objective(
            ts["objective_repo"],
            objective_id=obj2_id,
            owner_canonical_user_id=ALICE_ID,
            title="Live Objective 2",
            desired_outcome="Abandon and delete test",
            status=ObjectiveStatus.ACTIVE,
            owner_agent_id=f"manager_scope:{TEAM}:{LEAD_TYPE}",
        )
        # Attach an active delegated worker task to obj_1.
        obj_task_id = "task_s8_obj1_worker"
        obj_root_id = "task_s8_obj1_root"
        _seed_live_task(
            ts["custody_repo"],
            task_id=obj_task_id,
            parent_task_id=obj_root_id,
            root_task_id=obj_root_id,
            person_ref=ALICE_REF,
            now=now,
            target_kind="agent",
            target_id=WORKER1_AGENT_ID,
            conversation_id="conv_s8_obj1",
            delivery_ref=ALICE_DELIVERY_REF,
            objective_id=obj1_id,
            claim_by=(WORKER1_AGENT_ID, POOL_TYPE, "worker"),
        )
        _add_tm_task(
            worker_tm,
            obj_task_id,
            parent_task_id=obj_root_id,
            root_task_id=obj_root_id,
            to_routing_path=POOL_TYPE,
        )

        # 1) objectives.list returns both objectives and offloads obj_1 details_file to UA1_BLOBS.
        listed = await _gw_command(
            gw_live,
            "objectives.list",
            {"request_id": new_message_id(), "offset": 0, "limit": 20, "include_closed": True},
            person_ref=ALICE_REF,
        )
        assert listed["outcome"] == "ok"
        by_id = {item["objective_id"]: item for item in listed["objectives"]}
        assert {obj1_id, obj2_id}.issubset(by_id.keys())
        details_blob = by_id[obj1_id].get("details_file")
        assert details_blob is not None
        raw_details = await _readonly_blob_store(gw_conn.nc).get(details_blob)
        assert json.loads(raw_details.decode("utf-8"))["desired_outcome"] == large_outcome

        v1 = by_id[obj1_id]["seen_version"]
        v2 = by_id[obj2_id]["seen_version"]

        # 2) Stale digest refused with changed_since_read.
        stale = await _gw_command(
            gw_live,
            "objectives.pause",
            {"request_id": new_message_id(), "objective_id": obj1_id, "seen_version": "0" * 64},
            person_ref=ALICE_REF,
        )
        assert stale["outcome"] == "changed_since_read"

        # 3) Cross-person Bob refused with exact not_found so ownership never leaks existence.
        bob_pause = await _gw_command(
            gw_live,
            "objectives.pause",
            {"request_id": new_message_id(), "objective_id": obj1_id, "seen_version": v1},
            person_ref=BOB_REF,
        )
        assert bob_pause["outcome"] == "not_found"

        # 4) pause -> resume -> stop (stops active objective worker task via signed task.stop!).
        paused = await _gw_command(
            gw_live,
            "objectives.pause",
            {"request_id": new_message_id(), "objective_id": obj1_id, "seen_version": v1},
            person_ref=ALICE_REF,
        )
        assert paused["outcome"] == "ok" and paused["status"] == "paused"

        resumed = await _gw_command(
            gw_live,
            "objectives.resume",
            {
                "request_id": new_message_id(),
                "objective_id": obj1_id,
                "seen_version": paused["seen_version"],
            },
            person_ref=ALICE_REF,
        )
        assert resumed["outcome"] == "ok" and resumed["status"] == "active"

        stopped = await _gw_command(
            gw_live,
            "objectives.stop",
            {
                "request_id": new_message_id(),
                "objective_id": obj1_id,
                "seen_version": resumed["seen_version"],
                "reason": "Stop live objective 1",
            },
            person_ref=ALICE_REF,
        )
        assert stopped["outcome"] == "ok" and stopped["status"] == "paused"
        await _wait_until(
            lambda: any(s.task_id == obj_task_id for s in worker_stops),
            message="worker received signed task.stop from objectives.stop",
        )

        # 5) abandon -> delete on obj_2.
        abandoned = await _gw_command(
            gw_live,
            "objectives.abandon",
            {"request_id": new_message_id(), "objective_id": obj2_id, "seen_version": v2},
            person_ref=ALICE_REF,
        )
        assert abandoned["outcome"] == "ok" and abandoned["status"] == "abandoned"

        deleted = await _gw_command(
            gw_live,
            "objectives.delete",
            {
                "request_id": new_message_id(),
                "objective_id": obj2_id,
                "seen_version": abandoned["seen_version"],
            },
            person_ref=ALICE_REF,
        )
        assert deleted["outcome"] == "ok" and deleted["status"] == "deleted"

        await admin.nc.flush()
        assert op_spy == []


# ---------------------------------------------------------------------------
# A7 Scenario 5: people.set_standing (admin-only, stops running work, transfers schedules, idempotent)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_step8_people_set_standing_stops_work_transfers_schedules_and_is_idempotent(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A7(5): people.set_standing enforces admin role, stops departed worker task, and moves team schedules."""

    now = utc_now()
    trust_env = _issue_live_trust(tmp_path, now)
    storage = StorageSettings(
        backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "step8_s5.db"))
    )
    access_repo = _seed_step8_people(storage, now)
    register_protocol1_stop_executor_hook()

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        gw_conn = await connect(stack, isolated_broker, "gateway")
        worker_conn = await connect(stack, isolated_broker, "worker")
        services_conn = await connect(stack, isolated_broker, "services")
        await _provision_step7b_topology(
            admin, agents=(LEAD_AGENT_ID, WORKER1_AGENT_ID), with_blobs=True
        )
        op_spy = await _install_operational_spy(stack, admin.nc)

        gw_trust = trust_env["make_store"]("gw")
        worker_trust = trust_env["make_store"]("worker1")
        ts_trust = trust_env["make_store"]("ts")
        stack.enter_context(
            use_process_verifier(
                AuthorityTokenVerifier(trust=lambda: ts_trust.store, people=access_repo)
            )
        )

        gw_live = LiveHost(gw_conn.nc, trust_env["gw_id"], gw_trust, clock=utc_now)
        worker_live = LiveHost(worker_conn.nc, trust_env["worker1_id"], worker_trust, clock=utc_now)
        ts_live = LiveHost(services_conn.nc, trust_env["ts_id"], ts_trust, clock=utc_now)

        ts = _start_step8_team_services(
            tmp_path=tmp_path,
            services_nc=services_conn.nc,
            ts_live=ts_live,
            ts_id=trust_env["ts_id"],
            ts_trust=ts_trust,
            storage=storage,
            with_blobs=True,
        )
        router, side_by_side = _make_svc_router(ts["families"])
        receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1")
        svc_sub = await ts_live.serve("svc.team", receiver, router, side_by_side_kinds=side_by_side)
        stack.push_async_callback(svc_sub.unsubscribe)
        await services_conn.nc.flush()
        await _run_in_stack(stack, ts["inbox"].run)

        # Worker holding an active task for Alice.
        worker_tm = _make_task_manager(tmp_path, "s5_worker_tm", WORKER1_AGENT_ID, POOL_TYPE)
        worker_stops: list[DecodedTaskStop] = []
        worker_coord = Protocol1CustodyCoordinator(
            agent_id=WORKER1_AGENT_ID,
            task_manager=worker_tm,
            on_timeout_handback=_noop_timeout_handback,
            ack_wait_seconds=15.0,
        )
        worker_control = Protocol1ControlCoordinator(
            agent_id=WORKER1_AGENT_ID,
            task_lock_registry=worker_coord.task_lock_registry,
        )
        worker_stub = _make_worker_stub(
            agent_id=WORKER1_AGENT_ID,
            agent_type=POOL_TYPE,
            is_team_lead=False,
            tm=worker_tm,
            coord=worker_coord,
            control=worker_control,
            custody_repo=ts["custody_repo"],
            logger_name="test.live.step8.s5.worker",
        )

        await _start_agent_bridge(
            stack,
            tmp_path=tmp_path,
            tag="stop_worker",
            nc=worker_conn.nc,
            live=worker_live,
            identity=trust_env["worker1_id"],
            agent_id=WORKER1_AGENT_ID,
            agent_role="worker",
            tm=worker_tm,
            access_repo=access_repo,
            custody_repo=ts["custody_repo"],
            agent_stub=worker_stub,
            coord=worker_coord,
            control=worker_control,
            stops_log=worker_stops,
            inbox_ready=lambda: True,
        )

        alice_task_id = "task_s8_alice_running"
        alice_root_id = "task_s8_alice_root"
        _seed_live_task(
            ts["custody_repo"],
            task_id=alice_task_id,
            parent_task_id=alice_root_id,
            root_task_id=alice_root_id,
            person_ref=ALICE_REF,
            now=now,
            target_kind="agent",
            target_id=WORKER1_AGENT_ID,
            conversation_id="conv_s8_depart",
            delivery_ref=ALICE_DELIVERY_REF,
            claim_by=(WORKER1_AGENT_ID, POOL_TYPE, "worker"),
        )
        _add_tm_task(
            worker_tm,
            alice_task_id,
            parent_task_id=alice_root_id,
            root_task_id=alice_root_id,
            to_routing_path=POOL_TYPE,
        )

        # Seed a team schedule owned by Alice that must move to an administrator on departure.
        team_sched = _seed_schedule(
            ts["schedule_store"],
            schedule_id="sched_s8_team_rel",
            owner_id=ALICE_ID,
            schedule_name="heartbeat:team_release_check",
            management_class=ScheduleManagementClass.SYSTEM,
            system_kind=SystemScheduleKind.HEARTBEAT_LAUNCHER,
            heartbeat_source_id="hb_src_s8_live",
        )

        # Seed Alice's personal workspace file (checking inode preservation on move),
        # personal memory, conversation turn, and owned UA1_BLOBS object while Alice is ACTIVE!
        from access_control.held_person_folders import restore_folder
        from custom_transport.protocol1.blobs import BlobDeleted
        from storage.pinned_memory_repository import create_pinned_memory_repository
        from tests.memory_support import SYSTEM_MEMORY_WRITER
        from ua_kernel.instance_layout import person_folder_name

        alice_ws = ts["layout"].person_dir(ALICE_ID)
        alice_ws.mkdir(parents=True, exist_ok=True)
        alice_file = alice_ws / "private_notes.txt"
        alice_file.write_text("alice personal workspace note", encoding="utf-8")
        original_inode = alice_file.stat().st_ino

        mem_repo = create_pinned_memory_repository(storage)
        mem_repo.create_usermem(
            canonical_user_id=ALICE_ID,
            fact_text="Prefers concise updates",
            capacity=100,
            tags=["preference"],
            writer=SYSTEM_MEMORY_WRITER,
        )
        assert len(mem_repo.list_usermem(canonical_user_id=ALICE_ID)) == 1

        ts["conversations"].ensure_thread(
            conversation_id="conv_alice_held_live",
            team_id=TEAM,
            owner_agent_id=f"manager_scope:{TEAM}:{LEAD_TYPE}",
            owner_agent_name=LEAD_TYPE,
            requester_name="Alice",
            requester_id=ALICE_ID,
            root_task_id="task_conv_alice_live",
            owner_canonical_user_id=ALICE_ID,
        )
        ts["conversations"].append_turn(
            conversation_id="conv_alice_held_live",
            task_id="task_conv_alice_live",
            followup_to_task_id=None,
            owner_agent_id=f"manager_scope:{TEAM}:{LEAD_TYPE}",
            requester_name="Alice",
            requester_id=ALICE_ID,
            correlation_id="corr_conv_alice_live",
            problem_text="Keep my notes private",
            owner_canonical_user_id=ALICE_ID,
        )
        assert len(ts["conversations"].get_conversation_turns(conversation_id="conv_alice_held_live")) == 1

        gw_blobs = _gateway_blob_store_for(gw_live, gw_conn.nc)
        alice_blob = await gw_blobs.put(
            b"alice owned live blob bytes",
            owner=BlobOwner(request_id="req_alice_blob_s5", person_ref=ALICE_REF),
            media_type="text/plain",
        )
        assert await gw_blobs.get(alice_blob) == b"alice owned live blob bytes"

        # 1) Non-admin caller (Bob) is refused with administrator_required.
        non_admin = await _gw_command(
            gw_live,
            "people.set_standing",
            {
                "request_id": new_message_id(),
                "person": ALICE_REF,
                "expected_standing": "disabled",
            },
            person_ref=BOB_REF,
        )
        assert non_admin["outcome"] == "administrator_required"

        # 2) Update people copy to DISABLED (as GatewayPersonLifecycle does before calling team_services).
        access_repo.record_person(
            TeamPersonV1(
                team_id=TEAM,
                person_id=ALICE_ID,
                person_ref=ALICE_REF,
                roles=(),
                standing=PersonStanding.DISABLED,
                changed_at_utc=now + timedelta(seconds=1),
            )
        )

        # 3) Admin sends people.set_standing -> stops Alice's running worker task and transfers team schedule.
        req_id = new_message_id()
        settled = await _gw_command(
            gw_live,
            "people.set_standing",
            {
                "request_id": req_id,
                "person": ALICE_REF,
                "expected_standing": "disabled",
            },
            person_ref=ADMIN_REF,
        )
        assert settled["outcome"] == "ok"
        assert settled["state"] == "settled"
        assert settled["tasks_stopped"] >= 1
        assert any(
            moved["schedule_id"] == team_sched.schedule_id and moved["new_owner"] == ADMIN_REF
            for moved in settled["team_schedules_moved"]
        )

        await _wait_until(
            lambda: any(s.task_id == alice_task_id for s in worker_stops),
            message="worker received signed task.stop for departed person's running work",
        )
        reloaded_sched = ts["schedule_store"].get_scheduled_message(team_sched.schedule_id)
        assert reloaded_sched is not None
        assert reloaded_sched.payload_meta.gateway_context.canonical_user_id == ADMIN_ID

        # 4) Repeating with the exact same request_id is idempotent (cached reply).
        replay = await _gw_command(
            gw_live,
            "people.set_standing",
            {
                "request_id": req_id,
                "person": ALICE_REF,
                "expected_standing": "disabled",
            },
            person_ref=ADMIN_REF,
        )
        assert replay == settled

        # 5) TST-5: Exercise REMOVED (people.set_standing + team.delete_person_data) -> ACTIVE (restore)
        #    over live operator-mode NATS, verifying inode-preserving folder move, memory/conversation hold+restore, and blob delete!
        removed_at = now + timedelta(seconds=2)
        access_repo.record_person(
            TeamPersonV1(
                team_id=TEAM,
                person_id=ALICE_ID,
                person_ref=ALICE_REF,
                roles=(),
                standing=PersonStanding.REMOVED,
                changed_at_utc=removed_at,
            )
        )
        ts["departure_repo"].record_hold(
            TEAM,
            ALICE_ID,
            at=removed_at,
            hold_until=removed_at + timedelta(days=30),
        )
        removed_reply = await _gw_command(
            gw_live,
            "people.set_standing",
            {
                "request_id": new_message_id(),
                "person": ALICE_REF,
                "expected_standing": "removed",
            },
            person_ref=ADMIN_REF,
        )
        assert removed_reply["outcome"] == "ok"
        assert removed_reply["state"] == "settled"
        assert not alice_ws.exists()
        held_file = ts["layout"].held_people_dir / person_folder_name(ALICE_ID) / "private_notes.txt"
        assert held_file.exists()
        assert held_file.stat().st_ino == original_inode
        assert mem_repo.list_usermem(canonical_user_id=ALICE_ID) == []
        assert ts["conversations"].get_conversation_turns(conversation_id="conv_alice_held_live") == []

        # Alice's owned UA1_BLOBS object was deleted immediately by people.set_standing; repeating
        # team.delete_person_data over live svc.team is idempotent and returns outcome == "ok".
        with pytest.raises(BlobDeleted):
            await gw_blobs.get(alice_blob)
        del_reply = await _gw_command(
            gw_live,
            "team.delete_person_data",
            {"request_id": new_message_id(), "person": ALICE_REF},
            person_ref=ADMIN_REF,
        )
        assert del_reply["outcome"] == "ok"
        assert del_reply["blobs_deleted"] == 0

        # Restore Alice back to ACTIVE: restore folder + mark restored + settle over live NATS.
        restored_at = now + timedelta(seconds=3)
        assert restore_folder(ts["layout"], ALICE_ID) is True
        ts["departure_repo"].mark_restored(TEAM, ALICE_ID, at=restored_at)
        access_repo.record_person(
            TeamPersonV1(
                team_id=TEAM,
                person_id=ALICE_ID,
                person_ref=ALICE_REF,
                roles=("member",),
                standing=PersonStanding.ACTIVE,
                changed_at_utc=restored_at,
            )
        )
        restored_reply = await _gw_command(
            gw_live,
            "people.set_standing",
            {
                "request_id": new_message_id(),
                "person": ALICE_REF,
                "expected_standing": "active",
            },
            person_ref=ADMIN_REF,
        )
        assert restored_reply["outcome"] == "ok"
        assert restored_reply["state"] == "settled"
        assert alice_file.exists()
        assert alice_file.stat().st_ino == original_inode
        assert len(mem_repo.list_usermem(canonical_user_id=ALICE_ID)) == 1
        assert len(ts["conversations"].get_conversation_turns(conversation_id="conv_alice_held_live")) == 1

        await admin.nc.flush()
        assert op_spy == []

"""Live NATS/JetStream checks for AgentStatus presence and operational routing."""

from __future__ import annotations

from types import SimpleNamespace
from tests.memory_support import SYSTEM_MEMORY_WRITER
import asyncio
import contextlib
import sqlite3
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest
from live_nats_client import LiveNatsClient, resolve_live_transport_settings

from assistant_gateway.config import GatewayInstanceConfig
from assistant_gateway.gateway import UserGateway
from assistant_gateway.store import GatewayStateStore
from custom_agents.schedule_store import ScheduleStore
from custom_transport.protocol1.delivery_refs import ensure_delivery_ref_key
from custom_agents.scheduled_runtime import prepare_memory_review_schedule
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.schedule_v1 import (
    ScheduledMessage,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    ScheduleManagementClass,
)
from custom_messages.system_schedules import (
    COREMEM_AUDIT_SCHEDULE_NAME_PREFIX,
)
from custom_transport.base import SubscriptionDelivery
from custom_transport.subjects import NatsSubjectMapper
from id_generation import new_id
from runtime_settings.projection import _project_transport
from runtime_settings.transport import TransportSettings
from tests.broker_access_support import signed_task_token

pytestmark = [
    pytest.mark.integration,
    pytest.mark.live,
    pytest.mark.nats,
]

@pytest.fixture
def live_transport() -> TransportSettings:
    # Resolve once per test. Every client, agent, and gateway receives this value.
    return resolve_live_transport_settings()


async def _wait_for_agent_connected(agent, *, timeout: float = 10.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if getattr(agent, "_worker_ready", False):
            return
        await asyncio.sleep(0.05)
    raise AssertionError("Agent did not finish NATS operational setup in time.")


@pytest.mark.asyncio
async def test_local_memory_schedule_does_not_publish_to_remote_memreview_queue(tmp_path, live_transport):
    from functools import partial

    from custom_agents.strands_agent import UniversalAgent
    from custom_messages.contracts.routing_v1 import GatewayContext
    from custom_messages.enums import ScheduleManagementClass

    team_id = new_id("memrev")
    memreview_route = f"{team_id}_MemReviewAgent"
    agent_task = None

    async with LiveNatsClient(team_id, transport=live_transport) as client:
        memreview_queue = asyncio.Queue()

        async def memreview_handler(delivery) -> None:
            await memreview_queue.put(delivery.envelope)
            await delivery.ack()

        mapper = NatsSubjectMapper(
            team_id=team_id,
            subject_prefix=live_transport.subject_prefix,
            named_agent_type_queue_map={"MemReviewAgent": memreview_route},
        )
        await client.adapter.subscribe_subject(
            name="memory-review-schedule-dispatch-probe",
            subject=mapper.named_type_work_subject("MemReviewAgent"),
            handler=memreview_handler,
            delivery=SubscriptionDelivery.CORE,
            logical_route=memreview_route,
        )
        try:
            with patch("custom_agents.strands_agent.Agent") as mock_agent_class:
                mock_agent_class.return_value = MagicMock()
                with patch(
                    "custom_agents.strands_agent.UniversalAgent._configure_model",
                    return_value=MagicMock(),
                ):
                    agent = UniversalAgent(
                        **_project_transport(transport_cfg=live_transport.model_dump()),
                        role="Live Memory Review Manager",
                        tools=[],
                        team_id=team_id,
                        named_agent_type="MemReviewAgent",
                        is_team_lead=False,
                        authorization_config={"enabled": False},
                        skills_enabled=False,
                        task_manager=TaskManager(
                            db_path=str(tmp_path / "memory_review_transport.db")
                        ),
                        memory_config={"review": {"enabled": True}},
                    )
                    agent_task = asyncio.create_task(agent.connect())
                    ready = asyncio.create_task(_wait_for_agent_connected(agent))
                    done, _ = await asyncio.wait((ready, agent_task), return_when=asyncio.FIRST_COMPLETED)
                    if agent_task in done:
                        ready.cancel()
                        await agent_task
                    await ready
                    agent._pinned_memory_repository.create_coremem(
                        writer=SYSTEM_MEMORY_WRITER,
                        team_id=team_id,
                        fact_text="Local memory review schedules run on MemReviewAgent.",
                        capacity=10,
                    )

                    accepted = await agent.task_manager.operations_runtime.run(
                        partial(prepare_memory_review_schedule, agent),
                        "mem_rev_core_live",
                        ScheduledMessage(
                            schedule_id="mem_rev_core_live",
                            schedule_name=f"{COREMEM_AUDIT_SCHEDULE_NAME_PREFIX}live",
                            management_class=ScheduleManagementClass.SYSTEM,
                            claim_named_agent_type="MemReviewAgent",
                            payload_meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id="owner")),
                            payload=Task(
                                task_type=MessageMetaType.REQUEST,
                                problem_statement="maintenance",
                            ),
                            interval_ms=1000,
                        ),
                    )

                    assert "Review kind: coremem_audit" in accepted.payload.problem_statement
                    assert agent._memory_review_store.list_review_jobs(pending_only=True)
                    with pytest.raises(asyncio.TimeoutError):
                        await asyncio.wait_for(memreview_queue.get(), timeout=0.25)
        finally:
            if agent_task is not None:
                agent.set_exit_flag()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(agent_task, timeout=10)


@pytest.mark.asyncio
async def test_live_gateway_manager_controls_use_nats_and_separate_storage(tmp_path, live_transport, monkeypatch):
    from tests.broker_access_support import forget_task_context_keys, use_gateway_key

    # The manager acts only for the person the gateway signed onto each command.
    use_gateway_key(monkeypatch)
    team_id = new_id("dec")
    try:
        await _gateway_manager_controls_over_nats(tmp_path, live_transport, team_id)
    finally:
        forget_task_context_keys()


async def _gateway_manager_controls_over_nats(tmp_path, live_transport, team_id: str) -> None:
    manager_id = new_id("manager")
    gateway_db = tmp_path / "gateway.db"
    manager_db = tmp_path / "manager.db"
    config = GatewayInstanceConfig.create(
        instance_name="live_decoupled",
        instance_root=str(tmp_path / "instance"),
        team_id=team_id,
        timezone="America/Chicago",
        display_name="Live Admin",
        manager_agent_id=manager_id,
        manager_storage_sqlite_path=str(manager_db),
        state_storage_sqlite_path=str(gateway_db),
        named_agent_type="TeamArchitect",
    )
    config.transport = live_transport.model_copy(deep=True)
    # Serve team_services over live NATS svc.team (TaskOperations + memory/schedule families)
    # on manager_db so gateway commands genuinely traverse NATS while the manager work consumer is blocked.
    from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
    from custom_transport.protocol1.delivery_refs import DeliveryRefs
    from custom_transport.protocol1.live import utc_now
    from storage.access_repository import AccessRepository
    from team_services.process import team_operations
    from tests.broker_access_support import bind_gateway_test_signer, broker_people_store
    from tests.live_protocol1_work_support import (
        delete_live_protocol1_streams,
        ensure_live_protocol1_streams,
        start_live_gateway_protocol1_work,
        start_live_team_services_custody,
    )

    ensure_delivery_ref_key(config.layout)
    delivery_refs = DeliveryRefs.load(config.layout, team_id)

    class _LiveTeamServicesProxy:
        def __init__(self) -> None:
            self.target = None

        async def command(self, kind: str, body: dict, *, person_ref: str, request_id: str) -> dict:
            assert self.target is not None, "live svc.team client not attached yet"
            return await self.target.command(
                kind, body, person_ref=person_ref, request_id=request_id
            )

    live_proxy = _LiveTeamServicesProxy()
    gateway = UserGateway(
        config,
        output_sink=None,
        state_store=GatewayStateStore(str(gateway_db)),
        team_services=live_proxy,
    )
    bind_gateway_test_signer(gateway)
    session = gateway.application.resolve_session(
        session_key=config.user.default_session_key
    )
    session_ref = delivery_refs.ref(session.session_key)
    ScheduleStore(storage_settings=config.manager_storage_settings).add(ScheduledMessage(
        schedule_id="sched_live_decoupled",
        management_class=ScheduleManagementClass.USER,
        claim_team_id=team_id,
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Check the vehicle listings."),
        payload_meta=MessageMeta(gateway_context=GatewayContext(
            canonical_user_id=config.user.canonical_user_id, delivery_ref=session_ref)),
        interval_ms=3_600_000,
    ))
    root_task = Task(
        task_id="task_live_decoupled",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Compare several vehicles.",
        task_state=[
            (ProgressState.IN_PROGRESS, datetime.now(timezone.utc).isoformat())
        ],
    )
    from datetime import timedelta
    from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository

    now_utc = datetime.now(timezone.utc)
    person_rec = broker_people_store().register(
        team_id, config.user.canonical_user_id, roles=("owner", "admin")
    )
    person_ref = person_rec.person_ref
    AccessRepository(config.manager_storage_settings).record_person(
        TeamPersonV1(
            team_id=team_id,
            person_id=config.user.canonical_user_id,
            person_ref=person_ref,
            standing=PersonStanding.ACTIVE,
            roles=("owner", "admin"),
            changed_at_utc=now_utc,
        )
    )
    custody_repo = TeamCustodyRepository(config.manager_storage_settings)
    custody_repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=team_id,
            task_id=root_task.task_id,
            root_task_id=root_task.task_id,
            parent_task_id=None,
            request_id="req_live_decoupled",
            task_number=1,
            origin="person_request",
            requester_id="web",
            requester_target="edge",
            target_kind="agent",
            target_id=manager_id,
            dispatch_message_id="msg_live_decoupled_req",
            authority_token=None,
            person_ref=person_ref,
            schedule_id=None,
            objective_id=None,
            copy_expires_at=None,
            now=now_utc,
            delivery_ref=session_ref,
            conversation_id=session.conversation_id,
        )
    )
    claim_res = custody_repo.process_claim(
        team_id=team_id,
        task_id=root_task.task_id,
        claimant_agent_id=manager_id,
        claimant_runtime_id="rt_live_manager",
        claimant_agent_type="TeamArchitect",
        claimant_roles=frozenset({"lead"}),
        claimant_agent_types=frozenset({"TeamArchitect"}),
        claimant_session_role="lead",
        custody_window={
            "started_at": now_utc.isoformat(),
            "expires_at": (now_utc + timedelta(minutes=5)).isoformat(),
        },
        now=now_utc,
    )
    custody_repo.record_task_progress_or_account_copy(
        team_id=team_id,
        task_id=root_task.task_id,
        sender_agent_id=manager_id,
        custody_token=claim_res.record.custody_token if claim_res.record is not None else 1,
        progress_state="working",
        now=now_utc,
    )

    async with LiveNatsClient(team_id, transport=live_transport) as manager_client:
        js = manager_client.adapter._js
        created_streams = await ensure_live_protocol1_streams(js, team_id, agent_ids=[manager_id])
        stand_in_host = SimpleNamespace(live=None, records=None, nc=None, refresh_trust=None)
        extra_families = [
            f
            for f in team_operations(config, utc_now, host=stand_in_host)  # type: ignore[arg-type]
            if not any(k.startswith("tasks.") for k in f.handlers)
        ]
        custody = await start_live_team_services_custody(
            js=js,
            team_id=team_id,
            storage_settings=config.manager_storage_settings,
            extra_families=extra_families,
        )
        work_started = asyncio.Event()
        release_work = asyncio.Event()

        async def manager_work_handler(delivery) -> None:
            if not isinstance(delivery.envelope.msg_content, (Task, ScheduledMessage)):
                await delivery.ack()
                return
            work_started.set()
            try:
                await release_work.wait()
            finally:
                await delivery.ack()

        await manager_client.adapter.subscribe_route(
            name="live-decoupled-manager-work",
            routing_key=manager_id,
            handler=manager_work_handler,
            durable_name=manager_client.mapper.durable_name(f"manager_{manager_id}"),
        )

        gw_p1 = None
        try:
            await gateway.connect(start_services=False)
            gw_p1 = await start_live_gateway_protocol1_work(gateway, js=js, edge_id="web")
            live_proxy.target = gateway._team_commands._team_services
            blocking_task = MessageEnvelope(
                msg_content=ScheduledMessage(
                    schedule_id="sched_live_blocking",
                    payload=Task(
                        task_id="task_live_blocking",
                        task_type=MessageMetaType.REQUEST,
                        problem_statement="Hold the manager work consumer open.",
                    ),
                ),
                msg_header=MessageHeader(
                    from_agent_id="live_test_gateway",
                    to_routing_path=manager_id,
                    response_routing_key=config.manager.response_queue_name,
                ),
                msg_meta=MessageMeta(
                    msg_correlation_id="corr_live_blocking",
                    conversation_id=session.conversation_id,
                    gateway_context=GatewayContext(
                        canonical_user_id=config.user.canonical_user_id,
                        delivery_ref=session_ref,
                        task_context=signed_task_token(
                            config.user.canonical_user_id, team_id=team_id, roles=("admin",),
                        ),
                    ),
                ),
            )
            await manager_client.publish(manager_id, blocking_task, durable=True)
            await asyncio.wait_for(work_started.wait(), timeout=5)

            status = await gateway.application.request_task_progress_status(
                session_key=session.session_key
            )
            assert status.message_type == "task_progress_status"
            assert status.task_id == root_task.task_id
            assert "Task status: in progress" in status.text

            saved = await gateway.application.execute_interactive_command(
                raw_text=(
                    '/usermem add "NATS keeps gateway and manager storage independent."'
                ),
                current_session_key=session.session_key,
                channel_name=None,
                user_id=None,
                chat_id=None,
            )
            assert saved.handled is True
            assert "User memory saved" in str(saved.text or "")
            listed = await gateway.application.execute_interactive_command(
                raw_text="/usermem list",
                current_session_key=session.session_key,
                channel_name=None,
                user_id=None,
                chat_id=None,
            )
            assert listed.handled is True
            assert "NATS keeps gateway and manager storage independent." in str(
                listed.text or ""
            )
            listed_jobs = await gateway.application.list_scheduled_jobs(session_key=session.session_key)
            assert [(job.scheduled_job_id, job.task_summary) for job in listed_jobs] == [
                ("sched_live_decoupled", "Check the vehicle listings.")
            ]
        finally:
            release_work.set()
            if gw_p1 is not None:
                await gw_p1.stop()
            await custody.stop()
            await gateway.close()
            await delete_live_protocol1_streams(js, created_streams)

    with sqlite3.connect(manager_db) as connection:
        manager_tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
    with sqlite3.connect(gateway_db) as connection:
        gateway_tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
    assert "pinned_memory_facts_active" in manager_tables
    assert "scheduled_messages" in manager_tables
    assert "gateway_sessions" in gateway_tables
    assert "pinned_memory_facts_active" not in gateway_tables
    assert "scheduled_messages" not in gateway_tables

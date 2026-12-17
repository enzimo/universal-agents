"""A worker keeps answering while an interrupt resume delivered over live NATS holds its turn (nats-server 2.15.3).

A person's answer reaches ``team_services`` as ``tasks.steer`` over ``svc.team``, which delivers
a signed protocol 1 ``task.steer`` over JetStream ``work.control.<worker>`` to the worker's
``AgentProtocol1WorkBridge`` -> ``Protocol1ControlCoordinator.handle_task_steer`` ->
``apply_person_task_steer``. Resuming the interrupted turn must not block either the worker's
live protocol 1 address (``task.probe`` from the requester) or ``svc.team`` (gateway ``tasks.probe``).
"""

import asyncio
from contextlib import AsyncExitStack, suppress
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from ua_kernel.person_roles import PERSON_ROLE_MEMBER
from runtime_settings.instance_config import GatewayInstanceConfig
from assistant_gateway.message_host import gateway_profile
from custom_agents import agent_requests
from custom_agents.agent_host import (
    LEAD_HOST_RUNTIME,
    AgentProcessHost,
    definition_sha256,
    lead_host_profile,
    startup_agent_host_profile,
)
from custom_agents.live_controls import LIVE_CONTROL_HANDLERS
from custom_agents.protocol1_control_work import DecodedTaskSteer, Protocol1ControlCoordinator
from custom_agents.protocol1_work import create_agent_protocol1_work_bridge
from custom_agents.requester_waits import INTERRUPT_REQUEST_EVENT, INTERRUPT_WAITS_ON_REQUESTER_KEY
from custom_agents.task_steering_runtime import register_protocol1_steering_hooks
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskSteeringInterruptRecord
from custom_messages.enums import MessageMetaType, ProgressState, TaskHistoryImportance, TaskHistoryType
from custom_transport.protocol1.authority_tokens import command_token
from custom_transport.protocol1.contract_files import transport as contract_transport
from custom_transport.protocol1.host_runtime import MessageHost
from custom_transport.protocol1.ids import new_message_id
from installation_authority.queues import QueueTopology
from installation_authority.service import AUTHORITY_RUNTIME
from ua_kernel.instance_layout import InstanceLayout
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus
from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository
from team_services.process import (
    serve_team,
    team_operations,
)
from team_services.profile import team_services_profile
from custom_transport.protocol1.host_runtime import TEAM_SERVICES_RUNTIME
from tests.test_live_team_services import (
    DEFAULT_PARTITION_COUNT,
    TEAM,
    TEST_QUEUE_LIMITS,
    audience,
    broker,  # noqa: F401 - broker is a fixture
    connect,
    host,
    installation,
    until_team_services_serve,
)
from tests.test_turn_action_outbox import _make_agent, _make_task_manager
from custom_agents import subtask_watchdog_runtime

pytestmark = [pytest.mark.integration, pytest.mark.live, pytest.mark.nats]

WORKER_RUNTIME = "agent-WebResearchAgent"
DEFINITION = definition_sha256("ab" * 32)
ALICE_ID = "usr_alice_interrupt"
ALICE_REF = "p-aliceinterrupt00000001"


async def _until(condition, timeout: float = 20.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not condition():
        if loop.time() > deadline:
            raise AssertionError("timed out")
        await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_status_reply_while_approval_resumes_a_long_turn(
    broker: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811 - the shared live NATS fixture
) -> None:
    layout = InstanceLayout.at(tmp_path / "instance")
    config = GatewayInstanceConfig.create(
        instance_name="live_interrupt_probe",
        instance_root=str(layout.root),
        team_id=TEAM,
        timezone="UTC",
        manager_agent_id="lead_1",
        manager_storage_sqlite_path=str(tmp_path / "team.db"),
        state_storage_sqlite_path=str(tmp_path / "gateway.db"),
        named_agent_type="TeamArchitect",
        heartbeat_enabled=False,
    )
    register_protocol1_steering_hooks()
    now_utc = datetime.now(timezone.utc)
    access_repo = AccessRepository(config.manager_storage_settings)
    access_repo.record_person(
        TeamPersonV1(
            team_id=TEAM,
            person_id=ALICE_ID,
            person_ref=ALICE_REF,
            standing=PersonStanding.ACTIVE,
            roles=(PERSON_ROLE_MEMBER,),
            changed_at_utc=now_utc,
        )
    )
    custody_repo = TeamCustodyRepository(config.manager_storage_settings)

    lead_profile = lead_host_profile(TEAM, ("TeamArchitect", "WebResearchAgent"), 2)
    worker_profile = startup_agent_host_profile(TEAM, WORKER_RUNTIME, "WebResearchAgent")
    gw_profile = gateway_profile(TEAM)
    release, entered = asyncio.Event(), asyncio.Event()
    stop = asyncio.Event()
    bridge_stop = asyncio.Event()
    bridge_task: asyncio.Task[None] | None = None
    async with AsyncExitStack() as stack:
        await installation(
            stack, broker, layout, team_services_profile(TEAM), lead_profile, worker_profile, gw_profile
        )
        services_nc = await connect(stack, broker, TEAM_SERVICES_RUNTIME)
        services_host = MessageHost(layout, team_services_profile(TEAM), services_nc)
        serving = asyncio.create_task(
            serve_team(
                services_host,
                TEAM,
                stop,
                team_operations(
                    config,
                    services_host.clock,
                    js=services_nc.jetstream(),
                    host=services_host,
                ),
                credentials_enforced=False,
            )
        )
        requester_host = AgentProcessHost(layout, lead_profile, TEAM, handlers=dict(LIVE_CONTROL_HANDLERS))
        worker_host = AgentProcessHost(layout, worker_profile, TEAM, handlers=dict(LIVE_CONTROL_HANDLERS))
        req_nc = await connect(stack, broker, LEAD_HOST_RUNTIME)
        wrk_nc = await connect(stack, broker, WORKER_RUNTIME)
        requester_host.ensure_started(req_nc)
        worker_host.ensure_started(wrk_nc)
        gw_host = await host(stack, broker, layout, gw_profile)
        assert gw_host.live is not None
        await until_team_services_serve(services_host, serving)
        await requester_host.wait_for_usable_partition(timeout=15)
        await worker_host.wait_for_usable_partition(timeout=15)
        req_id = requester_host.draw_agent_id(prefix="req")
        wrk_id = worker_host.draw_agent_id(prefix="wrk")
        requester = _make_agent(tmp_path / "requester", task_manager=_make_task_manager(tmp_path, owner_id=req_id))
        worker = _make_agent(tmp_path / "worker", task_manager=_make_task_manager(tmp_path, owner_id=wrk_id))
        requester.id, worker.id = req_id, wrk_id
        for agent, name, agent_type in ((requester, "requester", "TeamArchitect"), (worker, "worker", "WebResearchAgent")):
            agent.team_id, agent.name, agent.named_agent_type = TEAM, name, agent_type
        requester.subtask_status_probe_timeout_seconds = 2.0
        # The requester's process: ask_agent and team_view go through its host.
        monkeypatch.setattr(agent_requests, "_PROCESS_HOST", requester_host)
        requester_host.attach(requester, agent_type="TeamArchitect", definition=DEFINITION,
                              nc=req_nc, state=("busy", True))
        worker_host.attach(worker, agent_type="WebResearchAgent", definition=DEFINITION,
                           nc=wrk_nc, state=("busy", True))
        await _until(lambda: agent_requests.team_view() is not None
                     and agent_requests.team_view().agent(str(worker.id)) is not None
                     and agent_requests.team_view().agent(str(requester.id)) is not None)

        task = Task(task_id="delegated_task", task_type=MessageMetaType.REQUEST)
        worker.task_manager.add_task(
            task,
            MessageHeader(from_agent_id=requester.id),
            MessageMeta(conversation_id="conv_interrupt_live"),
            owner_person_id=ALICE_ID,
        )
        worker.task_manager.append_history_entry(
            task.task_id,
            "Waiting for requester confirmation.",
            entry_type=TaskHistoryType.QUERY_EVENT,
            importance=TaskHistoryImportance.HIGH,
            details={
                "event": INTERRUPT_REQUEST_EVENT,
                INTERRUPT_WAITS_ON_REQUESTER_KEY: True,
                "steering_id": "ask_live_1",
            },
        )
        worker.task_manager.update_main_task_state(
            task.task_id, ProgressState.WAITING, now_utc.isoformat()
        )
        worker.turn_execution.interrupted_turn_sessions[task.task_id] = SimpleNamespace(
            task_id=task.task_id,
            interrupts=[TaskSteeringInterruptRecord(interrupt_id="approval", name="ask", reason={"q": "proceed?"})],
            steering_id="ask_live_1",
            pending_recovery_directive=None,
        )

        # Seed team_services custody for delegated_task claimed by worker so tasks.steer and tasks.probe route over NATS.
        custody_repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id=task.task_id,
                root_task_id=task.task_id,
                parent_task_id=None,
                request_id="req_interrupt_live",
                task_number=1,
                origin="person_request",
                requester_id="web",
                requester_target="edge",
                target_kind="agent",
                target_id=worker.id,
                dispatch_message_id="msg_interrupt_live",
                authority_token=None,
                person_ref=ALICE_REF,
                schedule_id=None,
                objective_id=None,
                copy_expires_at=None,
                now=now_utc,
                conversation_id="conv_interrupt_live",
            )
        )
        custody_repo.process_claim(
            team_id=TEAM,
            task_id=task.task_id,
            claimant_agent_id=worker.id,
            claimant_runtime_id=WORKER_RUNTIME,
            claimant_agent_type="WebResearchAgent",
            claimant_roles=frozenset({"worker"}),
            claimant_agent_types=frozenset({"WebResearchAgent"}),
            claimant_session_role="worker",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=now_utc,
        )

        async def held_resume(task_id):
            worker.turn_execution.pending_interrupt_responses.pop(task_id, None)
            entered.set()
            await release.wait()

        object.__setattr__(worker, "resume_interrupted_task_turn", held_resume)
        root = Task(task_id="root", task_type=MessageMetaType.REQUEST)
        requester.task_manager.add_task(root, MessageHeader(from_agent_id="gateway"), MessageMeta(),
                                        owner_person_id=ALICE_ID)
        child = requester.task_manager.add_subtask(
            root.task_id, task, MessageHeader(to_routing_path=worker.id),
            MessageMeta(to_agent_name=worker.name, to_named_agent_type=worker.named_agent_type),
        )

        # Ensure worker's control~ and agent~ JetStream consumers exist before starting bridge.
        auth_nc = await connect(stack, broker, AUTHORITY_RUNTIME)
        await QueueTopology(
            auth_nc,
            auth_nc.jetstream(),
            transport=contract_transport(),
            limits=TEST_QUEUE_LIMITS,
            partitions=DEFAULT_PARTITION_COUNT,
        ).ensure_agent_consumers(TEAM, worker.id)

        # Attach a real protocol 1 control consumer on work.control.<worker> over live JetStream!
        worker_control = Protocol1ControlCoordinator(agent_id=worker.id)
        bridge_db = StorageSettings(
            backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "worker_bridge.db"))
        )
        replay_ledger = Protocol1ReplayLedger(bridge_db, receiver_scope=f"agent:{worker.id}")

        async def _on_steer(decoded: DecodedTaskSteer, verified, adm: ReplayAdmission) -> ReplayStatus:
            await worker_control.handle_task_steer(
                decoded,
                verified,
                agent=worker,
                team_custody_repo=custody_repo,
                team_id=TEAM,
                blob_store=None,
            )
            return replay_ledger.record_standalone(adm)

        worker_msg_host = worker_host.host
        assert worker_msg_host is not None and worker_msg_host.live is not None
        worker_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=worker.id,
            outbox_repository=Protocol1DurableOutboxRepository(bridge_db),
            replay_ledger=replay_ledger,
            js=wrk_nc.jetstream(),
            owner_scope=f"host:{TEAM}:{WORKER_RUNTIME}",
            identity_provider=lambda: worker_msg_host.identity,
            on_task_request=lambda _d, adm: asyncio.sleep(0, result=replay_ledger.record_standalone(adm)),
            on_task_steer=_on_steer,
            agent_role="worker",
            inbox_ready=lambda: True,
        )
        worker._protocol1_work_bridge = worker_bridge
        bridge_task = asyncio.create_task(worker_bridge.run(worker_msg_host, bridge_stop))

        try:
            before = await subtask_watchdog_runtime._probe_subtask_task_status(requester, subtask_info=child)
            assert before is not None and before.is_known_task and before.responder_agent_id == worker.id

            # Deliver the person's interrupt answer over live NATS: gateway -> svc.team (tasks.steer)
            # -> JetStream work.control.<worker> (task.steer) -> worker_bridge -> held_resume!
            steer_req_id = new_message_id()
            steer_tok = command_token(
                gw_host.identity,
                team=TEAM,
                command_id=steer_req_id,
                person_ref=ALICE_REF,
                issued=gw_host.clock(),
            )
            steer_reply = await gw_host.live.request(
                "tasks.steer",
                {
                    "steer_id": steer_req_id,
                    "task_id": task.task_id,
                    "text": "approved",
                },
                audience(gw_host),
                team=TEAM,
                authority=steer_tok,
            )
            assert steer_reply.raw["body"]["outcome"] == "ok"
            assert steer_reply.raw["body"]["state"] == "accepted"

            await asyncio.wait_for(entered.wait(), 10)

            # While held_resume holds the resumed turn open, BOTH the requester's protocol 1 task.probe
            # on the worker's live address AND the gateway's tasks.probe over svc.team still succeed!
            after = await subtask_watchdog_runtime._probe_subtask_task_status(requester, subtask_info=child)
            assert after is not None, "Approval resume blocked the worker's task probes"
            assert after.is_known_task and after.responder_agent_id == worker.id

            probe_req_id = new_message_id()
            probe_tok = command_token(
                gw_host.identity,
                team=TEAM,
                command_id=probe_req_id,
                person_ref=ALICE_REF,
                issued=gw_host.clock(),
            )
            gw_probe = await gw_host.live.request(
                "tasks.probe",
                {"request_id": probe_req_id, "task_id": task.task_id},
                audience(gw_host),
                team=TEAM,
                authority=probe_tok,
            )
            assert gw_probe.raw["body"]["outcome"] == "ok"
            assert gw_probe.raw["body"]["known"] is True
        finally:
            release.set()
            bridge_stop.set()
            if bridge_task is not None:
                with suppress(asyncio.CancelledError):
                    await asyncio.wait_for(bridge_task, timeout=10)
            continuation = worker.pending_work.task
            if continuation is not None:
                await asyncio.wait_for(asyncio.gather(continuation, return_exceptions=True), 5)
            await worker_host.stop()
            await requester_host.stop()
            stop.set()
            await asyncio.wait_for(serving, timeout=10)

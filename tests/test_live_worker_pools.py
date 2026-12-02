"""Worker pools on a real NATS server with fake models (ADR-019).

Reproduces the 2026-10-04 findings and proves the fix: delegated tasks wait in
their worker type's shared queue, a worker takes one only when free, nothing
fails while it waits, tasks spread over free workers, the requester records
which worker holds each task, and the worker pool controller starts workers
from the queue's real state.
"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
import logging
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from custom_agents.delegated_work_runtime import delegated_tasks
from custom_agents.team_directory import NAMED_AGENT_START_SECONDS, live_agent_status
from custom_agents.task_operation_runtime import TaskOperationRuntime
from custom_agents.structured_llm_messages import (
    DelegateTaskAction,
    StructuredAgentTurnDecision,
    StructuredTaskPayload,
)
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.schedule_worker_v1 import AgentLaunchResultV1
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
from custom_transport.base import TransportPublishOptions
from custom_transport.nats_adapter import NatsTransportAdapter
from custom_transport.subjects import NatsSubjectMapper
from id_generation import new_id
from tests.protocol1_team_support import protocol1_team
from live_nats_client import nats_transport_config_from_env
from runtime_settings.schedule_workers import ScheduleWorkersConfig
from runtime_settings.worker_pools import WorkerPoolsConfig
from storage import resolve_storage_settings
from test_live_multi_agent_state_boundaries import (
    DelayedFakeStrandsAgent,
    FakeStrandsAgent,
    _agent,
    _connect_nats,
    _publish_envelope,
    _start_agent,
    _stop_agents,
    _task_response,
    _wait_for,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.integration, pytest.mark.live, pytest.mark.nats]

WORKER_TYPE = "ResearchComparisonAgent"
WORKER_SECONDS = 2.0


def _fan_out(count: int, *, check_back: float | None = None) -> StructuredAgentTurnDecision:
    return StructuredAgentTurnDecision(
        actions=[
            DelegateTaskAction(
                task=StructuredTaskPayload(
                    task_type=MessageMetaType.REQUEST,
                    problem_statement=f"Research topic number {index}.",
                ),
                target_named_agent_type=WORKER_TYPE,
                check_back_after_minutes=check_back,
            )
            for index in range(1, count + 1)
        ]
    )


def _user_request(root_task_id: str, manager_id: str, reply_route: str) -> MessageEnvelope:
    return MessageEnvelope(
        msg_content=Task(
            task_id=root_task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Research several topics in parallel.",
        ),
        msg_header=MessageHeader(
            from_agent_id="live-test-user",
            to_routing_path=manager_id,
            response_routing_key=reply_route,
        ),
        msg_meta=MessageMeta(
            from_agent_name="live-test-user",
            requester_type=RequesterType.AGENT_REQUESTER,
            is_response_requested=True,
            msg_correlation_id=f"corr_{root_task_id}",
            conversation_id=f"conversation_{root_task_id}",
            request_timezone="America/Chicago",
            gateway_context=GatewayContext(
                gateway_instance_name="live-test",
                delivery_ref="dr_" + "P" * 43,
                canonical_user_id="usr_live_test_user",
                delivery_mode="interactive",
            ),
        ),
    )


async def _run_fan_out(worker_count: int, task_count: int):
    """Delegate ``task_count`` tasks to ``worker_count`` workers; return what happened."""

    team_id = new_id("team_pools")
    root_task_id = new_id("root_pools")
    queue_name = f"{team_id}_{WORKER_TYPE}"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        workspace_dir = tmp_path / "workspace"
        workspace_dir.mkdir()
        manager_llm = FakeStrandsAgent(_fan_out(task_count), _task_response("LEAD_FINAL"))
        worker_llms = [
            DelayedFakeStrandsAgent(
                WORKER_SECONDS, *[_task_response(f"WORKER{w}_RESULT_{i}") for i in range(task_count)]
            )
            for w in range(worker_count)
        ]
        with (
            patch("custom_agents.strands_agent.Agent", side_effect=[manager_llm, *worker_llms]),
            patch("custom_agents.strands_agent.UniversalAgent._configure_model", return_value=MagicMock()),
        ):
            manager = _agent(
                agent_id=new_id("manager"),
                name="manager",
                team_id=team_id,
                named_agent_type="TeamArchitect",
                db_path=tmp_path / "manager.db",
                workspace_dir=workspace_dir,
                is_lead=True,
            )
            manager.named_agent_type_queue_map.update({WORKER_TYPE: queue_name})
            manager.subtask_status_probe_timeout_seconds = 1.0

            def refuse_creation(*_args, **_kwargs):
                raise AssertionError("delegation must not start workers itself")

            object.__setattr__(manager, "handle_agent_creation_request", refuse_creation)
            workers = []
            for index in range(worker_count):
                worker = _agent(
                    agent_id=new_id(f"research{index}"),
                    name=f"research-{index}",
                    team_id=team_id,
                    named_agent_type=WORKER_TYPE,
                    db_path=tmp_path / f"worker{index}.db",
                    workspace_dir=workspace_dir,
                )
                worker.named_agent_type_queue_map.update({WORKER_TYPE: queue_name})
                workers.append(worker)
            agent_tasks = []
            connection = await _connect_nats(team_id)
            try:
                channel = await connection.channel()
                user_queue = await channel.declare_queue(new_id("usr_pools"), durable=False, auto_delete=True)
                for worker in workers:
                    agent_tasks.append((worker, await _start_agent(worker)))
                agent_tasks.append((manager, await _start_agent(manager)))
                await _publish_envelope(channel, manager.id, _user_request(root_task_id, manager.id, user_queue.name))
                answer = None
                deadline = asyncio.get_running_loop().time() + WORKER_SECONDS * task_count + 30
                while asyncio.get_running_loop().time() < deadline:
                    message = await user_queue.get(timeout=0.5, fail=False)
                    if message is not None and isinstance(message.msg_content, Task):
                        answer = message.msg_content
                        break
                records = delegated_tasks(manager).list_for_root(team_id, root_task_id)
                history = manager.task_manager.get_task_from_db(root_task_id, owner_agent_id=manager.id)
                return SimpleNamespace(
                    answer=answer,
                    records=records,
                    manager_calls=len(manager_llm.invocations),
                    worker_calls=[len(llm.invocations) for llm in worker_llms],
                    history=history,
                )
            finally:
                await _stop_agents(agent_tasks)
                await connection.close()


async def test_live_three_tasks_on_one_busy_worker_all_finish_without_false_failures() -> None:
    result = await _run_fan_out(worker_count=1, task_count=3)
    assert result.answer is not None and result.answer.answer == "LEAD_FINAL"
    assert not result.answer.errors
    assert [record.status for record in result.records] == ["finished"] * 3
    assert result.worker_calls == [3]
    # The lead's model ran twice: to delegate, then once with every result.
    assert result.manager_calls == 2


async def test_live_tasks_spread_over_free_workers() -> None:
    result = await _run_fan_out(worker_count=3, task_count=6)
    assert result.answer is not None and not result.answer.errors
    assert sorted(result.worker_calls) == [2, 2, 2]
    assert {record.status for record in result.records} == {"finished"}
    holders = {record.holder_agent_id for record in result.records}
    assert len(holders) == 3
    assert result.manager_calls == 2


# -- the controller against a real queue -------------------------------------------


class _LocalRuntime:
    def __init__(self, agent_types):
        # A list, so a test can add a type while the team runs.
        self.types = list(agent_types)
        self.workers: list = []
        self.drained: list[str] = []

    def agent_types(self):
        return tuple(self.types)

    def local_workers(self, team_id):
        return tuple(self.workers)

    def drain_worker(self, agent_id):
        self.drained.append(agent_id)
        return True


async def test_live_a_started_worker_leaves_no_consumers_and_a_configured_agent_keeps_its_mailbox(tmp_path) -> None:
    """A started worker's mailbox and control consumer end with its process.

    2026-11-19: a worker started from a start record arrives with its id set
    (``spawn_agent``), and that alone made its consumers lasting, so every
    start left two on the work stream until NATS refused new ones at 1,000.
    An agent whose id comes from configuration keeps its lasting mailbox.
    """

    from custom_agents.agent_instantiation_service import PROCESS_HOST_ID
    from custom_messages.contracts.schedule_worker_v1 import AgentLaunchState
    from custom_transport.base import AGENT_CONTROL_ROLE, AGENT_DIRECT_ROLE
    from storage.agent_launch_repository import AgentLaunchRepository, LaunchCapacity
    from test_schedule_worker_transactions import make_launch

    team_id = new_id("team_wcons")
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    inspector = NatsTransportAdapter(
        config=nats_transport_config_from_env(), mapper=NatsSubjectMapper(team_id=team_id)
    )
    with (
        patch("custom_agents.strands_agent.Agent", side_effect=[FakeStrandsAgent(), FakeStrandsAgent()]),
        patch("custom_agents.strands_agent.UniversalAgent._configure_model", return_value=MagicMock()),
        # Marking the start ready checks the definition with the team's launcher,
        # which this test does not run; the consumers are made before that.
        patch("custom_agents.agent_instantiation_service.update_runtime_launch", lambda agent, *, state: None),
    ):
        started = _agent(
            agent_id=new_id("agent"), name="started", team_id=team_id, named_agent_type=WORKER_TYPE,
            db_path=tmp_path / "started.db", workspace_dir=workspace_dir,
        )
        repository = AgentLaunchRepository(started.task_manager.storage_settings)
        record, _ = repository.reserve(
            make_launch(agent_id=started.id, team_id=team_id, named_agent_type=WORKER_TYPE,
                        source="pool", host_id=PROCESS_HOST_ID),
            LaunchCapacity.defaults(),
            join=False,
        )
        # What spawn_agent attaches before the worker connects.
        started._worker_launch = repository.update(record, state=AgentLaunchState.STARTING)
        configured = _agent(
            agent_id=new_id("agent"), name="configured", team_id=team_id, named_agent_type=WORKER_TYPE,
            db_path=tmp_path / "configured.db", workspace_dir=workspace_dir,
        )
        agent_tasks = []
        try:
            await inspector.connect(reconcile_topology=True)  # the team lead creates the streams
            agent_tasks = [(agent, await _start_agent(agent)) for agent in (started, configured)]
            scopes = {
                (consumer.owner_agent_id, consumer.consumer_role): consumer.consumer_scope
                for consumer in await inspector.agent_consumers()
            }
            assert scopes == {
                (started.id, AGENT_DIRECT_ROLE): "process",
                (started.id, AGENT_CONTROL_ROLE): "process",
                (configured.id, AGENT_DIRECT_ROLE): "route",
                (configured.id, AGENT_CONTROL_ROLE): "route",
            }
            await _stop_agents(agent_tasks)
            agent_tasks = []
            remaining = {
                (consumer.owner_agent_id, consumer.consumer_role)
                for consumer in await inspector.agent_consumers()
            }
            assert remaining == {(configured.id, AGENT_DIRECT_ROLE), (configured.id, AGENT_CONTROL_ROLE)}
        finally:
            await _stop_agents(agent_tasks)
            await inspector.close()


@pytest.fixture()
def controller_world(tmp_path, monkeypatch):
    team_id = new_id("tpool")
    mapper = NatsSubjectMapper(team_id=team_id, named_agent_type_queue_map={WORKER_TYPE: f"{team_id}_{WORKER_TYPE}"})
    adapter = NatsTransportAdapter(config=nats_transport_config_from_env(), mapper=mapper)
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "ctl.db")}})
    agent = SimpleNamespace(
        id="lead_ctl",
        name="lead",
        team_id=team_id,
        is_team_lead=True,
        # The real lane: it copies every argument and result, so a call that hands it
        # the agent itself fails here as in the runtime (2026-11-20: every pool pass).
        task_manager=SimpleNamespace(storage_settings=storage, operations_runtime=TaskOperationRuntime()),
        _local_team_runtime=_LocalRuntime([WORKER_TYPE, "TeamArchitect"]),
        _pool_wait_started_at={},
        _pool_missing_consumers_in_row={},
        _pool_rate_limited_types=set(),
        _pool_refusals_in_row={},
        _worker_pool_snapshot={},
        _logger=logging.getLogger("controller-test"),
        _ensure_nats_transport_adapter=lambda: adapter,
        # Like the real agent's locks and running tasks: cannot be copied.
        _uncopyable=threading.Lock(),
    )
    settings = WorkerPoolsConfig(scale_up_wait_seconds=0)
    monkeypatch.setattr(
        "custom_agents.worker_pool_settings.current_worker_pool_settings", lambda _agent: settings
    )
    monkeypatch.setattr(
        "custom_agents.agent_instantiation_service.current_worker_limits",
        lambda _agent: ScheduleWorkersConfig(),
    )
    reviews: list = []
    review_details: list = []

    async def record_review(_agent, incident, **kwargs):
        reviews.append((incident.agent_type, incident.kind, kwargs.get("recurring")))
        review_details.append(incident.details)
        return f"review_{len(reviews)}"

    monkeypatch.setattr("custom_agents.worker_pool_reviews.open_review", record_review)
    return SimpleNamespace(
        agent=agent, adapter=adapter, mapper=mapper, reviews=reviews, review_details=review_details,
        settings=settings, storage=storage,
    )


async def _publish_tasks(adapter, mapper, count, agent_type=WORKER_TYPE):
    from custom_messages.contracts.schedule_v1 import ScheduledMessage

    for index in range(count):
        await adapter.publish(
            envelope=MessageEnvelope(
                msg_content=ScheduledMessage(
                    schedule_id=new_id("sched"),
                    payload=Task(
                        task_id=new_id("queued"),
                        task_type=MessageMetaType.REQUEST,
                        problem_statement=f"t{index}",
                    ),
                ),
                msg_header=MessageHeader(from_agent_id="lead_ctl", to_routing_path=f"{mapper.team_id}_{agent_type}"),
                msg_meta=MessageMeta(to_named_agent_type=agent_type),
            ),
            routing_key=f"{mapper.team_id}_{agent_type}",
            options=TransportPublishOptions(durable=True),
        )


async def _ensure_protocol1_pool_queue(
    adapter: NatsTransportAdapter, team_id: str, agent_type: str = WORKER_TYPE
) -> tuple[str, str]:
    """Provision protocol 1 ``UA1_POOL_WORK_<team>`` stream and ``pool~<team>~<agent_type>`` consumer."""
    from nats.js.api import ConsumerConfig, StreamConfig
    from nats.js.errors import NotFoundError

    from custom_messages.wire.queues import pool_consumer, pool_stream_name
    from custom_transport.protocol1.contract_files import transport as contract_transport

    transport = contract_transport()
    stream_name = pool_stream_name(transport, team_id)
    consumer = pool_consumer(transport, team_id, agent_type)
    js = adapter._js
    assert js is not None
    try:
        await js.stream_info(stream_name)
    except NotFoundError:
        await js.add_stream(
            StreamConfig(
                name=stream_name,
                subjects=[f"ua.v1.{team_id}.*.work.pool.*"],
            )
        )
    try:
        await js.consumer_info(stream_name, consumer.name)
    except NotFoundError:
        await js.add_consumer(
            stream_name,
            ConsumerConfig(**consumer.config),
        )
    return stream_name, f"ua.v1.{team_id}.lead_ctl.work.pool.{agent_type}"


async def _publish_protocol1_pool_tasks(
    adapter: NatsTransportAdapter, team_id: str, count: int, agent_type: str = WORKER_TYPE
) -> None:
    """Publish ``count`` protocol 1 pool work messages into ``UA1_POOL_WORK_<team>``."""
    _, subject = await _ensure_protocol1_pool_queue(adapter, team_id, agent_type)
    js = adapter._js
    assert js is not None
    for index in range(count):
        await js.publish(subject, f'{{"task_index":{index}}}'.encode("utf-8"))


async def test_live_controller_starts_workers_from_the_real_queue(controller_world) -> None:
    from custom_agents.worker_pool_controller import WorkerPoolController

    world = controller_world
    await world.adapter.connect(reconcile_topology=True)
    launches: list[str] = []

    def fake_launch(self, agent_type):
        launches.append(agent_type)
        return AgentLaunchResultV1(status="starting", agent_id=new_id("w"), launch_id=new_id("l"), created=True)

    try:
        with patch("custom_agents.worker_pool_controller.WorkerPoolController._launch", fake_launch):
            controller = WorkerPoolController(world.agent)
            # The protocol 1 pool consumer exists before any worker runs, so waiting tasks are counted.
            await _publish_protocol1_pool_tasks(world.adapter, world.mapper.team_id, 3)
            await controller.reconcile()
            assert launches == [WORKER_TYPE]  # no worker yet: one at once
            pool = world.agent._worker_pool_snapshot["pools"][WORKER_TYPE]
            assert pool["tasks_waiting"] == 3

            # One worker runs and none asks: start up to the pool size of 4.
            world.agent._local_team_runtime.workers = [
                SimpleNamespace(self_id="w1", named_agent_type=WORKER_TYPE, draining=False, cooling_down=False, launched=True, idle=False)
            ]
            launches.clear()
            await controller.reconcile()
            assert launches == [WORKER_TYPE] * 3

            # At the pool size with tasks waiting: a capacity review for TeamArchitect.
            world.agent._local_team_runtime.workers = [
                SimpleNamespace(self_id=f"w{i}", named_agent_type=WORKER_TYPE, draining=False, cooling_down=False, launched=True, idle=False)
                for i in range(4)
            ]
            launches.clear()
            await controller.reconcile()
            assert launches == []
            assert (WORKER_TYPE, "capacity", False) in world.reviews
            # The same open problem is not reviewed again before the repeat time.
            await controller.reconcile()
            assert [review for review in world.reviews if review[1] == "capacity" and review[0] == WORKER_TYPE] == [
                (WORKER_TYPE, "capacity", False)
            ]
    finally:
        await world.adapter.close()


async def test_live_workers_that_crash_at_start_are_retried_ever_later_and_reviewed(
    controller_world, monkeypatch, caplog
) -> None:
    """2026-11-19: every worker crashed at start and the controller started one every pass.

    A start counts as successful only once its worker is ready. Each worker
    here ends before that, so its record fails with the reason, and the next
    start waits the retry time, doubling with each failure. One failure opens
    nothing; the second in a row gives TeamArchitect one "cannot start
    workers" review naming the failure, which stays open, reviewed once,
    across the retries. An hourly-limit refusal is logged once and names the
    last failure; a worker that becomes ready ends the problem.
    """

    from custom_agents.agent_instantiation_service import PROCESS_HOST_ID
    from custom_agents.worker_pool_controller import WorkerPoolController
    from custom_agents.worker_pool_limits import worker_pool_repository
    from custom_messages.contracts.schedule_worker_v1 import AgentLaunchState, WORKER_LAUNCH_RATE_LIMIT
    from storage.agent_launch_repository import AgentLaunchRepository, LaunchCapacity
    from test_schedule_worker_transactions import make_launch

    world = controller_world
    # Short waits for the test: 1 s after one failure, 2 s after two or more.
    monkeypatch.setattr("custom_agents.worker_pool_controller.FAILED_START_RETRY_SECONDS", 1.0)
    monkeypatch.setattr("custom_agents.worker_pool_controller.FAILED_START_MAX_RETRY_SECONDS", 2.0)
    repository = AgentLaunchRepository(world.storage)
    crash = "crashed_before_ready: BadRequestError (NATS 10026: maximum consumers limit reached)"
    outcome = {"next": "crash"}
    launches: list[str] = []

    def launch(self, agent_type):
        if outcome["next"] == "rate_limited":
            return AgentLaunchResultV1(status="denied", reason=WORKER_LAUNCH_RATE_LIMIT)
        record, _ = repository.reserve(
            make_launch(team_id=world.mapper.team_id, named_agent_type=agent_type, source="pool",
                        host_id=PROCESS_HOST_ID, agent_id=new_id("agent")),
            LaunchCapacity.defaults(), join=False,
        )
        record = repository.update(record, state=AgentLaunchState.STARTING)
        if outcome["next"] == "crash":
            repository.update(record, state=AgentLaunchState.FAILED, reason=crash)
        else:
            repository.update(record, state=AgentLaunchState.READY, ready_at_utc=datetime.now(timezone.utc))
        launches.append(record.agent_id)
        return AgentLaunchResultV1(status="starting", agent_id=record.agent_id, launch_id=record.launch_id, created=True)

    async def pass_and_count() -> int:
        before = len(launches)
        await controller.reconcile()
        return len(launches) - before

    def start_failed_reviews() -> list:
        return [review for review in world.reviews if review[:2] == (WORKER_TYPE, "start_failed")]

    def start_failed_open() -> bool:
        return (WORKER_TYPE, "start_failed") in {
            (incident.agent_type, incident.kind)
            for incident in worker_pool_repository(world.agent).list_open_incidents(world.mapper.team_id)
        }

    await world.adapter.connect(reconcile_topology=True)
    try:
        with patch("custom_agents.worker_pool_controller.WorkerPoolController._launch", launch):
            controller = WorkerPoolController(world.agent)
            await _publish_protocol1_pool_tasks(world.adapter, world.mapper.team_id, 1)
            assert await pass_and_count() == 1  # no worker: one at once; it crashes
            assert await pass_and_count() == 0  # waits 1 s after one failure
            pool = world.agent._worker_pool_snapshot["pools"][WORKER_TYPE]
            assert pool["failed_starts_in_row"] == 1 and pool["last_start_failure"] == crash
            assert "the next start waits" in pool["decision"]["reason"]
            # One failure only holds the next start: no review, no incident.
            assert start_failed_reviews() == [] and not start_failed_open()

            await asyncio.sleep(1.1)
            assert await pass_and_count() == 1  # tried again; crashes again
            assert await pass_and_count() == 0  # two failures: waits 2 s, and a review opens
            assert start_failed_reviews() == [(WORKER_TYPE, "start_failed", False)]
            assert world.review_details[-1]["start_refused_because"] == crash

            await asyncio.sleep(2.1)
            assert await pass_and_count() == 1  # the retry is accepted, then crashes
            # An accepted start is not a success: the problem stays open, reviewed once.
            assert start_failed_open() and len(start_failed_reviews()) == 1
            await asyncio.sleep(2.1)

            outcome["next"] = "rate_limited"
            with caplog.at_level(logging.INFO):
                assert await pass_and_count() == 0
                assert await pass_and_count() == 0  # still refused, waits ran out: not logged again
            limited = [r for r in caplog.records if "event=worker_pool_start_rate_limited" in r.getMessage()]
            assert len(limited) == 1
            assert "failed_starts_in_row=3" in limited[0].getMessage()
            assert len(start_failed_reviews()) == 1

            outcome["next"] = "ready"
            caplog.clear()
            with caplog.at_level(logging.INFO):
                assert await pass_and_count() == 1
            assert "event=worker_pool_start_rate_limit_ended" in caplog.text
            assert "because=a worker started" in caplog.text
            await controller.reconcile()
            pool = world.agent._worker_pool_snapshot["pools"][WORKER_TYPE]
            assert pool["failed_starts_in_row"] == 0
            assert not start_failed_open()
    finally:
        await world.adapter.close()


async def test_live_controller_drains_workers_above_a_lowered_size(controller_world) -> None:
    from custom_agents.worker_pool_controller import WorkerPoolController
    from custom_agents.worker_pool_limits import set_pool_limit

    world = controller_world
    await world.adapter.connect(reconcile_topology=True)
    try:
        await _ensure_protocol1_pool_queue(world.adapter, world.mapper.team_id, WORKER_TYPE)
        set_pool_limit(
            world.agent,
            scope=WORKER_TYPE,
            max_workers=1,
            until_utc=None,
            reason="the provider allows one at a time",
            settings=world.settings,
            set_by="test",
        )
        world.agent._local_team_runtime.workers = [
            SimpleNamespace(self_id="busy", named_agent_type=WORKER_TYPE, draining=False, cooling_down=False, launched=True, idle=False),
            SimpleNamespace(self_id="idle", named_agent_type=WORKER_TYPE, draining=False, cooling_down=False, launched=True, idle=True),
            SimpleNamespace(self_id="roster", named_agent_type=WORKER_TYPE, draining=False, cooling_down=False, launched=False, idle=True),
        ]
        await WorkerPoolController(world.agent).reconcile()
        # Two above the size; idle first, and never a startup (roster) worker.
        assert world.agent._local_team_runtime.drained == ["idle", "busy"]
    finally:
        await world.adapter.close()


async def test_live_a_queued_task_is_withdrawn_from_the_stream(tmp_path: Path) -> None:
    """Step 7b A1/C19: team_services withdraws an unclaimed pool task on task.stop and answers late claims with custody.moved(withdrawn)."""

    import json

    import nats

    from custom_agents.protocol1_control_work import deterministic_stop_id
    from custom_agents.protocol1_work import create_agent_protocol1_work_bridge
    from custom_messages.wire.queues import agent_consumers
    from custom_transport.protocol1.contract_files import transport as contract_transport
    from custom_transport.protocol1.durable_outbox import jetstream_for_host
    from live_nats_client import nats_connect_options
    from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
    from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayStatus
    from storage.team_custody_repository import STATE_WITHDRAWN, TeamCustodyRepository
    from tests.test_live_agent_controls import DEFINITION, stand_in

    team_id = new_id("tm_wd")
    storage_settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "withdraw.db")}}
    )
    custody_repo = TeamCustodyRepository(storage_settings)

    async with protocol1_team(
        tmp_path,
        team_id,
        ("TeamArchitect", WORKER_TYPE),
        enable_work=True,
        storage_settings=storage_settings,
    ) as host:
        nc = await nats.connect(
            **nats_connect_options(nats_transport_config_from_env()),
            inbox_prefix=f"_INBOX.{host.profile.runtime}".encode(),
            allow_reconnect=False,
        )
        try:
            host.ensure_started(nc)
            await host.wait_for_usable_partition(timeout=15)
            lead_id = host.draw_agent_id(prefix="lead")
            worker_id = host.draw_agent_id(prefix="worker")
            lead = stand_in(lead_id, "TeamLead", "TeamArchitect", is_lead=True)
            worker = stand_in(worker_id, "Worker-1", WORKER_TYPE, is_lead=False)
            host.attach(lead, agent_type="TeamArchitect", definition=DEFINITION, nc=nc, state=("idle", True))
            host.attach(worker, agent_type=WORKER_TYPE, definition=DEFINITION, nc=nc, state=("idle", True))
            await _wait_for(
                lambda: (lead_att := host.agents.get(lead_id)) is not None and lead_att.session is not None
                and (worker_att := host.agents.get(worker_id)) is not None and worker_att.session is not None,
                timeout=15.0,
            )

            lead_bridge = create_agent_protocol1_work_bridge(
                team_id=team_id,
                agent_id=lead_id,
                outbox_repository=Protocol1DurableOutboxRepository(storage_settings),
                replay_ledger=Protocol1ReplayLedger(storage_settings, receiver_scope=f"agent:{team_id}:{lead_id}"),
                js=lambda: jetstream_for_host(host.host.live),
                owner_scope=f"host:{team_id}:{host.profile.runtime}",
                identity_provider=lambda: host.host.live.identity,
                on_task_request=lambda *_args, **_kw: asyncio.sleep(0, result=ReplayStatus.NEW),
                team_custody_repo=custody_repo,
                owns_outbox_drainer=False,
            )
            worker_bridge = create_agent_protocol1_work_bridge(
                team_id=team_id,
                agent_id=worker_id,
                outbox_repository=Protocol1DurableOutboxRepository(storage_settings),
                replay_ledger=Protocol1ReplayLedger(storage_settings, receiver_scope=f"agent:{team_id}:{worker_id}"),
                js=lambda: jetstream_for_host(host.host.live),
                owner_scope=f"host:{team_id}:{host.profile.runtime}",
                identity_provider=lambda: host.host.live.identity,
                on_task_request=lambda *_args, **_kw: asyncio.sleep(0, result=ReplayStatus.NEW),
                team_custody_repo=custody_repo,
                owns_outbox_drainer=False,
            )

            async def _enqueue_pool_task(tid: str) -> None:
                await lead_bridge._outbox.enqueue_and_publish(
                    kind="task.request",
                    team=team_id,
                    body={
                        "task_id": tid,
                        "target": {"kind": "pool", "id": WORKER_TYPE},
                        "work": {
                            "origin": "delegation",
                            "root_task_id": f"root_{tid}",
                            "parent_task_id": f"root_{tid}",
                            "reply_to": {"target": "agent", "id": lead_id},
                            "topology": "hub_and_spoke",
                        },
                        "instructions": f"work for {tid}",
                    },
                    audience={
                        "installation": host.host.identity.installation,
                        "team": team_id,
                        "target": "pool",
                        "id": WORKER_TYPE,
                    },
                    agent=lead_id,
                )

            await _enqueue_pool_task("task_withdraw_1")
            await _enqueue_pool_task("task_withdraw_2")
            await _wait_for(
                lambda: custody_repo.get(team_id, "task_withdraw_1") is not None
                and custody_repo.get(team_id, "task_withdraw_2") is not None,
                timeout=15.0,
            )
            js = nc.jetstream()
            pool_stream = f"UA1_POOL_WORK_{team_id}"
            assert (await js.stream_info(pool_stream)).state.messages == 2

            # Send task.stop directly to work.team -> team_services deletes task_withdraw_1 from UA1_POOL_WORK.
            await lead_bridge.send_task_stop(
                task_id="task_withdraw_1",
                stop_id=deterministic_stop_id("task_withdraw_1"),
                reason="withdrawn before claim",
                holder_agent_id=None,
            )
            await _wait_for(
                lambda: (row := custody_repo.get(team_id, "task_withdraw_1")) is not None
                and row.state == STATE_WITHDRAWN,
                timeout=15.0,
            )
            deadline = asyncio.get_running_loop().time() + 10.0
            while (await js.stream_info(pool_stream)).state.messages != 1:
                assert asyncio.get_running_loop().time() < deadline
                await asyncio.sleep(0.1)

            # A late claimant for the withdrawn task receives custody.moved(reason='withdrawn') on work.control.<worker>.
            await worker_bridge.send_task_claimed(
                task_id="task_withdraw_1",
                reply_target="agent",
                reply_id=lead_id,
                parent_task_id="root_task_withdraw_1",
            )
            tr = contract_transport()
            from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT

            control_cons = agent_consumers(tr, team_id, worker_id, DEFAULT_PARTITION_COUNT)[0]
            sub = await js.pull_subscribe(
                control_cons.config["filter_subject"],
                durable=control_cons.config["durable_name"],
                stream=control_cons.stream,
            )
            msgs = await sub.fetch(1, timeout=10.0)
            frame = json.loads(msgs[0].data.decode("utf-8"))
            await msgs[0].ack()
            assert frame["kind"] == "custody.moved"
            assert frame["body"]["task_id"] == "task_withdraw_1"
            assert frame["body"]["reason"] == "withdrawn"
        finally:
            await host.stop()
            await nc.close()


async def test_live_an_old_push_consumer_is_replaced_and_its_tasks_kept(controller_world) -> None:
    from nats.js.api import AckPolicy, ConsumerConfig

    world = controller_world
    await world.adapter.connect(reconcile_topology=True)
    try:
        stream = world.mapper.work_stream_name()
        durable = world.adapter.worker_queue_durable_name(WORKER_TYPE)
        await world.adapter._js.add_consumer(
            stream,
            ConsumerConfig(
                durable_name=durable,
                filter_subject=world.mapper.named_type_work_subject(WORKER_TYPE),
                deliver_subject=f"deliver.{new_id('old')}",
                deliver_group=durable,
                ack_policy=AckPolicy.EXPLICIT,
                metadata={"ua.managed": "true", "ua.schema": "consumer-lifecycle-v1"},
            ),
        )
        await _publish_tasks(world.adapter, world.mapper, 2)
        received: list[str] = []

        async def handler(delivery):
            received.append(delivery.envelope.msg_content.payload.problem_statement)
            await delivery.ack()

        from custom_transport.base import FetchPolicy

        await world.adapter.subscribe_route(
            name="worker",
            routing_key=f"{world.mapper.team_id}_{WORKER_TYPE}",
            handler=handler,
            durable_name=durable,
            consumer_role="named_worker",
            fetch_policy=FetchPolicy.WHEN_READY,
            ready=lambda: True,
        )
        await _wait_for(lambda: len(received) == 2, timeout=10)
        info = await world.adapter._js.consumer_info(stream, durable)
        assert not info.config.deliver_subject
    finally:
        await world.adapter.close()


async def test_live_claim_records_the_holder_and_the_probe_reaches_only_it() -> None:
    result = await _run_fan_out(worker_count=2, task_count=2)
    assert result.answer is not None and not result.answer.errors
    for record in result.records:
        assert record.holder_agent_id
        assert record.holders == [record.holder_agent_id]
        assert record.interruptions == 0
        assert record.status == "finished"
    assert result.records[0].claimed_at_utc is not None
    assert ProgressState.COMPLETED.value


async def test_live_controller_starts_workers_for_a_type_created_while_the_team_runs(controller_world) -> None:
    """A specialist type TeamArchitect creates is in the catalog at once; the
    controller reads the catalog on every pass and starts its workers."""
    from custom_agents.worker_pool_controller import WorkerPoolController

    world = controller_world
    new_type = "MarketScanAgent"
    await world.adapter.connect(reconcile_topology=True)
    launches: list[str] = []

    def fake_launch(self, agent_type):
        launches.append(agent_type)
        return AgentLaunchResultV1(status="starting", agent_id=new_id("w"), launch_id=new_id("l"), created=True)

    try:
        with patch("custom_agents.worker_pool_controller.WorkerPoolController._launch", fake_launch):
            controller = WorkerPoolController(world.agent)
            await _ensure_protocol1_pool_queue(world.adapter, world.mapper.team_id, WORKER_TYPE)
            await controller.reconcile()
            assert new_type not in world.agent._worker_pool_snapshot.get("pools", {})

            world.agent._local_team_runtime.types.append(new_type)
            await _publish_protocol1_pool_tasks(world.adapter, world.mapper.team_id, 2, agent_type=new_type)
            await controller.reconcile()
            assert launches == [new_type]
            assert world.agent._worker_pool_snapshot["pools"][new_type]["tasks_waiting"] == 2
    finally:
        await world.adapter.close()


async def test_live_a_named_worker_gets_the_task_while_another_worker_is_free() -> None:
    """A delegation naming one worker reaches that worker's own mailbox even
    though another worker of the same type is idle and asking the shared queue."""
    team_id = new_id("team_direct")
    root_task_id = new_id("root_direct")
    queue_name = f"{team_id}_{WORKER_TYPE}"
    decision = StructuredAgentTurnDecision(
        actions=[
            DelegateTaskAction(
                task=StructuredTaskPayload(task_type=MessageMetaType.REQUEST, problem_statement="Continue your research."),
                target_named_agent_type=WORKER_TYPE,
                target_agent_name="research-1",
            )
        ]
    )
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        workspace_dir = tmp_path / "workspace"
        workspace_dir.mkdir()
        manager_llm = FakeStrandsAgent(decision, _task_response("LEAD_FINAL"))
        idle_llm = FakeStrandsAgent(_task_response("WRONG_WORKER"))
        named_llm = FakeStrandsAgent(_task_response("NAMED_WORKER_RESULT"))
        with (
            patch("custom_agents.strands_agent.Agent", side_effect=[manager_llm, idle_llm, named_llm]),
            patch("custom_agents.strands_agent.UniversalAgent._configure_model", return_value=MagicMock()),
        ):
            manager = _agent(
                agent_id=new_id("manager"),
                name="manager",
                team_id=team_id,
                named_agent_type="TeamArchitect",
                db_path=tmp_path / "manager.db",
                workspace_dir=workspace_dir,
                is_lead=True,
            )
            manager.named_agent_type_queue_map.update({WORKER_TYPE: queue_name})
            manager.subtask_status_probe_timeout_seconds = 2.0
            workers = []
            for index in range(2):
                worker = _agent(
                    agent_id=new_id(f"research{index}"),
                    name=f"research-{index}",
                    team_id=team_id,
                    named_agent_type=WORKER_TYPE,
                    db_path=tmp_path / f"worker{index}.db",
                    workspace_dir=workspace_dir,
                )
                worker.named_agent_type_queue_map.update({WORKER_TYPE: queue_name})
                workers.append(worker)
            # Agent names get a unique suffix when created; the lead sees the full names.
            decision.actions[0].target_agent_name = workers[1].name
            agent_tasks = []
            connection = await _connect_nats(team_id)
            # As under the launcher: the lead learns who is live from the team's agent records.
            protocol1 = AsyncExitStack()
            p1_host = await protocol1.enter_async_context(
                protocol1_team(
                    tmp_path,
                    team_id,
                    ("TeamArchitect", WORKER_TYPE),
                    enable_work=True,
                    storage_settings=manager.task_manager.storage_settings,
                )
            )
            try:
                import json
                from assistant_gateway.protocol1_work import build_task_request_body
                from custom_messages.contracts.access_v2 import TeamPersonV1
                from custom_messages.wire.queues import edge_consumer
                from custom_transport.protocol1.authority_tokens import root_task_token
                from custom_transport.protocol1.contract_files import transport as contract_transport
                from custom_transport.protocol1.durable_outbox import sign_durable_frame
                from custom_transport.protocol1.live import utc_now
                from storage.access_repository import AccessRepository

                owner_ref = "p-" + "A" * 22
                owner_person = TeamPersonV1(
                    team_id=team_id,
                    person_id="owner",
                    person_ref=owner_ref,
                    standing="active",
                    roles=("owner",),
                    changed_at_utc=utc_now(),
                )
                for participant in (manager, *workers):
                    AccessRepository(participant.task_manager.storage_settings).record_person(owner_person)

                channel = await connection.channel()
                await channel.declare_queue(new_id("usr_direct"), durable=False, auto_delete=True)
                started = asyncio.get_running_loop().time()
                for worker in workers:
                    agent_tasks.append((worker, await _start_agent(worker)))
                agent_tasks.append((manager, await _start_agent(manager)))
                deadline = asyncio.get_running_loop().time() + 30
                # What a by-name delegation waits for (custom_agents.team_directory.live_named_agent): the
                # worker's record says it takes work, after its start and recovery, not only that it is there.
                while live_agent_status(manager, WORKER_TYPE, workers[1].name) is None:
                    assert asyncio.get_running_loop().time() < deadline, "the named worker never took work"
                    await asyncio.sleep(0.1)
                # It waits this long at most: here the process host also joins first, the slowest case.
                appeared_after = asyncio.get_running_loop().time() - started
                logging.getLogger(__name__).warning("A started worker took work in the lead's view after %.2f s. "
                                                    "event=live_named_worker_appeared", appeared_after)
                assert appeared_after < NAMED_AGENT_START_SECONDS

                gw_host = p1_host._test_gateway_host  # type: ignore[attr-defined]
                gw_identity = gw_host.live.identity
                gw_js = gw_host.nc.jetstream()
                tr = contract_transport()
                edge_cons = edge_consumer(tr, team_id, "web")
                edge_sub = await gw_js.pull_subscribe_bind(
                    edge_cons.config["durable_name"], stream=edge_cons.stream
                )
                now = utc_now()
                authority = root_task_token(
                    gw_identity,
                    team=team_id,
                    root_task_id=root_task_id,
                    request_id=f"req_{root_task_id}",
                    person_ref="p-" + "A" * 22,
                    issued=now,
                )
                req_body = build_task_request_body(
                    task_id=root_task_id,
                    instructions="Do the work.",
                    reply_edge="web",
                    delivery_ref="dr_" + "D" * 43,
                    conversation_id=f"conversation_{root_task_id}",
                    delivery_mode="interactive",
                    origin="person_request",
                    time_zone="America/Chicago",
                )
                req_body["target"] = {"kind": "agent", "id": manager.id}
                copy_frame = sign_durable_frame(
                    identity=gw_identity,
                    kind="task.request",
                    body=req_body,
                    audience={"installation": gw_identity.installation, "team": team_id, "target": "team_services", "id": team_id},
                    team=team_id,
                    authority=authority,
                    issued_at=now,
                )
                await gw_js.publish(copy_frame.subject, copy_frame.frame_bytes, headers=copy_frame.headers)
                primary_frame = sign_durable_frame(
                    identity=gw_identity,
                    kind="task.request",
                    body=req_body,
                    audience={"installation": gw_identity.installation, "team": team_id, "target": "agent", "id": manager.id},
                    team=team_id,
                    authority=authority,
                    issued_at=now,
                )
                await gw_js.publish(primary_frame.subject, primary_frame.frame_bytes, headers=primary_frame.headers)

                answer = None
                deadline = asyncio.get_running_loop().time() + 30
                while asyncio.get_running_loop().time() < deadline:
                    try:
                        msgs = await edge_sub.fetch(1, timeout=0.5)
                    except Exception:
                        continue
                    for msg in msgs:
                        await msg.ack()
                        frame = json.loads(msg.data.decode("utf-8"))
                        body = frame.get("body") or {}
                        if frame.get("kind") == "task.result" and body.get("task_id") == root_task_id:
                            outcome = body.get("outcome") or {}
                            ans_block = outcome.get("answer") or {}
                            answer = Task(
                                task_id=root_task_id,
                                task_type=MessageMetaType.RESPONSE,
                                answer=ans_block.get("text") if isinstance(ans_block, dict) else None,
                            )
                            break
                    if answer is not None:
                        break
                assert answer is not None and answer.answer == "LEAD_FINAL"
                # Published to the named worker's own mailbox, not the shared queue.
                routes = [
                    action.side_effects.get("target_route")
                    for action in manager.task_manager.execution_state.turn_action_outbox.values()
                    if action.side_effects.get("delegated_task_id")
                ]
                assert routes == [workers[1].id]
                (record,) = delegated_tasks(manager).list_for_root(team_id, root_task_id)
                assert (record.target_agent_name, record.holder_agent_id) == (workers[1].name, workers[1].id)
                assert record.status == "finished"
                assert len(named_llm.invocations) == 1
                assert idle_llm.invocations == []
            finally:
                await _stop_agents(agent_tasks)
                await protocol1.aclose()
                await connection.close()

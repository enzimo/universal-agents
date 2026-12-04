"""Execution readiness must survive an access-request resume and final review."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
import logging

import pytest

from tests.task_work_support import strands_parts
from custom_agents.task_manager import TaskManager
from custom_agents.task_human_interaction_blockers import (
    record_human_interaction_blocker,
)
from custom_agents.task_steering_runtime import (
    StrandsInterruptedTurnSession,
    resume_interrupted_task_turn,
)
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import (
    Task,
    TaskSteering,
    TaskSteeringInterruptRecord,
)
from custom_messages.enums import (
    ExecutionPlanItemStatus,
    MessageMetaType,
    ProgressState,
    TaskSteeringType,
)
from custom_tools.tool_stop import ToolStop


@pytest.fixture
def manager(tmp_path):
    manager = TaskManager(db_path=str(tmp_path / "tasks.db"))
    manager.set_owner_identity("manager", "Manager", "team", "TeamArchitect")
    return manager


def add_task(manager, task_id="audit"):
    task = Task(
        task_id=task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Audit schedules",
    )
    manager.add_task(
        task,
        MessageHeader(from_agent_id="gateway", response_routing_key="gateway"),
        MessageMeta(
            gateway_context=GatewayContext(
                canonical_user_id="alice", delivery_ref="dr_" + "A" * 43
            )
        ),
        owner_person_id="alice",
    )
    return task


@pytest.mark.parametrize(
    "state",
    [
        ProgressState.WAITING,
        ProgressState.PAUSED,
        ProgressState.COMPLETED,
        ProgressState.FAILED,
        ProgressState.CANCELLED,
    ],
)
def test_nonrunnable_transition_removes_queue_entry_and_enqueue_refuses_it(
    manager, state
):
    task = add_task(manager)
    manager.update_main_task_state(
        task.task_id, state, datetime.now(timezone.utc).isoformat()
    )
    assert task.task_id not in manager.task_state.task_queue
    assert not manager.enqueue_task(task.task_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt_again", [False, True])
async def test_access_resume_clears_old_blocker_before_final_review(
    manager, monkeypatch, interrupt_again
):
    task = add_task(manager)
    manager.get_next_task_to_process()
    now = datetime.now(timezone.utc).isoformat()
    manager.update_main_task_state(task.task_id, ProgressState.WAITING, now)
    manager.upsert_execution_plan_item(
        task.task_id,
        title="Review remaining anomaly",
        rationale="Need truthful caveats",
        status=ExecutionPlanItemStatus.PLANNED,
    )
    record_human_interaction_blocker(
        manager,
        task.task_id,
        {
            "kind": "access_request",
            "access_request_id": "areq_old",
            "interrupt_id": "interrupt_old",
        },
    )

    async def invoke(*args, **kwargs):
        assert task.task_id not in manager.task_state.human_interaction_blockers
        return SimpleNamespace(
            stop_reason="interrupt" if interrupt_again else "end_turn"
        )

    async def next_interrupt(*args, **kwargs):
        record_human_interaction_blocker(
            manager,
            task.task_id,
            {
                "kind": "access_request",
                "access_request_id": "areq_new",
                "interrupt_id": "interrupt_new",
            },
        )
        manager.update_main_task_state(task.task_id, ProgressState.WAITING, now)

    monkeypatch.setattr(
        "custom_agents.task_steering_runtime.send_interrupt_request_for_result",
        next_interrupt,
    )

    sdk = SimpleNamespace(invoke_async=invoke)
    session = StrandsInterruptedTurnSession(
        task.task_id,
        strands_parts(sdk),
        {},
        lambda **_: None,
        "prompt",
        task,
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(),
        now,
        [
            TaskSteeringInterruptRecord(
                interrupt_id="interrupt_old",
                reason={"access_request_id": "areq_old"},
            )
        ],
    )
    steering = TaskSteering(
        steering_type=TaskSteeringType.INTERRUPT_RESPONSE,
        target_task_id=task.task_id,
        interrupt_responses=[
            {
                "interrupt_id": "interrupt_old",
                "response": {
                    "access_request_id": "areq_old",
                    "status": "granted",
                },
            }
        ],
    )

    async def dispatch(**kwargs):
        assert manager.begin_final_review_if_needed(
            task.task_id, attempted_answer="Audit complete with caveats"
        )
        manager.project_task_state_after_batch(
            task.task_id, batch_id="batch_review", reason="Resumed output committed"
        )
        return Task(
            task_id=task.task_id,
            task_type=MessageMetaType.RESPONSE,
            answer="Audit complete with caveats",
        )

    agent = SimpleNamespace(
        id="manager",
        name="Manager",
        task_manager=manager,
        _interrupted_turn_sessions={task.task_id: session},
        _pending_interrupt_responses={task.task_id: steering},
        # A resumed turn checks for unread guidance after its call (task_steering_runtime).
        _pending_proactive_task_steering={},
        _strands_agent=sdk,
        _strands_agent_replacement_required=True,
        _set_active_execution_context=lambda task_id: ToolStop(agent_id="manager", task_id=task_id),
        _clear_active_execution_context=lambda: None,
        _logger=logging.getLogger(__name__),
        _refresh_self_agent_state=AsyncMock(),
        _apply_task_processing_result=AsyncMock(),
        _execute_turn_decision_outbox=dispatch,
        turn_executor=SimpleNamespace(
            _apply_agent_result_transformer=lambda _, result: result,
            yield_for_missing_work_skills=AsyncMock(return_value=None),  # no work session
            prepare_turn_decision=AsyncMock(),
            # Saves a note when the outbox held the turn's answer back.
            record_held_answer_work=AsyncMock(),
            decode_result=lambda **_: SimpleNamespace(
                decision=None, structured_output_details=None
            ),
        ),
    )
    await resume_interrupted_task_turn(agent, task.task_id)
    if interrupt_again:
        agent.turn_executor.prepare_turn_decision.assert_not_awaited()
        assert (
            manager.task_state.human_interaction_blockers[task.task_id][
                "access_request_id"
            ]
            == "areq_new"
        )
        assert manager.get_next_task_to_process() is None
        return
    agent.turn_executor.prepare_turn_decision.assert_awaited_once_with(
        msg_content=task,
        msg_header=session.msg_header,
        msg_meta=session.msg_meta,
        task_id=task.task_id,
        decision=None,
        strands_agent=sdk,
        decision_tool_name="",
    )
    agent.turn_executor.record_held_answer_work.assert_awaited_once()
    assert manager.get_task_info(task.task_id).state == ProgressState.PARTIAL
    assert manager.get_next_task_to_process() == task.task_id
    manager.update_main_task_state(task.task_id, ProgressState.IN_PROGRESS, now)
    assert manager.begin_final_review_if_needed(task.task_id) is None


def test_preempted_task_stays_paused_outside_ready_queue(manager):
    first = add_task(manager)
    second = add_task(manager, "second")
    now = datetime.now(timezone.utc).isoformat()
    manager.update_main_task_state(first.task_id, ProgressState.IN_PROGRESS, now)
    manager.update_main_task_state(second.task_id, ProgressState.IN_PROGRESS, now)
    assert manager.get_task_info(first.task_id).state == ProgressState.PAUSED
    assert first.task_id not in manager.task_state.task_queue
    manager.update_main_task_state(second.task_id, ProgressState.COMPLETED, now)
    assert manager.get_next_task_to_process() is None


def test_failed_dequeue_persistence_keeps_ready_task(manager, monkeypatch):
    task = add_task(manager)

    def unavailable():
        raise OSError("Database temporarily unavailable")

    monkeypatch.setattr(manager, "_persist_runtime_state", unavailable)
    with pytest.raises(OSError):
        manager.get_next_task_to_process()
    assert list(manager.task_state.task_queue) == [task.task_id]


def notification_agent(manager):
    from custom_agents.task_queue_notifications import QueuePressureNotifications

    return SimpleNamespace(
        task_manager=manager,
        id="manager",
        name="Manager",
        is_team_lead=True,
        _queue_pressure_notifications=QueuePressureNotifications(),
        team_comms=SimpleNamespace(send_message=AsyncMock()),
        _logger=logging.getLogger(__name__),
    )


@pytest.mark.live
@pytest.mark.integration
@pytest.mark.nats
@pytest.mark.asyncio
async def test_queue_safety_notice_reaches_requester_through_jetstream(manager):
    import json
    from uuid import uuid4
    from nats.js.api import AckPolicy, ConsumerConfig, DeliverPolicy
    from custom_agents.task_queue_notifications import check_queue_pressure
    from custom_messages.wire.queues import edge_consumer, edge_stream_name
    from custom_transport.nats_adapter import NatsTransportAdapter
    from custom_transport.protocol1.contract_files import transport as contract_transport
    from live_nats_client import nats_transport_config_from_env
    from tests.live_protocol1_work_support import (
        delete_live_protocol1_streams,
        ensure_live_protocol1_streams,
        start_live_agent_protocol1_work,
    )

    team = f"qsaf_{uuid4().hex[:10]}"
    adapter = NatsTransportAdapter(
        config=nats_transport_config_from_env(),
        team_id=team,
    )
    created_streams: list[str] = []
    agent_p1 = None
    try:
        await adapter.connect()
        created_streams = await ensure_live_protocol1_streams(adapter._js, team)
        task = add_task(manager)
        manager.update_main_task_state(
            task.task_id, ProgressState.WAITING, datetime.now(timezone.utc).isoformat()
        )
        blocker = {"kind": "access_request", "access_request_id": "pending"}
        record_human_interaction_blocker(manager, task.task_id, blocker)
        manager.task_state.task_queue.appendleft(task.task_id)
        agent = notification_agent(manager)
        agent.team_id = team
        agent_p1 = await start_live_agent_protocol1_work(
            agent, js=adapter._js, subscribe_inbox=False
        )
        await check_queue_pressure(agent)

        tr = contract_transport()
        cons = edge_consumer(tr, team, "web")
        sub = await adapter._js.pull_subscribe(
            cons.config["filter_subject"],
            durable=cons.config["durable_name"],
            stream=edge_stream_name(tr, team),
            config=ConsumerConfig(
                durable_name=cons.config["durable_name"],
                filter_subject=cons.config["filter_subject"],
                ack_policy=AckPolicy.EXPLICIT,
                deliver_policy=DeliverPolicy.ALL,
            ),
        )
        try:
            [msg] = await sub.fetch(batch=1, timeout=5.0)
            frame = json.loads(msg.data.decode("utf-8"))
            assert frame["kind"] == "person.notify"
            body = frame["body"]
            assert body["reason"] == {"source": "code", "code": "task_queue_safety"}
            assert body["task_id"] == task.task_id
            assert body["recipient"] == {"type": "person", "delivery_ref": "dr_" + "A" * 43}
            await msg.ack()
        finally:
            await sub.unsubscribe()
        assert manager.task_state.human_interaction_blockers[task.task_id] == blocker
        assert not manager.task_state.task_queue
    finally:
        if agent_p1 is not None:
            await agent_p1.stop()
        await delete_live_protocol1_streams(adapter._js, created_streams)
        await adapter.close()

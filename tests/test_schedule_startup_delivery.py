"""Queued schedules can arrive inside the first subscription await."""

import asyncio
import sqlite3

from types import MethodType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from custom_agents.schedule_store import ScheduleStore
from custom_agents.strands_agent import UniversalAgent
from custom_agents.task_operation_runtime import TaskOperationRuntime
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_transport.base import InboundDelivery, TransportPublishOptions
from custom_transport.nats_adapter import NatsTransportAdapter
from custom_transport.subjects import NatsSubjectMapper
from id_generation import new_id
from live_nats_client import nats_transport_config_from_env
from storage.config import resolve_storage_settings
from test_team_lead_delivery import lead_delivery_probe


class SubscriptionProbeComplete(Exception):
    """Stop startup after exercising the subscription boundary under test."""


def startup_probe(tmp_path):
    agent = lead_delivery_probe()
    agent.is_team_lead = True
    agent.named_agent_type = "TeamArchitect"
    agent.task_manager = SimpleNamespace(
        _db_path=str(tmp_path / "runtime.db"),
        storage_settings=resolve_storage_settings(
            None, sqlite_fallback_path=str(tmp_path / "runtime.db")
        ),
        operations_runtime=TaskOperationRuntime(),
    )
    agent._schedule_store = None
    agent._scheduler_wake = None
    agent._activity_client = None
    agent.instance_config_path = "instance_config.yaml"
    agent.instance_timezone = "UTC"
    agent.model_fields_set = set()
    agent.authorization_config = {"enabled": False}
    agent.on_nats_operational_delivery = AsyncMock()
    agent._cleanup_nats_runtime_on_exit = AsyncMock()
    agent._bind_task_manager_authority_verifier = lambda: None
    agent._nats_mapper = lambda: NatsSubjectMapper(
        team_id=agent.team_id,
        named_agent_type_queue_map={agent.named_agent_type: f"{agent.team_id}_{agent.named_agent_type}"},
    )
    for method in (
        "_ensure_schedule_store",
        "_handle_scheduled_message",
        "_subscribe_type_queue",
        "_connect_nats",
    ):
        setattr(agent, method, MethodType(getattr(UniversalAgent, method), agent))
    return agent


def schedule_envelope(route, team_id: str):
    from custom_agents.internal_improvement_runtime import (
        INTERNAL_IMPROVEMENT_AGENT_TYPE,
        INTERNAL_IMPROVEMENT_SCHEDULE_KIND,
        internal_improvement_schedule_id,
        internal_improvement_schedule_name,
    )
    from custom_messages.contracts.schedule_v1 import ScheduleTaskMemory
    from custom_messages.enums import ScheduleManagementClass, SystemScheduleKind

    return MessageEnvelope(
        msg_content=ScheduledMessage(
            schedule_id=internal_improvement_schedule_id(team_id),
            schedule_name=internal_improvement_schedule_name(team_id),
            management_class=ScheduleManagementClass.SYSTEM,
            system_schedule_kind=SystemScheduleKind.INTERNAL_IMPROVEMENT,
            install_mode="ensure",
            interval_ms=60_000,
            repeat_count=None,
            payload=Task(
                task_type=MessageMetaType.REQUEST,
                problem_statement="Run scheduled work later.",
            ),
            payload_header=MessageHeader(from_agent_id="scheduler"),
            payload_meta=MessageMeta(to_named_agent_type=INTERNAL_IMPROVEMENT_AGENT_TYPE),
            schedule_memory=ScheduleTaskMemory(schedule_kind=INTERNAL_IMPROVEMENT_SCHEDULE_KIND),
        ),
        msg_header=MessageHeader(from_agent_id="scheduler", to_routing_path=route),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("route_kind", ["direct", "lead"])
@pytest.mark.parametrize("preopened_store", [False, True])
async def test_startup_persists_schedule_before_subscription_returns(
    tmp_path, route_kind, preopened_store, caplog
):
    from custom_agents.internal_improvement_runtime import internal_improvement_schedule_id

    agent = startup_probe(tmp_path)
    original_store = agent._ensure_schedule_store() if preopened_store else None
    route = agent.id if route_kind == "direct" else f"{agent.team_id}_{agent.named_agent_type}"
    ack, nak = AsyncMock(), AsyncMock()
    wake_events = []

    async def _deliver_for_route(handler, logical_route):
        if logical_route != route:
            return
        # NATS may run this callback before subscribe returns to startup.
        await handler(
            InboundDelivery(
                envelope=schedule_envelope(route, agent.team_id),
                logical_route=route,
                transport_subject=agent._nats_mapper().route_subject(route),
                _ack=ack,
                _nak=nak,
            )
        )
        wake_events.append(agent._scheduler_wake)
        raise SubscriptionProbeComplete()

    async def subscribe_route(**kwargs):
        await _deliver_for_route(kwargs["handler"], kwargs["routing_key"])

    async def subscribe_subject(**kwargs):
        await _deliver_for_route(kwargs["handler"], kwargs.get("logical_route"))

    adapter = SimpleNamespace(
        connect=AsyncMock(),
        subscribe_route=subscribe_route,
        subscribe_subject=subscribe_subject,
        worker_queue_durable_name=lambda named_type: f"type_{named_type}",
        keepalive_while=AsyncMock(),
    )
    agent._ensure_nats_transport_adapter = lambda: adapter
    with pytest.raises(SubscriptionProbeComplete):
        await agent._connect_nats()
    nak.assert_not_awaited()
    ack.assert_awaited_once()
    assert "Exception processing NATS delivery" not in caplog.text
    assert agent._schedule_store is not None
    assert wake_events[0] is not None and wake_events[0].is_set()
    if original_store is not None:
        assert agent._schedule_store is original_store
    reopened = ScheduleStore(db_path=agent.task_manager._db_path)
    stored = reopened.get_scheduled_message(internal_improvement_schedule_id(agent.team_id))
    assert stored is not None
    assert stored.install_mode == "ensure"


@pytest.mark.asyncio
async def test_schedule_storage_failure_opens_no_inbound_subscription(tmp_path):
    agent = startup_probe(tmp_path)
    adapter = SimpleNamespace(
        connect=AsyncMock(), subscribe_route=AsyncMock(), subscribe_subject=AsyncMock()
    )
    agent._ensure_nats_transport_adapter = lambda: adapter
    agent._ensure_schedule_store = Mock(
        side_effect=sqlite3.OperationalError("unavailable")
    )
    with pytest.raises(sqlite3.OperationalError, match="unavailable"):
        await agent._connect_nats()
    adapter.subscribe_route.assert_not_awaited()
    adapter.subscribe_subject.assert_not_awaited()
    agent._cleanup_nats_runtime_on_exit.assert_awaited_once_with(adapter)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_team_lead", [True, False])
async def test_startup_finishes_manager_data_cleanups_after_recovery_before_ready(
    tmp_path, monkeypatch, is_team_lead
):
    from custom_agents import agent_instantiation_service, delegated_work_runtime, history_cleanup
    from custom_agents import orphaned_subtasks, person_departure_runtime, strands_agent
    from custom_messages.contracts.schedule_worker_v1 import AgentLaunchState

    agent = startup_probe(tmp_path)
    agent.is_team_lead = is_team_lead
    agent.named_agent_type = "TeamArchitect" if is_team_lead else "Worker"
    agent.user_name_postfix = "user"
    agent.user_queue_postfix = "user"
    agent._worker_ready = False
    agent._self_refresh_loop = AsyncMock()
    agent._subscribe_type_queue = AsyncMock()
    events = []

    async def recover():
        assert agent._agent_state_store is not None and agent._schedule_store is not None
        events.append("recovered")

    async def settle(_agent, *, when):
        assert _agent is agent and when == "manager_start" and not agent._worker_ready
        assert events == ["bootstrap", "recovered"]
        events.append("departure_started")
        await asyncio.sleep(0)
        events.append("departures_settled")

    async def resume(_agent):
        assert _agent is agent and not agent._worker_ready
        assert events[-1] == "departures_settled"
        events.append("history_resumed")

    def mark_ready(_agent, *, state):
        assert _agent is agent and state is AgentLaunchState.READY
        assert events == (["bootstrap", "recovered", "departure_started", "departures_settled", "history_resumed"]
                          if is_team_lead else ["recovered"])
        raise SubscriptionProbeComplete()

    agent._recover_runtime_after_restart = recover
    agent._ensure_nats_transport_adapter = lambda: SimpleNamespace(
        connect=AsyncMock(), subscribe_route=AsyncMock(), subscribe_subject=AsyncMock()
    )
    monkeypatch.setattr(strands_agent, "run_manager_bootstrap", lambda _agent: events.append("bootstrap"))
    monkeypatch.setattr(strands_agent, "_subscribe_manager_control_route", AsyncMock())
    monkeypatch.setattr(strands_agent, "install_custody_listeners", Mock())
    monkeypatch.setattr(orphaned_subtasks, "register_parent_end_stops", Mock())
    monkeypatch.setattr(delegated_work_runtime, "register_delegated_task_endings", Mock())
    monkeypatch.setattr(delegated_work_runtime, "report_held_delegated_tasks", AsyncMock())
    monkeypatch.setattr(person_departure_runtime, "read_latest_departure_sweep_summary", settle)
    monkeypatch.setattr(history_cleanup, "resume_history_cleanups", resume)
    monkeypatch.setattr(agent_instantiation_service, "update_runtime_launch", mark_ready)
    with pytest.raises(SubscriptionProbeComplete):
        await agent._connect_nats()
    agent._cleanup_nats_runtime_on_exit.assert_awaited_once()
    await agent._self_refresh_task


@pytest.mark.asyncio
async def test_startup_checks_work_delegated_by_name_only_after_restoring_it(tmp_path, monkeypatch):
    """F2: the check against agents that left while this one was down starts after its saved work is restored."""

    from custom_agents import agent_instantiation_service, agent_team_runtime, delegated_work_runtime
    from custom_agents import orphaned_subtasks, strands_agent

    agent = startup_probe(tmp_path)
    agent.is_team_lead = False
    agent.named_agent_type = "Worker"
    agent.user_name_postfix = "user"
    agent.user_queue_postfix = "user"
    agent._worker_ready = False
    agent._self_refresh_loop = AsyncMock()
    agent._subscribe_type_queue = AsyncMock()
    agent._scheduler_loop = AsyncMock()
    events = []

    async def recover():
        events.append("recovered")

    def restored(_agent):
        assert _agent is agent and agent._worker_ready and events == ["recovered", "held_reported"]
        raise SubscriptionProbeComplete()

    agent._recover_runtime_after_restart = recover
    agent._ensure_nats_transport_adapter = lambda: SimpleNamespace(
        connect=AsyncMock(), subscribe_route=AsyncMock(), subscribe_subject=AsyncMock()
    )
    monkeypatch.setattr(strands_agent, "_subscribe_manager_control_route", AsyncMock())
    monkeypatch.setattr(strands_agent, "install_custody_listeners", Mock())
    monkeypatch.setattr(strands_agent, "schedule_pending_work", Mock())
    monkeypatch.setattr(strands_agent, "report_agent_state", Mock())
    monkeypatch.setattr(strands_agent, "report_restored_work", restored)
    monkeypatch.setattr(orphaned_subtasks, "register_parent_end_stops", Mock())
    monkeypatch.setattr(delegated_work_runtime, "register_delegated_task_endings", Mock())
    monkeypatch.setattr(delegated_work_runtime, "report_held_delegated_tasks",
                        AsyncMock(side_effect=lambda _agent: events.append("held_reported")))
    monkeypatch.setattr(agent_instantiation_service, "update_runtime_launch", Mock())
    monkeypatch.setattr(agent_team_runtime, "register_local_worker", Mock())
    with pytest.raises(SubscriptionProbeComplete):
        # Bounded: without the check, startup goes on to wait for the agent's exit.
        await asyncio.wait_for(agent._connect_nats(), 10)
    agent._cleanup_nats_runtime_on_exit.assert_awaited_once()
    await agent._self_refresh_task


@pytest.mark.live
@pytest.mark.nats
@pytest.mark.asyncio
@pytest.mark.parametrize("route_kind", ["direct", "lead"])
async def test_live_backlogged_schedule_is_persisted_during_startup(
    tmp_path, route_kind, monkeypatch, caplog
):
    agent = startup_probe(tmp_path)
    route = agent.id if route_kind == "direct" else f"{agent.team_id}_{agent.named_agent_type}"
    mapper = NatsSubjectMapper(
        team_id=agent.team_id,
        subject_prefix=new_id("startup_test"),
        named_agent_type_queue_map={agent.named_agent_type: f"{agent.team_id}_{agent.named_agent_type}"},
    )
    # The live NATS address and credentials, resolved as every live test does.
    config = nats_transport_config_from_env()
    publisher = NatsTransportAdapter(config=config, mapper=mapper)
    receiver = NatsTransportAdapter(config=config, mapper=mapper)
    delivered = asyncio.Event()
    subscribe = receiver.subscribe_route
    subscribe_subject = receiver.subscribe_subject

    async def subscribe_with_startup_delivery(**kwargs):
        if kwargs["routing_key"] != route:
            return await subscribe(**kwargs)
        handler = kwargs["handler"]

        async def receive(delivery):
            await handler(delivery)
            delivered.set()

        kwargs["handler"] = receive
        await subscribe(**kwargs)
        await asyncio.wait_for(delivered.wait(), timeout=5)
        raise SubscriptionProbeComplete()

    async def subscribe_subject_with_startup_delivery(**kwargs):
        if kwargs.get("logical_route") != route:
            return await subscribe_subject(**kwargs)
        handler = kwargs["handler"]

        async def receive(delivery):
            await handler(delivery)
            delivered.set()

        kwargs["handler"] = receive
        await subscribe_subject(**kwargs)
        await asyncio.wait_for(delivered.wait(), timeout=5)
        raise SubscriptionProbeComplete()

    monkeypatch.setattr(receiver, "subscribe_route", subscribe_with_startup_delivery)
    monkeypatch.setattr(receiver, "subscribe_subject", subscribe_subject_with_startup_delivery)
    agent._ensure_nats_transport_adapter = lambda: receiver
    agent._nats_mapper = lambda: mapper
    try:
        from custom_agents.internal_improvement_runtime import internal_improvement_schedule_id

        await publisher.connect(reconcile_topology=True)
        await publisher.publish(
            envelope=schedule_envelope(route, agent.team_id),
            routing_key=route,
            options=TransportPublishOptions(),
        )
        with pytest.raises(SubscriptionProbeComplete):
            await agent._connect_nats()
        assert "Exception processing NATS delivery" not in caplog.text
        reopened = ScheduleStore(db_path=agent.task_manager._db_path)
        assert reopened.get_scheduled_message(internal_improvement_schedule_id(agent.team_id)) is not None
        assert agent._scheduler_wake.is_set()
    finally:
        await receiver.close()
        if publisher.connected:
            for info in await publisher._js.streams_info():
                if any(
                    str(subject).startswith(mapper.prefix + ".")
                    for subject in info.config.subjects or []
                ):
                    await publisher._js.delete_stream(info.config.name)
        await publisher.close()

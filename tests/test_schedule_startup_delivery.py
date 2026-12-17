"""Startup sequencing for manager cleanups and post-recovery delegated-work reporting."""

from __future__ import annotations

import asyncio
import logging
from types import MethodType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentStoreRegistry,
    AgentTurnExecutionState,
)
from custom_agents.strands_agent import UniversalAgent
from custom_agents.task_operation_runtime import TaskOperationRuntime
from storage.config import resolve_storage_settings


class SubscriptionProbeComplete(Exception):
    """Stop startup after exercising the boundary under test."""


def startup_probe(tmp_path):
    agent = SimpleNamespace(
        id="lead_1",
        name="TeamArchitect",
        team_id="team_startup",
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        named_agent_type_queue_map={"TeamArchitect": "team_startup_TeamArchitect"},
        logger=logging.getLogger("test.startup_probe"),
        refresh_self_agent_state=AsyncMock(),
        should_exit=asyncio.Event(),
        pending_work=AgentPendingWorkState(scheduler_wake=None),
        turn_execution=AgentTurnExecutionState(),
        _activity_client=None,
        protocol1=AgentProtocol1Collaborators(local_team_runtime=None),
        _self_refresh_task=None,
        _local_schedule_task=None,
        _scheduler_task=None,
        instance_config_path="instance_config.yaml",
        instance_timezone="UTC",
        model_fields_set=set(),
        authorization_config={"enabled": False},
        _cleanup_nats_runtime_on_exit=AsyncMock(),
        _bind_task_manager_authority_verifier=lambda: None,
        team_comms=SimpleNamespace(nats_adapter=None),
        task_manager=SimpleNamespace(
            _db_path=str(tmp_path / "runtime.db"),
            storage_settings=resolve_storage_settings(
                None, sqlite_fallback_path=str(tmp_path / "runtime.db")
            ),
            operations_runtime=TaskOperationRuntime(),
        ),
        stores=AgentStoreRegistry(schedule_store=None),
    )
    for method in (
        "ensure_schedule_store",
        "_connect_nats",
    ):
        setattr(agent, method, MethodType(getattr(UniversalAgent, method), agent))

    async def _acquire_host_adapter():
        adapter = agent.ensure_nats_transport_adapter()
        if hasattr(adapter, "connect"):
            await adapter.connect()
        return adapter, False

    agent._acquire_host_adapter = _acquire_host_adapter
    return agent


@pytest.mark.asyncio
@pytest.mark.parametrize("is_team_lead", [True, False])
async def test_startup_finishes_manager_data_cleanups_after_recovery_before_ready(
    tmp_path, monkeypatch, is_team_lead
):
    from custom_agents import (
        agent_instantiation_service,
        delegated_work_runtime,
        history_cleanup,
        orphaned_subtasks,
        person_departure_runtime,
        strands_agent,
    )
    from custom_messages.contracts.schedule_worker_v1 import AgentLaunchState

    agent = startup_probe(tmp_path)
    agent.is_team_lead = is_team_lead
    agent.named_agent_type = "TeamArchitect" if is_team_lead else "Worker"
    agent.user_name_postfix = "user"
    agent.user_queue_postfix = "user"
    agent.protocol1.worker_ready = False
    agent._self_refresh_loop = AsyncMock()
    events = []

    async def recover():
        assert agent.stores.agent_state_store is not None and agent.stores.schedule_store is not None
        events.append("recovered")

    async def settle(_agent, *, when):
        assert _agent is agent and when == "manager_start" and not agent.protocol1.worker_ready
        assert events == ["bootstrap", "recovered"]
        events.append("departure_started")
        await asyncio.sleep(0)
        events.append("departures_settled")

    async def resume(_agent):
        assert _agent is agent and not agent.protocol1.worker_ready
        assert events[-1] == "departures_settled"
        events.append("history_resumed")

    def mark_ready(_agent, *, state):
        assert _agent is agent and state is AgentLaunchState.READY
        assert events == (
            ["bootstrap", "recovered", "departure_started", "departures_settled", "history_resumed"]
            if is_team_lead
            else ["recovered"]
        )
        raise SubscriptionProbeComplete()

    agent._recover_runtime_after_restart = recover
    agent.ensure_nats_transport_adapter = lambda: SimpleNamespace(connect=AsyncMock())
    monkeypatch.setattr(strands_agent, "run_manager_bootstrap", lambda _agent: events.append("bootstrap"))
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

    from custom_agents import (
        agent_instantiation_service,
        agent_team_runtime,
        delegated_work_runtime,
        orphaned_subtasks,
        strands_agent,
    )

    agent = startup_probe(tmp_path)
    agent.is_team_lead = False
    agent.named_agent_type = "Worker"
    agent.user_name_postfix = "user"
    agent.user_queue_postfix = "user"
    agent.protocol1.worker_ready = False
    agent._self_refresh_loop = AsyncMock()
    monkeypatch.setattr(strands_agent, "scheduler_loop", AsyncMock())
    events = []

    async def recover():
        events.append("recovered")

    def restored(_agent):
        assert _agent is agent and agent.protocol1.worker_ready and events == ["recovered", "held_reported"]
        raise SubscriptionProbeComplete()

    agent._recover_runtime_after_restart = recover
    agent.ensure_nats_transport_adapter = lambda: SimpleNamespace(connect=AsyncMock())
    monkeypatch.setattr(strands_agent, "install_custody_listeners", Mock())
    monkeypatch.setattr(strands_agent, "schedule_pending_work", Mock())
    monkeypatch.setattr(strands_agent, "report_agent_state", Mock())
    monkeypatch.setattr(strands_agent, "report_restored_work", restored)
    monkeypatch.setattr(orphaned_subtasks, "register_parent_end_stops", Mock())
    monkeypatch.setattr(delegated_work_runtime, "register_delegated_task_endings", Mock())
    monkeypatch.setattr(
        delegated_work_runtime,
        "report_held_delegated_tasks",
        AsyncMock(side_effect=lambda _agent: events.append("held_reported")),
    )
    monkeypatch.setattr(agent_instantiation_service, "update_runtime_launch", Mock())
    monkeypatch.setattr(agent_team_runtime, "register_local_worker", Mock())
    with pytest.raises(SubscriptionProbeComplete):
        # Bounded: without the check, startup goes on to wait for the agent's exit.
        await asyncio.wait_for(agent._connect_nats(), 10)
    agent._cleanup_nats_runtime_on_exit.assert_awaited_once()
    await agent._self_refresh_task

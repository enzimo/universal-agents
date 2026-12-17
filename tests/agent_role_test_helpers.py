"""Shared stand-in builders backed by real typed state holders for tests (C01).

Using real ``AgentStoreRegistry``, ``AgentPendingWorkState``,
``AgentTurnExecutionState``, ``AgentStrandsRuntimeState``,
``AgentProtocol1Collaborators``, ``AgentWorkerPoolState``,
``AgentRuntimeHousekeepingState``, ``TaskLifecycleCallbackRegistry``, and
``ArchivedLineageCache`` instances ensures stale attribute accesses fail loudly
instead of silently returning ``None`` on a ``SimpleNamespace`` or ``MagicMock``.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.task_runtime_state import (
    ArchivedLineageCache,
    ExecutionRuntimeState,
    ObjectiveRuntimeState,
    PlanRuntimeState,
    RuntimeOwnerIdentity,
    TaskLifecycleCallbackRegistry,
    TaskRuntimeState,
)


def make_task_manager_stand_in(**overrides: Any) -> SimpleNamespace:
    """Build a TaskManager stand-in carrying real typed state and callback holders."""
    defaults: dict[str, Any] = {
        "db_path": ":memory:",
        "logger": logging.getLogger("test.task_manager"),
        "identity": RuntimeOwnerIdentity(),
        "task_state": TaskRuntimeState(),
        "plan_state": PlanRuntimeState(),
        "objective_state": ObjectiveRuntimeState(),
        "execution_state": ExecutionRuntimeState(),
        "lifecycle_callbacks": TaskLifecycleCallbackRegistry(),
        "archived_lineage": ArchivedLineageCache(),
        "parallel_lanes_enabled": False,
        "operations_runtime": None,
        "task_archive_repository": None,
        "plan_coordinator": None,
        "objective_coordinator": None,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def make_agent_stand_in(**overrides: Any) -> SimpleNamespace:
    """Build a UniversalAgent stand-in carrying real typed state-holder dataclasses."""
    defaults: dict[str, Any] = {
        "id": "agent_test",
        "name": "test-agent",
        "named_agent_type": "Worker",
        "team_id": "team_test",
        "is_team_lead": False,
        "instance_root": None,
        "instance_config_path": None,
        "workspace_dir": None,
        "logger": logging.getLogger("test.agent"),
        "started_at": datetime.now(timezone.utc),
        "should_exit": asyncio.Event(),
        "paused": False,
        "plugins": [],
        "bootstrap_config": {},
        "authorization_config": {},
        "default_request_timezone": None,
        "output_retention_days": 0,
        "scratch_retention_days": 0,
        "row_retention": {},
        "memory_config": {},
        "knowledge_config": {},
        "worker_pools": {},
        "schedule_maintenance": {},
        "schedule_workers": {},
        "task_manager": make_task_manager_stand_in(),
        "stores": AgentStoreRegistry(),
        "pending_work": AgentPendingWorkState(),
        "turn_execution": AgentTurnExecutionState(),
        "strands_runtime": AgentStrandsRuntimeState(),
        "protocol1": AgentProtocol1Collaborators(),
        "worker_pool_state": AgentWorkerPoolState(),
        "runtime_housekeeping": AgentRuntimeHousekeepingState(),
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def make_host_stand_in(**overrides: Any) -> SimpleNamespace:
    """Build an AgentProcessHost stand-in matching the HostRuntime role shape."""
    defaults: dict[str, Any] = {
        "loop": None,
        "team": "team_test",
        "joined_event": asyncio.Event(),
        "stop_event": asyncio.Event(),
        "drain_started_event": asyncio.Event(),
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)

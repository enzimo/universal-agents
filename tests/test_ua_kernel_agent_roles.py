"""Static and runtime conformance checks for ua_kernel.agent_roles and state holders."""

from __future__ import annotations

from typing import cast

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
    TaskLifecycleCallbackRegistry,
    TaskRuntimeState,
    WorkflowRuntimeState,
)
from ua_kernel.agent_roles import (
    AgentStores,
    PendingWorkState,
    Protocol1Collaborators,
    StrandsRuntimeParts,
    TaskLifecycleCallbacks,
    TurnExecutionState,
)


def _static_protocol_conformance_checks() -> None:
    """Mypy-checked static conformance assignments (never called at runtime).

    AgentProcessHost, UniversalAgent, and TaskManager assignments are added in
    Checkpoints 2-5 as each facade adopts the typed public role interfaces.
    """
    _stores: AgentStores = cast(AgentStoreRegistry, None)
    _pending: PendingWorkState = cast(AgentPendingWorkState, None)
    _turn: TurnExecutionState = cast(AgentTurnExecutionState, None)
    _strands: StrandsRuntimeParts = cast(AgentStrandsRuntimeState, None)
    _p1: Protocol1Collaborators = cast(AgentProtocol1Collaborators, None)
    _callbacks: TaskLifecycleCallbacks = cast(TaskLifecycleCallbackRegistry, None)
    del _stores, _pending, _turn, _strands, _p1, _callbacks


def test_state_holder_repr_does_not_dump_internal_fields() -> None:
    """State holders use repr=False so logs/tracebacks never leak clients or stores (C05)."""
    secret_sentinel = "SECRET_MODEL_CLIENT_TOKEN_XYZ"
    holders = (
        AgentStoreRegistry(conversation_store=secret_sentinel),
        AgentPendingWorkState(provider_cooldown=secret_sentinel),
        AgentTurnExecutionState(lead_steering_coordinator=secret_sentinel),
        AgentStrandsRuntimeState(strands_model=secret_sentinel),
        AgentProtocol1Collaborators(work_bridge=secret_sentinel),
        AgentWorkerPoolState(snapshot={"secret": secret_sentinel}),
        AgentRuntimeHousekeepingState(stop_reasons_by_task_id={"t1": secret_sentinel}),
        TaskLifecycleCallbackRegistry(),
        ArchivedLineageCache(),
    )
    for holder in holders:
        rendered = repr(holder)
        assert secret_sentinel not in rendered
        assert "conversation_store" not in rendered
        assert "strands_model" not in rendered
        assert "work_bridge" not in rendered


def test_archived_lineage_cache_eviction_and_restore_isolation() -> None:
    """ArchivedLineageCache evicts oldest entries past maxsize and survives WorkflowRuntimeState restore (C03)."""
    cache = ArchivedLineageCache(maxsize=3)
    cache.remember("t1", "arch-1")
    cache.remember("t2", "arch-2")
    cache.remember("t3", "arch-3")
    assert len(cache) == 3
    assert cache.lookup("t1") == "arch-1"

    # Refreshing t1 moves it to the newest slot so t2 is evicted next.
    cache.remember("t1", "arch-1b")
    cache.remember("t4", "arch-4")
    assert len(cache) == 3
    assert cache.lookup("t2") is None
    assert cache.lookup("t1") == "arch-1b"
    assert cache.lookup("t3") == "arch-3"
    assert cache.lookup("t4") == "arch-4"

    # WorkflowRuntimeState checkpoint/restore operates only on persisted workflow units,
    # leaving the in-process ArchivedLineageCache untouched.
    workflow = WorkflowRuntimeState(
        task_state=TaskRuntimeState(),
        plan_state=PlanRuntimeState(),
        objective_state=ObjectiveRuntimeState(),
        execution_state=ExecutionRuntimeState(),
    )
    snap = workflow.checkpoint()
    workflow.restore(snap)
    assert cache.lookup("t1") == "arch-1b"
    assert cache.lookup("t4") == "arch-4"


def test_lifecycle_callback_registry_deduplicates_registrations() -> None:
    registry = TaskLifecycleCallbackRegistry()
    archive_cb = lambda task_id, status: None  # noqa: E731
    custody_cb = lambda task_id: None  # noqa: E731

    registry.add_archive_callback(archive_cb)
    registry.add_archive_callback(archive_cb)
    registry.add_custody_confirmed_callback(custody_cb)
    registry.add_custody_confirmed_callback(custody_cb)

    assert registry.task_archive_callbacks == [archive_cb]
    assert registry.task_custody_confirmed_callbacks == [custody_cb]


def test_housekeeping_state_consume_stop_reason() -> None:
    state = AgentRuntimeHousekeepingState(stop_reasons_by_task_id={"task-1": "user_cancelled"})
    assert state.consume_stop_reason("task-1") == "user_cancelled"
    assert state.consume_stop_reason("task-1") is None

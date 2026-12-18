"""Static and runtime conformance checks for ua_kernel.agent_roles and state holders."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, cast

import pytest

from custom_agents.agent_host import AgentProcessHost
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.deferred_message_runtime import DeferredMessageInbox
from custom_agents.strands_agent import UniversalAgent
from custom_agents.task_manager import TaskManager
from custom_agents.task_runtime_state import (
    ArchivedLineageCache,
    TaskLifecycleCallbackRegistry,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from ua_kernel.agent_roles import (
    AgentContext,
    AgentIdentity,
    AgentPendingWorkHost,
    AgentSettingsView,
    AgentStores,
    AgentStoresHost,
    DeferredInboxView,
    HostRuntime,
    PendingWorkState,
    Protocol1Collaborators,
    ScheduleSettingsView,
    StrandsRuntimeParts,
    TaskCommands,
    TaskLifecycleCallbackHost,
    TaskLifecycleCallbacks,
    TaskLookup,
    TaskPlanLinks,
    TaskQueueStats,
    TaskStatePredicates,
    TurnExecutionState,
)


def _static_protocol_conformance_checks() -> None:
    """Mypy-checked static conformance assignments (never called at runtime; C02, C09)."""
    _stores: AgentStores = cast(AgentStoreRegistry, None)
    _pending: PendingWorkState = cast(AgentPendingWorkState, None)
    _turn: TurnExecutionState = cast(AgentTurnExecutionState, None)
    _strands: StrandsRuntimeParts = cast(AgentStrandsRuntimeState, None)
    _p1: Protocol1Collaborators = cast(AgentProtocol1Collaborators, None)
    _callbacks: TaskLifecycleCallbacks = cast(TaskLifecycleCallbackRegistry, None)
    _inbox: DeferredInboxView = cast(DeferredMessageInbox, None)
    _identity: AgentIdentity = cast(UniversalAgent, None)
    _settings: AgentSettingsView = cast(UniversalAgent, None)
    _schedule_settings: ScheduleSettingsView = cast(UniversalAgent, None)
    _stores_host: AgentStoresHost = cast(UniversalAgent, None)
    _pending_work_host: AgentPendingWorkHost = cast(UniversalAgent, None)
    _agent_context: AgentContext = cast(UniversalAgent, None)
    _host: HostRuntime = cast(AgentProcessHost, None)
    _tm_lookup: TaskLookup = cast(TaskManager, None)
    _tm_queue: TaskQueueStats = cast(TaskManager, None)
    _tm_predicates: TaskStatePredicates = cast(TaskManager, None)
    _tm_commands: TaskCommands = cast(TaskManager, None)
    _tm_plans: TaskPlanLinks = cast(TaskManager, None)
    _tm_cb_host: TaskLifecycleCallbackHost = cast(TaskManager, None)
    del (
        _stores,
        _pending,
        _turn,
        _strands,
        _p1,
        _callbacks,
        _inbox,
        _identity,
        _settings,
        _schedule_settings,
        _stores_host,
        _pending_work_host,
        _agent_context,
        _host,
        _tm_lookup,
        _tm_queue,
        _tm_predicates,
        _tm_commands,
        _tm_plans,
        _tm_cb_host,
    )


def test_state_holder_repr_does_not_dump_internal_fields() -> None:
    """State holders use repr=False so logs/tracebacks never leak clients or stores (C05)."""
    secret_sentinel = "SECRET_MODEL_CLIENT_TOKEN_XYZ"
    callbacks = TaskLifecycleCallbackRegistry()
    callbacks.add_archive_callback(lambda _tid, _status: None)
    callbacks.add_release_callback(lambda _tid, _reason: None)
    lineage = ArchivedLineageCache()
    lineage.remember("task-1", secret_sentinel)
    holders = (
        AgentStoreRegistry(conversation_store=cast(Any, secret_sentinel)),
        AgentPendingWorkState(provider_cooldown={"token": secret_sentinel}),
        AgentTurnExecutionState(lead_steering_coordinator=cast(Any, secret_sentinel)),
        AgentStrandsRuntimeState(strands_model=secret_sentinel),
        AgentProtocol1Collaborators(work_bridge=cast(Any, secret_sentinel)),
        AgentWorkerPoolState(snapshot={"secret": secret_sentinel}),
        AgentRuntimeHousekeepingState(stop_reasons_by_task_id={"t1": secret_sentinel}),
        callbacks,
        lineage,
    )
    for holder in holders:
        rendered = repr(holder)
        assert secret_sentinel not in rendered
        assert "conversation_store" not in rendered
        assert "strands_model" not in rendered
        assert "work_bridge" not in rendered
        assert "_entries" not in rendered
        assert "_archive_callbacks" not in rendered
        assert "_release_callbacks" not in rendered


def test_archived_lineage_cache_eviction() -> None:
    """ArchivedLineageCache evicts oldest entries past maxsize and refreshes recency on overwrite (C03, C10)."""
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


def test_lifecycle_callback_registry_deduplicates_and_isolates_failures(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """TaskLifecycleCallbackRegistry deduplicates registrations and isolates callback errors (C11, C15)."""
    registry = TaskLifecycleCallbackRegistry()
    seen: list[tuple[str, str]] = []

    def bad_archive(_task_id: str, _status: str) -> None:
        raise RuntimeError("boom")

    def good_archive(task_id: str, status: str) -> None:
        seen.append((task_id, status))

    registry.add_archive_callback(bad_archive)
    registry.add_archive_callback(good_archive)
    registry.add_archive_callback(good_archive)
    registry.run_archive_callbacks("t1", "completed", logger=logging.getLogger("test.cb"))
    assert seen == [("t1", "completed")]

    custody_seen: list[str] = []

    def bad_custody(_task_id: str) -> None:
        raise RuntimeError("custody-boom")

    registry.add_custody_confirmed_callback(bad_custody)
    registry.add_custody_confirmed_callback(custody_seen.append)
    registry.add_custody_confirmed_callback(custody_seen.append)
    with caplog.at_level(logging.ERROR):
        registry.run_custody_confirmed_callbacks("t2")
    assert custody_seen == ["t2"]
    assert "event=task_custody_confirmed_callback_failed" in caplog.text

    terminal_seen: list[tuple[str, ProgressState, str]] = []
    registry.add_terminal_callback(lambda tid, st, ts: terminal_seen.append((tid, st, ts)))
    registry.run_terminal_callbacks("t3", ProgressState.FAILED, "2026-01-01T00:00:00Z")
    assert terminal_seen == [("t3", ProgressState.FAILED, "2026-01-01T00:00:00Z")]

    release_seen: list[tuple[str, str | None]] = []
    registry.add_release_callback(lambda tid, reason: release_seen.append((tid, reason)))
    registry.run_release_callbacks("t4", "reassigned")
    assert release_seen == [("t4", "reassigned")]


def test_housekeeping_state_consume_stop_reason() -> None:
    state = AgentRuntimeHousekeepingState(stop_reasons_by_task_id={"task-1": "user_cancelled"})
    assert state.consume_stop_reason("task-1") == "user_cancelled"
    assert state.consume_stop_reason("task-1") is None


def test_universal_agent_repr_and_model_dump_exclude_runtime_holders(tmp_path: Path) -> None:
    """New public runtime fields on UniversalAgent are excluded from repr() and model_dump() (C05)."""
    secret_sentinel = "SECRET_CONVERSATION_STORE_VALUE_999"
    agent = UniversalAgent.model_construct(
        id="agent_repr_check",
        name="repr-check",
        task_manager=TaskManager(db_path=str(tmp_path / "tasks.db")),
        stores=AgentStoreRegistry(conversation_store=cast(Any, secret_sentinel)),
    )
    rendered = repr(agent)
    for forbidden in (
        secret_sentinel,
        "stores=",
        "pending_work=",
        "turn_execution=",
        "strands_runtime=",
        "protocol1=",
        "worker_pool_state=",
        "runtime_housekeeping=",
        "logger=",
        "started_at=",
        "should_exit=",
    ):
        assert forbidden not in rendered
    dumped = agent.model_dump()
    for field_name in (
        "stores",
        "pending_work",
        "turn_execution",
        "strands_runtime",
        "protocol1",
        "worker_pool_state",
        "runtime_housekeeping",
        "logger",
        "started_at",
        "should_exit",
    ):
        assert field_name not in dumped


def test_task_manager_archived_lineage_survives_snapshot_restore_and_adoption_merge(
    tmp_path: Path,
) -> None:
    """In-process archived_lineage stays intact across real snapshot restore and adoption merge (C10)."""
    db_path = str(tmp_path / "lineage_restore.db")
    origin = TaskManager(db_path=db_path)
    origin.set_owner_identity("worker_1", "Worker 1", "team_1", "Worker")
    origin.add_task(
        Task(task_id="task-adopted", task_type=MessageMetaType.REQUEST, problem_statement="Adopted work"),
        MessageHeader(),
        MessageMeta(),
        owner_person_id="person_1",
    )

    receiver = TaskManager(db_path=db_path)
    receiver.set_owner_identity("worker_2", "Worker 2", "team_1", "Worker")
    receiver.add_task(
        Task(task_id="task-own", task_type=MessageMetaType.REQUEST, problem_statement="Own work"),
        MessageHeader(),
        MessageMeta(),
        owner_person_id="person_1",
    )
    receiver.archived_lineage.remember("task-earlier-archived", "archive-row-42")

    # Restore own snapshot: archived_lineage is in-process (not persisted) and must survive untouched.
    assert receiver.runtime_snapshot_coordinator.restore_runtime_state() is not None
    assert receiver.archived_lineage.lookup("task-earlier-archived") == "archive-row-42"

    # Adoption merge of worker_1's saved snapshot must also keep archived_lineage intact.
    adopted = receiver.runtime_snapshot_coordinator.adopt_tasks_from_owner("worker_1", ["task-adopted"])
    assert adopted is not None
    assert receiver.get_task_info("task-adopted") is not None
    assert receiver.get_task_info("task-own") is not None
    assert receiver.archived_lineage.lookup("task-earlier-archived") == "archive-row-42"

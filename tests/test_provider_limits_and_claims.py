"""Provider limits on delegated work, and claim-based retry counting, with real SQLite stores."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
)
from custom_agents.provider_limits import (
    PROVIDER_LIMIT_COOLDOWN_EVENT,
    ProviderCooldownScheduled,
    ProviderLimitExhausted,
    handle_delegated_provider_limit,
)
from custom_messages.contracts.delegated_work_v1 import (
    DelegatedTaskClaimedV1,
    TaskFailureCategory,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import TurnActionOutboxRecord
from custom_messages.contracts.task_v1 import Task, TaskHistoryEntry
from custom_messages.enums import MessageMetaType, ProgressState
from runtime_settings.worker_pools import WorkerPoolsConfig
from storage import resolve_storage_settings
from storage.worker_pool_repository import WorkerPoolRepository


class _Runtime:
    async def run(self, fn, *args, **kwargs):
        return fn(*args, **kwargs)


class _Overloaded(Exception):
    status_code = 429


def _worker(tmp_path, history_events: int = 0):
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "w.db")}})
    history = [
        TaskHistoryEntry(summary="waited", details={"event": PROVIDER_LIMIT_COOLDOWN_EVENT})
        for _ in range(history_events)
    ]
    task = Task(task_id="sub_1", parent_task_id="parent_1", task_type=MessageMetaType.REQUEST, execution_history=history)
    states: list = []
    entries: list = []
    manager = SimpleNamespace(
        storage_settings=storage,
        operations_runtime=_Runtime(),
        append_history_entry=lambda task_id, summary, **kwargs: entries.append(kwargs.get("details")),
        update_main_task_state=lambda task_id, state, ts: states.append(state) or True,
    )
    agent = SimpleNamespace(
        id="worker_1",
        team_id="team_t",
        named_agent_type="WebResearchAgent",
        model_provider="litellm",
        model_id="model-x",
        task_manager=manager,
        logger=logging.getLogger("provider-test"),
        pending_work=AgentPendingWorkState(
            provider_cooldown_until=None,
            provider_cooldown=None,
        ),
        schedule_provider_cooldown_retry=AsyncMock(),
    )
    return agent, SimpleNamespace(task=task), states, entries, storage


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setattr(
        "custom_agents.worker_pool_settings.current_worker_pool_settings",
        lambda _agent: WorkerPoolsConfig(provider_limit={"cooldown_seconds": 10, "max_cooldown_seconds": 25, "max_retries": 2}),
    )


@pytest.mark.asyncio
async def test_a_provider_limit_pauses_the_task_and_holds_new_work(tmp_path):
    agent, task_info, states, entries, storage = _worker(tmp_path)
    with pytest.raises(ProviderCooldownScheduled):
        await handle_delegated_provider_limit(agent, task_info=task_info, error=_Overloaded("rate limited"))
    assert states == [ProgressState.PAUSED]
    assert entries[0]["event"] == PROVIDER_LIMIT_COOLDOWN_EVENT and entries[0]["delay_seconds"] == 10
    assert agent.pending_work.provider_cooldown_until > time.monotonic()
    agent.schedule_provider_cooldown_retry.assert_awaited_once()
    events = WorkerPoolRepository(storage).provider_limit_events("team_t", since=datetime(2000, 1, 1, tzinfo=timezone.utc))
    assert [(e.agent_type, e.status_code) for e in events] == [("WebResearchAgent", 429)]


@pytest.mark.asyncio
async def test_retries_used_up_fail_the_task_with_a_typed_reason(tmp_path):
    agent, task_info, states, _entries, _ = _worker(tmp_path, history_events=2)
    with pytest.raises(ProviderLimitExhausted) as raised:
        await handle_delegated_provider_limit(agent, task_info=task_info, error=_Overloaded("x"))
    failure = raised.value.failure
    assert failure.category == TaskFailureCategory.PROVIDER_LIMITED
    assert (failure.provider, failure.model_id, failure.status_code, failure.attempts) == ("litellm", "model-x", 429, 2)
    assert states == []


@pytest.mark.asyncio
async def test_provider_limit_cooldown_records_executed_tool_calls_before_pausing(tmp_path):
    from custom_agents.turn_work_notes import (
        ENDED_BY_PROVIDER_COOLDOWN,
        TURN_WORK_EVENT,
        turn_work_notes,
    )
    from custom_agents.task_manager import TaskManager

    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "work.db")}})
    manager = TaskManager(storage_settings=storage)
    manager.set_owner_identity("worker_1", "Worker", "team_t", "WebResearchAgent")
    task = Task(
        task_id="sub_1",
        parent_task_id="parent_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Fetch and write report",
    )
    manager.add_task(
        task,
        MessageHeader(from_agent_id="lead"),
        MessageMeta(),
        owner_person_id="person_1",
    )
    manager.update_main_task_state("sub_1", ProgressState.IN_PROGRESS, datetime.now(timezone.utc).isoformat())
    task_info = manager.get_task_info("sub_1")
    assert task_info is not None

    strands_messages = [
        {"role": "user", "content": [{"text": "prompt"}]},
        {
            "role": "assistant",
            "content": [
                {"toolUse": {"toolUseId": "tc_1", "name": "file_write", "input": {"path": "report.md"}}}
            ],
        },
        {
            "role": "user",
            "content": [
                {"toolResult": {"toolUseId": "tc_1", "status": "success", "content": [{"text": "written"}]}}
            ],
        },
    ]
    agent = SimpleNamespace(
        id="worker_1",
        name="Worker",
        team_id="team_t",
        named_agent_type="WebResearchAgent",
        model_provider="litellm",
        model_id="model-x",
        task_manager=manager,
        logger=logging.getLogger("provider-test"),
        strands_runtime=SimpleNamespace(strands_agent=SimpleNamespace(messages=strands_messages)),
        pending_work=AgentPendingWorkState(
            provider_cooldown_until=None,
            provider_cooldown=None,
        ),
        schedule_provider_cooldown_retry=AsyncMock(),
    )

    with pytest.raises(ProviderCooldownScheduled):
        await handle_delegated_provider_limit(agent, task_info=task_info, error=_Overloaded("rate limited"))

    saved_notes = turn_work_notes(manager.get_task("sub_1"))
    assert len(saved_notes) == 1
    assert saved_notes[0].details["event"] == TURN_WORK_EVENT
    assert saved_notes[0].details["ended_by"] == ENDED_BY_PROVIDER_COOLDOWN
    assert saved_notes[0].details["started_wait"] is False
    assert [c["tool"] for c in saved_notes[0].details["tool_calls"]] == ["file_write"]
    assert manager.count_started_waits("sub_1") == 0
    assert "called `file_write` (success)" in manager.render_earlier_turn_work_markdown("sub_1")


@pytest.mark.asyncio
async def test_provider_limit_cooldown_skips_duplicate_note_when_failover_already_recorded_it(tmp_path):
    from custom_agents.turn_work_notes import (
        ENDED_BY_FAILOVER_REQUEUE,
        TURN_WORK_EVENT,
        note_details,
    )

    agent, task_info, _states, entries, _storage = _worker(tmp_path)
    task_info.task.execution_history.append(
        TaskHistoryEntry(
            summary="recorded before failover",
            details=note_details(
                tool_calls=[{"tool": "file_write", "input": "report.md", "status": "success"}],
                sent=[],
                started_wait=False,
                ended_by=ENDED_BY_FAILOVER_REQUEUE,
            ),
        )
    )
    agent.strands_runtime = SimpleNamespace(
        strands_agent=SimpleNamespace(
            messages=[
                {
                    "role": "assistant",
                    "content": [
                        {"toolUse": {"toolUseId": "tc_1", "name": "file_write", "input": {"path": "report.md"}}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"toolResult": {"toolUseId": "tc_1", "status": "success", "content": [{"text": "ok"}]}}
                    ],
                },
            ]
        )
    )

    with pytest.raises(ProviderCooldownScheduled):
        await handle_delegated_provider_limit(agent, task_info=task_info, error=_Overloaded("rate limited"))

    assert [e.get("event") for e in entries] == [PROVIDER_LIMIT_COOLDOWN_EVENT]
    assert not any(e.get("event") == TURN_WORK_EVENT for e in entries)


# -- claims on the requester ---------------------------------------------------------


def _claim(worker: str, task_id: str = "sub_1") -> DelegatedTaskClaimedV1:
    return DelegatedTaskClaimedV1(
        claim_id=f"claim:{task_id}:{worker}",
        team_id="team_t",
        task_id=task_id,
        parent_task_id="parent_1",
        worker_agent_id=worker,
        worker_agent_name=worker,
        claimed_at_utc=datetime.now(timezone.utc),
    )


def _requester(tmp_path, monkeypatch, *, retries: int = 1):
    from custom_agents.delegated_work_runtime import record_publication
    from custom_agents.task_manager import TaskManager

    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "r.db")}})
    lifecycle = TaskManager(storage_settings=storage)
    lifecycle.set_owner_identity("lead", "lead", "team_t", "TeamArchitect")
    subtask = SimpleNamespace(task=Task(task_id="sub_1", parent_task_id="parent_1", task_type=MessageMetaType.REQUEST), state=ProgressState.ACCEPTED)
    manager = SimpleNamespace(storage_settings=storage, operations_runtime=_Runtime(), runtime_state_store=lifecycle.runtime_state_store, get_task_from_db=lifecycle.get_task_from_db, get_task_info=lambda task_id: subtask if task_id == "sub_1" else None, get_pending_subtasks=lambda: [subtask], get_parent_task_id=lambda task_id: "parent_1" if task_id == "sub_1" else None, is_terminal_state=lambda state: state in {ProgressState.COMPLETED, ProgressState.FAILED, ProgressState.CANCELLED}, is_execution_cancelled=lambda task_id: False, append_history_entry=lambda *args, **kwargs: None, update_task_result=lambda task_id, update: subtask, runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda task_id: "parent_1"))
    fail_subtask_spy = AsyncMock()
    monkeypatch.setattr(
        "custom_agents.subtask_watchdog_runtime._fail_subtask_and_reconcile_parent",
        fail_subtask_spy,
    )
    agent = SimpleNamespace(
        id="lead",
        name="lead",
        team_id="team_t",
        task_manager=manager,
        logger=logging.getLogger("claim-test"),
        team_comms=SimpleNamespace(send_message=AsyncMock()),
        protocol1=AgentProtocol1Collaborators(work_bridge=SimpleNamespace(send_task_stop=AsyncMock())),
        fail_subtask_spy=fail_subtask_spy,
    )
    monkeypatch.setattr(
        "custom_agents.worker_pool_settings.current_worker_pool_settings",
        lambda _agent: WorkerPoolsConfig(max_retries_after_worker_loss=retries),
    )
    record_publication(agent, subtask_id="sub_1", parent_task_id="parent_1", named_agent_type="WebResearchAgent", target_agent_name=None, publish_sequence=3)
    return agent


@pytest.mark.asyncio
async def test_claims_record_the_holder_and_moves_until_the_retry_limit(tmp_path, monkeypatch):
    from custom_agents.delegated_work_runtime import (
        delegated_tasks,
        handle_delegated_task_claimed,
    )

    agent = _requester(tmp_path, monkeypatch, retries=1)
    for worker in ("w1", "w2"):
        await handle_delegated_task_claimed(agent, claim=_claim(worker), msg_header=MessageHeader(from_agent_id=worker), msg_meta=None)
    record = delegated_tasks(agent).get("team_t", "sub_1")
    assert (record.holder_agent_id, record.interruptions) == ("w2", 1)
    agent.fail_subtask_spy.assert_not_awaited()
    # A second move exceeds one automatic retry: stop the holder and fail the task.
    await handle_delegated_task_claimed(agent, claim=_claim("w3"), msg_header=MessageHeader(from_agent_id="w3"), msg_meta=None)
    agent.fail_subtask_spy.assert_awaited_once()
    stop = agent.protocol1.work_bridge.send_task_stop.await_args.kwargs
    assert stop["holder_agent_id"] == "w3"
    assert stop["task_id"] == "sub_1"


@pytest.mark.asyncio
async def test_a_move_after_a_drain_hand_back_does_not_count_as_a_lost_worker(tmp_path, monkeypatch):
    """A worker whose process runs another message contract hands its task back without any fault
    (custom_agents.contract_drain). The lead saved that hand-back with its cause in the team's database
    before it sent the task out again, so the requester reads why its task moved: such a move is
    recorded, but does not count toward the retries after a lost worker, and the task's history says
    why it moved."""

    from custom_agents.delegated_work_runtime import (
        delegated_tasks,
        handle_delegated_task_claimed,
    )
    from custom_messages.contracts.worker_handback_v1 import (
        WIND_DOWN_OTHER_CONTRACT,
        HandedBackTaskV1,
        WorkerHandbackRecord,
        WorkerLeaseLossEvidenceV1,
        handback_identity,
    )
    from storage.worker_handback_repository import WorkerHandbackRepository

    agent = _requester(tmp_path, monkeypatch, retries=1)
    history: list[str] = []
    agent.task_manager.append_history_entry = lambda task_id, summary, **kwargs: history.append(summary)
    await handle_delegated_task_claimed(agent, claim=_claim("w1"), msg_header=MessageHeader(from_agent_id="w1"), msg_meta=None)
    WorkerHandbackRepository(agent.task_manager.storage_settings).record(WorkerHandbackRecord(
        handback_id=handback_identity(worker_agent_id="w1", launch_id="launch_w1", task_id="sub_1"),
        team_id="team_t", worker_agent_id="w1", worker_named_agent_type="WebResearchAgent",
        evidence=WorkerLeaseLossEvidenceV1(launch_id="launch_w1", lease_lost_at_utc=datetime.now(timezone.utc),
                                           reason="Its process runs another message contract.",
                                           cause=WIND_DOWN_OTHER_CONTRACT),
        handed_back=HandedBackTaskV1(
            task_id="sub_1", disposition="not_started", prior_state="accepted",
            task=Task(task_id="sub_1", parent_task_id="parent_1", task_type=MessageMetaType.REQUEST),
            header=MessageHeader(from_agent_id="lead"), meta=MessageMeta())))
    await handle_delegated_task_claimed(agent, claim=_claim("w2"), msg_header=MessageHeader(from_agent_id="w2"), msg_meta=None)
    record = delegated_tasks(agent).get("team_t", "sub_1")
    assert (record.holder_agent_id, record.holders, record.interruptions) == ("w2", ["w1", "w2"], 0)
    assert "another message contract" in history[-1] and "was lost" not in history[-1]
    # Its next worker is lost (no hand-back): that move counts, and one is still within one automatic retry.
    await handle_delegated_task_claimed(agent, claim=_claim("w3"), msg_header=MessageHeader(from_agent_id="w3"), msg_meta=None)
    assert delegated_tasks(agent).get("team_t", "sub_1").interruptions == 1
    assert "was lost" in history[-1]
    agent.fail_subtask_spy.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_claim_not_sent_by_its_worker_is_ignored(tmp_path, monkeypatch):
    from custom_agents.delegated_work_runtime import (
        delegated_tasks,
        handle_delegated_task_claimed,
    )

    agent = _requester(tmp_path, monkeypatch)
    await handle_delegated_task_claimed(agent, claim=_claim("w1"), msg_header=MessageHeader(from_agent_id="someone_else"), msg_meta=None)
    assert delegated_tasks(agent).get("team_t", "sub_1").holder_agent_id is None


# -- tasks sent to one named worker --------------------------------------------------


def _publish(agent, task_id: str, *, worker_name=None, sequence=5):
    from custom_agents.delegated_work_runtime import record_publication

    return record_publication(
        agent,
        subtask_id=task_id,
        parent_task_id="parent_1",
        named_agent_type="WebResearchAgent",
        target_agent_name=worker_name,
        publish_sequence=sequence,
    )


def _subtask_info(task_id: str, *, route: str, worker_name=None):
    from custom_messages.contracts.routing_v1 import MessageMeta

    return SimpleNamespace(
        task=Task(task_id=task_id, parent_task_id="parent_1", task_type=MessageMetaType.REQUEST),
        header=MessageHeader(from_agent_id="lead", to_routing_path=route),
        meta=MessageMeta(to_named_agent_type="WebResearchAgent", to_agent_name=worker_name),
    )


def _delegation_action(task_id: str, status: str) -> TurnActionOutboxRecord:
    return TurnActionOutboxRecord(
        action_id=f"act_{task_id}", batch_id="batch", source_task_id="parent_1", action_index=0,
        action_type="delegate_task", payload_json={}, status=status, phase="publish",
        side_effects={"delegated_task_id": task_id},
    )


@pytest.mark.asyncio
async def test_a_stop_for_a_shared_queue_task_is_never_published_into_the_queue(tmp_path, monkeypatch):
    from custom_agents.delegated_work_runtime import stop_delegated_task

    agent = _requester(tmp_path, monkeypatch)
    reached = await stop_delegated_task(
        agent,
        parent_task_id="parent_1",
        subtask_info=_subtask_info("sub_1", route="team_t_WebResearchAgent"),
        reason="no longer needed",
    )
    # Unclaimed pool task stop goes directly to team_services (work.team), never to a shared queue.
    assert reached
    agent.team_comms.send_message.assert_not_awaited()
    sent = agent.protocol1.work_bridge.send_task_stop.await_args.kwargs
    assert sent["holder_agent_id"] is None
    assert sent["task_id"] == "sub_1"


def test_bubbled_subtask_provider_cooldowns_do_not_inflate_parent_count(tmp_path) -> None:
    """PR #256: bubbled worker provider_limit_cooldown entries never count against the parent's retry budget."""

    from custom_agents.provider_limits import (
        PROVIDER_LIMIT_COOLDOWN_EVENT,
        _cooldowns_so_far,
    )
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task, TaskHistoryEntry
    from custom_messages.enums import (
        MessageMetaType,
        TaskHistoryImportance,
        TaskHistoryType,
    )
    from custom_messages.records.task_results import TaskResultUpdate

    manager = TaskManager(db_path=str(tmp_path / "limits_bubble.db"))
    manager.set_owner_identity("lead", "Lead", "team_t", "TeamArchitect")
    assert manager.add_task(
        Task(task_id="root_lim", task_type=MessageMetaType.REQUEST, problem_statement="root"),
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(msg_correlation_id="c_root", conversation_id="conv_lim"),
        owner_person_id=None,
    )
    assert manager.add_subtask(
        "root_lim",
        Task(
            task_id="child_lim",
            parent_task_id="root_lim",
            task_type=MessageMetaType.REQUEST,
            problem_statement="child",
        ),
        MessageHeader(from_agent_id="lead", to_routing_path="team_t_Worker"),
        MessageMeta(msg_correlation_id="c_child", conversation_id="conv_lim", to_named_agent_type="Worker"),
    )
    worker_cooldowns = [
        TaskHistoryEntry(
            summary=f"worker cooldown {idx}",
            entry_type=TaskHistoryType.ERROR_EVENT,
            importance=TaskHistoryImportance.HIGH,
            details={"event": PROVIDER_LIMIT_COOLDOWN_EVENT},
        )
        for idx in range(3)
    ]
    assert manager.update_task_result("child_lim", TaskResultUpdate(execution_history=worker_cooldowns)) is not None
    manager.bubble_subtask_result("root_lim", "child_lim")

    root_info = manager.get_task_info("root_lim")
    assert root_info is not None
    assert any(
        (entry.details or {}).get("event") == PROVIDER_LIMIT_COOLDOWN_EVENT
        for entry in root_info.task.execution_history
    )
    assert _cooldowns_so_far(root_info) == 0

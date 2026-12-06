"""Complete real Objective schedule payloads without relying on delivery metadata."""

from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from custom_agents import task_message_runtime
from custom_agents.schedule_store import ScheduleStore
from custom_messages.enums import (
    ObjectiveHealthDisposition,
    ProgressState,
)
from custom_tools.providers.objective_work import _build_objective_work_schedule
from tests.broker_access_support import (
    forget_task_context_keys,
    use_broker_authority_verifier,
    use_scheduler_key,
)
from test_objective_work_sessions import _manager, _objective
from test_turn_action_outbox import _make_agent


@pytest.fixture(autouse=True)
def _signed_task_contexts(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    use_scheduler_key(monkeypatch)
    use_broker_authority_verifier()
    yield
    forget_task_context_keys()


def _checkpointed_timer(tmp_path, *, schedule_changes=None):
    manager = _manager(tmp_path, policy=True)
    manager.set_owner_identity("manager", "Manager", "test_team", "TeamArchitect")
    # A scheduled run starts with scheduler identity; an admitted gateway
    # request cannot be turned into another request when constructing the timer.
    task, objective = _objective(manager, schedule_id="objective-timer")
    coordinator = manager.objective_work_coordinator
    policy = coordinator.enable_policy(
        objective.objective_id,
        profile_name="daily",
        accepted_by_task_id=task.task_id,
        acceptance_summary="Daily work",
        owner_canonical_user_id="objective-user",
    )
    agent = _make_agent(tmp_path, task_manager=manager)
    agent._schedule_store = ScheduleStore(db_path=manager._db_path)
    info = manager.get_task_info(task.task_id)
    schedule = _build_objective_work_schedule(
        agent,
        current=info,
        policy=policy,
        schedule_id="objective-timer",
    )
    if schedule_changes:
        schedule = schedule.model_copy(update=schedule_changes)
    agent._schedule_store.add(schedule)
    coordinator.set_schedule(objective.objective_id, schedule_id=schedule.schedule_id)
    session = coordinator.start_session(objective.objective_id, task_id=task.task_id)
    checkpoint = coordinator.checkpoint(
        session.session_id,
        observe="Saved work",
        orient="More evidence needed",
        decide="Continue next session",
        act="Preserve plan",
        health=ObjectiveHealthDisposition.ON_TRACK,
    )
    info.meta = schedule.payload_meta.model_copy(deep=True)
    info.meta.objective_work_session_id = session.session_id
    return agent, info, coordinator.session_for_task(task.task_id), checkpoint


@pytest.mark.asyncio
async def test_a_schedule_removed_while_the_session_finishes_is_not_recreated(tmp_path, caplog, monkeypatch):
    """Recording the checkpoint used to save the whole schedule it had read, recreating a deleted one (2026-10-17)."""
    from storage.schedule_repository import RowWrite

    agent, info, session, checkpoint = _checkpointed_timer(tmp_path)
    manager = agent.task_manager
    store = agent._schedule_store
    edit = store.edit_schedule_memory

    def removed_first(schedule_id, *args, **kwargs):
        # Removed by another authorized path after the completion checked it.
        store._repository.write_locked(schedule_id, lambda _row: RowWrite(delete=True))
        return edit(schedule_id, *args, **kwargs)

    monkeypatch.setattr(store, "edit_schedule_memory", removed_first)
    agent._strands_agent = SimpleNamespace(invoke_async=AsyncMock(), messages=[])
    agent._conversation_store = None
    object.__setattr__(agent, "_refresh_self_agent_state", AsyncMock())
    object.__setattr__(agent, "_notify_context_after_turn", AsyncMock())

    assert await task_message_runtime._check_and_process_next_task(agent)

    saved = manager.get_task_from_db(info.task.task_id, owner_agent_id=agent.id)
    assert saved["main_task"].task_state[-1][0] == ProgressState.FAILED
    assert store.get_row("objective-timer") is None
    assert checkpoint in manager.objective_work_repository.list_checkpoints(
        session.objective_id, owner_agent_id=session.owner_agent_id
    )
    assert any(
        "objective_work_completion_rejected" in record.message and "reason=schedule_missing" in record.message
        for record in caplog.records
    )

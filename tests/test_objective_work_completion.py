"""Complete real Objective schedule payloads without relying on delivery metadata."""

import contextlib
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from custom_agents import task_message_runtime
from custom_agents.schedule_store import ScheduleStore
from custom_messages.enums import (
    ObjectiveHealthDisposition,
    MessageMetaType,
    ProgressState,
    SystemScheduleKind,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_tools.providers.objective_work import _build_objective_work_schedule
from tests.broker_access_support import forget_task_context_keys, use_scheduler_key
from test_objective_work_sessions import _manager, _objective
from test_turn_action_outbox import _make_agent


@pytest.fixture(autouse=True)
def _signed_task_contexts(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    use_scheduler_key(monkeypatch)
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
@pytest.mark.parametrize(
    "failure",
    [
        None,
        "schedule_missing",
        "owner_mismatch",
        "team_mismatch",
        "policy_mismatch",
        "checkpoint_mismatch",
        "objective_mismatch",
        "schedule_kind_mismatch",
        "policy_owner_mismatch",
    ],
)
async def test_completion_finishes_or_fails_cleanly_and_frees_queue_capacity(
    tmp_path, caplog, failure
):
    changes = {}
    if failure == "objective_mismatch":
        changes["objective_id"] = "another-objective"
    elif failure == "schedule_kind_mismatch":
        changes["system_schedule_kind"] = SystemScheduleKind.HEARTBEAT_LAUNCHER
    agent, info, session, checkpoint = _checkpointed_timer(
        tmp_path, schedule_changes=changes
    )
    manager = agent.task_manager
    coordinator = manager.objective_work_coordinator
    before = agent._schedule_store.get_scheduled_message("objective-timer").model_dump(
        mode="json"
    )
    # The person the message names is never used; the recorded owner decides.
    info.meta.gateway_context.canonical_user_id = "another-owner"
    if failure == "schedule_missing":
        coordinator.set_schedule(session.objective_id, schedule_id="missing")
    elif failure == "owner_mismatch":
        info.owner_person_id = "another-owner"
    elif failure == "team_mismatch":
        agent.team_id = "another-team"
    elif failure == "policy_mismatch":
        session.policy_id = "another-policy"
        manager.objective_work_repository.save_session(session)
    elif failure == "policy_owner_mismatch":
        policy = manager.objective_work_repository.get_policy(
            session.objective_id, owner_agent_id=session.owner_agent_id
        )
        policy.owner_canonical_user_id = "another-owner"
        manager.objective_work_repository.save_policy(policy)
    elif failure == "checkpoint_mismatch":
        session.checkpoint_id = "missing-checkpoint"
        manager.objective_work_repository.save_session(session)
    agent._strands_agent = SimpleNamespace(invoke_async=AsyncMock(), messages=[])
    agent._conversation_store = None
    object.__setattr__(agent, "_refresh_self_agent_state", AsyncMock())
    object.__setattr__(agent, "_notify_context_after_turn", AsyncMock())
    assert manager.add_task(
        Task(
            task_id="next-task",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Continue work",
        ),
        MessageHeader(),
        MessageMeta(),
        owner_person_id=None,
    )
    assert await task_message_runtime._check_and_process_next_task(agent)
    agent._strands_agent.invoke_async.assert_not_awaited()
    assert manager.get_task_info(info.task.task_id) is None
    saved = manager.get_task_from_db(info.task.task_id, owner_agent_id=agent.id)
    assert saved["main_task"].task_state[-1][0] == (
        ProgressState.FAILED if failure else ProgressState.COMPLETED
    )
    assert manager.can_start_new_task()
    assert manager.get_next_task_to_process() == "next-task"
    assert manager.get_objective(session.objective_id).status.value == (
        "blocked" if failure else "active"
    )
    assert checkpoint in manager.objective_work_repository.list_checkpoints(
        session.objective_id,
        owner_agent_id=session.owner_agent_id,
    )
    assert not any(record.exc_info for record in caplog.records)
    if failure:
        warnings = [
            record
            for record in caplog.records
            if "objective_work_completion_rejected" in record.message
        ]
        assert len(warnings) == 1
        assert f"reason={failure}" in warnings[0].message
        response = agent.team_comms.send_message.call_args.kwargs["message"].msg_content
        assert response.task_state[-1][0] == ProgressState.FAILED
        assert "Saved checkpoints were kept" in response.answer
        assert (
            agent._schedule_store.get_scheduled_message("objective-timer").model_dump(
                mode="json"
            )
            == before
        )
    else:
        assert (
            agent._schedule_store.get_scheduled_message(
                "objective-timer"
            ).schedule_memory.ledger.total_runs
            == 1
        )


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


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres]),
    ]
)
def _objective_work_repo(tmp_path, request):
    import os
    from uuid import uuid4

    from storage.config import resolve_storage_settings
    from storage.objective_work_repository import create_objective_work_repository

    if request.param == "sqlite":
        settings = resolve_storage_settings(
            {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "objective_work.db")}}
        )
        yield "sqlite", create_objective_work_repository(settings)
        return

    from psycopg.conninfo import make_conninfo

    from storage.postgres_connection import connect_postgres

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("Set LIVE_TEST_POSTGRES_DSN to a disposable database to run PostgreSQL checkpoint tests.")
    schema = "objective_work_cp_" + uuid4().hex
    with connect_postgres(dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    try:
        settings = resolve_storage_settings(
            {"backend": "postgres", "postgres": {"dsn": make_conninfo(dsn, options=f"-csearch_path={schema}")}}
        )
        yield "postgres", create_objective_work_repository(settings)
    finally:
        with connect_postgres(dsn) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


def test_a4_get_checkpoint_reads_by_primary_key_and_enforces_owner_scope(_objective_work_repo) -> None:
    """A4: get_checkpoint reads by primary key on SQLite and PostgreSQL and enforces owner scoping."""

    from custom_messages.records.objectives import ObjectiveWorkCheckpoint

    backend, repo = _objective_work_repo
    cp_owner1 = ObjectiveWorkCheckpoint(
        checkpoint_id="ckpt-pk-1",
        session_id="sess-1",
        policy_id="pol-1",
        objective_id="obj-1",
        owner_agent_id="owner-1",
        observe="Observed state 1",
        orient="Oriented 1",
        decide="Decided 1",
        act="Acted 1",
        health=ObjectiveHealthDisposition.ON_TRACK,
        created_at="2026-12-03T01:00:00+00:00",
    )
    cp_owner2 = cp_owner1.model_copy(
        update={
            "owner_agent_id": "owner-2",
            "observe": "Observed state 2",
        }
    )
    repo.save_checkpoint(cp_owner1)
    repo.save_checkpoint(cp_owner2)

    loaded_1 = repo.get_checkpoint("ckpt-pk-1", owner_agent_id="owner-1")
    loaded_2 = repo.get_checkpoint("ckpt-pk-1", owner_agent_id="owner-2")
    assert loaded_1 == cp_owner1
    assert loaded_2 == cp_owner2
    assert repo.get_checkpoint("ckpt-missing", owner_agent_id="owner-1") is None
    assert repo.get_checkpoint("", owner_agent_id="owner-1") is None
    assert repo.get_checkpoint("ckpt-pk-1", owner_agent_id="owner-3") is None
    with pytest.raises(ValueError, match="owner_agent_id"):
        repo.get_checkpoint("ckpt-pk-1", owner_agent_id="")

    # Verify owner_agent_id and checkpoint_id are enforced against "::" collisions in both directions.
    cp_delim = cp_owner1.model_copy(update={"checkpoint_id": "sub::ckpt-pk-1"})
    repo.save_checkpoint(cp_delim)
    assert repo.get_checkpoint("sub::ckpt-pk-1", owner_agent_id="owner-1") == cp_delim
    assert repo.get_checkpoint("ckpt-pk-1", owner_agent_id="owner-1::sub") is None
    cp_colliding = cp_owner1.model_copy(
        update={"owner_agent_id": "owner-1::sub", "checkpoint_id": "ckpt-pk-1", "observe": "Colliding owner"}
    )
    repo.save_checkpoint(cp_colliding)
    assert repo.get_checkpoint("sub::ckpt-pk-1", owner_agent_id="owner-1") is None
    assert repo.get_checkpoint("ckpt-pk-1", owner_agent_id="owner-1::sub") == cp_colliding

    # Verify get_checkpoint itself executes one primary-key lookup on both backends.
    recorded: list[tuple[str, tuple[object, ...]]] = []
    real_connect = repo._connect

    class _RecordingConn:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def execute(self, sql: str, params: tuple[object, ...] = ()) -> Any:
            recorded.append((sql, tuple(params)))
            return self._inner.execute(sql, params)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    @contextlib.contextmanager
    def _recording_connect():
        with real_connect() as inner:
            yield _RecordingConn(inner)

    repo._connect = _recording_connect
    try:
        assert repo.get_checkpoint("ckpt-pk-1", owner_agent_id="owner-1") == cp_owner1
    finally:
        repo._connect = real_connect

    assert len(recorded) == 1
    executed_sql, executed_params = recorded[0]
    assert "objective_work_checkpoints" in executed_sql

    with repo._connect() as conn:
        if backend == "sqlite":
            plan_rows = conn.execute(f"EXPLAIN QUERY PLAN {executed_sql}", executed_params).fetchall()
            plan_text = " ".join(str(row) for row in plan_rows)
            assert "SEARCH objective_work_checkpoints USING INDEX" in plan_text
            assert "checkpoint_record_id=?" in plan_text
        else:
            conn.execute("SET LOCAL enable_seqscan = off")
            plan_rows = conn.execute(f"EXPLAIN {executed_sql}", executed_params).fetchall()
            plan_text = " ".join(str(row[0]) for row in plan_rows)
            assert "objective_work_checkpoints_pkey" in plan_text


@pytest.mark.asyncio
async def test_a4_completion_succeeds_past_500_checkpoints_and_rejects_cross_objective_checkpoint(
    tmp_path,
) -> None:
    """A4: completion finds the session's checkpoint past 500 newer rows and rejects mismatched objectives."""

    from datetime import datetime, timedelta, timezone

    from custom_agents.objective_work_completion import (
        ObjectiveWorkCompletionError,
        prepare_objective_work_completion,
    )

    agent, info, session, checkpoint = _checkpointed_timer(tmp_path)
    manager = agent.task_manager
    repo = manager.objective_work_repository

    # Save 505 newer checkpoints for the same objective so list_checkpoints(..., limit=500) omits `checkpoint`.
    base_ts = datetime(2030, 1, 1, tzinfo=timezone.utc)
    for idx in range(505):
        newer = checkpoint.model_copy(
            update={
                "checkpoint_id": f"ckpt-newer-{idx:04d}",
                "session_id": f"sess-newer-{idx:04d}",
                "created_at": (base_ts + timedelta(seconds=idx)).isoformat(),
            }
        )
        repo.save_checkpoint(newer)

    newest_500 = repo.list_checkpoints(
        session.objective_id,
        owner_agent_id=session.owner_agent_id,
        limit=500,
    )
    assert len(newest_500) == 500
    assert all(item.checkpoint_id != checkpoint.checkpoint_id for item in newest_500)
    assert repo.get_checkpoint(checkpoint.checkpoint_id, owner_agent_id=session.owner_agent_id) == checkpoint

    # Cross-objective checkpoint with matching session_id must still be rejected as checkpoint_mismatch.
    other_obj_cp = checkpoint.model_copy(
        update={
            "checkpoint_id": "ckpt-wrong-objective",
            "objective_id": "another-objective",
        }
    )
    repo.save_checkpoint(other_obj_cp)
    mismatched_session = session.model_copy(update={"checkpoint_id": "ckpt-wrong-objective"})
    with pytest.raises(ObjectiveWorkCompletionError) as exc_info:
        prepare_objective_work_completion(agent, info.task, info.meta, mismatched_session)
    assert exc_info.value.reason == "checkpoint_mismatch"

    # Real completion runs cleanly past 500 checkpoints.
    agent._strands_agent = SimpleNamespace(invoke_async=AsyncMock(), messages=[])
    agent._conversation_store = None
    object.__setattr__(agent, "_refresh_self_agent_state", AsyncMock())
    object.__setattr__(agent, "_notify_context_after_turn", AsyncMock())
    assert await task_message_runtime._check_and_process_next_task(agent)

    saved = manager.get_task_from_db(info.task.task_id, owner_agent_id=agent.id)
    assert saved["main_task"].task_state[-1][0] == ProgressState.COMPLETED
    assert (
        agent._schedule_store.get_scheduled_message("objective-timer").schedule_memory.ledger.total_runs
        == 1
    )

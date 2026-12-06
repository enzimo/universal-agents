"""One team-wide holder per task (storage.task_custody_repository, custom_agents.task_custody).

Real SQLite and, with LIVE_TEST_POSTGRES_DSN, real PostgreSQL for the storage
rules; a real TaskManager for saves, removals, clearing and recovery.
"""

from __future__ import annotations

import logging
import os
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from custom_agents import task_custody
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import RuntimeSnapshotV3, TaskSnapshotRecord
from custom_messages.contracts.task_v1 import Task
from custom_messages.records.task_results import TaskResultUpdate
from custom_messages.enums import MessageMetaType, ProgressState
from storage.config import resolve_storage_settings
from storage.runtime_snapshot_layout import canonical_json
from storage.runtime_custody import RuntimeRecoveryConflict
from storage.runtime_state_repository import create_runtime_state_repository
from storage.task_custody_repository import (
    TaskCustodyConflict, TaskCustodyFinished, TaskCustodyTakenOver, TaskCustodyTakeover,
)


def _iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _snapshot(*task_ids: str, delegated: dict[str, str] | None = None) -> str:
    def record(task_id: str) -> TaskSnapshotRecord:
        return TaskSnapshotRecord(
            task_id=task_id, state=ProgressState.ACCEPTED,
            task=Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="work"),
            header=MessageHeader(message_id=f"message_{task_id}", timestamp="2026-10-17T00:00:00+00:00"),
            meta=MessageMeta(), owner_person_id=None,
        )

    snapshot = RuntimeSnapshotV3(
        schema_version=3, tasks=[record(task_id) for task_id in task_ids],
        task_queue=[task_id for task_id in task_ids if task_id not in (delegated or {})],
        subtask_to_parent_map=delegated or {},
    )
    return canonical_json(snapshot.model_dump(mode="json"))


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres])])
def store(request, tmp_path):
    if request.param == "postgres":
        dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
        if not dsn:
            pytest.skip("LIVE_TEST_POSTGRES_DSN is required for real PostgreSQL custody")
        config = {"backend": "postgres", "postgres": {"dsn": dsn}}
    else:
        config = {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "state.db")}}
    settings = resolve_storage_settings(config)
    repo = create_runtime_state_repository(settings)
    run = uuid4().hex[:8]
    world = SimpleNamespace(
        repo=repo, settings=settings, team=f"team_{run}", owners=[f"agent_{run}_{n}" for n in range(3)],
        task=lambda name: f"{name}_{run}",
    )
    yield world
    for owner in world.owners:
        repo.clear_task_runtime(owner)


def _save(world, owner, snapshot, *, takeover=None):
    world.repo.save_task_runtime(
        owner_agent_id=owner, owner_agent_name=owner, team_id=world.team,
        owner_named_agent_type="Worker", runtime_state_json=snapshot, custody_takeover=takeover,
        expect_existing=False,
    )


def _holder(world, task_id):
    row = world.repo.get_task_custody(world.team, [task_id]).get(task_id)
    return row.holder_agent_id if row else None


def test_a_save_claims_executed_tasks_and_releases_them_when_they_leave(store):
    a, _b, _c = store.owners
    work, child = store.task("work"), store.task("child")
    _save(store, a, _snapshot(work, child, delegated={child: work}))
    assert _holder(store, work) == a
    assert _holder(store, child) is None  # a task it delegated is the worker's to hold
    _save(store, a, _snapshot(store.task("other")))
    assert _holder(store, work) is None
    store.repo.clear_task_runtime(a)
    assert _holder(store, store.task("other")) is None


def test_a_second_holder_is_refused_unless_it_names_the_holder_it_replaces(store):
    a, b, _c = store.owners
    work = store.task("work")
    _save(store, a, _snapshot(work))
    with pytest.raises(TaskCustodyConflict) as refused:
        _save(store, b, _snapshot(work))
    assert refused.value.holder_agent_id == a
    assert store.repo.load_task_runtime_by_owner(b) == []  # the refused save wrote nothing
    with pytest.raises(TaskCustodyConflict):
        _save(store, b, _snapshot(work), takeover=TaskCustodyTakeover(work, "someone_else"))
    _save(store, b, _snapshot(work), takeover=TaskCustodyTakeover(work, a))
    assert _holder(store, work) == b
    # Removing the task from the old holder's saved work releases only rows it still holds.
    _save(store, a, _snapshot(store.task("next")))
    assert _holder(store, work) == b


def test_a_save_that_still_lists_a_task_another_agent_took_over_is_refused(store):
    """Regression (2026-10-17 review round 2): an admission takeover moves only the
    custody row. A holder wrongly judged gone kept saving and running the task, so it
    ran twice. Its save is refused before anything is written, naming the new holder."""
    a, b, _c = store.owners
    work, other = store.task("work"), store.task("other")
    _save(store, a, _snapshot(work, other))
    _save(store, b, _snapshot(work), takeover=TaskCustodyTakeover(work, a))
    before = store.repo.load_task_runtime_by_owner(a)[0].runtime_state_json
    with pytest.raises(TaskCustodyTakenOver) as refused:
        _save(store, a, _snapshot(work, other, store.task("new")))
    assert refused.value.holders == {work: b}
    assert store.repo.load_task_runtime_by_owner(a)[0].runtime_state_json == before
    assert _holder(store, store.task("new")) is None  # the refused save claimed nothing
    _save(store, a, _snapshot(other, store.task("new")))  # without the taken task it saves
    assert (_holder(store, work), _holder(store, other)) == (b, a)


def _archive(store, task_id, finished_by):
    from storage.task_archive_repository import create_task_archive_repository

    create_task_archive_repository(store.settings).save_completed_task(
        archive_id=f"archive_{task_id}_{finished_by}", task_id=task_id, owner_agent_id=finished_by,
        owner_agent_name=finished_by, team_id=store.team,
        task_json=Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="w").model_dump_json(),
        status="completed",
    )


def test_a_fresh_claim_never_claims_a_task_the_team_already_finished(store):
    """Regression (2026-10-18 owner review F1): a worker passed the admission reads,
    then another worker finished and released the task; the fresh claim inserted a
    new row and the finished task was queued again. The claim now reads the archive
    in its own transaction."""
    a, b, _c = store.owners
    work = store.task("work")
    _archive(store, work, a)  # a finished it and its save released the row
    with pytest.raises(TaskCustodyFinished) as refused:
        _save(store, b, _snapshot(work))
    assert (refused.value.task_id, refused.value.finished_by) == (work, a)
    assert _holder(store, work) is None
    assert store.repo.load_task_runtime_by_owner(b) == []


def test_recovery_moves_custody_and_refuses_a_task_another_agent_took(store):
    a, b, c = store.owners
    work, held = store.task("work"), store.task("held")
    _save(store, a, _snapshot(work))
    sources = store.repo.load_task_runtime_by_owner(a)
    store.repo.commit_task_runtime_recovery(sources=sources, replacement=replace(sources[0], owner_agent_id=c))
    assert _holder(store, work) == c

    _save(store, b, _snapshot(held))
    _save(store, a, _snapshot(store.task("mine")))
    raced = store.repo.load_task_runtime_by_owner(a)
    with pytest.raises(RuntimeRecoveryConflict):
        # A replacement that still includes a task b holds must not commit.
        store.repo.commit_task_runtime_recovery(
            sources=raced, replacement=replace(raced[0], owner_agent_id=c, runtime_state_json=_snapshot(held))
        )
    assert _holder(store, held) == b


# -- TaskManager ----------------------------------------------------------------


def _manager(tmp_path, owner: str) -> TaskManager:
    manager = TaskManager(db_path=str(tmp_path / "instance.db"))
    manager.set_owner_identity(owner, owner, "team", "Worker")
    return manager


def _admit(manager: TaskManager, task_id: str, *, takeover_from: str | None = None) -> bool:
    return manager.add_task(
        Task(task_id=task_id, parent_task_id="parent", task_type=MessageMetaType.REQUEST, problem_statement="w"),
        MessageHeader(from_agent_id="requester"), MessageMeta(), owner_person_id=None,
        custody_takeover_from=takeover_from,
    )


@pytest.mark.parametrize("taker_finished", [False, True])
@pytest.mark.parametrize("operation", ["transition", "fail", "complete", "cancel", "history", "result"])
def test_a_released_task_cannot_commit_a_mutation_or_terminal_effect(tmp_path, operation, taker_finished):
    """Every task write detects transfer and tells its caller the write did not commit."""
    original, taker = _manager(tmp_path, "original"), _manager(tmp_path, "taker")
    _admit(original, "taken")
    _admit(original, "kept")
    _admit(taker, "taken", takeover_from="original")
    if taker_finished:
        taker.complete_task("taken", _iso())
    ended, released = [], []
    original.add_task_terminal_callback(lambda *args: ended.append(args))
    original.set_custody_lost_listener(released.append)
    operations = {
        "transition": lambda: original.try_transition_task_state(
            "taken", allowed_from={ProgressState.ACCEPTED}, to_state=ProgressState.WAITING,
            timestamp=_iso(), reason="Wait for work",
        ),
        "fail": lambda: original.fail_task("taken", "Late failure", _iso()),
        "complete": lambda: original.complete_task("taken", _iso()),
        "cancel": lambda: original.cancel_task("taken", "Late cancellation", _iso()),
        "history": lambda: original.append_history_entry("taken", "Late history"),
        "result": lambda: original.update_task_result("taken", TaskResultUpdate(answer="Late answer")),
    }
    outcome = operations[operation]()
    assert outcome == ([] if operation == "complete" else None if operation in {"history", "result"} else False)
    assert released == [("taken",)] and ended == []
    assert original.get_task_info("taken") is None and original.get_task_info("kept") is not None
    saved = RuntimeSnapshotV3.model_validate_json(
        original.runtime_state_store.load_task_runtime_by_owner("original")[0].runtime_state_json,
    )
    assert all(record.task_id != "taken" for record in saved.task_state_projection_records.values())
    archived = original.get_task_from_db("taken", include_all_agents=True)
    assert (archived["owner_agent_id"] if archived else None) == ("taker" if taker_finished else None)


def test_handing_a_task_back_releases_its_custody(tmp_path):
    worker = _manager(tmp_path, "worker_a")
    _admit(worker, "t1")
    _admit(worker, "t2")
    worker.remove_task("t1")  # lease-loss wind-down's _release_task
    holders = worker.runtime_state_store.get_task_custody("team", ["t1", "t2"])
    assert set(holders) == {"t2"}
    worker.complete_task("t2", _iso())  # the last task: the snapshot is cleared
    assert worker.runtime_state_store.get_task_custody("team", ["t2"]) == {}


def _delegate_child(manager: TaskManager, parent: str, child: str) -> None:
    assert manager.add_subtask(
        parent,
        Task(task_id=child, parent_task_id=parent, task_type=MessageMetaType.REQUEST, problem_statement="c"),
        MessageHeader(from_agent_id=manager.identity.owner_agent_id), MessageMeta(to_named_agent_type="Other"),
    ) is not None


# -- startup recovery -----------------------------------------------------------


def _starting_agent(manager: TaskManager) -> SimpleNamespace:
    return SimpleNamespace(
        id=manager.identity.owner_agent_id, team_id="team", named_agent_type="Worker",
        same_role_runtime_takeover_enabled=True, task_manager=manager, _logger=logging.getLogger("t"),
        deferred_inbox=SimpleNamespace(
            stored_team_id=AsyncMock(return_value=None), restore_role=AsyncMock(return_value=False),
            restore=AsyncMock(return_value=False),
        ),
        _recovery_retry_deadline_seconds=lambda: None,
    )


# -- admission decision --------------------------------------------------------


def _agent(tmp_path, agent_id="worker_b", holder="worker_a", holder_gone=False, monkeypatch=None):
    manager = _manager(tmp_path, holder)
    _admit(manager, "t1")
    agent = SimpleNamespace(
        id=agent_id, team_id="team", task_manager=_manager(tmp_path, agent_id),
        _logger=logging.getLogger("custody-test"),
    )
    _liveness(monkeypatch, holder_gone)
    return agent


def _liveness(monkeypatch, gone: bool) -> list:
    """The team's owner-liveness rule (agent_liveness, tested there) decides; custody asks it."""
    asked: list = []

    def decide(_agent, holder, *, purpose, now=None, **_kwargs):
        asked.append((holder, purpose))
        return SimpleNamespace(gone=gone)

    monkeypatch.setattr(task_custody, "owner_liveness", decide)
    return asked


def test_admission_drops_a_copy_while_its_holder_lives(tmp_path, monkeypatch):
    agent = _agent(tmp_path, holder_gone=False, monkeypatch=monkeypatch)
    decision = task_custody.decide_admission(agent, "t1", None)
    assert (decision.admit, decision.reason, decision.holder_agent_id) == (False, task_custody.CUSTODY_HELD, "worker_a")
    assert task_custody.decide_admission(agent, "free_task", None).reason == task_custody.CUSTODY_FREE

"""Team-wide task custody reads and recovery/archive guards (Step 7b A4).

Authoritative task custody lives in ``team_services_task_custody`` managed by
``team_services`` (``storage.team_custody_repository``); the legacy host-side
``runtime_task_custody`` table was retired and dropped in Step 7b (A4).

These tests cover the host-side invariants that remain in
``storage.runtime_state_repository``, ``custom_agents.task_custody``, and
``custom_agents.runtime_recovery``:
- ``save_task_runtime`` never creates ``runtime_task_custody`` and refuses
  re-saving tasks already archived in ``completed_tasks``;
- ``commit_task_runtime_recovery`` refuses adopting tasks archived in
  ``completed_tasks`` or held/closed by another agent in ``team_services_task_custody``;
- ``restore_runtime_state_for_owner_ids`` leaves out finished or held-elsewhere
  tasks (and delegations of left-out parents) and stops left-out delegations;
- startup recovery retries once on conflict and stops/skips appropriately;
- ``task_custody.decide_admission`` reads ``team_services_task_custody``;
- missing ``completed_tasks`` archive table is logged once.

Real SQLite and, with LIVE_TEST_POSTGRES_DSN, real PostgreSQL for the storage
rules; a real TaskManager for saves, removals, clearing and recovery.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from custom_agents import task_custody
from custom_agents.agent_liveness import LivenessPurpose
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import RuntimeSnapshotV3, TaskSnapshotRecord
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from storage.config import resolve_storage_settings
from storage.runtime_custody import RuntimeRecoveryConflict
from storage.runtime_snapshot_layout import canonical_json
from storage.runtime_state_repository import create_runtime_state_repository
from storage.task_custody_repository import TaskCustodyFinished
from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository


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


def _seed_team_custody(
    storage_settings,
    *,
    team_id: str,
    task_id: str,
    holder_agent_id: str,
    holder_agent_type: str = "Worker",
) -> None:
    """Seed an authoritative claimed row in ``team_services_task_custody``."""

    now = datetime.now(timezone.utc)
    repo = TeamCustodyRepository(storage_settings)
    repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=team_id,
            task_id=task_id,
            root_task_id=task_id,
            parent_task_id=None,
            request_id=f"req_{task_id}",
            task_number=1,
            origin="person_request",
            requester_id="web",
            requester_target="edge",
            target_kind="agent",
            target_id=holder_agent_id,
            dispatch_message_id=f"msg_{task_id}",
            authority_token=None,
            person_ref=None,
            schedule_id=None,
            objective_id=None,
            copy_expires_at=None,
            now=now,
        )
    )
    repo.process_claim(
        team_id=team_id,
        task_id=task_id,
        claimant_agent_id=holder_agent_id,
        claimant_runtime_id=f"host-{holder_agent_id}",
        claimant_agent_type=holder_agent_type,
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({holder_agent_type}),
        claimant_session_role="worker",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now,
    )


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
    TeamCustodyRepository(settings)
    run = uuid4().hex[:8]
    world = SimpleNamespace(
        repo=repo, settings=settings, team=f"team_{run}", owners=[f"agent_{run}_{n}" for n in range(3)],
        task=lambda name: f"{name}_{run}",
    )
    yield world
    for owner in world.owners:
        repo.clear_task_runtime(owner)


def _save(world, owner, snapshot):
    world.repo.save_task_runtime(
        owner_agent_id=owner, owner_agent_name=owner, team_id=world.team,
        owner_named_agent_type="Worker", runtime_state_json=snapshot,
        expect_existing=False,
    )


def _holder(world, task_id):
    row = world.repo.get_task_custody(world.team, [task_id]).get(task_id)
    return row.holder_agent_id if row else None


def _archive(store, task_id, finished_by):
    from storage.task_archive_repository import create_task_archive_repository

    create_task_archive_repository(store.settings).save_completed_task(
        archive_id=f"archive_{task_id}_{finished_by}", task_id=task_id, owner_agent_id=finished_by,
        owner_agent_name=finished_by, team_id=store.team,
        task_json=Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="w").model_dump_json(),
        status="completed",
    )


def test_save_task_runtime_never_creates_legacy_runtime_task_custody(tmp_path):
    """Step 7b A4: host snapshot saves never create or write runtime_task_custody."""
    db_path = tmp_path / "state.db"
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    repo = create_runtime_state_repository(settings)
    repo.save_task_runtime(
        owner_agent_id="worker_a", owner_agent_name="worker_a", team_id="team_1",
        owner_named_agent_type="Worker", runtime_state_json=_snapshot("t1"), expect_existing=False,
    )
    with sqlite3.connect(db_path) as conn:
        found = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='runtime_task_custody'"
        ).fetchone()
    assert found is None


def test_a_fresh_claim_never_claims_a_task_the_team_already_finished(store):
    """Archive guard inside save_task_runtime refuses re-saving a task already in completed_tasks."""
    a, b, _c = store.owners
    work = store.task("work")
    _archive(store, work, a)
    with pytest.raises(TaskCustodyFinished) as refused:
        _save(store, b, _snapshot(work))
    assert (refused.value.task_id, refused.value.finished_by) == (work, a)
    assert _holder(store, work) is None
    assert store.repo.load_task_runtime_by_owner(b) == []


def test_recovery_never_adopts_a_task_finished_after_its_reads(store):
    """Recovery's transaction refuses a task another agent finished in completed_tasks after reads."""
    a, _b, c = store.owners
    work = store.task("work")
    _save(store, a, _snapshot(work))
    sources = store.repo.load_task_runtime_by_owner(a)
    _archive(store, work, "taker")
    with pytest.raises(RuntimeRecoveryConflict, match="already finished"):
        store.repo.commit_task_runtime_recovery(sources=sources, replacement=replace(sources[0], owner_agent_id=c))
    assert store.repo.load_task_runtime_by_owner(a) != []


def test_recovery_refuses_a_task_another_agent_holds_in_team_services(store):
    """Read-only team_services_task_custody guard in commit_task_runtime_recovery refuses tasks held elsewhere."""
    a, b, c = store.owners
    work, held = store.task("work"), store.task("held")
    _save(store, a, _snapshot(work))
    _seed_team_custody(store.settings, team_id=store.team, task_id=work, holder_agent_id=a)
    sources = store.repo.load_task_runtime_by_owner(a)
    # Adopting work from a into c succeeds at snapshot layer (custody moves via team_services custody.decide).
    store.repo.commit_task_runtime_recovery(sources=sources, replacement=replace(sources[0], owner_agent_id=c))
    assert store.repo.load_task_runtime_by_owner(c) != []

    # A replacement snapshot that includes a task held by b in team_services_task_custody is refused.
    _seed_team_custody(store.settings, team_id=store.team, task_id=held, holder_agent_id=b)
    _save(store, a, _snapshot(store.task("mine")))
    raced = store.repo.load_task_runtime_by_owner(a)
    with pytest.raises(RuntimeRecoveryConflict):
        store.repo.commit_task_runtime_recovery(
            sources=raced, replacement=replace(raced[0], owner_agent_id=c, runtime_state_json=_snapshot(held))
        )
    assert _holder(store, held) == b


def test_a_partial_write_keeps_a_requesters_delegation_record(store):
    """A requester records child progress while its worker holds that child's custody in team_services."""
    requester, worker, _replacement = store.owners
    parent, child = store.task("parent"), store.task("child")
    _save(store, requester, _snapshot(parent, child, delegated={child: parent}))
    _save(store, worker, _snapshot(child))
    _seed_team_custody(store.settings, team_id=store.team, task_id=parent, holder_agent_id=requester)
    _seed_team_custody(store.settings, team_id=store.team, task_id=child, holder_agent_id=worker)
    record = RuntimeSnapshotV3.model_validate_json(_snapshot(child)).tasks[0]
    record.task.problem_statement = "Updated delegated work"
    store.repo.save_task_runtime_task(
        owner_agent_id=requester, task=record,
        task_plan_links={}, task_objective_links={}, plan_objective_links={},
    )
    saved = RuntimeSnapshotV3.model_validate_json(store.repo.load_task_runtime_by_owner(requester)[0].runtime_state_json)
    assert next(item for item in saved.tasks if item.task_id == child).task.problem_statement == "Updated delegated work"
    assert _holder(store, child) == worker and _holder(store, parent) == requester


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


def _delegate_child(manager: TaskManager, parent: str, child: str) -> None:
    assert manager.add_subtask(
        parent,
        Task(task_id=child, parent_task_id=parent, task_type=MessageMetaType.REQUEST, problem_statement="c"),
        MessageHeader(from_agent_id=manager.identity.owner_agent_id), MessageMeta(to_named_agent_type="Other"),
    ) is not None


@pytest.mark.asyncio
async def test_a_copy_admitted_after_another_worker_finished_the_task_is_dropped(tmp_path, caplog):
    """If another worker archives a task before admission's save, save_task_runtime refuses and drops the copy."""
    from custom_agents import task_message_runtime

    first, second = _manager(tmp_path, "first"), _manager(tmp_path, "second")
    agent = SimpleNamespace(id="second", team_id="team", task_manager=second, _logger=logging.getLogger("t"))
    task = Task(task_id="t", parent_task_id="parent", task_type=MessageMetaType.REQUEST, problem_statement="w")
    header = MessageHeader(from_agent_id="requester")
    decision = await task_message_runtime._custody_for_new_task(agent, task, header, MessageMeta(), "queue")
    assert decision is not None and decision.reason == task_custody.CUSTODY_FREE
    _admit(first, "t")
    first.complete_task("t", _iso())

    async def admit(takeover_from):
        return _admit(second, "t", takeover_from=takeover_from)

    with caplog.at_level(logging.WARNING):
        outcome = await task_message_runtime._admit_with_custody(agent, decision, admit, "t", header, "queue")
    assert outcome is None
    assert second.get_task_info("t") is None and not second.task_state.task_queue
    assert second.runtime_state_store.get_task_custody("team", ["t"]) == {}
    assert "event=duplicate_archived_delivery_ignored" in caplog.text


def test_recovery_leaves_out_a_task_its_own_owner_archived_before_stopping(tmp_path, caplog):
    """The gone owner archived a task and stopped before its save removed it; recovery leaves it out."""
    gone = _manager(tmp_path, "worker_gone")
    _admit(gone, "done")
    _admit(gone, "open")
    gone.task_archive_repository.save_completed_task(
        archive_id="archive_done", task_id="done", owner_agent_id="worker_gone", owner_agent_name="worker_gone",
        team_id="team", task_json=gone.get_task_info("done").task.model_dump_json(), status="completed",
    )
    replacement = _manager(tmp_path, "worker_r")
    with caplog.at_level(logging.WARNING):
        restored = replacement.restore_runtime_state_for_owner_ids(["worker_gone"])
    assert restored["task_count"] == 1
    assert replacement.get_task_info("done") is None and replacement.get_task_info("open") is not None
    assert any(getattr(record, "reason", None) == "already_finished" for record in caplog.records)


def test_a_takeover_leaves_out_a_task_another_agent_took_over(tmp_path, caplog):
    """Recovery leaves out tasks held by another agent in team_services_task_custody."""
    gone = _manager(tmp_path, "worker_gone")
    _admit(gone, "t1")
    _admit(gone, "t2")
    _seed_team_custody(gone.storage_settings, team_id="team", task_id="t1", holder_agent_id="worker_b")
    _seed_team_custody(gone.storage_settings, team_id="team", task_id="t2", holder_agent_id="worker_gone")
    replacement = _manager(tmp_path, "worker_c")
    with caplog.at_level(logging.WARNING):
        restored = replacement.restore_runtime_state_for_owner_ids(["worker_gone"])
    assert restored["task_count"] == 1
    assert replacement.get_task_info("t1") is None
    assert replacement.get_task_info("t2") is not None
    assert any(getattr(r, "reason", None) == "held_by_another_agent" for r in caplog.records)


def test_a_takeover_leaves_out_a_task_another_agent_already_finished(tmp_path, caplog):
    """Recovery leaves out a task another agent already archived in completed_tasks."""
    gone = _manager(tmp_path, "worker_gone")
    _admit(gone, "t1")
    taker = _manager(tmp_path, "worker_b")
    assert _admit(taker, "t1")
    taker.complete_task("t1", _iso())
    replacement = _manager(tmp_path, "worker_c")
    with caplog.at_level(logging.WARNING):
        restored = replacement.restore_runtime_state_for_owner_ids(["worker_gone"])
    assert restored["task_count"] == 0
    assert replacement.get_task_info("t1") is None
    assert any(getattr(r, "reason", None) == "finished_by_another_agent" for r in caplog.records)


@pytest.mark.parametrize("child_held_by_its_worker", [True, False])
def test_a_takeover_leaves_out_the_delegations_of_a_parent_it_leaves_out(tmp_path, child_held_by_its_worker):
    """Leaving out a parent held by another agent also leaves out its delegated child records."""
    gone = _manager(tmp_path, "worker_gone")
    _admit(gone, "P")
    _delegate_child(gone, "P", "C")
    _seed_team_custody(gone.storage_settings, team_id="team", task_id="P", holder_agent_id="worker_3")
    if child_held_by_its_worker:
        _seed_team_custody(gone.storage_settings, team_id="team", task_id="C", holder_agent_id="worker_2")
    replacement = _manager(tmp_path, "worker_r")
    restored = replacement.restore_runtime_state_for_owner_ids(["worker_gone"])
    assert restored["task_count"] == 0
    assert replacement.get_task_info("C") is None
    holders = replacement.runtime_state_store.get_task_custody("team", ["P", "C"])
    assert holders["P"].holder_agent_id == "worker_3"
    if child_held_by_its_worker:
        assert holders["C"].holder_agent_id == "worker_2"
    else:
        assert "C" not in holders
    assert replacement.runtime_state_store.load_task_runtime_by_owner("worker_gone") == []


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


@pytest.mark.asyncio
async def test_startup_reads_saved_work_again_after_a_custody_conflict(tmp_path, monkeypatch, caplog):
    """A task claimed by another holder in team_services_task_custody during recovery triggers a clean retry."""
    from custom_agents import runtime_recovery

    gone = _manager(tmp_path, "worker_gone")
    _admit(gone, "contested")
    _admit(gone, "free")
    starting = _manager(tmp_path, "worker_new")
    monkeypatch.setattr(
        runtime_recovery, "gone_owner_ids",
        AsyncMock(side_effect=lambda _agent, ids, **_kw: [owner for owner in ids if owner == "worker_gone"]),
    )
    store = starting.runtime_state_store
    real_commit = store.commit_task_runtime_recovery
    attempts: list[int] = []

    def commit_after_a_copy_is_admitted(**kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            _seed_team_custody(starting.storage_settings, team_id="team", task_id="contested", holder_agent_id="worker_copy")
        return real_commit(**kwargs)

    monkeypatch.setattr(store, "commit_task_runtime_recovery", commit_after_a_copy_is_admitted)
    with caplog.at_level(logging.WARNING):
        await runtime_recovery.recover_runtime_after_restart(_starting_agent(starting))

    assert len(attempts) == 2
    assert starting.get_task_info("free") is not None and starting.get_task_info("contested") is None
    holders = store.get_task_custody("team", ["contested"])
    assert holders["contested"].holder_agent_id == "worker_copy"
    assert "event=runtime_recovery_conflict_retrying" in caplog.text


@pytest.mark.asyncio
async def test_startup_reads_again_when_a_takeover_finished_the_task_during_recovery(tmp_path, monkeypatch, caplog):
    """If another worker archives a task during recovery, recovery retries and leaves it out."""
    from custom_agents import runtime_recovery

    gone = _manager(tmp_path, "worker_gone")
    _admit(gone, "t")
    _admit(gone, "other")
    starting = _manager(tmp_path, "worker_new")
    monkeypatch.setattr(
        runtime_recovery, "gone_owner_ids",
        AsyncMock(side_effect=lambda _agent, ids, **_kw: [owner for owner in ids if owner == "worker_gone"]),
    )
    store = starting.runtime_state_store
    real_commit = store.commit_task_runtime_recovery
    attempts: list[int] = []

    def commit_after_a_takeover_finished(**kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            taker = _manager(tmp_path, "worker_taker")
            assert _admit(taker, "t")
            taker.complete_task("t", _iso())
        return real_commit(**kwargs)

    monkeypatch.setattr(store, "commit_task_runtime_recovery", commit_after_a_takeover_finished)
    with caplog.at_level(logging.WARNING):
        await runtime_recovery.recover_runtime_after_restart(_starting_agent(starting))

    assert len(attempts) == 2
    assert starting.get_task_info("t") is None and starting.get_task_info("other") is not None
    assert not starting.task_state.task_queue.count("t")


@pytest.mark.asyncio
async def test_startup_stops_the_delegated_work_of_a_task_it_leaves_out(tmp_path, monkeypatch, caplog):
    """Delegated subtasks of a left-out parent get a barrier and a stop; the parent is untouched."""
    from custom_agents import runtime_recovery

    gone = _manager(tmp_path, "worker_gone")
    _admit(gone, "P")
    _delegate_child(gone, "P", "C")
    _seed_team_custody(gone.storage_settings, team_id="team", task_id="P", holder_agent_id="worker_3")
    taker = _manager(tmp_path, "worker_3")
    starting = _manager(tmp_path, "worker_new")
    monkeypatch.setattr(
        runtime_recovery, "gone_owner_ids",
        AsyncMock(side_effect=lambda _agent, ids, **_kw: [owner for owner in ids if owner == "worker_gone"]),
    )
    agent = _starting_agent(starting)
    agent._request_subtask_stop = AsyncMock(return_value=True)

    with caplog.at_level(logging.WARNING):
        await runtime_recovery.recover_runtime_after_restart(agent)

    stop = agent._request_subtask_stop.await_args.kwargs
    assert (stop["parent_task_id"], stop["subtask_info"].task.task_id) == ("P", "C")
    assert starting.is_execution_cancelled("C")
    assert not taker.is_execution_cancelled("P")
    assert "event=left_out_delegation_stopping" in caplog.text


@pytest.mark.asyncio
async def test_startup_skips_gone_agents_work_that_conflicts_twice(tmp_path, monkeypatch, caplog):
    """A takeover of gone agents' work that conflicts on both reads starts without that work."""
    from custom_agents import runtime_recovery

    gone = _manager(tmp_path, "worker_gone")
    _admit(gone, "t1")
    starting = _manager(tmp_path, "worker_new")
    monkeypatch.setattr(
        runtime_recovery, "gone_owner_ids",
        AsyncMock(side_effect=lambda _agent, ids, **_kw: [owner for owner in ids if owner == "worker_gone"]),
    )

    def always_changed(**_kwargs):
        raise RuntimeRecoveryConflict("Runtime recovery source or destination changed.")

    monkeypatch.setattr(starting.runtime_state_store, "commit_task_runtime_recovery", always_changed)
    with caplog.at_level(logging.WARNING):
        await runtime_recovery.recover_runtime_after_restart(_starting_agent(starting))

    lost = [r for r in caplog.records if "event=role_takeover_lost_race" in r.getMessage()]
    assert len(lost) == 1 and lost[0].levelno == logging.ERROR
    assert "agent_id=worker_new team_id=team owner_agent_ids=['worker_gone']" in lost[0].getMessage()
    assert starting.get_task_info("t1") is None
    assert gone.runtime_state_store.load_task_runtime_by_owner("worker_gone") != []


@pytest.mark.asyncio
async def test_startup_stops_when_its_own_saved_work_conflicts_twice(tmp_path, monkeypatch, caplog):
    """Starting without the agent's own saved work stops startup with a clear error."""
    from custom_agents import runtime_recovery

    starting = _manager(tmp_path, "worker_new")
    _admit(starting, "mine")
    restarted = _manager(tmp_path, "worker_new")
    monkeypatch.setattr(runtime_recovery, "gone_owner_ids", AsyncMock(return_value=[]))

    def always_changed(**_kwargs):
        raise RuntimeRecoveryConflict("Runtime recovery source or destination changed.")

    monkeypatch.setattr(restarted.runtime_state_store, "commit_task_runtime_recovery", always_changed)
    with caplog.at_level(logging.WARNING), pytest.raises(runtime_recovery.RuntimeRecoveryStartFailed) as failed:
        await runtime_recovery.recover_runtime_after_restart(_starting_agent(restarted))
    assert (failed.value.agent_id, failed.value.team_id, failed.value.named_agent_type) == ("worker_new", "team", "Worker")
    assert "event=runtime_recovery_conflict_retrying" in caplog.text
    assert "event=runtime_recovery_conflict_start_failed" in caplog.text
    assert restarted.get_task_info("mine") is None
    assert restarted.runtime_state_store.load_task_runtime_by_owner("worker_new") != []


# -- admission decision --------------------------------------------------------


def _agent(tmp_path, agent_id="worker_b", holder="worker_a", holder_gone=False, monkeypatch=None):
    manager = _manager(tmp_path, holder)
    _admit(manager, "t1")
    _seed_team_custody(manager.storage_settings, team_id="team", task_id="t1", holder_agent_id=holder)
    agent = SimpleNamespace(
        id=agent_id, team_id="team", task_manager=_manager(tmp_path, agent_id),
        _logger=logging.getLogger("custody-test"),
    )
    _liveness(monkeypatch, holder_gone)
    return agent


def _liveness(monkeypatch, gone: bool) -> list:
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


def test_admission_takes_over_from_a_gone_holder_or_one_that_handed_it_back(tmp_path, monkeypatch):
    live = _agent(tmp_path, holder_gone=False, monkeypatch=monkeypatch)
    handed_back = task_custody.decide_admission(live, "t1", "worker_a")
    assert (handed_back.admit, handed_back.takeover_from) == (True, "worker_a")
    asked = _liveness(monkeypatch, True)
    decision = task_custody.decide_admission(live, "t1", None)
    assert (decision.admit, decision.reason, decision.takeover_from) == (
        True, task_custody.CUSTODY_HOLDER_GONE, "worker_a"
    )
    assert asked == [("worker_a", LivenessPurpose.CUSTODY_ADMISSION)]


@pytest.mark.asyncio
async def test_a_copy_of_a_task_its_live_holder_finishes_during_admission_is_dropped(tmp_path, monkeypatch):
    """Custody is read first, so a copy arriving while a live holder holds custody is dropped."""
    from custom_agents import task_message_runtime

    holder = _manager(tmp_path, "worker_a")
    task = Task(task_id="t1", parent_task_id="p", task_type=MessageMetaType.REQUEST, problem_statement="w")
    assert holder.add_task(task, MessageHeader(from_agent_id="r"), MessageMeta(), owner_person_id=None)
    _seed_team_custody(holder.storage_settings, team_id="team", task_id="t1", holder_agent_id="worker_a")
    taker = _manager(tmp_path, "worker_b")
    monkeypatch.setattr(task_custody, "holder_gone", lambda _agent, _holder, now=None: False)
    archive_read = taker.get_task_from_db

    def read_then_holder_finishes(task_id, **kwargs):
        found = archive_read(task_id, **kwargs)
        holder.complete_task(task_id, _iso())
        return found

    taker.get_task_from_db = read_then_holder_finishes
    agent = SimpleNamespace(id="worker_b", team_id="team", task_manager=taker, _logger=logging.getLogger("t"))
    decision = await task_message_runtime._custody_for_new_task(
        agent, task, MessageHeader(message_id="m2"), MessageMeta(), "queue"
    )
    assert decision is None


def test_a_missing_archive_table_counts_as_no_finished_task_and_is_logged_once(caplog, monkeypatch):
    """A store used on its own has no finished-task archive; log the missing table once."""
    import storage.task_custody_repository as custody_repository
    from storage.sql_dialect import SQLITE

    monkeypatch.setattr(custody_repository, "_MISSING_ARCHIVE_LOGGED", False)
    conn = sqlite3.connect(":memory:")
    with caplog.at_level("WARNING", logger=custody_repository.__name__):
        for task_id in ("t1", "t2"):
            assert not custody_repository.finished_by_team(conn, SQLITE, team_id="team", task_id=task_id)
    warnings = [record for record in caplog.records if "task_custody_archive_missing" in record.getMessage()]
    assert len(warnings) == 1

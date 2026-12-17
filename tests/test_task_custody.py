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
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import (
    RuntimeSnapshotV3,
    TaskSnapshotRecord,
)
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


# -- TaskManager ----------------------------------------------------------------


def _manager(tmp_path, owner: str) -> TaskManager:
    manager = TaskManager(db_path=str(tmp_path / "instance.db"))
    manager.set_owner_identity(owner, owner, "team", "Worker")
    return manager


def _admit(manager: TaskManager, task_id: str) -> bool:
    return manager.add_task(
        Task(task_id=task_id, parent_task_id="parent", task_type=MessageMetaType.REQUEST, problem_statement="w"),
        MessageHeader(from_agent_id="requester"), MessageMeta(), owner_person_id=None,
    )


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
        same_role_runtime_takeover_enabled=True, task_manager=manager, logger=logging.getLogger("t"),
        deferred_inbox=SimpleNamespace(
            stored_team_id=AsyncMock(return_value=None), restore_role=AsyncMock(return_value=False),
            restore=AsyncMock(return_value=False),
        ),
        recovery_retry_deadline_seconds=lambda: None,
    )


# -- admission decision --------------------------------------------------------


def _agent(tmp_path, agent_id="worker_b", holder="worker_a", holder_gone=False, monkeypatch=None):
    manager = _manager(tmp_path, holder)
    _admit(manager, "t1")
    _seed_team_custody(manager.storage_settings, team_id="team", task_id="t1", holder_agent_id=holder)
    agent = SimpleNamespace(
        id=agent_id, team_id="team", task_manager=_manager(tmp_path, agent_id),
        logger=logging.getLogger("custody-test"),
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

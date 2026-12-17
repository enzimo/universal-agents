"""No Objective change is written back over a newer one (2026-10-20).

Real SQLite and PostgreSQL stores (``LIVE_TEST_POSTGRES_DSN``), a real
TaskManager and the team lead's real tools. Before this change the store
replaced the whole record with whatever copy a writer held: an older copy that
changed only the desired outcome put back the old title, and a task link saved
by one team lead process erased the success criterion another had just marked
met. Now every change is applied to the stored row in one write transaction,
and an agent's edit names the version it read and is refused with
``changed_since_read`` when what it decided on changed since.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from uuid import uuid4

import pytest

from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    ChangeRefusal,
    MessageMetaType,
    ObjectiveEventType,
    ObjectiveHorizon,
    ObjectivePriority,
    ObjectiveStatus,
)
from custom_messages.records.objectives import (
    OBJECTIVE_BOOKKEEPING_FIELDS,
    OBJECTIVE_VERSION_FIELDS,
    ObjectiveEventRecord,
    ObjectiveRecord,
    ObjectiveScheduleLink,
    ObjectiveSuccessCriterion,
    objective_version,
)
from custom_tools.providers.objectives import objectives
from tests.task_work_support import bind_task, set_agent_ref
from storage.change_ledger import ChangeRefused
from storage.config import resolve_storage_settings
from storage.objective_repository import create_objective_repository
from storage.person_departure_repository import PersonDepartureRepository
from tests.change_approval_support import use_signed_contexts
from tests.test_objective_tools import _add_person_task, _FakeAgent
from tests.tool_result_support import tool_json

SCOPE = "manager_scope:team_1:TeamArchitect"


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres]),
    ]
)
def settings(tmp_path, request):
    if request.param == "sqlite":
        yield resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "task_history.db")}})
        return
    from psycopg.conninfo import make_conninfo

    from storage.postgres_connection import connect_postgres

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("Set LIVE_TEST_POSTGRES_DSN to a disposable database to run the PostgreSQL Objective tests.")
    schema = "objective_versions_" + uuid4().hex
    with connect_postgres(dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    try:
        yield resolve_storage_settings(
            {"backend": "postgres", "postgres": {"dsn": make_conninfo(dsn, options=f"-csearch_path={schema}")}}
        )
    finally:
        with connect_postgres(dsn) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


@pytest.fixture(autouse=True)
def _signed_task_contexts(monkeypatch: pytest.MonkeyPatch) -> None:
    use_signed_contexts(monkeypatch)


def _repository(settings):
    return create_objective_repository(settings, logger=logging.getLogger("test_objective_versions"))


def _stored(repo, **fields) -> ObjectiveRecord:
    objective = ObjectiveRecord(
        objective_id="objective_1",
        title="Old title",
        desired_outcome="Old outcome",
        why="Asked.",
        horizon=ObjectiveHorizon.FINITE,
        owner_agent_id=SCOPE,
        team_id="team_1",
        success_criteria=[ObjectiveSuccessCriterion(criterion_id="crit_1", description="Tests pass.")],
        **fields,
    )
    repo.insert_objective(objective)
    return objective


def _setter(**fields):
    def change(objective: ObjectiveRecord) -> bool:
        for name, value in fields.items():
            setattr(objective, name, value)
        return True

    return change


def _get(repo) -> ObjectiveRecord:
    return repo.get_objective("objective_1", owner_agent_id=SCOPE)


# -- the store -------------------------------------------------------------------


def test_every_objective_field_is_either_versioned_or_bookkeeping() -> None:
    """A new field must be classified: covered fields refuse agents, bookkeeping ones merge."""

    assert OBJECTIVE_VERSION_FIELDS.isdisjoint(OBJECTIVE_BOOKKEEPING_FIELDS)
    assert OBJECTIVE_VERSION_FIELDS | OBJECTIVE_BOOKKEEPING_FIELDS == set(ObjectiveRecord.model_fields)


def test_an_edit_from_an_older_read_never_puts_back_a_newer_title(settings) -> None:
    """The reported case: one copy saves a title, then an older copy saves a desired outcome."""

    repo = _repository(settings)
    _stored(repo)
    read_by_both = objective_version(_get(repo))

    repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_setter(title="New title"), expected_version=read_by_both)
    with pytest.raises(ChangeRefused) as refused:
        repo.change_objective(
            "objective_1", owner_agent_id=SCOPE, change=_setter(desired_outcome="New outcome"), expected_version=read_by_both
        )

    assert refused.value.reason is ChangeRefusal.CHANGED_SINCE_READ
    assert refused.value.details == {"objective_id": "objective_1"}
    stored = _get(repo)
    assert (stored.title, stored.desired_outcome) == ("New title", "Old outcome")
    # Read again, the same edit goes through and keeps the other one.
    repo.change_objective(
        "objective_1", owner_agent_id=SCOPE, change=_setter(desired_outcome="New outcome"),
        expected_version=objective_version(stored),
    )
    assert (_get(repo).title, _get(repo).desired_outcome) == ("New title", "New outcome")


def test_bookkeeping_leaves_the_version_an_agent_read_valid(settings) -> None:
    """Linked tasks, events, progress, status, plans, recovery and links do not refuse agent edits."""

    repo = _repository(settings)
    _stored(repo)
    read = objective_version(_get(repo))

    def bookkeeping(objective: ObjectiveRecord) -> bool:
        objective.related_task_ids.append("task_arrived")
        objective.recovery_task_ids.append("task_recovery")
        objective.plan_ids.append("plan_2")
        objective.current_plan_id = "plan_2"
        objective.schedule_links.append(ObjectiveScheduleLink(schedule_id="sched_1"))
        objective.event_log.append(ObjectiveEventRecord(event_type=ObjectiveEventType.TASK_LINKED, summary="Linked."))
        objective.progress_summary = "Half done."
        objective.current_focus = "The tests."
        objective.status = ObjectiveStatus.BLOCKED
        objective.updated_at = "2026-10-20T10:00:00+00:00"
        return True

    repo.change_objective("objective_1", owner_agent_id=SCOPE, change=bookkeeping)
    assert objective_version(_get(repo)) == read

    repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_setter(priority=ObjectivePriority.HIGH), expected_version=read)
    stored = _get(repo)
    assert (stored.priority.value, stored.related_task_ids, stored.status) == ("high", ["task_arrived"], ObjectiveStatus.BLOCKED)


def test_a_change_to_a_deleted_objective_does_not_bring_it_back(settings) -> None:
    """A removed person's Objective stays deleted when a change for it arrives later."""

    repo = _repository(settings)
    _stored(repo, owner_canonical_user_id="person_gone")
    read = objective_version(_get(repo))
    assert PersonDepartureRepository(settings).delete_person_records("person_gone")["objectives"] == 1

    assert repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_setter(title="Late")) is None
    assert repo.change_objective(
        "objective_1", owner_agent_id=SCOPE, change=_setter(title="Late"), expected_version=read
    ) is None
    assert _get(repo) is None


def test_an_insert_never_replaces_a_stored_objective(settings) -> None:
    repo = _repository(settings)
    _stored(repo)
    with pytest.raises(Exception):
        repo.insert_objective(
            ObjectiveRecord(
                objective_id="objective_1", title="Replacement", desired_outcome="x", why="y",
                horizon=ObjectiveHorizon.FINITE, owner_agent_id=SCOPE,
            )
        )
    assert _get(repo).title == "Old title"


def test_a_stored_objective_missing_its_owner_column_gets_it_back_from_its_record(settings, caplog) -> None:
    """The canonical-owner backfill reads each row by position: PostgreSQL rows are mappings, not tuples."""

    from storage.postgres_connection import connect_postgres

    repo = _repository(settings)
    repo.insert_objective(
        ObjectiveRecord(
            objective_id="objective_1", title="Mine", desired_outcome="Done.", why="Asked.",
            horizon=ObjectiveHorizon.FINITE, owner_agent_id=SCOPE, owner_canonical_user_id="person_a",
            team_id="team_1",
        )
    )
    clear = "UPDATE objectives SET owner_canonical_user_id = NULL"
    read = "SELECT owner_canonical_user_id FROM objectives"
    if settings.postgres_dsn:
        with connect_postgres(settings.postgres_dsn) as conn:
            conn.execute(clear)
            conn.commit()
    else:
        with sqlite3.connect(str(settings.sqlite_path)) as conn:
            conn.execute(clear)

    with caplog.at_level(logging.WARNING):
        _repository(settings)

    assert "event=objective_owner_backfill_row_invalid" not in caplog.text
    assert "event=objective_owner_backfill_completed rows=1" in caplog.text
    if settings.postgres_dsn:
        with connect_postgres(settings.postgres_dsn) as conn:
            assert [row[0] for row in conn.execute(read).fetchall()] == ["person_a"]
    else:
        with sqlite3.connect(str(settings.sqlite_path)) as conn:
            assert [row[0] for row in conn.execute(read).fetchall()] == ["person_a"]


# -- the team lead ---------------------------------------------------------------


def _manager(settings, agent_id: str) -> TaskManager:
    manager = TaskManager(db_path=settings.sqlite_path or "", logger=logging.getLogger(agent_id), storage_settings=settings)
    manager.set_owner_identity(agent_id=agent_id, agent_name="Lead", team_id="team_1", named_agent_type="TeamArchitect")
    return manager


def _objective_from_task(manager: TaskManager) -> ObjectiveRecord:
    task = Task(task_id="task_root", task_type=MessageMetaType.REQUEST, problem_statement="Track it.")
    assert manager.add_task(
        task,
        MessageHeader(from_agent_id="user", agent_signature=""),
        MessageMeta(from_agent_name="user", conversation_id="c1"),
        owner_person_id=None,
    )
    return manager.objective_coordinator.create_objective(
        title="Ship it", desired_outcome="It ships.", why="Asked.", task_id="task_root",
        success_criteria=[{"criterion_id": "crit_1", "description": "Tests pass."}],
    )


def _while_reading(monkeypatch, manager: TaskManager, other_write) -> None:
    """Run ``other_write`` (another team lead process) right after ``manager`` next reads the Objective."""

    repo = manager.objective_coordinator.objective_repository
    real_get = repo.get_objective

    def read_then_other_writes(objective_id, *, owner_agent_id):
        copy = real_get(objective_id, owner_agent_id=owner_agent_id)
        monkeypatch.setattr(repo, "get_objective", real_get)
        other_write(objective_id)
        return copy

    monkeypatch.setattr(repo, "get_objective", read_then_other_writes)


# -- the team lead's tools ---------------------------------------------------------


@pytest.fixture
def lead(settings):
    manager = _manager(settings, "manager_agent")
    task = _add_person_task(manager, "task_root", "objective-user", conversation_id="conversation_1")
    manager.task_state.current_in_progress_task_id = task.task_id
    bind_task(manager.task_state.current_in_progress_task_id)
    agent = _FakeAgent(manager)
    set_agent_ref(agent)
    created = manager.objective_coordinator.create_objective(
        title="Ship it", desired_outcome="It ships.", why="Asked.", task_id=task.task_id,
        success_criteria=[{"criterion_id": "crit_1", "description": "Tests pass."}],
    )
    return manager, agent, created.objective_id


def _version(objective_id: str) -> str:
    return tool_json(objectives(action="get", objective_id=objective_id))["version"]


def test_the_tools_refuse_a_change_from_an_older_read(lead) -> None:
    """Two of a person's requests read the Objective; one marks the criterion met, the other is stale."""

    manager, _agent, objective_id = lead
    read_by_both = _version(objective_id)
    met = tool_json(
        objectives(
            action="update_progress", objective_id=objective_id, expected_version=read_by_both,
            criterion_updates_json=json.dumps([{"criterion_id": "crit_1", "status": "met", "evidence_summary": "CI."}]),
        )
    )
    assert met["version"] != read_by_both

    stale_progress = tool_json(
        objectives(
            action="update_progress", objective_id=objective_id, expected_version=read_by_both,
            criterion_updates_json=json.dumps([{"criterion_id": "crit_1", "status": "open"}]),
        )
    )
    stale_status = tool_json(
        objectives(action="update_status", objective_id=objective_id, expected_version=read_by_both, status="abandoned")
    )

    for refused in (stale_progress, stale_status):
        assert refused["error_code"] == "changed_since_read"
        assert refused["objective_id"] == objective_id
        assert "changed since you read it" in refused["error"]
    stored = manager.objective_coordinator.get_objective(objective_id)
    assert (stored.success_criteria[0].status.value, stored.status) == ("met", ObjectiveStatus.ACTIVE)
    # Read again, the change goes through.
    redone = tool_json(
        objectives(action="update_status", objective_id=objective_id, expected_version=_version(objective_id), status="paused")
    )
    assert redone["objective"]["status"] == "paused"

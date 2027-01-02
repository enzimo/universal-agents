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


# -- tracking fields: version compatibility (C09), bounds, and per-entry ledger (C03) --


def test_tracking_field_version_classification_and_pre_upgrade_digest_compatibility() -> None:
    """C09: Empty target_date/needs keep the exact pre-upgrade digest; setting them changes it;
    measurements and proposals stay in bookkeeping so background data points do not invalidate reads."""

    from custom_messages.contracts.common_v1 import contract_sha256
    from custom_messages.enums import ObjectiveMeasurementDirection, ObjectiveNeedState, ObjectiveProposalState
    from custom_messages.records.objectives import (
        ObjectiveMeasurementPoint,
        ObjectiveMeasurementRecord,
        ObjectiveNeedRecord,
        ObjectiveProposalOption,
        ObjectiveProposalRecord,
    )

    assert {"target_date", "needs"} <= OBJECTIVE_VERSION_FIELDS
    assert {"measurements", "proposals"} <= OBJECTIVE_BOOKKEEPING_FIELDS

    obj = ObjectiveRecord(
        objective_id="objective_legacy",
        title="Legacy objective",
        desired_outcome="Unchanged digest on upgrade.",
        why="Compatibility.",
        horizon=ObjectiveHorizon.LONG_HORIZON,
        owner_agent_id=SCOPE,
        team_id="team_1",
        success_criteria=[ObjectiveSuccessCriterion(criterion_id="c1", description="Keep working.")],
    )
    # Exact pre-upgrade document hashed by objective_version() before target_date/needs existed.
    pre_upgrade_fields = {
        "objective_id",
        "title",
        "desired_outcome",
        "why",
        "horizon",
        "priority",
        "completion_policy",
        "success_criteria",
        "constraints",
        "non_goals",
        "requires_user_confirmation",
    }
    legacy_doc = obj.model_dump(mode="json", include=pre_upgrade_fields)
    legacy_doc["success_criteria"] = [
        {k: v for k, v in c.items() if k != "updated_at"} for c in legacy_doc["success_criteria"]
    ]
    expected_legacy_digest = contract_sha256(legacy_doc)
    assert objective_version(obj) == expected_legacy_digest

    # Measurements and proposals are bookkeeping: adding them preserves the version digest.
    obj.measurements.append(
        ObjectiveMeasurementRecord(
            measurement_id="meas_latency",
            name="P95 latency",
            unit="ms",
            target=200.0,
            better_direction=ObjectiveMeasurementDirection.LOWER,
            points=[ObjectiveMeasurementPoint(date="2027-01-10", value=245.5, note="Baseline")],
        )
    )
    obj.proposals.append(
        ObjectiveProposalRecord(
            proposal_id="prop_cache",
            question="Enable Redis cache?",
            options=[
                ObjectiveProposalOption(option_id="opt_a", label="Yes", cost="$20/mo", consequence="Lower latency"),
                ObjectiveProposalOption(option_id="opt_b", label="No", cost="$0", consequence="Keep current latency"),
            ],
            recommended_option_id="opt_a",
            state=ObjectiveProposalState.OPEN,
        )
    )
    assert objective_version(obj) == expected_legacy_digest

    # Setting target_date or needs changes objective_version; updating only need.updated_at does not.
    obj.target_date = "2027-06-30"
    v_with_date = objective_version(obj)
    assert v_with_date != expected_legacy_digest

    obj.needs.append(
        ObjectiveNeedRecord(
            need_id="need_1",
            from_objective_id="obj_upstream",
            what="Signed schema spec",
            needed_by="2027-05-01",
            state=ObjectiveNeedState.OPEN,
            updated_at="2027-01-01T00:00:00+00:00",
        )
    )
    v_with_need = objective_version(obj)
    assert v_with_need != v_with_date

    obj.needs[0].updated_at = "2027-01-02T00:00:00+00:00"
    assert objective_version(obj) == v_with_need

    # Clearing target_date and needs returns to the legacy digest.
    obj.target_date = None
    obj.needs.clear()
    assert objective_version(obj) == expected_legacy_digest


def test_objective_and_plan_step_tracking_bounds_and_validation() -> None:
    """Validate ISO dates, finite numbers, collection limits (including tightened C04 limits), and step date order."""

    from pydantic import ValidationError
    from custom_messages.contracts.task_v1 import ExecutionPlanItem
    from custom_messages.records.objectives import (
        MAX_OBJECTIVE_MEASUREMENT_NOTE_CHARS,
        MAX_OBJECTIVE_MEASUREMENT_POINTS,
        MAX_OBJECTIVE_MEASUREMENTS,
        MAX_OBJECTIVE_NEEDS,
        MAX_OBJECTIVE_PROPOSALS,
        ObjectiveMeasurementPoint,
        ObjectiveMeasurementRecord,
        ObjectiveNeedRecord,
        ObjectiveProposalOption,
        ObjectiveProposalRecord,
    )
    from custom_messages.records.plans import PlanStepRecord

    # Impossible calendar dates and reversed step date ranges are refused.
    for bad_date in ("2026-02-30", "2026-13-01", "1969-12-31", "not-a-date"):
        with pytest.raises(ValidationError):
            ObjectiveRecord(
                title="Bad date",
                desired_outcome="x",
                why="y",
                horizon=ObjectiveHorizon.FINITE,
                target_date=bad_date,
            )
    # Valid leap year passes.
    leap = ObjectiveRecord(
        title="Leap",
        desired_outcome="x",
        why="y",
        horizon=ObjectiveHorizon.FINITE,
        target_date="2028-02-29",
    )
    assert leap.target_date == "2028-02-29"

    # Booleans, NaN, infinities, >1e15, OverflowError ints (10**400), underscore strings, and >8 decimals are refused (C14, C18).
    from custom_messages.contracts.common_v1 import format_decimal_string

    for bad_value in (
        True,
        False,
        float("nan"),
        float("inf"),
        float("-inf"),
        2e15,
        10**400,
        "1_000",
        "12_34.5",
        "1e9999999",
        "-1e9999999",
        "1e-9999999",
        3e-9,
        1e-10,
        -1e-9,
        0.123456789,
        "3e-9",
        "0.000000003",
    ):
        with pytest.raises(ValidationError):
            ObjectiveMeasurementPoint(date="2027-01-01", value=bad_value)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ObjectiveMeasurementRecord(name="Overflow", target=10**400)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ObjectiveMeasurementRecord(name="TooPrecise", target=3e-9)
    assert format_decimal_string(100.0) == "100"
    assert format_decimal_string(-0.0) == "0"
    assert format_decimal_string(118.25) == "118.25"
    assert format_decimal_string(1e-8) == "0.00000001"
    assert format_decimal_string(-1e-8) == "-0.00000001"
    assert format_decimal_string(1e15) == "1000000000000000"
    for bad_dec in (10**400, "1_000", "1e9999999", "-1e9999999", "1e-9999999", float("inf"), 3e-9, 1e-10, 0.123456789):
        with pytest.raises(ValueError):
            format_decimal_string(bad_dec)

    # Tightened C04 limits: note <= 100 chars, max 12 proposals, max 12 measurements, max 60 points, max 25 needs.
    assert MAX_OBJECTIVE_MEASUREMENT_NOTE_CHARS == 100
    assert MAX_OBJECTIVE_PROPOSALS == 12
    assert MAX_OBJECTIVE_MEASUREMENTS == 12
    assert MAX_OBJECTIVE_MEASUREMENT_POINTS == 60
    assert MAX_OBJECTIVE_NEEDS == 25

    with pytest.raises(ValidationError):
        ObjectiveMeasurementPoint(date="2027-01-01", value=1.0, note="x" * 101)

    # Points sort ascending and refuse duplicate dates.
    meas = ObjectiveMeasurementRecord(
        name="Cost",
        points=[
            ObjectiveMeasurementPoint(date="2027-02-01", value=12.0),
            ObjectiveMeasurementPoint(date="2027-01-01", value=15.0),
        ],
    )
    assert [p.date for p in meas.points] == ["2027-01-01", "2027-02-01"]
    with pytest.raises(ValidationError):
        ObjectiveMeasurementRecord(
            name="Dup",
            points=[
                ObjectiveMeasurementPoint(date="2027-01-01", value=1.0),
                ObjectiveMeasurementPoint(date="2027-01-01", value=2.0),
            ],
        )

    # Proposals require 2-4 options with unique IDs, valid refs, and state/choice consistency (C15).
    from custom_messages.enums import ObjectiveProposalState

    opts = [
        ObjectiveProposalOption(option_id="a", label="A"),
        ObjectiveProposalOption(option_id="b", label="B"),
    ]
    with pytest.raises(ValidationError):
        ObjectiveProposalRecord(question="Too few", options=[opts[0]])
    with pytest.raises(ValidationError):
        ObjectiveProposalRecord(question="Bad rec", options=opts, recommended_option_id="missing")
    with pytest.raises(ValidationError):
        ObjectiveProposalRecord(
            question="Bad chosen",
            options=opts,
            state=ObjectiveProposalState.ANSWERED,
            chosen_option_id="missing",
        )
    with pytest.raises(ValidationError):
        ObjectiveProposalRecord(
            question="Open with chosen",
            options=opts,
            state=ObjectiveProposalState.OPEN,
            chosen_option_id="a",
        )
    with pytest.raises(ValidationError):
        ObjectiveProposalRecord(
            question="Withdrawn with chosen",
            options=opts,
            state=ObjectiveProposalState.WITHDRAWN,
            chosen_option_id="a",
        )
    with pytest.raises(ValidationError):
        ObjectiveProposalRecord(
            question="Answered without answer",
            options=opts,
            state=ObjectiveProposalState.ANSWERED,
        )
    answered_choice = ObjectiveProposalRecord(
        question="Answered by option",
        options=opts,
        state=ObjectiveProposalState.ANSWERED,
        chosen_option_id="a",
    )
    assert answered_choice.chosen_option_id == "a"
    answered_text = ObjectiveProposalRecord(
        question="Answered by text",
        options=opts,
        state=ObjectiveProposalState.ANSWERED,
        answer_summary="Go with neither; wait a week.",
    )
    assert answered_text.chosen_option_id is None
    withdrawn_note = ObjectiveProposalRecord(
        question="Withdrawn",
        options=opts,
        state=ObjectiveProposalState.WITHDRAWN,
        answer_summary="No longer needed.",
    )
    assert withdrawn_note.state is ObjectiveProposalState.WITHDRAWN
    with pytest.raises(ValidationError):
        ObjectiveProposalRecord(
            question="Dup opt",
            options=[
                ObjectiveProposalOption(option_id="same", label="One"),
                ObjectiveProposalOption(option_id="same", label="Two"),
            ],
        )

    # PlanStepRecord and ExecutionPlanItem keep missing dates as None and reject expected_start > expected_end.
    step = PlanStepRecord(title="S1", objective="Do S1")
    item = ExecutionPlanItem(title="I1", rationale="Why I1")
    assert (step.expected_start, step.expected_end, step.started_at, step.ended_at) == (None, None, None, None)
    assert (item.expected_start, item.expected_end, item.started_at, item.ended_at) == (None, None, None, None)

    for model_cls, kwargs in (
        (PlanStepRecord, {"title": "S1", "objective": "Do S1"}),
        (ExecutionPlanItem, {"title": "I1", "rationale": "Why I1"}),
    ):
        with pytest.raises(ValidationError):
            model_cls(**kwargs, expected_start="2027-03-10", expected_end="2027-03-01")
        valid = model_cls(**kwargs, expected_start="2027-03-01", expected_end="2027-03-01")
        assert (valid.expected_start, valid.expected_end) == ("2027-03-01", "2027-03-01")

    # Enforce collection caps on ObjectiveRecord.
    with pytest.raises(ValidationError):
        ObjectiveRecord(
            title="Too many proposals",
            desired_outcome="x",
            why="y",
            horizon=ObjectiveHorizon.FINITE,
            proposals=[
                ObjectiveProposalRecord(proposal_id=f"p_{i}", question=f"Q{i}", options=opts)
                for i in range(MAX_OBJECTIVE_PROPOSALS + 1)
            ],
        )
    with pytest.raises(ValidationError):
        ObjectiveRecord(
            title="Too many needs",
            desired_outcome="x",
            why="y",
            horizon=ObjectiveHorizon.FINITE,
            needs=[
                ObjectiveNeedRecord(need_id=f"n_{i}", from_objective_id=f"obj_{i}", what="thing")
                for i in range(MAX_OBJECTIVE_NEEDS + 1)
            ],
        )


def test_change_ledger_per_entry_measurement_and_proposal_conflict_isolation(settings) -> None:
    """C03/C12: Six concurrent requests appending different measurements or new points succeed without
    refusal or escalation, while concurrent corrections to the same point or edits to the same proposal
    still require a person's decision."""

    from datetime import date, datetime, timedelta, timezone

    from custom_messages.enums import ObjectiveProposalState
    from custom_messages.records.objectives import (
        MAX_OBJECTIVE_MEASUREMENT_POINTS,
        ObjectiveMeasurementPoint,
        ObjectiveMeasurementRecord,
        ObjectiveProposalOption,
        ObjectiveProposalRecord,
    )
    from storage.change_ledger import ChangeRequestStore, ChangeWriter, ChangeWriterKind
    from storage.objective_changes import ObjectiveWriter

    repo = _repository(settings)
    requests = ChangeRequestStore(settings)
    now = datetime.now(timezone.utc)
    _stored(repo, owner_canonical_user_id="usr_ana")

    # 1. Six open requests each record their own distinct measurement: none refused, no escalation (C12).
    writers: list[ObjectiveWriter] = []
    for idx in range(6):
        req_id = f"req_meas_{idx}"
        requests.open(team_id="team_1", request_id=req_id, person_id="usr_ana", now=now)
        kind = ChangeWriterKind.SCHEDULED if idx == 0 else ChangeWriterKind.REQUEST
        writers.append(
            ObjectiveWriter(
                team_id="team_1",
                writer=ChangeWriter(kind, request_id=req_id, person_id="usr_ana"),
            )
        )

    for idx, writer in enumerate(writers):
        def _add_series(obj: ObjectiveRecord, i: int = idx) -> bool:
            obj.measurements.append(
                ObjectiveMeasurementRecord(
                    measurement_id=f"meas_{i}",
                    name=f"Metric {i}",
                    unit="ms",
                    points=[ObjectiveMeasurementPoint(date="2027-01-10", value=float(10 + i))],
                )
            )
            return True

        saved = repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_add_series, writer=writer)
        assert saved is not None
        assert len(saved.measurements) == idx + 1

    # Verify the change ledger recorded these as APPEND rows naming the measurement field (C12).
    with repo._connect() as conn:
        append_rows = conn.execute(
            "SELECT change_type, changed_fields FROM change_ledger "
            "WHERE team_id = 'team_1' AND record_kind = 'objective' AND record_key = 'objective_1' "
            "AND change_type = 'append' ORDER BY position"
        ).fetchall()
    assert len(append_rows) == 6
    assert [json.loads(str(row[1])) for row in append_rows] == [
        [f"measurement_names:metric {i}", f"measurements:meas_{i}"] for i in range(6)
    ]

    # Verify appending a new point that thins the oldest point at the 60-point cap is also an APPEND (no conflict).
    base_day = date(2027, 1, 1)
    sixty_points = [
        ObjectiveMeasurementPoint(date=(base_day + timedelta(days=offset)).isoformat(), value=float(100 + offset))
        for offset in range(MAX_OBJECTIVE_MEASUREMENT_POINTS)
    ]

    def _seed_sixty(obj: ObjectiveRecord) -> bool:
        obj.measurements[0].points = list(sixty_points)
        return True

    repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_seed_sixty)

    requests.open(team_id="team_1", request_id="req_thin_a", person_id="usr_ana", now=now)
    requests.open(team_id="team_1", request_id="req_thin_b", person_id="usr_ana", now=now)
    thin_a = ObjectiveWriter(
        team_id="team_1", writer=ChangeWriter(ChangeWriterKind.REQUEST, request_id="req_thin_a", person_id="usr_ana")
    )
    thin_b = ObjectiveWriter(
        team_id="team_1", writer=ChangeWriter(ChangeWriterKind.REQUEST, request_id="req_thin_b", person_id="usr_ana")
    )

    def _append_day_61(obj: ObjectiveRecord) -> bool:
        obj.measurements[0].points = obj.measurements[0].points[1:] + [
            ObjectiveMeasurementPoint(date=(base_day + timedelta(days=60)).isoformat(), value=160.0)
        ]
        return True

    def _append_day_62(obj: ObjectiveRecord) -> bool:
        obj.measurements[0].points = obj.measurements[0].points[1:] + [
            ObjectiveMeasurementPoint(date=(base_day + timedelta(days=61)).isoformat(), value=161.0)
        ]
        return True

    repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_append_day_61, writer=thin_a)
    thinned = repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_append_day_62, writer=thin_b)
    assert thinned is not None
    assert len(thinned.measurements[0].points) == MAX_OBJECTIVE_MEASUREMENT_POINTS
    assert thinned.measurements[0].points[-1].value == 161.0

    # 2. Correcting an EXISTING point from two open requests still uses CHANGE and conflicts (C12).
    requests.open(team_id="team_1", request_id="req_corr_1", person_id="usr_ana", now=now)
    requests.open(team_id="team_1", request_id="req_corr_2", person_id="usr_ana", now=now)
    corr_1 = ObjectiveWriter(
        team_id="team_1", writer=ChangeWriter(ChangeWriterKind.REQUEST, request_id="req_corr_1", person_id="usr_ana")
    )
    corr_2 = ObjectiveWriter(
        team_id="team_1", writer=ChangeWriter(ChangeWriterKind.REQUEST, request_id="req_corr_2", person_id="usr_ana")
    )

    def _correct_last_to_118(obj: ObjectiveRecord) -> bool:
        obj.measurements[0].points[-1].value = 118.0
        return True

    def _correct_last_to_125(obj: ObjectiveRecord) -> bool:
        obj.measurements[0].points[-1].value = 125.0
        return True

    repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_correct_last_to_118, writer=corr_1)
    with pytest.raises(ChangeRefused) as unseen_corr:
        repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_correct_last_to_125, writer=corr_2)
    assert unseen_corr.value.reason is ChangeRefusal.CHANGE_CONFLICT
    with pytest.raises(ChangeRefused) as overlap_corr:
        repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_correct_last_to_125, writer=corr_2)
    assert overlap_corr.value.reason is ChangeRefusal.NEEDS_PERSON_DECISION
    last_point_key = f"measurements:meas_0:{thinned.measurements[0].points[-1].date}"
    assert last_point_key in overlap_corr.value.details["brief"]["now"]
    assert last_point_key in overlap_corr.value.details["brief"]["you_planned"]

    # 3. Same-proposal concurrent edit still escalates to needs_person_decision.
    opts = [
        ObjectiveProposalOption(option_id="a", label="Option A"),
        ObjectiveProposalOption(option_id="b", label="Option B"),
    ]
    def add_shared_proposal(obj: ObjectiveRecord) -> bool:
        obj.proposals.append(ObjectiveProposalRecord(proposal_id="prop_shared", question="Pick one?", options=opts))
        return True

    repo.change_objective("objective_1", owner_agent_id=SCOPE, change=add_shared_proposal)
    requests.open(team_id="team_1", request_id="req_one", person_id="usr_ana", now=now)
    requests.open(team_id="team_1", request_id="req_two", person_id="usr_ana", now=now)
    writer_one = ObjectiveWriter(
        team_id="team_1",
        writer=ChangeWriter(ChangeWriterKind.REQUEST, request_id="req_one", person_id="usr_ana"),
    )
    writer_two = ObjectiveWriter(
        team_id="team_1",
        writer=ChangeWriter(ChangeWriterKind.REQUEST, request_id="req_two", person_id="usr_ana"),
    )

    def edit_prop_one(obj: ObjectiveRecord) -> bool:
        obj.proposals[0].state = ObjectiveProposalState.ANSWERED
        obj.proposals[0].chosen_option_id = "a"
        obj.proposals[0].answer_summary = "Request one answered A"
        return True

    def edit_prop_two(obj: ObjectiveRecord) -> bool:
        obj.proposals[0].state = ObjectiveProposalState.ANSWERED
        obj.proposals[0].chosen_option_id = "b"
        obj.proposals[0].answer_summary = "Request two answered B"
        return True

    repo.change_objective("objective_1", owner_agent_id=SCOPE, change=edit_prop_one, writer=writer_one)
    with pytest.raises(ChangeRefused) as unseen_prop:
        repo.change_objective("objective_1", owner_agent_id=SCOPE, change=edit_prop_two, writer=writer_two)
    assert unseen_prop.value.reason is ChangeRefusal.CHANGE_CONFLICT

    # Retry on the SAME proposal must be refused with needs_person_decision.
    with pytest.raises(ChangeRefused) as overlap_prop:
        repo.change_objective("objective_1", owner_agent_id=SCOPE, change=edit_prop_two, writer=writer_two)
    assert overlap_prop.value.reason is ChangeRefusal.NEEDS_PERSON_DECISION
    assert "proposals:prop_shared" in overlap_prop.value.details["brief"]["now"]
    assert "proposals:prop_shared" in overlap_prop.value.details["brief"]["you_planned"]

    # Adding a DIFFERENT proposal from writer_two still succeeds!
    def add_other_proposal(obj: ObjectiveRecord) -> bool:
        obj.proposals.append(ObjectiveProposalRecord(proposal_id="prop_other", question="Another choice?", options=opts))
        return True

    updated_other = repo.change_objective("objective_1", owner_agent_id=SCOPE, change=add_other_proposal, writer=writer_two)
    assert updated_other is not None
    assert {p.proposal_id for p in updated_other.proposals} == {"prop_shared", "prop_other"}


def test_store_validation_refuses_invalid_in_place_objective_and_plan_mutations(settings) -> None:
    """C11: In-place mutations that violate ObjectiveRecord limits or PlanStepRecord date ranges are
    refused before writing so the stored records remain untouched and readable."""

    from pydantic import ValidationError

    from custom_messages.records.objectives import (
        MAX_OBJECTIVE_MEASUREMENTS,
        ObjectiveMeasurementPoint,
        ObjectiveMeasurementRecord,
    )
    from custom_messages.records.plans import PlanRecord, PlanStepRecord
    from storage.plan_repository import create_plan_repository

    repo = _repository(settings)
    _stored(repo, owner_canonical_user_id="usr_ana")

    # Over-limit in-place measurement append is refused and stored Objective stays readable.
    def _append_too_many(obj: ObjectiveRecord) -> bool:
        for i in range(MAX_OBJECTIVE_MEASUREMENTS + 1):
            obj.measurements.append(ObjectiveMeasurementRecord(measurement_id=f"m_{i}", name=f"M{i}"))
        return True

    with pytest.raises(ValidationError):
        repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_append_too_many)

    still_valid = repo.get_objective("objective_1", owner_agent_id=SCOPE)
    assert still_valid is not None
    assert still_valid.measurements == []
    listed = repo.list_objectives_for_user(owner_canonical_user_id="usr_ana", team_id="team_1")
    assert [item.objective_id for item in listed] == ["objective_1"]

    # Duplicate point date mutated in place is refused and stored Objective stays readable.
    def _seed_one_measurement(obj: ObjectiveRecord) -> bool:
        obj.measurements.append(
            ObjectiveMeasurementRecord(
                measurement_id="m_valid",
                name="Latency",
                points=[ObjectiveMeasurementPoint(date="2027-02-01", value=100.0)],
            )
        )
        return True

    repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_seed_one_measurement)

    def _append_dup_date(obj: ObjectiveRecord) -> bool:
        obj.measurements[0].points.append(ObjectiveMeasurementPoint(date="2027-02-01", value=105.0))
        return True

    with pytest.raises(ValidationError):
        repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_append_dup_date)
    after_dup = repo.get_objective("objective_1", owner_agent_id=SCOPE)
    assert after_dup is not None
    assert [p.value for p in after_dup.measurements[0].points] == [100.0]

    # PlanRepository refuses a PlanStepRecord mutated in place with expected_end < expected_start.
    plan_repo = create_plan_repository(settings, logger=logging.getLogger("test_plan_validation"))
    plan = PlanRecord(
        plan_id="plan_valid_1",
        owner_agent_id=SCOPE,
        root_task_id="task_1",
        objective_id="objective_1",
        plan_steps=[
            PlanStepRecord(
                step_id="step_1",
                title="Run check",
                objective="Verify dates",
                expected_start="2027-03-01",
                expected_end="2027-03-10",
            )
        ],
    )
    plan_repo.save_plan(plan)
    plan.plan_steps[0].expected_end = "2027-02-01"
    with pytest.raises(ValidationError):
        plan_repo.save_plan(plan)
    reloaded_plan = plan_repo.get_plan("plan_valid_1", owner_agent_id=SCOPE)
    assert reloaded_plan is not None
    assert reloaded_plan.plan_steps[0].expected_end == "2027-03-10"


def test_measurement_conflict_inbox_card_shows_differing_point_and_readable_name(tmp_path) -> None:
    """C13: In a 60-point measurement series, editing the last (or first) point from two open requests
    produces distinct Current values and Planned change lines in both the brief and the 180-char Inbox
    card, showing the measurement name instead of its raw internal id."""

    import threading
    from datetime import date, datetime, timedelta, timezone
    from types import SimpleNamespace

    from assistant_gateway.access_inbox import GatewayAccessInbox
    from custom_messages.enums import ChangeRecordKind, ObjectiveMeasurementDirection
    from custom_messages.records.objectives import (
        MAX_OBJECTIVE_MEASUREMENT_POINTS,
        ObjectiveMeasurementPoint,
        ObjectiveMeasurementRecord,
    )
    from storage.change_cases import ChangeCaseRecord
    from storage.change_ledger import (
        CaseState,
        ChangeRequestStore,
        ChangeWriter,
        ChangeWriterKind,
    )
    from storage.objective_changes import ObjectiveWriter

    sqlite_settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "inbox_card.db")}}
    )
    repo = _repository(sqlite_settings)
    requests = ChangeRequestStore(sqlite_settings)
    now = datetime.now(timezone.utc)
    _stored(repo, owner_canonical_user_id="usr_ana")

    base_day = date(2027, 1, 1)
    sixty_points = [
        ObjectiveMeasurementPoint(date=(base_day + timedelta(days=offset)).isoformat(), value=float(50 + offset))
        for offset in range(MAX_OBJECTIVE_MEASUREMENT_POINTS)
    ]
    last_date = sixty_points[-1].date
    first_date = sixty_points[0].date

    def _seed_series(obj: ObjectiveRecord) -> bool:
        obj.measurements.append(
            ObjectiveMeasurementRecord(
                measurement_id="obj_meas_p95",
                name="P95 Latency",
                unit="ms",
                target=100.0,
                better_direction=ObjectiveMeasurementDirection.LOWER,
                points=list(sixty_points),
            )
        )
        return True

    repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_seed_series)

    # Create a minimal GatewayAccessInbox shell to invoke the real change_review_view formatter.
    inbox = GatewayAccessInbox.__new__(GatewayAccessInbox)
    inbox._change_resolution_lock = threading.Lock()
    inbox._claimed_change_resolutions = {}
    inbox._queued_change_resolutions = set()
    inbox._memberships = SimpleNamespace(display_name=lambda _pid: "Ana")
    inbox._settings = SimpleNamespace(lead_agent_type="TeamArchitect")

    for tag, point_index, target_date, val_a, val_b in (
        ("last", -1, last_date, 118.0, 125.0),
        ("first", 0, first_date, 42.0, 49.0),
    ):
        req_a = f"req_{tag}_a"
        req_b = f"req_{tag}_b"
        requests.open(team_id="team_1", request_id=req_a, person_id="usr_ana", now=now)
        requests.open(team_id="team_1", request_id=req_b, person_id="usr_ana", now=now)
        wa = ObjectiveWriter(
            team_id="team_1", writer=ChangeWriter(ChangeWriterKind.REQUEST, request_id=req_a, person_id="usr_ana")
        )
        wb = ObjectiveWriter(
            team_id="team_1", writer=ChangeWriter(ChangeWriterKind.REQUEST, request_id=req_b, person_id="usr_ana")
        )

        def _edit_a(obj: ObjectiveRecord, idx: int = point_index, val: float = val_a) -> bool:
            obj.measurements[0].points[idx].value = val
            return True

        def _edit_b(obj: ObjectiveRecord, idx: int = point_index, val: float = val_b) -> bool:
            obj.measurements[0].points[idx].value = val
            return True

        repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_edit_a, writer=wa)
        with pytest.raises(ChangeRefused) as refused:
            repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_edit_b, writer=wb)
        brief = refused.value.details["brief"]
        key = f"measurements:obj_meas_p95:{target_date}"
        assert "message_class" not in brief["now"][key]
        assert brief["now"][key] != brief["you_planned"][key]
        assert f"{target_date}: {int(val_a)} ms" in brief["now"][key]
        assert f"{target_date}: {int(val_b)} ms" in brief["you_planned"][key]

        case = ChangeCaseRecord(
            team_id="team_1",
            case_id=brief["case_id"],
            request_id=req_b,
            person_id="usr_ana",
            record_kind=ChangeRecordKind.OBJECTIVE,
            record_key="objective_1",
            shown_position=1,
            state=CaseState.ASKED,
            opened_at_utc=now.isoformat(),
            updated_at_utc=now.isoformat(),
            record_label="Old title",
            planned_fields=(key,),
            brief_json=json.dumps(brief),
            review_request_id=f"cr_{tag}",
            question="Which latency point should we keep?",
        )
        card = inbox.change_review_view(case, viewer_id="usr_ana")
        effects_by_prefix = {line.split(": ", 1)[0]: line for line in card["effect"] if ": " in line}
        assert effects_by_prefix["Current values"] != effects_by_prefix["Planned change"]
        assert f"{target_date}: {int(val_a)} ms" in effects_by_prefix["Current values"]
        assert f"{target_date}: {int(val_b)} ms" in effects_by_prefix["Planned change"]
        assert "P95 Latency (ms)" in effects_by_prefix["Fields affected"]
        assert "measurements:obj_meas_p95" not in "\n".join(card["effect"])


def test_measurement_append_conflicts_with_same_date_removal_and_metadata_not_other_dates(settings) -> None:
    """C16: An APPEND row for a measurement point stays conflict-free against appends to other dates or
    series and against corrections to older points, but blocks another open request from silently
    overwriting that same date, removing the series, or changing its name/unit/target."""

    from datetime import datetime, timezone

    from custom_messages.records.objectives import ObjectiveMeasurementPoint, ObjectiveMeasurementRecord
    from storage.change_ledger import (
        ChangeRequestStore,
        ChangeWriter,
        ChangeWriterKind,
        unnoticed_changes,
    )
    from storage.objective_changes import ObjectiveWriter
    from storage.sql_dialect import POSTGRES, SQLITE

    repo = _repository(settings)
    requests = ChangeRequestStore(settings)
    now = datetime.now(timezone.utc)
    _stored(repo, owner_canonical_user_id="usr_ana")

    def _seed(obj: ObjectiveRecord) -> bool:
        obj.measurements.append(
            ObjectiveMeasurementRecord(
                measurement_id="meas_lat",
                name="Latency",
                unit="ms",
                target=100.0,
                points=[ObjectiveMeasurementPoint(date="2027-01-01", value=100.0)],
            )
        )
        obj.measurements.append(
            ObjectiveMeasurementRecord(
                measurement_id="meas_err",
                name="Error Rate",
                unit="%",
                points=[ObjectiveMeasurementPoint(date="2027-01-01", value=1.0)],
            )
        )
        return True

    repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_seed)

    def _open_writer(req_id: str, kind: ChangeWriterKind = ChangeWriterKind.REQUEST) -> ObjectiveWriter:
        requests.open(team_id="team_1", request_id=req_id, person_id="usr_ana", now=now)
        return ObjectiveWriter(team_id="team_1", writer=ChangeWriter(kind, request_id=req_id, person_id="usr_ana"))

    req_a = _open_writer("req_c16_a")
    req_b_overwrite = _open_writer("req_c16_b_overwrite", ChangeWriterKind.SCHEDULED)
    req_c_remove = _open_writer("req_c16_c_remove")
    req_d_meta = _open_writer("req_c16_d_meta")
    req_e_old_point = _open_writer("req_c16_e_old_point")
    req_f_other_series = _open_writer("req_c16_f_other_series")

    # Request A appends 2027-01-02: 118 (stored as APPEND on measurements:meas_lat:2027-01-02).
    def _append_118(obj: ObjectiveRecord) -> bool:
        obj.measurements[0].points.append(ObjectiveMeasurementPoint(date="2027-01-02", value=118.0))
        return True

    repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_append_118, writer=req_a)

    # 1. Request E corrects an OLD point (2027-01-01) -> succeeds (distinct date from A's append).
    def _correct_old_point(obj: ObjectiveRecord) -> bool:
        obj.measurements[0].points[0].value = 95.0
        return True

    updated_old = repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_correct_old_point, writer=req_e_old_point)
    assert updated_old is not None
    assert [(p.date, p.value) for p in updated_old.measurements[0].points] == [
        ("2027-01-01", 95.0),
        ("2027-01-02", 118.0),
    ]

    # 2. Request F appends to a different series -> succeeds without refusal.
    def _append_other_series(obj: ObjectiveRecord) -> bool:
        obj.measurements[1].points.append(ObjectiveMeasurementPoint(date="2027-01-02", value=0.8))
        return True

    updated_other = repo.change_objective(
        "objective_1", owner_agent_id=SCOPE, change=_append_other_series, writer=req_f_other_series
    )
    assert updated_other is not None
    assert len(updated_other.measurements[1].points) == 2

    # 3. Request B tries to overwrite the SAME date 2027-01-02 with 125 -> refused! 118 is preserved.
    def _overwrite_125(obj: ObjectiveRecord) -> bool:
        for pt in obj.measurements[0].points:
            if pt.date == "2027-01-02":
                pt.value = 125.0
                return True
        obj.measurements[0].points.append(ObjectiveMeasurementPoint(date="2027-01-02", value=125.0))
        return True

    with pytest.raises(ChangeRefused) as unseen_ow:
        repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_overwrite_125, writer=req_b_overwrite)
    assert unseen_ow.value.reason is ChangeRefusal.CHANGE_CONFLICT
    with pytest.raises(ChangeRefused) as overlap_ow:
        repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_overwrite_125, writer=req_b_overwrite)
    assert overlap_ow.value.reason is ChangeRefusal.NEEDS_PERSON_DECISION
    stored_after_ow = _get(repo)
    assert [p.value for p in stored_after_ow.measurements[0].points if p.date == "2027-01-02"] == [118.0]

    # 4. Request C tries to remove the whole series meas_lat -> refused!
    def _remove_series(obj: ObjectiveRecord) -> bool:
        obj.measurements = [m for m in obj.measurements if m.measurement_id != "meas_lat"]
        return True

    with pytest.raises(ChangeRefused) as unseen_rm:
        repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_remove_series, writer=req_c_remove)
    assert unseen_rm.value.reason is ChangeRefusal.CHANGE_CONFLICT
    with pytest.raises(ChangeRefused) as overlap_rm:
        repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_remove_series, writer=req_c_remove)
    assert overlap_rm.value.reason is ChangeRefusal.NEEDS_PERSON_DECISION
    assert any(m.measurement_id == "meas_lat" for m in _get(repo).measurements)

    # 5. Request D tries to change meas_lat's unit/target -> refused!
    def _change_unit(obj: ObjectiveRecord) -> bool:
        obj.measurements[0].unit = "s"
        return True

    with pytest.raises(ChangeRefused) as unseen_meta:
        repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_change_unit, writer=req_d_meta)
    assert unseen_meta.value.reason is ChangeRefusal.CHANGE_CONFLICT
    with pytest.raises(ChangeRefused) as overlap_meta:
        repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_change_unit, writer=req_d_meta)
    assert overlap_meta.value.reason is ChangeRefusal.NEEDS_PERSON_DECISION
    assert _get(repo).measurements[0].unit == "ms"

    # 6. unnoticed_changes surfaces field-scoped measurement APPENDs to another request that touched the Objective.
    dialect = POSTGRES if settings.postgres_dsn else SQLITE
    with repo._connect() as conn:
        noticed = unnoticed_changes(
            conn, dialect, team_id="team_1", request_id="req_c16_a", person_id="usr_ana"
        )
    assert len(noticed) == 1
    assert noticed[0].fields == ("measurements:meas_err:2027-01-02",)


def test_review_card_distinguishes_proposal_question_fourth_option_and_renamed_measurement(tmp_path) -> None:
    """C17: The Inbox review card labels Current values from 'now' and Planned change from 'you_planned',
    and surfaces differing proposal parts first so changed questions, 4th-option edits, renamed
    measurements, and changed units always render distinct lines."""

    import threading
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from assistant_gateway.access_inbox import GatewayAccessInbox
    from custom_messages.enums import ChangeRecordKind, ObjectiveProposalState
    from custom_messages.records.objectives import (
        ObjectiveMeasurementPoint,
        ObjectiveMeasurementRecord,
        ObjectiveProposalOption,
        ObjectiveProposalRecord,
    )
    from storage.change_cases import ChangeCaseRecord
    from storage.change_ledger import CaseState, ChangeRequestStore, ChangeWriter, ChangeWriterKind
    from storage.objective_changes import ObjectiveWriter

    sqlite_settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "c17_cards.db")}}
    )
    repo = _repository(sqlite_settings)
    requests = ChangeRequestStore(sqlite_settings)
    now = datetime.now(timezone.utc)
    _stored(repo, owner_canonical_user_id="usr_ana")

    def _seed(obj: ObjectiveRecord) -> bool:
        obj.measurements.append(
            ObjectiveMeasurementRecord(
                measurement_id="meas_lat",
                name="Lat",
                unit="s",
                target=2.0,
                points=[ObjectiveMeasurementPoint(date="2027-01-01", value=1.0)],
            )
        )
        obj.proposals.append(
            ObjectiveProposalRecord(
                proposal_id="prop_vendor",
                question="Original question?",
                options=[
                    ObjectiveProposalOption(
                        option_id="opt_1",
                        label="Alpha",
                        cost="1 week of engineering effort",
                        consequence="Keeps the existing regional pipeline without downtime",
                    ),
                    ObjectiveProposalOption(
                        option_id="opt_2",
                        label="Beta",
                        cost="2 weeks of engineering effort",
                        consequence="Adds dual-write verification across two storage nodes",
                    ),
                    ObjectiveProposalOption(
                        option_id="opt_3",
                        label="Gamma",
                        cost="3 weeks of engineering effort",
                        consequence="Moves the whole pipeline to a dedicated worker pool",
                    ),
                    ObjectiveProposalOption(
                        option_id="opt_4",
                        label="Delta",
                        cost="$500",
                        consequence="Fastest rollout",
                    ),
                ],
                recommended_option_id="opt_1",
                state=ObjectiveProposalState.OPEN,
            )
        )
        return True

    repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_seed)

    inbox = GatewayAccessInbox.__new__(GatewayAccessInbox)
    inbox._change_resolution_lock = threading.Lock()
    inbox._claimed_change_resolutions = {}
    inbox._queued_change_resolutions = set()
    inbox._memberships = SimpleNamespace(display_name=lambda _pid: "Ana")
    inbox._settings = SimpleNamespace(lead_agent_type="TeamArchitect")

    def _run_conflict_card(tag: str, edit_a, edit_b, field_key: str) -> dict[str, str]:
        req_a, req_b = f"req_c17_{tag}_a", f"req_c17_{tag}_b"
        requests.open(team_id="team_1", request_id=req_a, person_id="usr_ana", now=now)
        requests.open(team_id="team_1", request_id=req_b, person_id="usr_ana", now=now)
        wa = ObjectiveWriter(
            team_id="team_1", writer=ChangeWriter(ChangeWriterKind.REQUEST, request_id=req_a, person_id="usr_ana")
        )
        wb = ObjectiveWriter(
            team_id="team_1", writer=ChangeWriter(ChangeWriterKind.REQUEST, request_id=req_b, person_id="usr_ana")
        )
        repo.change_objective("objective_1", owner_agent_id=SCOPE, change=edit_a, writer=wa)
        with pytest.raises(ChangeRefused) as refused:
            repo.change_objective("objective_1", owner_agent_id=SCOPE, change=edit_b, writer=wb)
        brief = refused.value.details["brief"]
        case = ChangeCaseRecord(
            team_id="team_1",
            case_id=brief["case_id"],
            request_id=req_b,
            person_id="usr_ana",
            record_kind=ChangeRecordKind.OBJECTIVE,
            record_key="objective_1",
            shown_position=1,
            state=CaseState.ASKED,
            opened_at_utc=now.isoformat(),
            updated_at_utc=now.isoformat(),
            record_label="Old title",
            planned_fields=(field_key,),
            brief_json=json.dumps(brief),
            review_request_id=f"cr_c17_{tag}",
            question="Which edit should we keep?",
        )
        card = inbox.change_review_view(case, viewer_id="usr_ana")
        return {line.split(": ", 1)[0]: line for line in card["effect"] if ": " in line}

    # (1) Different proposal questions: each side takes its own question as label.
    q_lines = _run_conflict_card(
        "question",
        lambda o: (setattr(o.proposals[0], "question", "Should we pick Redis?") or True),
        lambda o: (setattr(o.proposals[0], "question", "Should we pick Memcached?") or True),
        "proposals:prop_vendor",
    )
    assert q_lines["Current values"] != q_lines["Planned change"]
    assert "proposal (Should we pick Redis?)" in q_lines["Current values"]
    assert "Memcached" not in q_lines["Current values"]
    assert "proposal (Should we pick Memcached?)" in q_lines["Planned change"]

    # (2) Different cost on the fourth option: differing option comes first, visible inside 180 chars.
    opt4_lines = _run_conflict_card(
        "opt4",
        lambda o: (setattr(o.proposals[0].options[3], "cost", "$1200") or True),
        lambda o: (setattr(o.proposals[0].options[3], "cost", "$4900") or True),
        "proposals:prop_vendor",
    )
    assert opt4_lines["Current values"] != opt4_lines["Planned change"]
    assert "Delta (cost: $1200)" in opt4_lines["Current values"]
    assert "Delta (cost: $4900)" in opt4_lines["Planned change"]

    # (3) Renamed measurement and changed unit: Current values keeps its own name/unit, Planned keeps its own.
    rename_lines = _run_conflict_card(
        "rename",
        lambda o: (setattr(o.measurements[0], "name", "Request Latency") or True),
        lambda o: (
            setattr(o.measurements[0], "name", "API P95 Latency")
            or setattr(o.measurements[0], "unit", "us")
            or True
        ),
        "measurements:meas_lat",
    )
    assert rename_lines["Current values"] != rename_lines["Planned change"]
    assert "measurement (Request Latency (s))" in rename_lines["Current values"]
    assert "1 s" in rename_lines["Current values"]
    assert "(us)" not in rename_lines["Current values"]
    assert "measurement (API P95 Latency (us))" in rename_lines["Planned change"]
    assert "1 us" in rename_lines["Planned change"]


def test_review_card_excerpts_long_option_consequence_long_question_and_fallback(tmp_path) -> None:
    """C24: Modified options omit unchanged parts and excerpt late differences; long proposal questions
    excerpt shortly before the first difference; if two truncated lines ever still match, the card says so."""

    import threading
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from assistant_gateway.access_inbox import GatewayAccessInbox
    from custom_messages.enums import ChangeRecordKind, ObjectiveProposalState
    from custom_messages.records.objectives import ObjectiveProposalOption, ObjectiveProposalRecord
    from storage.change_cases import ChangeCaseRecord
    from storage.change_ledger import CaseState, ChangeRequestStore, ChangeWriter, ChangeWriterKind
    from storage.objective_changes import ObjectiveWriter

    sqlite_settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "c24_cards.db")}}
    )
    repo = _repository(sqlite_settings)
    requests = ChangeRequestStore(sqlite_settings)
    now = datetime.now(timezone.utc)
    _stored(repo, owner_canonical_user_id="usr_ana")

    long_cost = "Requires two engineers for three sprints plus staging validation cluster ok"
    assert len(long_cost) >= 75
    cons_prefix = (
        "Preserves backward compatibility across all regional replicas while migrating active queues "
        "in batches after shadow traffic verification completes, with an expected cutover window of "
    )
    assert len(cons_prefix) > 150

    def _seed(obj: ObjectiveRecord) -> bool:
        obj.proposals.append(
            ObjectiveProposalRecord(
                proposal_id="prop_vendor",
                question="Original question?",
                options=[
                    ObjectiveProposalOption(option_id="opt_1", label="Alpha", cost="1w", consequence="Low risk"),
                    ObjectiveProposalOption(option_id="opt_2", label="Beta", cost="2w", consequence="Medium risk"),
                    ObjectiveProposalOption(option_id="opt_3", label="Gamma", cost="3w", consequence="High effort"),
                    ObjectiveProposalOption(
                        option_id="opt_4",
                        label="Delta",
                        cost=long_cost,
                        consequence=cons_prefix + "30 minutes of outage",
                    ),
                ],
                recommended_option_id="opt_1",
                state=ObjectiveProposalState.OPEN,
            )
        )
        return True

    repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_seed)

    inbox = GatewayAccessInbox.__new__(GatewayAccessInbox)
    inbox._change_resolution_lock = threading.Lock()
    inbox._claimed_change_resolutions = {}
    inbox._queued_change_resolutions = set()
    inbox._memberships = SimpleNamespace(display_name=lambda _pid: "Ana")
    inbox._settings = SimpleNamespace(lead_agent_type="TeamArchitect")

    def _run_conflict_card(tag: str, edit_a, edit_b, field_key: str) -> dict[str, str]:
        req_a, req_b = f"req_c24_{tag}_a", f"req_c24_{tag}_b"
        requests.open(team_id="team_1", request_id=req_a, person_id="usr_ana", now=now)
        requests.open(team_id="team_1", request_id=req_b, person_id="usr_ana", now=now)
        wa = ObjectiveWriter(
            team_id="team_1", writer=ChangeWriter(ChangeWriterKind.REQUEST, request_id=req_a, person_id="usr_ana")
        )
        wb = ObjectiveWriter(
            team_id="team_1", writer=ChangeWriter(ChangeWriterKind.REQUEST, request_id=req_b, person_id="usr_ana")
        )
        repo.change_objective("objective_1", owner_agent_id=SCOPE, change=edit_a, writer=wa)
        with pytest.raises(ChangeRefused) as refused:
            repo.change_objective("objective_1", owner_agent_id=SCOPE, change=edit_b, writer=wb)
        brief = refused.value.details["brief"]
        case = ChangeCaseRecord(
            team_id="team_1",
            case_id=brief["case_id"],
            request_id=req_b,
            person_id="usr_ana",
            record_kind=ChangeRecordKind.OBJECTIVE,
            record_key="objective_1",
            shown_position=1,
            state=CaseState.ASKED,
            opened_at_utc=now.isoformat(),
            updated_at_utc=now.isoformat(),
            record_label="Old title",
            planned_fields=(field_key,),
            brief_json=json.dumps(brief),
            review_request_id=f"cr_c24_{tag}",
            question="Which edit should we keep?",
        )
        card = inbox.change_review_view(case, viewer_id="usr_ana")
        return {line.split(": ", 1)[0]: line for line in card["effect"] if ": " in line}

    # (1) 4th option with unchanged 75-char cost and long consequences differing only at the end.
    long_cons_lines = _run_conflict_card(
        "long_cons",
        lambda o: (setattr(o.proposals[0].options[3], "consequence", cons_prefix + "5 minutes of outage") or True),
        lambda o: (setattr(o.proposals[0].options[3], "consequence", cons_prefix + "2 days of outage") or True),
        "proposals:prop_vendor",
    )
    assert long_cons_lines["Current values"] != long_cons_lines["Planned change"]
    assert "Delta ->" in long_cons_lines["Current values"]
    assert "5 minutes of outage" in long_cons_lines["Current values"]
    assert "2 days of outage" in long_cons_lines["Planned change"]
    assert long_cost not in long_cons_lines["Current values"]
    assert long_cost not in long_cons_lines["Planned change"]

    # (2) Long (~210-char) proposal questions differing only in the last word.
    q_prefix = (
        "Should we migrate the primary checkout and settlement workflow from the legacy single-region "
        "database cluster to the new multi-zone replication topology before the year-end traffic freeze "
        "starts for region "
    )
    assert len(q_prefix) >= 200
    long_q_lines = _run_conflict_card(
        "long_q",
        lambda o: (setattr(o.proposals[0], "question", q_prefix + "north?") or True),
        lambda o: (setattr(o.proposals[0], "question", q_prefix + "south?") or True),
        "proposals:prop_vendor",
    )
    assert long_q_lines["Current values"] != long_q_lines["Planned change"]
    assert "north?" in long_q_lines["Current values"]
    assert "south?" in long_q_lines["Planned change"]

    # (3) Fallback notice if truncated current and planned strings ever still match after cutting.
    same_after_cut_brief = {
        "changes": [{"by": "another request", "at": now.isoformat(), "fields": ["f7"]}],
        "now": {f"f{i}": "same" for i in range(1, 7)} | {"f7": "old"},
        "you_planned": {f"f{i}": "same" for i in range(1, 7)} | {"f7": "new"},
    }
    fallback_case = ChangeCaseRecord(
        team_id="team_1",
        case_id="case_c24_fallback",
        request_id="req_c24_fallback",
        person_id="usr_ana",
        record_kind=ChangeRecordKind.OBJECTIVE,
        record_key="objective_1",
        shown_position=1,
        state=CaseState.ASKED,
        opened_at_utc=now.isoformat(),
        updated_at_utc=now.isoformat(),
        record_label="Old title",
        planned_fields=("f7",),
        brief_json=json.dumps(same_after_cut_brief),
        review_request_id="cr_c24_fallback",
        question="Which change should we keep?",
    )
    fallback_card = inbox.change_review_view(fallback_case, viewer_id="usr_ana")
    assert any("differ beyond the shown excerpt" in line for line in fallback_card["effect"])


def test_colon_sharing_measurement_and_proposal_ids_do_not_falsely_conflict(settings) -> None:
    """C21(2): Series IDs sharing a colon prefix ('lat' and 'lat:p95') and proposal IDs sharing a colon
    prefix ('prop' and 'prop:1') never trigger false parent/child overlap conflicts."""

    from datetime import datetime, timezone

    from custom_messages.records.objectives import (
        ObjectiveMeasurementPoint,
        ObjectiveMeasurementRecord,
        ObjectiveProposalOption,
        ObjectiveProposalRecord,
    )
    from storage.change_ledger import ChangeRequestStore, ChangeWriter, ChangeWriterKind
    from storage.objective_changes import ObjectiveWriter

    repo = _repository(settings)
    requests = ChangeRequestStore(settings)
    now = datetime.now(timezone.utc)
    _stored(repo, owner_canonical_user_id="usr_ana")

    opts = [
        ObjectiveProposalOption(option_id="a", label="A"),
        ObjectiveProposalOption(option_id="b", label="B"),
    ]

    def _seed(obj: ObjectiveRecord) -> bool:
        obj.measurements.extend(
            [
                ObjectiveMeasurementRecord(
                    measurement_id="lat",
                    name="Latency Mean",
                    unit="ms",
                    target=50.0,
                    points=[ObjectiveMeasurementPoint(date="2027-01-01", value=48.0)],
                ),
                ObjectiveMeasurementRecord(
                    measurement_id="lat:p95",
                    name="Latency P95",
                    unit="ms",
                    target=100.0,
                    points=[ObjectiveMeasurementPoint(date="2027-01-01", value=95.0)],
                ),
            ]
        )
        obj.proposals.extend(
            [
                ObjectiveProposalRecord(proposal_id="prop", question="Main question?", options=opts),
                ObjectiveProposalRecord(proposal_id="prop:1", question="Follow-up question?", options=opts),
            ]
        )
        return True

    repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_seed)

    requests.open(team_id="team_1", request_id="req_prefix_a", person_id="usr_ana", now=now)
    requests.open(team_id="team_1", request_id="req_prefix_b", person_id="usr_ana", now=now)
    wa = ObjectiveWriter(
        team_id="team_1", writer=ChangeWriter(ChangeWriterKind.REQUEST, request_id="req_prefix_a", person_id="usr_ana")
    )
    wb = ObjectiveWriter(
        team_id="team_1", writer=ChangeWriter(ChangeWriterKind.REQUEST, request_id="req_prefix_b", person_id="usr_ana")
    )

    # Request A appends a point to 'lat:p95'; Request B updates target on 'lat' -> must succeed!
    def _append_p95(obj: ObjectiveRecord) -> bool:
        for m in obj.measurements:
            if m.measurement_id == "lat:p95":
                m.points.append(ObjectiveMeasurementPoint(date="2027-01-02", value=99.0))
                return True
        return False

    def _change_lat_target(obj: ObjectiveRecord) -> bool:
        for m in obj.measurements:
            if m.measurement_id == "lat":
                m.target = 45.0
                return True
        return False

    repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_append_p95, writer=wa)
    updated_lat = repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_change_lat_target, writer=wb)
    assert updated_lat is not None
    assert next(m for m in updated_lat.measurements if m.measurement_id == "lat").target == 45.0

    # Request A edits 'prop:1'; Request B sees the brief and retries editing 'prop' -> must succeed (disjoint)!
    requests.open(team_id="team_1", request_id="req_prop_a", person_id="usr_ana", now=now)
    requests.open(team_id="team_1", request_id="req_prop_b", person_id="usr_ana", now=now)
    wpa = ObjectiveWriter(
        team_id="team_1", writer=ChangeWriter(ChangeWriterKind.REQUEST, request_id="req_prop_a", person_id="usr_ana")
    )
    wpb = ObjectiveWriter(
        team_id="team_1", writer=ChangeWriter(ChangeWriterKind.REQUEST, request_id="req_prop_b", person_id="usr_ana")
    )

    def _edit_prop_1(obj: ObjectiveRecord) -> bool:
        for p in obj.proposals:
            if p.proposal_id == "prop:1":
                p.question = "Updated follow-up?"
                return True
        return False

    def _edit_prop_base(obj: ObjectiveRecord) -> bool:
        for p in obj.proposals:
            if p.proposal_id == "prop":
                p.question = "Updated main?"
                return True
        return False

    repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_edit_prop_1, writer=wpa)
    with pytest.raises(ChangeRefused) as first_seen:
        repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_edit_prop_base, writer=wpb)
    assert first_seen.value.reason is ChangeRefusal.CHANGE_CONFLICT
    # After seeing the change to 'prop:1', saving 'prop' succeeds because they do not overlap.
    updated_prop = repo.change_objective("objective_1", owner_agent_id=SCOPE, change=_edit_prop_base, writer=wpb)
    assert updated_prop is not None
    assert next(p for p in updated_prop.proposals if p.proposal_id == "prop").question == "Updated main?"


def test_step_date_conflict_decision_card_names_step_and_objective_without_raw_ids(tmp_path) -> None:
    """C49 + lead action: step-date conflict decision card names the step and objective in words, never by id."""

    import threading
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from assistant_gateway.access_inbox import GatewayAccessInbox
    from custom_messages.contracts.task_v1 import ExecutionPlanItem
    from custom_messages.enums import ExecutionPlanItemStatus, PlanStatus
    from custom_messages.records.plans import PlanRecord
    from storage.change_cases import ChangeCaseStore
    from storage.change_ledger import ChangeRequestStore, ChangeWriter, ChangeWriterKind
    from storage.objective_changes import ObjectiveWriter, planned_objective_plan_step_dates_update
    from storage.plan_repository import create_plan_repository

    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "step_card.db")}})
    repo = _repository(settings)
    plans = create_plan_repository(settings, logger=logging.getLogger("test_objective_versions"))
    requests = ChangeRequestStore(settings)
    cases = ChangeCaseStore(settings)
    now = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)

    obj_id = "obj_secret_internal_99"
    plan_id = "plan_id_04538cd25889"
    step_id = "step_0"

    repo.insert_objective(
        ObjectiveRecord(
            objective_id=obj_id,
            title="Launch Q2 Campaign",
            desired_outcome="Ship Q2 launch on schedule",
            why="Requested by leadership.",
            horizon=ObjectiveHorizon.FINITE,
            owner_agent_id=SCOPE,
            owner_canonical_user_id="usr_ana",
            team_id="team_1",
            current_plan_id=plan_id,
            plan_ids=[plan_id],
            success_criteria=[ObjectiveSuccessCriterion(criterion_id="crit_1", description="Launch complete.")],
        )
    )

    plan = PlanRecord(
        plan_id=plan_id,
        objective_id=obj_id,
        objective_title="Launch Q2 Campaign",
        owner_agent_id=SCOPE,
        team_id="team_1",
        status=PlanStatus.ACTIVE,
        plan_items=[
            ExecutionPlanItem(
                step_id=step_id,
                title="Draft rollout",
                rationale="Prepare launch schedule",
                status=ExecutionPlanItemStatus.PLANNED,
                expected_start="2027-02-01",
                expected_end="2027-02-15",
                created_at=now.isoformat(),
                updated_at=now.isoformat(),
            )
        ],
        created_at=now.isoformat(),
        updated_at=now.isoformat(),
    )
    plans.save_plan(plan)

    requests.open(team_id="team_1", request_id="req_step_a", person_id="usr_ana", now=now)
    requests.open(team_id="team_1", request_id="req_step_b", person_id="usr_ana", now=now)
    wa = ObjectiveWriter(
        team_id="team_1",
        writer=ChangeWriter(ChangeWriterKind.REQUEST, request_id="req_step_a", person_id="usr_ana"),
    )
    wb = ObjectiveWriter(
        team_id="team_1",
        writer=ChangeWriter(ChangeWriterKind.REQUEST, request_id="req_step_b", person_id="usr_ana"),
    )

    def _move_step(new_end: str):
        def _apply(stored_obj: ObjectiveRecord, stored_plan: PlanRecord | None):
            assert stored_plan is not None
            updated = stored_plan.model_copy(deep=True)
            old_start = updated.plan_items[0].expected_start
            old_end = updated.plan_items[0].expected_end
            updated.plan_items[0].expected_end = new_end
            planned, after_ver = planned_objective_plan_step_dates_update(
                stored_obj,
                plan_id=plan_id,
                step_id=step_id,
                step_title="Draft rollout",
                old_expected_start=old_start,
                old_expected_end=old_end,
                new_expected_start=old_start,
                new_expected_end=new_end,
            )
            return updated, planned, after_ver

        return _apply

    repo.change_objective_plan(
        obj_id, owner_agent_id=SCOPE, plan_id=plan_id, change=_move_step("2027-03-10"), writer=wa
    )
    with pytest.raises(ChangeRefused) as first_refusal:
        repo.change_objective_plan(
            obj_id, owner_agent_id=SCOPE, plan_id=plan_id, change=_move_step("2027-02-20"), writer=wb
        )
    assert first_refusal.value.reason is ChangeRefusal.CHANGE_CONFLICT

    with pytest.raises(ChangeRefused) as second_refusal:
        repo.change_objective_plan(
            obj_id, owner_agent_id=SCOPE, plan_id=plan_id, change=_move_step("2027-02-20"), writer=wb
        )
    assert second_refusal.value.reason is ChangeRefusal.NEEDS_PERSON_DECISION
    case_id = second_refusal.value.details["case_id"]

    stored_case = cases.get_case("team_1", case_id)
    assert stored_case is not None
    inbox = GatewayAccessInbox.__new__(GatewayAccessInbox)
    inbox._change_resolution_lock = threading.Lock()
    inbox._claimed_change_resolutions = {}
    inbox._queued_change_resolutions = set()
    inbox._memberships = SimpleNamespace(display_name=lambda _pid: "Ana")
    inbox._settings = SimpleNamespace(lead_agent_type="TeamArchitect")

    card = inbox.change_review_view(stored_case, viewer_id="usr_ana")
    effects_by_prefix = {line.split(": ", 1)[0]: line for line in card["effect"] if ": " in line}
    assert card["title"] == "Review change to Launch Q2 Campaign"
    assert card["target_name"] == "Launch Q2 Campaign"
    assert "plan step (Draft rollout)" in effects_by_prefix["What changed"]
    assert (
        effects_by_prefix["Current values"]
        == "Current values: plan step (Draft rollout): expected_start: 2027-02-01, expected_end: 2027-03-10"
    )
    assert (
        effects_by_prefix["Planned change"]
        == "Planned change: plan step (Draft rollout): expected_start: 2027-02-01, expected_end: 2027-02-20"
    )
    assert effects_by_prefix["Fields affected"] == "Fields affected: plan step (Draft rollout)"
    assert effects_by_prefix["Item"] == "Item: Launch Q2 Campaign"

    visible_text = "\n".join(
        [
            card["title"],
            card["summary"],
            card["reason"],
            card["target_name"],
            *card["effect"],
        ]
    )
    assert "plan_steps:" not in visible_text
    assert plan_id not in visible_text
    assert step_id not in visible_text
    assert obj_id not in visible_text

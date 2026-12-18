"""Schedule changes never overwrite newer state, and runs never repeat (2026-10-17).

Real SQLite and PostgreSQL schedule stores. Each race is driven deterministically:
the concurrent change happens between a caller's read and its write. Before this
change, a save replaced the whole row with the copy read earlier, so a run
recording its notes brought back a deleted schedule, undid a pause or a
turn-off and cleared another worker's claim; an edit racing a reminder's last
run recreated the reminder so it could never finish; a pause during a run left
the run's occurrence due; and a daily schedule in the hour that repeats when
clocks go back ran twice.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from custom_agents.schedule_changes import prepare_schedule_change
from storage.schedule_change_types import ScheduleChangeRequestV1, ScheduleUpdateV1
from storage.schedule_permits import SystemScheduleMutationDenied
from custom_agents.schedule_store import SCHEDULE_CHANGED, SCHEDULE_OWNER_CHANGED, AdvanceOutcome, OwnerGuard, ScheduleStore, compute_next_fire_at, schedule_record_digest
from ua_kernel.task_errors import ScheduleWriteConflict
from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage, ScheduleTaskMemory
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ScheduleManagementClass, SystemScheduleKind
from storage.config import resolve_storage_settings

OWNER = "person_a"
TEAM = "team"
WORKER_TYPE = "Researcher"
HOUR = timedelta(hours=1)


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres]),
    ]
)
def store(tmp_path, request):
    if request.param == "sqlite":
        settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "runtime.db")}})
        yield ScheduleStore(storage_settings=settings, default_cron_timezone="UTC")
        return
    from psycopg.conninfo import make_conninfo

    from storage.postgres_connection import connect_postgres

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("Set LIVE_TEST_POSTGRES_DSN to a disposable database to run the PostgreSQL schedule races.")
    schema = "schedule_races_" + uuid4().hex
    with connect_postgres(dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    settings = resolve_storage_settings(
        {"backend": "postgres", "postgres": {"dsn": make_conninfo(dsn, options=f"-csearch_path={schema}")}}
    )
    try:
        yield ScheduleStore(storage_settings=settings, default_cron_timezone="UTC")
    finally:
        with connect_postgres(dsn) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _schedule(**changes) -> ScheduledMessage:
    fields = dict(
        management_class=ScheduleManagementClass.USER,
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Check the feed"),
        payload_meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id=OWNER)),
        interval_ms=3_600_000,
        repeat_count=None,
        next_fire_at=(_now() + HOUR).isoformat(),
        claim_team_id=TEAM,
        claim_named_agent_type=WORKER_TYPE,
    )
    fields.update(changes)
    return ScheduledMessage(**fields)


def _due(store: ScheduleStore, **changes) -> str:
    """Add a schedule that is due now; return its id."""

    schedule = _schedule(next_fire_at=(_now() - timedelta(seconds=5)).isoformat(), **changes)
    store.add(schedule)
    return schedule.schedule_id


def _claim(store: ScheduleStore, agent_id: str = "worker_b", agent_type: str = WORKER_TYPE) -> dict:
    claimed = store.claim_next_due(claimer_agent_id=agent_id, claimer_named_agent_type=agent_type, claimer_team_id=TEAM)
    assert claimed is not None
    return claimed


def _version(store: ScheduleStore, schedule_id: str) -> str:
    """The version of the schedule its caller read (the tools' record_digest)."""

    return schedule_record_digest(store.get_scheduled_message(schedule_id))


def _add_note(memory: ScheduleTaskMemory) -> bool:
    memory.ledger.total_notifications += 1
    memory.state.summary = "run notes"
    return True


# -- finding 1: run notes and edits never overwrite newer state ---------------------------


def test_run_notes_never_recreate_a_schedule_deleted_after_it_was_read(store):
    schedule = _schedule()
    store.add(schedule)
    read = store.get_scheduled_message(schedule.schedule_id)  # the tool's ownership read
    assert store.remove(schedule.schedule_id)

    result = store.edit_schedule_memory(
        schedule.schedule_id, _add_note, owner_guard=OwnerGuard(read.payload_meta.gateway_context.canonical_user_id)
    )

    assert result is None
    assert store.get_row(schedule.schedule_id) is None


def test_run_notes_are_refused_when_the_schedule_changed_hands(store):
    schedule = _schedule()
    store.add(schedule)

    with pytest.raises(ScheduleWriteConflict) as refused:
        store.edit_schedule_memory(schedule.schedule_id, _add_note, owner_guard=OwnerGuard("someone_else"))

    assert refused.value.reason_code == SCHEDULE_OWNER_CHANGED
    assert store.get_scheduled_message(schedule.schedule_id).schedule_memory is None


def test_an_edit_keeps_the_run_time_count_and_notes_a_run_wrote_after_the_read(store):
    schedule_id = _due(store, repeat_count=5)
    request = ScheduleChangeRequestV1(
        schedule_id=schedule_id,
        expected_record_digest=_version(store, schedule_id),
        action="update",
        update=ScheduleUpdateV1(instruction="New wording"),
    )
    prepared = prepare_schedule_change(store, request, person_id=OWNER)
    claimed = _claim(store)
    store.edit_schedule_memory(schedule_id, _add_note)
    store.update_after_fire(
        schedule_id, claim_token=claimed["claim_token"], claimer_agent_id="worker_b", due_at=claimed["next_fire_at"]
    )
    advanced = store.get_row(schedule_id)

    prepared.commit(None)

    saved = store.get_scheduled_message(schedule_id)
    row = store.get_row(schedule_id)
    assert saved.payload.problem_statement == "New wording"
    assert row["next_fire_at"] == advanced["next_fire_at"] != claimed["next_fire_at"]
    assert row["remaining_count"] == 4
    assert saved.schedule_memory.state.summary == "run notes"


@pytest.mark.parametrize("action", ["disable", "pause", "resume", "remove"])
def test_a_person_acts_only_on_the_schedule_they_saw_listed(store, action):
    schedule = _schedule()
    store.add(schedule)
    listed = schedule_record_digest(store.get_scheduled_message(schedule.schedule_id))
    base = store.get_scheduled_message(schedule.schedule_id)
    edited = base.model_copy(deep=True)
    edited.payload.problem_statement = "Check another feed"
    store.update(edited, base=base)  # someone changed what the person saw
    calls = {
        "disable": lambda digest: store.set_enabled(schedule.schedule_id, False, expected_record_digest=digest),
        "pause": lambda digest: store.set_paused_until(
            schedule.schedule_id, (_now() + HOUR).isoformat(), expected_record_digest=digest
        ),
        "resume": lambda digest: store.resume(schedule.schedule_id, expected_record_digest=digest),
        "remove": lambda digest: store.remove(schedule.schedule_id, expected_record_digest=digest),
    }

    with pytest.raises(ScheduleWriteConflict) as refused:
        calls[action](listed)
    assert refused.value.reason_code == SCHEDULE_CHANGED
    assert store.get_row(schedule.schedule_id)["enabled"]

    current = schedule_record_digest(store.get_scheduled_message(schedule.schedule_id))
    assert calls[action](current) is True


# -- finding 3: control changes keep the claim; the advance writes only its own fields ----


def test_a_pause_during_a_run_stays_and_the_run_is_not_repeated_on_resume(store):
    schedule_id = _due(store)
    claimed = _claim(store, "lead")
    until = (_now() + timedelta(minutes=10)).isoformat()
    assert store.set_paused_until(schedule_id, until)  # after admission, before the advance

    outcome = store.update_after_fire(
        schedule_id, claim_token=claimed["claim_token"], claimer_agent_id="lead", due_at=claimed["next_fire_at"]
    )

    row = store.get_row(schedule_id)
    assert outcome is AdvanceOutcome.ADVANCED
    assert row["paused_until"] == until
    assert row["next_fire_at"] > claimed["next_fire_at"]
    assert store.resume(schedule_id)
    assert store.claim_next_due(claimer_agent_id="lead", claimer_named_agent_type=WORKER_TYPE, claimer_team_id=TEAM) is None


def _retime_during_run(store: ScheduleStore, schedule_id: str) -> tuple[dict, str]:
    """Claim the due run, then let the person move the next run time while it runs; (claim, new time)."""

    claimed = _claim(store)
    base = store.get_scheduled_message(schedule_id)
    candidate = base.model_copy(deep=True)
    candidate.next_fire_at = (_now() + timedelta(days=1)).isoformat()
    store.update(candidate, base=base)
    return claimed, candidate.next_fire_at


def test_an_advance_by_an_agent_that_lost_its_claim_is_refused(store):
    schedule_id = _due(store)
    claimed = _claim(store)

    outcome = store.update_after_fire(
        schedule_id, claim_token="someone_elses_token", claimer_agent_id="worker_x", due_at=claimed["next_fire_at"]
    )

    assert outcome is AdvanceOutcome.CLAIM_LOST
    assert store.get_row(schedule_id)["next_fire_at"] == claimed["next_fire_at"]


def test_every_deletion_by_the_store_ends_the_schedules_access(store, monkeypatch):
    """Removing a finished schedule after its run, and pruning an ended one, end its access like remove does."""
    ended = []
    monkeypatch.setattr(store, "_end_schedule_access", ended.append)
    finished_id = _due(store, interval_ms=None, repeat_count=1)
    claimed = _claim(store)
    store.update_after_fire(
        finished_id, claim_token=claimed["claim_token"], claimer_agent_id="worker_b", due_at=claimed["next_fire_at"]
    )
    ended_schedule = _schedule(expires_at_utc=(_now() + timedelta(seconds=1)).isoformat())
    store.add(ended_schedule)
    removed = _schedule()
    store.add(removed)

    assert store.prune_expired(now=_now() + timedelta(minutes=1)) == 1
    assert store.remove(removed.schedule_id)

    assert ended == [finished_id, ended_schedule.schedule_id, removed.schedule_id]


# -- finding 4: a missed one-time run is turned off only while it still waits -------------


def test_a_system_schedule_is_never_turned_off_as_missed(store):
    schedule = _schedule(
        management_class=ScheduleManagementClass.SYSTEM,
        system_schedule_kind=SystemScheduleKind.OBJECTIVE_WORK_SESSION,
        schedule_name="objective_work_session:o1",
        interval_ms=None,
        repeat_count=1,
        next_fire_at=(_now() - HOUR).isoformat(),
    )
    store.add(schedule)

    with pytest.raises(SystemScheduleMutationDenied):
        store.turn_off_missed_run(schedule.schedule_id, due_at=schedule.next_fire_at, now=_now())
    assert store.get_row(schedule.schedule_id)["enabled"]


# -- finding 2: daylight saving changes ------------------------------------------------------


@pytest.mark.parametrize(
    ("zone", "cron", "first_run", "next_run"),
    [
        # New York goes back from 02:00 EDT to 01:00 EST on 2026-11-01.
        ("America/New_York", "30 1 * * *", "2026-11-01T05:30:00+00:00", "2026-11-02T06:30:00+00:00"),
        # Berlin goes back from 03:00 CEST to 02:00 CET on 2026-10-25.
        ("Europe/Berlin", "30 2 * * *", "2026-10-25T00:30:00+00:00", "2026-10-26T01:30:00+00:00"),
    ],
)
def test_a_daily_run_in_the_repeated_hour_runs_once_when_clocks_go_back(zone, cron, first_run, next_run):
    previous = datetime.fromisoformat(first_run)

    computed = compute_next_fire_at(
        cron_expression=cron, cron_timezone=zone, from_time=previous + timedelta(seconds=5), previous_fire_at=previous
    )

    assert computed == next_run


def _runs_from(cron: str, start: str, count: int, zone: str = "America/New_York") -> list[str]:
    """The next ``count`` run times as the scheduler chains them, each computed after the previous run."""

    previous = datetime.fromisoformat(start)
    found = []
    for _ in range(count):
        run = compute_next_fire_at(
            cron_expression=cron,
            cron_timezone=zone,
            from_time=previous + timedelta(seconds=5),
            previous_fire_at=previous,
        )
        found.append(run)
        previous = datetime.fromisoformat(run)
    return found


# -- related: repeat_count=0 on a one-time schedule -----------------------------------------

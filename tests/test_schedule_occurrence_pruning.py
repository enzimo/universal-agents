"""Indexed schedule_occurrences schema, legacy backfill, query plans, and pruning."""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timedelta, timezone

from custom_messages.contracts.schedule_worker_v1 import (
    ScheduleOccurrenceV1,
    occurrence_identity,
)
from storage.config import resolve_storage_settings
from storage.schedule_occurrences import (
    canonical_utc_iso,
    ensure_occurrence_schema,
    has_unfinished_runs,
    occurrence_index_columns,
)
from storage.schedule_worker_repository import ScheduleWorkerRepository
from storage.sql_dialect import SQLITE

TEAM = "team_alpha"
OWNER = "alice"
BASE_NOW = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)


def _settings(tmp_path, name: str = "occurrences.db"):
    return resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / name)}}
    )


def _occurrence(
    *,
    schedule_id: str = "sched_live",
    due: datetime,
    due_raw: str | None = None,
    agent_id: str = "worker_1",
    state: str = "admitted",
    admitted_at: datetime | None = None,
    finished_at: datetime | None = None,
    outcome: str | None = None,
    coalesced_into_task_id: str | None = None,
    occurrence_id: str | None = None,
) -> ScheduleOccurrenceV1:
    due_text = due_raw if due_raw is not None else due.isoformat()
    occ_id = occurrence_id or occurrence_identity(schedule_id, due_text)
    return ScheduleOccurrenceV1(
        occurrence_id=occ_id,
        schedule_id=schedule_id,
        due_at=due_text,
        task_id=f"task_{occ_id}",
        team_id=TEAM,
        owner_canonical_user_id=OWNER,
        named_agent_type="WebResearchAgent",
        execution_digest="a" * 64,
        agent_id=agent_id,
        claim_token="claim_1",
        state=state,
        created_at_utc=admitted_at or due,
        admitted_at_utc=admitted_at or due,
        finished_at_utc=finished_at,
        outcome=outcome,
        coalesced_into_task_id=coalesced_into_task_id,
    )


def _insert_indexed(conn: sqlite3.Connection, record: ScheduleOccurrenceV1) -> None:
    state, due_at, admitted_at, finished_at = occurrence_index_columns(record)
    conn.execute(
        "INSERT INTO schedule_occurrences("
        "occurrence_id,schedule_id,task_id,team_id,owner_id,agent_id,"
        "state,due_at,admitted_at,finished_at,payload_json"
        ") VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (
            record.occurrence_id,
            record.schedule_id,
            record.task_id,
            record.team_id,
            record.owner_canonical_user_id,
            record.agent_id,
            state,
            due_at,
            admitted_at,
            finished_at,
            record.model_dump_json(),
        ),
    )


def _create_legacy_db(db_path) -> None:
    """Create a 0.9/0.10 schedule_occurrences table without the indexed columns."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """CREATE TABLE schedule_occurrences (
                occurrence_id TEXT PRIMARY KEY,
                schedule_id TEXT NOT NULL,
                task_id TEXT NOT NULL UNIQUE,
                team_id TEXT NOT NULL,
                owner_id TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )"""
        )
        conn.execute(
            "CREATE INDEX schedule_occurrence_schedule ON schedule_occurrences(schedule_id)"
        )
        conn.commit()


def _insert_legacy(conn: sqlite3.Connection, record: ScheduleOccurrenceV1) -> None:
    conn.execute(
        "INSERT INTO schedule_occurrences("
        "occurrence_id,schedule_id,task_id,team_id,owner_id,agent_id,payload_json"
        ") VALUES (?,?,?,?,?,?,?)",
        (
            record.occurrence_id,
            record.schedule_id,
            record.task_id,
            record.team_id,
            record.owner_canonical_user_id,
            record.agent_id,
            record.model_dump_json(),
        ),
    )


def _explain(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> list[str]:
    return [str(row[3]) for row in conn.execute("EXPLAIN QUERY PLAN " + sql, params).fetchall()]


def test_legacy_pre_upgrade_rows_are_readable_before_backfill_and_backfilled_in_batches(
    tmp_path, caplog
) -> None:
    """R2: pre-upgrade rows with NULL indexed columns work across every reader and backfill cleanly."""
    db_path = tmp_path / "legacy.db"
    _create_legacy_db(db_path)

    tz_plus_two = timezone(timedelta(hours=2))
    old_finished = _occurrence(
        schedule_id="sched_1",
        due=BASE_NOW - timedelta(days=20),
        due_raw=(BASE_NOW - timedelta(days=20)).astimezone(tz_plus_two).replace(microsecond=0).isoformat(),
        agent_id="worker_old",
        state="finished",
        admitted_at=BASE_NOW - timedelta(days=20),
        finished_at=BASE_NOW - timedelta(days=20) + timedelta(minutes=2),
        outcome="completed",
    )
    active_run = _occurrence(
        schedule_id="sched_1",
        due=BASE_NOW - timedelta(hours=2),
        agent_id="worker_live",
        state="admitted",
        admitted_at=BASE_NOW - timedelta(hours=2),
    )
    coalesced_run = _occurrence(
        schedule_id="sched_1",
        due=BASE_NOW - timedelta(hours=1),
        agent_id="worker_live",
        state="coalesced",
        admitted_at=BASE_NOW - timedelta(hours=1),
        coalesced_into_task_id=active_run.task_id,
    )
    other_active = _occurrence(
        schedule_id="sched_2",
        due=BASE_NOW - timedelta(minutes=30),
        agent_id="worker_takeover",
        state="admitted",
        admitted_at=BASE_NOW - timedelta(minutes=30),
    )

    with sqlite3.connect(db_path) as conn:
        for record in (old_finished, active_run, coalesced_run, other_active):
            _insert_legacy(conn, record)
        conn.execute(
            "INSERT INTO schedule_occurrences("
            "occurrence_id,schedule_id,task_id,team_id,owner_id,agent_id,payload_json"
            ") VALUES (?,?,?,?,?,?,?)",
            ("occ_corrupt", "sched_corrupt", "task_corrupt", TEAM, OWNER, "worker_bad", '{"broken": true}'),
        )
        conn.commit()

    # Opening the repository adds state/due_at/admitted_at/finished_at in place without losing rows.
    repo = ScheduleWorkerRepository(_settings(tmp_path, "legacy.db"))

    # Before backfill, every reader still finds legacy rows accurately.
    assert repo.latest_occurrence("sched_1", TEAM).occurrence_id == coalesced_run.occurrence_id
    assert repo.ran_again_since("sched_1", TEAM, (BASE_NOW - timedelta(days=25)).isoformat()) is True
    assert repo.ran_again_since("sched_1", TEAM, (BASE_NOW - timedelta(hours=1, minutes=30)).isoformat()) is False
    assert [r.occurrence_id for r in repo.unfinished_occurrences("sched_1", TEAM)] == [active_run.occurrence_id]
    with repo._connect() as conn:
        assert has_unfinished_runs(
            conn, SQLITE, "sched_1", now=BASE_NOW, logger=logging.getLogger("test")
        ) is True

    # Reassign and custody transfer work on legacy rows before backfill and populate their indexed columns.
    assert repo.reassign_run(
        active_run.task_id,
        TEAM,
        from_agent_id="worker_live",
        to_agent_id="worker_reassigned",
        launch_id="launch_2",
    ) == 2
    with repo._connect() as conn:
        conn.begin_write()
        ScheduleWorkerRepository.transfer_custody(
            conn,
            SQLITE,
            sources=("worker_takeover",),
            replacement_agent_id="worker_replacement",
            team_id=TEAM,
            task_ids=(other_active.task_id,),
        )
        conn.commit()
    assert repo.for_task(other_active.task_id, TEAM).agent_id == "worker_replacement"

    # record_terminal_task finds legacy/unfinished rows and closes both primary and coalesced receipts.
    with repo._connect() as conn:
        conn.begin_write()
        ScheduleWorkerRepository.record_terminal_task(
            conn,
            SQLITE,
            agent_id="worker_reassigned",
            task_id=active_run.task_id,
            outcome="completed",
        )
        conn.commit()
    closed_primary = repo.get_occurrence(active_run.occurrence_id, TEAM)
    closed_coalesced = repo.get_occurrence(coalesced_run.occurrence_id, TEAM)
    assert closed_primary.state == "finished" and closed_primary.finished_at_utc is not None
    assert closed_coalesced.state == "coalesced" and closed_coalesced.finished_at_utc is not None

    # Reassigning an already-finished run moves 0 rows (guarded by finished_at IS NULL).
    assert repo.reassign_run(
        active_run.task_id,
        TEAM,
        from_agent_id="worker_reassigned",
        to_agent_id="worker_late",
        launch_id="launch_3",
    ) == 0

    # Remaining unbackfilled legacy rows (old_finished + occ_corrupt) backfill cleanly in batches.
    caplog.set_level(logging.WARNING)
    updated_1, has_more_1 = repo.backfill_occurrences(batch_size=1, max_batches=1)
    assert (updated_1, has_more_1) == (1, True)
    updated_2, has_more_2 = repo.backfill_occurrences(batch_size=10, max_batches=5)
    assert (updated_2, has_more_2) == (1, False)
    assert "event=schedule_occurrence_backfill_unreadable occurrence_id=occ_corrupt" in caplog.text

    # Verify canonical UTC indexed columns on backfilled row, and corrupt row still warns in has_unfinished_runs.
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT state, due_at, admitted_at, finished_at FROM schedule_occurrences WHERE occurrence_id=?",
            (old_finished.occurrence_id,),
        ).fetchone()
        assert row == (
            "finished",
            canonical_utc_iso(BASE_NOW - timedelta(days=20)),
            canonical_utc_iso(BASE_NOW - timedelta(days=20)),
            canonical_utc_iso(BASE_NOW - timedelta(days=20) + timedelta(minutes=2)),
        )
        corrupt_row = conn.execute(
            "SELECT state, finished_at FROM schedule_occurrences WHERE occurrence_id='occ_corrupt'"
        ).fetchone()
        assert corrupt_row == ("unreadable", None)

    caplog.clear()
    with repo._connect() as conn:
        assert has_unfinished_runs(
            conn, SQLITE, "sched_corrupt", now=BASE_NOW, logger=logging.getLogger("test")
        ) is False
    assert "event=schedule_receipt_unreadable schedule_id=sched_corrupt occurrence_id=occ_corrupt" in caplog.text


def test_reader_queries_use_indexes_on_filled_store(tmp_path) -> None:
    """R3 (readers): SQLite EXPLAIN QUERY PLAN uses targeted indexes with ANALYZE on 5,000 rows."""
    db_path = tmp_path / "filled.db"
    repo = ScheduleWorkerRepository(_settings(tmp_path, "filled.db"))
    start = BASE_NOW - timedelta(days=20)

    with sqlite3.connect(db_path) as conn:
        ensure_occurrence_schema(conn)
        for index in range(5_000):
            due = start + timedelta(minutes=index * 5)
            record = _occurrence(
                schedule_id="sched_hot" if index % 2 == 0 else "sched_other",
                due=due,
                agent_id=f"worker_{index % 5}",
                state="finished",
                admitted_at=due,
                finished_at=due + timedelta(seconds=30),
                outcome="completed",
            )
            _insert_indexed(conn, record)
        # Add one active unfinished row so ANALYZE sees realistic partial-index selectivity.
        _insert_indexed(
            conn,
            _occurrence(
                schedule_id="sched_hot",
                due=BASE_NOW,
                agent_id="worker_0",
                state="admitted",
                admitted_at=BASE_NOW,
            ),
        )
        conn.execute("ANALYZE")
        conn.commit()

        checks = {
            "record_terminal_task": (
                "SELECT payload_json FROM schedule_occurrences WHERE agent_id=? AND finished_at IS NULL",
                ("worker_0",),
                "idx_schedule_occurrences_agent_unfinished",
            ),
            "reassign_run": (
                "SELECT payload_json FROM schedule_occurrences WHERE agent_id=? AND team_id=? AND finished_at IS NULL",
                ("worker_0", TEAM),
                "idx_schedule_occurrences_agent_unfinished",
            ),
            "transfer_custody": (
                "SELECT payload_json FROM schedule_occurrences WHERE agent_id IN (?,?) AND team_id=? AND finished_at IS NULL",
                ("worker_0", "worker_1", TEAM),
                "idx_schedule_occurrences_agent_unfinished",
            ),
            "has_unfinished_runs": (
                "SELECT occurrence_id, payload_json FROM schedule_occurrences WHERE schedule_id=? AND finished_at IS NULL",
                ("sched_hot",),
                "idx_schedule_occurrences_schedule_unfinished",
            ),
            "unfinished_occurrences": (
                "SELECT payload_json FROM schedule_occurrences WHERE schedule_id=? AND finished_at IS NULL AND team_id=?",
                ("sched_hot", TEAM),
                "idx_schedule_occurrences_schedule_unfinished",
            ),
            "latest_occurrence": (
                "SELECT payload_json FROM schedule_occurrences WHERE team_id=? AND schedule_id=? AND admitted_at IS NOT NULL ORDER BY admitted_at DESC LIMIT 1",
                (TEAM, "sched_hot"),
                "idx_schedule_occurrences_team_schedule_admitted",
            ),
            "ran_again_since": (
                "SELECT payload_json FROM schedule_occurrences WHERE team_id=? AND schedule_id=? AND due_at > ? AND state IN ('admitted', 'finished') ORDER BY due_at DESC",
                (TEAM, "sched_hot", canonical_utc_iso(BASE_NOW - timedelta(days=1))),
                "idx_schedule_occurrences_team_schedule_due",
            ),
            "backfill_occurrences": (
                "SELECT occurrence_id, payload_json FROM schedule_occurrences WHERE state IS NULL ORDER BY occurrence_id LIMIT ?",
                (500,),
                "idx_schedule_occurrences_unbackfilled",
            ),
        }

        for label, (sql, params, expected_index) in checks.items():
            plan = _explain(conn, sql, params)
            joined = " | ".join(plan)
            assert expected_index in joined, f"{label} expected {expected_index}, got: {joined}"
            assert "USE TEMP B-TREE" not in joined, f"{label} unexpectedly sorted with temp B-tree: {joined}"
            if label != "backfill_occurrences":
                assert "SCAN schedule_occurrences" not in joined, f"{label} scanned full table: {joined}"

    # Verify functional results on the 5,001-row store too.
    assert repo.latest_occurrence("sched_hot", TEAM).state == "admitted"
    assert repo.ran_again_since("sched_hot", TEAM, (BASE_NOW - timedelta(days=1)).isoformat()) is True
    assert repo.ran_again_since("sched_hot", TEAM, (BASE_NOW + timedelta(minutes=1)).isoformat()) is False
    assert len(repo.unfinished_occurrences("sched_hot", TEAM)) == 1

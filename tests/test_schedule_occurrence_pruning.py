"""Indexed schedule_occurrences schema, legacy backfill, query plans, and pruning."""

from __future__ import annotations

import logging
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest

from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentStoreRegistry,
)
from custom_agents.schedule_store import ScheduleStore
from custom_agents.worker_interruption_escalation import interruption_streak
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.schedule_worker_v1 import (
    ScheduleOccurrenceV1,
    ScheduleWorkerBindingV1,
    ScheduleWorkerPolicySpecV1,
    WorkerDefinitionRecordV1,
    occurrence_identity,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.contracts.worker_handback_v1 import (
    HANDBACK_INTERRUPTED,
    WIND_DOWN_LEASE_LOST,
    HandedBackTaskV1,
    WorkerHandbackRecord,
    WorkerLeaseLossEvidenceV1,
)
from custom_messages.enums import MessageMetaType, ScheduleManagementClass
from default_values import AGENT_DEFAULTS
from runtime_settings.schedule_workers import ScheduleWorkersConfig
from storage.config import resolve_storage_settings
from storage.schedule_occurrences import (
    canonical_utc_iso,
    ensure_occurrence_schema,
    has_unfinished_runs,
    occurrence_index_columns,
)
from storage.schedule_worker_repository import (
    EXPIRED_OCCURRENCE_REASON,
    EXPIRED_OCCURRENCE_STATE,
    ScheduleOccurrencePruneResult,
    ScheduleWorkerConflict,
    ScheduleWorkerRepository,
)
from storage.sql_dialect import SQLITE
from storage.worker_handback_repository import WorkerHandbackRepository

TEAM = "team_alpha"
OWNER = "alice"
BASE_NOW = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)


def _settings(tmp_path, name: str = "occurrences.db"):
    return resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / name)}}
    )


def _schedule(
    schedule_id: str,
    *,
    next_fire_at: str,
    claim_team_id: str | None = TEAM,
) -> ScheduledMessage:
    return ScheduledMessage(
        schedule_id=schedule_id,
        management_class=ScheduleManagementClass.USER,
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Run check"),
        payload_meta=MessageMeta(
            gateway_context=GatewayContext(canonical_user_id=OWNER)
        ),
        claim_team_id=claim_team_id,
        claim_named_agent_type="WebResearchAgent",
        interval_ms=300_000,
        repeat_count=None,
        next_fire_at=next_fire_at,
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


def _insert_indexed(conn, record: ScheduleOccurrenceV1, bind: str = "?") -> None:
    state, due_at, admitted_at, finished_at = occurrence_index_columns(record)
    conn.execute(
        f"INSERT INTO schedule_occurrences("
        f"occurrence_id,schedule_id,task_id,team_id,owner_id,agent_id,"
        f"state,due_at,admitted_at,finished_at,payload_json"
        f") VALUES ({','.join([bind] * 11)})",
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


def _insert_legacy(conn, record: ScheduleOccurrenceV1, bind: str = "?") -> None:
    conn.execute(
        f"INSERT INTO schedule_occurrences("
        f"occurrence_id,schedule_id,task_id,team_id,owner_id,agent_id,payload_json"
        f") VALUES ({','.join([bind] * 7)})",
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


class _RecordingConnection:
    """Thin wrapper that records executed SQL + params on a real SQLite connection."""

    def __init__(self, inner, recorded: list[tuple[str, tuple]]) -> None:
        self._inner = inner
        self._recorded = recorded

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    def __enter__(self):
        self._inner.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        return self._inner.__exit__(exc_type, exc, tb)

    def execute(self, sql: str, params=()):
        if isinstance(params, (list, tuple)):
            bound = tuple(params)
        else:
            bound = (params,)
        self._recorded.append((sql, bound))
        return self._inner.execute(sql, params)


def test_retention_days_default_is_14() -> None:
    assert AGENT_DEFAULTS.schedule_workers.value["retention_days"] == 14
    assert ScheduleWorkersConfig().retention_days == 14
    assert ScheduleWorkersConfig(retention_days=0).retention_days == 0


@pytest.mark.asyncio
async def test_schedule_worker_controller_skips_pruning_when_retention_days_is_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C12: setting schedule_receipts_days / retention_days=0 keeps receipts and launches forever."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import custom_agents.schedule_worker_controller as schedule_worker_controller

    launch_prune = MagicMock()
    occurrence_prune = MagicMock()
    orphan_prune = MagicMock()

    class _FakeLauncher:
        def __init__(self, _agent) -> None:
            self.repository = SimpleNamespace(prune=launch_prune)

    monkeypatch.setattr(schedule_worker_controller, "AgentInstantiationService", _FakeLauncher)

    async def _run_sync(fn):
        return fn()

    lead = SimpleNamespace(
        team_id=TEAM,
        task_manager=SimpleNamespace(operations_runtime=SimpleNamespace(run=_run_sync)),
        stores=AgentStoreRegistry(
            schedule_store=SimpleNamespace(
                worker_records=SimpleNamespace(
                    prune=occurrence_prune,
                    prune_orphaned_execution_records=orphan_prune,
                )
            )
        ),
    )
    controller = schedule_worker_controller.ScheduleWorkerController(lead)
    result = await controller.prune_records(limits=ScheduleWorkersConfig(retention_days=0))
    assert result.has_more is False
    launch_prune.assert_not_called()
    occurrence_prune.assert_not_called()
    orphan_prune.assert_called_once_with(TEAM)


def test_legacy_pre_upgrade_rows_are_readable_backfilled_and_pruned(
    tmp_path, caplog
) -> None:
    """R2: pre-upgrade rows with NULL indexed columns work across every reader, backfill, and prune."""
    db_path = tmp_path / "legacy.db"
    _create_legacy_db(db_path)

    tz_plus_two = timezone(timedelta(hours=2))
    old_finished_1 = _occurrence(
        schedule_id="sched_1",
        due=BASE_NOW - timedelta(days=25),
        due_raw=(BASE_NOW - timedelta(days=25)).astimezone(tz_plus_two).replace(microsecond=0).isoformat(),
        agent_id="worker_old",
        state="finished",
        admitted_at=BASE_NOW - timedelta(days=25),
        finished_at=BASE_NOW - timedelta(days=25) + timedelta(minutes=2),
        outcome="completed",
    )
    old_finished_2 = _occurrence(
        schedule_id="sched_1",
        due=BASE_NOW - timedelta(days=20),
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
    malformed_due = _occurrence(
        schedule_id="sched_bad_due",
        due=BASE_NOW - timedelta(days=3),
        due_raw="not-a-timestamp",
        occurrence_id="occ_bad_due",
        agent_id="worker_bad",
        state="finished",
        admitted_at=BASE_NOW - timedelta(days=3),
        finished_at=BASE_NOW - timedelta(days=3),
        outcome="completed",
    )

    with sqlite3.connect(db_path) as conn:
        for record in (
            old_finished_1,
            old_finished_2,
            active_run,
            coalesced_run,
            other_active,
            malformed_due,
        ):
            _insert_legacy(conn, record)
        conn.execute(
            "INSERT INTO schedule_occurrences("
            "occurrence_id,schedule_id,task_id,team_id,owner_id,agent_id,payload_json"
            ") VALUES (?,?,?,?,?,?,?)",
            ("occ_corrupt", "sched_corrupt", "task_corrupt", TEAM, OWNER, "worker_bad", '{"broken": true}'),
        )
        conn.commit()

    # Opening the store upgrades schedule_occurrences in place without losing legacy rows.
    store = ScheduleStore(storage_settings=_settings(tmp_path, "legacy.db"))
    store.add(_schedule("sched_1", next_fire_at=(BASE_NOW + timedelta(hours=1)).isoformat()))
    repo = store.worker_records

    # Before backfill, every reader still finds legacy rows accurately.
    assert repo.latest_occurrence("sched_1", TEAM).occurrence_id == coalesced_run.occurrence_id
    assert repo.ran_again_since("sched_1", TEAM, (BASE_NOW - timedelta(days=30)).isoformat()) is True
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

    # Before backfill, corrupt legacy rows still warn cleanly in has_unfinished_runs.
    caplog.set_level(logging.WARNING)
    with repo._connect() as conn:
        assert has_unfinished_runs(
            conn, SQLITE, "sched_corrupt", now=BASE_NOW, logger=logging.getLogger("test")
        ) is False
    assert "event=schedule_receipt_unreadable schedule_id=sched_corrupt occurrence_id=occ_corrupt" in caplog.text

    # Remaining legacy rows (including malformed due_at + corrupt JSON) backfill in bounded batches.
    caplog.clear()
    updated_1, has_more_1 = repo.backfill_occurrences(batch_size=2, max_batches=1)
    assert (updated_1, has_more_1) == (2, True)
    updated_2, has_more_2 = repo.backfill_occurrences(batch_size=10, max_batches=5)
    assert (updated_2, has_more_2) == (2, False)
    assert "event=schedule_occurrence_backfill_unreadable occurrence_id=occ_corrupt" in caplog.text
    assert "event=schedule_occurrence_backfill_unreadable occurrence_id=occ_bad_due" in caplog.text

    # Verify canonical UTC indexed columns on backfilled row, and unreadable rows get finished_at set (F2).
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT state, due_at, admitted_at, finished_at FROM schedule_occurrences WHERE occurrence_id=?",
            (old_finished_1.occurrence_id,),
        ).fetchone()
        assert row == (
            "finished",
            canonical_utc_iso(BASE_NOW - timedelta(days=25)),
            canonical_utc_iso(BASE_NOW - timedelta(days=25)),
            canonical_utc_iso(BASE_NOW - timedelta(days=25) + timedelta(minutes=2)),
        )
        for bad_id in ("occ_corrupt", "occ_bad_due"):
            bad_state, bad_finished_at = conn.execute(
                "SELECT state, finished_at FROM schedule_occurrences WHERE occurrence_id=?",
                (bad_id,),
            ).fetchone()
            assert bad_state == "unreadable"
            assert bad_finished_at is not None

    # After backfill, unreadable rows exit unfinished partial indexes and do not break any reader (F2).
    for bad_sched in ("sched_corrupt", "sched_bad_due"):
        assert repo.latest_occurrence(bad_sched, TEAM) is None
        assert repo.ran_again_since(bad_sched, TEAM, (BASE_NOW - timedelta(days=30)).isoformat()) is False
        assert repo.occurrences_for_schedule(bad_sched, TEAM) == ()
        assert repo.unfinished_occurrences(bad_sched, TEAM) == ()
        with repo._connect() as conn:
            assert has_unfinished_runs(
                conn, SQLITE, bad_sched, now=BASE_NOW, logger=logging.getLogger("test")
            ) is False

    # Once backfilled, old finished legacy rows are pruned cleanly by prune().
    result = repo.prune(TEAM, before=BASE_NOW - timedelta(days=14), now=BASE_NOW)
    assert result.deleted == 2
    assert repo.get_occurrence(old_finished_1.occurrence_id, TEAM) is None
    assert repo.get_occurrence(old_finished_2.occurrence_id, TEAM) is None
    assert repo.get_occurrence(active_run.occurrence_id, TEAM) is not None

    # Unreadable rows also age out cleanly once retention_days passes after they were closed (F2).
    future_now = datetime.now(timezone.utc) + timedelta(days=30)
    future_before = datetime.now(timezone.utc) + timedelta(days=15)
    aged_result = repo.prune(TEAM, before=future_before, now=future_now)
    assert aged_result.deleted >= 2
    with sqlite3.connect(db_path) as conn:
        for bad_id in ("occ_corrupt", "occ_bad_due"):
            assert conn.execute(
                "SELECT 1 FROM schedule_occurrences WHERE occurrence_id=?",
                (bad_id,),
            ).fetchone() is None


def test_live_schedule_prune_enforces_keep_rules_and_7_day_expiry(
    tmp_path, caplog
) -> None:
    """R1: verify replay keep-rule, newest finished keep-rule, <7d survival, >7d expiry, and batch deletion."""
    store = ScheduleStore(storage_settings=_settings(tmp_path, "keep_rules.db"))
    repo = store.worker_records
    tz_plus_two = timezone(timedelta(hours=2))

    # Schedule A: paused at a 20-day-old next_fire_at with non-UTC offset and no microseconds.
    replay_due = (BASE_NOW - timedelta(days=20)).replace(microsecond=0)
    replay_raw = replay_due.astimezone(tz_plus_two).isoformat()
    store.add(_schedule("sched_replay", next_fire_at=replay_raw))

    # Schedule B: quiet schedule whose newest finished receipt is >14d old, followed by a newer superseded receipt >14d old.
    store.add(_schedule("sched_quiet", next_fire_at=(BASE_NOW + timedelta(days=1)).isoformat()))

    # Schedule C: active schedule with unfinished runs (<7d, >7d overdue-but-freshly-admitted, >7d stuck admitted & coalesced).
    store.add(_schedule("sched_active", next_fire_at=(BASE_NOW + timedelta(hours=1)).isoformat()))

    # Schedule D: live schedule with NULL claim_team_id (permitted by ScheduleRepository).
    store.add(
        _schedule(
            "sched_null_team",
            next_fire_at=(BASE_NOW + timedelta(hours=2)).isoformat(),
            claim_team_id=None,
        )
    )

    # Schedule E: live schedule with an invalid naive next_fire_at (must warn & keep batch candidates, not abort).
    store.add(_schedule("sched_naive", next_fire_at=(BASE_NOW + timedelta(hours=3)).isoformat()))
    with repo._connect() as conn:
        conn.execute(
            "UPDATE scheduled_messages SET next_fire_at=? WHERE schedule_id=?",
            ("2026-11-01T10:00:00", "sched_naive"),
        )
        conn.commit()

    # Schedule A receipts: older deleted, replay receipt (>14d) MUST survive, newest finished (>14d) MUST survive.
    a_old = _occurrence(
        schedule_id="sched_replay",
        due=BASE_NOW - timedelta(days=30),
        state="finished",
        admitted_at=BASE_NOW - timedelta(days=30),
        finished_at=BASE_NOW - timedelta(days=30) + timedelta(minutes=1),
        outcome="completed",
    )
    a_replay = _occurrence(
        schedule_id="sched_replay",
        due=replay_due,
        due_raw=replay_raw,
        state="finished",
        admitted_at=replay_due,
        finished_at=replay_due + timedelta(minutes=1),
        outcome="completed",
    )
    a_newest = _occurrence(
        schedule_id="sched_replay",
        due=BASE_NOW - timedelta(days=16),
        state="finished",
        admitted_at=BASE_NOW - timedelta(days=16),
        finished_at=BASE_NOW - timedelta(days=16) + timedelta(minutes=1),
        outcome="completed",
    )

    # Schedule B receipts: very old finished (deleted), earlier superseded run closed within 14d
    # (survives pruning so interruption_streak would count it if b_newest_finished were lost),
    # newest finished >14d (kept for streak reset), newest superseded >14d (kept for latest_occurrence).
    b_old = _occurrence(
        schedule_id="sched_quiet",
        due=BASE_NOW - timedelta(days=25),
        state="finished",
        admitted_at=BASE_NOW - timedelta(days=25),
        finished_at=BASE_NOW - timedelta(days=25) + timedelta(minutes=1),
        outcome="completed",
    )
    b_earlier_interrupted = _occurrence(
        schedule_id="sched_quiet",
        due=BASE_NOW - timedelta(days=21),
        state="superseded",
        admitted_at=BASE_NOW - timedelta(days=21),
        finished_at=BASE_NOW - timedelta(days=5),
        outcome="superseded",
    )
    b_newest_finished = _occurrence(
        schedule_id="sched_quiet",
        due=BASE_NOW - timedelta(days=19),
        state="finished",
        admitted_at=BASE_NOW - timedelta(days=19),
        finished_at=BASE_NOW - timedelta(days=19) + timedelta(minutes=1),
        outcome="completed",
    )
    b_newest_superseded = _occurrence(
        schedule_id="sched_quiet",
        due=BASE_NOW - timedelta(days=17),
        state="superseded",
        admitted_at=BASE_NOW - timedelta(days=17),
        finished_at=BASE_NOW - timedelta(days=17) + timedelta(minutes=1),
        outcome="superseded",
    )

    # Schedule C receipts:
    c_old_finished = [
        _occurrence(
            schedule_id="sched_active",
            due=BASE_NOW - timedelta(days=20) + timedelta(hours=i),
            state="finished",
            admitted_at=BASE_NOW - timedelta(days=20) + timedelta(hours=i),
            finished_at=BASE_NOW - timedelta(days=20) + timedelta(hours=i, minutes=1),
            outcome="completed",
        )
        for i in range(6)
    ]
    c_recent_finished = _occurrence(
        schedule_id="sched_active",
        due=BASE_NOW - timedelta(days=5),
        state="finished",
        admitted_at=BASE_NOW - timedelta(days=5),
        finished_at=BASE_NOW - timedelta(days=5) + timedelta(minutes=1),
        outcome="completed",
    )
    c_unfinished_young = _occurrence(
        schedule_id="sched_active",
        due=BASE_NOW - timedelta(days=6),
        state="admitted",
        admitted_at=BASE_NOW - timedelta(days=6),
    )
    # Overdue schedule admitted 1 hour ago: due_at is 10 days old, admitted_at is fresh -> MUST NOT expire!
    c_overdue_freshly_admitted = _occurrence(
        schedule_id="sched_active",
        due=BASE_NOW - timedelta(days=10),
        state="admitted",
        admitted_at=BASE_NOW - timedelta(hours=1),
    )
    c_stuck_admitted = _occurrence(
        schedule_id="sched_active",
        due=BASE_NOW - timedelta(days=8),
        state="admitted",
        admitted_at=BASE_NOW - timedelta(days=8),
    )
    c_stuck_coalesced = _occurrence(
        schedule_id="sched_active",
        due=BASE_NOW - timedelta(days=9),
        state="coalesced",
        admitted_at=BASE_NOW - timedelta(days=9),
        coalesced_into_task_id=c_stuck_admitted.task_id,
    )

    # Schedule D (NULL claim_team_id): newest finished >14d MUST survive.
    d_old = _occurrence(
        schedule_id="sched_null_team",
        due=BASE_NOW - timedelta(days=25),
        state="finished",
        admitted_at=BASE_NOW - timedelta(days=25),
        finished_at=BASE_NOW - timedelta(days=25) + timedelta(minutes=1),
        outcome="completed",
    )
    d_newest = _occurrence(
        schedule_id="sched_null_team",
        due=BASE_NOW - timedelta(days=18),
        state="finished",
        admitted_at=BASE_NOW - timedelta(days=18),
        finished_at=BASE_NOW - timedelta(days=18) + timedelta(minutes=1),
        outcome="completed",
    )

    # Schedule E (invalid naive next_fire_at): both old rows kept safely with warning.
    e_old = _occurrence(
        schedule_id="sched_naive",
        due=BASE_NOW - timedelta(days=22),
        state="finished",
        admitted_at=BASE_NOW - timedelta(days=22),
        finished_at=BASE_NOW - timedelta(days=22) + timedelta(minutes=1),
        outcome="completed",
    )

    # Deleted schedule receipts + binding + definition record + attempts.
    deleted_receipts = [
        _occurrence(
            schedule_id="sched_deleted",
            due=BASE_NOW - timedelta(days=24) + timedelta(hours=i),
            state="finished",
            admitted_at=BASE_NOW - timedelta(days=24) + timedelta(hours=i),
            finished_at=BASE_NOW - timedelta(days=24) + timedelta(hours=i, minutes=1),
            outcome="completed",
        )
        for i in range(2)
    ]

    with repo._connect() as conn:
        for rec in (
            a_old,
            a_replay,
            a_newest,
            b_old,
            b_earlier_interrupted,
            b_newest_finished,
            b_newest_superseded,
            *c_old_finished,
            c_recent_finished,
            c_unfinished_young,
            c_overdue_freshly_admitted,
            c_stuck_admitted,
            c_stuck_coalesced,
            d_old,
            d_newest,
            e_old,
            *deleted_receipts,
        ):
            _insert_indexed(conn, rec)
        # Deleted schedule binding + definition record.
        deleted_binding = ScheduleWorkerBindingV1(
            schedule_id="sched_deleted",
            team_id=TEAM,
            owner_canonical_user_id=OWNER,
            target_agent_type="WebResearchAgent",
            definition_digest="b" * 64,
            execution_digest="c" * 64,
            revision=1,
            policy=ScheduleWorkerPolicySpecV1(),
            actor_principal_id=OWNER,
            authority_mode="agreement",
        )
        deleted_def = WorkerDefinitionRecordV1(
            schedule_id="sched_deleted",
            team_id=TEAM,
            policy_revision=1,
            agent_type="WebResearchAgent",
            source="release",
            source_path="ua_definitions/agents/web_research.yaml",
            authored_digest="b" * 64,
            launch_digest="b" * 64,
            role="Researcher",
            own_prompt=None,
            own_prompt_digest="d" * 64,
            prompt_digest="d" * 64,
            include_shared_prompt=True,
            backstory="Research",
            skills_enabled=True,
        )
        conn.execute(
            "INSERT INTO schedule_worker_bindings(schedule_id,team_id,owner_id,revision,payload_json) VALUES (?,?,?,?,?)",
            ("sched_deleted", TEAM, OWNER, 1, deleted_binding.model_dump_json()),
        )
        conn.execute(
            "INSERT INTO schedule_worker_definition_records(schedule_id,team_id,payload_json) VALUES (?,?,?)",
            ("sched_deleted", TEAM, deleted_def.model_dump_json()),
        )
        from custom_messages.contracts.schedule_worker_v1 import ScheduleExecutionRecordV1

        deleted_exec = ScheduleExecutionRecordV1(
            schedule_id="sched_deleted",
            team_id=TEAM,
            policy_revision=1,
            execution_digest="a" * 64,
            owner=OWNER,
            team=TEAM,
            agent_type="WebResearchAgent",
            problem_statement="Private deleted task text",
            problem_statement_length=25,
            problem_statement_digest="e" * 64,
            task_digest="f" * 64,
        )
        conn.execute(
            "INSERT INTO schedule_worker_execution_records(schedule_id,team_id,payload_json) VALUES (?,?,?)",
            ("sched_deleted", TEAM, deleted_exec.model_dump_json()),
        )
        conn.commit()

    # Record attempts: one for a deleted-schedule occurrence, one for an unadmitted live occurrence.
    repo.record_attempt(
        occurrence_id=deleted_receipts[0].occurrence_id,
        schedule_id="sched_deleted",
        team_id=TEAM,
        launch_id="launch_del",
        next_attempt_at=BASE_NOW - timedelta(days=24),
        reason="failed",
        increment=True,
    )
    repo.record_attempt(
        occurrence_id="occ_unadmitted_live",
        schedule_id="sched_active",
        team_id=TEAM,
        launch_id="launch_live",
        next_attempt_at=BASE_NOW - timedelta(days=20),
        reason="worker_launch_unavailable",
        increment=True,
    )

    caplog.set_level(logging.INFO)
    cutoff = BASE_NOW - timedelta(days=14)
    # Run bounded batches (batch_size=3, max_batches=2) first to prove batching + has_more + C03 keyset cursor.
    first = repo.prune(TEAM, before=cutoff, now=BASE_NOW, batch_size=3, max_batches=2)
    assert isinstance(first, ScheduleOccurrencePruneResult)
    assert first.expired == 2
    assert first.has_more is True
    assert "event=schedule_occurrences_pruned" in caplog.text
    assert f"retention_cutoff={canonical_utc_iso(cutoff)}" in caplog.text

    # Drain remaining batches.
    second = repo.prune(TEAM, before=cutoff, now=BASE_NOW, batch_size=3, max_batches=20)
    assert second.expired == 0
    assert second.has_more is False
    assert first.deleted + second.deleted == 11  # a_old(1) + b_old(1) + c_old_finished(6) + d_old(1) + deleted_receipts(2)
    assert "event=schedule_occurrence_prune_invalid_next_fire_at" in caplog.text

    # R1(a): replay of current next_fire_at is STILL refused even though >14d old,
    # both via lookup and end-to-end through commit_admission.
    replay_id = occurrence_identity("sched_replay", replay_raw)
    assert repo.get_occurrence(replay_id, TEAM) is not None
    replay_claim = store.claim_next_due(
        claimer_agent_id="worker_replay",
        claimer_named_agent_type="WebResearchAgent",
        claimer_team_id=TEAM,
        exclude_schedule_ids=("sched_naive",),
    )
    assert replay_claim is not None and replay_claim["schedule_id"] == "sched_replay"
    replay_attempt = _occurrence(
        schedule_id="sched_replay",
        due=replay_due,
        due_raw=replay_raw,
        agent_id="worker_replay",
        state="reserved",
    ).model_copy(update={"claim_token": replay_claim["claim_token"]})
    with repo._connect() as conn:
        conn.begin_write()
        with pytest.raises(ScheduleWorkerConflict, match="schedule_occurrence_already_admitted"):
            ScheduleWorkerRepository.commit_admission(conn, SQLITE, replay_attempt)
        conn.rollback()
    assert repo.get_occurrence(a_newest.occurrence_id, TEAM) is not None
    assert repo.get_occurrence(a_old.occurrence_id, TEAM) is None

    # R1(b): newest finished AND newest superseded of live schedule survive (>14d old);
    # both latest_occurrence AND interruption_streak reset still work!
    assert repo.get_occurrence(b_old.occurrence_id, TEAM) is None
    assert repo.get_occurrence(b_newest_finished.occurrence_id, TEAM) is not None
    assert repo.get_occurrence(b_newest_superseded.occurrence_id, TEAM) is not None
    assert repo.latest_occurrence("sched_quiet", TEAM).occurrence_id == b_newest_superseded.occurrence_id
    assert repo.get_occurrence(d_newest.occurrence_id, TEAM) is not None
    assert repo.get_occurrence(d_old.occurrence_id, TEAM) is None
    assert repo.get_occurrence(e_old.occurrence_id, TEAM) is not None

    # Verify interruption_streak still sees b_newest_finished as its reset anchor (F3):
    # handback_old belongs to b_earlier_interrupted (due T-21d < b_newest_finished due T-19d),
    # which survived pruning because its finished_at is within 14d.
    assert repo.get_occurrence(b_earlier_interrupted.occurrence_id, TEAM) is not None
    handback_repo = WorkerHandbackRepository(repo.settings)
    b_new_interrupted = _occurrence(
        schedule_id="sched_quiet",
        due=BASE_NOW - timedelta(minutes=10),
        state="admitted",
        admitted_at=BASE_NOW - timedelta(minutes=10),
    )
    with repo._connect() as conn:
        _insert_indexed(conn, b_new_interrupted)
        conn.commit()
    handback_old = WorkerHandbackRecord(
        handback_id="hb_old",
        team_id=TEAM,
        worker_agent_id="worker_1",
        worker_named_agent_type="WebResearchAgent",
        handed_back=HandedBackTaskV1(
            task_id=b_earlier_interrupted.task_id,
            disposition=HANDBACK_INTERRUPTED,
            prior_state="in_progress",
            task=Task(task_id=b_earlier_interrupted.task_id, task_type=MessageMetaType.REQUEST, problem_statement="Run"),
            header=MessageHeader(),
            meta=MessageMeta(),
            schedule_id="sched_quiet",
        ),
        evidence=WorkerLeaseLossEvidenceV1(
            cause=WIND_DOWN_LEASE_LOST,
            launch_id="l1",
            lease_expires_at_utc=BASE_NOW - timedelta(days=21),
            lease_lost_at_utc=BASE_NOW - timedelta(days=21),
            reason="lease_lost",
        ),
    )
    handback_new = handback_old.model_copy(
        update={
            "handback_id": "hb_new",
            "handed_back": handback_old.handed_back.model_copy(
                update={
                    "task_id": b_new_interrupted.task_id,
                    "task": Task(task_id=b_new_interrupted.task_id, task_type=MessageMetaType.REQUEST, problem_statement="Run"),
                }
            ),
        }
    )
    handback_repo.record(handback_old)
    handback_repo.record(handback_new)
    streak = interruption_streak(
        SimpleNamespace(team_id=TEAM, stores=AgentStoreRegistry(schedule_store=store)),
        handback_repo,
        handback_new,
        limit=3,
    )
    assert streak.count == 1  # b_newest_finished reset the streak; only b_new_interrupted counts

    # Prove non-vacuity: if b_newest_finished were removed, b_earlier_interrupted would be counted.
    with repo._connect() as conn:
        conn.execute(
            "DELETE FROM schedule_occurrences WHERE occurrence_id=?",
            (b_newest_finished.occurrence_id,),
        )
        conn.commit()
    streak_without_anchor = interruption_streak(
        SimpleNamespace(team_id=TEAM, stores=AgentStoreRegistry(schedule_store=store)),
        handback_repo,
        handback_new,
        limit=3,
    )
    assert streak_without_anchor.count == 2

    # R1(c): unfinished receipts younger than 7 days (and overdue freshly admitted) survive.
    for kept in (c_recent_finished, c_unfinished_young, c_overdue_freshly_admitted):
        rec = repo.get_occurrence(kept.occurrence_id, TEAM)
        assert rec is not None
        if kept is not c_recent_finished:
            assert rec.state == "admitted" and rec.finished_at_utc is None

    # R1(d): stuck unfinished receipts older than 7 days are closed as expired (not deleted immediately).
    for expired_rec in (c_stuck_admitted, c_stuck_coalesced):
        rec = repo.get_occurrence(expired_rec.occurrence_id, TEAM)
        assert rec is not None
        assert rec.state == EXPIRED_OCCURRENCE_STATE
        assert rec.outcome == EXPIRED_OCCURRENCE_STATE
        assert rec.reason == EXPIRED_OCCURRENCE_REASON
        assert rec.finished_at_utc == BASE_NOW

    # R1(e): old finished receipts of live and deleted schedules were deleted.
    for gone in (*c_old_finished, *deleted_receipts):
        assert repo.get_occurrence(gone.occurrence_id, TEAM) is None

    # Deleted-schedule cleanup removed bindings/definition/execution records/attempts; unadmitted live attempt stayed.
    assert repo.get_binding("sched_deleted", team_id=TEAM) is None
    assert repo.get_definition_record("sched_deleted", TEAM) is None
    assert repo.get_execution_record("sched_deleted", TEAM) is None
    assert repo.attempt(deleted_receipts[0].occurrence_id, TEAM) is None
    assert repo.attempt("occ_unadmitted_live", TEAM) is not None


def test_prune_keyset_cursor_advances_past_all_protected_batch(tmp_path) -> None:
    """C03: a batch containing only protected rows must advance cursor and delete later eligible rows."""
    store = ScheduleStore(storage_settings=_settings(tmp_path, "protected_batch.db"))
    repo = store.worker_records
    # Three live schedules whose ONLY (newest finished) receipts are the oldest rows (days 30, 29, 28).
    # Plus one deleted schedule with 3 deletable rows at days 20, 19, 18.
    for idx in range(3):
        store.add(
            _schedule(f"sched_live_{idx}", next_fire_at=(BASE_NOW + timedelta(days=1)).isoformat())
        )
    with repo._connect() as conn:
        for idx in range(3):
            sid = f"sched_live_{idx}"
            ts = BASE_NOW - timedelta(days=30 - idx)
            _insert_indexed(
                conn,
                _occurrence(
                    schedule_id=sid,
                    due=ts,
                    state="finished",
                    admitted_at=ts,
                    finished_at=ts,
                    outcome="completed",
                ),
            )
        for idx in range(3):
            ts = BASE_NOW - timedelta(days=20 - idx)
            _insert_indexed(
                conn,
                _occurrence(
                    schedule_id="sched_gone",
                    due=ts,
                    state="finished",
                    admitted_at=ts,
                    finished_at=ts,
                    outcome="completed",
                ),
            )
        conn.commit()

    # Batch size 2: batch 1 fetches 2 protected rows (deletes 0), batch 2 fetches 1 protected + 1 deletable, batch 3 deletes remaining 2.
    result = repo.prune(
        TEAM,
        before=BASE_NOW - timedelta(days=14),
        now=BASE_NOW,
        batch_size=2,
        max_batches=10,
    )
    assert result.deleted == 3
    assert result.has_more is False
    for idx in range(3):
        assert len(repo.occurrences_for_schedule(f"sched_live_{idx}", TEAM)) == 1
    assert repo.occurrences_for_schedule("sched_gone", TEAM) == ()


def test_live_schedule_prune_deletes_attempt_when_next_attempt_at_is_after_cutoff(
    tmp_path,
) -> None:
    """F1: deleting a finished live-schedule receipt also removes its attempt even if finished_at < before <= next_attempt_at."""
    store = ScheduleStore(storage_settings=_settings(tmp_path, "attempt_window.db"))
    repo = store.worker_records
    store.add(_schedule("sched_fast", next_fire_at=(BASE_NOW + timedelta(hours=1)).isoformat()))

    cutoff = BASE_NOW - timedelta(days=14)
    # Fast run: finished 5s before cutoff, while its launch retry backoff next_attempt_at was 25s after cutoff.
    fast_old = _occurrence(
        schedule_id="sched_fast",
        due=cutoff - timedelta(seconds=10),
        state="finished",
        admitted_at=cutoff - timedelta(seconds=10),
        finished_at=cutoff - timedelta(seconds=5),
        outcome="completed",
    )
    newest_kept = _occurrence(
        schedule_id="sched_fast",
        due=BASE_NOW - timedelta(hours=1),
        state="finished",
        admitted_at=BASE_NOW - timedelta(hours=1),
        finished_at=BASE_NOW - timedelta(minutes=59),
        outcome="completed",
    )
    with repo._connect() as conn:
        _insert_indexed(conn, fast_old)
        _insert_indexed(conn, newest_kept)
        conn.commit()
    repo.record_attempt(
        occurrence_id=fast_old.occurrence_id,
        schedule_id="sched_fast",
        team_id=TEAM,
        launch_id="launch_fast",
        next_attempt_at=cutoff + timedelta(seconds=25),
        reason=None,
        increment=True,
    )

    result = repo.prune(TEAM, before=cutoff, now=BASE_NOW)
    assert result.deleted == 1
    assert repo.get_occurrence(fast_old.occurrence_id, TEAM) is None
    assert repo.attempt(fast_old.occurrence_id, TEAM) is None
    assert repo.get_occurrence(newest_kept.occurrence_id, TEAM) is not None


def test_expire_scan_reconciles_desynced_indexed_columns(tmp_path, caplog) -> None:
    """C09: a row with finished_at IS NULL in SQL but finished_at_utc in JSON is healed without looping."""
    store = ScheduleStore(storage_settings=_settings(tmp_path, "desynced.db"))
    repo = store.worker_records
    already_finished = _occurrence(
        schedule_id="sched_desync",
        due=BASE_NOW - timedelta(days=10),
        state="finished",
        admitted_at=BASE_NOW - timedelta(days=10),
        finished_at=BASE_NOW - timedelta(days=10) + timedelta(minutes=1),
        outcome="completed",
    )
    with repo._connect() as conn:
        _insert_indexed(conn, already_finished)
        # Simulate an out-of-sync index where finished_at was left NULL while payload_json is finished.
        conn.execute(
            "UPDATE schedule_occurrences SET state='admitted', finished_at=NULL WHERE occurrence_id=?",
            (already_finished.occurrence_id,),
        )
        conn.commit()

    caplog.set_level(logging.WARNING)
    result = repo.prune(
        TEAM,
        before=BASE_NOW - timedelta(days=14),
        now=BASE_NOW,
        batch_size=1,
        max_batches=1,
    )
    assert result.expired == 0
    assert result.has_more is False
    assert "event=schedule_occurrence_index_reconciled" in caplog.text
    with repo._connect() as conn:
        row = conn.execute(
            "SELECT state, finished_at FROM schedule_occurrences WHERE occurrence_id=?",
            (already_finished.occurrence_id,),
        ).fetchone()
    assert tuple(row) == (
        "finished",
        canonical_utc_iso(BASE_NOW - timedelta(days=10) + timedelta(minutes=1)),
    )


@pytest.mark.asyncio
async def test_controller_prunes_hourly_across_5_second_ticks(tmp_path, monkeypatch) -> None:
    """R3: ScheduleWorkerController runs prune at most once per hour, not on every 5-second tick."""
    from custom_agents import schedule_worker_controller
    from custom_agents.task_operation_runtime import TaskOperationRuntime

    store = ScheduleStore(storage_settings=_settings(tmp_path, "controller_hourly.db"))
    clock = {"now": BASE_NOW}
    monkeypatch.setattr(schedule_worker_controller, "utc_now", lambda: clock["now"])
    monkeypatch.setattr(
        schedule_worker_controller,
        "current_worker_limits",
        lambda _agent: ScheduleWorkersConfig(),
    )

    launch_prunes: list[datetime] = []
    occurrence_prunes: list[tuple[datetime, datetime | None]] = []

    class _FakeLauncher:
        def __init__(self, _agent) -> None:
            self.repository = SimpleNamespace(
                list=lambda _team_id: (),
                prune=lambda _team_id, *, before: launch_prunes.append(before) or 0,
            )

    monkeypatch.setattr(schedule_worker_controller, "AgentInstantiationService", _FakeLauncher)

    def fake_worker_prune(_team_id: str, *, before: datetime, now: datetime | None = None):
        occurrence_prunes.append((before, now))
        return ScheduleOccurrencePruneResult(deleted=0, has_more=False)

    monkeypatch.setattr(store.worker_records, "prune", fake_worker_prune)

    lead = SimpleNamespace(
        team_id=TEAM,
        is_team_lead=True,
        protocol1=AgentProtocol1Collaborators(local_team_runtime=object()),
        task_manager=SimpleNamespace(operations_runtime=TaskOperationRuntime()),
        logger=logging.getLogger("test.controller"),
        stores=AgentStoreRegistry(schedule_store=store),
    )

    # Tick 1 (t=0): runs prune once with 14-day cutoff.
    await schedule_worker_controller.reconcile_schedule_workers(lead)
    assert len(occurrence_prunes) == 1
    assert len(launch_prunes) == 1
    assert occurrence_prunes[0] == (BASE_NOW - timedelta(days=14), BASE_NOW)

    # Subsequent 5-second ticks across the next 59m55s do NOT run prune.
    for delta in (
        timedelta(seconds=5),
        timedelta(seconds=10),
        timedelta(minutes=30),
        timedelta(minutes=59, seconds=59),
    ):
        clock["now"] = BASE_NOW + delta
        await schedule_worker_controller.reconcile_schedule_workers(lead)
    assert len(occurrence_prunes) == 1
    assert len(launch_prunes) == 1

    # At +1 hour: runs prune a second time.
    clock["now"] = BASE_NOW + timedelta(hours=1)
    await schedule_worker_controller.reconcile_schedule_workers(lead)
    assert len(occurrence_prunes) == 2
    assert len(launch_prunes) == 2


@pytest.mark.asyncio
async def test_controller_catchup_cadence_and_error_retry(tmp_path, monkeypatch) -> None:
    """C04: has_more=True uses 60s catch-up cooldown until drained; errors do not suppress retry."""
    from custom_agents import schedule_worker_controller
    from custom_agents.task_operation_runtime import TaskOperationRuntime

    store = ScheduleStore(storage_settings=_settings(tmp_path, "controller_catchup.db"))
    monkeypatch.setattr(
        schedule_worker_controller,
        "current_worker_limits",
        lambda _agent: ScheduleWorkersConfig(),
    )

    class _FakeLauncher:
        def __init__(self, _agent) -> None:
            self.repository = SimpleNamespace(
                list=lambda _team_id: (),
                prune=lambda _team_id, *, before: 0,
            )

    monkeypatch.setattr(schedule_worker_controller, "AgentInstantiationService", _FakeLauncher)

    outcomes: list[ScheduleOccurrencePruneResult | Exception] = [
        RuntimeError("transient db busy"),
        ScheduleOccurrencePruneResult(backfilled=500, has_more=True),
        ScheduleOccurrencePruneResult(deleted=100, has_more=False),
        ScheduleOccurrencePruneResult(deleted=0, has_more=False),
    ]
    calls: list[datetime] = []

    def fake_worker_prune(_team_id: str, *, before: datetime, now: datetime | None = None):
        assert now is not None
        calls.append(now)
        item = outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(store.worker_records, "prune", fake_worker_prune)
    lead = SimpleNamespace(
        team_id=TEAM,
        is_team_lead=True,
        protocol1=AgentProtocol1Collaborators(local_team_runtime=object()),
        task_manager=SimpleNamespace(operations_runtime=TaskOperationRuntime()),
        logger=logging.getLogger("test.controller"),
        stores=AgentStoreRegistry(schedule_store=store),
    )
    controller = schedule_worker_controller.ScheduleWorkerController(lead)

    # First attempt fails -> last_prune_at is NOT updated, so the next tick retries cleanly.
    with pytest.raises(RuntimeError, match="transient db busy"):
        await controller.prune_if_due(now=BASE_NOW)
    assert len(calls) == 1

    # Retry succeeds with has_more=True -> enters 60s catch-up interval.
    res1 = await controller.prune_if_due(now=BASE_NOW + timedelta(seconds=5))
    assert res1 is not None and res1.has_more is True
    assert len(calls) == 2

    # +35s (30s since last prune) is still inside the 60s catch-up cooldown.
    assert await controller.prune_if_due(now=BASE_NOW + timedelta(seconds=35)) is None
    assert len(calls) == 2

    # +65s (60s since last prune) runs again and finishes backlog (has_more=False).
    res2 = await controller.prune_if_due(now=BASE_NOW + timedelta(seconds=65))
    assert res2 is not None and res2.has_more is False
    assert len(calls) == 3

    # Back to 1-hour steady-state interval: +5 minutes skips, direct prune_records runs on demand.
    assert await controller.prune_if_due(now=BASE_NOW + timedelta(minutes=5)) is None
    assert len(calls) == 3
    res3 = await controller.prune_records(now=BASE_NOW + timedelta(minutes=6))
    assert res3.has_more is False
    assert len(calls) == 4


def test_repository_queries_use_indexes_on_filled_store(tmp_path, monkeypatch) -> None:
    """R3 & C08: capture real SQL issued by every repository method and verify SQLite EXPLAIN QUERY PLAN."""
    db_path = tmp_path / "filled.db"
    store = ScheduleStore(storage_settings=_settings(tmp_path, "filled.db"))
    repo = store.worker_records
    store.add(_schedule("sched_hot", next_fire_at=(BASE_NOW + timedelta(hours=1)).isoformat()))
    store.add(_schedule("sched_other", next_fire_at=(BASE_NOW + timedelta(hours=2)).isoformat()))

    start = BASE_NOW - timedelta(days=25)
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
        active = _occurrence(
            schedule_id="sched_hot",
            due=BASE_NOW,
            agent_id="worker_0",
            state="admitted",
            admitted_at=BASE_NOW,
        )
        _insert_indexed(conn, active)
        conn.execute("ANALYZE")
        conn.commit()

    recorded: list[tuple[str, tuple]] = []
    real_connect = repo._connect

    def traced_connect():
        return _RecordingConnection(real_connect(), recorded)

    monkeypatch.setattr(repo, "_connect", traced_connect)

    # Call every real repository method so we capture their exact SQL statements.
    assert repo.latest_occurrence("sched_hot", TEAM) is not None
    assert repo.ran_again_since("sched_hot", TEAM, (BASE_NOW - timedelta(days=1)).isoformat()) is True
    assert repo.ran_again_since("sched_hot", TEAM, (BASE_NOW + timedelta(minutes=1)).isoformat()) is False
    assert len(repo.unfinished_occurrences("sched_hot", TEAM)) == 1
    assert repo.reassign_run(
        "nonexistent_task", TEAM, from_agent_id="worker_0", to_agent_id="worker_9", launch_id="l9"
    ) == 0
    with repo._connect() as conn:
        assert has_unfinished_runs(
            conn, SQLITE, "sched_hot", now=BASE_NOW, logger=logging.getLogger("test")
        ) is True
        conn.begin_write()
        ScheduleWorkerRepository.transfer_custody(
            conn,
            SQLITE,
            sources=("worker_0", "worker_1"),
            replacement_agent_id="worker_9",
            team_id=TEAM,
            task_ids=("nonexistent_task",),
        )
        ScheduleWorkerRepository.record_terminal_task(
            conn,
            SQLITE,
            agent_id="worker_0",
            task_id="nonexistent_task",
            outcome="completed",
        )
        conn.commit()
    repo.backfill_occurrences(batch_size=10, max_batches=1)
    # Run multi-batch prune so BOTH first-batch and row-value keyset-cursor queries are captured!
    prune_result = repo.prune(
        TEAM, before=BASE_NOW - timedelta(days=14), now=BASE_NOW, batch_size=50, max_batches=2
    )
    assert prune_result.deleted == 100
    assert prune_result.has_more is True

    # Explain every captured statement touching schedule_occurrences!
    occ_queries = [
        (sql, params)
        for sql, params in recorded
        if "schedule_occurrences" in sql and sql.lstrip().upper().startswith(("SELECT", "DELETE"))
    ]
    assert len(occ_queries) >= 12
    saw_keyset_cursor = False
    saw_has_unfinished = False
    saw_terminal = False
    saw_ran_again = False
    saw_latest = False

    with sqlite3.connect(db_path) as conn:
        for sql, params in occ_queries:
            plan = _explain(conn, sql, params)
            joined = " | ".join(plan)
            assert "USE TEMP B-TREE" not in joined, f"Unexpected temp B-tree for {sql!r}: {joined}"
            if "WHERE state IS NULL" in sql:
                assert "idx_schedule_occurrences_unbackfilled" in joined, f"{sql!r}: {joined}"
                continue
            assert "SCAN schedule_occurrences" not in joined, f"Full table scan for {sql!r}: {joined}"
            if "(finished_at, occurrence_id) >" in sql:
                saw_keyset_cursor = True
                assert "idx_schedule_occurrences_team_finished" in joined, joined
            if "WHERE schedule_id=? AND finished_at IS NULL" in sql and "team_id" not in sql:
                saw_has_unfinished = True
                assert "idx_schedule_occurrences_schedule_unfinished" in joined, joined
            if "WHERE agent_id=? AND finished_at IS NULL" in sql:
                saw_terminal = True
                assert "idx_schedule_occurrences_agent_unfinished" in joined, joined
            if "due_at > ?" in sql:
                saw_ran_again = True
                assert "idx_schedule_occurrences_team_schedule_due" in joined, joined
            if "ORDER BY admitted_at DESC LIMIT 1" in sql:
                saw_latest = True
                assert "idx_schedule_occurrences_team_schedule_admitted" in joined, joined

    assert saw_keyset_cursor
    assert saw_has_unfinished
    assert saw_terminal
    assert saw_ran_again
    assert saw_latest


@pytest.mark.live
@pytest.mark.postgres
def test_postgres_upgrade_backfill_and_live_schedule_prune() -> None:
    """PostgreSQL parity: in-place column upgrade, backfill, indexed reads, 7d expiry, and 14d prune."""
    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN required")
    from psycopg.conninfo import make_conninfo

    from storage.postgres_connection import connect_postgres

    schema = "sched_occ_prune_" + uuid4().hex
    with connect_postgres(dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
        conn.commit()
    scoped_dsn = make_conninfo(dsn, options=f"-csearch_path={schema}")
    settings = resolve_storage_settings(
        {"backend": "postgres", "postgres": {"dsn": scoped_dsn}}
    )
    try:
        # Seed a legacy 0.9/0.10 schedule_occurrences table before opening ScheduleStore.
        with connect_postgres(scoped_dsn) as conn:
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
            legacy_old = _occurrence(
                schedule_id="sched_pg",
                due=BASE_NOW - timedelta(days=25),
                state="finished",
                admitted_at=BASE_NOW - timedelta(days=25),
                finished_at=BASE_NOW - timedelta(days=25) + timedelta(minutes=1),
                outcome="completed",
            )
            legacy_newest = _occurrence(
                schedule_id="sched_pg",
                due=BASE_NOW - timedelta(days=18),
                state="finished",
                admitted_at=BASE_NOW - timedelta(days=18),
                finished_at=BASE_NOW - timedelta(days=18) + timedelta(minutes=1),
                outcome="completed",
            )
            legacy_stuck = _occurrence(
                schedule_id="sched_pg",
                due=BASE_NOW - timedelta(days=9),
                state="admitted",
                admitted_at=BASE_NOW - timedelta(days=9),
            )
            for rec in (legacy_old, legacy_newest, legacy_stuck):
                _insert_legacy(conn, rec, bind="%s")
            conn.commit()

        store = ScheduleStore(storage_settings=settings)
        store.add(_schedule("sched_pg", next_fire_at=(BASE_NOW + timedelta(hours=1)).isoformat()))
        repo = store.worker_records

        assert repo.latest_occurrence("sched_pg", TEAM).occurrence_id == legacy_stuck.occurrence_id
        assert repo.ran_again_since("sched_pg", TEAM, (BASE_NOW - timedelta(days=20)).isoformat()) is True

        result = repo.prune(
            TEAM, before=BASE_NOW - timedelta(days=14), now=BASE_NOW, batch_size=2, max_batches=10
        )
        assert (result.backfilled, result.expired, result.deleted, result.has_more) == (3, 1, 1, False)
        assert repo.get_occurrence(legacy_old.occurrence_id, TEAM) is None
        assert repo.get_occurrence(legacy_newest.occurrence_id, TEAM) is not None
        expired = repo.get_occurrence(legacy_stuck.occurrence_id, TEAM)
        assert expired is not None and expired.state == EXPIRED_OCCURRENCE_STATE
    finally:
        with connect_postgres(dsn) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")
            conn.commit()


@pytest.mark.asyncio
async def test_f4_and_f7_orphan_execution_records_pruned_with_intact_schedule_and_zero_retention(
    tmp_path,
) -> None:
    """F4 + F7: execution records without a binding are pruned even when scheduled_messages stays intact and retention_days=0."""
    from types import SimpleNamespace

    from custom_agents.agent_runtime_state import AgentStoreRegistry
    from custom_agents.schedule_worker_controller import ScheduleWorkerController
    from custom_messages.contracts.schedule_worker_v1 import ScheduleExecutionRecordV1
    from custom_agents.task_manager import TaskManager

    settings = _settings(tmp_path, "orphan_exec.db")
    store = ScheduleStore(storage_settings=settings)
    repo = store.worker_records
    # Live schedule row exists, but no schedule_worker_bindings row exists for it.
    store.add(
        _schedule(
            "sched_live_no_binding",
            next_fire_at=(BASE_NOW + timedelta(days=1)).isoformat(),
        )
    )
    orphan_exec = ScheduleExecutionRecordV1(
        schedule_id="sched_live_no_binding",
        team_id=TEAM,
        policy_revision=1,
        execution_digest="a" * 64,
        owner=OWNER,
        team=TEAM,
        agent_type="WebResearchAgent",
        problem_statement="Orphaned snapshot text",
        problem_statement_length=22,
        problem_statement_digest="b" * 64,
        task_digest="c" * 64,
    )
    with repo._connect() as conn:
        conn.execute(
            "INSERT INTO schedule_worker_execution_records(schedule_id,team_id,payload_json) VALUES (?,?,?)",
            ("sched_live_no_binding", TEAM, orphan_exec.model_dump_json()),
        )
        conn.commit()
    assert repo.get_execution_record("sched_live_no_binding", TEAM) is not None

    # F4: retention_days=0 skips occurrence deletion but still prunes orphaned execution records.
    manager = TaskManager(db_path=str(tmp_path / "orphan_exec.db"))
    agent = SimpleNamespace(
        team_id=TEAM,
        stores=AgentStoreRegistry(schedule_store=store),
        task_manager=manager,
        protocol1=SimpleNamespace(local_team_runtime=None),
    )
    controller = ScheduleWorkerController(agent)
    limits = SimpleNamespace(retention_days=0)
    await controller.prune_records(now=BASE_NOW, limits=limits)
    assert repo.get_execution_record("sched_live_no_binding", TEAM) is None
    assert store.get_scheduled_message("sched_live_no_binding") is not None

    # F7: standard repo.prune() also deletes an execution record whose binding is absent
    # even when scheduled_messages still exists.
    with repo._connect() as conn:
        conn.execute(
            "INSERT INTO schedule_worker_execution_records(schedule_id,team_id,payload_json) VALUES (?,?,?)",
            ("sched_live_no_binding", TEAM, orphan_exec.model_dump_json()),
        )
        conn.commit()
    assert repo.get_execution_record("sched_live_no_binding", TEAM) is not None
    repo.prune(TEAM, before=BASE_NOW - timedelta(days=30), now=BASE_NOW)
    assert repo.get_execution_record("sched_live_no_binding", TEAM) is None
    assert store.get_scheduled_message("sched_live_no_binding") is not None

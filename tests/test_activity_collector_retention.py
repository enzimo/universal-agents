"""Tests for activity collector deduplication and 45-day background retention (#3, D5)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from activity_collector.service import ActivityCollectorService
from runtime_settings.telemetry import CollectorRuntimeSettings
from custom_messages.contracts.activity_v1 import TaskActivityEvent
from custom_messages.enums import TaskActivityStage, TaskActivityType
from runtime_settings.telemetry import ActivityCollectorSettings
from storage.activity_collector_repository import SqliteActivityCollectorRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.retention_rules import RetentionProcess, RetentionSettingGroup
from storage.retention_runner import (
    ROW_RETENTION_GRACE_DAYS,
    read_row_retention_run_record,
    run_retention_pass,
)
from storage.sqlite_connection import connect_sqlite

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def _event(
    event_id: str,
    *,
    days_ago: int,
    sequence: int = 1,
    summary: str = "step done",
    details: dict[str, object] | None = None,
) -> TaskActivityEvent:
    return TaskActivityEvent(
        activity_event_id=event_id,
        created_at=(NOW - timedelta(days=days_ago)).isoformat(),
        sequence=sequence,
        team_id="team_act",
        manager_agent_id="mgr_1",
        manager_name="TeamArchitect",
        top_level_task_id="top_1",
        task_id="task_1",
        parent_task_id="parent_1",
        objective_id="obj_1",
        objective_title="Ship retention",
        correlation_id="corr_1",
        conversation_id="conv_1",
        session_key="sess_1",
        agent_id="ag_1",
        agent_name="Worker",
        named_agent_type="Researcher",
        activity_type=TaskActivityType.TOOL_PHASE,
        stage=TaskActivityStage.RUNNING,
        summary=summary,
        detail="detailed note",
        user_visible=True,
        trace_id="trace_abc",
        span_id="span_def",
        details=details or {"step": 2, "nested": {"ok": True}},
    )


def test_activity_collector_stops_writing_duplicate_full_event_json_and_reads_legacy_and_new_rows(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "activity.db"
    repo = SqliteActivityCollectorRepository(str(db_path))

    new_event = _event("evt_new", days_ago=1, sequence=2)
    assert repo.upsert_events([new_event]) == 1

    # Verify full_event_json is stored as empty string "" (no duplicate JSON).
    with connect_sqlite(str(db_path)) as conn:
        raw_full = conn.execute(
            "SELECT full_event_json FROM activity_events WHERE activity_event_id = 'evt_new'"
        ).fetchone()[0]
        assert raw_full == ""

        # Insert a legacy pre-upgrade row that has full_event_json populated.
        legacy_event = _event("evt_legacy", days_ago=2, sequence=1, summary="legacy summary")
        conn.execute(
            """
            INSERT INTO activity_events (
                activity_event_id, created_at, sequence, team_id, activity_type, stage,
                summary, user_visible, details_json, full_event_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                legacy_event.activity_event_id,
                legacy_event.created_at,
                legacy_event.sequence,
                legacy_event.team_id,
                legacy_event.activity_type.value,
                legacy_event.stage.value,
                legacy_event.summary,
                1,
                "{}",
                legacy_event.model_dump_json(),
            ),
        )
        conn.commit()

    loaded = repo.list_recent_events(limit=10)
    assert len(loaded) == 2
    assert loaded[0].model_dump() == new_event.model_dump()
    assert loaded[1].model_dump() == legacy_event.model_dump()


@pytest.mark.asyncio
async def test_activity_collector_service_retention_respects_grace_prunes_after_45d_and_stops_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ACTIVITY_COLLECTOR_USER_TOKEN", "tok_user_1234567890")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_ADMIN_TOKEN", "tok_admin_1234567890")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_INGEST_TOKEN", "tok_ingest_1234567890")
    db_path = tmp_path / "activity.db"
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    storage_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))

    config = CollectorRuntimeSettings(
        team_id="team_act",
        activity_collector=ActivityCollectorSettings(),
        storage=storage_settings,
        state_dir=state_dir,
        activity_events_days=45,
    )
    service = ActivityCollectorService(config)
    service._repository.upsert_events(
        [
            _event("evt_old_1", days_ago=60, sequence=1),
            _event("evt_old_2", days_ago=50, sequence=2),
            _event("evt_recent", days_ago=10, sequence=3),
        ]
    )

    mgr_record = state_dir / "retention_run_manager.json"
    col_record = state_dir / "retention_run_activity_collector.json"

    # Manager starts grace at NOW.
    run_retention_pass(
        owner=RetentionProcess.MANAGER,
        rules=(),
        handlers={},
        group_days={RetentionSettingGroup.ACTIVITY_EVENTS.value: 45},
        record_path=mgr_record,
        notify_grace=lambda _r: None,
        now=NOW,
    )

    # During grace, activity collector counts 2 eligible rows and deletes 0.
    dry = await service.run_retention_once(now=NOW + timedelta(days=1))
    assert dry is not None and dry.dry_run is True and dry.total_rows == 2
    assert len(service._repository.list_recent_events(limit=10)) == 3

    # After 3 full days, deletes the 2 rows >45d and keeps the recent row.
    live = await service.run_retention_once(now=NOW + timedelta(days=ROW_RETENTION_GRACE_DAYS, seconds=5))
    assert live is not None and live.dry_run is False and live.total_rows == 2
    remaining = [e.activity_event_id for e in service._repository.list_recent_events(limit=10)]
    assert remaining == ["evt_recent"]
    assert read_row_retention_run_record(col_record)["last_success_at"] is not None

    # Background loop starts, runs once, and exits cleanly when stop_event is set.
    stop_event = asyncio.Event()
    task = asyncio.create_task(service.run_retention_loop(stop_event, interval_seconds=3600))
    await asyncio.sleep(0.05)
    stop_event.set()
    await asyncio.wait_for(task, timeout=2.0)

    # When activity_events_days == 0, retention skips deletion and still records a successful pass.
    disabled_config = CollectorRuntimeSettings(
        team_id="team_act",
        activity_collector=config.activity_collector,
        storage=storage_settings,
        state_dir=state_dir,
        activity_events_days=0,
    )
    disabled_service = ActivityCollectorService(disabled_config)
    disabled_service._repository.upsert_events([_event("evt_ancient", days_ago=200, sequence=4)])
    disabled_res = await disabled_service.run_retention_once(
        now=NOW + timedelta(days=ROW_RETENTION_GRACE_DAYS + 1)
    )
    assert disabled_res is not None and disabled_res.succeeded is True and disabled_res.total_rows == 0
    assert {e.activity_event_id for e in disabled_service._repository.list_recent_events(limit=10)} == {
        "evt_recent",
        "evt_ancient",
    }


def test_f1_event_from_row_and_list_recent_events_work_with_postgres_database_row() -> None:
    """F1: real PostgreSQL DatabaseRow instances (whose __iter__ yields column names) decode cleanly."""
    from storage.activity_collector_repository import (
        PostgresActivityCollectorRepository,
        _SELECT_EVENT_COLUMNS,
        _event_from_row,
    )
    from storage.postgres_connection import DatabaseRow
    from storage.sql_dialect import POSTGRES

    columns = [col.strip() for col in _SELECT_EVENT_COLUMNS.split(",")]
    new_event = _event("evt_pg_new", days_ago=2, sequence=11, details={"step": 1, "ok": True})
    legacy_event = _event("evt_pg_legacy", days_ago=1, sequence=12, details={"legacy": True})

    new_row = DatabaseRow(
        columns,
        (
            new_event.activity_event_id,
            new_event.created_at,
            new_event.sequence,
            new_event.team_id,
            new_event.manager_agent_id,
            new_event.manager_name,
            new_event.top_level_task_id,
            new_event.task_id,
            new_event.parent_task_id,
            new_event.objective_id,
            new_event.objective_title,
            new_event.correlation_id,
            new_event.conversation_id,
            new_event.session_key,
            new_event.agent_id,
            new_event.agent_name,
            new_event.named_agent_type,
            new_event.activity_type,
            new_event.stage,
            new_event.summary,
            new_event.detail,
            1 if new_event.user_visible else 0,
            new_event.trace_id,
            new_event.span_id,
            '{"step": 1, "ok": true}',
            "",
        ),
    )
    legacy_row = DatabaseRow(
        columns,
        (
            legacy_event.activity_event_id,
            legacy_event.created_at,
            legacy_event.sequence,
            legacy_event.team_id,
            legacy_event.manager_agent_id,
            legacy_event.manager_name,
            legacy_event.top_level_task_id,
            legacy_event.task_id,
            legacy_event.parent_task_id,
            legacy_event.objective_id,
            legacy_event.objective_title,
            legacy_event.correlation_id,
            legacy_event.conversation_id,
            legacy_event.session_key,
            legacy_event.agent_id,
            legacy_event.agent_name,
            legacy_event.named_agent_type,
            legacy_event.activity_type,
            legacy_event.stage,
            legacy_event.summary,
            legacy_event.detail,
            1 if legacy_event.user_visible else 0,
            legacy_event.trace_id,
            legacy_event.span_id,
            "{}",
            legacy_event.model_dump_json(),
        ),
    )
    # Prove DatabaseRow iterates column names (the bug trigger) while indexing returns values.
    assert tuple(new_row)[0] == "activity_event_id"
    assert _event_from_row(new_row).activity_event_id == "evt_pg_new"
    assert _event_from_row(new_row).details == {"step": 1, "ok": True}
    assert _event_from_row(legacy_row).activity_event_id == "evt_pg_legacy"

    class _FakeCursor:
        def fetchall(self):
            return [new_row, legacy_row]

    class _FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def execute(self, sql, params):
            assert "%s" in sql
            return _FakeCursor()

    repo = object.__new__(PostgresActivityCollectorRepository)
    repo._dialect = POSTGRES
    repo._logger = __import__("logging").getLogger("test.pg_activity")
    repo._connect = lambda: _FakeConn()  # type: ignore[method-assign]

    listed = repo.list_recent_events(limit=10, team_id="team_act")
    assert [e.activity_event_id for e in listed] == ["evt_pg_new", "evt_pg_legacy"]
    assert listed[0].details == {"step": 1, "ok": True}


def test_f13_collector_runtime_settings_uses_instance_layout_retention_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F13: CollectorRuntimeSettings carries InstanceLayout retention paths without hardcoded names."""
    from runtime_settings.instance_config import GatewayInstanceConfig
    from runtime_settings.runtime_config import build_collector_runtime_settings

    monkeypatch.setenv("ACTIVITY_COLLECTOR_USER_TOKEN", "user-tok-test")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_ADMIN_TOKEN", "admin-tok-test")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_INGEST_TOKEN", "ingest-tok-test")
    instance = GatewayInstanceConfig.create(
        instance_name="collector-layout-test",
        instance_root=str(tmp_path / "instance"),
        team_id="team_act",
        timezone="UTC",
    )
    runtime_cfg = build_collector_runtime_settings(instance)
    assert runtime_cfg.retention_record_path == instance.layout.row_retention_record_path("activity_collector")
    assert runtime_cfg.retention_grace_state_path == instance.layout.row_retention_record_path("manager")

    service = ActivityCollectorService(runtime_cfg)
    assert service._retention_paths() == (
        instance.layout.row_retention_record_path("activity_collector"),
        instance.layout.row_retention_record_path("manager"),
    )

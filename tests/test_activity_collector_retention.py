"""End-to-end tests for Rust `ua-telemetry` deduplication, legacy upgrade, and 45-day retention."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from runtime_settings.instance_config import GatewayInstanceConfig
from custom_messages.contracts.activity_v1 import TaskActivityEvent
from custom_messages.enums import TaskActivityStage, TaskActivityType
from runtime_hosting.manifest_rendering import render_activity_collector_runtime_manifest
from storage.retention_rules import RetentionProcess, RetentionSettingGroup
from storage.retention_runner import (
    ROW_RETENTION_GRACE_DAYS,
    read_row_retention_run_record,
    run_retention_pass,
)
from storage.sqlite_connection import connect_sqlite
from tests.telemetry_support import (
    RunningTelemetryCollector,
    run_telemetry_command,
    run_telemetry_retention,
)


def _event(
    event_id: str,
    *,
    now: datetime,
    days_ago: int,
    sequence: int = 1,
    summary: str = "step done",
    details: dict[str, object] | None = None,
) -> TaskActivityEvent:
    return TaskActivityEvent(
        activity_event_id=event_id,
        created_at=(now - timedelta(days=days_ago)).isoformat(),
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


def _make_instance(tmp_path: Path, *, days: int = 45) -> GatewayInstanceConfig:
    config = GatewayInstanceConfig.create(
        instance_name="collector-retention-test",
        instance_root=str(tmp_path / "instance"),
        team_id="team_act",
        timezone="UTC",
    )
    config.activity_collector.storage.sqlite.path = str(
        tmp_path / "instance" / "activity.db"
    )
    config.retention.activity_events_days = days
    return config


@pytest.mark.asyncio
async def test_activity_collector_stops_writing_duplicate_full_event_json_and_reads_legacy_and_new_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ACTIVITY_COLLECTOR_USER_TOKEN", "tok_user_1234567890")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_ADMIN_TOKEN", "tok_admin_1234567890")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_INGEST_TOKEN", "tok_ingest_1234567890")
    config = _make_instance(tmp_path)
    db_path = Path(str(config.activity_collector.storage.sqlite.path))
    now = datetime.now(timezone.utc)
    new_event = _event("evt_new", now=now, days_ago=1, sequence=2)
    legacy_event = _event(
        "evt_legacy", now=now, days_ago=2, sequence=1, summary="legacy summary"
    )

    # Pre-seed an exact 0.10-style activity_events table with a legacy row carrying full_event_json.
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with connect_sqlite(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE activity_events (
                activity_event_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                sequence INTEGER NOT NULL,
                team_id TEXT,
                manager_agent_id TEXT,
                manager_name TEXT,
                top_level_task_id TEXT,
                task_id TEXT,
                parent_task_id TEXT,
                objective_id TEXT,
                objective_title TEXT,
                correlation_id TEXT,
                conversation_id TEXT,
                session_key TEXT,
                agent_id TEXT,
                agent_name TEXT,
                named_agent_type TEXT,
                activity_type TEXT NOT NULL,
                stage TEXT NOT NULL,
                summary TEXT NOT NULL,
                detail TEXT,
                user_visible INTEGER NOT NULL,
                trace_id TEXT,
                span_id TEXT,
                details_json TEXT NOT NULL,
                full_event_json TEXT NOT NULL
            )
            """
        )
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
                "stale summary column",
                1,
                "{}",
                legacy_event.model_dump_json(),
            ),
        )
        conn.commit()

    async with RunningTelemetryCollector(config) as collector:
        client = collector.client
        assert client is not None
        resp = await client.post(
            "/api/activity/events",
            headers={"Authorization": "Bearer tok_ingest_1234567890"},
            json=new_event.model_dump(mode="json"),
        )
        assert resp.status == 202

        with connect_sqlite(str(db_path)) as conn:
            raw_full = conn.execute(
                "SELECT full_event_json FROM activity_events WHERE activity_event_id = 'evt_new'"
            ).fetchone()[0]
            assert raw_full == ""

        admin_resp = await client.get(
            "/api/admin/activity",
            headers={"Authorization": "Bearer tok_admin_1234567890"},
        )
        assert admin_resp.status == 200
        items = (await admin_resp.json())["activity"]
        assert len(items) == 2
        summaries = [item["summary"] for item in items]
        assert summaries == ["legacy summary", "step done"]
        assert items[0]["details"] == {"step": 2, "nested": {"ok": True}}
        assert items[1]["details"] == {"step": 2, "nested": {"ok": True}}


@pytest.mark.asyncio
async def test_activity_collector_service_retention_respects_grace_prunes_after_45d_and_stops_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ACTIVITY_COLLECTOR_USER_TOKEN", "tok_user_1234567890")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_ADMIN_TOKEN", "tok_admin_1234567890")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_INGEST_TOKEN", "tok_ingest_1234567890")
    config = _make_instance(tmp_path, days=45)
    db_path = Path(str(config.activity_collector.storage.sqlite.path))
    mgr_record = config.layout.row_retention_record_path("manager")
    col_record = config.layout.row_retention_record_path("activity_collector")
    now = datetime.now(timezone.utc)

    # Seed 2 expired (>45d) rows and 1 recent (10d) row via the real collector.
    async with RunningTelemetryCollector(config) as collector:
        client = collector.client
        assert client is not None
        r = await client.post(
            "/api/activity/batch",
            headers={"Authorization": "Bearer tok_ingest_1234567890"},
            json={
                "events": [
                    _event("evt_old_1", now=now, days_ago=60, sequence=1).model_dump(
                        mode="json"
                    ),
                    _event("evt_old_2", now=now, days_ago=50, sequence=2).model_dump(
                        mode="json"
                    ),
                    _event("evt_recent", now=now, days_ago=10, sequence=3).model_dump(
                        mode="json"
                    ),
                ]
            },
        )
        assert r.status == 202

    # Manager starts grace 1 day ago (still inside 3-day grace window -> dry run only).
    run_retention_pass(
        owner=RetentionProcess.MANAGER,
        rules=(),
        handlers={},
        group_days={RetentionSettingGroup.ACTIVITY_EVENTS.value: 45},
        record_path=mgr_record,
        notify_grace=lambda _r: None,
        now=now - timedelta(days=1),
    )

    dry_proc = run_telemetry_retention(config)
    assert dry_proc.returncode == 0, dry_proc.stderr
    dry = json.loads(dry_proc.stdout)
    assert dry["succeeded"] is True
    assert dry["dry_run"] is True
    assert dry["total_rows"] == 2
    with connect_sqlite(str(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM activity_events").fetchone()[0] == 3

    # Rewrite manager grace anchor to >3 days ago -> live prune removes the 2 expired rows.
    mgr_record.unlink()
    run_retention_pass(
        owner=RetentionProcess.MANAGER,
        rules=(),
        handlers={},
        group_days={RetentionSettingGroup.ACTIVITY_EVENTS.value: 45},
        record_path=mgr_record,
        notify_grace=lambda _r: None,
        now=now - timedelta(days=ROW_RETENTION_GRACE_DAYS, minutes=5),
    )

    live_proc = run_telemetry_retention(config)
    assert live_proc.returncode == 0, live_proc.stderr
    live = json.loads(live_proc.stdout)
    assert live["succeeded"] is True
    assert live["dry_run"] is False
    assert live["total_rows"] == 2
    with connect_sqlite(str(db_path)) as conn:
        remaining = [
            row[0]
            for row in conn.execute(
                "SELECT activity_event_id FROM activity_events ORDER BY activity_event_id"
            ).fetchall()
        ]
    assert remaining == ["evt_recent"]
    assert read_row_retention_run_record(col_record)["last_success_at"] is not None

    # Disabled mode (0 days): skips deletion even on 200-day-old data and records success.
    config.retention.activity_events_days = 0
    async with RunningTelemetryCollector(config) as collector:
        client = collector.client
        assert client is not None
        r2 = await client.post(
            "/api/activity/events",
            headers={"Authorization": "Bearer tok_ingest_1234567890"},
            json=_event("evt_ancient", now=now, days_ago=200, sequence=4).model_dump(
                mode="json"
            ),
        )
        assert r2.status == 202

    disabled_proc = run_telemetry_retention(config)
    assert disabled_proc.returncode == 0, disabled_proc.stderr
    disabled = json.loads(disabled_proc.stdout)
    assert disabled["succeeded"] is True
    assert disabled["total_rows"] == 0
    with connect_sqlite(str(db_path)) as conn:
        ids = {
            row[0]
            for row in conn.execute("SELECT activity_event_id FROM activity_events").fetchall()
        }
    assert ids == {"evt_recent", "evt_ancient"}


def test_schema_cli_emits_sqlite_and_postgres_canonical_ddl() -> None:
    sqlite_proc = run_telemetry_command(["schema", "--dialect", "sqlite"])
    assert sqlite_proc.returncode == 0, sqlite_proc.stderr
    assert "CREATE TABLE IF NOT EXISTS activity_events" in sqlite_proc.stdout
    assert "CREATE TABLE IF NOT EXISTS telemetry_turns" in sqlite_proc.stdout
    assert "CREATE TABLE IF NOT EXISTS telemetry_actions" in sqlite_proc.stdout
    assert "CREATE TABLE IF NOT EXISTS telemetry_spans" in sqlite_proc.stdout

    pg_proc = run_telemetry_command(["schema", "--dialect", "postgres"])
    assert pg_proc.returncode == 0, pg_proc.stderr
    assert "CREATE TABLE IF NOT EXISTS activity_events" in pg_proc.stdout
    assert "ingest_seq BIGINT" in pg_proc.stdout


def test_f13_collector_runtime_manifest_uses_instance_layout_retention_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F13: ActivityCollectorRuntimeManifestV1 carries InstanceLayout retention paths without hardcoded names."""
    monkeypatch.setenv("ACTIVITY_COLLECTOR_USER_TOKEN", "user-tok-test")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_ADMIN_TOKEN", "admin-tok-test")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_INGEST_TOKEN", "ingest-tok-test")
    instance = GatewayInstanceConfig.create(
        instance_name="collector-layout-test",
        instance_root=str(tmp_path / "instance"),
        team_id="team_act",
        timezone="UTC",
    )

    manifest = render_activity_collector_runtime_manifest(instance)
    assert manifest.retention_record_path == str(
        instance.layout.row_retention_record_path("activity_collector")
    )
    assert manifest.retention_grace_state_path == str(
        instance.layout.row_retention_record_path("manager")
    )
    assert manifest.state_dir == str(instance.layout.state_dir)
    assert manifest.activity_events_days == int(instance.retention.activity_events_days)


def test_python_retention_rules_and_upgrade_fixture_match_rust_collector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C09 & C13: storage/retention_rules.py matches Rust ua-telemetry 1-to-1 and upgrade fixture captures its DDL."""
    from scripts.upgrade_schema_fixture import (
        build as build_fixture_db,
        capture_telemetry_schema,
        read_statements,
        tables as inspect_fixture_tables,
    )
    from storage.retention_rules import (
        DEFAULT_ACTIVITY_EVENTS_DAYS,
        RetentionProcess,
        RetentionSettingGroup,
        rules_for_owner,
    )

    py_rules = rules_for_owner(RetentionProcess.ACTIVITY_COLLECTOR)
    py_rule_ids = [rule.rule_id for rule in py_rules]
    assert py_rule_ids == [
        "activity_events",
        "telemetry_turns",
        "telemetry_actions",
        "telemetry_spans",
    ]
    for rule in py_rules:
        assert rule.table == rule.rule_id
        assert rule.timestamp_column == "created_at"
        assert rule.setting_group is RetentionSettingGroup.ACTIVITY_EVENTS
        assert rule.default_days == DEFAULT_ACTIVITY_EVENTS_DAYS

    # Run ua-telemetry retention run (dry-run) and verify it reports the exact same 4 rule IDs.
    monkeypatch.setenv("ACTIVITY_COLLECTOR_USER_TOKEN", "tok_user_1234567890")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_ADMIN_TOKEN", "tok_admin_1234567890")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_INGEST_TOKEN", "tok_ingest_1234567890")
    config = _make_instance(tmp_path, days=45)
    proc = run_telemetry_retention(config, dry_run=True)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    rust_rule_ids = [r["rule_id"] for r in result["outcomes"]]
    assert rust_rule_ids == py_rule_ids

    # Verify scripts/upgrade_schema_fixture.py capture-telemetry parses cleanly into SQLite tables
    # AND appends to an existing Python capture file without overwriting its statements (C120).
    cap_path = tmp_path / "telemetry_capture.sql"
    assert capture_telemetry_schema(cap_path, dialect="sqlite") == 0
    stmts = read_statements(cap_path)
    conn = build_fixture_db(stmts)
    try:
        found = set(inspect_fixture_tables(conn).keys())
        assert {
            "activity_events",
            "telemetry_seq",
            "telemetry_turns",
            "telemetry_actions",
            "telemetry_spans",
            "telemetry_scopes",
        } <= found
    finally:
        conn.close()

    existing_cap = tmp_path / "existing_capture.sql"
    existing_cap.write_text(
        "-- release: 0.10.0\nCREATE TABLE IF NOT EXISTS python_side_table (id TEXT PRIMARY KEY);\n",
        encoding="utf-8",
    )
    assert capture_telemetry_schema(existing_cap, dialect="sqlite") == 0
    combined = read_statements(existing_cap)
    assert any("python_side_table" in s for s in combined)
    assert any("telemetry_turns" in s for s in combined)
    # Re-running capture-telemetry on the same file does not duplicate statements.
    before_len = len(combined)
    assert capture_telemetry_schema(existing_cap, dialect="sqlite") == 0
    assert len(read_statements(existing_cap)) == before_len


def test_f11_retention_run_with_manifest_does_not_require_http_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F11: `ua-telemetry retention run --manifest` works with all HTTP bearer tokens unset."""
    for env_key in (
        "ACTIVITY_COLLECTOR_USER_TOKEN",
        "ACTIVITY_COLLECTOR_USER_TOKEN_FILE",
        "ACTIVITY_COLLECTOR_ADMIN_TOKEN",
        "ACTIVITY_COLLECTOR_ADMIN_TOKEN_FILE",
        "ACTIVITY_COLLECTOR_INGEST_TOKEN",
        "ACTIVITY_COLLECTOR_INGEST_TOKEN_FILE",
        "ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN",
        "ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN_FILE",
    ):
        monkeypatch.delenv(env_key, raising=False)

    config = _make_instance(tmp_path, days=45)
    proc = run_telemetry_retention(config, dry_run=True)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result["succeeded"] is True
    assert result["dry_run"] is True
    # F5: --dry-run must also NOT create/overwrite retention_run_activity_collector.json
    assert not config.layout.row_retention_record_path("activity_collector").exists()

"""Tests for the shared declarative retention engine, 3-day grace window, and Status findings (D1)."""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from runtime_settings.instance_config import GatewayInstanceConfig
from assistant_gateway.status_page import StatusPage, row_retention_findings_from_records
from custom_messages.contracts.status_v1 import StatusSeverity
from storage.config import SqliteStorageSettings, StorageSettings
from storage.postgres_connection import (
    ACCESS_STORE_WRITE_LOCK_KEY,
    DELEGATED_TASKS_WRITE_LOCK_KEY,
    KNOWLEDGE_WRITE_LOCK_KEY,
)
from storage.retention_rules import (
    RETENTION_RULES,
    RetentionProcess,
    RetentionRule,
    RetentionSettingGroup,
    rule_by_id,
    rules_for_owner,
)
from storage.retention_runner import (
    ROW_RETENTION_GRACE_DAYS,
    RetentionRuleContext,
    RetentionRuleOutcome,
    ensure_row_retention_run_record,
    grace_notice,
    read_row_retention_run_record,
    run_batched_sql_delete,
    run_retention_pass,
)
from storage.sqlite_connection import connect_sqlite


def _make_sample_db(db_path: Path, *, rows: int = 25, days_old: int = 120) -> StorageSettings:
    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    old_ts = (now - timedelta(days=days_old)).isoformat()
    fresh_ts = (now - timedelta(days=2)).isoformat()
    with connect_sqlite(str(db_path)) as conn:
        conn.execute(
            "CREATE TABLE sample_events (event_id TEXT PRIMARY KEY, recorded_at TEXT NOT NULL, body TEXT NOT NULL)"
        )
        for idx in range(rows):
            conn.execute(
                "INSERT INTO sample_events(event_id, recorded_at, body) VALUES (?, ?, ?)",
                (f"old_{idx:04d}", old_ts, "x" * 2048),
            )
        conn.execute(
            "INSERT INTO sample_events(event_id, recorded_at, body) VALUES (?, ?, ?)",
            ("fresh_1", fresh_ts, "keep"),
        )
        conn.commit()
    return StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))


def _sample_rule(
    *,
    rule_id: str = "sample_rule",
    table: str = "sample_events",
    owner: RetentionProcess = RetentionProcess.MANAGER,
    setting_group: RetentionSettingGroup = RetentionSettingGroup.AUDIT_AND_ACCESS,
    default_days: int = 90,
    batch_size: int = 10,
) -> RetentionRule:
    return RetentionRule(
        rule_id=rule_id,
        table=table,
        owner=owner,
        timestamp_column="recorded_at",
        eligibility="older than cutoff",
        setting_group=setting_group,
        default_days=default_days,
        batch_size=batch_size,
    )


def _sample_handler(settings: StorageSettings):
    def _handle(ctx: RetentionRuleContext) -> RetentionRuleOutcome:
        return run_batched_sql_delete(
            settings,
            ctx=ctx,
            pk_columns=("event_id",),
            where_sql="recorded_at < ?",
            params=(ctx.cutoff_iso,),
        )

    return _handle


def test_declarative_rule_catalog_has_unique_ids_single_table_owners_and_advisory_locks():
    ids = [rule.rule_id for rule in RETENTION_RULES]
    assert len(ids) == len(set(ids))

    table_owners: dict[str, set[RetentionProcess]] = {}
    for rule in RETENTION_RULES:
        table_owners.setdefault(rule.table, set()).add(rule.owner)
    assert all(len(owners) == 1 for owners in table_owners.values()), (
        f"Every table must belong to exactly one owning process: {table_owners}"
    )

    assert rule_by_id("access_events_allowed").postgres_write_lock_key == ACCESS_STORE_WRITE_LOCK_KEY
    assert rule_by_id("access_requests_decided").postgres_write_lock_key == ACCESS_STORE_WRITE_LOCK_KEY
    assert rule_by_id("knowledge_write_events").postgres_write_lock_key == KNOWLEDGE_WRITE_LOCK_KEY
    assert rule_by_id("delegated_tasks").postgres_write_lock_key == DELEGATED_TASKS_WRITE_LOCK_KEY
    assert len(rules_for_owner(RetentionProcess.MANAGER)) >= 15
    assert len(rules_for_owner(RetentionProcess.GATEWAY)) == 9
    assert len(rules_for_owner(RetentionProcess.ACTIVITY_COLLECTOR)) == 4
    assert len(rules_for_owner(RetentionProcess.ADAPTER_CLIENT)) == 2


def test_three_day_dry_run_failed_notice_retry_and_reactivation_after_zero(tmp_path, caplog):
    db_path = tmp_path / "manager.db"
    settings = _make_sample_db(db_path, rows=20, days_old=120)
    record_path = tmp_path / "state" / "retention_run_manager.json"
    rule = _sample_rule(batch_size=7)
    t0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)

    # 1. If silent Inbox notice fails, active_since is NOT persisted and 0 rows are deleted.
    def failing_notify(_result):
        raise RuntimeError("inbox unavailable")

    with pytest.raises(RuntimeError, match="inbox unavailable"):
        run_retention_pass(
            owner=RetentionProcess.MANAGER,
            rules=(rule,),
            handlers={rule.rule_id: _sample_handler(settings)},
            group_days={RetentionSettingGroup.AUDIT_AND_ACCESS.value: 90},
            record_path=record_path,
            notify_grace=failing_notify,
            sqlite_db_path=str(db_path),
            now=t0,
        )
    assert not record_path.exists(), "failed notice must not burn the 3-day grace window"
    with connect_sqlite(str(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sample_events").fetchone()[0] == 21

    # 2. First successful pass starts the 3-day dry run, emits one notice, and deletes nothing.
    notices: list[tuple[str, str, str]] = []
    first = run_retention_pass(
        owner=RetentionProcess.MANAGER,
        rules=(rule,),
        handlers={rule.rule_id: _sample_handler(settings)},
        group_days={RetentionSettingGroup.AUDIT_AND_ACCESS.value: 90},
        record_path=record_path,
        notify_grace=lambda res: notices.append(grace_notice(res)),
        sqlite_db_path=str(db_path),
        now=t0,
    )
    assert first.dry_run is True
    assert first.total_rows == 20
    assert len(notices) == 1
    first_notice_id = notices[0][0]
    with connect_sqlite(str(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sample_events").fetchone()[0] == 21

    # 3. Day 2 (still within 3 days): stays dry-run and does not emit a second notice.
    day2 = run_retention_pass(
        owner=RetentionProcess.MANAGER,
        rules=(rule,),
        handlers={rule.rule_id: _sample_handler(settings)},
        group_days={RetentionSettingGroup.AUDIT_AND_ACCESS.value: 90},
        record_path=record_path,
        notify_grace=lambda res: notices.append(grace_notice(res)),
        sqlite_db_path=str(db_path),
        now=t0 + timedelta(days=ROW_RETENTION_GRACE_DAYS - 1),
    )
    assert day2.dry_run is True
    assert len(notices) == 1
    with connect_sqlite(str(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sample_events").fetchone()[0] == 21

    # 4. After 3 full days: deletes expired rows in batches, emits structured log, keeps fresh row.
    with caplog.at_level(logging.INFO, logger="storage.retention_runner"):
        day3 = run_retention_pass(
            owner=RetentionProcess.MANAGER,
            rules=(rule,),
            handlers={rule.rule_id: _sample_handler(settings)},
            group_days={RetentionSettingGroup.AUDIT_AND_ACCESS.value: 90},
            record_path=record_path,
            notify_grace=lambda res: notices.append(grace_notice(res)),
            sqlite_db_path=str(db_path),
            now=t0 + timedelta(days=ROW_RETENTION_GRACE_DAYS, seconds=1),
        )
    assert day3.dry_run is False
    assert day3.total_rows == 20
    assert "event=store_retention_pruned" in caplog.text
    assert "table=sample_events" in caplog.text
    assert "dry_run=false" in caplog.text
    with connect_sqlite(str(db_path)) as conn:
        remaining = [r[0] for r in conn.execute("SELECT event_id FROM sample_events").fetchall()]
        assert remaining == ["fresh_1"]

    # 5. Disabling the group (0) forgets its grace anchor; re-enabling emits a fresh notice with a new notice_id.
    t_disabled = t0 + timedelta(days=5)
    ensure_row_retention_run_record(
        record_path,
        owner=RetentionProcess.MANAGER,
        group_days={RetentionSettingGroup.AUDIT_AND_ACCESS.value: 0},
        now=t_disabled,
    )
    assert RetentionSettingGroup.AUDIT_AND_ACCESS.value not in (
        read_row_retention_run_record(record_path).get("group_active_since") or {}
    )
    t_reenabled = t0 + timedelta(days=6)
    reactivated = run_retention_pass(
        owner=RetentionProcess.MANAGER,
        rules=(rule,),
        handlers={rule.rule_id: _sample_handler(settings)},
        group_days={RetentionSettingGroup.AUDIT_AND_ACCESS.value: 30},
        record_path=record_path,
        notify_grace=lambda res: notices.append(grace_notice(res)),
        now=t_reenabled,
    )
    assert reactivated.dry_run is True
    assert len(notices) == 2
    assert notices[1][0] != first_notice_id, "re-enabling after 0 must generate a distinct notice_id"


def test_gateway_and_activity_collector_read_manager_grace_readonly_without_races(tmp_path):
    gw_db = tmp_path / "gateway.db"
    gw_settings = _make_sample_db(gw_db, rows=12, days_old=120)
    state_dir = tmp_path / "state"
    manager_record = state_dir / "retention_run_manager.json"
    gateway_record = state_dir / "retention_run_gateway.json"
    gw_rule = _sample_rule(
        rule_id="gw_events",
        owner=RetentionProcess.GATEWAY,
        setting_group=RetentionSettingGroup.AUDIT_AND_ACCESS,
    )
    t0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)

    # Before manager has written its grace anchor, gateway fails safe to count-only dry run.
    before_mgr = run_retention_pass(
        owner=RetentionProcess.GATEWAY,
        rules=(gw_rule,),
        handlers={gw_rule.rule_id: _sample_handler(gw_settings)},
        group_days={RetentionSettingGroup.AUDIT_AND_ACCESS.value: 90},
        record_path=gateway_record,
        grace_state_path=manager_record,
        now=t0,
    )
    assert before_mgr.dry_run is True
    assert before_mgr.total_rows == 12
    assert not manager_record.exists(), "gateway must never write manager's run record"
    assert gateway_record.exists()

    # Manager starts the 3-day grace window at t0.
    run_retention_pass(
        owner=RetentionProcess.MANAGER,
        rules=(),
        handlers={},
        group_days={RetentionSettingGroup.AUDIT_AND_ACCESS.value: 90},
        record_path=manager_record,
        notify_grace=lambda _res: None,
        now=t0,
    )

    # At day 1, gateway stays in dry run.
    day1 = run_retention_pass(
        owner=RetentionProcess.GATEWAY,
        rules=(gw_rule,),
        handlers={gw_rule.rule_id: _sample_handler(gw_settings)},
        group_days={RetentionSettingGroup.AUDIT_AND_ACCESS.value: 90},
        record_path=gateway_record,
        grace_state_path=manager_record,
        now=t0 + timedelta(days=1),
    )
    assert day1.dry_run is True
    with connect_sqlite(str(gw_db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sample_events").fetchone()[0] == 13

    # After 3 full days, gateway prunes expired rows and keeps the fresh row.
    day3 = run_retention_pass(
        owner=RetentionProcess.GATEWAY,
        rules=(gw_rule,),
        handlers={gw_rule.rule_id: _sample_handler(gw_settings)},
        group_days={RetentionSettingGroup.AUDIT_AND_ACCESS.value: 90},
        record_path=gateway_record,
        grace_state_path=manager_record,
        now=t0 + timedelta(days=ROW_RETENTION_GRACE_DAYS, seconds=1),
    )
    assert day3.dry_run is False
    assert day3.total_rows == 12
    with connect_sqlite(str(gw_db)) as conn:
        assert [r[0] for r in conn.execute("SELECT event_id FROM sample_events").fetchall()] == ["fresh_1"]


def test_missing_table_noop_failure_isolation_and_time_budget_continuation(tmp_path, caplog):
    db_path = tmp_path / "budget.db"
    settings = _make_sample_db(db_path, rows=30, days_old=120)
    missing_rule = _sample_rule(rule_id="missing_table_rule", table="never_created_table")
    failing_rule = _sample_rule(rule_id="broken_rule", table="broken_table")
    budget_rule = _sample_rule(rule_id="budget_rule", table="sample_events", batch_size=5)

    def broken_handler(_ctx):
        raise sqlite3.OperationalError("simulated failure")

    # Time budget of 0 seconds runs at most 1 batch (5 rows) and marks more_remaining=True.
    t0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    record_path = tmp_path / "state" / "retention_run_manager.json"
    with caplog.at_level(logging.WARNING, logger="storage.retention_runner"):
        result = run_retention_pass(
            owner=RetentionProcess.MANAGER,
            rules=(missing_rule, failing_rule, budget_rule),
            handlers={
                missing_rule.rule_id: _sample_handler(settings),
                failing_rule.rule_id: broken_handler,
                budget_rule.rule_id: _sample_handler(settings),
            },
            group_days={RetentionSettingGroup.AUDIT_AND_ACCESS.value: 90},
            record_path=record_path,
            dry_run_override=False,
            time_budget_seconds=0.0,
            now=t0,
        )
    by_id = {item.rule_id: item for item in result.outcomes}
    assert by_id["missing_table_rule"].failed is False and by_id["missing_table_rule"].rows == 0
    assert by_id["broken_rule"].failed is True
    assert "event=store_retention_failed" in caplog.text
    assert by_id["budget_rule"].failed is False
    assert by_id["budget_rule"].rows == 5
    assert by_id["budget_rule"].more_remaining is True
    assert result.succeeded is False
    # Failed pass must not advance last_success_at.
    saved = read_row_retention_run_record(record_path)
    assert saved["last_success_at"] is None


@pytest.mark.asyncio
async def test_status_page_reports_per_process_staleness_disabled_collector_skip_and_grace_note(tmp_path):
    config = GatewayInstanceConfig.create(
        instance_name="status-retention-test",
        instance_root=str(tmp_path / "instance"),
        team_id="team_test",
        timezone="UTC",
    )
    t0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    stale_now = t0 + timedelta(days=3)

    # All three processes started recording 3 days ago with no successful pass yet.
    for process in (RetentionProcess.MANAGER, RetentionProcess.GATEWAY, RetentionProcess.ACTIVITY_COLLECTOR):
        ensure_row_retention_run_record(
            config.layout.row_retention_record_path(process.value),
            owner=process,
            now=t0,
        )

    page = StatusPage(
        config=config,
        model_key_status=lambda: _async_return({"endpoints": []}),
        send_notice_once=lambda _notice: True,
        now=lambda: stale_now,
    )
    findings = page._row_retention_findings()
    ids = {item.finding_id for item in findings}
    assert ids == {
        "row_retention_overdue:manager",
        "row_retention_overdue:gateway",
        "row_retention_overdue:activity_collector",
    }
    assert all(item.severity is StatusSeverity.WARNING for item in findings)

    # When activity_events_days == 0, activity_collector overdue warning is suppressed (C07).
    records = {
        p.value: read_row_retention_run_record(config.layout.row_retention_record_path(p.value))
        for p in (RetentionProcess.MANAGER, RetentionProcess.GATEWAY, RetentionProcess.ACTIVITY_COLLECTOR)
    }
    disabled_collector_findings = row_retention_findings_from_records(
        records,
        now=stale_now.timestamp(),
        activity_events_days=0,
    )
    assert {item.finding_id for item in disabled_collector_findings} == {
        "row_retention_overdue:manager",
        "row_retention_overdue:gateway",
    }

    # During an active 3-day dry run, Status shows a NOTE aggregating counts and no overdue findings.
    db_path = tmp_path / "mgr.db"
    settings = _make_sample_db(db_path, rows=15, days_old=120)
    rule = _sample_rule()
    run_retention_pass(
        owner=RetentionProcess.MANAGER,
        rules=(rule,),
        handlers={rule.rule_id: _sample_handler(settings)},
        group_days={RetentionSettingGroup.AUDIT_AND_ACCESS.value: 90},
        record_path=config.layout.row_retention_record_path("manager"),
        notify_grace=lambda _res: None,
        now=stale_now,
    )
    run_retention_pass(
        owner=RetentionProcess.GATEWAY,
        rules=(),
        handlers={},
        group_days={},
        record_path=config.layout.row_retention_record_path("gateway"),
        grace_state_path=config.layout.row_retention_record_path("manager"),
        now=stale_now,
    )
    run_retention_pass(
        owner=RetentionProcess.ACTIVITY_COLLECTOR,
        rules=(),
        handlers={},
        group_days={},
        record_path=config.layout.row_retention_record_path("activity_collector"),
        grace_state_path=config.layout.row_retention_record_path("manager"),
        now=stale_now,
    )
    grace_findings = page._row_retention_findings()
    assert len(grace_findings) == 1
    assert grace_findings[0].finding_id == "row_retention_grace_period"
    assert grace_findings[0].severity is StatusSeverity.NOTE
    assert "15 database rows" in grace_findings[0].summary


def test_ensure_row_retention_run_record_clears_stale_grace_when_group_disabled_mid_grace(tmp_path):
    """C11: setting a group back to 0 during an active grace window clears stale countdown fields."""
    db_path = tmp_path / "c11.db"
    settings = _make_sample_db(db_path, rows=8, days_old=120)
    rule = _sample_rule()
    record_path = tmp_path / "state" / "retention_run_manager.json"
    t0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    all_disabled = {
        RetentionSettingGroup.QUIET_SCHEDULED_RUNS.value: 0,
        RetentionSettingGroup.AUDIT_AND_ACCESS.value: 0,
        RetentionSettingGroup.ACTIVITY_EVENTS.value: 0,
        RetentionSettingGroup.EXECUTION_RECORDS.value: 0,
    }

    # Initial pass at t0 with configurable groups disabled (internal_bookkeeping anchors at t0).
    run_retention_pass(
        owner=RetentionProcess.MANAGER,
        rules=(rule,),
        handlers={rule.rule_id: _sample_handler(settings)},
        group_days=all_disabled,
        record_path=record_path,
        notify_grace=lambda _res: None,
        now=t0,
    )

    # Day 4: internal_bookkeeping is past grace; operator turns audit_and_access on, starting a 3-day grace.
    t4 = t0 + timedelta(days=4)
    reactivated = run_retention_pass(
        owner=RetentionProcess.MANAGER,
        rules=(rule,),
        handlers={rule.rule_id: _sample_handler(settings)},
        group_days={**all_disabled, RetentionSettingGroup.AUDIT_AND_ACCESS.value: 90},
        record_path=record_path,
        notify_grace=lambda _res: None,
        now=t4,
    )
    assert reactivated.dry_run is True
    after_reactivate = read_row_retention_run_record(record_path)
    assert after_reactivate["dry_run"] is True
    assert list(after_reactivate["group_deletes_from"]) == [RetentionSettingGroup.AUDIT_AND_ACCESS.value]

    # Operator sets audit_and_access back to 0 mid-grace and restarts before the next pass.
    updated = ensure_row_retention_run_record(
        record_path,
        owner=RetentionProcess.MANAGER,
        group_days=all_disabled,
        now=t4 + timedelta(hours=2),
    )
    assert RetentionSettingGroup.AUDIT_AND_ACCESS.value not in updated["group_active_since"]
    assert updated["group_deletes_from"] == {}
    assert updated["deletes_from"] is None
    assert updated["dry_run"] is False
    # Status page must not display a stale grace-period note.
    findings = row_retention_findings_from_records(
        {"manager": updated},
        now=(t4 + timedelta(hours=3)).timestamp(),
    )
    assert findings == []


def test_f9_status_skips_disabled_activity_collector_overdue_and_dry_run() -> None:
    """F9: disabling activity_collector suppresses both overdue warnings and stale dry-run aggregation."""
    t0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    stale_activity_record = {
        "owner": "activity_collector",
        "started_at": (t0 - timedelta(days=5)).isoformat(),
        "last_success_at": (t0 - timedelta(days=4)).isoformat(),
        "dry_run": True,
        "deletes_from": (t0 + timedelta(days=1)).isoformat(),
        "rules": {"activity_events": {"dry_run": True, "skipped": False, "rows": 42, "total_rows": 42}},
    }
    when_enabled = row_retention_findings_from_records(
        {"activity_collector": stale_activity_record},
        now=t0.timestamp(),
        activity_events_days=45,
        activity_collector_enabled=True,
    )
    assert {f.finding_id for f in when_enabled} == {
        "row_retention_overdue:activity_collector",
        "row_retention_grace_period",
    }
    when_disabled = row_retention_findings_from_records(
        {"activity_collector": stale_activity_record},
        now=t0.timestamp(),
        activity_events_days=45,
        activity_collector_enabled=False,
    )
    assert when_disabled == []


def test_f10_status_grace_note_handles_missing_deletes_from_and_partial_reactivation() -> None:
    """F10: grammatical first-boot grace note and accurate partial re-activation copy."""
    t0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)

    # Case 1: fresh boot before manager records deletes_from (gateway ran first with deletes_from=None).
    gateway_before_manager = {
        "owner": "gateway",
        "started_at": t0.isoformat(),
        "last_success_at": t0.isoformat(),
        "dry_run": True,
        "deletes_from": None,
        "rules": {"gateway_user_events": {"dry_run": True, "skipped": False, "rows": 12, "total_rows": 12}},
    }
    first_boot = row_retention_findings_from_records(
        {"gateway": gateway_before_manager},
        now=(t0 + timedelta(minutes=5)).timestamp(),
    )
    assert len(first_boot) == 1
    assert first_boot[0].title == "Expired database records are in their 3-day dry run"
    assert "from after the 3-day grace window" not in first_boot[0].title
    assert "3 days after the first maintenance pass records the grace window" in first_boot[0].summary

    # Case 2: partial re-activation (audit_and_access in dry run while quiet_scheduled_runs is actively pruning).
    manager_partial = {
        "owner": "manager",
        "started_at": t0.isoformat(),
        "last_success_at": t0.isoformat(),
        "dry_run": True,
        "deletes_from": (t0 + timedelta(days=3)).isoformat(),
        "rules": {
            "quiet_scheduled_runs": {"dry_run": False, "skipped": False, "rows": 5, "total_rows": 5},
            "access_events_audit": {"dry_run": True, "skipped": False, "rows": 19, "total_rows": 19},
        },
    }
    partial = row_retention_findings_from_records(
        {"manager": manager_partial},
        now=(t0 + timedelta(minutes=5)).timestamp(),
    )
    assert len(partial) == 1
    assert partial[0].title.startswith("Newly enabled database retention groups will prune from ")
    assert "while other enabled groups continue pruning normally" in partial[0].summary
    assert "Nothing is deleted until" not in partial[0].summary


def test_f11_grace_notice_explains_external_service_counts_when_reenabling_non_manager_groups(tmp_path) -> None:
    """F11: re-enabling activity_events or audit_and_access does not falsely say 0 expired records."""
    from storage.retention_runner import RetentionPassResult, grace_notice

    t0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc).timestamp()
    deletes = t0 + 3 * 86_400

    # Re-enabling activity_events alone: manager has 0 outcomes in that group.
    act_result = RetentionPassResult(
        owner=RetentionProcess.MANAGER,
        dry_run=True,
        active_since=t0,
        deletes_from=deletes,
        newly_activated_groups=(RetentionSettingGroup.ACTIVITY_EVENTS.value,),
        group_active_since={RetentionSettingGroup.ACTIVITY_EVENTS.value: t0},
        group_deletes_from={RetentionSettingGroup.ACTIVITY_EVENTS.value: deletes},
    )
    _nid, _title, summary = grace_notice(act_result)
    assert "0 expired records found on this first dry run" not in summary
    assert "activity collector" in summary
    assert "Status page" in summary

    # Re-enabling audit_and_access spans manager + gateway: mentions gateway counts on Status.
    audit_result = RetentionPassResult(
        owner=RetentionProcess.MANAGER,
        dry_run=True,
        active_since=t0,
        deletes_from=deletes,
        newly_activated_groups=(RetentionSettingGroup.AUDIT_AND_ACCESS.value,),
        group_active_since={RetentionSettingGroup.AUDIT_AND_ACCESS.value: t0},
        group_deletes_from={RetentionSettingGroup.AUDIT_AND_ACCESS.value: deletes},
    )
    _nid2, _title2, summary2 = grace_notice(audit_result)
    assert "gateway" in summary2
    assert "Status page" in summary2


async def _async_return(value):
    return value

"""Shared batched, time-budgeted database row-retention runner and grace tracker.

All four database owners (manager, gateway, activity collector, and adapter
client ledger) execute their declarative rules from ``storage.retention_rules``
through this module. Key properties:

- **Isolated rules**: each rule runs inside its own ``try/except``; a failure
  emits ``event=store_retention_failed`` and never skips remaining rules.
- **Bounded batches & time budget**: deletes run in small transactions (500 to
  1000 rows) under a per-pass time budget so first post-upgrade backlogs spread
  across passes without holding SQLite write locks.
- **SQLite + PostgreSQL compatible**: shared dialect-aware ``table_exists()``
  treats lazily-uncreated tables as clean 0-row no-ops, and PostgreSQL writes
  acquire the rule's repository advisory lock key through ``conn.begin_write()``.
- **Race-free per-process run records & 3-day grace window**: each monitored
  process writes only its own ``state/retention_run_<process>.json`` atomically.
  Manager owns the grace anchor (``active_since`` and ``group_active_since``),
  persisted only *after* its silent administrator Inbox notice succeeds; gateway
  and activity collector read manager's record read-only and fail safe to
  count-only dry runs until 3 full days after activation have elapsed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ua_kernel.storage_backends import STORAGE_BACKEND_POSTGRES
from storage.config import StorageSettings
from storage.postgres_connection import connect_postgres
from storage.retention_rules import (
    CONFIGURABLE_RETENTION_GROUPS,
    RETENTION_RULES,
    RetentionProcess,
    RetentionRule,
    RetentionSettingGroup,
)
from storage.sql_dialect import POSTGRES, SQLITE, SqlDialect
from storage.sqlite_connection import (
    DEFAULT_INCREMENTAL_VACUUM_PAGES,
    connect_sqlite,
    incremental_vacuum_sqlite,
)

logger = logging.getLogger(__name__)

SECONDS_PER_DAY = 86_400
# Owner's decision #11 (2026-12-01): 3-day count-only dry run on first
# activation or re-activation after 0, with one silent admin Inbox notice.
ROW_RETENTION_GRACE_DAYS = 3
RUN_RECORD_VERSION = 1
# Status page warns when a process has not had a successful pass for >2 days.
RUN_OVERDUE_SECONDS = 2 * SECONDS_PER_DAY
DEFAULT_TIME_BUDGET_SECONDS = 15.0

_GROUP_LABELS: dict[str, str] = {
    RetentionSettingGroup.QUIET_SCHEDULED_RUNS.value: "quiet scheduled runs",
    RetentionSettingGroup.AUDIT_AND_ACCESS.value: "audit and access history",
    RetentionSettingGroup.ACTIVITY_EVENTS.value: "activity events",
    RetentionSettingGroup.EXECUTION_RECORDS.value: "execution records and artifacts",
    RetentionSettingGroup.INTERNAL_BOOKKEEPING.value: "internal bookkeeping records",
}

_PROCESS_LABELS: dict[RetentionProcess, str] = {
    RetentionProcess.MANAGER: "manager",
    RetentionProcess.GATEWAY: "gateway",
    RetentionProcess.ACTIVITY_COLLECTOR: "activity collector",
    RetentionProcess.ADAPTER_CLIENT: "adapter client",
}


@dataclass
class RetentionRuleOutcome:
    """Result of executing one retention rule in a pass."""

    rule_id: str
    table: str
    setting_group: str
    retention_days: int
    rows: int = 0
    dry_run: bool = False
    oldest_kept: str | None = None
    more_remaining: bool = False
    failed: bool = False
    error: str | None = None
    related_rows: dict[str, int] = field(default_factory=dict)
    files_removed: int = 0
    bytes_removed: int = 0
    skipped: bool = False

    @property
    def total_rows(self) -> int:
        return self.rows + sum(self.related_rows.values())


@dataclass
class RetentionPassResult:
    """Aggregated outcome of one process's retention pass."""

    owner: RetentionProcess
    outcomes: list[RetentionRuleOutcome] = field(default_factory=list)
    dry_run: bool = False
    active_since: float | None = None
    deletes_from: float | None = None
    group_active_since: dict[str, float] = field(default_factory=dict)
    group_deletes_from: dict[str, float] = field(default_factory=dict)
    newly_activated_groups: tuple[str, ...] = ()
    duration_seconds: float = 0.0
    vacuum_pages_reclaimed: int = 0
    group_days: dict[str, int] = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return not any(item.failed for item in self.outcomes)

    @property
    def total_rows(self) -> int:
        return sum(item.total_rows for item in self.outcomes)

    @property
    def total_files(self) -> int:
        return sum(item.files_removed for item in self.outcomes)

    @property
    def total_bytes(self) -> int:
        return sum(item.bytes_removed for item in self.outcomes)

    @property
    def any_more_remaining(self) -> bool:
        return any(item.more_remaining for item in self.outcomes)

    def instruction_sentence(self) -> str:
        """One plain summary sentence for InternalImprovementAgent's maintenance instructions."""

        failed_rules = [item.rule_id for item in self.outcomes if item.failed]
        dry_items = [item for item in self.outcomes if item.dry_run and not item.skipped]
        active_items = [item for item in self.outcomes if not item.dry_run and not item.skipped]
        if not dry_items and not active_items:
            return (
                "Database row retention is turned off for all configurable groups, so no database rows were pruned "
                "before this review."
            )
        if self.dry_run and not active_items:
            when = _date_text(self.deletes_from)
            sentence = (
                f"Database row retention is in its {ROW_RETENTION_GRACE_DAYS}-day grace period, so nothing was deleted. "
                f"From {when} it will prune expired rows; today it counted {self.total_rows} database rows"
                + (
                    f" and {self.total_files} unreferenced execution artifacts"
                    if self.total_files
                    else ""
                )
                + ". Administrators were told in the Inbox."
            )
        else:
            deleted_rows = sum(item.total_rows for item in active_items)
            deleted_files = sum(item.files_removed for item in active_items)
            parts = [f"{deleted_rows} expired database rows"]
            if deleted_files:
                parts.append(f"{deleted_files} unreferenced execution artifacts")
            if self.vacuum_pages_reclaimed:
                parts.append(f"reclaimed {self.vacuum_pages_reclaimed} SQLite pages")
            sentence = "Before this review, trusted maintenance pruned " + ", ".join(parts) + "."
            if dry_items:
                dry_rows = sum(item.total_rows for item in dry_items)
                sentence += (
                    f" Newly enabled groups are in their {ROW_RETENTION_GRACE_DAYS}-day dry run "
                    f"({dry_rows} rows counted, not deleted)."
                )
            if self.any_more_remaining:
                sentence += " Older backlog rows remain and will continue pruning on the next maintenance pass."
        if failed_rules:
            sentence += (
                f" Failed retention rules ({', '.join(failed_rules)}; manager log event=store_retention_failed): "
                "report to TeamArchitect."
            )
        return sentence


@dataclass(frozen=True)
class RetentionRuleContext:
    """Runtime context passed to each rule handler during a pass."""

    rule: RetentionRule
    retention_days: int
    cutoff: datetime
    now: datetime
    dry_run: bool
    batch_size: int
    deadline_monotonic: float

    @property
    def cutoff_iso(self) -> str:
        return self.cutoff.isoformat()

    @property
    def now_iso(self) -> str:
        return self.now.isoformat()

    def time_remaining(self) -> float:
        return max(0.0, self.deadline_monotonic - time.monotonic())

    def budget_exhausted(self) -> bool:
        return time.monotonic() >= self.deadline_monotonic


RetentionRuleHandler = Callable[[RetentionRuleContext], RetentionRuleOutcome]


# -- dialect and connection helpers ----------------------------------------------------


def storage_dialect(settings: StorageSettings) -> SqlDialect:
    return POSTGRES if settings.backend == STORAGE_BACKEND_POSTGRES or settings.postgres_dsn else SQLITE


def connect_for_retention(
    settings: StorageSettings,
    *,
    write_lock_key: int | None = None,
    logger_override: logging.Logger | None = None,
) -> Any:
    """Open a SQLite or PostgreSQL connection with the optional repository advisory write-lock key."""

    if storage_dialect(settings) == POSTGRES:
        if not settings.postgres_dsn:
            raise ValueError("PostgreSQL retention requires postgres_dsn.")
        return connect_postgres(settings.postgres_dsn, write_lock_key=write_lock_key)
    if not settings.sqlite_path:
        raise ValueError("SQLite retention requires sqlite_path.")
    return connect_sqlite(
        str(settings.sqlite_path),
        logger=logger_override or logger,
        row_factory=sqlite3.Row,
    )


def table_exists(conn: Any, dialect: SqlDialect, table_name: str) -> bool:
    """Return True when ``table_name`` exists on SQLite or PostgreSQL (current schema)."""

    p = dialect.bind
    if dialect == POSTGRES:
        row = conn.execute(
            f"SELECT 1 FROM information_schema.tables "
            f"WHERE table_schema = current_schema() AND table_name = {p} LIMIT 1",
            (table_name,),
        ).fetchone()
    else:
        row = conn.execute(
            f"SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = {p} LIMIT 1",
            (table_name,),
        ).fetchone()
    return row is not None


def column_exists(conn: Any, dialect: SqlDialect, table_name: str, column_name: str) -> bool:
    """Return True when ``column_name`` exists on ``table_name`` (SQLite or PostgreSQL)."""

    if not table_name.replace("_", "").isalnum():
        raise ValueError(f"Invalid SQL table identifier: {table_name!r}")
    p = dialect.bind
    if dialect == POSTGRES:
        row = conn.execute(
            f"SELECT 1 FROM information_schema.columns "
            f"WHERE table_schema = current_schema() AND table_name = {p} AND column_name = {p} LIMIT 1",
            (table_name, column_name),
        ).fetchone()
        return row is not None
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return any(str(row[1]) == column_name for row in rows)


def run_batched_sql_delete(
    settings: StorageSettings,
    *,
    ctx: RetentionRuleContext,
    pk_columns: Sequence[str],
    where_sql: str,
    params: Sequence[Any],
    oldest_kept_where_sql: str | None = None,
    oldest_kept_params: Sequence[Any] = (),
    order_by_sql: str | None = None,
    before_delete_batch: Callable[[Any, SqlDialect, list[tuple[Any, ...]]], dict[str, int]] | None = None,
) -> RetentionRuleOutcome:
    """Count or batch-delete eligible rows in ``ctx.rule.table`` across SQLite and PostgreSQL.

    Returns a clean 0-row outcome when ``ctx.rule.table`` has not been lazily
    created yet. Deletes run in small ``conn.begin_write()`` transactions under
    ``ctx.deadline_monotonic`` so SQLite writers are never starved and
    PostgreSQL advisory lock keys are respected.
    """

    rule = ctx.rule
    dialect = storage_dialect(settings)
    p = dialect.bind
    table = rule.table
    pk_cols = tuple(pk_columns)
    if not pk_cols:
        raise ValueError("pk_columns must contain at least one primary-key column.")
    pk_select = ", ".join(pk_cols)
    order_clause = order_by_sql or f"{rule.timestamp_column} ASC, {', '.join(f'{c} ASC' for c in pk_cols)}"
    related_totals: dict[str, int] = {}

    oldest_kept: str | None = None
    if ctx.dry_run:
        with connect_for_retention(settings) as conn:
            if not table_exists(conn, dialect, table):
                return RetentionRuleOutcome(
                    rule_id=rule.rule_id,
                    table=table,
                    setting_group=rule.setting_group.value,
                    retention_days=ctx.retention_days,
                    dry_run=True,
                )
            count_row = conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE {where_sql}",
                tuple(params),
            ).fetchone()
            eligible = int(count_row[0] or 0) if count_row else 0
            oldest_kept = _query_oldest_kept(
                conn,
                table=table,
                timestamp_column=rule.timestamp_column,
                where_sql=oldest_kept_where_sql,
                params=oldest_kept_params,
            )
        return RetentionRuleOutcome(
            rule_id=rule.rule_id,
            table=table,
            setting_group=rule.setting_group.value,
            retention_days=ctx.retention_days,
            rows=eligible,
            dry_run=True,
            oldest_kept=oldest_kept,
        )

    total_deleted = 0
    more_remaining = False
    batches_run = 0
    while True:
        if batches_run > 0 and ctx.budget_exhausted():
            more_remaining = True
            break
        # Discover candidate PKs on a read connection before opening any write lock
        # so steady-state passes with 0 eligible rows never acquire a write transaction (F5).
        with connect_for_retention(settings) as read_conn:
            if not table_exists(read_conn, dialect, table):
                return RetentionRuleOutcome(
                    rule_id=rule.rule_id,
                    table=table,
                    setting_group=rule.setting_group.value,
                    retention_days=ctx.retention_days,
                    dry_run=False,
                )
            rows = read_conn.execute(
                f"SELECT {pk_select} FROM {table} WHERE {where_sql} ORDER BY {order_clause} LIMIT {p}",
                (*params, ctx.batch_size),
            ).fetchall()
        if not rows:
            break
        pk_tuples = [tuple(row[i] for i in range(len(pk_cols))) for row in rows]
        with connect_for_retention(settings, write_lock_key=rule.postgres_write_lock_key) as conn:
            conn.begin_write()
            if before_delete_batch is not None:
                batch_related = before_delete_batch(conn, dialect, pk_tuples)
                for rel_table, rel_count in batch_related.items():
                    related_totals[rel_table] = related_totals.get(rel_table, 0) + int(rel_count)
            deleted = _delete_by_primary_keys(conn, dialect, table, pk_cols, pk_tuples)
            conn.commit()
        total_deleted += deleted
        batches_run += 1
        if len(rows) < ctx.batch_size:
            break

    with connect_for_retention(settings) as conn:
        if table_exists(conn, dialect, table):
            oldest_kept = _query_oldest_kept(
                conn,
                table=table,
                timestamp_column=rule.timestamp_column,
                where_sql=oldest_kept_where_sql,
                params=oldest_kept_params,
            )
            if more_remaining:
                still_there = conn.execute(
                    f"SELECT 1 FROM {table} WHERE {where_sql} LIMIT 1",
                    tuple(params),
                ).fetchone()
                more_remaining = still_there is not None

    return RetentionRuleOutcome(
        rule_id=rule.rule_id,
        table=table,
        setting_group=rule.setting_group.value,
        retention_days=ctx.retention_days,
        rows=total_deleted,
        dry_run=False,
        oldest_kept=oldest_kept,
        more_remaining=more_remaining,
        related_rows=related_totals,
    )


def _delete_by_primary_keys(
    conn: Any,
    dialect: SqlDialect,
    table: str,
    pk_cols: tuple[str, ...],
    pk_tuples: list[tuple[Any, ...]],
) -> int:
    if not pk_tuples:
        return 0
    p = dialect.bind
    deleted = 0
    if len(pk_cols) == 1:
        col = pk_cols[0]
        for offset in range(0, len(pk_tuples), 200):
            chunk = [item[0] for item in pk_tuples[offset : offset + 200]]
            placeholders = ", ".join(p for _ in chunk)
            cursor = conn.execute(f"DELETE FROM {table} WHERE {col} IN ({placeholders})", tuple(chunk))
            deleted += int(cursor.rowcount or 0)
        return deleted
    predicate = " AND ".join(f"{col} = {p}" for col in pk_cols)
    for item in pk_tuples:
        cursor = conn.execute(f"DELETE FROM {table} WHERE {predicate}", item)
        deleted += int(cursor.rowcount or 0)
    return deleted


def _query_oldest_kept(
    conn: Any,
    *,
    table: str,
    timestamp_column: str,
    where_sql: str | None = None,
    params: Sequence[Any] = (),
) -> str | None:
    sql = f"SELECT MIN({timestamp_column}) FROM {table}"
    if where_sql:
        sql += f" WHERE {where_sql}"
    row = conn.execute(sql, tuple(params)).fetchone()
    if row is None or row[0] is None:
        return None
    text = str(row[0]).strip()
    return text or None


# -- grace window & run records --------------------------------------------------------


def read_row_retention_run_record(path: Path) -> dict[str, Any]:
    """Read one process's saved retention run record, or ``{}`` if absent or unreadable."""

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        logger.warning(
            "A database row retention run record could not be read. "
            "event=store_retention_record_unreadable path=%s",
            path,
            exc_info=True,
        )
        return {}
    return data if isinstance(data, dict) else {}


def ensure_row_retention_run_record(
    path: Path,
    *,
    owner: RetentionProcess,
    group_days: Mapping[str, int] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Initialize a process's run record at start; for manager, clear grace state for groups set to 0.

    Clearing ``group_active_since`` for any group set to 0 guarantees that
    turning a group off (0) and later back on (>0) always gets a fresh 3-day
    dry run and silent admin Inbox notice even if no maintenance pass ran while
    it was 0.
    """

    record = read_row_retention_run_record(path)
    moment = (now or datetime.now(timezone.utc)).isoformat()
    changed = not record
    existing_groups = (
        dict(record.get("group_active_since") or {})
        if isinstance(record.get("group_active_since"), dict)
        else {}
    )
    existing_deletes = (
        dict(record.get("group_deletes_from") or {})
        if isinstance(record.get("group_deletes_from"), dict)
        else {}
    )
    disabled_cleared = False
    if owner is RetentionProcess.MANAGER and group_days is not None:
        for group_name, days in group_days.items():
            if int(days) <= 0:
                if group_name in existing_groups:
                    existing_groups.pop(group_name, None)
                    changed = True
                    disabled_cleared = True
                if group_name in existing_deletes:
                    existing_deletes.pop(group_name, None)
                    changed = True
                    disabled_cleared = True
    if not changed:
        return record
    remaining_deletes = [t for v in existing_deletes.values() if (t := _time_of(v)) is not None]
    dry_run_flag = bool(remaining_deletes) if disabled_cleared else bool(record.get("dry_run", False))
    deletes_from_val = (
        _iso(min(remaining_deletes))
        if remaining_deletes
        else (None if disabled_cleared else record.get("deletes_from"))
    )
    updated: dict[str, Any] = {
        "record_version": RUN_RECORD_VERSION,
        "owner": owner.value,
        "first_recorded_at": record.get("first_recorded_at") or moment,
        "last_run_at": record.get("last_run_at"),
        "last_success_at": record.get("last_success_at"),
        "active_since": record.get("active_since"),
        "dry_run": dry_run_flag,
        "deletes_from": deletes_from_val,
        "group_active_since": existing_groups,
        "group_deletes_from": existing_deletes,
        "group_days": dict(group_days) if group_days is not None else dict(record.get("group_days") or {}),
        "rules": dict(record.get("rules") or {}),
    }
    _write_json_atomically(path, updated)
    return updated


def row_retention_overdue_since(record: Mapping[str, Any], *, now: float | None = None) -> float | None:
    """When the process's retention last succeeded (or started recording) if >2 days ago."""

    since = _time_of(record.get("last_success_at")) or _time_of(record.get("first_recorded_at"))
    moment = datetime.now(timezone.utc).timestamp() if now is None else now
    if since is None or moment - since <= RUN_OVERDUE_SECONDS:
        return None
    return since


def grace_window_for_group(
    manager_record: Mapping[str, Any],
    group: str,
    *,
    now: float,
    grace_days: int = ROW_RETENTION_GRACE_DAYS,
) -> tuple[bool, float | None, float | None]:
    """Read-only check for gateway/activity collector: ``(in_grace, active_since, deletes_from)``.

    Fails safe to ``in_grace=True`` when manager has not yet recorded an
    ``active_since`` for ``group`` (or top-level ``active_since`` for internal
    bookkeeping), so no secondary process ever deletes rows before administrators
    receive the silent Inbox grace notice and 3 full days elapse.
    """

    groups_map = manager_record.get("group_active_since")
    recorded: float | None = None
    if isinstance(groups_map, Mapping):
        recorded = _time_of(groups_map.get(group))
    if recorded is None and group == RetentionSettingGroup.INTERNAL_BOOKKEEPING.value:
        recorded = _time_of(manager_record.get("active_since"))
    if recorded is None:
        return True, None, None
    deletes_from = recorded + grace_days * SECONDS_PER_DAY
    return now < deletes_from, recorded, deletes_from


def grace_notice(result: RetentionPassResult) -> tuple[str, str, str]:
    """Return ``(notice_id, title, summary)`` for one silent administrator Inbox grace notice.

    ``notice_id`` embeds the activation epoch timestamp and the newly activated
    group set so re-enabling a group after setting it to 0 always emits one
    fresh notice without duplicating within the same activation.
    """

    activated_groups = sorted(result.newly_activated_groups)
    activation_ts = int(
        min(
            (result.group_active_since[g] for g in activated_groups if g in result.group_active_since),
            default=result.active_since or 0,
        )
    )
    earliest_deletes = min(
        (result.group_deletes_from[g] for g in activated_groups if g in result.group_deletes_from),
        default=result.deletes_from,
    )
    when = _date_text(earliest_deletes)
    group_key = ",".join(activated_groups) or "initial"
    digest = hashlib.sha256(f"{activation_ts}:{group_key}".encode("utf-8")).hexdigest()[:12]
    notice_id = f"row_retention_grace:{activation_ts}:{digest}"
    group_names = ", ".join(_GROUP_LABELS.get(g, g.replace("_", " ")) for g in activated_groups) or "database row retention"
    title = f"Expired database records ({group_names}) will be pruned from {when}"
    counted_lines = [
        f"- {item.table} ({item.rule_id}): {item.total_rows} rows"
        + (f", {item.files_removed} files" if item.files_removed else "")
        + (f" (keep {item.retention_days} days)" if item.retention_days > 0 else "")
        for item in result.outcomes
        if item.dry_run and not item.skipped and (item.total_rows > 0 or item.files_removed > 0)
    ]
    external_notes: list[str] = []
    for group_name in activated_groups:
        other_owners = sorted(
            {
                rule.owner
                for rule in RETENTION_RULES
                if rule.setting_group.value == group_name and rule.owner != result.owner
            },
            key=lambda owner: owner.value,
        )
        if not other_owners:
            continue
        owner_labels = ", ".join(_PROCESS_LABELS.get(owner, owner.value) for owner in other_owners)
        group_label = _GROUP_LABELS.get(group_name, group_name.replace("_", " "))
        external_notes.append(
            f"- {group_label}: tables owned by the {owner_labels} service are counted by that service; "
            "their dry-run counts appear on the Status page after its dry run."
        )
    if counted_lines or external_notes:
        found_block = "\n".join([*counted_lines, *external_notes])
    else:
        found_block = "- 0 expired records found on this first dry run."
    summary = (
        f"What will happen: starting {when} (after a {ROW_RETENTION_GRACE_DAYS}-day dry run), "
        f"automatic database retention will prune expired records for {group_names} in small batches.\n\n"
        "What stays: human chat transcripts, conversations, human completed tasks, unread notices, "
        "active/pending records, lasting grants, and knowledge page revisions are kept.\n\n"
        "Your options: keep these defaults, adjust the number of days in Settings > Team > File Retention, "
        "or set any group to 0 to keep those records forever.\n\n"
        f"Counted on this dry run:\n{found_block}"
    )
    return notice_id, title, summary


# -- main pass executor ----------------------------------------------------------------


def run_retention_pass(
    *,
    owner: RetentionProcess,
    rules: Sequence[RetentionRule],
    handlers: Mapping[str, RetentionRuleHandler],
    group_days: Mapping[str, int],
    record_path: Path | None = None,
    grace_state_path: Path | None = None,
    notify_grace: Callable[[RetentionPassResult], None] | None = None,
    sqlite_db_path: str | None = None,
    now: datetime | None = None,
    time_budget_seconds: float = DEFAULT_TIME_BUDGET_SECONDS,
    dry_run_override: bool | None = None,
    vacuum_max_pages: int = DEFAULT_INCREMENTAL_VACUUM_PAGES,
) -> RetentionPassResult:
    """Execute one process's retention pass with 3-day grace, batching, time budget, and logging."""

    effective_now = now or datetime.now(timezone.utc)
    moment = effective_now.timestamp()
    started_monotonic = time.monotonic()
    deadline_monotonic = started_monotonic + max(0.0, float(time_budget_seconds))

    previous = read_row_retention_run_record(record_path) if record_path is not None else {}
    effective_group_days = _normalized_group_days(rules, group_days)

    (
        group_active_since,
        group_deletes_from,
        group_in_grace,
        newly_activated,
        top_active_since,
        top_deletes_from,
    ) = _resolve_grace_state(
        owner=owner,
        rules=rules,
        group_days=effective_group_days,
        previous=previous,
        grace_state_path=grace_state_path,
        moment=moment,
        dry_run_override=dry_run_override,
    )

    outcomes: list[RetentionRuleOutcome] = []
    for rule in rules:
        handler = handlers.get(rule.rule_id)
        if handler is None:
            continue
        days = _effective_rule_days(rule, effective_group_days)
        is_cap_rule = rule.keep_newest is not None
        if not is_cap_rule and days <= 0:
            outcomes.append(
                RetentionRuleOutcome(
                    rule_id=rule.rule_id,
                    table=rule.table,
                    setting_group=rule.setting_group.value,
                    retention_days=0,
                    dry_run=False,
                    skipped=True,
                )
            )
            continue

        rule_dry_run = (
            bool(dry_run_override)
            if dry_run_override is not None
            else bool(group_in_grace.get(rule.setting_group.value, False))
        )
        cutoff = effective_now - timedelta(days=max(0, days))
        ctx = RetentionRuleContext(
            rule=rule,
            retention_days=days,
            cutoff=cutoff,
            now=effective_now,
            dry_run=rule_dry_run,
            batch_size=max(1, int(rule.batch_size)),
            deadline_monotonic=deadline_monotonic,
        )
        try:
            outcome = handler(ctx)
        except Exception as exc:
            logger.warning(
                "Database row retention rule failed; continuing with remaining rules. "
                "event=store_retention_failed owner=%s table=%s rule_id=%s error_type=%s error=%s",
                owner.value,
                rule.table,
                rule.rule_id,
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            outcome = RetentionRuleOutcome(
                rule_id=rule.rule_id,
                table=rule.table,
                setting_group=rule.setting_group.value,
                retention_days=days,
                dry_run=rule_dry_run,
                failed=True,
                error=f"{type(exc).__name__}: {exc}",
            )
        else:
            logger.info(
                "Database row retention rule completed. event=store_retention_pruned "
                "owner=%s table=%s rule_id=%s rows=%s dry_run=%s retention_days=%s "
                "oldest_kept=%s more_remaining=%s files=%s bytes=%s",
                owner.value,
                outcome.table,
                outcome.rule_id,
                outcome.total_rows,
                str(outcome.dry_run).lower(),
                outcome.retention_days,
                outcome.oldest_kept or "-",
                str(outcome.more_remaining).lower(),
                outcome.files_removed,
                outcome.bytes_removed,
            )
        outcomes.append(outcome)

    vacuum_pages = 0
    any_deleted = any(not item.dry_run and not item.skipped and item.total_rows > 0 for item in outcomes)
    if sqlite_db_path and any_deleted:
        try:
            vacuum_pages = incremental_vacuum_sqlite(sqlite_db_path, max_pages=vacuum_max_pages, logger=logger)
        except Exception:
            logger.warning(
                "Post-prune SQLite incremental_vacuum failed; continuing. "
                "event=store_retention_vacuum_failed owner=%s database=%s",
                owner.value,
                sqlite_db_path,
                exc_info=True,
            )

    any_active_dry_run = any(item.dry_run and not item.skipped for item in outcomes)
    result = RetentionPassResult(
        owner=owner,
        outcomes=outcomes,
        dry_run=any_active_dry_run,
        active_since=top_active_since,
        deletes_from=top_deletes_from if any_active_dry_run else None,
        group_active_since=group_active_since,
        group_deletes_from=group_deletes_from,
        newly_activated_groups=tuple(newly_activated),
        duration_seconds=time.monotonic() - started_monotonic,
        vacuum_pages_reclaimed=vacuum_pages,
        group_days=dict(effective_group_days),
    )

    if owner is RetentionProcess.MANAGER and newly_activated and dry_run_override is None:
        if notify_grace is not None:
            # Persisting active_since attests the silent admin Inbox notice was stored.
            # If notify_grace raises, do not persist activation so the 3-day grace is not burned.
            notify_grace(result)

    if record_path is not None:
        try:
            write_row_retention_run_record(record_path, result, previous=previous, now=effective_now)
        except OSError:
            logger.exception(
                "Could not save database row retention run record. "
                "event=store_retention_record_failed owner=%s path=%s",
                owner.value,
                record_path,
            )
    return result


def write_row_retention_run_record(
    path: Path,
    result: RetentionPassResult,
    *,
    previous: Mapping[str, Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Atomically write one process's retention run record."""

    prev = dict(previous) if previous is not None else read_row_retention_run_record(path)
    moment = (now or datetime.now(timezone.utc)).isoformat()
    record: dict[str, Any] = {
        "record_version": RUN_RECORD_VERSION,
        "owner": result.owner.value,
        "first_recorded_at": prev.get("first_recorded_at") or moment,
        "last_run_at": moment,
        "last_success_at": moment if result.succeeded else prev.get("last_success_at"),
        "active_since": _iso(result.active_since),
        "dry_run": result.dry_run,
        "deletes_from": _iso(result.deletes_from),
        "group_active_since": {k: _iso(v) for k, v in sorted(result.group_active_since.items())},
        "group_deletes_from": {k: _iso(v) for k, v in sorted(result.group_deletes_from.items())},
        "group_days": dict(sorted(result.group_days.items())),
        "duration_seconds": round(result.duration_seconds, 4),
        "vacuum_pages_reclaimed": result.vacuum_pages_reclaimed,
        "rules": {
            item.rule_id: {
                "table": item.table,
                "setting_group": item.setting_group,
                "retention_days": item.retention_days,
                "rows": item.rows,
                "total_rows": item.total_rows,
                "related_rows": dict(item.related_rows),
                "files": item.files_removed,
                "bytes": item.bytes_removed,
                "dry_run": item.dry_run,
                "oldest_kept": item.oldest_kept,
                "more_remaining": item.more_remaining,
                "failed": item.failed,
                "skipped": item.skipped,
            }
            for item in result.outcomes
        },
    }
    _write_json_atomically(path, record)
    return record


# -- internal helpers ------------------------------------------------------------------


def _normalized_group_days(rules: Sequence[RetentionRule], group_days: Mapping[str, int]) -> dict[str, int]:
    merged: dict[str, int] = {}
    for group in CONFIGURABLE_RETENTION_GROUPS:
        if group.value in group_days:
            merged[group.value] = max(0, int(group_days[group.value]))
    for rule in rules:
        g = rule.setting_group.value
        if g in group_days:
            merged[g] = max(0, int(group_days[g]))
        elif g not in merged and rule.setting_group is not RetentionSettingGroup.INTERNAL_BOOKKEEPING:
            merged[g] = max(0, int(rule.default_days))
    for k, v in group_days.items():
        merged[str(k)] = max(0, int(v))
    return merged


def _effective_rule_days(rule: RetentionRule, group_days: Mapping[str, int]) -> int:
    if rule.setting_group is RetentionSettingGroup.INTERNAL_BOOKKEEPING:
        return max(0, int(rule.default_days))
    if rule.setting_group.value in group_days:
        return max(0, int(group_days[rule.setting_group.value]))
    return max(0, int(rule.default_days))


def _resolve_grace_state(
    *,
    owner: RetentionProcess,
    rules: Sequence[RetentionRule],
    group_days: Mapping[str, int],
    previous: Mapping[str, Any],
    grace_state_path: Path | None,
    moment: float,
    dry_run_override: bool | None,
) -> tuple[dict[str, float], dict[str, float], dict[str, bool], list[str], float | None, float | None]:
    group_active_since: dict[str, float] = {}
    group_deletes_from: dict[str, float] = {}
    group_in_grace: dict[str, bool] = {}
    newly_activated: list[str] = []

    if dry_run_override is not None or owner is RetentionProcess.ADAPTER_CLIENT:
        flag = bool(dry_run_override) if dry_run_override is not None else False
        for rule in rules:
            group_in_grace[rule.setting_group.value] = flag
        return group_active_since, group_deletes_from, group_in_grace, newly_activated, None, None

    if owner is RetentionProcess.MANAGER:
        prev_groups_raw = previous.get("group_active_since")
        prev_groups: dict[str, float] = {}
        if isinstance(prev_groups_raw, Mapping):
            for k, v in prev_groups_raw.items():
                parsed = _time_of(v)
                if parsed is not None:
                    prev_groups[str(k)] = parsed
        # Track every configurable group (including activity_events so manager
        # anchors grace for activity collector too) plus internal_bookkeeping.
        tracked_groups: set[str] = {g.value for g in CONFIGURABLE_RETENTION_GROUPS}
        tracked_groups.update(rule.setting_group.value for rule in rules)
        tracked_groups.add(RetentionSettingGroup.INTERNAL_BOOKKEEPING.value)

        for group in sorted(tracked_groups):
            enabled = (
                True
                if group == RetentionSettingGroup.INTERNAL_BOOKKEEPING.value
                else group_days.get(group, 1) > 0
            )
            if not enabled:
                # 0 forgets the group's activation so re-enabling starts a fresh 3-day grace.
                group_in_grace[group] = False
                continue
            recorded = prev_groups.get(group)
            if recorded is None:
                # Newly activated group -> start 3-day count-only dry run now.
                recorded = moment
                newly_activated.append(group)
            deletes_from = recorded + ROW_RETENTION_GRACE_DAYS * SECONDS_PER_DAY
            group_active_since[group] = recorded
            if moment < deletes_from:
                group_deletes_from[group] = deletes_from
                group_in_grace[group] = True
            else:
                group_in_grace[group] = False

        top_active = _time_of(previous.get("active_since")) or (
            min(group_active_since.values()) if group_active_since else None
        )
        top_deletes = min(group_deletes_from.values()) if group_deletes_from else None
        return group_active_since, group_deletes_from, group_in_grace, newly_activated, top_active, top_deletes

    # Gateway & activity collector read manager's record read-only (zero write races).
    manager_record = read_row_retention_run_record(grace_state_path) if grace_state_path is not None else {}
    groups_used = sorted({rule.setting_group.value for rule in rules})
    for group in groups_used:
        in_grace, mgr_recorded, mgr_deletes_from = grace_window_for_group(manager_record, group, now=moment)
        group_in_grace[group] = in_grace
        if mgr_recorded is not None:
            group_active_since[group] = mgr_recorded
        if in_grace and mgr_deletes_from is not None:
            group_deletes_from[group] = mgr_deletes_from
    top_active = min(group_active_since.values()) if group_active_since else None
    top_deletes = min(group_deletes_from.values()) if group_deletes_from else None
    return group_active_since, group_deletes_from, group_in_grace, newly_activated, top_active, top_deletes


def _iso(moment: float | None) -> str | None:
    return None if moment is None else datetime.fromtimestamp(moment, timezone.utc).isoformat()


def _date_text(moment: float | None) -> str:
    if moment is None:
        return "an unknown date"
    return datetime.fromtimestamp(moment, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _time_of(value: Any) -> float | None:
    if not value:
        return None
    try:
        moment = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return (moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)).timestamp()


def _write_json_atomically(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


__all__ = [
    "DEFAULT_TIME_BUDGET_SECONDS",
    "ROW_RETENTION_GRACE_DAYS",
    "RUN_OVERDUE_SECONDS",
    "RUN_RECORD_VERSION",
    "RetentionPassResult",
    "RetentionRuleContext",
    "RetentionRuleHandler",
    "RetentionRuleOutcome",
    "column_exists",
    "connect_for_retention",
    "ensure_row_retention_run_record",
    "grace_notice",
    "grace_window_for_group",
    "read_row_retention_run_record",
    "row_retention_overdue_since",
    "run_batched_sql_delete",
    "run_retention_pass",
    "storage_dialect",
    "table_exists",
    "write_row_retention_run_record",
]

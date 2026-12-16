"""Manager database row-retention handlers (#1, #2, and internal bookkeeping).

Implements all non-execution manager rules declared in ``storage.retention_rules``
on top of the shared batched, time-budgeted runner in ``storage.retention_runner``.
Every handler works on both SQLite and PostgreSQL, treats uncreated tables as
clean 0-row no-ops, respects dry-run counting, and acquires the owning
repository's PostgreSQL advisory write-lock key where required.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from typing import Any

from ua_kernel.conversation_delivery_states import (
    DELIVERY_STATE_NOT_APPLICABLE,
    DELIVERY_STATE_SUPPRESSED,
)
from custom_messages.records.tool_setup_runs import RUN_FINISHED, RUN_STOPPED
from custom_messages.contracts.access_v2 import (
    AccessRequestStatus,
    GrantLifetime,
    GrantStatus,
    PersonStanding,
)
from custom_messages.contracts.access_workflow_v2 import WorkflowPhase
from custom_messages.enums import (
    AfterActionReportReviewBatchStatus,
    AfterActionReportReviewStatus,
    ProgressState,
)
from custom_messages.system_schedules import MEMORY_REVIEW_DELIVERY_MODE
from ua_kernel.knowledge.vocabulary import ContributionStatus, NoteStatus
from storage.config import StorageSettings
from storage.coordination_repository import (
    PENDING_WAIT_ENDS_TABLE,
    RESOURCE_NOTES_TABLE,
    WORK_CLAIM_RESOURCES_TABLE,
    WORK_CLAIMS_TABLE,
    WORK_WAITS_TABLE,
    prune_coordination_batch,
)
from storage.delegated_task_repository import (
    DELEGATED_QUEUED,
    DELEGATED_RUNNING,
    DelegatedTaskRepository,
)
from storage.retention_runner import (
    RetentionRuleContext,
    RetentionRuleHandler,
    RetentionRuleOutcome,
    column_exists,
    connect_for_retention,
    run_batched_sql_delete,
    storage_dialect,
    table_exists,
)
from storage.sql_dialect import POSTGRES, SqlDialect
from storage.worker_handback_repository import (
    HANDBACK_STATUS_CLOSED_CANCELLED,
    HANDBACK_STATUS_CLOSED_FINISHED,
    HANDBACK_STATUS_CLOSED_SCHEDULE_INACTIVE,
    HANDBACK_STATUS_ESCALATED,
    HANDBACK_STATUS_INVALID_SETTLED,
    HANDBACK_STATUS_REDISPATCHED,
    HANDBACK_STATUS_SUPERSEDED,
)

logger = logging.getLogger(__name__)

# Quiet scheduled turn statuses eligible for retention (C05): never in-progress/waiting turns.
FINISHED_TURN_STATUSES: tuple[str, ...] = (
    ProgressState.COMPLETED.value,
    ProgressState.FAILED.value,
    ProgressState.CANCELLED.value,
    ProgressState.ABANDONED.value,
)
QUIET_TIMER_DELIVERY_STATES: tuple[str, ...] = (
    DELIVERY_STATE_SUPPRESSED,
    DELIVERY_STATE_NOT_APPLICABLE,
)
TERMINAL_HANDBACK_STATUSES: tuple[str, ...] = (
    HANDBACK_STATUS_CLOSED_CANCELLED,
    HANDBACK_STATUS_CLOSED_FINISHED,
    HANDBACK_STATUS_SUPERSEDED,
    HANDBACK_STATUS_CLOSED_SCHEDULE_INACTIVE,
    HANDBACK_STATUS_ESCALATED,
    HANDBACK_STATUS_INVALID_SETTLED,
)
TASK_BOUND_LIFETIME_VALUES: frozenset[str] = frozenset(
    {GrantLifetime.TASK.value, GrantLifetime.ONE_TIME.value}
)
ENDED_GRANT_STATUSES: tuple[str, ...] = (
    GrantStatus.REVOKED.value,
    GrantStatus.DENIED.value,
)
FINISHED_WORKFLOW_PHASES: tuple[str, ...] = (
    WorkflowPhase.COMPLETE.value,
    WorkflowPhase.FAILED.value,
    WorkflowPhase.CANCELLED.value,
)
FINISHED_TOOL_SETUP_STATUSES: tuple[str, ...] = (RUN_FINISHED, RUN_STOPPED)
ACTIVE_MEMORY_REVIEW_STATUSES: tuple[str, ...] = ("queued", "claimed")


def build_manager_retention_handlers(
    settings: StorageSettings,
    *,
    extra_handlers: dict[str, RetentionRuleHandler] | None = None,
) -> dict[str, RetentionRuleHandler]:
    """Return all manager DB retention rule handlers keyed by ``rule_id``."""

    handlers: dict[str, RetentionRuleHandler] = {
        "quiet_scheduled_runs": _bind(settings, _prune_quiet_scheduled_runs),
        "task_state_snapshots_cap": _bind(settings, _prune_task_state_snapshots_cap),
        "access_events_allowed": _bind(settings, _prune_access_events_allowed),
        "access_events_audit": _bind(settings, _prune_access_events_audit),
        "access_requests_decided": _bind(settings, _prune_access_requests_decided),
        "after_action_report_reviews": _bind(settings, _prune_after_action_report_reviews),
        "after_action_report_review_batches": _bind(settings, _prune_after_action_report_review_batches),
        "delegated_tasks": _bind(settings, _prune_delegated_tasks),
        "worker_task_handbacks": _bind(settings, _prune_worker_task_handbacks),
        "runtime_task_cancellations": _bind(settings, _prune_runtime_task_cancellations),
        "access_grants_ended_task": _bind(settings, _prune_access_grants_ended_task),
        "access_notices_read": _bind(settings, _prune_access_notices_read),
        "access_workflows_finished": _bind(settings, _prune_access_workflows_finished),
        "tool_setup_runs_finished": _bind(settings, _prune_tool_setup_runs_finished),
        "knowledge_write_events": _bind(settings, _prune_knowledge_write_events),
        "knowledge_contributions_decided": _bind(settings, _prune_knowledge_contributions_decided),
        "knowledge_notes_resolved": _bind(settings, _prune_knowledge_notes_resolved),
        "memory_review_jobs_completed": _bind(settings, _prune_memory_review_jobs_completed),
        "memory_review_cleanup_events": _bind(settings, _prune_memory_review_cleanup_events),
        "conversation_context_epochs_legacy": _bind(settings, _prune_conversation_context_epochs_legacy),
        "shared_work_coordination": _bind(settings, _prune_shared_work_coordination),
    }
    if extra_handlers:
        handlers.update(extra_handlers)
    return handlers


def _bind(
    settings: StorageSettings,
    fn: Callable[[StorageSettings, RetentionRuleContext], RetentionRuleOutcome],
) -> RetentionRuleHandler:
    return lambda ctx: fn(settings, ctx)


def _placeholders(dialect: SqlDialect, count: int) -> str:
    return ", ".join([dialect.bind] * count)


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _safe_json_dict(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, str) or not raw:
        return None
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _empty_outcome(ctx: RetentionRuleContext) -> RetentionRuleOutcome:
    return RetentionRuleOutcome(
        rule_id=ctx.rule.rule_id,
        table=ctx.rule.table,
        setting_group=ctx.rule.setting_group.value,
        retention_days=ctx.retention_days,
        dry_run=ctx.dry_run,
    )


def _delete_by_single_key(
    conn: Any,
    dialect: SqlDialect,
    table: str,
    column: str,
    keys: Sequence[Any],
) -> int:
    if not keys or not table_exists(conn, dialect, table):
        return 0
    unique_keys = list(dict.fromkeys(keys))
    deleted = 0
    chunk_size = 200
    for i in range(0, len(unique_keys), chunk_size):
        chunk = unique_keys[i : i + chunk_size]
        cur = conn.execute(
            f"DELETE FROM {table} WHERE {column} IN ({_placeholders(dialect, len(chunk))})",
            tuple(chunk),
        )
        deleted += int(cur.rowcount or 0)
    return deleted


def _min_timestamp(conn: Any, table: str, expr: str) -> str | None:
    row = conn.execute(f"SELECT MIN({expr}) FROM {table}").fetchone()
    if not row or row[0] is None:
        return None
    return str(row[0])


# -- #1 Quiet scheduled runs & snapshot cap --------------------------------------------


def _prune_quiet_scheduled_runs(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    """Prune finished quiet timer_req turns and their paired rows/empty timer threads (C05)."""

    dialect = storage_dialect(settings)
    p = dialect.bind
    delivery_in = _placeholders(dialect, len(QUIET_TIMER_DELIVERY_STATES))
    status_in = _placeholders(dialect, len(FINISHED_TURN_STATUSES))
    where_sql = (
        f"(requester_type = 'timer_req' OR delivery_mode = {p}) "
        f"AND (delivery_state IN ({delivery_in}) OR delivery_state IS NULL) "
        f"AND task_status IN ({status_in}) "
        f"AND (updated_at < {p} OR (updated_at IS NULL AND created_at < {p}))"
    )
    where_params: tuple[Any, ...] = (
        MEMORY_REVIEW_DELIVERY_MODE,
        *QUIET_TIMER_DELIVERY_STATES,
        *FINISHED_TURN_STATUSES,
        ctx.cutoff_iso,
        ctx.cutoff_iso,
    )

    if ctx.dry_run:
        with connect_for_retention(settings) as conn:
            if not table_exists(conn, dialect, "conversation_task_links"):
                return _empty_outcome(ctx)
            row = conn.execute(
                f"SELECT COUNT(*) FROM conversation_task_links WHERE {where_sql}",
                where_params,
            ).fetchone()
            eligible = int(row[0] or 0) if row else 0
            oldest = _min_timestamp(conn, "conversation_task_links", "COALESCE(updated_at, created_at)")
        return RetentionRuleOutcome(
            rule_id=ctx.rule.rule_id,
            table=ctx.rule.table,
            setting_group=ctx.rule.setting_group.value,
            retention_days=ctx.retention_days,
            rows=eligible,
            dry_run=True,
            oldest_kept=oldest,
        )

    total_deleted = 0
    related: dict[str, int] = {}
    more_remaining = False
    batches = 0

    while True:
        if batches > 0 and ctx.budget_exhausted():
            more_remaining = True
            break
        # Discover candidate rows outside conn.begin_write() so steady-state passes
        # with 0 eligible rows never acquire a write lock (F5).
        with connect_for_retention(settings) as read_conn:
            if not table_exists(read_conn, dialect, "conversation_task_links"):
                return _empty_outcome(ctx)
            candidate_rows = read_conn.execute(
                f"SELECT conversation_id, task_id, turn_index FROM conversation_task_links "
                f"WHERE {where_sql} "
                f"ORDER BY updated_at ASC, conversation_id ASC, task_id ASC "
                f"LIMIT {p}",
                (*where_params, ctx.batch_size),
            ).fetchall()
        if not candidate_rows:
            break

        # Extract values via explicit integer indexing for PostgreSQL DatabaseRow safety (F2).
        batch_items = [(row[0], row[1], row[2]) for row in candidate_rows]
        task_ids = [item[1] for item in batch_items]
        conv_ids = list(dict.fromkeys(item[0] for item in batch_items))

        with connect_for_retention(settings, write_lock_key=ctx.rule.postgres_write_lock_key) as conn:
            conn.begin_write()
            links_deleted = 0
            for conv_id, task_id, _turn_index in batch_items:
                cur = conn.execute(
                    f"DELETE FROM conversation_task_links WHERE conversation_id = {p} AND task_id = {p}",
                    (conv_id, task_id),
                )
                links_deleted += int(cur.rowcount or 0)

            _add_related(related, "completed_tasks", _delete_by_single_key(conn, dialect, "completed_tasks", "task_id", task_ids))
            _add_related(related, "task_turn_deltas", _delete_by_single_key(conn, dialect, "task_turn_deltas", "task_id", task_ids))
            _add_related(
                related,
                "task_state_snapshots",
                _delete_by_single_key(conn, dialect, "task_state_snapshots", "task_id", task_ids),
            )
            if table_exists(conn, dialect, "conversation_turn_tags"):
                turn_tags_deleted = 0
                for conv_id, _task_id, turn_index in batch_items:
                    cur = conn.execute(
                        f"DELETE FROM conversation_turn_tags WHERE conversation_id = {p} AND turn_index = {p}",
                        (conv_id, turn_index),
                    )
                    turn_tags_deleted += int(cur.rowcount or 0)
                _add_related(related, "conversation_turn_tags", turn_tags_deleted)

            # Remove timer-only conversation_threads once every turn in the thread is gone
            # and no conversation_artifacts remain for that conversation (C05, F4).
            has_artifacts_table = table_exists(conn, dialect, "conversation_artifacts")
            has_threads_table = table_exists(conn, dialect, "conversation_threads")
            if has_threads_table:
                deleted_thread_ids: list[Any] = []
                threads_deleted = 0
                artifact_guard = (
                    "AND NOT EXISTS (SELECT 1 FROM conversation_artifacts a "
                    "WHERE a.conversation_id = conversation_threads.conversation_id) "
                    if has_artifacts_table
                    else ""
                )
                for conv_id in conv_ids:
                    if dialect == POSTGRES:
                        # Lock candidate thread row before checking emptiness under READ COMMITTED (F4).
                        locked = conn.execute(
                            f"SELECT conversation_id FROM conversation_threads "
                            f"WHERE conversation_id = {p} FOR UPDATE",
                            (conv_id,),
                        ).fetchone()
                        if locked is None:
                            continue
                    remaining_turn = conn.execute(
                        f"SELECT 1 FROM conversation_task_links WHERE conversation_id = {p} LIMIT 1",
                        (conv_id,),
                    ).fetchone()
                    if remaining_turn is not None:
                        continue
                    if has_artifacts_table:
                        remaining_artifact = conn.execute(
                            f"SELECT 1 FROM conversation_artifacts WHERE conversation_id = {p} LIMIT 1",
                            (conv_id,),
                        ).fetchone()
                        if remaining_artifact is not None:
                            continue
                    cur = conn.execute(
                        f"DELETE FROM conversation_threads "
                        f"WHERE conversation_id = {p} "
                        f"AND NOT EXISTS (SELECT 1 FROM conversation_task_links l "
                        f"WHERE l.conversation_id = conversation_threads.conversation_id) "
                        f"{artifact_guard}",
                        (conv_id,),
                    )
                    removed_here = int(cur.rowcount or 0)
                    if removed_here > 0:
                        threads_deleted += removed_here
                        deleted_thread_ids.append(conv_id)
                if deleted_thread_ids:
                    _add_related(related, "conversation_threads", threads_deleted)
                    _add_related(
                        related,
                        "conversation_thread_tags",
                        _delete_by_single_key(
                            conn, dialect, "conversation_thread_tags", "conversation_id", deleted_thread_ids
                        ),
                    )
                    _add_related(
                        related,
                        "conversation_context_epochs",
                        _delete_by_single_key(
                            conn, dialect, "conversation_context_epochs", "conversation_id", deleted_thread_ids
                        ),
                    )

            conn.commit()
        total_deleted += links_deleted
        batches += 1
        if len(candidate_rows) < ctx.batch_size:
            break

    oldest = None
    with connect_for_retention(settings) as conn:
        if table_exists(conn, dialect, "conversation_task_links"):
            oldest = _min_timestamp(conn, "conversation_task_links", "COALESCE(updated_at, created_at)")
            if more_remaining:
                still = conn.execute(
                    f"SELECT 1 FROM conversation_task_links WHERE {where_sql} LIMIT 1",
                    where_params,
                ).fetchone()
                more_remaining = still is not None

    return RetentionRuleOutcome(
        rule_id=ctx.rule.rule_id,
        table=ctx.rule.table,
        setting_group=ctx.rule.setting_group.value,
        retention_days=ctx.retention_days,
        rows=total_deleted,
        dry_run=False,
        oldest_kept=oldest,
        more_remaining=more_remaining,
        related_rows=related,
    )


def _prune_task_state_snapshots_cap(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    """Keep only the newest ``keep_newest`` (1) snapshot per ``task_id``.

    Orders by ``COALESCE(through_turn_index, -1) DESC, created_at DESC, snapshot_id DESC``
    to match ``MemoryGraphRepository.get_latest_task_state_snapshot`` (C13).
    """

    keep = max(1, int(ctx.rule.keep_newest or 1))
    return _run_per_group_cap(
        settings,
        ctx=ctx,
        table="task_state_snapshots",
        pk_column="snapshot_id",
        partition_column="task_id",
        order_desc_sql="COALESCE(through_turn_index, -1) DESC, created_at DESC, snapshot_id DESC",
        keep_newest=keep,
        timestamp_column="created_at",
    )


def _prune_conversation_context_epochs_legacy(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    """Keep only the newest ``keep_newest`` (20) legacy context epochs per conversation."""

    keep = max(1, int(ctx.rule.keep_newest or 20))
    return _run_per_group_cap(
        settings,
        ctx=ctx,
        table="conversation_context_epochs",
        pk_column="context_epoch_id",
        partition_column="conversation_id",
        order_desc_sql="epoch_index DESC, COALESCE(created_at, '') DESC, context_epoch_id DESC",
        keep_newest=keep,
        timestamp_column="created_at",
    )


def _run_per_group_cap(
    settings: StorageSettings,
    *,
    ctx: RetentionRuleContext,
    table: str,
    pk_column: str,
    partition_column: str,
    order_desc_sql: str,
    keep_newest: int,
    timestamp_column: str,
) -> RetentionRuleOutcome:
    dialect = storage_dialect(settings)
    p = dialect.bind
    excess_cte = (
        f"WITH ranked AS ("
        f"SELECT {pk_column}, ROW_NUMBER() OVER (PARTITION BY {partition_column} ORDER BY {order_desc_sql}) AS rn "
        f"FROM {table}"
        f") "
    )

    if ctx.dry_run:
        with connect_for_retention(settings) as conn:
            if not table_exists(conn, dialect, table):
                return _empty_outcome(ctx)
            row = conn.execute(
                f"{excess_cte}SELECT COUNT(*) FROM ranked WHERE rn > {p}",
                (keep_newest,),
            ).fetchone()
            eligible = int(row[0] or 0) if row else 0
            oldest = _min_timestamp(conn, table, timestamp_column)
        return RetentionRuleOutcome(
            rule_id=ctx.rule.rule_id,
            table=table,
            setting_group=ctx.rule.setting_group.value,
            retention_days=ctx.retention_days,
            rows=eligible,
            dry_run=True,
            oldest_kept=oldest,
        )

    total_deleted = 0
    more_remaining = False
    batches = 0
    while True:
        if batches > 0 and ctx.budget_exhausted():
            more_remaining = True
            break
        # Discover excess PKs on a read connection before taking any write lock (F5).
        with connect_for_retention(settings) as read_conn:
            if not table_exists(read_conn, dialect, table):
                return _empty_outcome(ctx)
            rows = read_conn.execute(
                f"{excess_cte}SELECT {pk_column} FROM ranked WHERE rn > {p} ORDER BY {pk_column} ASC LIMIT {p}",
                (keep_newest, ctx.batch_size),
            ).fetchall()
        if not rows:
            break
        excess_pks = [row[0] for row in rows]
        with connect_for_retention(settings, write_lock_key=ctx.rule.postgres_write_lock_key) as conn:
            conn.begin_write()
            deleted = _delete_by_single_key(conn, dialect, table, pk_column, excess_pks)
            conn.commit()
        total_deleted += deleted
        batches += 1
        if len(rows) < ctx.batch_size:
            break

    oldest = None
    with connect_for_retention(settings) as conn:
        if table_exists(conn, dialect, table):
            oldest = _min_timestamp(conn, table, timestamp_column)
            if more_remaining:
                still = conn.execute(
                    f"{excess_cte}SELECT 1 FROM ranked WHERE rn > {p} LIMIT 1",
                    (keep_newest,),
                ).fetchone()
                more_remaining = still is not None

    return RetentionRuleOutcome(
        rule_id=ctx.rule.rule_id,
        table=table,
        setting_group=ctx.rule.setting_group.value,
        retention_days=ctx.retention_days,
        rows=total_deleted,
        dry_run=False,
        oldest_kept=oldest,
        more_remaining=more_remaining,
    )


# -- #2 Access & audit trails ----------------------------------------------------------


def _is_allowed_decision_event(payload_json: Any) -> bool:
    doc = _safe_json_dict(payload_json)
    if not doc:
        return False
    detail = doc.get("detail")
    if isinstance(detail, dict) and detail.get("allowed") is True:
        return True
    return False


def _prune_access_events_allowed(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    """Prune historical ALLOWED decision rows from ``access_events`` (keeping refusals)."""

    dialect = storage_dialect(settings)
    p = dialect.bind
    scan_limit = max(ctx.batch_size, 500)
    cursor_recorded = ""
    cursor_event_id = ""
    total_rows = 0
    more_remaining = False
    batches = 0

    while True:
        if batches > 0 and ctx.budget_exhausted():
            more_remaining = True
            break
        # Scan and JSON-filter on a read connection; open a write transaction only when deleting (F5).
        with connect_for_retention(settings) as read_conn:
            if not table_exists(read_conn, dialect, "access_events"):
                return _empty_outcome(ctx)
            rows = read_conn.execute(
                f"SELECT event_id, recorded_at, payload_json FROM access_events "
                f"WHERE kind = 'decision' "
                f"AND (recorded_at > {p} OR (recorded_at = {p} AND event_id > {p})) "
                f"ORDER BY recorded_at ASC, event_id ASC LIMIT {p}",
                (cursor_recorded, cursor_recorded, cursor_event_id, scan_limit),
            ).fetchall()
        if not rows:
            break
        cursor_recorded = str(rows[-1][1] or "")
        cursor_event_id = str(rows[-1][0] or "")
        allowed_ids = [row[0] for row in rows if _is_allowed_decision_event(row[2])]
        if ctx.dry_run:
            total_rows += len(allowed_ids)
        elif allowed_ids:
            with connect_for_retention(settings, write_lock_key=ctx.rule.postgres_write_lock_key) as conn:
                conn.begin_write()
                total_rows += _delete_by_single_key(conn, dialect, "access_events", "event_id", allowed_ids)
                conn.commit()
        batches += 1
        if len(rows) < scan_limit:
            break

    oldest = None
    with connect_for_retention(settings) as conn:
        if table_exists(conn, dialect, "access_events"):
            oldest = _min_timestamp(conn, "access_events", "recorded_at")
    return RetentionRuleOutcome(
        rule_id=ctx.rule.rule_id,
        table="access_events",
        setting_group=ctx.rule.setting_group.value,
        retention_days=ctx.retention_days,
        rows=total_rows,
        dry_run=ctx.dry_run,
        oldest_kept=oldest,
        more_remaining=more_remaining and not ctx.dry_run,
    )


def _prune_access_events_audit(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    dialect = storage_dialect(settings)
    p = dialect.bind
    return run_batched_sql_delete(
        settings,
        ctx=ctx,
        pk_columns=("event_id",),
        where_sql=f"recorded_at < {p}",
        params=(ctx.cutoff_iso,),
    )


def _prune_access_requests_decided(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    """Prune decided ``access_requests`` older than cutoff, guarding ``access_decision_recoveries`` (C05)."""

    dialect = storage_dialect(settings)
    p = dialect.bind
    waiting = AccessRequestStatus.WAITING.value
    scan_limit = max(ctx.batch_size, 500)
    cursor_created = ""
    cursor_request_id = ""
    total_rows = 0
    related: dict[str, int] = {}
    more_remaining = False
    batches = 0

    while True:
        if batches > 0 and ctx.budget_exhausted():
            more_remaining = True
            break
        # Discover eligible decided requests on a read connection; lock only to delete (F5).
        with connect_for_retention(settings) as read_conn:
            if not table_exists(read_conn, dialect, "access_requests"):
                return _empty_outcome(ctx)
            has_recoveries = table_exists(read_conn, dialect, "access_decision_recoveries")
            recovery_guard = (
                "AND NOT EXISTS (SELECT 1 FROM access_decision_recoveries r "
                "WHERE r.request_id = access_requests.request_id) "
                if has_recoveries
                else ""
            )
            rows = read_conn.execute(
                f"SELECT request_id, created_at, payload_json FROM access_requests "
                f"WHERE status != {p} AND created_at < {p} "
                f"{recovery_guard}"
                f"AND (created_at > {p} OR (created_at = {p} AND request_id > {p})) "
                f"ORDER BY created_at ASC, request_id ASC LIMIT {p}",
                (waiting, ctx.cutoff_iso, cursor_created, cursor_created, cursor_request_id, scan_limit),
            ).fetchall()
        if not rows:
            break
        cursor_created = str(rows[-1][1] or "")
        cursor_request_id = str(rows[-1][0] or "")

        eligible_req_ids: list[str] = []
        plan_ids: list[str] = []
        for row in rows:
            req_id = row[0]
            created_at = row[1]
            payload_json = row[2]
            doc = _safe_json_dict(payload_json)
            decided_dt = _parse_iso_utc(doc.get("decided_at_utc")) if doc else None
            effective_dt = decided_dt or _parse_iso_utc(created_at)
            if effective_dt is None or effective_dt >= ctx.cutoff:
                continue
            eligible_req_ids.append(req_id)
            change = doc.get("change") if doc else None
            if isinstance(change, dict) and isinstance(change.get("change_id"), str) and change["change_id"]:
                plan_ids.append(change["change_id"])

        if ctx.dry_run:
            total_rows += len(eligible_req_ids)
        elif eligible_req_ids:
            with connect_for_retention(settings, write_lock_key=ctx.rule.postgres_write_lock_key) as conn:
                conn.begin_write()
                _add_related(
                    related,
                    "access_request_claims",
                    _delete_by_single_key(conn, dialect, "access_request_claims", "request_id", eligible_req_ids),
                )
                if plan_ids:
                    _add_related(
                        related,
                        "access_change_plans",
                        _delete_by_single_key(conn, dialect, "access_change_plans", "change_id", plan_ids),
                    )
                total_rows += _delete_by_single_key(
                    conn, dialect, "access_requests", "request_id", eligible_req_ids
                )
                conn.commit()
        batches += 1
        if len(rows) < scan_limit:
            break

    oldest = None
    with connect_for_retention(settings) as conn:
        if table_exists(conn, dialect, "access_requests"):
            oldest = _min_timestamp(conn, "access_requests", "created_at")

    return RetentionRuleOutcome(
        rule_id=ctx.rule.rule_id,
        table="access_requests",
        setting_group=ctx.rule.setting_group.value,
        retention_days=ctx.retention_days,
        rows=total_rows,
        dry_run=ctx.dry_run,
        oldest_kept=oldest,
        more_remaining=more_remaining and not ctx.dry_run,
        related_rows=related,
    )


def _prune_after_action_report_reviews(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    dialect = storage_dialect(settings)
    p = dialect.bind
    return run_batched_sql_delete(
        settings,
        ctx=ctx,
        pk_columns=("review_record_id",),
        where_sql=f"status != {p} AND COALESCE(reviewed_at, updated_at, created_at) < {p}",
        params=(AfterActionReportReviewStatus.PENDING_MANAGER_REVIEW.value, ctx.cutoff_iso),
    )


def _prune_after_action_report_review_batches(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    dialect = storage_dialect(settings)
    p = dialect.bind
    return run_batched_sql_delete(
        settings,
        ctx=ctx,
        pk_columns=("batch_record_id",),
        where_sql=f"status = {p} AND COALESCE(closed_at, updated_at, created_at) < {p}",
        params=(AfterActionReportReviewBatchStatus.CLOSED.value, ctx.cutoff_iso),
    )


# -- Internal manager bookkeeping ------------------------------------------------------


def _prune_delegated_tasks(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    """Delegate closed task + finished wait pruning to ``DelegatedTaskRepository.prune_batch``."""

    dialect = storage_dialect(settings)
    with connect_for_retention(settings) as conn:
        if not table_exists(conn, dialect, "delegated_tasks"):
            return _empty_outcome(ctx)

    repo = DelegatedTaskRepository(settings)
    if ctx.dry_run:
        tasks, waits, _more = repo.prune_batch(
            before=ctx.cutoff,
            batch_size=ctx.batch_size,
            dry_run=True,
        )
        with connect_for_retention(settings) as conn:
            oldest = _min_timestamp(conn, "delegated_tasks", "updated_at")
        return RetentionRuleOutcome(
            rule_id=ctx.rule.rule_id,
            table="delegated_tasks",
            setting_group=ctx.rule.setting_group.value,
            retention_days=ctx.retention_days,
            rows=tasks,
            dry_run=True,
            oldest_kept=oldest,
            related_rows={"delegation_waits": waits} if waits else {},
        )

    total_tasks = 0
    total_waits = 0
    more_remaining = False
    batches = 0
    while True:
        if batches > 0 and ctx.budget_exhausted():
            more_remaining = True
            break
        tasks, waits, more = repo.prune_batch(
            before=ctx.cutoff,
            batch_size=ctx.batch_size,
            dry_run=False,
        )
        total_tasks += tasks
        total_waits += waits
        batches += 1
        if not more or (tasks == 0 and waits == 0):
            more_remaining = False
            break

    with connect_for_retention(settings) as conn:
        oldest = _min_timestamp(conn, "delegated_tasks", "updated_at")
    return RetentionRuleOutcome(
        rule_id=ctx.rule.rule_id,
        table="delegated_tasks",
        setting_group=ctx.rule.setting_group.value,
        retention_days=ctx.retention_days,
        rows=total_tasks,
        dry_run=False,
        oldest_kept=oldest,
        more_remaining=more_remaining,
        related_rows={"delegation_waits": total_waits} if total_waits else {},
    )


def _prune_worker_task_handbacks(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    """Prune finished handbacks and redispatched handbacks whose task is no longer open (C05, C15)."""

    dialect = storage_dialect(settings)
    p = dialect.bind
    with connect_for_retention(settings) as conn:
        if not table_exists(conn, dialect, "worker_task_handbacks"):
            return _empty_outcome(ctx)
        has_delegated = table_exists(conn, dialect, "delegated_tasks")
        has_occurrences = table_exists(conn, dialect, "schedule_occurrences")
        has_occurrence_finished_at = has_occurrences and column_exists(
            conn, dialect, "schedule_occurrences", "finished_at"
        )

    terminal_in = _placeholders(dialect, len(TERMINAL_HANDBACK_STATUSES))
    redisp_guards: list[str] = [f"status = {p}"]
    redisp_params: list[Any] = [HANDBACK_STATUS_REDISPATCHED]
    if has_delegated:
        redisp_guards.append(
            f"NOT EXISTS ("
            f"SELECT 1 FROM delegated_tasks d "
            f"WHERE d.team_id = worker_task_handbacks.team_id "
            f"AND d.task_id = worker_task_handbacks.task_id "
            f"AND d.status IN ({p}, {p}))"
        )
        redisp_params.extend((DELEGATED_QUEUED, DELEGATED_RUNNING))
    if has_occurrences:
        finished_filter = " AND o.finished_at IS NULL" if has_occurrence_finished_at else ""
        redisp_guards.append(
            "NOT EXISTS ("
            "SELECT 1 FROM schedule_occurrences o "
            "WHERE o.team_id = worker_task_handbacks.team_id "
            "AND o.task_id = worker_task_handbacks.task_id"
            f"{finished_filter})"
        )
    redispatched_clause = "(" + " AND ".join(redisp_guards) + ")"
    params: tuple[Any, ...] = (ctx.cutoff_iso, *TERMINAL_HANDBACK_STATUSES, *redisp_params)

    return run_batched_sql_delete(
        settings,
        ctx=ctx,
        pk_columns=("handback_id",),
        where_sql=f"updated_at < {p} AND (status IN ({terminal_in}) OR {redispatched_clause})",
        params=params,
    )


def _prune_runtime_task_cancellations(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    dialect = storage_dialect(settings)
    p = dialect.bind
    return run_batched_sql_delete(
        settings,
        ctx=ctx,
        pk_columns=("team_id", "task_id"),
        where_sql=f"cancelled_at < {p}",
        params=(ctx.cutoff_iso,),
    )


def _prune_access_grants_ended_task(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    """Prune ended task-bound grants (``task``/``one_time``) and their uses; keep all lasting grants."""

    dialect = storage_dialect(settings)
    p = dialect.bind
    status_in = _placeholders(dialect, len(ENDED_GRANT_STATUSES))
    scan_limit = max(ctx.batch_size, 500)
    cursor_grant_id = ""
    total_rows = 0
    related: dict[str, int] = {}
    more_remaining = False
    batches = 0

    while True:
        if batches > 0 and ctx.budget_exhausted():
            more_remaining = True
            break
        # Scan ended grants on a read connection without COALESCE in WHERE; lock only to delete (F2, F5).
        with connect_for_retention(settings) as read_conn:
            if not table_exists(read_conn, dialect, "access_grants"):
                return _empty_outcome(ctx)
            rows = read_conn.execute(
                f"SELECT grant_id, COALESCE(revoked_at, created_at) AS ended_at, payload_json "
                f"FROM access_grants "
                f"WHERE status IN ({status_in}) "
                f"AND (revoked_at < {p} OR (revoked_at IS NULL AND created_at < {p})) "
                f"AND NOT EXISTS (SELECT 1 FROM access_grants child WHERE child.parent_grant_id = access_grants.grant_id) "
                f"AND grant_id > {p} "
                f"ORDER BY grant_id ASC LIMIT {p}",
                (*ENDED_GRANT_STATUSES, ctx.cutoff_iso, ctx.cutoff_iso, cursor_grant_id, scan_limit),
            ).fetchall()
        if not rows:
            break
        cursor_grant_id = str(rows[-1][0] or "")

        eligible_ids: list[str] = []
        for row in rows:
            grant_id = row[0]
            payload_json = row[2]
            doc = _safe_json_dict(payload_json)
            if doc and doc.get("lifetime") in TASK_BOUND_LIFETIME_VALUES:
                eligible_ids.append(grant_id)

        if ctx.dry_run:
            total_rows += len(eligible_ids)
        elif eligible_ids:
            with connect_for_retention(settings, write_lock_key=ctx.rule.postgres_write_lock_key) as conn:
                conn.begin_write()
                _add_related(
                    related,
                    "access_grant_uses",
                    _delete_by_single_key(conn, dialect, "access_grant_uses", "grant_id", eligible_ids),
                )
                total_rows += _delete_by_single_key(
                    conn, dialect, "access_grants", "grant_id", eligible_ids
                )
                conn.commit()
        batches += 1
        if len(rows) < scan_limit:
            break

    oldest = None
    with connect_for_retention(settings) as conn:
        if table_exists(conn, dialect, "access_grants"):
            oldest = _min_timestamp(conn, "access_grants", "COALESCE(revoked_at, created_at)")
    return RetentionRuleOutcome(
        rule_id=ctx.rule.rule_id,
        table="access_grants",
        setting_group=ctx.rule.setting_group.value,
        retention_days=ctx.retention_days,
        rows=total_rows,
        dry_run=ctx.dry_run,
        oldest_kept=oldest,
        more_remaining=more_remaining and not ctx.dry_run,
        related_rows=related,
    )


def _load_team_people_for_notices(
    conn: Any, dialect: SqlDialect
) -> tuple[set[str], dict[str, dict[str, tuple[str, frozenset[str]]]]]:
    """Return ``(synced_teams, people_by_team)`` where each person maps to ``(standing, effective_roles)``."""

    from ua_kernel.person_roles import effective_roles

    if not table_exists(conn, dialect, "access_people_synced") or not table_exists(conn, dialect, "access_people"):
        return set(), {}
    synced_rows = conn.execute("SELECT team_id FROM access_people_synced").fetchall()
    synced_teams = {str(row[0]) for row in synced_rows}
    if not synced_teams:
        return set(), {}
    people_rows = conn.execute("SELECT team_id, person_id, payload_json FROM access_people").fetchall()
    by_team: dict[str, dict[str, tuple[str, frozenset[str]]]] = {}
    for row in people_rows:
        t_id = str(row[0])
        person_id = row[1]
        payload_json = row[2]
        if t_id not in synced_teams:
            continue
        doc = _safe_json_dict(payload_json)
        if not doc:
            continue
        standing = str(doc.get("standing") or "")
        roles_raw = doc.get("roles")
        raw_tuple = tuple(str(r) for r in roles_raw) if isinstance(roles_raw, list) else ()
        # Expand owner -> admin through access_control.people.effective_roles (C14).
        roles = (
            frozenset(effective_roles(raw_tuple))
            if standing == PersonStanding.ACTIVE.value
            else frozenset()
        )
        by_team.setdefault(t_id, {})[str(person_id)] = (standing, roles)
    return synced_teams, by_team


def _notice_required_readers(
    team_people: dict[str, tuple[str, frozenset[str]]],
    notice_doc: dict[str, Any],
) -> set[str]:
    """Determine every active/disabled recipient who must have read a notice before pruning (C05)."""

    required: set[str] = set()
    recipient_person_id = notice_doc.get("recipient_person_id")
    if isinstance(recipient_person_id, str) and recipient_person_id:
        entry = team_people.get(recipient_person_id)
        # Keep unread direct notices for disabled people too (they can be restored, C05).
        if entry is not None and entry[0] in (PersonStanding.ACTIVE.value, PersonStanding.DISABLED.value):
            required.add(recipient_person_id)
    recipient_roles_raw = notice_doc.get("recipient_roles")
    if isinstance(recipient_roles_raw, list) and recipient_roles_raw:
        target_roles = {str(r) for r in recipient_roles_raw if isinstance(r, str)}
        for person_id, (standing, roles) in team_people.items():
            if standing == PersonStanding.ACTIVE.value and roles.intersection(target_roles):
                required.add(person_id)
    return required


def _prune_access_notices_read(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    """Prune notices older than 180d read by every active/disabled recipient (C05)."""

    dialect = storage_dialect(settings)
    p = dialect.bind
    scan_limit = max(ctx.batch_size, 500)
    cursor_created = ""
    cursor_notice_id = ""
    total_rows = 0
    related: dict[str, int] = {}
    more_remaining = False
    batches = 0

    while True:
        if batches > 0 and ctx.budget_exhausted():
            more_remaining = True
            break
        # Read notices and read receipts outside conn.begin_write(); lock only to delete (F2, F5).
        with connect_for_retention(settings) as read_conn:
            if not table_exists(read_conn, dialect, "access_notices"):
                return _empty_outcome(ctx)
            if not table_exists(read_conn, dialect, "access_notice_reads"):
                return _empty_outcome(ctx)
            synced_teams, people_by_team = _load_team_people_for_notices(read_conn, dialect)
            if not synced_teams:
                break
            rows = read_conn.execute(
                f"SELECT notice_id, team_id, created_at, payload_json FROM access_notices "
                f"WHERE created_at < {p} "
                f"AND (created_at > {p} OR (created_at = {p} AND notice_id > {p})) "
                f"ORDER BY created_at ASC, notice_id ASC LIMIT {p}",
                (ctx.cutoff_iso, cursor_created, cursor_created, cursor_notice_id, scan_limit),
            ).fetchall()
            if not rows:
                break
            cursor_created = str(rows[-1][2] or "")
            cursor_notice_id = str(rows[-1][0] or "")

            batch_notice_ids = [str(row[0]) for row in rows]
            readers_by_notice: dict[str, set[str]] = {}
            for i in range(0, len(batch_notice_ids), 200):
                chunk = batch_notice_ids[i : i + 200]
                read_rows = read_conn.execute(
                    f"SELECT notice_id, person_id FROM access_notice_reads "
                    f"WHERE notice_id IN ({_placeholders(dialect, len(chunk))})",
                    tuple(chunk),
                ).fetchall()
                for read_row in read_rows:
                    readers_by_notice.setdefault(str(read_row[0]), set()).add(str(read_row[1]))

        eligible_ids: list[str] = []
        for row in rows:
            notice_id = row[0]
            team_id = row[1]
            payload_json = row[3]
            t_id = str(team_id)
            if t_id not in synced_teams:
                continue
            doc = _safe_json_dict(payload_json)
            if not doc:
                continue
            required = _notice_required_readers(people_by_team.get(t_id, {}), doc)
            # Require non-empty recipients so unmapped/vacuous notices are never dropped silently (C05).
            if not required:
                continue
            if required.issubset(readers_by_notice.get(str(notice_id), set())):
                eligible_ids.append(str(notice_id))

        if ctx.dry_run:
            total_rows += len(eligible_ids)
        elif eligible_ids:
            with connect_for_retention(settings, write_lock_key=ctx.rule.postgres_write_lock_key) as conn:
                conn.begin_write()
                _add_related(
                    related,
                    "access_notice_reads",
                    _delete_by_single_key(conn, dialect, "access_notice_reads", "notice_id", eligible_ids),
                )
                total_rows += _delete_by_single_key(
                    conn, dialect, "access_notices", "notice_id", eligible_ids
                )
                conn.commit()
        batches += 1
        if len(rows) < scan_limit:
            break

    oldest = None
    with connect_for_retention(settings) as conn:
        if table_exists(conn, dialect, "access_notices"):
            oldest = _min_timestamp(conn, "access_notices", "created_at")
    return RetentionRuleOutcome(
        rule_id=ctx.rule.rule_id,
        table="access_notices",
        setting_group=ctx.rule.setting_group.value,
        retention_days=ctx.retention_days,
        rows=total_rows,
        dry_run=ctx.dry_run,
        oldest_kept=oldest,
        more_remaining=more_remaining and not ctx.dry_run,
        related_rows=related,
    )


def _prune_access_workflows_finished(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    dialect = storage_dialect(settings)
    p = dialect.bind
    phase_in = _placeholders(dialect, len(FINISHED_WORKFLOW_PHASES))

    def _delete_events(conn: Any, d: SqlDialect, pk_tuples: list[tuple[Any, ...]]) -> dict[str, int]:
        wf_ids = [item[0] for item in pk_tuples]
        removed = _delete_by_single_key(conn, d, "access_workflow_events_v2", "workflow_id", wf_ids)
        return {"access_workflow_events_v2": removed} if removed else {}

    return run_batched_sql_delete(
        settings,
        ctx=ctx,
        pk_columns=("workflow_id",),
        where_sql=f"phase IN ({phase_in}) AND updated_at < {p}",
        params=(*FINISHED_WORKFLOW_PHASES, ctx.cutoff_iso),
        before_delete_batch=_delete_events,
    )


def _prune_tool_setup_runs_finished(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    dialect = storage_dialect(settings)
    p = dialect.bind
    status_in = _placeholders(dialect, len(FINISHED_TOOL_SETUP_STATUSES))
    return run_batched_sql_delete(
        settings,
        ctx=ctx,
        pk_columns=("run_id",),
        where_sql=f"status IN ({status_in}) AND updated_at < {p}",
        params=(*FINISHED_TOOL_SETUP_STATUSES, ctx.cutoff_iso),
    )


def _prune_knowledge_write_events(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    dialect = storage_dialect(settings)
    p = dialect.bind
    return run_batched_sql_delete(
        settings,
        ctx=ctx,
        pk_columns=("event_id",),
        where_sql=f"created_at_utc < {p}",
        params=(ctx.cutoff_iso,),
    )


def _prune_knowledge_contributions_decided(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    dialect = storage_dialect(settings)
    p = dialect.bind
    return run_batched_sql_delete(
        settings,
        ctx=ctx,
        pk_columns=("contribution_id",),
        where_sql=f"status != {p} AND COALESCE(decided_at_utc, created_at_utc) < {p}",
        params=(ContributionStatus.PENDING.value, ctx.cutoff_iso),
    )


def _prune_knowledge_notes_resolved(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    dialect = storage_dialect(settings)
    p = dialect.bind
    return run_batched_sql_delete(
        settings,
        ctx=ctx,
        pk_columns=("note_id",),
        where_sql=f"status != {p} AND COALESCE(resolved_at_utc, created_at_utc) < {p}",
        params=(NoteStatus.OPEN.value, ctx.cutoff_iso),
    )


def _prune_memory_review_jobs_completed(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    dialect = storage_dialect(settings)
    p = dialect.bind
    active_in = _placeholders(dialect, len(ACTIVE_MEMORY_REVIEW_STATUSES))
    return run_batched_sql_delete(
        settings,
        ctx=ctx,
        pk_columns=("review_job_id",),
        where_sql=f"status NOT IN ({active_in}) AND updated_at < {p}",
        params=(*ACTIVE_MEMORY_REVIEW_STATUSES, ctx.cutoff_iso),
    )


def _prune_memory_review_cleanup_events(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    dialect = storage_dialect(settings)
    p = dialect.bind
    return run_batched_sql_delete(
        settings,
        ctx=ctx,
        pk_columns=("event_id",),
        where_sql=f"created_at < {p}",
        params=(ctx.cutoff_iso,),
    )


def _prune_shared_work_coordination(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    """Prune ended shared-work claims, waits, published wait-ends, and expired notes older than 7 days."""

    dialect = storage_dialect(settings)
    with connect_for_retention(settings) as conn:
        if not table_exists(conn, dialect, WORK_CLAIMS_TABLE):
            return _empty_outcome(ctx)
        if ctx.dry_run:
            batch = prune_coordination_batch(
                conn,
                dialect,
                before=ctx.cutoff,
                batch_size=ctx.batch_size,
                dry_run=True,
            )
            oldest = _min_timestamp(
                conn,
                WORK_CLAIMS_TABLE,
                "CASE WHEN ended_at_utc <> '' THEN ended_at_utc ELSE ends_at_utc END",
            )
            related: dict[str, int] = {}
            _add_related(related, WORK_CLAIM_RESOURCES_TABLE, batch.claim_resources)
            _add_related(related, WORK_WAITS_TABLE, batch.waits)
            _add_related(related, PENDING_WAIT_ENDS_TABLE, batch.pending_wait_ends)
            _add_related(related, RESOURCE_NOTES_TABLE, batch.notes)
            return RetentionRuleOutcome(
                rule_id=ctx.rule.rule_id,
                table=WORK_CLAIMS_TABLE,
                setting_group=ctx.rule.setting_group.value,
                retention_days=ctx.retention_days,
                rows=batch.claims,
                dry_run=True,
                oldest_kept=oldest,
                related_rows=related,
            )

    total_claims = 0
    related = {}
    more_remaining = False
    batches = 0
    while True:
        if batches > 0 and ctx.budget_exhausted():
            more_remaining = True
            break
        with connect_for_retention(settings) as conn:
            conn.begin_write()
            batch = prune_coordination_batch(
                conn,
                dialect,
                before=ctx.cutoff,
                batch_size=ctx.batch_size,
                dry_run=False,
            )
            conn.commit()
        total_claims += batch.claims
        _add_related(related, WORK_CLAIM_RESOURCES_TABLE, batch.claim_resources)
        _add_related(related, WORK_WAITS_TABLE, batch.waits)
        _add_related(related, PENDING_WAIT_ENDS_TABLE, batch.pending_wait_ends)
        _add_related(related, RESOURCE_NOTES_TABLE, batch.notes)
        batches += 1
        if not batch.more_remaining:
            break

    with connect_for_retention(settings) as conn:
        oldest = (
            _min_timestamp(
                conn,
                WORK_CLAIMS_TABLE,
                "CASE WHEN ended_at_utc <> '' THEN ended_at_utc ELSE ends_at_utc END",
            )
            if table_exists(conn, dialect, WORK_CLAIMS_TABLE)
            else None
        )
    return RetentionRuleOutcome(
        rule_id=ctx.rule.rule_id,
        table=WORK_CLAIMS_TABLE,
        setting_group=ctx.rule.setting_group.value,
        retention_days=ctx.retention_days,
        rows=total_claims,
        dry_run=False,
        oldest_kept=oldest,
        more_remaining=more_remaining,
        related_rows=related,
    )


def _add_related(totals: dict[str, int], table: str, count: int) -> None:
    if count > 0:
        totals[table] = totals.get(table, 0) + count


__all__ = [
    "FINISHED_TURN_STATUSES",
    "QUIET_TIMER_DELIVERY_STATES",
    "build_manager_retention_handlers",
]

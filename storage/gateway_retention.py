"""Gateway database row-retention handlers.

Implements all 9 gateway rules declared in ``storage.retention_rules`` on top of
``storage.retention_runner``. Never touches ``gateway_transcript_messages`` or
``gateway_requests``. Works identically on SQLite and PostgreSQL.
"""

from __future__ import annotations

from collections.abc import Callable

from assistant_gateway.domain.request_state import (
    PendingQueryStatus,
    REQUEST_STATUS_WAITING_FOR_CREDENTIAL,
    REQUEST_STATUS_WAITING_FOR_STEERING,
    RUN_STATE_RUNNING,
    TOOL_SETUP_RESULT_UNSENT,
    TOOL_SETUP_STATUS_WAITING,
)
from storage.config import StorageSettings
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

# Legacy pre-run_state active statuses on gateway_requests guarded alongside run_state='running' (C05).
LEGACY_ACTIVE_REQUEST_STATUSES: tuple[str, ...] = (
    "queued",
    "in_progress",
    REQUEST_STATUS_WAITING_FOR_STEERING,
    REQUEST_STATUS_WAITING_FOR_CREDENTIAL,
)


def build_gateway_retention_handlers(
    settings: StorageSettings,
) -> dict[str, RetentionRuleHandler]:
    """Return all 9 gateway DB retention rule handlers keyed by ``rule_id``."""

    return {
        "gateway_user_events": _bind(settings, _prune_gateway_user_events),
        "gateway_deliveries_delivered": _bind(settings, _prune_gateway_deliveries),
        "gateway_questions_closed": _bind(settings, _prune_gateway_questions),
        "gateway_held_guidance_stale": _bind(settings, _prune_gateway_held_guidance),
        "gateway_tool_setups_finished": _bind(settings, _prune_gateway_tool_setups),
        "gateway_credential_collections_expired": _bind(settings, _prune_gateway_credential_collections),
        "gateway_user_link_codes_expired": _bind(settings, _prune_gateway_user_link_codes),
        "gateway_user_web_invites_expired": _bind(settings, _prune_gateway_user_web_invites),
        "gateway_user_web_tokens_inactive": _bind(settings, _prune_gateway_user_web_tokens),
    }


def _bind(
    settings: StorageSettings,
    fn: Callable[[StorageSettings, RetentionRuleContext], RetentionRuleOutcome],
) -> RetentionRuleHandler:
    return lambda ctx: fn(settings, ctx)


def _prune_gateway_user_events(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    p = storage_dialect(settings).bind
    return run_batched_sql_delete(
        settings,
        ctx=ctx,
        pk_columns=("event_id",),
        where_sql=f"created_at_utc < {p}",
        params=(ctx.cutoff_iso,),
    )


def _prune_gateway_deliveries(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    p = storage_dialect(settings).bind
    return run_batched_sql_delete(
        settings,
        ctx=ctx,
        pk_columns=("delivery_id",),
        where_sql=f"status = 'delivered' AND (delivered_at < {p} OR (delivered_at IS NULL AND created_at < {p}))",
        params=(ctx.cutoff_iso, ctx.cutoff_iso),
        order_by_sql="delivered_at ASC, delivery_id ASC",
    )


def _prune_gateway_questions(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    p = storage_dialect(settings).bind
    open_status = PendingQueryStatus.OPEN.value
    return run_batched_sql_delete(
        settings,
        ctx=ctx,
        pk_columns=("task_query_id",),
        where_sql=(
            f"status != '{open_status}' AND (closed_at < {p} OR (closed_at IS NULL AND created_at < {p}))"
        ),
        params=(ctx.cutoff_iso, ctx.cutoff_iso),
        order_by_sql="closed_at ASC, task_query_id ASC",
    )


def _prune_gateway_held_guidance(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    """Prune stale held guidance older than 90d whose target request is no longer active (C05)."""

    dialect = storage_dialect(settings)
    p = dialect.bind
    with connect_for_retention(settings) as conn:
        if not table_exists(conn, dialect, "gateway_held_guidance"):
            return RetentionRuleOutcome(
                rule_id=ctx.rule.rule_id,
                table=ctx.rule.table,
                setting_group=ctx.rule.setting_group.value,
                retention_days=ctx.retention_days,
                dry_run=ctx.dry_run,
            )
        has_requests = table_exists(conn, dialect, "gateway_requests")
        has_run_state = has_requests and column_exists(conn, dialect, "gateway_requests", "run_state")

    if has_requests:
        legacy_in = ", ".join([p] * len(LEGACY_ACTIVE_REQUEST_STATUSES))
        if has_run_state:
            active_predicate = f"(r.run_state = {p} OR r.status IN ({legacy_in}))"
            params: tuple[object, ...] = (ctx.cutoff_iso, RUN_STATE_RUNNING, *LEGACY_ACTIVE_REQUEST_STATUSES)
        else:
            active_predicate = f"r.status IN ({legacy_in})"
            params = (ctx.cutoff_iso, *LEGACY_ACTIVE_REQUEST_STATUSES)
        where_sql = (
            f"created_at < {p} AND NOT EXISTS ("
            f"SELECT 1 FROM gateway_requests r "
            f"WHERE r.correlation_id = gateway_held_guidance.target_correlation_id "
            f"AND {active_predicate})"
        )
    else:
        where_sql = f"created_at < {p}"
        params = (ctx.cutoff_iso,)

    return run_batched_sql_delete(
        settings,
        ctx=ctx,
        pk_columns=("correlation_id",),
        where_sql=where_sql,
        params=params,
    )


def _prune_gateway_tool_setups(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    dialect = storage_dialect(settings)
    p = dialect.bind
    with connect_for_retention(settings) as conn:
        if not table_exists(conn, dialect, "gateway_tool_setups"):
            return RetentionRuleOutcome(
                rule_id=ctx.rule.rule_id,
                table=ctx.rule.table,
                setting_group=ctx.rule.setting_group.value,
                retention_days=ctx.retention_days,
                dry_run=ctx.dry_run,
            )
        has_result_state = column_exists(conn, dialect, "gateway_tool_setups", "result_state")

    if has_result_state:
        where_sql = (
            f"status != {p} AND COALESCE(result_state, '') != {p} "
            f"AND COALESCE(finished_at, created_at) < {p}"
        )
        params: tuple[object, ...] = (TOOL_SETUP_STATUS_WAITING, TOOL_SETUP_RESULT_UNSENT, ctx.cutoff_iso)
    else:
        where_sql = f"status != {p} AND COALESCE(finished_at, created_at) < {p}"
        params = (TOOL_SETUP_STATUS_WAITING, ctx.cutoff_iso)

    return run_batched_sql_delete(
        settings,
        ctx=ctx,
        pk_columns=("setup_request_id",),
        where_sql=where_sql,
        params=params,
    )


def _prune_gateway_credential_collections(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    p = storage_dialect(settings).bind
    return run_batched_sql_delete(
        settings,
        ctx=ctx,
        pk_columns=("credential_request_id",),
        where_sql=f"expires_at_utc < {p}",
        params=(ctx.cutoff_iso,),
    )


def _prune_gateway_user_link_codes(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    p = storage_dialect(settings).bind
    return run_batched_sql_delete(
        settings,
        ctx=ctx,
        pk_columns=("link_code_hash",),
        where_sql=(
            f"(consumed_at_utc IS NOT NULL OR expires_at_utc < {p}) "
            f"AND COALESCE(consumed_at_utc, expires_at_utc) < {p}"
        ),
        params=(ctx.now_iso, ctx.cutoff_iso),
    )


def _prune_gateway_user_web_invites(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    p = storage_dialect(settings).bind
    return run_batched_sql_delete(
        settings,
        ctx=ctx,
        pk_columns=("invite_id",),
        where_sql=(
            f"(consumed_at_utc IS NOT NULL OR expires_at_utc < {p}) "
            f"AND COALESCE(consumed_at_utc, expires_at_utc) < {p}"
        ),
        params=(ctx.now_iso, ctx.cutoff_iso),
    )


def _prune_gateway_user_web_tokens(
    settings: StorageSettings, ctx: RetentionRuleContext
) -> RetentionRuleOutcome:
    """Prune revoked/inactive or expired web tokens older than 90d; keep active unexpired tokens."""

    p = storage_dialect(settings).bind
    return run_batched_sql_delete(
        settings,
        ctx=ctx,
        pk_columns=("token_id",),
        where_sql=(
            f"(expires_at_utc IS NOT NULL AND expires_at_utc < {p}) "
            f"OR (status != 'active' AND expires_at_utc IS NULL AND ("
            f"(last_used_at_utc IS NOT NULL AND last_used_at_utc < {p}) "
            f"OR (last_used_at_utc IS NULL AND created_at_utc < {p})))"
        ),
        params=(ctx.cutoff_iso, ctx.cutoff_iso, ctx.cutoff_iso),
        order_by_sql="expires_at_utc ASC, token_id ASC",
    )


__all__ = [
    "LEGACY_ACTIVE_REQUEST_STATUSES",
    "build_gateway_retention_handlers",
]
